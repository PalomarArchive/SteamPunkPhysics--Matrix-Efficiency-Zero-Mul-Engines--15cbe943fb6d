"""CUDA Graph Autoregressive Decode Engine & Zero-Allocation Last-Logit Prefill Optimizers.

Eliminates per-token Python / `ctypes` / forward-hook / `DynamicCache` CPU launch overhead and
throwaway prefill vocabulary projections for HuggingFace CausalLM models:

  1. `forward_with_last_logit_only`:
     Inspects `inspect.signature(model.forward)` once (cached per model class/callable) to pass
     `logits_to_keep=1` or `num_logits_to_keep=1` natively when supported, and falls back to a
     scoped `lm_head` pre-hook (`hidden_states[:, -1:, :]`) otherwise so prefill evaluates the
     vocabulary head strictly on the final frontier token `[B, 1, V]` while populating full-sequence
     `past_key_values` identically.

  2. `fast_prepare_shared_prefix` & `fast_answer_questions_shared_owner`:
     Eliminates `[1, L_prefix, V]` and `[Q, L_q, V]` throwaway prompt logits, pre-allocates a single
     contiguous attention-mask buffer (`0` per-step `torch.cat` allocations), pre-allocates a single
     device output token buffer (`0` per-step host-device synchronizations), and dispatches `Q in 1..4`
     decode loops through `HybridCudaGraphDecoder` when eligible.

  3. `HybridCudaGraphDecoder` & `install_hybrid_fast_generate` (`install_cudagraph_generate_fastpath`):
     Captures a full-model `B in 1..4` autoregressive decode step (including in-place GPU `position_ids`,
     `cache_position`, 4D `StaticCache` causal mask update, fused sibling PTX projections, and in-place
     `argmax`) into a single replayable `torch.cuda.CUDAGraph`, automatically disabling graph capture
     and falling back cleanly when PCIe overflow plan streaming (`streamed_groups > 0`) is active.
"""

from __future__ import annotations

import inspect
import sys
import time
import types
import weakref
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

__all__ = [
    "forward_with_last_logit_only",
    "create_static_cache",
    "can_use_cudagraph",
    "HybridCudaGraphDecoder",
    "get_or_create_cudagraph_decoder",
    "clear_model_cudagraph_decoders",
    "clear_all_cudagraph_decoders",
    "install_hybrid_fast_generate",
    "install_cudagraph_generate_fastpath",
    "uninstall_hybrid_fast_generate",
    "fast_prepare_shared_prefix",
    "fast_answer_questions_shared_owner",
]

MAX_CUDAGRAPH_BATCH_SIZE = 4
DEFAULT_MIN_CACHE_BUCKET = 512
DEFAULT_MAX_CUDAGRAPH_CACHE_LEN = 8192
_EOS_SYNC_INTERVAL = 16

_STATIC_CACHE_SIG_CACHE: Dict[Any, Tuple[str, ...]] = {}
_TRACKED_MODELS_WITH_DECODERS: "weakref.WeakSet[nn.Module]" = weakref.WeakSet()


# =========================================================================
# 1. Universal `logits_to_keep=1` / Last-Token-Only Prefill Helper
# =========================================================================


def _inspect_model_forward_caps(model: nn.Module) -> Tuple[str, bool]:
    """Return `(last_logit_mode, accepts_cache_position)` cached on `model`.

    `last_logit_mode` is one of:
      - `"logits_to_keep"`     (`transformers >= 4.49`)
      - `"num_logits_to_keep"` (`transformers 4.45 .. 4.48`)
      - `"hook"`               (older `transformers` or custom wrappers without native kwarg)
    """
    fwd_fn = getattr(type(model), "forward", model.forward)
    cached = model.__dict__.get("_hybrid_fwd_caps")
    if cached is not None and cached[0] is fwd_fn:
        return cached[1], cached[2]

    logit_mode = "hook"
    accepts_cache_pos = False
    try:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        if "logits_to_keep" in params:
            logit_mode = "logits_to_keep"
        elif "num_logits_to_keep" in params:
            logit_mode = "num_logits_to_keep"

        if "cache_position" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            accepts_cache_pos = True
    except (TypeError, ValueError):
        logit_mode = "hook"
        accepts_cache_pos = False

    model.__dict__["_hybrid_fwd_caps"] = (fwd_fn, logit_mode, accepts_cache_pos)
    return logit_mode, accepts_cache_pos


def _resolve_lm_head_module(model: nn.Module) -> Optional[nn.Module]:
    """Locate the CausalLM vocabulary projection module (`lm_head` / `get_output_embeddings()` / `embed_out`)."""
    head = getattr(model, "lm_head", None)
    if isinstance(head, nn.Module):
        return head
    get_out_emb = getattr(model, "get_output_embeddings", None)
    if callable(get_out_emb):
        try:
            cand = get_out_emb()
            if isinstance(cand, nn.Module):
                return cand
        except Exception:
            pass
    alt = getattr(model, "embed_out", None)
    if isinstance(alt, nn.Module):
        return alt
    return None


def _slice_last_token_pre_hook(_mod: nn.Module, inputs: Tuple[Any, ...]) -> Optional[Tuple[Any, ...]]:
    """Forward pre-hook slicing `[B, L, D] -> [B, 1, D]` immediately prior to `lm_head` evaluation."""
    if inputs and isinstance(inputs[0], torch.Tensor):
        hs = inputs[0]
        if hs.ndim >= 3 and int(hs.shape[-2]) > 1:
            return (hs[:, -1:, :], *inputs[1:])
    return None


def _ensure_output_last_logit_slice(out: Any) -> Any:
    """Guarantee `out.logits` has sequence length `<= 1` even on non-standard CausalLM wrappers."""
    logits = getattr(out, "logits", None)
    if isinstance(logits, torch.Tensor) and logits.ndim == 3 and int(logits.shape[1]) > 1:
        sliced = logits[:, -1:, :]
        try:
            if isinstance(out, dict):
                out["logits"] = sliced
            else:
                out.logits = sliced
        except Exception:
            pass
    return out


def forward_with_last_logit_only(model: nn.Module, *args: Any, **kwargs: Any) -> Any:
    """Execute `model(*args, **kwargs)` while computing `lm_head` strictly on the final sequence token `[B, 1, V]`.

    Populates `past_key_values` across all `L` input sequence tokens identically to `model(*args, **kwargs)`.
    """
    logit_mode, _ = _inspect_model_forward_caps(model)
    if logit_mode == "logits_to_keep":
        if "logits_to_keep" not in kwargs and "num_logits_to_keep" not in kwargs:
            kwargs["logits_to_keep"] = 1
        return _ensure_output_last_logit_slice(model(*args, **kwargs))

    if logit_mode == "num_logits_to_keep":
        if "num_logits_to_keep" not in kwargs and "logits_to_keep" not in kwargs:
            kwargs["num_logits_to_keep"] = 1
        return _ensure_output_last_logit_slice(model(*args, **kwargs))

    head_mod = _resolve_lm_head_module(model)
    if head_mod is not None:
        handle = head_mod.register_forward_pre_hook(_slice_last_token_pre_hook)
        try:
            out = model(*args, **kwargs)
        finally:
            handle.remove()
        return _ensure_output_last_logit_slice(out)

    return _ensure_output_last_logit_slice(model(*args, **kwargs))


# =========================================================================
# 2. Cross-Version `StaticCache` Helper & PCIe Overflow Streaming Guards
# =========================================================================


def create_static_cache(
    config: Any,
    batch_size: int,
    max_cache_len: int,
    device: Union[torch.device, str],
    dtype: torch.dtype = torch.bfloat16,
) -> Any:
    """Instantiate HuggingFace `StaticCache` cleanly across `transformers` `4.38 .. 4.57+` and `5.x`."""
    from transformers.cache_utils import StaticCache

    init_fn = StaticCache.__init__
    param_names = _STATIC_CACHE_SIG_CACHE.get(init_fn)
    if param_names is None:
        sig = inspect.signature(init_fn)
        param_names = tuple(sig.parameters.keys())
        _STATIC_CACHE_SIG_CACHE[init_fn] = param_names

    dev = torch.device(device)
    kw: Dict[str, Any] = {}
    if "config" in param_names:
        kw["config"] = config
    if "max_batch_size" in param_names:
        kw["max_batch_size"] = int(batch_size)
    elif "batch_size" in param_names:
        kw["batch_size"] = int(batch_size)

    if "max_cache_len" in param_names:
        kw["max_cache_len"] = int(max_cache_len)
    elif "max_length" in param_names:
        kw["max_length"] = int(max_cache_len)

    if "device" in param_names:
        kw["device"] = dev
    if "dtype" in param_names:
        kw["dtype"] = dtype

    return StaticCache(**kw)


def _reset_static_cache_inplace(static_cache: Any) -> None:
    """Zero `StaticCache` key/value buffers in-place without invalidating static CUDA Graph tensor addresses."""
    reset_fn = getattr(static_cache, "reset", None)
    if callable(reset_fn):
        reset_fn()
        return
    if hasattr(static_cache, "key_cache") and hasattr(static_cache, "value_cache"):
        for k_buf, v_buf in zip(static_cache.key_cache, static_cache.value_cache):
            if isinstance(k_buf, torch.Tensor):
                k_buf.zero_()
            if isinstance(v_buf, torch.Tensor):
                v_buf.zero_()
    elif hasattr(static_cache, "layers"):
        for layer in static_cache.layers:
            k_buf = getattr(layer, "keys", None)
            v_buf = getattr(layer, "values", None)
            if isinstance(k_buf, torch.Tensor):
                k_buf.zero_()
            if isinstance(v_buf, torch.Tensor):
                v_buf.zero_()


def _infer_model_dtype_and_device(
    model: nn.Module,
    fallback_device: Optional[Union[torch.device, str]] = None,
) -> Tuple[torch.dtype, torch.device]:
    """Infer floating-point activation dtype and execution device of `model` (post-patching safe)."""
    found_dev: Optional[torch.device] = None
    for p in model.parameters():
        if found_dev is None:
            found_dev = p.device
        if p.is_floating_point():
            return p.dtype, (torch.device(fallback_device) if fallback_device is not None else p.device)
    for b in model.buffers():
        if found_dev is None:
            found_dev = b.device
        if b.is_floating_point():
            return b.dtype, (torch.device(fallback_device) if fallback_device is not None else b.device)
    cfg_dtype = getattr(model, "dtype", None)
    dtype = cfg_dtype if isinstance(cfg_dtype, torch.dtype) and cfg_dtype.is_floating_point else torch.bfloat16
    if fallback_device is not None:
        dev = torch.device(fallback_device)
    elif found_dev is not None:
        dev = found_dev
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return dtype, dev


def _lookup_zero_mul_module() -> Optional[Any]:
    for mod_name in ("zero_mul_bf16", "rust_backend.zero_mul_bf16"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            return mod
    pkg = __package__
    if pkg:
        mod = sys.modules.get(f"{pkg}.zero_mul_bf16")
        if mod is not None:
            return mod
    return None


def _has_active_pcie_streaming(model: nn.Module) -> bool:
    """Return `True` if any layer or global plan cache uses async host-to-device PCIe overflow streaming."""
    zm = _lookup_zero_mul_module()
    if zm is not None:
        cnt_fn = getattr(zm, "get_gpu_plan_cache_streamed_groups_count", None)
        if callable(cnt_fn):
            try:
                if int(cnt_fn()) > 0:
                    return True
            except Exception:
                pass

    if int(getattr(model, "_streamed_groups", 0) or 0) > 0:
        return True
    if int(getattr(model, "streamed_groups", 0) or 0) > 0:
        return True

    for mod in model.modules():
        stream_map = getattr(mod, "_gpu_stream_by_dev", None)
        if stream_map:
            return True
        if int(getattr(mod, "streamed_groups", 0) or 0) > 0:
            return True
        if bool(getattr(mod, "_is_pcie_streamed", False)):
            return True
    return False


def can_use_cudagraph(
    model: nn.Module,
    batch_size: int,
    device: Union[torch.device, str],
) -> bool:
    """Return `True` iff `model` can safely capture & replay a `StaticCache` `CUDAGraph` for `batch_size`."""
    dev = torch.device(device)
    b_sz = int(batch_size)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    if b_sz < 1 or b_sz > MAX_CUDAGRAPH_BATCH_SIZE:
        return False
    if model.training:
        return False
    if getattr(model, "_supports_cache_class", True) is False:
        return False

    _, accepts_cache_pos = _inspect_model_forward_caps(model)
    if not accepts_cache_pos:
        return False

    cfg = getattr(model, "config", None)
    if cfg is not None:
        if bool(getattr(cfg, "is_encoder_decoder", False)):
            return False
        attn_impl = getattr(cfg, "_attn_implementation", None)
        if attn_impl == "zero_mul_batch_invariant" and b_sz > 1:
            return False
        if attn_impl == "flash_attention_2":
            return False

    if _has_active_pcie_streaming(model):
        return False

    try:
        from transformers.cache_utils import StaticCache as _SC  # noqa: F401
    except Exception:
        return False
    return True


def _normalize_eos_ids(raw_eos: Any) -> Tuple[int, ...]:
    if raw_eos is None:
        return ()
    if isinstance(raw_eos, torch.Tensor):
        raw_eos = raw_eos.detach().cpu().reshape(-1).tolist()
    if isinstance(raw_eos, int) and not isinstance(raw_eos, bool):
        return (int(raw_eos),)
    if isinstance(raw_eos, (list, tuple, set)):
        return tuple(int(x) for x in raw_eos if x is not None)
    return ()


def _trim_and_pad_eos_cpu(
    gen_cpu: torch.Tensor,
    eos_ids: Tuple[int, ...],
    min_new_tokens: int,
    pad_token_id: int,
) -> torch.Tensor:
    """Match HuggingFace `GenerationMixin` EOS stopping & post-EOS padding semantics bit-for-bit."""
    if not eos_ids:
        return gen_cpu
    b_sz, total_steps = int(gen_cpu.shape[0]), int(gen_cpu.shape[1])
    start_chk = max(0, int(min_new_tokens))
    if start_chk >= total_steps:
        return gen_cpu

    eos_set = set(eos_ids)
    first_eos: List[Optional[int]] = [None] * b_sz
    any_hit = False
    for b in range(b_sz):
        row_list = gen_cpu[b, start_chk:].tolist()
        for rel_idx, tid in enumerate(row_list):
            if tid in eos_set:
                first_eos[b] = start_chk + rel_idx
                any_hit = True
                break

    if not any_hit:
        return gen_cpu

    out = gen_cpu.clone()
    if all(idx is not None for idx in first_eos):
        keep_steps = max((idx + 1) for idx in first_eos if idx is not None)
        out = out[:, :keep_steps]
    else:
        keep_steps = total_steps

    for b, idx in enumerate(first_eos):
        if idx is not None and (idx + 1) < keep_steps:
            out[b, idx + 1 : keep_steps] = int(pad_token_id)
    return out


# =========================================================================
# 3. Zero-Allocation Eager Greedy Fallback (CPU & PCIe Overflow Streaming)
# =========================================================================


def _greedy_next_token(
    logits: torch.Tensor,
    generated: int,
    minimum: int,
    eos_ids: Tuple[int, ...],
) -> torch.Tensor:
    """Select greedy `[B, 1]` token IDs while suppressing `eos_ids` (`-inf`) when `generated < minimum`."""
    scores = logits[:, -1:, :]
    if generated < minimum and eos_ids:
        vocab_sz = int(scores.shape[-1])
        valid_eos = [eid for eid in eos_ids if 0 <= eid < vocab_sz]
        if valid_eos:
            scores = scores.clone()
            scores[..., valid_eos] = -float("inf")
    return scores.argmax(dim=-1)


def _zero_alloc_eager_greedy_generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 64,
    min_new_tokens: int = 0,
    eos_token_id: Any = None,
    pad_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Zero-`torch.cat` greedy decode loop using `forward_with_last_logit_only` and pre-allocated buffers."""
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids [B, L], got shape {tuple(input_ids.shape)}")
    max_new = int(max_new_tokens)
    if max_new <= 0:
        return input_ids

    dev = input_ids.device
    b_sz, l_in = int(input_ids.shape[0]), int(input_ids.shape[1])
    eos_ids = _normalize_eos_ids(eos_token_id)
    eff_min_new = max(0, int(min_new_tokens))
    eff_pad = int(pad_token_id if pad_token_id is not None else (eos_ids[0] if eos_ids else 0))

    with torch.inference_mode():
        use_cache_cls = getattr(model, "_supports_cache_class", True) is not False
        cache: Any = None
        if use_cache_cls:
            try:
                from transformers.cache_utils import DynamicCache

                cache = DynamicCache()
            except Exception:
                cache = None

        full_mask_buf: Optional[torch.Tensor] = None
        if attention_mask is not None:
            full_mask_buf = torch.ones((b_sz, l_in + max_new), dtype=torch.long, device=dev)
            full_mask_buf[:, :l_in] = attention_mask.to(device=dev, dtype=torch.long)
            prefill_pos = full_mask_buf[:, :l_in].cumsum(dim=-1) - 1
            prefill_pos.masked_fill_(full_mask_buf[:, :l_in] == 0, 1)
            cur_pos = prefill_pos[:, -1:].clone()
            prefill_mask: Optional[torch.Tensor] = full_mask_buf[:, :l_in]
        else:
            prefill_pos = torch.arange(0, l_in, dtype=torch.long, device=dev).unsqueeze(0).expand(b_sz, -1)
            cur_pos = torch.full((b_sz, 1), l_in - 1, dtype=torch.long, device=dev)
            prefill_mask = None

        out = forward_with_last_logit_only(
            model,
            input_ids=input_ids,
            attention_mask=prefill_mask,
            position_ids=prefill_pos,
            past_key_values=cache,
            use_cache=True,
        )
        cache = out.past_key_values
        next_tok = _greedy_next_token(out.logits, 0, eff_min_new, eos_ids)

        gen_buf = torch.empty((b_sz, max_new), dtype=torch.long, device=dev)
        gen_buf[:, 0] = next_tok.squeeze(-1)

        track_eos = bool(eos_ids) and (eff_min_new < max_new)
        finished = torch.zeros((b_sz,), dtype=torch.bool, device=dev) if track_eos else None
        if track_eos and finished is not None and eff_min_new == 0:
            t0_1d = next_tok.squeeze(-1)
            for eid in eos_ids:
                finished |= t0_1d == eid

        actual_steps = max_new
        if track_eos and finished is not None and eff_min_new == 0 and max_new > 1 and bool(finished.all()):
            actual_steps = 1
        else:
            for step_idx in range(1, max_new):
                cur_pos.add_(1)
                step_mask = full_mask_buf[:, : l_in + step_idx] if full_mask_buf is not None else None
                out = forward_with_last_logit_only(
                    model,
                    input_ids=next_tok,
                    attention_mask=step_mask,
                    position_ids=cur_pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                next_tok = _greedy_next_token(out.logits, step_idx, eff_min_new, eos_ids)
                tok_1d = next_tok.squeeze(-1)
                gen_buf[:, step_idx] = tok_1d

                if track_eos and finished is not None and step_idx >= eff_min_new:
                    for eid in eos_ids:
                        finished |= tok_1d == eid
                    if (
                        (dev.type != "cuda")
                        or ((step_idx - eff_min_new + 1) % _EOS_SYNC_INTERVAL == 0 and (max_new - step_idx) > 2)
                    ):
                        if bool(finished.all()):
                            actual_steps = step_idx + 1
                            break

        gen_valid = gen_buf[:, :actual_steps]
        if track_eos and finished is not None and bool(finished.any()):
            trimmed_cpu = _trim_and_pad_eos_cpu(gen_valid.cpu(), eos_ids, eff_min_new, eff_pad)
            return torch.cat([input_ids, trimmed_cpu.to(dev)], dim=1)
        return torch.cat([input_ids, gen_valid], dim=1)


# =========================================================================
# 4. Static `B = 1..4` `CUDAGraph` Decode Engine (`HybridCudaGraphDecoder`)
# =========================================================================


def _round_up_cache_bucket(
    needed_len: int,
    model_config: Optional[Any] = None,
    *,
    min_bucket: int = DEFAULT_MIN_CACHE_BUCKET,
) -> int:
    bucket = max(64, int(min_bucket))
    target = max(2, int(needed_len))
    while bucket < target:
        bucket *= 2
    max_pos = getattr(model_config, "max_position_embeddings", None) if model_config is not None else None
    if isinstance(max_pos, int) and max_pos >= target:
        bucket = min(bucket, max_pos)
    return bucket


class HybridCudaGraphDecoder:
    """Reusable `StaticCache` + `torch.cuda.CUDAGraph` single-token decode engine for `batch_size in 1..4`.

    Captures the entire autoregressive decode step — including in-place GPU increments of `position_ids`
    and `cache_position`, in-place unmasking of the 4D `[B, 1, 1, max_cache_len]` additive causal mask,
    all transformer layers (`HybridResidentCodebookGroup` / `UnitRMSNorm` / `Factored2DBccbLinear` /
    resident `T4`), `lm_head`, and in-place `argmax` back into `static_input_ids` — into a single CUDA
    Graph replayed with `< 0.2 ms` total CPU launch overhead across multi-dozen-token generations.

    Automatically disables graph capture and falls back cleanly to zero-allocation eager decode whenever
    PCIe overflow auto-streaming (`streamed_groups > 0`) or CPU execution is active.
    """

    def __init__(
        self,
        model: nn.Module,
        batch_size: int = 1,
        max_cache_len: int = DEFAULT_MIN_CACHE_BUCKET,
        *,
        device: Optional[Union[torch.device, str]] = None,
        dtype: Optional[torch.dtype] = None,
        capture_on_init: bool = True,
    ) -> None:
        b_sz = int(batch_size)
        if b_sz < 1 or b_sz > MAX_CUDAGRAPH_BATCH_SIZE:
            raise ValueError(f"HybridCudaGraphDecoder supports batch_size in 1..{MAX_CUDAGRAPH_BATCH_SIZE}, got {b_sz}")
        max_len = int(max_cache_len)
        if max_len < 4:
            raise ValueError(f"max_cache_len must be >= 4, got {max_len}")

        inferred_dtype, inferred_dev = _infer_model_dtype_and_device(model, fallback_device=device)
        self._model_ref: weakref.ReferenceType[nn.Module] = weakref.ref(model)
        self.batch_size: int = b_sz
        self.max_cache_len: int = max_len
        self.device: torch.device = inferred_dev
        self.dtype: torch.dtype = inferred_dtype if dtype is None else dtype
        self.min_val: float = float(torch.finfo(self.dtype).min)

        self._capture_stream: Optional[torch.cuda.Stream] = None
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self.static_cache: Optional[Any] = None
        self.replay_count: int = 0
        self.capture_disabled_reason: Optional[str] = None

        with torch.inference_mode():
            self.static_input_ids = torch.zeros((self.batch_size, 1), dtype=torch.long, device=self.device)
            self.static_position_ids = torch.zeros((self.batch_size, 1), dtype=torch.long, device=self.device)
            self.static_cache_position = torch.zeros((1,), dtype=torch.long, device=self.device)
            self.static_causal_mask = torch.full(
                (self.batch_size, 1, 1, self.max_cache_len),
                self.min_val,
                dtype=self.dtype,
                device=self.device,
            )
            self._eos_bias_scalar = torch.zeros((1,), dtype=torch.float32, device=self.device)
            self._static_eos_mask: Optional[torch.Tensor] = None
            if getattr(model, "_supports_cache_class", True) is not False and hasattr(model, "config"):
                try:
                    self.static_cache = create_static_cache(
                        config=model.config,
                        batch_size=self.batch_size,
                        max_cache_len=self.max_cache_len,
                        device=self.device,
                        dtype=self.dtype,
                    )
                except Exception as exc:
                    self.static_cache = None
                    self.capture_disabled_reason = f"static_cache_unavailable:{type(exc).__name__}"

        if capture_on_init:
            self._try_capture(model)

    @property
    def is_captured(self) -> bool:
        return self._graph is not None

    def _require_model(self) -> nn.Module:
        model = self._model_ref()
        if model is None:
            raise RuntimeError("Parent model of HybridCudaGraphDecoder has already been garbage-collected")
        return model

    def _decode_step_impl(self, model: nn.Module) -> None:
        self.static_position_ids.add_(1)
        self.static_cache_position.add_(1)
        self.static_causal_mask.index_fill_(3, self.static_cache_position, 0.0)
        out = forward_with_last_logit_only(
            model,
            input_ids=self.static_input_ids,
            attention_mask=self.static_causal_mask,
            position_ids=self.static_position_ids,
            past_key_values=self.static_cache,
            cache_position=self.static_cache_position,
            use_cache=True,
        )
        last_logits = out.logits[:, -1, :]
        if self._static_eos_mask is None and not (
            hasattr(torch.cuda, "is_current_stream_capturing")
            and torch.cuda.is_current_stream_capturing()
        ):
            vocab_sz = int(last_logits.shape[-1])
            if vocab_sz > 0:
                self._static_eos_mask = torch.zeros(
                    (1, vocab_sz), dtype=torch.float32, device=self.device
                )
        if self._static_eos_mask is not None:
            scored = last_logits.float() + self._static_eos_mask * self._eos_bias_scalar
            torch.argmax(scored, dim=-1, keepdim=True, out=self.static_input_ids)
        else:
            torch.argmax(last_logits, dim=-1, keepdim=True, out=self.static_input_ids)

    def _try_capture(self, model: nn.Module) -> bool:
        if self.static_cache is None:
            if self.capture_disabled_reason is None:
                self.capture_disabled_reason = "no_static_cache"
            return False
        if not can_use_cudagraph(model, self.batch_size, self.device):
            self.capture_disabled_reason = (
                "pcie_overflow_streaming" if _has_active_pcie_streaming(model) else "ineligible_device_or_config"
            )
            return False

        with torch.inference_mode():
            caller_stream = torch.cuda.current_stream(self.device)
            capture_stream = torch.cuda.Stream(device=self.device)
            capture_stream.wait_stream(caller_stream)
            try:
                with torch.cuda.stream(capture_stream):
                    for _ in range(3):
                        self.static_input_ids.zero_()
                        self.static_position_ids.fill_(1)
                        self.static_cache_position.fill_(1)
                        self.static_causal_mask.fill_(self.min_val)
                        self.static_causal_mask[:, :, :, :2].zero_()
                        self._decode_step_impl(model)

                # Re-verify after warmup in case lazy GPU upload spilled an overflow layer to PCIe streaming!
                if _has_active_pcie_streaming(model):
                    caller_stream.wait_stream(capture_stream)
                    torch.cuda.synchronize(self.device)
                    _reset_static_cache_inplace(self.static_cache)
                    self._graph = None
                    self.capture_disabled_reason = "pcie_overflow_streaming_post_warmup"
                    return False

                graph = torch.cuda.CUDAGraph()
                self.static_input_ids.zero_()
                self.static_position_ids.fill_(1)
                self.static_cache_position.fill_(1)
                self.static_causal_mask.fill_(self.min_val)
                self.static_causal_mask[:, :, :, :2].zero_()
                self._eos_bias_scalar.zero_()
                with torch.cuda.graph(graph, stream=capture_stream):
                    self._decode_step_impl(model)

                caller_stream.wait_stream(capture_stream)
                torch.cuda.synchronize(self.device)
                _reset_static_cache_inplace(self.static_cache)
                self._capture_stream = capture_stream
                self._graph = graph
                self.capture_disabled_reason = None
                return True
            except Exception as exc:
                try:
                    caller_stream.wait_stream(capture_stream)
                    torch.cuda.synchronize(self.device)
                    _reset_static_cache_inplace(self.static_cache)
                except Exception:
                    pass
                self._graph = None
                self._capture_stream = None
                self.capture_disabled_reason = f"capture_exception:{type(exc).__name__}"
                return False

    def close(self) -> None:
        """Release captured `CUDAGraph` and `StaticCache` buffers."""
        self._graph = None
        self._capture_stream = None
        self.static_cache = None
        self._static_eos_mask = None

    def prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        min_new_tokens: int = 0,
        eos_token_id: Any = None,
    ) -> torch.Tensor:
        """Run last-logit-only prefill into `StaticCache`, arm static decode state, and return `tok0` (`[B, 1]`)."""
        model = self._require_model()
        if self.static_cache is None:
            raise RuntimeError("StaticCache is unavailable on this HybridCudaGraphDecoder instance")
        if input_ids.ndim != 2 or int(input_ids.shape[0]) != self.batch_size:
            raise ValueError(
                f"Expected input_ids of shape [{self.batch_size}, L], got {tuple(input_ids.shape)}"
            )
        l_in = int(input_ids.shape[1])
        if l_in < 1 or l_in > self.max_cache_len:
            raise ValueError(f"Prompt length {l_in} out of range for max_cache_len={self.max_cache_len}")

        with torch.inference_mode():
            inp = input_ids if input_ids.device == self.device else input_ids.to(self.device)
            am = (
                None
                if attention_mask is None
                else (attention_mask if attention_mask.device == self.device else attention_mask.to(self.device))
            )
            _reset_static_cache_inplace(self.static_cache)
            prefill_cpos = torch.arange(0, l_in, dtype=torch.long, device=self.device)
            if am is not None:
                prefill_pos = am.long().cumsum(dim=-1) - 1
                prefill_pos.masked_fill_(am == 0, 1)
            else:
                prefill_pos = prefill_cpos.unsqueeze(0).expand(self.batch_size, -1)

            out = forward_with_last_logit_only(
                model,
                input_ids=inp,
                attention_mask=am,
                position_ids=prefill_pos,
                past_key_values=self.static_cache,
                cache_position=prefill_cpos,
                use_cache=True,
            )
            tok0 = _greedy_next_token(
                out.logits,
                0,
                max(0, int(min_new_tokens)),
                _normalize_eos_ids(eos_token_id),
            )

            self.static_input_ids.copy_(tok0)
            self.static_position_ids.copy_(prefill_pos[:, -1:])
            self.static_cache_position.fill_(l_in - 1)
            self.static_causal_mask.fill_(self.min_val)
            if am is None:
                self.static_causal_mask[:, :, :, :l_in].zero_()
            else:
                self.static_causal_mask[:, :, :, :l_in].masked_fill_((am != 0)[:, None, None, :], 0.0)
            return tok0

    def prefill_with_shared_prefix(
        self,
        prepared_prefix: Any,
        q_input_ids: torch.Tensor,
        full_mask_2d: torch.Tensor,
        q_position_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Populate `StaticCache` from `PreparedSharedPrefix`, prefill `q_input_ids`, and return `(tok0, first_logits_gpu)`."""
        model = self._require_model()
        if self.static_cache is None:
            raise RuntimeError("StaticCache is unavailable on this HybridCudaGraphDecoder instance")
        l_prefix = int(prepared_prefix.prefix_len)
        max_q_len = int(q_input_ids.shape[1])
        init_len = l_prefix + max_q_len
        if int(q_input_ids.shape[0]) != self.batch_size or init_len > self.max_cache_len:
            raise ValueError(
                f"Incompatible shared-prefix batch={q_input_ids.shape[0]} or init_len={init_len} > {self.max_cache_len}"
            )

        with torch.inference_mode():
            _reset_static_cache_inplace(self.static_cache)
            if l_prefix > 0:
                pref_cpos = torch.arange(0, l_prefix, dtype=torch.long, device=self.device)
                ckw = {"cache_position": pref_cpos}
                for layer_idx, (k_t, v_t) in enumerate(
                    zip(prepared_prefix.key_tensors, prepared_prefix.value_tensors)
                ):
                    k_exp = k_t.to(device=self.device, dtype=self.dtype).expand(self.batch_size, -1, -1, -1).contiguous()
                    v_exp = v_t.to(device=self.device, dtype=self.dtype).expand(self.batch_size, -1, -1, -1).contiguous()
                    self.static_cache.update(k_exp, v_exp, layer_idx, cache_kwargs=ckw)

            q_cpos = torch.arange(l_prefix, init_len, dtype=torch.long, device=self.device)
            mask_init = full_mask_2d[:, :init_len]
            out = forward_with_last_logit_only(
                model,
                input_ids=q_input_ids,
                attention_mask=mask_init,
                position_ids=q_position_ids,
                past_key_values=self.static_cache,
                cache_position=q_cpos,
                use_cache=True,
            )
            first_logits_gpu = out.logits[:, -1, :].detach().clone()
            tok0 = first_logits_gpu.argmax(dim=-1, keepdim=True)

            self.static_input_ids.copy_(tok0)
            self.static_position_ids.copy_(q_position_ids[:, -1:])
            self.static_cache_position.fill_(init_len - 1)
            self.static_causal_mask.fill_(self.min_val)
            self.static_causal_mask[:, :, :, :init_len].masked_fill_((mask_init != 0)[:, None, None, :], 0.0)
            return tok0, first_logits_gpu

    def step(self) -> torch.Tensor:
        """Execute one autoregressive decode step (`CUDAGraph.replay()` when captured) and return `[B, 1]` token IDs."""
        with torch.inference_mode():
            if self._graph is not None and not _has_active_pcie_streaming(self._require_model()):
                self._graph.replay()
                self.replay_count += 1
            else:
                self._decode_step_impl(self._require_model())
            return self.static_input_ids

    def decode_n_steps(
        self,
        num_steps: int,
        *,
        out_buffer: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Replay `num_steps` greedy decode steps back-to-back on GPU with zero host synchronizations."""
        steps = int(num_steps)
        if steps < 0:
            raise ValueError(f"num_steps must be >= 0, got {steps}")
        if out_buffer is None:
            out_buffer = torch.empty((self.batch_size, steps), dtype=torch.long, device=self.device)
        if steps == 0:
            return out_buffer

        model = self._require_model()
        use_graph = (self._graph is not None) and (not _has_active_pcie_streaming(model))
        with torch.inference_mode():
            if use_graph:
                assert self._graph is not None
                src_1d = self.static_input_ids.squeeze(-1)
                for idx in range(steps):
                    self._graph.replay()
                    self.replay_count += 1
                    out_buffer[:, idx] = src_1d
            else:
                src_1d = self.static_input_ids.squeeze(-1)
                for idx in range(steps):
                    self._decode_step_impl(model)
                    out_buffer[:, idx] = src_1d
        return out_buffer

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 64,
        min_new_tokens: int = 0,
        eos_token_id: Any = None,
        pad_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate up to `max_new_tokens` greedy tokens matching HuggingFace `model.generate` bit-for-bit."""
        model = self._require_model()
        max_new = int(max_new_tokens)
        if max_new <= 0:
            return input_ids

        l_in = int(input_ids.shape[1])
        outer_inf = torch.is_inference_mode_enabled()

        if (
            self._graph is None
            or self.static_cache is None
            or (l_in + max_new) > self.max_cache_len
            or _has_active_pcie_streaming(model)
        ):
            res = _zero_alloc_eager_greedy_generate(
                model,
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                min_new_tokens=min_new_tokens,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )
            return res if outer_inf else res.clone()

        eos_ids = _normalize_eos_ids(eos_token_id)
        eff_min_new = max(0, int(min_new_tokens))
        eff_pad = int(pad_token_id if pad_token_id is not None else (eos_ids[0] if eos_ids else 0))
        track_eos = bool(eos_ids) and (eff_min_new < max_new)

        with torch.inference_mode():
            inp_dev = input_ids if input_ids.device == self.device else input_ids.to(self.device)
            tok0 = self.prefill(
                inp_dev,
                attention_mask=attention_mask,
                min_new_tokens=eff_min_new,
                eos_token_id=eos_ids,
            )
            gen_gpu = torch.empty((self.batch_size, max_new), dtype=torch.long, device=self.device)
            gen_gpu[:, 0] = tok0.squeeze(-1)

            valid_eos: List[int] = []
            if eos_ids and self._static_eos_mask is not None:
                vocab_sz = int(self._static_eos_mask.shape[-1])
                valid_eos = [eid for eid in eos_ids if 0 <= eid < vocab_sz]
            suppress_eos_in_graph = bool(valid_eos) and (eff_min_new > 1) and (max_new > 1)

            if not track_eos and not suppress_eos_in_graph:
                self._eos_bias_scalar.zero_()
                if max_new > 1:
                    self.decode_n_steps(max_new - 1, out_buffer=gen_gpu[:, 1:])
                out_full = torch.cat([inp_dev, gen_gpu], dim=1)
                if out_full.device != input_ids.device:
                    out_full = out_full.to(input_ids.device)
                return out_full if outer_inf else out_full.clone()

            finished_gpu: Optional[torch.Tensor] = (
                torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
                if track_eos
                else None
            )
            if track_eos and finished_gpu is not None and eff_min_new == 0:
                t0_1d = tok0.squeeze(-1)
                for eid in eos_ids:
                    finished_gpu |= t0_1d == eid
                if max_new > 1 and bool(finished_gpu.all()):
                    trimmed_cpu = _trim_and_pad_eos_cpu(gen_gpu[:, :1].cpu(), eos_ids, eff_min_new, eff_pad)
                    out_full = torch.cat([inp_dev, trimmed_cpu.to(self.device)], dim=1)
                    if out_full.device != input_ids.device:
                        out_full = out_full.to(input_ids.device)
                    return out_full if outer_inf else out_full.clone()

            if suppress_eos_in_graph and self._static_eos_mask is not None:
                self._static_eos_mask.zero_()
                self._static_eos_mask[:, valid_eos] = 1.0
                if eff_min_new > 1:
                    self._eos_bias_scalar.fill_(-1e30)
                else:
                    self._eos_bias_scalar.zero_()
            else:
                self._eos_bias_scalar.zero_()

            actual_steps = max_new
            assert self._graph is not None
            src_1d = self.static_input_ids.squeeze(-1)
            try:
                for step_idx in range(1, max_new):
                    if suppress_eos_in_graph and step_idx == eff_min_new:
                        self._eos_bias_scalar.zero_()
                    self._graph.replay()
                    self.replay_count += 1
                    gen_gpu[:, step_idx] = src_1d
                    if track_eos and finished_gpu is not None and step_idx >= eff_min_new:
                        for eid in eos_ids:
                            finished_gpu |= src_1d == eid
                        if (step_idx - eff_min_new + 1) % _EOS_SYNC_INTERVAL == 0 and (max_new - step_idx) > 2:
                            if bool(finished_gpu.all()):
                                actual_steps = step_idx + 1
                                break
            finally:
                self._eos_bias_scalar.zero_()

            gen_valid = gen_gpu[:, :actual_steps]
            if track_eos and finished_gpu is not None and bool(finished_gpu.any()):
                trimmed_cpu = _trim_and_pad_eos_cpu(gen_valid.cpu(), eos_ids, eff_min_new, eff_pad)
                out_full = torch.cat([inp_dev, trimmed_cpu.to(self.device)], dim=1)
            else:
                out_full = torch.cat([inp_dev, gen_valid], dim=1)

            if out_full.device != input_ids.device:
                out_full = out_full.to(input_ids.device)
            return out_full if outer_inf else out_full.clone()


# =========================================================================
# 5. Model-Resident Decoder Registry & Transparent `model.generate` Wrapper
# =========================================================================


def get_or_create_cudagraph_decoder(
    model: nn.Module,
    batch_size: int,
    needed_cache_len: int,
    *,
    device: Optional[Union[torch.device, str]] = None,
    min_bucket: int = DEFAULT_MIN_CACHE_BUCKET,
    max_cudagraph_cache_len: int = DEFAULT_MAX_CUDAGRAPH_CACHE_LEN,
) -> Optional[HybridCudaGraphDecoder]:
    """Return a cached `HybridCudaGraphDecoder` on `model._hybrid_cg_decoders` for `(batch_size, bucket_len)`."""
    b_sz = int(batch_size)
    needed = int(needed_cache_len)
    if b_sz < 1 or b_sz > MAX_CUDAGRAPH_BATCH_SIZE or needed > int(max_cudagraph_cache_len):
        return None

    _, eff_dev = _infer_model_dtype_and_device(model, fallback_device=device)
    if not can_use_cudagraph(model, b_sz, eff_dev):
        return None

    registry: Optional[Dict[int, HybridCudaGraphDecoder]] = model.__dict__.get("_hybrid_cg_decoders")
    if registry is None:
        registry = {}
        model.__dict__["_hybrid_cg_decoders"] = registry
        _TRACKED_MODELS_WITH_DECODERS.add(model)

    existing = registry.get(b_sz)
    if existing is not None:
        if (
            existing.is_captured
            and existing.device == eff_dev
            and existing.max_cache_len >= needed
        ):
            return existing
        existing.close()
        registry.pop(b_sz, None)

    bucket_len = _round_up_cache_bucket(
        needed, getattr(model, "config", None), min_bucket=min_bucket
    )
    if bucket_len > int(max_cudagraph_cache_len):
        bucket_len = max(needed, int(max_cudagraph_cache_len))

    dec = HybridCudaGraphDecoder(
        model,
        batch_size=b_sz,
        max_cache_len=bucket_len,
        device=eff_dev,
        capture_on_init=True,
    )
    if not dec.is_captured:
        dec.close()
        return None
    registry[b_sz] = dec
    return dec


def clear_model_cudagraph_decoders(model: nn.Module) -> int:
    """Release all cached `HybridCudaGraphDecoder` instances attached to `model`."""
    registry: Optional[Dict[int, HybridCudaGraphDecoder]] = model.__dict__.pop("_hybrid_cg_decoders", None)
    if not registry:
        return 0
    cnt = len(registry)
    for dec in registry.values():
        dec.close()
    registry.clear()
    return cnt


def clear_all_cudagraph_decoders() -> int:
    """Release cached `HybridCudaGraphDecoder` instances across all tracked models."""
    total = 0
    for model in list(_TRACKED_MODELS_WITH_DECODERS):
        total += clear_model_cudagraph_decoders(model)
    _TRACKED_MODELS_WITH_DECODERS.clear()
    return total


_FAST_GENERATE_ALLOWED_KWARGS = frozenset(
    {
        "inputs",
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "min_new_tokens",
        "max_length",
        "min_length",
        "do_sample",
        "use_cache",
        "pad_token_id",
        "eos_token_id",
        "bos_token_id",
        "num_beams",
        "num_return_sequences",
        "return_dict_in_generate",
        "output_scores",
        "output_logits",
        "output_attentions",
        "output_hidden_states",
        "logits_processor",
        "stopping_criteria",
        "streamer",
        "assistant_model",
        "generation_config",
    }
)


def _gen_cfg_has_nontrivial_processors(gen_cfg: Any) -> bool:
    if gen_cfg is None:
        return False
    for float_one_attr in ("repetition_penalty", "encoder_repetition_penalty"):
        val = getattr(gen_cfg, float_one_attr, None)
        if val is not None and float(val) != 1.0:
            return True
    for int_zero_attr in ("no_repeat_ngram_size", "encoder_no_repeat_ngram_size"):
        val = getattr(gen_cfg, int_zero_attr, None)
        if val is not None and int(val) != 0:
            return True
    for none_attr in (
        "bad_words_ids",
        "force_words_ids",
        "forced_bos_token_id",
        "forced_eos_token_id",
        "suppress_tokens",
        "begin_suppress_tokens",
        "sequence_bias",
        "exponential_decay_length_penalty",
        "guidance_scale",
        "watermarking_config",
        "stop_strings",
        "max_time",
        "constraints",
    ):
        if getattr(gen_cfg, none_attr, None) is not None:
            return True
    div_pen = getattr(gen_cfg, "diversity_penalty", None)
    if div_pen is not None and float(div_pen) != 0.0:
        return True
    if bool(getattr(gen_cfg, "token_healing", False)):
        return True
    return False


def install_hybrid_fast_generate(
    model: nn.Module,
    *,
    max_cudagraph_cache_len: int = DEFAULT_MAX_CUDAGRAPH_CACHE_LEN,
) -> nn.Module:
    """Install a transparent `model.generate` fastpath using `HybridCudaGraphDecoder` for `B in 1..4` greedy calls.

    Seamlessly delegates to `orig_generate` for sampling (`do_sample=True`), beam search (`num_beams > 1`),
    `B > 4`, custom `logits_processor` / `stopping_criteria` / `streamer`, `return_dict_in_generate=True`,
    non-CUDA inputs, or whenever PCIe overflow plan streaming (`streamed_groups > 0`) is active.
    """
    if bool(model.__dict__.get("_hybrid_fast_generate_installed", False)):
        return model
    if not hasattr(model, "generate"):
        return model

    had_instance_generate = "generate" in model.__dict__
    orig_instance_generate = model.__dict__.get("generate")
    orig_class_generate: Callable[..., Any] = getattr(type(model), "generate")

    def _call_orig(self_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if had_instance_generate and callable(orig_instance_generate):
            return orig_instance_generate(*args, **kwargs)
        return orig_class_generate(self_mod, *args, **kwargs)

    def _hybrid_fast_generate(self_mod: nn.Module, *args: Any, **kwargs: Any) -> Any:
        if len(args) > 1 and any(a is not None for a in args[1:]):
            return _call_orig(self_mod, args, kwargs)
        if not set(kwargs.keys()).issubset(_FAST_GENERATE_ALLOWED_KWARGS):
            return _call_orig(self_mod, args, kwargs)

        input_ids: Any = None
        if len(args) >= 1 and args[0] is not None:
            if kwargs.get("input_ids") is not None or kwargs.get("inputs") is not None:
                return _call_orig(self_mod, args, kwargs)
            input_ids = args[0]
        elif kwargs.get("input_ids") is not None:
            input_ids = kwargs["input_ids"]
        elif kwargs.get("inputs") is not None:
            input_ids = kwargs["inputs"]

        if (
            not isinstance(input_ids, torch.Tensor)
            or input_ids.ndim != 2
            or input_ids.dtype not in (torch.int64, torch.int32)
            or not input_ids.is_cuda
        ):
            return _call_orig(self_mod, args, kwargs)

        b_sz, l_in = int(input_ids.shape[0]), int(input_ids.shape[1])
        if b_sz < 1 or b_sz > MAX_CUDAGRAPH_BATCH_SIZE or l_in < 1:
            return _call_orig(self_mod, args, kwargs)

        gen_cfg = kwargs.get("generation_config")
        if gen_cfg is None:
            gen_cfg = getattr(self_mod, "generation_config", None)

        use_cache = kwargs.get("use_cache", getattr(gen_cfg, "use_cache", True))
        if use_cache is False:
            return _call_orig(self_mod, args, kwargs)

        do_sample = kwargs.get("do_sample", getattr(gen_cfg, "do_sample", False))
        if bool(do_sample):
            return _call_orig(self_mod, args, kwargs)

        num_beams = kwargs.get("num_beams", getattr(gen_cfg, "num_beams", 1))
        if num_beams is not None and int(num_beams) != 1:
            return _call_orig(self_mod, args, kwargs)

        num_ret = kwargs.get("num_return_sequences", getattr(gen_cfg, "num_return_sequences", 1))
        if num_ret is not None and int(num_ret) != 1:
            return _call_orig(self_mod, args, kwargs)

        for flag_nm in (
            "return_dict_in_generate",
            "output_scores",
            "output_logits",
            "output_attentions",
            "output_hidden_states",
        ):
            if bool(kwargs.get(flag_nm, getattr(gen_cfg, flag_nm, False))):
                return _call_orig(self_mod, args, kwargs)

        for obj_nm in ("logits_processor", "stopping_criteria", "streamer", "assistant_model"):
            val = kwargs.get(obj_nm)
            if val is not None and (not isinstance(val, (list, tuple)) or len(val) > 0):
                return _call_orig(self_mod, args, kwargs)

        if _gen_cfg_has_nontrivial_processors(gen_cfg):
            return _call_orig(self_mod, args, kwargs)

        attn_mask = kwargs.get("attention_mask")
        if attn_mask is not None:
            if not isinstance(attn_mask, torch.Tensor) or attn_mask.ndim != 2 or tuple(attn_mask.shape) != (b_sz, l_in):
                return _call_orig(self_mod, args, kwargs)
            if not bool((attn_mask[:, -1] != 0).all()):
                return _call_orig(self_mod, args, kwargs)

        if kwargs.get("max_new_tokens") is not None:
            max_new = int(kwargs["max_new_tokens"])
        elif kwargs.get("max_length") is not None:
            max_new = int(kwargs["max_length"]) - l_in
        elif getattr(gen_cfg, "max_new_tokens", None) is not None:
            max_new = int(gen_cfg.max_new_tokens)
        else:
            cfg_max_len = int(getattr(gen_cfg, "max_length", 20) or 20)
            max_new = cfg_max_len - l_in

        if max_new <= 0:
            return _call_orig(self_mod, args, kwargs)

        model_gen_cfg = getattr(self_mod, "generation_config", None)
        model_cfg = getattr(self_mod, "config", None)
        raw_min_val: Any = None
        is_min_length = False
        if kwargs.get("min_new_tokens") is not None:
            raw_min_val = kwargs["min_new_tokens"]
        elif kwargs.get("min_length") is not None:
            raw_min_val = kwargs["min_length"]
            is_min_length = True
        elif getattr(gen_cfg, "min_new_tokens", None) is not None:
            raw_min_val = getattr(gen_cfg, "min_new_tokens")
        elif getattr(gen_cfg, "min_length", None) is not None:
            raw_min_val = getattr(gen_cfg, "min_length")
            is_min_length = True
        elif kwargs.get("generation_config") is None and getattr(model_gen_cfg, "min_new_tokens", None) is not None:
            raw_min_val = getattr(model_gen_cfg, "min_new_tokens")
        elif kwargs.get("generation_config") is None and getattr(model_gen_cfg, "min_length", None) is not None:
            raw_min_val = getattr(model_gen_cfg, "min_length")
            is_min_length = True
        elif gen_cfg is None and getattr(model_cfg, "min_new_tokens", None) is not None:
            raw_min_val = getattr(model_cfg, "min_new_tokens")
        elif gen_cfg is None and getattr(model_cfg, "min_length", None) is not None:
            raw_min_val = getattr(model_cfg, "min_length")
            is_min_length = True

        if raw_min_val is None:
            min_new = 0
        elif not isinstance(raw_min_val, int) or isinstance(raw_min_val, bool) or int(raw_min_val) < 0:
            return _call_orig(self_mod, args, kwargs)
        else:
            min_new = max(0, int(raw_min_val) - l_in) if is_min_length else int(raw_min_val)

        needed_len = l_in + max_new
        if needed_len > int(max_cudagraph_cache_len):
            return _call_orig(self_mod, args, kwargs)

        decoder = get_or_create_cudagraph_decoder(
            self_mod,
            batch_size=b_sz,
            needed_cache_len=needed_len,
            device=input_ids.device,
            max_cudagraph_cache_len=max_cudagraph_cache_len,
        )
        if decoder is None or not decoder.is_captured:
            return _call_orig(self_mod, args, kwargs)

        model_cfg = getattr(self_mod, "config", None)
        raw_eos = kwargs.get(
            "eos_token_id",
            getattr(gen_cfg, "eos_token_id", getattr(model_cfg, "eos_token_id", None)),
        )
        raw_pad = kwargs.get(
            "pad_token_id",
            getattr(gen_cfg, "pad_token_id", getattr(model_cfg, "pad_token_id", None)),
        )
        eos_ids = _normalize_eos_ids(raw_eos)
        pad_id = int(raw_pad) if raw_pad is not None else (eos_ids[0] if eos_ids else 0)

        return decoder.generate(
            input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new,
            min_new_tokens=min_new,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
        )

    model.__dict__["_hybrid_orig_instance_generate"] = (had_instance_generate, orig_instance_generate)
    model.__dict__["generate"] = types.MethodType(_hybrid_fast_generate, model)
    model.__dict__["_hybrid_fast_generate_installed"] = True
    return model


install_cudagraph_generate_fastpath = install_hybrid_fast_generate


def uninstall_hybrid_fast_generate(model: nn.Module) -> nn.Module:
    """Restore original `model.generate` and free any cached `HybridCudaGraphDecoder` instances on `model`."""
    if bool(model.__dict__.pop("_hybrid_fast_generate_installed", False)):
        saved = model.__dict__.pop("_hybrid_orig_instance_generate", None)
        if saved is not None and saved[0]:
            model.__dict__["generate"] = saved[1]
        else:
            model.__dict__.pop("generate", None)
    clear_model_cudagraph_decoders(model)
    return model


# =========================================================================
# 6. Zero-Allocation Shared-Owner Prefix Preprocessing & Multi-Question Decode
# =========================================================================


class _FallbackPreparedSharedPrefix:
    """Standalone `PreparedSharedPrefix` mirror used when `_hybrid_cudagraph` is imported standalone."""

    def __init__(
        self,
        prefix_len: int,
        key_tensors: List[torch.Tensor],
        value_tensors: List[torch.Tensor],
        prep_seconds: float,
    ) -> None:
        self.prefix_len = int(prefix_len)
        self.key_tensors = key_tensors
        self.value_tensors = value_tensors
        self.prep_seconds = float(prep_seconds)

    def fork_dynamic_cache(self, batch_size: int) -> Any:
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache()
        for layer_idx, (k, v) in enumerate(zip(self.key_tensors, self.value_tensors)):
            cache.update(
                k.expand(batch_size, -1, -1, -1).contiguous(),
                v.expand(batch_size, -1, -1, -1).contiguous(),
                layer_idx,
            )
        return cache


def _extract_kv_tensors_from_past(pkv: Any) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        keys = [t.detach().clone() for t in pkv.key_cache]
        vals = [t.detach().clone() for t in pkv.value_cache]
        return keys, vals
    if hasattr(pkv, "layers"):
        keys = [ly.keys.detach().clone() for ly in pkv.layers]
        vals = [ly.values.detach().clone() for ly in pkv.layers]
        return keys, vals
    keys = [layer_kv[0].detach().clone() for layer_kv in pkv]
    vals = [layer_kv[1].detach().clone() for layer_kv in pkv]
    return keys, vals


def fast_prepare_shared_prefix(
    model: nn.Module,
    prefix_input_ids: torch.Tensor,
    *,
    prepared_cls: Optional[type] = None,
) -> Any:
    """Preprocess a shared prompt prefix `[1, L_prefix]` once without computing `[1, L_prefix - 1, V]` throwaway logits."""
    if prefix_input_ids.ndim == 1:
        prefix_input_ids = prefix_input_ids.unsqueeze(0)
    if prefix_input_ids.ndim != 2 or int(prefix_input_ids.shape[0]) != 1:
        raise ValueError(f"Expected prefix_input_ids of shape [1, L_prefix], got {tuple(prefix_input_ids.shape)}")

    dev = prefix_input_ids.device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = forward_with_last_logit_only(model, input_ids=prefix_input_ids, use_cache=True)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    prep_s = time.perf_counter() - t0

    keys, vals = _extract_kv_tensors_from_past(out.past_key_values)
    cls_to_use = prepared_cls
    if cls_to_use is None:
        zm = _lookup_zero_mul_module()
        cls_to_use = getattr(zm, "PreparedSharedPrefix", None) if zm is not None else None
    if cls_to_use is None:
        cls_to_use = _FallbackPreparedSharedPrefix
    return cls_to_use(int(prefix_input_ids.shape[1]), keys, vals, prep_s)


def fast_answer_questions_shared_owner(
    model: nn.Module,
    tokenizer: Any,
    shared_context: str,
    questions: Sequence[str],
    *,
    max_new_tokens: int = 20,
    device: Optional[Union[torch.device, str]] = None,
    prepared_prefix: Optional[Any] = None,
    use_cudagraph: bool = True,
) -> Dict[str, Any]:
    """Zero-allocation shared-owner multi-question runner with last-token-only prefill & single-sync output transfer.

    Optimizations over naive autoregressive multi-question loops:
      1. Evaluates `shared_context` once via `fast_prepare_shared_prefix` (`logits_to_keep=1`, skipping
         throwaway `[1, L_prefix - 1, V]` prompt vocabulary projections) and skips re-tokenizing
         `shared_context` completely whenever `prepared_prefix` is supplied.
      2. Assembles left-padded question suffixes and pre-allocates `full_mask_buf`
         (`[Q, L_prefix + max_q_len + max_new_tokens]`) once before timing (`0` `torch.cat` allocations
         across all decode steps).
      3. Evaluates step-0 question suffix prefill via `forward_with_last_logit_only` (`[Q, 1, V]` logits)
         and accumulates all `max_new_tokens` greedy IDs inside one pre-allocated GPU tensor `generated_ids`
         with a single end-of-run `.cpu()` transfer (`0` mid-loop GPU-to-CPU stalls).
      4. When `1 <= Q <= 4` on CUDA (and either a `Q`-batch `HybridCudaGraphDecoder` is already warm or
         `max_new_tokens >= 8`), executes all `max_new_tokens - 1` decode steps via `CUDAGraph.replay()`.
    """
    if not questions:
        raise ValueError("questions must contain at least 1 question string")
    max_new = int(max_new_tokens)
    if max_new <= 0:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new}")

    _, dev = _infer_model_dtype_and_device(model, fallback_device=device)

    if prepared_prefix is None:
        prefix_ids = tokenizer(shared_context, add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
        prepared_prefix = fast_prepare_shared_prefix(model, prefix_ids)
        prefix_prep_s = float(prepared_prefix.prep_seconds)
    else:
        prefix_prep_s = 0.0
    l_prefix = int(prepared_prefix.prefix_len)

    q_count = len(questions)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    raw_q_ids = [
        tokenizer(q, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        for q in questions
    ]
    q_lens = [int(t.numel()) for t in raw_q_ids]
    if any(ln == 0 for ln in q_lens):
        raise ValueError("Every question suffix must tokenize to at least 1 token")
    max_q_len = max(q_lens)

    init_len = l_prefix + max_q_len
    total_cap = init_len + max_new

    # Assemble left-padded batch & full zero-allocation mask on CPU in one contiguous block before H2D copy
    q_batch_cpu = torch.full((q_count, max_q_len), pad_id, dtype=torch.long)
    full_mask_cpu = torch.zeros((q_count, total_cap), dtype=torch.long)
    if l_prefix > 0:
        full_mask_cpu[:, :l_prefix] = 1
    for idx, tids in enumerate(raw_q_ids):
        ln = q_lens[idx]
        start_col = max_q_len - ln
        q_batch_cpu[idx, start_col:] = tids
        full_mask_cpu[idx, l_prefix + start_col : init_len] = 1

    q_batch = q_batch_cpu.to(dev)
    full_mask_buf = full_mask_cpu.to(dev)
    q_mask_view = full_mask_buf[:, l_prefix:init_len]
    q_pos_ids = (q_mask_view.cumsum(dim=1) - 1).clamp(min=0) + l_prefix
    init_cur_pos = (torch.tensor(q_lens, dtype=torch.long, device=dev).unsqueeze(1) - 1) + l_prefix

    # Check whether an already-warm or profitable `B in 1..4` CUDAGraph decoder should drive the decode steps
    cg_decoder: Optional[HybridCudaGraphDecoder] = None
    if use_cudagraph and dev.type == "cuda" and 1 <= q_count <= MAX_CUDAGRAPH_BATCH_SIZE:
        existing_reg: Optional[Dict[int, HybridCudaGraphDecoder]] = model.__dict__.get("_hybrid_cg_decoders")
        has_warm = (
            existing_reg is not None
            and q_count in existing_reg
            and existing_reg[q_count].is_captured
            and existing_reg[q_count].max_cache_len >= total_cap
        )
        if has_warm or max_new >= 8:
            cg_decoder = get_or_create_cudagraph_decoder(
                model,
                batch_size=q_count,
                needed_cache_len=total_cap,
                device=dev,
            )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_q0 = time.perf_counter()

    with torch.inference_mode():
        generated_ids = torch.empty((q_count, max_new), dtype=torch.long, device=dev)

        if cg_decoder is not None and cg_decoder.is_captured:
            tok0, first_step_logits_gpu = cg_decoder.prefill_with_shared_prefix(
                prepared_prefix,
                q_batch,
                full_mask_buf,
                q_pos_ids,
            )
            generated_ids[:, 0] = tok0.squeeze(-1)
            if max_new > 1:
                cg_decoder.decode_n_steps(max_new - 1, out_buffer=generated_ids[:, 1:])
        else:
            cache = prepared_prefix.fork_dynamic_cache(q_count)
            out = forward_with_last_logit_only(
                model,
                input_ids=q_batch,
                attention_mask=full_mask_buf[:, :init_len],
                position_ids=q_pos_ids,
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            first_step_logits_gpu = out.logits[:, -1, :].detach().clone()
            next_tok = first_step_logits_gpu.argmax(dim=-1, keepdim=True)
            generated_ids[:, 0] = next_tok.squeeze(-1)
            cur_pos = init_cur_pos.clone()

            for step_idx in range(1, max_new):
                cur_len = init_len + step_idx - 1
                full_mask_buf[:, cur_len] = 1
                cur_pos.add_(1)
                out = forward_with_last_logit_only(
                    model,
                    input_ids=next_tok,
                    attention_mask=full_mask_buf[:, : cur_len + 1],
                    position_ids=cur_pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated_ids[:, step_idx] = next_tok.squeeze(-1)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    questions_decode_s = time.perf_counter() - t_q0

    # Single host-transfer point after all `max_new_tokens` GPU steps have completed
    gen_ids = generated_ids.cpu()
    first_step_logits = first_step_logits_gpu.cpu()
    answers = [tokenizer.decode(gen_ids[i], skip_special_tokens=True) for i in range(q_count)]

    return {
        "num_questions": q_count,
        "prefix_tokens": l_prefix,
        "question_suffix_max_tokens": max_q_len,
        "max_new_tokens": max_new,
        "prefix_prep_seconds": prefix_prep_s,
        "big_bite_questions_seconds": questions_decode_s,
        "total_seconds": prefix_prep_s + questions_decode_s,
        "generated_token_ids": gen_ids,
        "first_step_logits": first_step_logits,
        "answers": answers,
        "prepared_prefix": prepared_prefix,
    }


# =========================================================================
# 7. Synthetic Toy `Qwen2Config` CPU & GPU Unit Self-Tests
# =========================================================================


class _ToyCharTokenizer:
    """Deterministic `< 1 KB` byte-level toy tokenizer for zero-network `Qwen2Config` unit verification."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.bos_token_id = 1
        self.padding_side = "left"

    def __call__(
        self,
        text: Union[str, Sequence[str]],
        add_special_tokens: bool = True,
        padding: bool = False,
        return_tensors: str = "pt",
    ) -> Dict[str, torch.Tensor]:
        if return_tensors != "pt":
            raise ValueError("Toy tokenizer supports return_tensors='pt' only")
        texts = [text] if isinstance(text, str) else list(text)
        encoded: List[List[int]] = []
        for s in texts:
            toks = [3 + (b % (self.vocab_size - 4)) for b in s.encode("utf-8")]
            if add_special_tokens:
                toks = [self.bos_token_id] + toks
            if not toks:
                toks = [3]
            encoded.append(toks)
        max_len = max(len(r) for r in encoded) if padding else len(encoded[0])
        ids = torch.full((len(encoded), max_len), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(encoded), max_len), dtype=torch.long)
        for i, r in enumerate(encoded):
            ln = len(r)
            if padding and self.padding_side == "left":
                ids[i, max_len - ln :] = torch.tensor(r, dtype=torch.long)
                mask[i, max_len - ln :] = 1
            else:
                ids[i, :ln] = torch.tensor(r[:max_len], dtype=torch.long)
                mask[i, :ln] = 1
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, token_ids: Union[torch.Tensor, Sequence[int]], skip_special_tokens: bool = True) -> str:
        vals = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        chars: List[str] = []
        for v in vals:
            iv = int(v)
            if skip_special_tokens and iv in (self.pad_token_id, self.bos_token_id, self.eos_token_id):
                continue
            chars.append(chr(32 + ((iv - 3) % 95)))
        return "".join(chars)


def _reference_shared_owner_baseline(
    model: nn.Module,
    tokenizer: Any,
    shared_context: str,
    questions: Sequence[str],
    *,
    max_new_tokens: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unoptimized `torch.cat` reference oracle matching stock `answer_questions_shared_owner` semantics."""
    prefix_ids = tokenizer(shared_context, add_special_tokens=True, return_tensors="pt")["input_ids"].to(device)
    l_prefix = int(prefix_ids.shape[1])
    with torch.inference_mode():
        pref_out = model(input_ids=prefix_ids, use_cache=True)
        keys, vals = _extract_kv_tensors_from_past(pref_out.past_key_values)
        prep = _FallbackPreparedSharedPrefix(l_prefix, keys, vals, 0.0)

        q_count = len(questions)
        pad_id = int(tokenizer.pad_token_id)
        raw_q = [tokenizer(q, add_special_tokens=False, return_tensors="pt")["input_ids"][0] for q in questions]
        q_lens = [int(t.numel()) for t in raw_q]
        max_q_len = max(q_lens)

        q_batch = torch.full((q_count, max_q_len), pad_id, dtype=torch.long, device=device)
        q_mask = torch.zeros((q_count, max_q_len), dtype=torch.long, device=device)
        for i, t in enumerate(raw_q):
            ln = int(t.numel())
            q_batch[i, max_q_len - ln :] = t.to(device)
            q_mask[i, max_q_len - ln :] = 1

        full_mask = torch.cat([torch.ones((q_count, l_prefix), dtype=torch.long, device=device), q_mask], dim=1)
        q_pos = (q_mask.cumsum(dim=1) - 1).clamp(min=0) + l_prefix
        cache = prep.fork_dynamic_cache(q_count)
        out = model(
            input_ids=q_batch,
            attention_mask=full_mask,
            position_ids=q_pos,
            past_key_values=cache,
            use_cache=True,
        )
        cache = out.past_key_values
        first_logits = out.logits[:, -1, :].detach().cpu()
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cols = [next_tok]
        cur_pos = (torch.tensor(q_lens, dtype=torch.long, device=device).unsqueeze(1) - 1) + l_prefix
        for _ in range(max_new_tokens - 1):
            cur_pos = cur_pos + 1
            full_mask = torch.cat([full_mask, torch.ones((q_count, 1), dtype=torch.long, device=device)], dim=1)
            out = model(
                input_ids=next_tok,
                attention_mask=full_mask,
                position_ids=cur_pos,
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cols.append(next_tok)
        return torch.cat(cols, dim=1).cpu(), first_logits


def run_self_tests() -> None:
    """Verify `StaticCache` kwargs, `forward_with_last_logit_only`, shared-owner parity, and GPU `CUDAGraph` replay."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(2026)
    cfg = Qwen2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        initializer_range=0.12,
        attn_implementation="eager",
    )
    cpu_dev = torch.device("cpu")
    cpu_model = Qwen2ForCausalLM(cfg).to(device=cpu_dev, dtype=torch.float32).eval()
    tok = _ToyCharTokenizer(vocab_size=256)

    # 1. Verify cross-version `StaticCache` signature helper on CPU
    sc_cpu = create_static_cache(cfg, batch_size=2, max_cache_len=64, device=cpu_dev, dtype=torch.float32)
    assert sc_cpu.get_max_cache_shape() == 64
    _reset_static_cache_inplace(sc_cpu)

    # 2. Verify `forward_with_last_logit_only` (both native kwarg path AND fallback pre-hook path)
    inp_cpu = torch.randint(3, 240, (2, 11), dtype=torch.long, device=cpu_dev)
    lm_head_shapes: List[Tuple[int, ...]] = []
    spy_handle = cpu_model.lm_head.register_forward_hook(
        lambda _m, inputs, _out: lm_head_shapes.append(tuple(int(s) for s in inputs[0].shape))
    )
    try:
        with torch.inference_mode():
            ref_full = cpu_model(input_ids=inp_cpu, use_cache=True)
            lm_head_shapes.clear()
            fast_native = forward_with_last_logit_only(cpu_model, input_ids=inp_cpu, use_cache=True)
            assert lm_head_shapes == [(2, 1, 64)], f"Expected native slice (2, 1, 64), got {lm_head_shapes}"
            assert tuple(fast_native.logits.shape) == (2, 1, 256)
            assert torch.allclose(ref_full.logits[:, -1:, :], fast_native.logits, atol=1e-4, rtol=1e-4)
            assert torch.equal(ref_full.logits[:, -1:, :].argmax(dim=-1), fast_native.logits.argmax(dim=-1))

            ref_k, ref_v = _extract_kv_tensors_from_past(ref_full.past_key_values)
            nat_k, nat_v = _extract_kv_tensors_from_past(fast_native.past_key_values)
            for lk_r, lk_n, lv_r, lv_n in zip(ref_k, nat_k, ref_v, nat_v):
                assert torch.equal(lk_r, lk_n) and torch.equal(lv_r, lv_n)

            # Force `"hook"` fallback mode and verify bit-identical `(2, 1, 64)` `lm_head` output & exact KV parity
            saved_caps = cpu_model.__dict__.get("_hybrid_fwd_caps")
            cpu_model.__dict__["_hybrid_fwd_caps"] = (type(cpu_model).forward, "hook", True)
            try:
                lm_head_shapes.clear()
                fast_hook = forward_with_last_logit_only(cpu_model, input_ids=inp_cpu, use_cache=True)
                assert lm_head_shapes == [(2, 1, 64)], f"Expected hook slice (2, 1, 64), got {lm_head_shapes}"
                assert torch.equal(fast_native.logits, fast_hook.logits)
                hk_k, hk_v = _extract_kv_tensors_from_past(fast_hook.past_key_values)
                for lk_r, lk_h, lv_r, lv_h in zip(ref_k, hk_k, ref_v, hk_v):
                    assert torch.equal(lk_r, lk_h) and torch.equal(lv_r, lv_h)
            finally:
                if saved_caps is not None:
                    cpu_model.__dict__["_hybrid_fwd_caps"] = saved_caps
                else:
                    cpu_model.__dict__.pop("_hybrid_fwd_caps", None)
    finally:
        spy_handle.remove()

    # 3. Verify `fast_prepare_shared_prefix` & `fast_answer_questions_shared_owner` token + logit parity on CPU
    shared_ctx = "Shared technical document header with background equations and definitions."
    q_list = [
        "\nQ1: Short?\nA:",
        "\nQ2: A much longer second question with left padding difference?\nA:",
        "\nQ3: Medium third query?\nA:",
        "\nQ4: Fourth item?\nA:",
        "\nQ5: Fifth item to exercise Q > 4 dynamic batching?\nA:",
    ]
    ref_gen_cpu, ref_l0_cpu = _reference_shared_owner_baseline(
        cpu_model, tok, shared_ctx, q_list, max_new_tokens=10, device=cpu_dev
    )
    fast_res_cpu = fast_answer_questions_shared_owner(
        cpu_model, tok, shared_ctx, q_list, max_new_tokens=10, device=cpu_dev
    )
    assert torch.equal(ref_gen_cpu, fast_res_cpu["generated_token_ids"]), "CPU shared-owner token mismatch!"
    assert torch.allclose(ref_l0_cpu, fast_res_cpu["first_step_logits"], atol=1e-4, rtol=1e-4), (
        "CPU shared-owner step-0 logit mismatch!"
    )

    # Verify individual unpadded `stock generate` parity against CPU `HybridCudaGraphDecoder` fallback
    single_ids = tok(shared_ctx + q_list[1], return_tensors="pt")["input_ids"]
    with torch.inference_mode():
        stock_cpu_out = cpu_model.generate(
            single_ids, max_new_tokens=10, min_new_tokens=10, do_sample=False, use_cache=True, pad_token_id=0
        )
    cpu_dec = HybridCudaGraphDecoder(cpu_model, batch_size=1, max_cache_len=256, device=cpu_dev)
    assert not cpu_dec.is_captured
    dec_cpu_out = cpu_dec.generate(single_ids, max_new_tokens=10, min_new_tokens=10, pad_token_id=0)
    assert torch.equal(stock_cpu_out, dec_cpu_out), "CPU fallback decoder mismatch vs stock generate!"
    assert torch.equal(stock_cpu_out[0, single_ids.shape[1] :], fast_res_cpu["generated_token_ids"][1])
    print("[_hybrid_cudagraph] CPU unit checks PASSED (StaticCache kwargs, last-logit-only, shared-owner parity).")

    # 4. If CUDA is available, verify real `CUDAGraph` capture/replay across `SDPA` & `eager`, `B = 1..4`,
    #    left-padding, EOS early stopping, `install_hybrid_fast_generate`, and `fast_answer_questions_shared_owner`!
    if torch.cuda.is_available():
        gpu_dev = torch.device("cuda:0")
        for attn_mode in ("sdpa", "eager"):
            torch.manual_seed(4096)
            g_cfg = Qwen2Config(
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=256,
                initializer_range=0.12,
                attn_implementation=attn_mode,
            )
            g_model = Qwen2ForCausalLM(g_cfg).to(device=gpu_dev, dtype=torch.bfloat16).eval()

            # 4a. Unpadded `B = 1` & left-padded `B = 4` parity through `install_hybrid_fast_generate`
            inp_b1 = torch.randint(3, 240, (1, 14), dtype=torch.long, device=gpu_dev)
            inp_b4 = torch.randint(3, 240, (4, 16), dtype=torch.long, device=gpu_dev)
            am_b4 = torch.ones((4, 16), dtype=torch.long, device=gpu_dev)
            am_b4[0, :6] = 0
            am_b4[2, :10] = 0
            am_b4[3, :3] = 0
            inp_b4[0, :6] = 0
            inp_b4[2, :10] = 0
            inp_b4[3, :3] = 0

            with torch.inference_mode():
                ref_b1 = g_model.generate(
                    inp_b1, max_new_tokens=14, min_new_tokens=14, do_sample=False, use_cache=True, pad_token_id=0
                )
                ref_b4 = g_model.generate(
                    inp_b4,
                    attention_mask=am_b4,
                    max_new_tokens=14,
                    min_new_tokens=14,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=0,
                )
                # Force EOS match by treating one actually-emitted token from `ref_b1` as `eos_token_id`
                forced_eos = int(ref_b1[0, 14 + 5].item())
                ref_b1_eos = g_model.generate(
                    inp_b1,
                    max_new_tokens=14,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=forced_eos,
                    pad_token_id=0,
                )
                ref_q3_gen, ref_q3_l0 = _reference_shared_owner_baseline(
                    g_model, tok, shared_ctx, q_list[:3], max_new_tokens=12, device=gpu_dev
                )

            install_hybrid_fast_generate(g_model)
            with torch.inference_mode():
                cg_b1 = g_model.generate(
                    inp_b1, max_new_tokens=14, min_new_tokens=14, do_sample=False, use_cache=True, pad_token_id=0
                )
                cg_b4 = g_model.generate(
                    inp_b4,
                    attention_mask=am_b4,
                    max_new_tokens=14,
                    min_new_tokens=14,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=0,
                )
                cg_b1_eos = g_model.generate(
                    inp_b1,
                    max_new_tokens=14,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=forced_eos,
                    pad_token_id=0,
                )
                fast_q3 = fast_answer_questions_shared_owner(
                    g_model, tok, shared_ctx, q_list[:3], max_new_tokens=12, device=gpu_dev, use_cudagraph=True
                )

            assert g_model.__dict__["_hybrid_cg_decoders"][1].is_captured
            assert g_model.__dict__["_hybrid_cg_decoders"][1].replay_count > 0
            assert g_model.__dict__["_hybrid_cg_decoders"][4].is_captured
            assert g_model.__dict__["_hybrid_cg_decoders"][3].is_captured
            assert torch.equal(ref_b1, cg_b1), f"GPU CUDAGraph B=1 mismatch under {attn_mode}!"
            assert torch.equal(ref_b4, cg_b4), f"GPU CUDAGraph B=4 left-padded mismatch under {attn_mode}!"
            assert torch.equal(ref_b1_eos, cg_b1_eos), f"GPU CUDAGraph EOS-truncation mismatch under {attn_mode}!"
            assert torch.equal(ref_q3_gen, fast_q3["generated_token_ids"]), (
                f"GPU CUDAGraph shared-owner Q=3 token mismatch under {attn_mode}!"
            )
            assert torch.allclose(
                ref_q3_l0.float(), fast_q3["first_step_logits"].float(), atol=3e-2, rtol=2e-2
            ), f"GPU CUDAGraph shared-owner Q=3 first-logit mismatch under {attn_mode}!"

            # Verify automatic PCIe-streaming guard disables CUDAGraph capture & falls back cleanly
            g_model._streamed_groups = 2  # type: ignore[attr-defined]
            clear_model_cudagraph_decoders(g_model)
            assert not can_use_cudagraph(g_model, 1, gpu_dev)
            with torch.inference_mode():
                fb_b1 = g_model.generate(
                    inp_b1, max_new_tokens=14, min_new_tokens=14, do_sample=False, use_cache=True, pad_token_id=0
                )
            assert torch.equal(ref_b1, fb_b1)
            assert not g_model.__dict__.get("_hybrid_cg_decoders")

            uninstall_hybrid_fast_generate(g_model)
            del g_model

        clear_all_cudagraph_decoders()
        torch.cuda.synchronize()
        print("[_hybrid_cudagraph] GPU CUDAGraph capture/replay checks PASSED (SDPA & eager, B=1..4, EOS, Q=3).")

    # 5. Verify on-GPU `min_new_tokens` EOS suppression (`[0, 2, 2, 2] -> [0, 1, 1, 2]`) across BOTH
    #    eager (`_zero_alloc_eager_greedy_generate`) AND active `HybridCudaGraphDecoder` (`is_captured=True`)!
    eos_cfg = Qwen2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=8,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    eos_cpu_model = Qwen2ForCausalLM(eos_cfg).to(device=cpu_dev, dtype=torch.float32).eval()
    eos_head = nn.Linear(32, 8, bias=True).to(device=cpu_dev, dtype=torch.float32)
    with torch.no_grad():
        eos_head.weight.zero_()
        eos_head.bias.copy_(torch.tensor([0.0, 5.0, 10.0, -1.0, -2.0, -3.0, -4.0, -5.0]))
    eos_cpu_model.lm_head = eos_head

    inp_eos_cpu = torch.tensor([[0]], dtype=torch.long, device=cpu_dev)
    unmasked_cpu = _zero_alloc_eager_greedy_generate(
        eos_cpu_model, inp_eos_cpu, max_new_tokens=3, min_new_tokens=0, eos_token_id=None, pad_token_id=0
    )
    assert unmasked_cpu.tolist() == [[0, 2, 2, 2]], f"Expected unrestricted [[0, 2, 2, 2]], got {unmasked_cpu.tolist()}"
    eager_masked_cpu = _zero_alloc_eager_greedy_generate(
        eos_cpu_model, inp_eos_cpu, max_new_tokens=3, min_new_tokens=2, eos_token_id=2, pad_token_id=0
    )
    assert eager_masked_cpu.tolist() == [[0, 1, 1, 2]], (
        f"Expected CPU eager min_new_tokens=2 [[0, 1, 1, 2]], got {eager_masked_cpu.tolist()}"
    )

    if torch.cuda.is_available():
        gpu_dev = torch.device("cuda:0")
        eos_gpu_model = eos_cpu_model.to(device=gpu_dev, dtype=torch.bfloat16).eval()
        inp_eos_gpu = torch.tensor([[0]], dtype=torch.long, device=gpu_dev)

        eager_masked_gpu = _zero_alloc_eager_greedy_generate(
            eos_gpu_model,
            inp_eos_gpu,
            max_new_tokens=3,
            min_new_tokens=2,
            eos_token_id=torch.tensor([2], device=gpu_dev),
            pad_token_id=0,
        )
        assert eager_masked_gpu.tolist() == [[0, 1, 1, 2]], (
            f"Expected GPU eager min_new_tokens=2 [[0, 1, 1, 2]], got {eager_masked_gpu.tolist()}"
        )

        install_hybrid_fast_generate(eos_gpu_model)
        with torch.inference_mode():
            cg_unmasked = eos_gpu_model.generate(
                inp_eos_gpu, max_new_tokens=3, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=0
            )
            assert cg_unmasked.tolist() == [[0, 2, 2, 2]], (
                f"Expected CUDAGraph unmasked [[0, 2, 2, 2]], got {cg_unmasked.tolist()}"
            )
            cg_dec = eos_gpu_model.__dict__["_hybrid_cg_decoders"][1]
            assert cg_dec.is_captured, "Expected HybridCudaGraphDecoder to remain captured!"
            replays_before = cg_dec.replay_count

            cg_masked = eos_gpu_model.generate(
                inp_eos_gpu,
                max_new_tokens=3,
                min_new_tokens=2,
                do_sample=False,
                use_cache=True,
                eos_token_id=2,
                pad_token_id=0,
            )
            replays_after = cg_dec.replay_count
            assert cg_masked.tolist() == [[0, 1, 1, 2]], (
                f"Expected CUDAGraph min_new_tokens=2 [[0, 1, 1, 2]], got {cg_masked.tolist()}"
            )
            assert cg_dec.is_captured and (replays_after - replays_before) == 2, (
                f"Expected CUDAGraph to replay 2 decode steps for min_new_tokens=2, got {replays_after - replays_before}"
            )

            # Verify Tensor `eos_token_id` + `min_length` AND clean reset of `_eos_bias_scalar` afterward
            cg_min_len = eos_gpu_model.generate(
                inp_eos_gpu,
                max_new_tokens=3,
                min_length=3,
                do_sample=False,
                use_cache=True,
                eos_token_id=torch.tensor([2], device=gpu_dev),
                pad_token_id=0,
            )
            assert cg_min_len.tolist() == [[0, 1, 1, 2]]
            assert (cg_dec.replay_count - replays_after) == 2

            cg_after_reset = eos_gpu_model.generate(
                inp_eos_gpu, max_new_tokens=3, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=0
            )
            assert cg_after_reset.tolist() == [[0, 2, 2, 2]]

        uninstall_hybrid_fast_generate(eos_gpu_model)
        clear_all_cudagraph_decoders()
        print("[_hybrid_cudagraph] min_new_tokens=[0,2,2,2]->[0,1,1,2] eager + CUDAGraph check PASSED.")


if __name__ == "__main__":
    run_self_tests()
