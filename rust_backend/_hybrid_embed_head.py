"""Single-Owner Shared Compressed Codebook `Embedding + LMHead` & Prefill Last-Token Logit Pruning.

Eliminates the remaining uncompressed `[vocab_size, hidden_size]` BF16 weight footprint and
decode-time dense `lm_head` DRAM traffic in HuggingFace CausalLM / Transformer models:
  1. `HybridResidentCodebookEmbedding`: Drop-in `nn.Embedding` replacement backed by a single or
     row-sharded resident compressed codebook plan (`cb10`, `cb11`, or `cb12` + exact CSR sparse tail),
     reconstructing only the active `[batch, seq_len, hidden_size]` token rows on-the-fly in
     `O(seq_len)` via zero-`.local`-spill `SM 7.0+` PTX (`cb10_gather_rows_bf16_ptx` /
     `cb12_gather_rows_bf16_ptx`) or `#![no_std]` Rust CPU gather (`0` dense `[V, H]` buffer in VRAM).
  2. `HybridResidentCodebookSharedLMHead`: Drop-in `lm_head` replacement that references the **exact
     same** resident compressed codebook plan(s) owned by `HybridResidentCodebookEmbedding` when
     `lm_head` and `embed_tokens` share weights (`0` extra VRAM bytes!), dispatching compressed
     codebook GEMV for `1 <= drives <= 4`, zero-scratch on-chip Tensor-Core contraction for
     `5 <= drives < prefill_cublas_threshold`, and row-chunked (`<= 4096` rows, `0` persistent scratch)
     `cuBLAS` Tensor-Core contraction for `drives >= prefill_cublas_threshold`.
  3. `prefill_last_token_logits_only()` (`prune_prefill_lm_head_logits`): Thread-local context manager
     that slices `hidden_states[..., -1:, :]` *before* evaluating the `vocab_size`-row `lm_head`
     projection during shared-prefix preparation and multi-question prefill (`469 -> 1` drive on prefix
     prep, `[Q, L_q, H] -> [Q, 1, H]` on `Q`-question prefill), while preserving full `[B, S, V]`
     logits by default whenever the context manager is inactive (NLL evaluation & batch-invariance checks).
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib
import inspect
import sys
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn


T4_OK = 0
T4_ERR_BAD_ARGUMENT = 1
DEFAULT_MAX_SINGLE_CODEBOOK_WEIGHTS = 140_000_000

_PREFILL_TLS = threading.local()


def _zmb() -> Any:
    mod = sys.modules.get("zero_mul_bf16")
    if mod is not None:
        return mod
    return importlib.import_module("zero_mul_bf16")


def is_prefill_last_token_logits_only() -> bool:
    """Return `True` if the current thread is inside a `prefill_last_token_logits_only()` scope."""
    return int(getattr(_PREFILL_TLS, "depth", 0)) > 0


@contextlib.contextmanager
def prefill_last_token_logits_only(enabled: bool = True) -> Iterator[None]:
    """Thread-local context manager pruning prefill `lm_head` inputs `x[..., -1:, :]` before GEMM.

    When active (`enabled=True`), `HybridResidentCodebookSharedLMHead.forward(x)` slices `x[..., -1:, :]`
    whenever `x.ndim >= 3` and `x.shape[-2] > 1`, avoiding `>95%` of throwaway `vocab_size`-row `lm_head`
    prefill FLOPs and intermediate logit VRAM while keeping `logits[:, -1, :]` 100% bit-for-bit identical.
    When inactive (the default), full `[B, S, V]` logits are always computed across every sequence token.
    """
    if not enabled:
        yield
        return
    prev = int(getattr(_PREFILL_TLS, "depth", 0))
    _PREFILL_TLS.depth = prev + 1
    try:
        yield
    finally:
        _PREFILL_TLS.depth = prev


prune_prefill_lm_head_logits = prefill_last_token_logits_only
prefill_last_token_only = prefill_last_token_logits_only


def _ensure_gather_bindings(rt: Any) -> None:
    if getattr(rt, "_cb_gather_bound", False):
        return
    L = rt.lib

    has_cb12_cpu = hasattr(L, "t4_cb12_gather_rows_cpu")
    if has_cb12_cpu:
        L.t4_cb12_gather_rows_cpu.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint16),
        ]
        L.t4_cb12_gather_rows_cpu.restype = ctypes.c_int32

    has_cb10_cpu = hasattr(L, "t4_cb10_gather_rows_cpu")
    if has_cb10_cpu:
        L.t4_cb10_gather_rows_cpu.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint16),
        ]
        L.t4_cb10_gather_rows_cpu.restype = ctypes.c_int32

    has_gpu_base = bool(getattr(rt, "has_gpu_api", False))
    has_cb12_gpu = has_gpu_base and hasattr(L, "t4_gpu_cb12_gather_rows_dev")
    if has_cb12_gpu:
        L.t4_gpu_cb12_gather_rows_dev.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        L.t4_gpu_cb12_gather_rows_dev.restype = ctypes.c_int32

    has_cb10_gpu = has_gpu_base and hasattr(L, "t4_gpu_cb10_gather_rows_dev")
    if has_cb10_gpu:
        L.t4_gpu_cb10_gather_rows_dev.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        L.t4_gpu_cb10_gather_rows_dev.restype = ctypes.c_int32

    rt.has_cb12_gather_cpu = has_cb12_cpu
    rt.has_cb10_gather_cpu = has_cb10_cpu
    rt.has_cb12_gather_gpu = has_cb12_gpu
    rt.has_cb10_gather_gpu = has_cb10_gpu
    rt._cb_gather_bound = True


def _group_scheme_bits(grp: nn.Module) -> int:
    sb = getattr(grp, "scheme_bits", None)
    if sb is not None:
        return int(sb)
    info = getattr(grp, "info", None)
    if info is not None and hasattr(info, "scheme_bits"):
        val = int(getattr(info, "scheme_bits"))
        if val in (10, 11, 12):
            return val
    cls_nm = type(grp).__name__.lower()
    if "cb10" in cls_nm:
        return 10
    if "cb11" in cls_nm:
        return 11
    return 12


def _iter_owner_shards(owner: nn.Module) -> List[Tuple[int, int, nn.Module]]:
    """Return `[(row_offset, shard_rows, shard_group), ...]` for single or row-sharded codebook owners."""
    shards_attr = getattr(owner, "shards", None)
    if isinstance(shards_attr, (nn.ModuleList, list, tuple)):
        out: List[Tuple[int, int, nn.Module]] = []
        r_off = 0
        for sh in shards_attr:
            m = int(getattr(sh, "total_rows", getattr(sh, "out_features", 0)))
            out.append((r_off, m, sh))
            r_off += m
        return out
    m_single = int(getattr(owner, "total_rows", getattr(owner, "out_features", 0)))
    return [(0, m_single, owner)]


def _filter_supported_kwargs(callable_obj: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    if not kwargs:
        return {}
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return {}
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _build_codebook_owner(
    weight_out_in_cpu: torch.Tensor,
    bias_cpu: Optional[torch.Tensor],
    *,
    max_single_weights: int,
    backend: str,
    compile_threads: int,
    release_cpu_plan_on_gpu: bool,
    preload_cuda_device: Optional[int],
    codebook_kwargs: Dict[str, Any],
) -> nn.Module:
    zmb = _zmb()
    group_cls = codebook_kwargs.pop("group_cls", None) or getattr(zmb, "HybridResidentCodebookGroup")
    chunked_cls = codebook_kwargs.pop("chunked_cls", None) or getattr(zmb, "HybridResidentCodebookChunkedLinear")

    out_f = int(weight_out_in_cpu.shape[0])
    in_f = int(weight_out_in_cpu.shape[1])
    num_w = out_f * in_f

    if num_w > int(max_single_weights):
        extra_ck = _filter_supported_kwargs(chunked_cls.__init__, codebook_kwargs)
        return chunked_cls(
            weight_out_in_cpu,
            bias_cpu,
            max_shard_weights=int(max_single_weights),
            backend=backend,
            compile_threads=compile_threads,
            release_cpu_plan_on_gpu=release_cpu_plan_on_gpu,
            preload_cuda_device=preload_cuda_device,
            **extra_ck,
        )

    extra_gk = _filter_supported_kwargs(group_cls.__init__, codebook_kwargs)
    return group_cls(
        [weight_out_in_cpu],
        [bias_cpu],
        backend=backend,
        compile_threads=compile_threads,
        release_cpu_plan_on_gpu=release_cpu_plan_on_gpu,
        preload_cuda_device=preload_cuda_device,
        **extra_gk,
    )


def _owner_gpu_vram_bytes(owner: nn.Module, device_index: int = 0) -> int:
    return sum(
        int(sh.gpu_vram_bytes(device_index))
        for _, _, sh in _iter_owner_shards(owner)
        if hasattr(sh, "gpu_vram_bytes")
    )


def _owner_release_cpu_plans(owner: nn.Module) -> int:
    freed = 0
    for _, _, sh in _iter_owner_shards(owner):
        fn = getattr(sh, "release_cpu_plan_if_gpu_backed", None)
        if callable(fn):
            freed += int(fn())
    return freed


def _owner_unpack_weights_exact(
    owner: nn.Module,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    shards = _iter_owner_shards(owner)
    if len(shards) == 1:
        return shards[0][2].unpack_weights_exact(device=device)
    pieces = [sh.unpack_weights_exact(device=device) for _, _, sh in shards]
    return torch.cat(pieces, dim=0)


def _owner_close(owner: nn.Module) -> None:
    for _, _, sh in _iter_owner_shards(owner):
        fn = getattr(sh, "close", None)
        if callable(fn):
            fn()


def _normalize_padding_idx(padding_idx: Optional[int], num_embeddings: int) -> Optional[int]:
    if padding_idx is None:
        return None
    p = int(padding_idx)
    if p < 0:
        p += int(num_embeddings)
    if p < 0 or p >= int(num_embeddings):
        raise ValueError(f"padding_idx={padding_idx} out of range for num_embeddings={num_embeddings}")
    return p


class HybridResidentCodebookEmbedding(nn.Module):
    """Drop-in `nn.Embedding` replacement gathering BF16 rows directly from compressed codebook VRAM/RAM.

    Holds **zero** dense `[num_embeddings, embedding_dim]` BF16 weight buffer in GPU VRAM or host RAM,
    and can share its resident compressed codebook owner (`self.owner`) directly with
    `HybridResidentCodebookSharedLMHead` (`0` extra VRAM bytes for tied `embed_tokens` + `lm_head`).
    """

    def __init__(
        self,
        owner: nn.Module,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: Optional[int] = None,
        *,
        output_dtype: torch.dtype = torch.bfloat16,
        zero_on_padding_idx: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = _normalize_padding_idx(padding_idx, self.num_embeddings)
        self.output_dtype = output_dtype
        self._zero_on_padding_idx = (
            (self.padding_idx is not None)
            if zero_on_padding_idx is None
            else bool(zero_on_padding_idx and self.padding_idx is not None)
        )
        self.owner = owner

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        padding_idx: Optional[int] = None,
        *,
        output_dtype: Optional[torch.dtype] = None,
        max_single_weights: Optional[int] = None,
        backend: str = "auto",
        compile_threads: int = 0,
        release_cpu_plan_on_gpu: bool = True,
        preload_cuda_device: Optional[int] = None,
        prefill_cublas_threshold: int = 64,
        **codebook_kwargs: Any,
    ) -> "HybridResidentCodebookEmbedding":
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D embedding weight [V, H], got shape {tuple(weight.shape)}")
        vocab_size, hidden_size = int(weight.shape[0]), int(weight.shape[1])
        out_dt = weight.dtype if output_dtype is None else output_dtype
        zmb = _zmb()
        max_w = (
            int(max_single_weights)
            if max_single_weights is not None
            else int(getattr(zmb, "MAX_SINGLE_CB12_WEIGHTS", DEFAULT_MAX_SINGLE_CODEBOOK_WEIGHTS))
        )
        norm_pad = _normalize_padding_idx(padding_idx, vocab_size)
        w_cpu = weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        pad_row_is_pos_zero = (
            norm_pad is not None
            and bool((w_cpu[norm_pad].view(torch.uint16) == 0).all().item())
        )
        cb_kw = dict(codebook_kwargs)
        cb_kw.setdefault("prefill_cublas_threshold", int(prefill_cublas_threshold))
        owner = _build_codebook_owner(
            w_cpu,
            None,
            max_single_weights=max_w,
            backend=backend,
            compile_threads=compile_threads,
            release_cpu_plan_on_gpu=release_cpu_plan_on_gpu,
            preload_cuda_device=preload_cuda_device,
            codebook_kwargs=cb_kw,
        )
        del w_cpu
        return cls(
            owner,
            num_embeddings=vocab_size,
            embedding_dim=hidden_size,
            padding_idx=norm_pad,
            output_dtype=out_dt,
            zero_on_padding_idx=pad_row_is_pos_zero,
        )

    @classmethod
    def from_embedding(
        cls,
        raw_embed: nn.Embedding,
        *,
        max_single_weights: Optional[int] = None,
        backend: str = "auto",
        compile_threads: int = 0,
        release_cpu_plan_on_gpu: bool = True,
        preload_cuda_device: Optional[int] = None,
        free_original_weight: bool = False,
        prefill_cublas_threshold: int = 64,
        **codebook_kwargs: Any,
    ) -> "HybridResidentCodebookEmbedding":
        if not isinstance(raw_embed, nn.Embedding):
            raise TypeError(f"Expected nn.Embedding, got {type(raw_embed).__name__}")
        vocab_size = int(raw_embed.num_embeddings)
        hidden_size = int(raw_embed.embedding_dim)
        pad_idx = _normalize_padding_idx(raw_embed.padding_idx, vocab_size)
        out_dt = raw_embed.weight.dtype
        was_cuda = raw_embed.weight.is_cuda
        w_cpu = raw_embed.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        pad_row_is_pos_zero = (
            pad_idx is not None
            and bool((w_cpu[pad_idx].view(torch.uint16) == 0).all().item())
        )
        if free_original_weight:
            raw_embed.weight = nn.Parameter(
                torch.empty((0,), dtype=out_dt, device="cpu"),
                requires_grad=False,
            )
            if was_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()

        zmb = _zmb()
        max_w = (
            int(max_single_weights)
            if max_single_weights is not None
            else int(getattr(zmb, "MAX_SINGLE_CB12_WEIGHTS", DEFAULT_MAX_SINGLE_CODEBOOK_WEIGHTS))
        )
        cb_kw = dict(codebook_kwargs)
        cb_kw.setdefault("prefill_cublas_threshold", int(prefill_cublas_threshold))
        owner = _build_codebook_owner(
            w_cpu,
            None,
            max_single_weights=max_w,
            backend=backend,
            compile_threads=compile_threads,
            release_cpu_plan_on_gpu=release_cpu_plan_on_gpu,
            preload_cuda_device=preload_cuda_device,
            codebook_kwargs=cb_kw,
        )
        del w_cpu
        return cls(
            owner,
            num_embeddings=vocab_size,
            embedding_dim=hidden_size,
            padding_idx=pad_idx,
            output_dtype=out_dt,
            zero_on_padding_idx=pad_row_is_pos_zero,
        )

    def gpu_vram_bytes(self, device_index: int = 0) -> int:
        return _owner_gpu_vram_bytes(self.owner, device_index)

    def release_cpu_plan_if_gpu_backed(self) -> int:
        return _owner_release_cpu_plans(self.owner)

    def unpack_weights_exact(self, device: Optional[torch.device | str] = None) -> torch.Tensor:
        w = _owner_unpack_weights_exact(self.owner, device=device)
        if self._zero_on_padding_idx and self.padding_idx is not None:
            w = w.clone()
            w[self.padding_idx].zero_()
        return w

    def _gather_shard_cpu(
        self,
        rt: Any,
        sh: nn.Module,
        ids_flat_cpu: torch.Tensor,
        local_pad: int,
    ) -> torch.Tensor:
        sub_n = int(ids_flat_cpu.numel())
        m_sh = int(getattr(sh, "total_rows", getattr(sh, "out_features", 0)))
        sb = _group_scheme_bits(sh)
        cpu_ptr = getattr(sh, "_cpu_plan_ptr", None)

        has_native_cpu = (
            cpu_ptr is not None
            and ((sb in (10, 11) and rt.has_cb10_gather_cpu) or (sb == 12 and rt.has_cb12_gather_cpu))
        )
        if has_native_cpu:
            out_cpu = torch.empty((sub_n, self.embedding_dim), dtype=torch.bfloat16, device="cpu")
            fn = rt.lib.t4_cb10_gather_rows_cpu if sb in (10, 11) else rt.lib.t4_cb12_gather_rows_cpu
            rc = fn(
                ctypes.c_void_p(int(cpu_ptr)),
                ctypes.cast(ids_flat_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_uint32(sub_n),
                ctypes.c_int64(local_pad),
                ctypes.cast(out_cpu.data_ptr(), ctypes.POINTER(ctypes.c_uint16)),
            )
            if rc == T4_ERR_BAD_ARGUMENT:
                raise IndexError(f"Embedding token id out of range [0, {m_sh})")
            if rc != T4_OK:
                raise RuntimeError(f"CPU codebook row gather (cb{sb}) failed: rc={rc}")
            return out_cpu

        if bool(((ids_flat_cpu < 0) | (ids_flat_cpu >= m_sh)).any().item()):
            raise IndexError(f"Embedding token id out of range [0, {m_sh})")
        w_tmp = sh.unpack_weights_exact(device="cpu")
        pad_arg = local_pad if (0 <= local_pad < m_sh) else None
        out_cpu = nn.functional.embedding(ids_flat_cpu, w_tmp, padding_idx=pad_arg).contiguous()
        del w_tmp
        return out_cpu

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        orig_device = input_ids.device
        num_ids = int(input_ids.numel())
        if num_ids == 0:
            return torch.empty(
                (*orig_shape, self.embedding_dim),
                dtype=self.output_dtype,
                device=orig_device,
            )

        zmb = _zmb()
        rt = zmb.get_runtime()
        _ensure_gather_bindings(rt)

        shards = _iter_owner_shards(self.owner)
        if not shards:
            raise RuntimeError("HybridResidentCodebookEmbedding has no active codebook shards")

        pad_i64 = (
            int(self.padding_idx)
            if (self._zero_on_padding_idx and self.padding_idx is not None)
            else -1
        )
        first_sh = shards[0][2]
        first_sb = _group_scheme_bits(first_sh)
        sh_backend = getattr(first_sh, "backend", "auto")
        has_gpu_gather = rt.has_cb10_gather_gpu if first_sb in (10, 11) else rt.has_cb12_gather_gpu
        any_gpu_resident = any(bool(getattr(sh, "_gpu_plan_by_dev", None)) for _, _, sh in shards)

        use_cuda = has_gpu_gather and (
            sh_backend == "cuda"
            or (sh_backend == "auto" and (input_ids.is_cuda or any_gpu_resident))
        )

        if use_cuda:
            ids_gpu = input_ids if input_ids.is_cuda else input_ids.cuda()
            if ids_gpu.dtype != torch.int64:
                ids_gpu = ids_gpu.to(dtype=torch.int64)
            ids_flat = ids_gpu.contiguous().view(num_ids)
            dev = ids_flat.device
            dev_idx = int(dev.index or 0)
            stream_h = int(torch.cuda.current_stream(dev).cuda_stream)
            out_gpu = torch.empty((num_ids, self.embedding_dim), dtype=torch.bfloat16, device=dev)

            for r_off, _m_sh, sh in shards:
                if hasattr(sh, "gather_rows_gpu_shard"):
                    sh.gather_rows_gpu_shard(
                        ids_flat,
                        row_offset=r_off,
                        padding_idx=pad_i64,
                        total_vocab=self.num_embeddings,
                        out_gpu=out_gpu,
                    )
                    continue
                gp = sh._ensure_gpu_plan(dev_idx)
                sb = _group_scheme_bits(sh)
                fn = (
                    rt.lib.t4_gpu_cb10_gather_rows_dev
                    if sb in (10, 11)
                    else rt.lib.t4_gpu_cb12_gather_rows_dev
                )
                rc = fn(
                    ctypes.c_void_p(int(gp)),
                    ctypes.c_uint64(ids_flat.data_ptr()),
                    ctypes.c_uint32(num_ids),
                    ctypes.c_int64(r_off),
                    ctypes.c_int64(pad_i64),
                    ctypes.c_uint32(self.num_embeddings),
                    ctypes.c_uint64(out_gpu.data_ptr()),
                    ctypes.c_uint64(stream_h),
                )
                if rc != T4_OK:
                    cu_err = rt.lib.t4_gpu_last_cu_error() if hasattr(rt.lib, "t4_gpu_last_cu_error") else -1
                    raise RuntimeError(
                        f"t4_gpu_cb{sb}_gather_rows_dev failed: rc={rc}, cu_err={cu_err}"
                    )

            res = out_gpu.view(*orig_shape, self.embedding_dim)
            if res.dtype != self.output_dtype:
                res = res.to(dtype=self.output_dtype)
            if res.device != orig_device:
                res = res.to(device=orig_device)
            return res

        # CPU path (or pre-Step-4 fallback when GPU gather symbol is not yet linked)
        if any_gpu_resident and all(getattr(sh, "_cpu_plan_ptr", None) is None for _, _, sh in shards):
            # Host plan was released after GPU upload, and GPU gather symbol is not linked yet:
            # gather shard-by-shard on GPU via transient shard unpack without holding full [V, H].
            ids_gpu = input_ids if input_ids.is_cuda else input_ids.cuda()
            if ids_gpu.dtype != torch.int64:
                ids_gpu = ids_gpu.to(dtype=torch.int64)
            ids_flat = ids_gpu.contiguous().view(num_ids)
            if bool(((ids_flat < 0) | (ids_flat >= self.num_embeddings)).any().item()):
                raise IndexError(f"Embedding token id out of range [0, {self.num_embeddings})")
            out_gpu = torch.empty((num_ids, self.embedding_dim), dtype=torch.bfloat16, device=ids_flat.device)
            for r_off, m_sh, sh in shards:
                if len(shards) == 1:
                    w_tmp = sh.unpack_weights_exact(device=ids_flat.device)
                    pad_arg = pad_i64 if (0 <= pad_i64 < m_sh) else None
                    out_gpu = nn.functional.embedding(ids_flat, w_tmp, padding_idx=pad_arg)
                    del w_tmp
                else:
                    mask = (ids_flat >= r_off) & (ids_flat < (r_off + m_sh))
                    if not bool(mask.any().item()):
                        continue
                    sub_ids = (ids_flat[mask] - r_off).contiguous()
                    w_tmp = sh.unpack_weights_exact(device=ids_flat.device)
                    local_pad = (pad_i64 - r_off) if (r_off <= pad_i64 < r_off + m_sh) else None
                    out_gpu[mask] = nn.functional.embedding(sub_ids, w_tmp, padding_idx=local_pad)
                    del w_tmp
            res = out_gpu.view(*orig_shape, self.embedding_dim)
            if res.dtype != self.output_dtype:
                res = res.to(dtype=self.output_dtype)
            if res.device != orig_device:
                res = res.to(device=orig_device)
            return res

        ids_cpu = input_ids if not input_ids.is_cuda else input_ids.cpu()
        if ids_cpu.dtype != torch.int64:
            ids_cpu = ids_cpu.to(dtype=torch.int64)
        ids_flat = ids_cpu.contiguous().view(num_ids)

        if len(shards) == 1:
            out_cpu = self._gather_shard_cpu(rt, shards[0][2], ids_flat, pad_i64)
        else:
            if bool(((ids_flat < 0) | (ids_flat >= self.num_embeddings)).any().item()):
                raise IndexError(f"Embedding token id out of range [0, {self.num_embeddings})")
            out_cpu = torch.empty((num_ids, self.embedding_dim), dtype=torch.bfloat16, device="cpu")
            for r_off, m_sh, sh in shards:
                mask = (ids_flat >= r_off) & (ids_flat < (r_off + m_sh))
                if not bool(mask.any().item()):
                    continue
                sub_ids = (ids_flat[mask] - r_off).contiguous()
                local_pad = (pad_i64 - r_off) if (r_off <= pad_i64 < r_off + m_sh) else -1
                out_cpu[mask] = self._gather_shard_cpu(rt, sh, sub_ids, local_pad)

        res_cpu = out_cpu.view(*orig_shape, self.embedding_dim)
        if res_cpu.dtype != self.output_dtype:
            res_cpu = res_cpu.to(dtype=self.output_dtype)
        if res_cpu.device != orig_device:
            res_cpu = res_cpu.to(device=orig_device)
        return res_cpu

    def close(self) -> None:
        _owner_close(self.owner)

    def extra_repr(self) -> str:
        shards = _iter_owner_shards(self.owner)
        sb = _group_scheme_bits(shards[0][2]) if shards else 12
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"padding_idx={self.padding_idx}, scheme=cb{sb}, shards={len(shards)}"
        )


class HybridResidentCodebookSharedLMHead(nn.Module):
    """Drop-in `lm_head` replacement sharing compressed codebook plans (`0` extra VRAM bytes when tied)
    and supporting `prefill_last_token_logits_only()` prefill logit pruning.
    """

    def __init__(
        self,
        owner: nn.Module,
        in_features: int,
        out_features: int,
        *,
        bias: Optional[torch.Tensor] = None,
        hold_owner: bool = False,
        is_tied: bool = True,
        prefill_cublas_threshold: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.is_tied = bool(is_tied)
        self._holds_owner = bool(hold_owner)
        if hold_owner:
            self.shared_owner: Optional[nn.Module] = owner
            self._owner_ref: Optional[List[nn.Module]] = None
        else:
            # Avoid duplicate PyTorch `model.modules()` traversal when `embed_tokens` already owns `owner`.
            self.shared_owner = None
            self._owner_ref = [owner]

        shards = _iter_owner_shards(owner)
        if prefill_cublas_threshold is not None:
            thr_val = int(prefill_cublas_threshold)
            for _, _, sh in shards:
                if hasattr(sh, "prefill_cublas_threshold"):
                    sh.prefill_cublas_threshold = thr_val
            self.prefill_cublas_threshold: int = thr_val
        else:
            self.prefill_cublas_threshold = (
                int(getattr(shards[0][2], "prefill_cublas_threshold", 64)) if shards else 64
            )

        if bias is not None and bool((bias.detach() != 0).any().item()):
            if bias.ndim != 1 or int(bias.numel()) != self.out_features:
                raise ValueError(
                    f"Expected bias of shape ({self.out_features},), got {tuple(bias.shape)}"
                )
            self.register_buffer(
                "extra_bias_bf16",
                bias.detach().to(dtype=torch.bfloat16).contiguous(),
            )
        else:
            self.register_buffer("extra_bias_bf16", None)

    @property
    def owner(self) -> nn.Module:
        if self.shared_owner is not None:
            return self.shared_owner
        assert self._owner_ref is not None
        return self._owner_ref[0]

    @classmethod
    def from_shared_embedding(
        cls,
        embed: HybridResidentCodebookEmbedding,
        *,
        bias: Optional[torch.Tensor] = None,
        prefill_cublas_threshold: Optional[int] = None,
    ) -> "HybridResidentCodebookSharedLMHead":
        return cls(
            embed.owner,
            in_features=embed.embedding_dim,
            out_features=embed.num_embeddings,
            bias=bias,
            hold_owner=False,
            is_tied=True,
            prefill_cublas_threshold=prefill_cublas_threshold,
        )

    @classmethod
    def from_linear(
        cls,
        raw_head: nn.Module,
        *,
        shared_embed: Optional[HybridResidentCodebookEmbedding] = None,
        raw_embed_weight_ptr: Optional[int] = None,
        max_single_weights: Optional[int] = None,
        backend: str = "auto",
        compile_threads: int = 0,
        release_cpu_plan_on_gpu: bool = True,
        preload_cuda_device: Optional[int] = None,
        free_original_weight: bool = False,
        prefill_cublas_threshold: int = 64,
        **codebook_kwargs: Any,
    ) -> "HybridResidentCodebookSharedLMHead":
        zmb = _zmb()
        extract_fn = getattr(zmb, "_extract_linear_or_conv1d")
        spec = extract_fn(raw_head)
        if spec is None:
            raise TypeError(f"Unsupported lm_head module type {type(raw_head).__name__}")
        in_f, out_f, w_out_in, bias_t, _is_c1d = spec
        raw_w_param = getattr(raw_head, "weight", None)

        if (
            shared_embed is not None
            and raw_embed_weight_ptr is not None
            and isinstance(raw_w_param, torch.Tensor)
            and int(raw_w_param.data_ptr()) == int(raw_embed_weight_ptr)
            and out_f == shared_embed.num_embeddings
            and in_f == shared_embed.embedding_dim
        ):
            if free_original_weight:
                was_cuda = raw_w_param.is_cuda
                raw_head.weight = nn.Parameter(
                    torch.empty((0,), dtype=raw_w_param.dtype, device="cpu"),
                    requires_grad=False,
                )
                if was_cuda and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return cls.from_shared_embedding(shared_embed, bias=bias_t)

        max_w = (
            int(max_single_weights)
            if max_single_weights is not None
            else int(getattr(zmb, "MAX_SINGLE_CB12_WEIGHTS", DEFAULT_MAX_SINGLE_CODEBOOK_WEIGHTS))
        )
        w_cpu = w_out_in.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        b_cpu = bias_t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() if bias_t is not None else None
        del w_out_in
        if free_original_weight and isinstance(raw_w_param, torch.Tensor):
            was_cuda = raw_w_param.is_cuda
            raw_head.weight = nn.Parameter(
                torch.empty((0,), dtype=raw_w_param.dtype, device="cpu"),
                requires_grad=False,
            )
            if was_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()

        cb_kw = dict(codebook_kwargs)
        cb_kw.setdefault("prefill_cublas_threshold", int(prefill_cublas_threshold))
        owner = _build_codebook_owner(
            w_cpu,
            b_cpu,
            max_single_weights=max_w,
            backend=backend,
            compile_threads=compile_threads,
            release_cpu_plan_on_gpu=release_cpu_plan_on_gpu,
            preload_cuda_device=preload_cuda_device,
            codebook_kwargs=cb_kw,
        )
        del w_cpu, b_cpu
        return cls(
            owner,
            in_features=in_f,
            out_features=out_f,
            bias=None,
            hold_owner=True,
            is_tied=False,
            prefill_cublas_threshold=int(prefill_cublas_threshold),
        )

    def gpu_vram_bytes(self, device_index: int = 0) -> int:
        extra_b = int(self.extra_bias_bf16.numel() * 2) if self.extra_bias_bf16 is not None else 0
        if not self._holds_owner:
            return extra_b
        return _owner_gpu_vram_bytes(self.owner, device_index) + extra_b

    def total_shared_vram_bytes(self, device_index: int = 0) -> int:
        extra_b = int(self.extra_bias_bf16.numel() * 2) if self.extra_bias_bf16 is not None else 0
        return _owner_gpu_vram_bytes(self.owner, device_index) + extra_b

    def release_cpu_plan_if_gpu_backed(self) -> int:
        if not self._holds_owner:
            return 0
        return _owner_release_cpu_plans(self.owner)

    def unpack_weights_exact(self, device: Optional[torch.device | str] = None) -> torch.Tensor:
        return _owner_unpack_weights_exact(self.owner, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if int(x.shape[-1]) != self.in_features:
            raise ValueError(
                f"Expected trailing dimension {self.in_features}, got {tuple(x.shape)}"
            )
        if is_prefill_last_token_logits_only() and x.ndim >= 3 and int(x.shape[-2]) > 1:
            x = x[..., -1:, :].contiguous()

        own = self.owner
        if hasattr(own, "forward_concat"):
            out = own.forward_concat(x)
        else:
            out = own(x)

        if self.extra_bias_bf16 is not None:
            b = self.extra_bias_bf16
            if b.device != out.device:
                b = b.to(device=out.device, dtype=torch.bfloat16).contiguous()
                self.extra_bias_bf16 = b
            out = out + (b if b.dtype == out.dtype else b.to(dtype=out.dtype))
        return out

    def close(self) -> None:
        if self._holds_owner:
            _owner_close(self.owner)

    def extra_repr(self) -> str:
        shards = _iter_owner_shards(self.owner)
        sb = _group_scheme_bits(shards[0][2]) if shards else 12
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"tied_shared_owner={self.is_tied}, scheme=cb{sb}, shards={len(shards)}"
        )


def _locate_module_parent_and_attr(
    root: nn.Module,
    target: nn.Module,
) -> Optional[Tuple[nn.Module, str]]:
    for parent in root.modules():
        for attr_nm, child in parent.named_children():
            if child is target:
                return (parent, attr_nm)
    return None


def _find_input_embedding_slot(
    model: nn.Module,
) -> Optional[Tuple[nn.Module, str, nn.Embedding]]:
    get_in = getattr(model, "get_input_embeddings", None)
    if callable(get_in):
        try:
            cand = get_in()
        except Exception:
            cand = None
        if isinstance(cand, nn.Embedding):
            loc = _locate_module_parent_and_attr(model, cand)
            if loc is not None:
                return (loc[0], loc[1], cand)

    preferred_names = ("embed_tokens", "wte", "word_embeddings", "embed_in")
    for pref in preferred_names:
        for parent in model.modules():
            for attr_nm, child in parent.named_children():
                if attr_nm == pref and isinstance(child, nn.Embedding):
                    return (parent, attr_nm, child)

    for parent in model.modules():
        for attr_nm, child in parent.named_children():
            if isinstance(child, nn.Embedding):
                return (parent, attr_nm, child)
    return None


def _find_output_head_slot(
    model: nn.Module,
) -> Optional[Tuple[nn.Module, str, nn.Module]]:
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        try:
            cand = get_out()
        except Exception:
            cand = None
        if isinstance(cand, nn.Module) and not isinstance(cand, nn.Embedding):
            loc = _locate_module_parent_and_attr(model, cand)
            if loc is not None:
                return (loc[0], loc[1], cand)

    for pref in ("lm_head", "embed_out"):
        for parent in model.modules():
            for attr_nm, child in parent.named_children():
                if attr_nm == pref and isinstance(child, nn.Module):
                    return (parent, attr_nm, child)
    return None


def _accumulate_owner_plan_metrics(owner: nn.Module, stats: Dict[str, Any]) -> None:
    for _, _, sh in _iter_owner_shards(owner):
        stats["cb_groups_created"] += 1
        sb = int(getattr(sh, "scheme_bits", 12))
        if sb == 10:
            stats["cb10_groups_created"] = int(stats.get("cb10_groups_created", 0)) + 1
        elif sb == 11:
            stats["cb11_groups_created"] = int(stats.get("cb11_groups_created", 0)) + 1
        else:
            stats["cb12_groups_created"] = int(stats.get("cb12_groups_created", 0)) + 1
        info = getattr(sh, "info", None)
        if info is not None:
            if hasattr(info, "unique_nonzero_words"):
                stats["unique_codebook_words_max"] = max(
                    int(stats["unique_codebook_words_max"]),
                    int(getattr(info, "unique_nonzero_words")),
                )
            elif hasattr(info, "unique_magnitudes"):
                stats["unique_codebook_words_max"] = max(
                    int(stats["unique_codebook_words_max"]),
                    int(getattr(info, "unique_magnitudes")),
                )
            if hasattr(info, "tail_nnz"):
                stats["tail_exceptions_preserved_exact"] += int(getattr(info, "tail_nnz"))


def patch_shared_embedding_and_head(
    model: nn.Module,
    *,
    device: Optional[torch.device | str] = None,
    include_untied_lm_head: bool = True,
    free_original_weights: bool = True,
    release_cpu_plan_on_gpu: bool = True,
    compile_threads: int = 0,
    max_single_weights: Optional[int] = None,
    prefill_cublas_threshold: int = 64,
    **codebook_kwargs: Any,
) -> Dict[str, Any]:
    """Compress `embed_tokens` and `lm_head` in-place under single-owner shared codebook residency.

    - When `lm_head.weight` is tied to `embed_tokens.weight` (`Qwen2.5-1.5B`, `Qwen2.5-3B`, `Llama-3.2`,
      `GPT-2`, etc.), compiles the `[V, H]` vocabulary matrix **once** and attaches both
      `HybridResidentCodebookEmbedding` and `HybridResidentCodebookSharedLMHead` to that single
      compressed owner (`0` extra VRAM bytes for `lm_head`!).
    - When `lm_head` is untied (`Qwen2.5-7B`, etc.) and `include_untied_lm_head=True`, compresses both
      `embed_tokens` and `lm_head` into row-sharded codebook owners while equipping `lm_head` with
      `prefill_last_token_logits_only()` prefill logit pruning.
    """
    zmb = _zmb()
    is_ptx_ok = getattr(zmb, "is_gpu_ptx_available")
    max_w = (
        int(max_single_weights)
        if max_single_weights is not None
        else int(getattr(zmb, "MAX_SINGLE_CB12_WEIGHTS", DEFAULT_MAX_SINGLE_CODEBOOK_WEIGHTS))
    )

    if device is None:
        try:
            target_dev = next(model.parameters()).device
        except StopIteration:
            target_dev = torch.device(
                "cuda:0" if (torch.cuda.is_available() and is_ptx_ok()) else "cpu"
            )
    else:
        target_dev = torch.device(device)

    target_cuda_idx: Optional[int] = None
    if target_dev.type == "cuda":
        if not (torch.cuda.is_available() and is_ptx_ok()):
            raise RuntimeError(
                "patch_shared_embedding_and_head requested CUDA device, but CUDA/PTX runtime is unavailable."
            )
        target_cuda_idx = int(target_dev.index or 0)

    eff_backend = "cuda" if target_cuda_idx is not None else "auto"
    dev_idx_for_stats = target_cuda_idx if target_cuda_idx is not None else 0

    stats: Dict[str, Any] = {
        "embedding_patched": False,
        "lm_head_patched": False,
        "lm_head_tied_shared_owner": False,
        "vocab_size": 0,
        "hidden_size": 0,
        "num_embedding_shards": 0,
        "num_lm_head_shards": 0,
        "cb_groups_created": 0,
        "cb10_groups_created": 0,
        "cb11_groups_created": 0,
        "cb12_groups_created": 0,
        "unique_codebook_words_max": 0,
        "tail_exceptions_preserved_exact": 0,
        "raw_embedding_bf16_bytes": 0,
        "compressed_embedding_vram_bytes": 0,
        "raw_lm_head_bf16_bytes": 0,
        "compressed_lm_head_extra_vram_bytes": 0,
        "total_raw_bf16_bytes": 0,
        "total_compressed_vram_bytes": 0,
        "vram_saved_bytes": 0,
    }

    embed_slot = _find_input_embedding_slot(model)
    head_slot = _find_output_head_slot(model)

    extract_fn = getattr(zmb, "_extract_linear_or_conv1d")
    raw_embed_ptr: Optional[int] = None
    is_tied = False
    head_spec: Optional[Tuple[int, int, torch.Tensor, Optional[torch.Tensor], bool]] = None

    if embed_slot is not None:
        raw_embed_mod = embed_slot[2]
        raw_embed_ptr = int(raw_embed_mod.weight.data_ptr())
        stats["vocab_size"] = int(raw_embed_mod.num_embeddings)
        stats["hidden_size"] = int(raw_embed_mod.embedding_dim)

    if head_slot is not None:
        raw_head_mod = head_slot[2]
        if not isinstance(raw_head_mod, HybridResidentCodebookSharedLMHead):
            head_spec = extract_fn(raw_head_mod)
            raw_head_w = getattr(raw_head_mod, "weight", None)
            if (
                head_spec is not None
                and raw_embed_ptr is not None
                and isinstance(raw_head_w, torch.Tensor)
                and int(raw_head_w.data_ptr()) == raw_embed_ptr
                and head_spec[1] == stats["vocab_size"]
                and head_spec[0] == stats["hidden_size"]
            ):
                is_tied = True

    embed_replacement: Optional[HybridResidentCodebookEmbedding] = None
    if embed_slot is not None:
        ep, ea, raw_embed_mod = embed_slot
        raw_emb_bytes = int(raw_embed_mod.num_embeddings) * int(raw_embed_mod.embedding_dim) * 2
        # If tied and freeing original weights, drop lm_head's reference to the shared Parameter storage first
        # so freeing raw_embed_mod.weight immediately releases the dense [V, H] tensor before GPU upload!
        if is_tied and free_original_weights and head_slot is not None:
            raw_hw = getattr(head_slot[2], "weight", None)
            if isinstance(raw_hw, torch.Tensor):
                head_slot[2].weight = nn.Parameter(
                    torch.empty((0,), dtype=raw_hw.dtype, device="cpu"),
                    requires_grad=False,
                )

        embed_replacement = HybridResidentCodebookEmbedding.from_embedding(
            raw_embed_mod,
            max_single_weights=max_w,
            backend=eff_backend,
            compile_threads=compile_threads,
            release_cpu_plan_on_gpu=(release_cpu_plan_on_gpu and target_cuda_idx is not None),
            preload_cuda_device=target_cuda_idx,
            free_original_weight=free_original_weights,
            prefill_cublas_threshold=int(prefill_cublas_threshold),
            **dict(codebook_kwargs),
        )
        setattr(ep, ea, embed_replacement)
        del raw_embed_mod
        comp_emb_bytes = embed_replacement.gpu_vram_bytes(dev_idx_for_stats)
        stats["embedding_patched"] = True
        stats["num_embedding_shards"] = len(_iter_owner_shards(embed_replacement.owner))
        stats["raw_embedding_bf16_bytes"] = raw_emb_bytes
        stats["compressed_embedding_vram_bytes"] = comp_emb_bytes
        _accumulate_owner_plan_metrics(embed_replacement.owner, stats)

    if head_slot is not None:
        hp, ha, raw_head_mod = head_slot
        if isinstance(raw_head_mod, HybridResidentCodebookSharedLMHead):
            stats["lm_head_patched"] = True
            stats["lm_head_tied_shared_owner"] = bool(raw_head_mod.is_tied)
            stats["num_lm_head_shards"] = len(_iter_owner_shards(raw_head_mod.owner))
        elif is_tied and embed_replacement is not None:
            assert head_spec is not None
            head_bias = head_spec[3]
            del head_spec
            shared_head = HybridResidentCodebookSharedLMHead.from_shared_embedding(
                embed_replacement,
                bias=head_bias,
                prefill_cublas_threshold=int(prefill_cublas_threshold),
            )
            if target_cuda_idx is not None and shared_head.extra_bias_bf16 is not None:
                shared_head.extra_bias_bf16 = shared_head.extra_bias_bf16.to(
                    device=f"cuda:{target_cuda_idx}",
                    non_blocking=True,
                )
            setattr(hp, ha, shared_head)
            del raw_head_mod
            stats["lm_head_patched"] = True
            stats["lm_head_tied_shared_owner"] = True
            stats["num_lm_head_shards"] = stats["num_embedding_shards"]
            stats["raw_lm_head_bf16_bytes"] = 0
            stats["compressed_lm_head_extra_vram_bytes"] = shared_head.gpu_vram_bytes(dev_idx_for_stats)
        elif include_untied_lm_head:
            proxy_cls = getattr(zmb, "HybridResidentCodebookProxy", None)
            chunked_cls = getattr(zmb, "HybridResidentCodebookChunkedLinear", None)
            if proxy_cls is not None and isinstance(raw_head_mod, proxy_cls):
                grp_owner = raw_head_mod.group
                wrapped_head = HybridResidentCodebookSharedLMHead(
                    grp_owner,
                    in_features=int(raw_head_mod.in_features),
                    out_features=int(raw_head_mod.out_features),
                    bias=None,
                    hold_owner=True,
                    is_tied=False,
                    prefill_cublas_threshold=int(prefill_cublas_threshold),
                )
                setattr(hp, ha, wrapped_head)
                stats["lm_head_patched"] = True
                stats["num_lm_head_shards"] = 1
            elif chunked_cls is not None and isinstance(raw_head_mod, chunked_cls):
                wrapped_head = HybridResidentCodebookSharedLMHead(
                    raw_head_mod,
                    in_features=int(raw_head_mod.in_features),
                    out_features=int(raw_head_mod.out_features),
                    bias=None,
                    hold_owner=True,
                    is_tied=False,
                    prefill_cublas_threshold=int(prefill_cublas_threshold),
                )
                setattr(hp, ha, wrapped_head)
                stats["lm_head_patched"] = True
                stats["num_lm_head_shards"] = len(_iter_owner_shards(raw_head_mod))
            elif head_spec is not None:
                in_f, out_f = head_spec[0], head_spec[1]
                del head_spec
                untied_head = HybridResidentCodebookSharedLMHead.from_linear(
                    raw_head_mod,
                    max_single_weights=max_w,
                    backend=eff_backend,
                    compile_threads=compile_threads,
                    release_cpu_plan_on_gpu=(release_cpu_plan_on_gpu and target_cuda_idx is not None),
                    preload_cuda_device=target_cuda_idx,
                    free_original_weight=free_original_weights,
                    prefill_cublas_threshold=int(prefill_cublas_threshold),
                    **dict(codebook_kwargs),
                )
                setattr(hp, ha, untied_head)
                del raw_head_mod
                if stats["vocab_size"] == 0:
                    stats["vocab_size"] = out_f
                    stats["hidden_size"] = in_f
                raw_h_bytes = out_f * in_f * 2
                comp_h_bytes = untied_head.gpu_vram_bytes(dev_idx_for_stats)
                stats["lm_head_patched"] = True
                stats["lm_head_tied_shared_owner"] = False
                stats["num_lm_head_shards"] = len(_iter_owner_shards(untied_head.owner))
                stats["raw_lm_head_bf16_bytes"] = raw_h_bytes
                stats["compressed_lm_head_extra_vram_bytes"] = comp_h_bytes
                _accumulate_owner_plan_metrics(untied_head.owner, stats)
            else:
                head_spec = None
        else:
            head_spec = None

    if free_original_weights:
        gc.collect()
        if target_cuda_idx is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    tot_raw = int(stats["raw_embedding_bf16_bytes"]) + int(stats["raw_lm_head_bf16_bytes"])
    tot_comp = int(stats["compressed_embedding_vram_bytes"]) + int(
        stats["compressed_lm_head_extra_vram_bytes"]
    )
    stats["total_raw_bf16_bytes"] = tot_raw
    stats["total_compressed_vram_bytes"] = tot_comp
    stats["vram_saved_bytes"] = max(0, tot_raw - tot_comp)
    return stats


__all__ = [
    "DEFAULT_MAX_SINGLE_CODEBOOK_WEIGHTS",
    "HybridResidentCodebookEmbedding",
    "HybridResidentCodebookSharedLMHead",
    "is_prefill_last_token_logits_only",
    "patch_shared_embedding_and_head",
    "prefill_last_token_logits_only",
    "prefill_last_token_only",
    "prune_prefill_lm_head_logits",
]
