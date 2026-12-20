"""Compare Qwen2.5-1.5B BF16 logits for the same prompt alone and in batch 9."""

from __future__ import annotations

import argparse
import gc
import math
from dataclasses import dataclass

import torch

MODEL = "Qwen/Qwen2.5-1.5B"
# Pin the snapshot in rust_qwen_benchmark_receipt.json for both loads and the tokenizer.
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
PROMPT = "Explain why exact arithmetic matters in matrix computation:"


@dataclass(frozen=True)
class Comparison:
    changed: int
    total: int
    max_shift: float
    flips: int
    final_ids: tuple[int, int]


def compare_logits(alone: torch.Tensor, batched: torch.Tensor) -> Comparison:
    """Compare one path's [prompt positions, vocabulary] tensors, including signed zero."""
    if alone.ndim != 2 or alone.shape != batched.shape or not alone.numel():
        raise ValueError("Expected matching, nonempty [positions, vocabulary] logits")
    if alone.dtype != torch.bfloat16 or batched.dtype != torch.bfloat16:
        raise ValueError("Expected native BF16 logits from both forwards")
    changed = (alone.view(torch.int16) != batched.view(torch.int16)).sum().item()
    max_shift = (alone.float() - batched.float()).abs().max().item()
    if not math.isfinite(max_shift):
        raise ValueError("Non-finite logit shift")
    first, second = alone.argmax(dim=-1), batched.argmax(dim=-1)
    return Comparison(
        changed=changed,
        total=alone.numel(),
        max_shift=max_shift,
        flips=(first != second).sum().item(),
        final_ids=(first[-1].item(), second[-1].item()),
    )


@torch.inference_mode()
def measure(model, batch1, batch9) -> tuple[Comparison, Comparison]:
    """Keep the published 1 -> 9 order, then repeat batch 1 as a control."""
    alone = model(batch1, use_cache=False).logits[0].cpu()
    batched = model(batch9, use_cache=False).logits[0].cpu()
    repeated = model(batch1, use_cache=False).logits[0].cpu()
    if alone.shape != (batch1.shape[1], model.config.vocab_size):
        raise ValueError("Expected every prompt position and the full vocabulary")
    return compare_logits(alone, batched), compare_logits(alone, repeated)


def report(tokenizer, stock_run, exact_run) -> None:
    stock, stock_repeat = stock_run
    exact, exact_repeat = exact_run
    rows = (("Stock PyTorch/cuBLAS", stock), ("Our exact zero-mul", exact))
    print(f"\n{'Batch 1 vs 9':<21} {'Changed BF16 logits / total (%)':>32}  {'Max |shift|':>11}  Top-1 flips")
    for name, result in rows:
        counts = f"{result.changed:,} / {result.total:,} ({100 * result.changed / result.total:.1f}%)"
        print(f"{name:<21} {counts:>32}  {result.max_shift:11.10g}  {result.flips:>11}")
    print(
        f"Repeat alone (1 vs 1): Stock {stock_repeat.changed:,} changed, "
        f"exact zero-mul {exact_repeat.changed:,} changed."
    )
    if stock.changed and not exact.changed and not exact_repeat.changed:
        print(
            f"Stock BF16 changed {stock.changed:,} scores, but our exact zero-mul method "
            f"kept all {exact.total:,} bit-for-bit identical."
        )
    if stock_repeat.changed or exact_repeat.changed:
        print("Scores also changed without batching. See the repeat counts above.")
    for name, result in rows:
        a, b = result.final_ids
        if a != b:
            print(
                f"{name} next token at the final position: "
                f"batch 1 {a} {tokenizer.decode([a])!r} -> batch 9 {b} {tokenizer.decode([b])!r}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-files-only", action="store_true", help="Use only the Hugging Face cache.")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Use CUDA PyTorch on an NVIDIA GPU with BF16 support.")

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from zero_mul_bf16 import (
        _build_batch9_for_invariance,
        is_gpu_ptx_available,
        patch_exact_zero_mul_bf16,
        release_all_gpu_resources,
    )

    try:
        if not is_gpu_ptx_available():
            parser.error("The CUDA PTX backend is unavailable. Check the NVIDIA driver and backend build.")
    except OSError as exc:
        parser.error(str(exc))

    device = torch.device("cuda:0")
    print(
        f"GPU {torch.cuda.get_device_name(device)} | PyTorch {torch.__version__} | "
        f"CUDA {torch.version.cuda} | Transformers {transformers.__version__}",
        flush=True,
    )
    source = dict(revision=REVISION, local_files_only=args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **source)
    ids, length = _build_batch9_for_invariance(tokenizer, PROMPT)
    batch1, batch9 = ids[:1].to(device), ids.to(device)
    print(f"Prompt ({length} positions): {PROMPT}", flush=True)

    def load_model():
        return AutoModelForCausalLM.from_pretrained(
            MODEL, **source, torch_dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()

    model = load_model()
    print(f"{MODEL} revision {getattr(model.config, '_commit_hash', None) or REVISION}", flush=True)
    stock = measure(model.to(device), batch1, batch9)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("Preparing exact BF16 CUDA plans...", flush=True)
    model = load_model()
    layers = sum(isinstance(m, torch.nn.Linear) for m in model.modules())
    stats = patch_exact_zero_mul_bf16(
        model,
        backend="cuda",
        include_lm_head=True,
        free_original_weights=True,
        release_cpu_plan_on_gpu=True,
        batch_invariant_attention=True,
    )
    if not layers or stats["linear_layers_patched"] != layers:
        raise RuntimeError("Expected the exact patch to cover every Qwen linear layer")
    if getattr(model.config, "_attn_implementation", None) != "zero_mul_batch_invariant":
        raise RuntimeError("Batch-invariant eager attention was not installed. Check Transformers compatibility.")
    try:
        exact = measure(model.to(device), batch1, batch9)
    finally:
        release_all_gpu_resources()
    report(tokenizer, stock, exact)
    return int(any(result.changed for result in exact))


if __name__ == "__main__":
    raise SystemExit(main())
