# The `N^2.25` Barrier Is a Model, Not a Law: Exact `O(N^2 log N)` Incidence Kernels, Zero-Multiplier Engines, and Sub-2-Byte LLM Acceleration

[![Paper Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25364915.svg)](https://doi.org/10.5281/zenodo.25364915)
[![Software Archive DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25366145.svg)](https://doi.org/10.5281/zenodo.25366145)


Self-contained formal verification (`118` Lean 4 public theorems across `4` pure-MIT modules over `Mathlib4`, `0` `sorry`, `0` `native_decide`, `0` custom axioms; sharing `7` self-contained `CartesianGridBoundary` theorems with Companion Paper 1's `126` theorems for `237` distinct theorems total), dedicated Google Cloud 4th-Gen Intel Xeon Sapphire Rapids (`c3-standard-22`, `Platinum 8481C`, `GCC 11.4 -O3 -march=native`) C11 + 22-thread Pure-Rust + `FLINT 0.9.0` benchmark suite (**canonical projective-prefix pure-Rust `SM 7.0+` GPU PTX [`54.3 ms` on Cloud `NVIDIA L4`; `81.7 ms` on RTX 3060 Ti] outrunning GPU `cuBLAS` `FP64` by `341.67x–793.8x`, approximate `cuBLAS` `FP32` by `14.11x–17.42x`, and Ada Tensor-Core `INT8` [`74.4 ms`] by `1.37x` [`2.26x` on 24-bit `B`]**, **22-thread pure-Rust CPU [`0.836 s`] outrunning all 11 physical Sapphire Rapids AVX-512 OpenBLAS `DGEMM` cores combined [`9.46 s`] by `11.30x`**, and 1-thread C11 [`3.75 s`] beating 1-thread AVX-512 `DGEMM` [`107.88 s`] by `28.73x` [`5.31x` cold] and 1-thread hardware `AMX-INT8` [`4.88 s`] by `1.30x` [`11.82x` on 24-bit `B`, `25.63x` in 22-T Rust] at `N = 15,625`, `6.60x` [`2.20x` vs. 11-core in 22-T Rust] at `N = 3,125`, cutting `N = 15,625` transform additions by `3.37x` and 4-tap total ops `21.24B -> 7.51B`; block-tiled `F_5^d` padding beating unpadded 1-thread AVX-512 `DGEMM` by `1.34x-2.47x` at `n = 1,024, 2,500`; `2.35x` vs. C11 CSR, `5.22x` vs. SuperLU, and **`3,259x` cold / `63.2x` vs. cached inverse against `FLINT 0.9.0` `nmod_mat`** on degree-3 `PortAction`/`PortSolve`; prepared `O(N)`-block `22,595`-bit hidden-shuffled determinants **`29,450x` faster prepared and `3,184x` faster cold than `FLINT` `fmpz_mat.det()`** [`414,725x` vs. 814-prime C11 modular Gauss]; `44.9x` prepared / `34.2x` cold projective `4x4`-line `Q`-solves vs. `FLINT` Dixon `fmpq_mat.solve()`; 384-bit-guarded + certified `< 2^53` `FP64` SIMD unimodular unit-shear perturbations + continued updates `< (1/2) N^(9/4)` [`1.51x` faster than 1-T AVX-512 BLAS low-rank at `N = 3,125, r = s = 1`]; compact `K64` sub-panel zero-multiplier `CSD-Horner-T5` shrinking live sparse plans by `2.11x-4.44x` [`2.76x` smaller than dense `FP64`], beating Classical C11 multiply outright by `2.78x-12.75x`, and **beating 1-thread AVX-512 `DGEMM` by `6.55x` in 22-thread pure Rust [`3.03` vs. `19.84 ms`; `1.86x` at `625^2`] with `0` multiplications**; and zero-multiplier BF16 `SharedTernaryHornerT4` beating 128-bin accumulation by `2.53x-5.67x` with `2.23x-3.74x` partitioned mixed-drive speedups), plug-and-play cross-platform (**Linux & Windows**) pure-Rust multi-core AVX2 + universal `SM 7.0+` & `SM 8.0+` (`Volta V100` through `Blackwell B200`, `0` `.local` spill bytes across all `51/51` Engine I, Engine II, 2D `BCCB`, & `cb10-12` + `mma.sync` kernels) CUDA PTX (`0.87-15.62 ms`, single-rounded affine `[W | b]` `0x3f81`, infinite-precision `i576` `Z * 2^-266` residual streams, `772.1x` shift collapse on `Qwen2.5-7B` `DownProj`, and `951 GOPS` zero-mul `INT8`/`INT64` GPU GEMM through `K = 140,000`) open-weight drop-in suite (`pip install ./rust_backend`, `patch_exact_zero_mul_bf16(model)` patching all `197/197` linear layers of `Qwen2.5-1.5B` inside `1.825 GiB` peak VRAM on a shared 8 GB GPU in `18.42 s` [`~5.8 s` unshared] with `0 / 1,519,360` CPU-vs.-GPU or `b=1` vs. `9` logit mutations and `0` fallback to `F.linear`), Icarus Verilog 12.0 (`277/277` assertions) + Yosys 0.52 Xilinx 7-series `0 DSP48E1`, `0 RAMB18E1` SystemVerilog RTL (`resident_plan_tile.sv`, `t4_horner_tile.sv` [`3.69x-3.83x` fewer clocks than 2-clk RMW], and `bf16_round_exact.sv`), and arXiv LaTeX manuscript bundle.

For the companion formal audit of algebraic-circuit permanent boundaries and prose--Lean specification splits in both Claude's `VP != VNP` and OpenAI's `N^(9/4)` matrix-exponent releases (`126` Lean 4 theorems), see Companion Paper 1 ([10.5281/zenodo.25391003](https://doi.org/10.5281/zenodo.25391003); Lean 4 archive: [SteamPunkPhysics/The-Map-Is-Not-the-Territory-Lean](https://github.com/SteamPunkPhysics/The-Map-Is-Not-the-Territory-Lean), [10.5281/zenodo.25391308](https://doi.org/10.5281/zenodo.25391308)).

---

## Plug-and-Play Open-Weight LLM Quickstart (Linux & Windows)

> **Start Here for Plain-English + Deep Architectural Guide:** See [`WHITE_PAPER_HOW_AND_WHY.md`](WHITE_PAPER_HOW_AND_WHY.md) for the Executive Summary, Elevator Pitch, Headline Scoreboards, how Paper 1 & Paper 2 unite inside `rust_backend/`, and 60-second plug-and-play examples.

```bash
# 1. One-command install (from cloned repo, OR directly from GitHub; precompiled SM 7.0+ & SM 8.0+ PTX included)
pip install ./rust_backend
# Or directly without cloning: pip install "git+https://github.com/SteamPunkPhysics/Matrix-Efficiency-Zero-Mul-Engines.git#subdirectory=rust_backend"

# 2A. One-command 7-Lever Hybrid GPU LLM CLI (-26% to -37% VRAM, 0-ULP weights, 0 B scratch, faster B=1..16, 8 GB auto-stream)
python -m zero_mul_bf16 --model Qwen/Qwen2.5-3B --max-new-tokens 64 --hybrid-gpu

# 2B. One-command zero-multiplier CLI demo & live batch=1 vs batch=9 bit-invariance audit
python -m zero_mul_bf16 --model Qwen/Qwen2.5-1.5B --max-new-tokens 32 --verify-batch-invariance
```

```python
# 3A. One-line 7-Lever Hybrid GPU preprocessor (1.25-1.50 B/wt cb10-12 + 0-scratch mma.sync + FusedSwiGLU + CUDAGraph + AutoStream)
from zero_mul_bf16 import patch_hybrid_gpu_llm, patch_exact_zero_mul_bf16, answer_questions_shared_owner
patch_hybrid_gpu_llm(model, device="cuda")  # 1.5B: 53.5%-59.5% of Stock wait (57.5 tok/s); 3B: 4.81 GiB 8GB fit; 7B: 11.25-11.56 GiB 12GB fit & 5.92 GiB 8GB stream!

# 3B. Certified 0-multiplier exact BF16 drop-in (0 multiplications, 0/N CPU-vs-GPU & batch-size drift)
patch_exact_zero_mul_bf16(exact_model)
exact_model.cuda()
```

---

## Directory Layout

- `LICENSE` — MIT license for all software, hardware RTL, and Lean 4 formalizations; CC-BY-4.0 for manuscript prose.
- `WHITE_PAPER_HOW_AND_WHY.md` — Companion architectural white paper (Elevator Pitch, One-Liners, Headline Scoreboards, Three-Model Paper 1 + Paper 2 synthesis, 7-lever GPU & `0-DSP` silicon walkthrough, and 60-second quickstarts).
- `AI_DISCLOSURE_AND_PROVENANCE.md` — Authorship, AI disclosure, toolchain, and verification provenance manifest.
- `manuscript/`
  - `main.tex` & `main.pdf` — **arXiv Primary Edition** (`\author{Shiva Meucci}`, compliant with arXiv human-only authorship policy, with AI assistance disclosed in **Acknowledgments**).
  - `main_hexagon.tex` & `main_hexagon.pdf` — **3-Author Collaboration Mirror** (`\author{Shiva Meucci \and Gemini 4 Carbon \and GPT 6.2 Astra}`).
- `lean/`
  - `lean-toolchain` — `leanprover/lean4:v4.28.0-rc1`
  - `lakefile.toml` & `lake-manifest.json` — Pinned identically to `leanprover-community/mathlib4` commit `507f18fc9044549fc730d8d0270521e3b090360a`.
  - `PaperProofs.lean` — Root import module across all four formal modules (`118` public theorems total):
    - `PaperProofs/CartesianGridBoundary.lean` (`7` theorems) — Infinite Cartesian-grid polynomial and rational-branch formal identity forcing separating Model 1 generic indeterminate circuits from Models 2 and 3.
    - `PaperProofs/HyperplaneIncidence.lean` (`41` theorems) — Projective `F_5^d` decomposition, universal-ring incidence inversion, 4-term forward (`AB`) and transpose (`A^T G`) products, slice-mode / 5-point affine-line / Boyer-Moore reference-row recovery, projective `4x4`-line contrast decoupling, 2-adic valuation exponent uniqueness (`odd_mul_two_pow_inj`), `F_5^d` unit-basis coordinate identification (`f5_basis_pairing_identifies_coord`), complete signed origin-plus-contrast determinant factorization (`det_total_plus_contrast_factorization_exact`), and centered `4x4` slice Gram determinant (`gram4_slice_block_det_exact`).
    - `PaperProofs/Sub225Complexity.lean` (`42` theorems) — Zero-multiply 4-zero sparse and all-stage canonical projective-prefix radix-5 butterfly identities & `(Z/5Z)^x` residue lookup (`projectivePrefix_forward_formula`, `projectivePrefix_concrete_counts`, `projectivePrefix_residue_lookup_exact`, `projectivePrefix_fourTap_crossings`), pruned addition closed forms, sub-`N^(9/4)` and sub-`(1/2) N^(9/4)` crossings, single-block (`K < 5n`) and block-tiled arbitrary don't-care padded-column completion (`blockTiled_arbitraryColCompletion_matmul_extract_exact`) arbitrary-`n` padding, constructive `2x2` and `3x3` unimodular unit-shear full-rank perturbation blocks for every `N >= 2`, sharp small-`N` (`N >= 258`, `1,298`, `4,098`) and refreshed-factor quarter-power-rank (`refreshed_factor_continued_product_exact`, `refreshed_factor_quarter_power_rank_below_half_n225`, `mean(r + s) <= N^(1/4)/8` over `Q >= 9N^(3/4)` updates for every integer `N >= 1`) setup-inclusive sub-`(1/2) N^(9/4)` continued updates, and degree-3 port-connector compression, bidiagonal recurrence, and rank-`r` Woodbury exact linear solves.
    - `PaperProofs/SharedTernaryHorner.lean` (`28` theorems) — Canonical Non-Adjacent Form (`NAF`) recoding, uniqueness, and exact 128-odd-BF16-mantissa trit bounds (`bf16_odd_mantissas_naf_stats`), bijective 4-column (`[-40, +40]`) and 5-column (`[-121, +121]`) ternary indexing, `[AddCommGroup R]`-typed zero-multiplier `lookupT4_eq_four_applyAdd`, `lookupT5_eq_five_sum`, `hornerT4MatMul`, `hornerT5MatMul`, single-projection affine `hornerT4Affine` (`hornerT4Affine_exact`), multi-layer lossless dyadic residual accumulator `hornerT4ResidualAccum` (`hornerT4ResidualAccum_exact`), and `S`-subpanel `hornerT5SubpanelMatMul` (`hornerT5Subpanel_exact`) evaluators and `[CommRing R]` exactness theorems.
  - `verify_lean.py` & `lean_verification_receipt.json` — Automated `lake build`, theorem-signature extraction, and `#print axioms` check across all `118` public theorems (`0` `sorry`, `0` custom axioms).
- `code/`
  - `matrix_minimal.h` & `matrix_minimal.c` — Standalone portable ISO C11 library (MSVC `19.50.35728` `/O2 /MT /LD /std:c11 /W4 /WX` and strict GCC `11.4.0 -O3 -march=native -std=c11 -Wall -Wextra -Wpedantic -Werror`, `0` warnings) implementing pruned radix-5 incidence, retained `Z = R B`, single-block and block-tiled arbitrary-`n` padding (`matmul_incidence_tiled_padded_c11`), 4-term transpose, 2,048-bit `O(N log N)` projective `4x4`-line rational solves, blind `O(N^2 log N)` 2-adic/`gcd` hidden-shuffled `F_5^d` chart discovery (`N^2` cells) & prepared `O(N)`-block multi-limb exact signed determinants (`22,595` bits at `N = 625`), compiled C11 multi-prime Hadamard-bounded modular Gauss & CSR/Gaussian comparators, degree-3 `PortAction` & `PortSolve` (`N = 2n^2 - n` up to `8,128`), 128-bit-guarded Boyer-Moore additive recovery, unimodular shears & 384-bit-guarded staged `3(r+s)N^2` continued updates, compact `K64` sub-panel 0-mul `CSD-Horner-T5` (`csd_horner_t5_cpu_*`, `2.78x-12.75x` faster than Classical C11), and matched 8-drive & partitioned mixed-drive exact BF16 engines (`SharedTernaryHornerT4`, `bf16_shared_ternary_horner_t4_partitioned_c11`, `CertifiedFastMul`, `Mode 0`, `128-Odd-Bin`, `Per-Cell 576b`).
  - `resident_plan_tile.sv`, `t4_horner_tile.sv`, `bf16_round_exact.sv`, `tb_resident_plan_tile.sv`, `tb_t4_horner_tile.sv`, `verify_rtl.py`, & `rtl_synthesis_receipt.json` — Zero-stall `0`-DSP, `0`-bucket-BRAM SystemVerilog RTL for both `Mode 0` and 4-slot `SharedTernaryHornerT4`, verified across `277/277` Icarus Verilog `12.0` assertions (`145` + `132`) and Yosys `0.52` Xilinx 7-series synthesis (`7/7` targets at `0 DSP48E1`, `0 RAMB18E1`).
  - `build_code.ps1`, `build_receipt.json`, `check_vectorizer_and_multicore.py`, `benchmark_against_prior_methods.py`, & `benchmark_results.json` — Native C11 build, vectorizer/multicore audit, targeted regression checks, and controlled Cloud Xeon (`c3-standard-22`, `Platinum 8481C`, `FLINT 0.9.0`) Experiments 1-7 & 9 benchmark suite.
- `rust_backend/`
  - `pyproject.toml`, `setup.py`, `build.sh`, `build_all.ps1`, `Cargo.toml`, `Cargo.lock`, `src/t4_core.rs`, `src/cb10_core.rs`, `src/cb12_core.rs`, `src/cb_gather.rs`, `src/incidence_core.rs`, `src/t5_core.rs`, `src/odd128_core.rs`, `src/lib.rs`, `src/bin/qwen_safetensors_cli.rs`, `src/bin/matrix_bench_cli.rs`, `device/` (`build/t4_zero_mul_sm70.ptx`), `device_sm80/` (`build/t4_cb_mma_sm80.ptx`), & `win_bridge.c` — Cross-platform Linux (`libzero_mul_bf16_rust.so`) & Windows (`zero_mul_bf16_rust.dll`) `#![no_std]` Rust multi-core AVX2 + zero-spill pure-Rust `nvptx64-nvidia-cuda` (`SM 7.0+` & `SM 8.0+` `mma.sync`, `0` `.local` spill bytes across all `51/51` PTX entry points) GPU PTX suite implementing Engine I (`F_5^d` radix-5, $k$-tap, 4-term hybrid through `N = 15,625`), Engine II (compact `K64` sub-panel `T5`, `640`-block `u16` `T4` with partitioned mixed-drive AVX2, single-rounded affine `[W | b]` & GPU `i576` dyadic accumulator, `Odd128` Mode 0, and `.shared`-SRAM-tiled zero-mul `INT8 -> INT32/INT64` GPU GEMM), single-CTA `.shared`-SRAM fused 2D-FFT `BCCB` PTX, and the `1.25-1.50 B/wt` lossless sign-split `cb10`/`cb11`/`cb12` + `u16` CSR tail + 3-gear on-chip Tensor-Core `mma.sync` engine.
  - `zero_mul_bf16.py`, `_hybrid_embed_head.py`, `_hybrid_cudagraph.py`, `_hybrid_autostreamer.py`, `_hybrid_bccb.py`, `matrix_breakthrough_solvers.py`, `benchmark_open_weight_qwen.py`, `benchmark_cloud_qwen_4way.py`, `benchmark_cloud_gpu_l4.py`, `rust_qwen_benchmark_receipt.json`, `cloud_qwen_4way_benchmark_receipt.json`, & `cloud_gpu_l4_hybrid_receipt.json` — `pip install ./rust_backend` package verified on Cloud `NVIDIA L4` (`24 GB` GDDR6, `SM 8.9`) across **10 untouched open-weight models in 5 major families (`OpenAI GPT-2` `124M`/`1.56B`, `Meta Llama-3.2` `1.24B`/`3.21B` & `Llama-3.1-8B` `8.03B`, `Microsoft Phi-3.5-mini` `3.82B`, `Mistral-7B-v0.3` `7.25B`, and `Qwen2.5-1.5B/3B/7B`)**: (1) `-23.0%` to `-28.6%` total model weight VRAM (`-37.4%` on `cb10` blocks) at `0` ULP weight loss and **`0` bytes of global unpack scratch** (`GPT-2`/`XL`: `B=1` wait cut down to **`28.6%` [`3.50x`] / `56.1%` [`1.78x`]** of Stock; `Llama-3.2-1B/3B`: wait cut to **`59.7%` [`1.68x`] / `86.7%` [`1.15x`]**, `4.30 GiB` 8 GB fit; `Phi-3.5-mini`: `5.08 GiB` weights, `2.45 s` 16-Q [`75.4%` of Stock batched]; `Qwen2.5-1.5B/3B/7B`: `1.5B` wait cut to **`53.5%–59.5%` [`57.5 tok/s`]**, `3B` **`4.81 GiB` peak** 8 GB fit, `7B` **`11.25–11.56 GiB` peak** 12 GB fit & **`83.2%` wait [`+20.2%`, `2.01 s` 16-Q = `54.0%` of Stock batched]**; `Mistral-7B-v0.3`: **`83.3%` wait [`+20.0%`] & `2.24 s` 16-Q [`53.8%` of Stock batched, `1.86x`]**; `Llama-3.1-8B`: **`82.2%` wait [`+21.6%`] & `2.17 s` 16-Q [`59.9%` of Stock batched, `1.67x`]**, **plus live 8 GB Home-Card Double-Buffered Async Auto-Streaming running `Qwen2.5-7B` in `5.92 GiB` peak [`12.67 s` 16-Q = `51.3%` of Stock seq] and `8.03B` `Llama-3.1-8B` in `7.09 GiB` peak `< 8 GB` [`15.27 s` 16-Q = `59.1%` of `16.85 GiB` Stock seq]**; fused `cb10`+`mma.sync` blocks `1.21x-2.12x` across all 18 `B=1,4,16` tests; optional NLL-gated single-CTA `.shared` 2D-FFT `BCCB` `0.87x` at `d=1536` and `1.05x-2.07x` faster than `cuBLAS` `BF16` at `B=1` across `d=2048..4096`); (2) certified zero-multiplier exact BF16 (`patch_exact_zero_mul_bf16`, `ExactDyadicAccumulator`, `0` batch drift across `GPT-2`, `GPT-2-XL`, `Llama-3.2-1B`, and `Qwen2.5` vs. `83.3%-100.0%` `cuBLAS` mutations and up to `14/16` flipped answers); and (3) compiled `RustIncidenceLinear` & `matrix_breakthrough_solvers.py` (`369.0x`/`9.19x` vs. `cuBLAS` `FP64`/`FP32` [`311.5 -> 0.844 ms`] on `15,625 x 256` + `1.82x` `N = 3,125` 3-bank Shared-`Z` on Cloud `L4`, `341.7x–793.8x` [`18.55 s -> 54.3 ms` on `L4`, `1.37x` vs. TC-`INT8`] at `N = 15,625^2`, `ArbitraryShapeIncidenceLinear`, `Degree3PortSolver`, `ShuffledF5ExactDeterminantAndSolve`, `ContinuedGenericBaseUpdater`).

---

## Reproduction Instructions (From Archive Root)

### 1. Verify All 118 Lean 4 Theorems (`0` `sorry`, Standard Core Axioms Only)

```powershell
Set-Location lean
python verify_lean.py
Set-Location ..
```

### 2. Compile Native C11 Kernels, Verify Icarus/Yosys RTL Synthesis, and Run Experiments 1-7 & 9

```powershell
Set-Location code
powershell -ExecutionPolicy Bypass -File build_code.ps1
python verify_rtl.py
python benchmark_against_prior_methods.py
Set-Location ..
```

### 3. Build Cross-Platform Rust AVX2 + `SM 7.0+` CUDA PTX Backend and Benchmark Open-Weight `Qwen2.5`

```bash
# Linux:
cd rust_backend && ./build.sh && python3 benchmark_open_weight_qwen.py && cd ..
```

```powershell
# Windows:
Set-Location rust_backend
powershell -ExecutionPolicy Bypass -File build_all.ps1
python benchmark_open_weight_qwen.py
Set-Location ..
```

### 4. Compile Manuscript Editions (`arXiv` and `Mirror`)

```powershell
Set-Location manuscript
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main_hexagon.tex
pdflatex -interaction=nonstopmode -halt-on-error main_hexagon.tex
pdflatex -interaction=nonstopmode -halt-on-error main_hexagon.tex
Set-Location ..
```
