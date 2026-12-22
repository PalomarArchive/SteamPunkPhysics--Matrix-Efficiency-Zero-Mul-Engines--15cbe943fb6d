# AI Disclosure and Provenance Manifest (Paper 2 — arXiv Release)

**Title:** *The `N^2.25` Barrier Is a Model, Not a Law: Exact `O(N^2 log N)` Incidence Kernels, Zero-Multiplier Engines, and Sub-2-Byte LLM Acceleration*  
**Author & Research Director:** Shiva Meucci  
**AI Assistance Disclosed:** Google `Gemini 4 Carbon`, OpenAI `GPT 6.2 Astra`  
**Date:** December 17, 2026  
**Companion Complexity Audit (Hexagon):** Shiva Meucci, *The Map Is Not the Territory: When Zero-`sorry` Lean Proofs Quietly Change the Theorem in Claude's `VP != VNP` and OpenAI's `N^(9/4)` Releases*, December 2026 (`128` Lean 4 theorems; `https://hexagonmath.org/2612.03980v1`, `https://doi.org/10.5281/zenodo.25391003`, Palomar `PALOMAR-2026-12-21-000029`).

---

## 1. Provenance and Authorship Compliance

Human-directed research conceived, scoped, and supervised by **Shiva Meucci**. In strict compliance with arXiv's human-only authorship and generative-AI tool reporting policy, `manuscript/main.tex` lists `\author{Shiva Meucci}` as sole author—assumed with full human responsibility for all contents—with transparent disclosure of AI tool assistance (`Google Gemini 4 Carbon` and `OpenAI GPT 6.2 Astra`) in the **Acknowledgments** section. Every formal theorem in `lean/` is checked by the Lean 4 kernel (`v4.37.1`), every RTL module in `code/` is simulated in Icarus Verilog `12.0` and synthesized in Yosys `0.52`, and every C11 and cross-platform Rust AVX2 / `SM 7.0+` CUDA PTX kernel is verified against untimed exact arithmetic oracles.

---

## 2. Toolchains and Verification Environments

- **Formal Proof Kernel & Pinned Library Dependency:**
  - Lean 4 Toolchain: `leanprover/lean4:v4.37.1` (`Lean version 4.37.1`, `Lake version 5.0.0-src+6be762c`)
  - Library Dependency: `leanprover-community/mathlib4` pinned identically to commit `58f6e1abecd1dd1ec62c854c5c1d0aa266502bcf` in both `lakefile.toml` and `lake-manifest.json`.
  - Verification Coverage: `158` public theorems across `4` modules under the repository's MIT license (`CartesianGridBoundary.lean` [7], `HyperplaneIncidence.lean` [73], `Sub225Complexity.lean` [46], `SharedTernaryHorner.lean` [32], with `11` principal theorems audited in `Challenge.lean` / `comparator.json`; sharing the `7` self-contained `CartesianGridBoundary` theorems with Companion Paper 1's `128` theorems for `279` distinct machine-checked theorems total), `lake build` exit code `0`, `0` `sorry`, `0` `native_decide`, `0` custom axioms (`#print axioms` subset of `{propext, Classical.choice, Quot.sound}`).
- **Compiled C11, Cross-Platform Pure-Rust AVX2 + `SM 7.0+` CUDA PTX, and Synthesized RTL Environments:**
  - Native C11 Compilers: `GCC 11.4.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Wpedantic -Werror -shared -fPIC`, `0` warnings, `code/benchmark_results.json`) and Microsoft Visual C++ `19.50.35728` for x64 (`/O2 /MT /LD /std:c11 /W4 /WX`, `0` warnings, `code/build_receipt.json`).
  - Pure-Rust Host & GPU Device Toolchain: `rustc 1.85.1` (`4eb161250 2025-03-15`) compiling `#![no_std]` multi-core x86_64 AVX2 (`zero_mul_bf16_rust.dll` on Windows, `libzero_mul_bf16_rust.so` on Linux, and standalone `matrix_bench_cli` / `qwen_safetensors_cli`) and universal `SM 7.0+` / `SM 8.0+` pure-Rust GPU PTX (`--target nvptx64-nvidia-cuda -Zbuild-std=core`, `rust_backend/build/t4_zero_mul_sm70.ptx` [`47` entry points] + `rust_backend/build/t4_cb_mma_sm80.ptx` [`4` Tensor-Core `mma.sync` entry points], `0` `.local` spill bytes across all `51/51` Engine I + Engine II + Hybrid Codebook + 2D-FFT `BCCB` PTX entry points, Volta `V100` through Blackwell `B200`) packaged for `pip install ./rust_backend` and verified on both a local `NVIDIA GeForce RTX 3060 Ti` (`rust_backend/rust_qwen_benchmark_receipt.json`) and a dedicated Google Cloud `g2-standard-8` `NVIDIA L4` (`24 GB` GDDR6, `SM 8.9`, `PyTorch 2.9.1+cu129`, `rust_backend/cloud_gpu_l4_hybrid_receipt.json`) plus Cloud Xeon `c3-highmem-8` (`rust_backend/cloud_qwen_4way_benchmark_receipt.json`).
  - RTL Simulation & Synthesis Toolchain: `Icarus Verilog version 12.0 (stable)` (`277/277` assertions passed across `resident_plan_tile.sv` [145] and `t4_horner_tile.sv` [132]) and `Yosys 0.52` (`synth_xilinx -family xc7`: `0 DSP48E1`, `0 RAMB18E1`, `0 RAMB36E1` across all 7 targets; `code/rtl_synthesis_receipt.json`).
  - Dedicated Cloud Xeon CPU Benchmark Host: Google Cloud `c3-standard-22` (`Intel(R) Xeon(R) Platinum 8481C CPU @ 2.70GHz`, `11` physical Sapphire Rapids cores / `22` vCPUs, `88 GB` DDR5, `Ubuntu Linux 6.8.0-1077-gcp`, `CPython 3.10.12`, `NumPy 2.2.6`, `scipy-openblas 0.3.29`, `python-flint 0.9.0`, `PyTorch 2.14.1+cpu`) with `OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS=1` pinned to logical CPU `4` plus unpinned 22-vCPU comparators (`code/benchmark_results.json`).

---

## 3. Packaged Archives

- **`paper2_arxiv_upload.zip`:** Direct one-step arXiv Submission System v1.5 archive (`/00README.json` + root `/main.tex` + `/anc/` ancillary verification suite with `158` Lean 4 theorems, C11, 0-DSP SystemVerilog RTL, pure-Rust + `SM 7.0+`/`8.0+` CUDA PTX source & drop-in LLM runtime, White Paper, and receipts; zero `.pdf` or `.aux`/`.log` build artifacts).
- **`paper2_arxiv_source.zip`:** Minimal TeX-only arXiv upload bundle (`/00README.json` + root `/main.tex` with self-contained inline bibliography, zero external BibTeX or image dependencies).
- **`paper2_arxiv_release_package.zip`:** Complete Zenodo / GitHub archival verification package (`main.pdf`, `.zenodo.json`, `WHITE_PAPER_HOW_AND_WHY.md`, `158` Lean 4 theorems + verification receipt, C11 library + Cloud Xeon Experiments 1-7 & 9 benchmark + 0-DSP SystemVerilog tiles + Icarus/Yosys Xilinx 7-series synthesis receipt, plug-and-play cross-platform pure-Rust multi-core AVX2 + universal `SM 7.0+` / `SM 8.0+` CUDA PTX [`51/51` zero-spill kernels] drop-in LLM package + 10-model benchmark receipts, `AI_DISCLOSURE_AND_PROVENANCE.md`, and `LICENSE`).
