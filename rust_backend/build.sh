#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$SCRIPT_DIR/build"
REBUILD_PTX=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rebuild-ptx)
            REBUILD_PTX=1
            shift
            ;;
        --output-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Usage: $0 [--rebuild-ptx] [--output-dir <dir>]" >&2
            exit 1
            ;;
    esac
done

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR/libzero_mul_bf16_rust.so" "$OUT_DIR/qwen_safetensors_cli" "$OUT_DIR/matrix_bench_cli" "$OUT_DIR/t4_zero_mul_sm86.ptx"
if [[ "$REBUILD_PTX" -eq 1 ]]; then
    rm -f "$OUT_DIR/t4_zero_mul_sm70.ptx" "$OUT_DIR/t4_cb_mma_sm80.ptx"
fi

TMP_STD="/tmp/rust_t4_linux_std_$$"
TMP_PIC="/tmp/rust_t4_linux_pic_$$"
TMP_PTX="/tmp/rust_t4_ptx_sm70_$$"
TMP_PTX80="/tmp/rust_t4_ptx_sm80_$$"
cleanup_tmp() {
    rm -rf "$TMP_STD" "$TMP_PIC" "$TMP_PTX" "$TMP_PTX80"
}
trap cleanup_tmp EXIT

echo "[1/3] Clean-tree building & testing pure-Rust core (runtime CPUID+XCR0 AVX2 guard) + CLIs..."
(
    cd "$SCRIPT_DIR"
    CARGO_TARGET_DIR="$TMP_STD" cargo test --release
    CARGO_TARGET_DIR="$TMP_STD" cargo build --release --bins
    cp "$TMP_STD/release/qwen_safetensors_cli" "$OUT_DIR/qwen_safetensors_cli"
    cp "$TMP_STD/release/matrix_bench_cli" "$OUT_DIR/matrix_bench_cli"
    chmod +x "$OUT_DIR/qwen_safetensors_cli" "$OUT_DIR/matrix_bench_cli"

    CARGO_TARGET_DIR="$TMP_PIC" RUSTFLAGS="-C relocation-model=pic" \
        cargo build --release --lib --no-default-features
)

echo "[2/3] Linking Linux libzero_mul_bf16_rust.so (CPU AVX2 + pthread + CUDA Driver API PTX bridge)..."
CC_BIN="${CC:-gcc}"
"$CC_BIN" -O3 -fPIC -shared -std=c11 -Wall -Wextra -Werror \
    "$SCRIPT_DIR/win_bridge.c" \
    "$TMP_PIC/release/libzero_mul_bf16_rust.a" \
    -Wl,--exclude-libs,ALL -Wl,-z,defs -lpthread -ldl \
    -o "$OUT_DIR/libzero_mul_bf16_rust.so"

if [[ "$REBUILD_PTX" -eq 1 ]] || [[ ! -f "$OUT_DIR/t4_zero_mul_sm70.ptx" ]] || [[ ! -f "$OUT_DIR/t4_cb_mma_sm80.ptx" ]]; then
    echo "[3/3] Clean-tree compiling pure-Rust nvptx64-nvidia-cuda SM 7.0+ and SM 8.0+ MMA PTX kernels..."
    (
        cd "$SCRIPT_DIR"
        RUSTC_BOOTSTRAP=1 CARGO_TARGET_DIR="$TMP_PTX" \
            cargo rustc --manifest-path device/Cargo.toml --release \
            --target nvptx64-nvidia-cuda -Zbuild-std=core \
            -- --emit=asm -C target-cpu=sm_70
        set -- "$TMP_PTX"/nvptx64-nvidia-cuda/release/deps/zero_mul_t4_device*.s
        test $# -eq 1 && test -f "$1"
        cp "$1" "$OUT_DIR/t4_zero_mul_sm70.ptx"

        RUSTC_BOOTSTRAP=1 CARGO_TARGET_DIR="$TMP_PTX80" \
            cargo rustc --manifest-path device_sm80/Cargo.toml --release \
            --target nvptx64-nvidia-cuda -Zbuild-std=core \
            -- --emit=asm -C target-cpu=sm_80
        set -- "$TMP_PTX80"/nvptx64-nvidia-cuda/release/deps/zero_mul_t4_device_sm80*.s
        test $# -eq 1 && test -f "$1"
        cp "$1" "$OUT_DIR/t4_cb_mma_sm80.ptx"
    )
else
    echo "[3/3] Keeping shipped precompiled $OUT_DIR/t4_zero_mul_sm70.ptx & t4_cb_mma_sm80.ptx (pass --rebuild-ptx to recompile)"
fi

for f in libzero_mul_bf16_rust.so qwen_safetensors_cli matrix_bench_cli t4_zero_mul_sm70.ptx t4_cb_mma_sm80.ptx; do
    fp="$OUT_DIR/$f"
    if [[ ! -f "$fp" ]]; then
        echo "Expected build artifact missing: $fp" >&2
        exit 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        h="$(sha256sum "$fp" | awk '{print $1}')"
        echo "  SHA256($f) = $h"
    fi
done
