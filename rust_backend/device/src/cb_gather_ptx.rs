//! Zero-`.local`-Spill `SM 7.0+` NVIDIA PTX Row-Gather Kernels for `cb12` (12-Bit Full-Word)
//! and `cb10`/`cb11` (10-Bit / 11-Bit Sign + Magnitude Split-Plane) Compressed BF16 Embeddings.
//!
//! Launch geometry for both kernels:
//!   - `blockDim.x = 256` (`8` warps = `8` token IDs gathered per 256-thread CTA)
//!   - `gridDim.x = ceil(num_ids / 8)`
//! Each CTA loads the codebook once into on-chip `.shared` SRAM (`8 KB` for `cb12`, `1 KB` or `2 KB`
//! for `cb10`/`cb11`), after which each 32-thread warp gathers 1 token's `k_cols`-wide BF16 row
//! directly from compressed VRAM stripes + per-row sparse CSR tail in `O(k_cols / 256)` steps
//! without materializing a dense `[vocab_size, k_cols]` weight buffer in VRAM.
//!
//! Supports both unsharded plans (`row_offset = 0, total_vocab = m_rows`) and zero-sync multi-shard
//! vocabulary tables (`row_offset = shard_row_start, total_vocab = full_vocab_size`).

use core::arch::asm;
use core::arch::nvptx::{_block_idx_x, _thread_idx_x};

#[inline(always)]
unsafe fn bar_sync_cta() {
    core::arch::nvptx::_syncthreads();
}

#[inline(always)]
unsafe fn bar_sync_warp() {
    asm!("bar.warp.sync 0xffffffff;", options(nostack));
}

#[inline(always)]
unsafe fn zero_row_warp_ptx(out_row: *mut u16, k_us: usize, lane: usize) {
    if ((out_row as usize) & 3) == 0 {
        let pairs = k_us >> 1;
        let out32 = out_row as *mut u32;
        let mut idx = lane;
        while idx < pairs {
            *out32.add(idx) = 0u32;
            idx += 32;
        }
        if (k_us & 1) != 0 && lane == 0 {
            *out_row.add(k_us - 1) = 0u16;
        }
    } else {
        let mut col = lane;
        while col < k_us {
            *out_row.add(col) = 0u16;
            col += 32;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_8_bf16_lane_ptx(
    out_row: *mut u16,
    k_base: usize,
    k_us: usize,
    u0: u16,
    u1: u16,
    u2: u16,
    u3: u16,
    u4: u16,
    u5: u16,
    u6: u16,
    u7: u16,
) {
    let dst_p = out_row.add(k_base);
    if k_base + 8 <= k_us && ((dst_p as usize) & 3) == 0 {
        let p32 = dst_p as *mut u32;
        *p32 = (u0 as u32) | ((u1 as u32) << 16);
        *p32.add(1) = (u2 as u32) | ((u3 as u32) << 16);
        *p32.add(2) = (u4 as u32) | ((u5 as u32) << 16);
        *p32.add(3) = (u6 as u32) | ((u7 as u32) << 16);
    } else {
        if k_base < k_us {
            *dst_p = u0;
        }
        if k_base + 1 < k_us {
            *dst_p.add(1) = u1;
        }
        if k_base + 2 < k_us {
            *dst_p.add(2) = u2;
        }
        if k_base + 3 < k_us {
            *dst_p.add(3) = u3;
        }
        if k_base + 4 < k_us {
            *dst_p.add(4) = u4;
        }
        if k_base + 5 < k_us {
            *dst_p.add(5) = u5;
        }
        if k_base + 6 < k_us {
            *dst_p.add(6) = u6;
        }
        if k_base + 7 < k_us {
            *dst_p.add(7) = u7;
        }
    }
}

/// Lossless `.shared`-SRAM 12-bit codebook + CSR sparse-tail row gather (`8` token IDs per 256-thread CTA).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb12_gather_rows_bf16_ptx(
    codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    ids_i64: *const i64,
    out_bf16: *mut u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_ids: u32,
    row_offset: i64,
    padding_idx: i64,
    total_vocab: u32,
) {
    if m_rows == 0 || k_cols == 0 || num_ids == 0 {
        return;
    }
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_cb12_gather_u16_smem[8192];\n\tcvta.shared.u64 {out}, __t4_cb12_gather_u16_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u16 = smem_base as *mut u16;

    let tid = _thread_idx_x() as usize;
    let mut ci = tid;
    while ci < 4096 {
        *smem_cb_u16.add(ci) = *codebook_u16.add(ci);
        ci += 256;
    }
    bar_sync_cta();

    let warp_id = tid >> 5;
    let lane = tid & 31;
    let tok_idx = ((_block_idx_x() as usize) << 3) + warp_id;
    if tok_idx >= (num_ids as usize) {
        return;
    }

    let k_us = k_cols as usize;
    let out_row = out_bf16.add(tok_idx * k_us);
    let raw_id = *ids_i64.add(tok_idx);
    let vocab_lim = if total_vocab > 0 {
        total_vocab as i64
    } else {
        row_offset.saturating_add(m_rows as i64)
    };
    if raw_id < 0 || raw_id >= vocab_lim {
        if row_offset == 0 {
            zero_row_warp_ptx(out_row, k_us, lane);
        }
        return;
    }
    if raw_id < row_offset {
        return;
    }
    let rel_id = raw_id - row_offset;
    if rel_id >= (m_rows as i64) {
        return;
    }
    if raw_id == padding_idx {
        zero_row_warp_ptx(out_row, k_us, lane);
        return;
    }

    let row = rel_id as usize;
    let ns_us = num_steps as usize;
    let row_stripes = packed_stripes_u32.add(row * ns_us * 96);

    let mut s = 0usize;
    while s < ns_us {
        let k_base = (s << 8) + (lane << 3);
        if k_base < k_us {
            let sb = row_stripes.add(s * 96);
            let w0 = *sb.add(lane);
            let w1 = *sb.add(32 + lane);
            let w2 = *sb.add(64 + lane);

            let u0 = *smem_cb_u16.add((w0 & 0xFFF) as usize);
            let u1 = *smem_cb_u16.add(((w0 >> 12) & 0xFFF) as usize);
            let u2 = *smem_cb_u16.add(((w0 >> 24) | ((w1 & 0xF) << 8)) as usize);
            let u3 = *smem_cb_u16.add(((w1 >> 4) & 0xFFF) as usize);
            let u4 = *smem_cb_u16.add(((w1 >> 16) & 0xFFF) as usize);
            let u5 = *smem_cb_u16.add(((w1 >> 28) | ((w2 & 0xFF) << 4)) as usize);
            let u6 = *smem_cb_u16.add(((w2 >> 8) & 0xFFF) as usize);
            let u7 = *smem_cb_u16.add((w2 >> 20) as usize);

            store_8_bf16_lane_ptx(out_row, k_base, k_us, u0, u1, u2, u3, u4, u5, u6, u7);
        }
        s += 1;
    }

    bar_sync_warp();
    let tbeg = (*tail_row_ptr.add(row)) as usize;
    let tend = (*tail_row_ptr.add(row + 1)) as usize;
    if tbeg < tend && !tail_col_u32.is_null() && !tail_val_u16.is_null() {
        let mut idx = tbeg + lane;
        while idx < tend {
            let col = (*tail_col_u32.add(idx)) as usize;
            if col < k_us {
                *out_row.add(col) = *tail_val_u16.add(idx);
            }
            idx += 32;
        }
    }
}

/// Lossless `.shared`-SRAM `cb10`/`cb11` (`scheme_bits in {10, 11}`) split sign + magnitude codebook
/// + `u16`/`u32` CSR sparse-tail row gather (`8` token IDs per 256-thread CTA).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb10_gather_rows_bf16_ptx(
    mag_codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u16: *const u16,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    ids_i64: *const i64,
    out_bf16: *mut u16,
    scheme_bits: u32,
    tail_cols_is_u16: u32,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_ids: u32,
    row_offset: i64,
    padding_idx: i64,
    total_vocab: u32,
) {
    if m_rows == 0 || k_cols == 0 || num_ids == 0 || (scheme_bits != 10 && scheme_bits != 11) {
        return;
    }
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_cb10_gather_u16_smem[2048];\n\tcvta.shared.u64 {out}, __t4_cb10_gather_u16_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_mag_u16 = smem_base as *mut u16;

    let cb_len: usize = if scheme_bits == 10 { 512 } else { 1024 };
    let tid = _thread_idx_x() as usize;
    let mut ci = tid;
    while ci < cb_len {
        *smem_mag_u16.add(ci) = *mag_codebook_u16.add(ci);
        ci += 256;
    }
    bar_sync_cta();

    let warp_id = tid >> 5;
    let lane = tid & 31;
    let tok_idx = ((_block_idx_x() as usize) << 3) + warp_id;
    if tok_idx >= (num_ids as usize) {
        return;
    }

    let k_us = k_cols as usize;
    let out_row = out_bf16.add(tok_idx * k_us);
    let raw_id = *ids_i64.add(tok_idx);
    let vocab_lim = if total_vocab > 0 {
        total_vocab as i64
    } else {
        row_offset.saturating_add(m_rows as i64)
    };
    if raw_id < 0 || raw_id >= vocab_lim {
        if row_offset == 0 {
            zero_row_warp_ptx(out_row, k_us, lane);
        }
        return;
    }
    if raw_id < row_offset {
        return;
    }
    let rel_id = raw_id - row_offset;
    if rel_id >= (m_rows as i64) {
        return;
    }
    if raw_id == padding_idx {
        zero_row_warp_ptx(out_row, k_us, lane);
        return;
    }

    let row = rel_id as usize;
    let ns_us = num_steps as usize;

    if scheme_bits == 10 {
        let row_stripes = packed_stripes_u32.add(row * ns_us * 80);
        let mut s = 0usize;
        while s < ns_us {
            let k_base = (s << 8) + (lane << 3);
            if k_base < k_us {
                let sb = row_stripes.add(s * 80);
                let w0 = *sb.add(lane);
                let w1 = *sb.add(32 + lane);
                let h2 = (*(sb.add(64) as *const u16).add(lane)) as u32;

                let u0 = (*smem_mag_u16.add(((w0 & 0xFF) | (h2 & 0x100)) as usize))
                    | (((h2 & 1) as u16) << 15);
                let u1 = (*smem_mag_u16.add((((w0 >> 8) & 0xFF) | ((h2 >> 1) & 0x100)) as usize))
                    | ((((h2 >> 1) & 1) as u16) << 15);
                let u2 = (*smem_mag_u16.add((((w0 >> 16) & 0xFF) | ((h2 >> 2) & 0x100)) as usize))
                    | ((((h2 >> 2) & 1) as u16) << 15);
                let u3 = (*smem_mag_u16.add((((w0 >> 24) & 0xFF) | ((h2 >> 3) & 0x100)) as usize))
                    | ((((h2 >> 3) & 1) as u16) << 15);
                let u4 = (*smem_mag_u16.add(((w1 & 0xFF) | ((h2 >> 4) & 0x100)) as usize))
                    | ((((h2 >> 4) & 1) as u16) << 15);
                let u5 = (*smem_mag_u16.add((((w1 >> 8) & 0xFF) | ((h2 >> 5) & 0x100)) as usize))
                    | ((((h2 >> 5) & 1) as u16) << 15);
                let u6 = (*smem_mag_u16.add((((w1 >> 16) & 0xFF) | ((h2 >> 6) & 0x100)) as usize))
                    | ((((h2 >> 6) & 1) as u16) << 15);
                let u7 = (*smem_mag_u16.add((((w1 >> 24) & 0xFF) | ((h2 >> 7) & 0x100)) as usize))
                    | ((((h2 >> 7) & 1) as u16) << 15);

                store_8_bf16_lane_ptx(out_row, k_base, k_us, u0, u1, u2, u3, u4, u5, u6, u7);
            }
            s += 1;
        }
    } else {
        let row_stripes = packed_stripes_u32.add(row * ns_us * 88);
        let mut s = 0usize;
        while s < ns_us {
            let k_base = (s << 8) + (lane << 3);
            if k_base < k_us {
                let sb = row_stripes.add(s * 88);
                let w0 = *sb.add(lane);
                let w1 = *sb.add(32 + lane);
                let signs8 = (*(sb.add(64) as *const u8).add(lane)) as u32;
                let hi16 = (*(sb.add(72) as *const u16).add(lane)) as u32;

                let u0 = (*smem_mag_u16.add(((w0 & 0xFF) | ((hi16 & 0x3) << 8)) as usize))
                    | (((signs8 & 1) as u16) << 15);
                let u1 =
                    (*smem_mag_u16.add((((w0 >> 8) & 0xFF) | (((hi16 >> 2) & 0x3) << 8)) as usize))
                        | ((((signs8 >> 1) & 1) as u16) << 15);
                let u2 = (*smem_mag_u16
                    .add((((w0 >> 16) & 0xFF) | (((hi16 >> 4) & 0x3) << 8)) as usize))
                    | ((((signs8 >> 2) & 1) as u16) << 15);
                let u3 = (*smem_mag_u16
                    .add((((w0 >> 24) & 0xFF) | (((hi16 >> 6) & 0x3) << 8)) as usize))
                    | ((((signs8 >> 3) & 1) as u16) << 15);
                let u4 = (*smem_mag_u16.add(((w1 & 0xFF) | (hi16 & 0x300)) as usize))
                    | ((((signs8 >> 4) & 1) as u16) << 15);
                let u5 =
                    (*smem_mag_u16.add((((w1 >> 8) & 0xFF) | (((hi16 >> 10) & 0x3) << 8)) as usize))
                        | ((((signs8 >> 5) & 1) as u16) << 15);
                let u6 = (*smem_mag_u16
                    .add((((w1 >> 16) & 0xFF) | (((hi16 >> 12) & 0x3) << 8)) as usize))
                    | ((((signs8 >> 6) & 1) as u16) << 15);
                let u7 = (*smem_mag_u16
                    .add((((w1 >> 24) & 0xFF) | (((hi16 >> 14) & 0x3) << 8)) as usize))
                    | ((((signs8 >> 7) & 1) as u16) << 15);

                store_8_bf16_lane_ptx(out_row, k_base, k_us, u0, u1, u2, u3, u4, u5, u6, u7);
            }
            s += 1;
        }
    }

    bar_sync_warp();
    let tbeg = (*tail_row_ptr.add(row)) as usize;
    let tend = (*tail_row_ptr.add(row + 1)) as usize;
    if tbeg < tend && !tail_val_u16.is_null() {
        let mut idx = tbeg + lane;
        if tail_cols_is_u16 != 0 {
            if !tail_col_u16.is_null() {
                while idx < tend {
                    let col = (*tail_col_u16.add(idx)) as usize;
                    if col < k_us {
                        *out_row.add(col) = *tail_val_u16.add(idx);
                    }
                    idx += 32;
                }
            }
        } else if !tail_col_u32.is_null() {
            while idx < tend {
                let col = (*tail_col_u32.add(idx)) as usize;
                if col < k_us {
                    *out_row.add(col) = *tail_val_u16.add(idx);
                }
                idx += 32;
            }
        }
    }
}
