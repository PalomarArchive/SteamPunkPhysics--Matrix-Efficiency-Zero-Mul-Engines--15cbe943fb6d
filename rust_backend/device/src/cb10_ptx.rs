//! Universal `SM 7.0+` Zero-`.local`-Spill PTX Kernels for Sign-Split `cb10`/`cb11` (`1.250` / `1.375 B/wt`),
//! Fused `Gate + Up + SiLU * Mul` (`B = 1..4`), and On-Chip Zero-Scratch Tiled GEMM (`B >= 5`) for `cb10`/`cb11`/`cb12`.

use core::arch::asm;
use core::arch::nvptx::{_block_idx_x, _thread_idx_x};

#[inline(always)]
unsafe fn syncthreads_ptx() {
    core::arch::nvptx::_syncthreads();
}

#[inline(always)]
unsafe fn shfl_bfly_u32(val: u32, lane_mask: u32) -> u32 {
    let out: u32;
    asm!(
        "shfl.sync.bfly.b32 {out}, {val}, {mask}, 0x1f, 0xffffffff;",
        out = out(reg32) out,
        val = in(reg32) val,
        mask = in(reg32) lane_mask,
        options(nostack, nomem)
    );
    out
}

#[inline(always)]
unsafe fn block_idx_y_ptx() -> u32 {
    let out: u32;
    asm!("mov.u32 {out}, %ctaid.y;", out = out(reg32) out, options(nostack, nomem, pure));
    out
}

#[inline(always)]
unsafe fn grid_dim_y_ptx() -> u32 {
    let out: u32;
    asm!("mov.u32 {out}, %nctaid.y;", out = out(reg32) out, options(nostack, nomem, pure));
    out
}

#[inline(always)]
unsafe fn resolve_tile_mn(tiles_n: u32) -> (u32, u32) {
    let bx = _block_idx_x() as u32;
    if grid_dim_y_ptx() > 1 {
        (bx, block_idx_y_ptx())
    } else if tiles_n != 0 {
        (bx / tiles_n, bx % tiles_n)
    } else {
        (0, 0)
    }
}

#[inline(always)]
fn bf16_bits_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline(always)]
fn f32_to_bf16_rne_ptx(val: f32) -> u16 {
    let bits = val.to_bits();
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    if abs_bits == 0x7F80_0000 {
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFFu32.wrapping_add(lsb);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline(always)]
unsafe fn warp_reduce_sum_f32_ptx(mut v: f32) -> f32 {
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 16));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 8));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 4));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 2));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 1));
    v
}

/// Hardware SFU `ex2.approx.f32` + IEEE `div.rn.f32` evaluation of `SiLU(g) * u = (g / (1 + exp(-g))) * u`.
#[inline(always)]
unsafe fn silu_mul_f32_ptx(g: f32, u: f32) -> f32 {
    let neg_g_log2e = (-g * 1.4426950408889634f32).to_bits();
    let g_bits = g.to_bits();
    let u_bits = u.to_bits();
    let out_bits: u32;
    asm!(
        "{{\n\t.reg .f32 %ft, %fe, %fd, %fg, %fs, %fu, %fo;\n\tmov.b32 %ft, {t};\n\tmov.b32 %fg, {gb};\n\tmov.b32 %fu, {ub};\n\tex2.approx.f32 %fe, %ft;\n\tadd.rn.f32 %fd, %fe, 0f3F800000;\n\tdiv.rn.f32 %fs, %fg, %fd;\n\tmul.rn.f32 %fo, %fs, %fu;\n\tmov.b32 {out}, %fo;\n\t}}",
        out = out(reg32) out_bits,
        t = in(reg32) neg_g_log2e,
        gb = in(reg32) g_bits,
        ub = in(reg32) u_bits,
        options(nostack, nomem, pure)
    );
    f32::from_bits(out_bits)
}

#[inline(always)]
unsafe fn rd_x_elem_f32(x_row: *const u16, idx: usize, k_cols: usize) -> f32 {
    if idx < k_cols {
        bf16_bits_to_f32(*x_row.add(idx))
    } else {
        0.0f32
    }
}

#[inline(always)]
unsafe fn load_x8_bf16_as_f32(
    x_row: *const u16,
    k_base: usize,
    k_cols: usize,
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    if k_base + 8 <= k_cols && (((x_row.add(k_base)) as usize) & 3) == 0 {
        let p32 = (x_row.add(k_base)) as *const u32;
        let u0 = *p32;
        let u1 = *p32.add(1);
        let u2 = *p32.add(2);
        let u3 = *p32.add(3);
        (
            f32::from_bits(u0 << 16),
            f32::from_bits(u0 & 0xFFFF_0000),
            f32::from_bits(u1 << 16),
            f32::from_bits(u1 & 0xFFFF_0000),
            f32::from_bits(u2 << 16),
            f32::from_bits(u2 & 0xFFFF_0000),
            f32::from_bits(u3 << 16),
            f32::from_bits(u3 & 0xFFFF_0000),
        )
    } else {
        (
            rd_x_elem_f32(x_row, k_base, k_cols),
            rd_x_elem_f32(x_row, k_base + 1, k_cols),
            rd_x_elem_f32(x_row, k_base + 2, k_cols),
            rd_x_elem_f32(x_row, k_base + 3, k_cols),
            rd_x_elem_f32(x_row, k_base + 4, k_cols),
            rd_x_elem_f32(x_row, k_base + 5, k_cols),
            rd_x_elem_f32(x_row, k_base + 6, k_cols),
            rd_x_elem_f32(x_row, k_base + 7, k_cols),
        )
    }
}

#[inline(always)]
unsafe fn read_tail_col(tail_col_ptr: *const u8, tail_cols_is_u16: u32, idx: usize) -> usize {
    if tail_cols_is_u16 != 0 {
        (*(tail_col_ptr as *const u16).add(idx)) as usize
    } else {
        (*(tail_col_ptr as *const u32).add(idx)) as usize
    }
}

#[inline(always)]
unsafe fn load_mag_codebook_f32_smem(
    mag_codebook_u16: *const u16,
    smem_cb_u32: *mut u32,
    tid: usize,
    is_cb11: bool,
) {
    let pairs = if is_cb11 { 512usize } else { 256usize };
    let cb_u32 = mag_codebook_u16 as *const u32;
    let mut ci = tid;
    while ci < pairs {
        let pair = *cb_u32.add(ci);
        let dst = ci << 1;
        *smem_cb_u32.add(dst) = (pair << 16) & 0x7FFF_0000;
        *smem_cb_u32.add(dst + 1) = pair & 0x7FFF_0000;
        ci += 256;
    }
}

#[inline(always)]
unsafe fn unpack_cb10_lane8_f32(
    sb: *const u32,
    lane: usize,
    smem_cb_u32: *const u32,
    is_cb11: bool,
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let w0 = *sb.add(lane);
    let w1 = *sb.add(32 + lane);
    if !is_cb11 {
        let h2 = (*((sb.add(64) as *const u16).add(lane))) as u32;
        let c0 = ((w0 & 0xFF) | (h2 & 0x0100)) as usize;
        let c1 = (((w0 >> 8) & 0xFF) | ((h2 >> 1) & 0x0100)) as usize;
        let c2 = (((w0 >> 16) & 0xFF) | ((h2 >> 2) & 0x0100)) as usize;
        let c3 = (((w0 >> 24) & 0xFF) | ((h2 >> 3) & 0x0100)) as usize;
        let c4 = ((w1 & 0xFF) | ((h2 >> 4) & 0x0100)) as usize;
        let c5 = (((w1 >> 8) & 0xFF) | ((h2 >> 5) & 0x0100)) as usize;
        let c6 = (((w1 >> 16) & 0xFF) | ((h2 >> 6) & 0x0100)) as usize;
        let c7 = (((w1 >> 24) & 0xFF) | ((h2 >> 7) & 0x0100)) as usize;
        (
            f32::from_bits((*smem_cb_u32.add(c0)) | ((h2 << 31) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c1)) | ((h2 << 30) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c2)) | ((h2 << 29) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c3)) | ((h2 << 28) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c4)) | ((h2 << 27) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c5)) | ((h2 << 26) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c6)) | ((h2 << 25) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c7)) | ((h2 << 24) & 0x8000_0000)),
        )
    } else {
        let s8 = (*((sb.add(64) as *const u8).add(lane))) as u32;
        let hi16 = (*((sb.add(72) as *const u16).add(lane))) as u32;
        let c0 = ((w0 & 0xFF) | ((hi16 & 0x3) << 8)) as usize;
        let c1 = (((w0 >> 8) & 0xFF) | (((hi16 >> 2) & 0x3) << 8)) as usize;
        let c2 = (((w0 >> 16) & 0xFF) | (((hi16 >> 4) & 0x3) << 8)) as usize;
        let c3 = (((w0 >> 24) & 0xFF) | (((hi16 >> 6) & 0x3) << 8)) as usize;
        let c4 = ((w1 & 0xFF) | (hi16 & 0x0300)) as usize;
        let c5 = (((w1 >> 8) & 0xFF) | ((hi16 >> 2) & 0x0300)) as usize;
        let c6 = (((w1 >> 16) & 0xFF) | ((hi16 >> 4) & 0x0300)) as usize;
        let c7 = (((w1 >> 24) & 0xFF) | ((hi16 >> 6) & 0x0300)) as usize;
        (
            f32::from_bits((*smem_cb_u32.add(c0)) | ((s8 << 31) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c1)) | ((s8 << 30) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c2)) | ((s8 << 29) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c3)) | ((s8 << 28) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c4)) | ((s8 << 27) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c5)) | ((s8 << 26) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c6)) | ((s8 << 25) & 0x8000_0000)),
            f32::from_bits((*smem_cb_u32.add(c7)) | ((s8 << 24) & 0x8000_0000)),
        )
    }
}

#[inline(always)]
unsafe fn unpack_cb12_lane8_f32(
    sb: *const u32,
    lane: usize,
    smem_cb_u32: *const u32,
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let w0 = *sb.add(lane);
    let w1 = *sb.add(32 + lane);
    let w2 = *sb.add(64 + lane);
    (
        f32::from_bits(*smem_cb_u32.add((w0 & 0xFFF) as usize)),
        f32::from_bits(*smem_cb_u32.add(((w0 >> 12) & 0xFFF) as usize)),
        f32::from_bits(*smem_cb_u32.add(((w0 >> 24) | ((w1 & 0xF) << 8)) as usize)),
        f32::from_bits(*smem_cb_u32.add(((w1 >> 4) & 0xFFF) as usize)),
        f32::from_bits(*smem_cb_u32.add(((w1 >> 16) & 0xFFF) as usize)),
        f32::from_bits(*smem_cb_u32.add(((w1 >> 28) | ((w2 & 0xFF) << 4)) as usize)),
        f32::from_bits(*smem_cb_u32.add(((w2 >> 8) & 0xFFF) as usize)),
        f32::from_bits(*smem_cb_u32.add((w2 >> 20) as usize)),
    )
}

#[inline(always)]
fn dot8_f32(
    w: (f32, f32, f32, f32, f32, f32, f32, f32),
    x: (f32, f32, f32, f32, f32, f32, f32, f32),
) -> f32 {
    w.0 * x.0 + w.1 * x.1 + w.2 * x.2 + w.3 * x.3 + w.4 * x.4 + w.5 * x.5 + w.6 * x.6 + w.7 * x.7
}

#[inline(always)]
unsafe fn finish_cb10_row_nd(
    tail_row_ptr: *const u32,
    tail_col_ptr: *const u8,
    tail_val_u16: *const u16,
    tail_cols_is_u16: u32,
    bias_u16: *const u16,
    has_bias: u32,
    x_d0: *const u16,
    x_d1: *const u16,
    x_d2: *const u16,
    x_d3: *const u16,
    out_bf16: *mut u16,
    m_us: usize,
    num_drives: u32,
    r: usize,
    mut v0: f32,
    mut v1: f32,
    mut v2: f32,
    mut v3: f32,
) {
    let tbeg = (*tail_row_ptr.add(r)) as usize;
    let tend = (*tail_row_ptr.add(r + 1)) as usize;
    let mut idx = tbeg;
    while idx < tend {
        let col = read_tail_col(tail_col_ptr, tail_cols_is_u16, idx);
        let tv = bf16_bits_to_f32(*tail_val_u16.add(idx));
        v0 += tv * bf16_bits_to_f32(*x_d0.add(col));
        if num_drives >= 2 {
            v1 += tv * bf16_bits_to_f32(*x_d1.add(col));
        }
        if num_drives >= 3 {
            v2 += tv * bf16_bits_to_f32(*x_d2.add(col));
        }
        if num_drives >= 4 {
            v3 += tv * bf16_bits_to_f32(*x_d3.add(col));
        }
        idx += 1;
    }
    let bv = if has_bias != 0 && !bias_u16.is_null() {
        bf16_bits_to_f32(*bias_u16.add(r))
    } else {
        0.0f32
    };
    *out_bf16.add(r) = f32_to_bf16_rne_ptx(v0 + bv);
    if num_drives >= 2 {
        *out_bf16.add(m_us + r) = f32_to_bf16_rne_ptx(v1 + bv);
    }
    if num_drives >= 3 {
        *out_bf16.add(2 * m_us + r) = f32_to_bf16_rne_ptx(v2 + bv);
    }
    if num_drives >= 4 {
        *out_bf16.add(3 * m_us + r) = f32_to_bf16_rne_ptx(v3 + bv);
    }
}

/// Sign-split `1.250 B/wt` (`cb10`) / `1.375 B/wt` (`cb11`) `.shared`-SRAM lossless BF16 GEMV (`B = 1..4`).
/// Adaptive `rows_per_warp` (`1..4` at `B=1`, `1..2` at `B=2..4`) with low-register sequential row unpacking
/// so every SM runs at peak warp occupancy while amortizing `.shared` codebook loads on large projections.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb10_gemv_bf16_ptx(
    mag_codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_ptr: *const u8,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    scheme_bits: u32,
    tail_cols_is_u16: u32,
    has_bias: u32,
) {
    if m_rows == 0 || k_cols == 0 || num_drives == 0 || num_drives > 4 {
        return;
    }
    let is_cb11 = scheme_bits == 11;
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_cb10_f32_smem[4096];\n\tcvta.shared.u64 {out}, __t4_cb10_f32_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u32 = smem_base as *mut u32;
    let tid = _thread_idx_x() as usize;
    load_mag_codebook_f32_smem(mag_codebook_u16, smem_cb_u32, tid, is_cb11);
    syncthreads_ptx();

    let warp_id = tid >> 5;
    let lane = tid & 31;
    let m_us = m_rows as usize;
    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let step_words: usize = if is_cb11 { 88 } else { 80 };
    let row_stride = ns_us * step_words;

    if num_drives == 1 {
        let rows_per_warp: usize = if m_rows >= 8192 {
            4
        } else if m_rows >= 3072 {
            2
        } else {
            1
        };
        let row_base = ((_block_idx_x() as usize) * (rows_per_warp << 3)) + warp_id * rows_per_warp;
        if row_base >= m_us {
            return;
        }
        let r1_valid = rows_per_warp >= 2 && (row_base + 1 < m_us);
        let r2_valid = rows_per_warp >= 4 && (row_base + 2 < m_us);
        let r3_valid = rows_per_warp >= 4 && (row_base + 3 < m_us);

        let rs0 = packed_stripes_u32.add(row_base * row_stride);
        let rs1 = if r1_valid { rs0.add(row_stride) } else { rs0 };
        let rs2 = if r2_valid { rs0.add(2 * row_stride) } else { rs0 };
        let rs3 = if r3_valid { rs0.add(3 * row_stride) } else { rs0 };

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;

        let mut s = 0usize;
        while s < ns_us {
            let k_base = (s << 8) + (lane << 3);
            let xd = load_x8_bf16_as_f32(x_bf16, k_base, k_us);
            let s_off = s * step_words;
            {
                let w = unpack_cb10_lane8_f32(rs0.add(s_off), lane, smem_cb_u32, is_cb11);
                acc0 += dot8_f32(w, xd);
            }
            if r1_valid {
                let w = unpack_cb10_lane8_f32(rs1.add(s_off), lane, smem_cb_u32, is_cb11);
                acc1 += dot8_f32(w, xd);
            }
            if r2_valid {
                let w = unpack_cb10_lane8_f32(rs2.add(s_off), lane, smem_cb_u32, is_cb11);
                acc2 += dot8_f32(w, xd);
            }
            if r3_valid {
                let w = unpack_cb10_lane8_f32(rs3.add(s_off), lane, smem_cb_u32, is_cb11);
                acc3 += dot8_f32(w, xd);
            }
            s += 1;
        }

        acc0 = warp_reduce_sum_f32_ptx(acc0);
        if r1_valid { acc1 = warp_reduce_sum_f32_ptx(acc1); }
        if r2_valid { acc2 = warp_reduce_sum_f32_ptx(acc2); }
        if r3_valid { acc3 = warp_reduce_sum_f32_ptx(acc3); }

        if lane == 0 {
            finish_cb10_row_nd(
                tail_row_ptr, tail_col_ptr, tail_val_u16, tail_cols_is_u16,
                bias_u16, has_bias, x_bf16, x_bf16, x_bf16, x_bf16, out_bf16,
                m_us, 1, row_base, acc0, 0.0, 0.0, 0.0,
            );
            if r1_valid {
                finish_cb10_row_nd(
                    tail_row_ptr, tail_col_ptr, tail_val_u16, tail_cols_is_u16,
                    bias_u16, has_bias, x_bf16, x_bf16, x_bf16, x_bf16, out_bf16,
                    m_us, 1, row_base + 1, acc1, 0.0, 0.0, 0.0,
                );
            }
            if r2_valid {
                finish_cb10_row_nd(
                    tail_row_ptr, tail_col_ptr, tail_val_u16, tail_cols_is_u16,
                    bias_u16, has_bias, x_bf16, x_bf16, x_bf16, x_bf16, out_bf16,
                    m_us, 1, row_base + 2, acc2, 0.0, 0.0, 0.0,
                );
            }
            if r3_valid {
                finish_cb10_row_nd(
                    tail_row_ptr, tail_col_ptr, tail_val_u16, tail_cols_is_u16,
                    bias_u16, has_bias, x_bf16, x_bf16, x_bf16, x_bf16, out_bf16,
                    m_us, 1, row_base + 3, acc3, 0.0, 0.0, 0.0,
                );
            }
        }
        return;
    }

    let rows_per_warp: usize = if m_rows >= 8192 { 2 } else { 1 };
    let row_base = ((_block_idx_x() as usize) * (rows_per_warp << 3)) + warp_id * rows_per_warp;
    if row_base >= m_us {
        return;
    }
    let r1_valid = rows_per_warp >= 2 && (row_base + 1 < m_us);

    let rs0 = packed_stripes_u32.add(row_base * row_stride);
    let rs1 = if r1_valid { rs0.add(row_stride) } else { rs0 };

    let x_d0 = x_bf16;
    let x_d1 = x_bf16.add(k_us);
    let x_d2 = if num_drives >= 3 { x_bf16.add(2 * k_us) } else { x_bf16 };
    let x_d3 = if num_drives >= 4 { x_bf16.add(3 * k_us) } else { x_bf16 };

    let mut r0d0 = 0.0f32; let mut r0d1 = 0.0f32; let mut r0d2 = 0.0f32; let mut r0d3 = 0.0f32;
    let mut r1d0 = 0.0f32; let mut r1d1 = 0.0f32; let mut r1d2 = 0.0f32; let mut r1d3 = 0.0f32;

    let mut s = 0usize;
    while s < ns_us {
        let k_base = (s << 8) + (lane << 3);
        let s_off = s * step_words;
        let w0 = unpack_cb10_lane8_f32(rs0.add(s_off), lane, smem_cb_u32, is_cb11);
        let w1 = if r1_valid {
            unpack_cb10_lane8_f32(rs1.add(s_off), lane, smem_cb_u32, is_cb11)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        {
            let xd = load_x8_bf16_as_f32(x_d0, k_base, k_us);
            r0d0 += dot8_f32(w0, xd);
            if r1_valid { r1d0 += dot8_f32(w1, xd); }
        }
        {
            let xd = load_x8_bf16_as_f32(x_d1, k_base, k_us);
            r0d1 += dot8_f32(w0, xd);
            if r1_valid { r1d1 += dot8_f32(w1, xd); }
        }
        if num_drives >= 3 {
            let xd = load_x8_bf16_as_f32(x_d2, k_base, k_us);
            r0d2 += dot8_f32(w0, xd);
            if r1_valid { r1d2 += dot8_f32(w1, xd); }
        }
        if num_drives >= 4 {
            let xd = load_x8_bf16_as_f32(x_d3, k_base, k_us);
            r0d3 += dot8_f32(w0, xd);
            if r1_valid { r1d3 += dot8_f32(w1, xd); }
        }
        s += 1;
    }

    r0d0 = warp_reduce_sum_f32_ptx(r0d0);
    r0d1 = warp_reduce_sum_f32_ptx(r0d1);
    if num_drives >= 3 { r0d2 = warp_reduce_sum_f32_ptx(r0d2); }
    if num_drives >= 4 { r0d3 = warp_reduce_sum_f32_ptx(r0d3); }

    if r1_valid {
        r1d0 = warp_reduce_sum_f32_ptx(r1d0);
        r1d1 = warp_reduce_sum_f32_ptx(r1d1);
        if num_drives >= 3 { r1d2 = warp_reduce_sum_f32_ptx(r1d2); }
        if num_drives >= 4 { r1d3 = warp_reduce_sum_f32_ptx(r1d3); }
    }

    if lane == 0 {
        finish_cb10_row_nd(
            tail_row_ptr, tail_col_ptr, tail_val_u16, tail_cols_is_u16,
            bias_u16, has_bias, x_d0, x_d1, x_d2, x_d3, out_bf16,
            m_us, num_drives, row_base, r0d0, r0d1, r0d2, r0d3,
        );
        if r1_valid {
            finish_cb10_row_nd(
                tail_row_ptr, tail_col_ptr, tail_val_u16, tail_cols_is_u16,
                bias_u16, has_bias, x_d0, x_d1, x_d2, x_d3, out_bf16,
                m_us, num_drives, row_base + 1, r1d0, r1d1, r1d2, r1d3,
            );
        }
    }
}

#[inline(always)]
unsafe fn finish_cb10_gated_pair(
    tail_row_ptr: *const u32,
    tail_col_ptr: *const u8,
    tail_val_u16: *const u16,
    tail_cols_is_u16: u32,
    bias_u16: *const u16,
    has_bias: u32,
    x_d0: *const u16,
    x_d1: *const u16,
    x_d2: *const u16,
    x_d3: *const u16,
    out_bf16: *mut u16,
    inter_us: usize,
    num_drives: u32,
    ch: usize,
    mut gd0: f32,
    mut gd1: f32,
    mut gd2: f32,
    mut gd3: f32,
    mut ud0: f32,
    mut ud1: f32,
    mut ud2: f32,
    mut ud3: f32,
) {
    let g_row = ch;
    let u_row = inter_us + ch;

    let g_beg = (*tail_row_ptr.add(g_row)) as usize;
    let g_end = (*tail_row_ptr.add(g_row + 1)) as usize;
    let mut idx = g_beg;
    while idx < g_end {
        let col = read_tail_col(tail_col_ptr, tail_cols_is_u16, idx);
        let tv = bf16_bits_to_f32(*tail_val_u16.add(idx));
        gd0 += tv * bf16_bits_to_f32(*x_d0.add(col));
        if num_drives >= 2 { gd1 += tv * bf16_bits_to_f32(*x_d1.add(col)); }
        if num_drives >= 3 { gd2 += tv * bf16_bits_to_f32(*x_d2.add(col)); }
        if num_drives >= 4 { gd3 += tv * bf16_bits_to_f32(*x_d3.add(col)); }
        idx += 1;
    }

    let u_beg = (*tail_row_ptr.add(u_row)) as usize;
    let u_end = (*tail_row_ptr.add(u_row + 1)) as usize;
    let mut uidx = u_beg;
    while uidx < u_end {
        let col = read_tail_col(tail_col_ptr, tail_cols_is_u16, uidx);
        let tv = bf16_bits_to_f32(*tail_val_u16.add(uidx));
        ud0 += tv * bf16_bits_to_f32(*x_d0.add(col));
        if num_drives >= 2 { ud1 += tv * bf16_bits_to_f32(*x_d1.add(col)); }
        if num_drives >= 3 { ud2 += tv * bf16_bits_to_f32(*x_d2.add(col)); }
        if num_drives >= 4 { ud3 += tv * bf16_bits_to_f32(*x_d3.add(col)); }
        uidx += 1;
    }

    let (gb, ub) = if has_bias != 0 && !bias_u16.is_null() {
        (bf16_bits_to_f32(*bias_u16.add(g_row)), bf16_bits_to_f32(*bias_u16.add(u_row)))
    } else {
        (0.0f32, 0.0f32)
    };

    *out_bf16.add(ch) = f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gd0 + gb, ud0 + ub));
    if num_drives >= 2 {
        *out_bf16.add(inter_us + ch) = f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gd1 + gb, ud1 + ub));
    }
    if num_drives >= 3 {
        *out_bf16.add(2 * inter_us + ch) = f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gd2 + gb, ud2 + ub));
    }
    if num_drives >= 4 {
        *out_bf16.add(3 * inter_us + ch) = f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gd3 + gb, ud3 + ub));
    }
}

/// Fused single-launch `Gate + Up + SiLU * Mul` GEMV (`B = 1..4`) on a concatenated `[2 * inter_rows, k_cols]`
/// `cb10`/`cb11` resident plan, writing `[num_drives, inter_rows]` BF16 directly (`0` intermediate VRAM traffic).
/// Launch with `blockDim.x = 256`: `16` channels/CTA at `B=1` (`gridDim.x = (inter_rows + 15) / 16`),
/// `8` channels/CTA at `B=2..4` (`gridDim.x = (inter_rows + 7) / 8`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb10_gated_mlp_gemv_bf16_ptx(
    mag_codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_ptr: *const u8,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    inter_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    scheme_bits: u32,
    tail_cols_is_u16: u32,
    has_bias: u32,
) {
    if inter_rows == 0 || k_cols == 0 || num_drives == 0 || num_drives > 4 {
        return;
    }
    let is_cb11 = scheme_bits == 11;
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_cb10_gmlp_smem[4096];\n\tcvta.shared.u64 {out}, __t4_cb10_gmlp_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u32 = smem_base as *mut u32;
    let tid = _thread_idx_x() as usize;
    load_mag_codebook_f32_smem(mag_codebook_u16, smem_cb_u32, tid, is_cb11);
    syncthreads_ptx();

    let warp_id = tid >> 5;
    let lane = tid & 31;
    let inter_us = inter_rows as usize;
    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let step_words: usize = if is_cb11 { 88 } else { 80 };
    let row_stride = ns_us * step_words;

    if num_drives == 1 {
        let ch0 = ((_block_idx_x() as usize) << 4) + (warp_id << 1);
        if ch0 >= inter_us {
            return;
        }
        let ch1_valid = ch0 + 1 < inter_us;
        let rg0 = packed_stripes_u32.add(ch0 * row_stride);
        let ru0 = packed_stripes_u32.add((inter_us + ch0) * row_stride);
        let rg1 = if ch1_valid { rg0.add(row_stride) } else { rg0 };
        let ru1 = if ch1_valid { ru0.add(row_stride) } else { ru0 };

        let mut g0 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut g1 = 0.0f32;
        let mut u1 = 0.0f32;

        let mut s = 0usize;
        while s < ns_us {
            let k_base = (s << 8) + (lane << 3);
            let xd = load_x8_bf16_as_f32(x_bf16, k_base, k_us);
            let s_off = s * step_words;
            {
                let w = unpack_cb10_lane8_f32(rg0.add(s_off), lane, smem_cb_u32, is_cb11);
                g0 += dot8_f32(w, xd);
            }
            {
                let w = unpack_cb10_lane8_f32(ru0.add(s_off), lane, smem_cb_u32, is_cb11);
                u0 += dot8_f32(w, xd);
            }
            if ch1_valid {
                {
                    let w = unpack_cb10_lane8_f32(rg1.add(s_off), lane, smem_cb_u32, is_cb11);
                    g1 += dot8_f32(w, xd);
                }
                {
                    let w = unpack_cb10_lane8_f32(ru1.add(s_off), lane, smem_cb_u32, is_cb11);
                    u1 += dot8_f32(w, xd);
                }
            }
            s += 1;
        }

        g0 = warp_reduce_sum_f32_ptx(g0);
        u0 = warp_reduce_sum_f32_ptx(u0);
        if ch1_valid {
            g1 = warp_reduce_sum_f32_ptx(g1);
            u1 = warp_reduce_sum_f32_ptx(u1);
        }

        if lane == 0 {
            finish_cb10_gated_pair(
                tail_row_ptr, tail_col_ptr, tail_val_u16, tail_cols_is_u16,
                bias_u16, has_bias, x_bf16, x_bf16, x_bf16, x_bf16, out_bf16,
                inter_us, 1, ch0,
                g0, 0.0, 0.0, 0.0, u0, 0.0, 0.0, 0.0,
            );
            if ch1_valid {
                finish_cb10_gated_pair(
                    tail_row_ptr, tail_col_ptr, tail_val_u16, tail_cols_is_u16,
                    bias_u16, has_bias, x_bf16, x_bf16, x_bf16, x_bf16, out_bf16,
                    inter_us, 1, ch0 + 1,
                    g1, 0.0, 0.0, 0.0, u1, 0.0, 0.0, 0.0,
                );
            }
        }
        return;
    }

    let ch = ((_block_idx_x() as usize) << 3) + warp_id;
    if ch >= inter_us {
        return;
    }
    let rg0 = packed_stripes_u32.add(ch * row_stride);
    let ru0 = packed_stripes_u32.add((inter_us + ch) * row_stride);

    let x_d0 = x_bf16;
    let x_d1 = x_bf16.add(k_us);
    let x_d2 = if num_drives >= 3 { x_bf16.add(2 * k_us) } else { x_bf16 };
    let x_d3 = if num_drives >= 4 { x_bf16.add(3 * k_us) } else { x_bf16 };

    let mut gd0 = 0.0f32; let mut gd1 = 0.0f32; let mut gd2 = 0.0f32; let mut gd3 = 0.0f32;
    let mut ud0 = 0.0f32; let mut ud1 = 0.0f32; let mut ud2 = 0.0f32; let mut ud3 = 0.0f32;

    let mut s = 0usize;
    while s < ns_us {
        let k_base = (s << 8) + (lane << 3);
        let s_off = s * step_words;
        let wg0 = unpack_cb10_lane8_f32(rg0.add(s_off), lane, smem_cb_u32, is_cb11);
        let wu0 = unpack_cb10_lane8_f32(ru0.add(s_off), lane, smem_cb_u32, is_cb11);

        {
            let xd = load_x8_bf16_as_f32(x_d0, k_base, k_us);
            gd0 += dot8_f32(wg0, xd);
            ud0 += dot8_f32(wu0, xd);
        }
        {
            let xd = load_x8_bf16_as_f32(x_d1, k_base, k_us);
            gd1 += dot8_f32(wg0, xd);
            ud1 += dot8_f32(wu0, xd);
        }
        if num_drives >= 3 {
            let xd = load_x8_bf16_as_f32(x_d2, k_base, k_us);
            gd2 += dot8_f32(wg0, xd);
            ud2 += dot8_f32(wu0, xd);
        }
        if num_drives >= 4 {
            let xd = load_x8_bf16_as_f32(x_d3, k_base, k_us);
            gd3 += dot8_f32(wg0, xd);
            ud3 += dot8_f32(wu0, xd);
        }
        s += 1;
    }

    gd0 = warp_reduce_sum_f32_ptx(gd0);
    ud0 = warp_reduce_sum_f32_ptx(ud0);
    gd1 = warp_reduce_sum_f32_ptx(gd1);
    ud1 = warp_reduce_sum_f32_ptx(ud1);
    if num_drives >= 3 { gd2 = warp_reduce_sum_f32_ptx(gd2); ud2 = warp_reduce_sum_f32_ptx(ud2); }
    if num_drives >= 4 { gd3 = warp_reduce_sum_f32_ptx(gd3); ud3 = warp_reduce_sum_f32_ptx(ud3); }

    if lane == 0 {
        finish_cb10_gated_pair(
            tail_row_ptr, tail_col_ptr, tail_val_u16, tail_cols_is_u16,
            bias_u16, has_bias, x_d0, x_d1, x_d2, x_d3, out_bf16,
            inter_us, num_drives, ch,
            gd0, gd1, gd2, gd3, ud0, ud1, ud2, ud3,
        );
    }
}

#[inline(always)]
unsafe fn finish_cb12_gated_pair(
    tail_row_ptr: *const u32,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    has_bias: u32,
    x_d0: *const u16,
    x_d1: *const u16,
    x_d2: *const u16,
    x_d3: *const u16,
    out_bf16: *mut u16,
    inter_us: usize,
    num_drives: u32,
    ch: usize,
    mut gd0: f32,
    mut gd1: f32,
    mut gd2: f32,
    mut gd3: f32,
    mut ud0: f32,
    mut ud1: f32,
    mut ud2: f32,
    mut ud3: f32,
) {
    let g_row = ch;
    let u_row = inter_us + ch;

    let g_beg = (*tail_row_ptr.add(g_row)) as usize;
    let g_end = (*tail_row_ptr.add(g_row + 1)) as usize;
    let mut idx = g_beg;
    while idx < g_end {
        let col = (*tail_col_u32.add(idx)) as usize;
        let tv = bf16_bits_to_f32(*tail_val_u16.add(idx));
        gd0 += tv * bf16_bits_to_f32(*x_d0.add(col));
        if num_drives >= 2 { gd1 += tv * bf16_bits_to_f32(*x_d1.add(col)); }
        if num_drives >= 3 { gd2 += tv * bf16_bits_to_f32(*x_d2.add(col)); }
        if num_drives >= 4 { gd3 += tv * bf16_bits_to_f32(*x_d3.add(col)); }
        idx += 1;
    }

    let u_beg = (*tail_row_ptr.add(u_row)) as usize;
    let u_end = (*tail_row_ptr.add(u_row + 1)) as usize;
    let mut uidx = u_beg;
    while uidx < u_end {
        let col = (*tail_col_u32.add(uidx)) as usize;
        let tv = bf16_bits_to_f32(*tail_val_u16.add(uidx));
        ud0 += tv * bf16_bits_to_f32(*x_d0.add(col));
        if num_drives >= 2 { ud1 += tv * bf16_bits_to_f32(*x_d1.add(col)); }
        if num_drives >= 3 { ud2 += tv * bf16_bits_to_f32(*x_d2.add(col)); }
        if num_drives >= 4 { ud3 += tv * bf16_bits_to_f32(*x_d3.add(col)); }
        uidx += 1;
    }

    let (gb, ub) = if has_bias != 0 && !bias_u16.is_null() {
        (bf16_bits_to_f32(*bias_u16.add(g_row)), bf16_bits_to_f32(*bias_u16.add(u_row)))
    } else {
        (0.0f32, 0.0f32)
    };

    *out_bf16.add(ch) = f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gd0 + gb, ud0 + ub));
    if num_drives >= 2 {
        *out_bf16.add(inter_us + ch) = f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gd1 + gb, ud1 + ub));
    }
    if num_drives >= 3 {
        *out_bf16.add(2 * inter_us + ch) = f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gd2 + gb, ud2 + ub));
    }
    if num_drives >= 4 {
        *out_bf16.add(3 * inter_us + ch) = f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gd3 + gb, ud3 + ub));
    }
}

/// Fused single-launch `Gate + Up + SiLU * Mul` GEMV (`B = 1..4`) on a concatenated `[2 * inter_rows, k_cols]`
/// `cb12` resident plan, writing `[num_drives, inter_rows]` BF16 directly (`0` intermediate VRAM traffic).
/// Launch with `blockDim.x = 256`: `16` channels/CTA at `B=1`, `8` channels/CTA at `B=2..4`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb12_gated_mlp_gemv_bf16_ptx(
    codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    inter_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    has_bias: u32,
) {
    if inter_rows == 0 || k_cols == 0 || num_drives == 0 || num_drives > 4 {
        return;
    }
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_cb12_gmlp_smem[16384];\n\tcvta.shared.u64 {out}, __t4_cb12_gmlp_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u32 = smem_base as *mut u32;
    let tid = _thread_idx_x() as usize;
    let cb_u32 = codebook_u16 as *const u32;
    let mut ci = tid;
    while ci < 2048 {
        let pair = *cb_u32.add(ci);
        let dst = ci << 1;
        *smem_cb_u32.add(dst) = pair << 16;
        *smem_cb_u32.add(dst + 1) = pair & 0xFFFF_0000;
        ci += 256;
    }
    syncthreads_ptx();

    let warp_id = tid >> 5;
    let lane = tid & 31;
    let inter_us = inter_rows as usize;
    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let row_stride = ns_us * 96;

    if num_drives == 1 {
        let ch0 = ((_block_idx_x() as usize) << 4) + (warp_id << 1);
        if ch0 >= inter_us {
            return;
        }
        let ch1_valid = ch0 + 1 < inter_us;
        let rg0 = packed_stripes_u32.add(ch0 * row_stride);
        let ru0 = packed_stripes_u32.add((inter_us + ch0) * row_stride);
        let rg1 = if ch1_valid { rg0.add(row_stride) } else { rg0 };
        let ru1 = if ch1_valid { ru0.add(row_stride) } else { ru0 };

        let mut g0 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut g1 = 0.0f32;
        let mut u1 = 0.0f32;

        let mut s = 0usize;
        while s < ns_us {
            let k_base = (s << 8) + (lane << 3);
            let xd = load_x8_bf16_as_f32(x_bf16, k_base, k_us);
            let s_off = s * 96;
            {
                let w = unpack_cb12_lane8_f32(rg0.add(s_off), lane, smem_cb_u32);
                g0 += dot8_f32(w, xd);
            }
            {
                let w = unpack_cb12_lane8_f32(ru0.add(s_off), lane, smem_cb_u32);
                u0 += dot8_f32(w, xd);
            }
            if ch1_valid {
                {
                    let w = unpack_cb12_lane8_f32(rg1.add(s_off), lane, smem_cb_u32);
                    g1 += dot8_f32(w, xd);
                }
                {
                    let w = unpack_cb12_lane8_f32(ru1.add(s_off), lane, smem_cb_u32);
                    u1 += dot8_f32(w, xd);
                }
            }
            s += 1;
        }

        g0 = warp_reduce_sum_f32_ptx(g0);
        u0 = warp_reduce_sum_f32_ptx(u0);
        if ch1_valid {
            g1 = warp_reduce_sum_f32_ptx(g1);
            u1 = warp_reduce_sum_f32_ptx(u1);
        }

        if lane == 0 {
            finish_cb12_gated_pair(
                tail_row_ptr, tail_col_u32, tail_val_u16,
                bias_u16, has_bias, x_bf16, x_bf16, x_bf16, x_bf16, out_bf16,
                inter_us, 1, ch0,
                g0, 0.0, 0.0, 0.0, u0, 0.0, 0.0, 0.0,
            );
            if ch1_valid {
                finish_cb12_gated_pair(
                    tail_row_ptr, tail_col_u32, tail_val_u16,
                    bias_u16, has_bias, x_bf16, x_bf16, x_bf16, x_bf16, out_bf16,
                    inter_us, 1, ch0 + 1,
                    g1, 0.0, 0.0, 0.0, u1, 0.0, 0.0, 0.0,
                );
            }
        }
        return;
    }

    let ch = ((_block_idx_x() as usize) << 3) + warp_id;
    if ch >= inter_us {
        return;
    }
    let rg0 = packed_stripes_u32.add(ch * row_stride);
    let ru0 = packed_stripes_u32.add((inter_us + ch) * row_stride);

    let x_d0 = x_bf16;
    let x_d1 = x_bf16.add(k_us);
    let x_d2 = if num_drives >= 3 { x_bf16.add(2 * k_us) } else { x_bf16 };
    let x_d3 = if num_drives >= 4 { x_bf16.add(3 * k_us) } else { x_bf16 };

    let mut gd0 = 0.0f32; let mut gd1 = 0.0f32; let mut gd2 = 0.0f32; let mut gd3 = 0.0f32;
    let mut ud0 = 0.0f32; let mut ud1 = 0.0f32; let mut ud2 = 0.0f32; let mut ud3 = 0.0f32;

    let mut s = 0usize;
    while s < ns_us {
        let k_base = (s << 8) + (lane << 3);
        let s_off = s * 96;
        let wg0 = unpack_cb12_lane8_f32(rg0.add(s_off), lane, smem_cb_u32);
        let wu0 = unpack_cb12_lane8_f32(ru0.add(s_off), lane, smem_cb_u32);

        {
            let xd = load_x8_bf16_as_f32(x_d0, k_base, k_us);
            gd0 += dot8_f32(wg0, xd);
            ud0 += dot8_f32(wu0, xd);
        }
        {
            let xd = load_x8_bf16_as_f32(x_d1, k_base, k_us);
            gd1 += dot8_f32(wg0, xd);
            ud1 += dot8_f32(wu0, xd);
        }
        if num_drives >= 3 {
            let xd = load_x8_bf16_as_f32(x_d2, k_base, k_us);
            gd2 += dot8_f32(wg0, xd);
            ud2 += dot8_f32(wu0, xd);
        }
        if num_drives >= 4 {
            let xd = load_x8_bf16_as_f32(x_d3, k_base, k_us);
            gd3 += dot8_f32(wg0, xd);
            ud3 += dot8_f32(wu0, xd);
        }
        s += 1;
    }

    gd0 = warp_reduce_sum_f32_ptx(gd0);
    ud0 = warp_reduce_sum_f32_ptx(ud0);
    gd1 = warp_reduce_sum_f32_ptx(gd1);
    ud1 = warp_reduce_sum_f32_ptx(ud1);
    if num_drives >= 3 { gd2 = warp_reduce_sum_f32_ptx(gd2); ud2 = warp_reduce_sum_f32_ptx(ud2); }
    if num_drives >= 4 { gd3 = warp_reduce_sum_f32_ptx(gd3); ud3 = warp_reduce_sum_f32_ptx(ud3); }

    if lane == 0 {
        finish_cb12_gated_pair(
            tail_row_ptr, tail_col_u32, tail_val_u16,
            bias_u16, has_bias, x_d0, x_d1, x_d2, x_d3, out_bf16,
            inter_us, num_drives, ch,
            gd0, gd1, gd2, gd3, ud0, ud1, ud2, ud3,
        );
    }
}

#[inline(always)]
unsafe fn unpack_cb10_u16_elem(smem_cb_u16: *const u16, h2: u32, j: u32, byte_val: u32) -> u16 {
    let c = (byte_val | ((h2 >> j) & 0x0100)) as usize;
    let sbit = (((h2 >> j) & 1) as u16) << 15;
    sbit | (*smem_cb_u16.add(c))
}

#[inline(always)]
unsafe fn unpack_cb11_u16_elem(
    smem_cb_u16: *const u16,
    s8: u32,
    hi16: u32,
    j: u32,
    byte_val: u32,
) -> u16 {
    let hi2 = (hi16 >> (2 * j)) & 0x3;
    let c = (byte_val | (hi2 << 8)) as usize;
    let sbit = (((s8 >> j) & 1) as u16) << 15;
    sbit | (*smem_cb_u16.add(c))
}

/// Lossless GPU `[M, K]` BF16 unpacker for `cb10`/`cb11` resident plans (`0` ULP, exact `-0.0 = 0x8000` preservation).
/// Launch with `blockDim.x = 256` (`8` warps = `8` rows per CTA), `gridDim.x = (m_rows + 7) / 8`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb10_unpack_bf16_ptx(
    mag_codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_ptr: *const u8,
    tail_val_u16: *const u16,
    out_w_bf16: *mut u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    scheme_bits: u32,
    tail_cols_is_u16: u32,
) {
    if m_rows == 0 || k_cols == 0 {
        return;
    }
    let is_cb11 = scheme_bits == 11;
    let cb_cap: usize = if is_cb11 { 1024 } else { 512 };
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_cb10_u16_smem[2048];\n\tcvta.shared.u64 {out}, __t4_cb10_u16_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u16 = smem_base as *mut u16;
    let tid = _thread_idx_x() as usize;
    let mut ci = tid;
    while ci < cb_cap {
        *smem_cb_u16.add(ci) = *mag_codebook_u16.add(ci) & 0x7FFF;
        ci += 256;
    }
    syncthreads_ptx();

    let warp_id = tid >> 5;
    let lane = tid & 31;
    let row = ((_block_idx_x() as usize) << 3) + warp_id;
    if row >= (m_rows as usize) {
        return;
    }

    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let step_words: usize = if is_cb11 { 88 } else { 80 };
    let row_stripes = packed_stripes_u32.add(row * ns_us * step_words);
    let out_row = out_w_bf16.add(row * k_us);

    let mut s = 0usize;
    while s < ns_us {
        let k_base = (s << 8) + (lane << 3);
        if k_base < k_us {
            let sb = row_stripes.add(s * step_words);
            let w0 = *sb.add(lane);
            let w1 = *sb.add(32 + lane);
            let (u0, u1, u2, u3, u4, u5, u6, u7) = if !is_cb11 {
                let h2 = (*((sb.add(64) as *const u16).add(lane))) as u32;
                (
                    unpack_cb10_u16_elem(smem_cb_u16, h2, 0, w0 & 0xFF),
                    unpack_cb10_u16_elem(smem_cb_u16, h2, 1, (w0 >> 8) & 0xFF),
                    unpack_cb10_u16_elem(smem_cb_u16, h2, 2, (w0 >> 16) & 0xFF),
                    unpack_cb10_u16_elem(smem_cb_u16, h2, 3, (w0 >> 24) & 0xFF),
                    unpack_cb10_u16_elem(smem_cb_u16, h2, 4, w1 & 0xFF),
                    unpack_cb10_u16_elem(smem_cb_u16, h2, 5, (w1 >> 8) & 0xFF),
                    unpack_cb10_u16_elem(smem_cb_u16, h2, 6, (w1 >> 16) & 0xFF),
                    unpack_cb10_u16_elem(smem_cb_u16, h2, 7, (w1 >> 24) & 0xFF),
                )
            } else {
                let s8 = (*((sb.add(64) as *const u8).add(lane))) as u32;
                let hi16 = (*((sb.add(72) as *const u16).add(lane))) as u32;
                (
                    unpack_cb11_u16_elem(smem_cb_u16, s8, hi16, 0, w0 & 0xFF),
                    unpack_cb11_u16_elem(smem_cb_u16, s8, hi16, 1, (w0 >> 8) & 0xFF),
                    unpack_cb11_u16_elem(smem_cb_u16, s8, hi16, 2, (w0 >> 16) & 0xFF),
                    unpack_cb11_u16_elem(smem_cb_u16, s8, hi16, 3, (w0 >> 24) & 0xFF),
                    unpack_cb11_u16_elem(smem_cb_u16, s8, hi16, 4, w1 & 0xFF),
                    unpack_cb11_u16_elem(smem_cb_u16, s8, hi16, 5, (w1 >> 8) & 0xFF),
                    unpack_cb11_u16_elem(smem_cb_u16, s8, hi16, 6, (w1 >> 16) & 0xFF),
                    unpack_cb11_u16_elem(smem_cb_u16, s8, hi16, 7, (w1 >> 24) & 0xFF),
                )
            };

            let dst_p = out_row.add(k_base);
            if k_base + 8 <= k_us && ((dst_p as usize) & 3) == 0 {
                let p32 = dst_p as *mut u32;
                *p32 = (u0 as u32) | ((u1 as u32) << 16);
                *p32.add(1) = (u2 as u32) | ((u3 as u32) << 16);
                *p32.add(2) = (u4 as u32) | ((u5 as u32) << 16);
                *p32.add(3) = (u6 as u32) | ((u7 as u32) << 16);
            } else {
                if k_base < k_us { *dst_p = u0; }
                if k_base + 1 < k_us { *dst_p.add(1) = u1; }
                if k_base + 2 < k_us { *dst_p.add(2) = u2; }
                if k_base + 3 < k_us { *dst_p.add(3) = u3; }
                if k_base + 4 < k_us { *dst_p.add(4) = u4; }
                if k_base + 5 < k_us { *dst_p.add(5) = u5; }
                if k_base + 6 < k_us { *dst_p.add(6) = u6; }
                if k_base + 7 < k_us { *dst_p.add(7) = u7; }
            }
        }
        s += 1;
    }

    asm!("membar.cta;\nbar.warp.sync 0xffffffff;", options(nostack));
    let tbeg = (*tail_row_ptr.add(row)) as usize;
    let tend = (*tail_row_ptr.add(row + 1)) as usize;
    let mut idx = tbeg + lane;
    while idx < tend {
        let col = read_tail_col(tail_col_ptr, tail_cols_is_u16, idx);
        *out_row.add(col) = *tail_val_u16.add(idx);
        idx += 32;
    }
}

/// Universal `SM 7.0+` zero-scratch on-chip `.shared`-SRAM `[BM=32, BN=32, BK=32]` tiled GEMM for `cb10`/`cb11` (`B >= 5`).
/// Uses `12,544 B` (`12.25 KB <= 24 KB`) `.shared` SRAM and `0` bytes of global unpack scratch.
/// Supports both standard linear output (`fused_swiglu == 0`, `out = [num_drives, m_rows]`, `tiles_m = ceil(m_rows / 32)`)
/// and fused `[Gate; Up]` SwiGLU (`fused_swiglu != 0`, `m_rows = 2 * inter_rows`, `out = [num_drives, inter_rows]`,
/// `tiles_m = ceil(inter_rows / 16)`), with `tiles_n = ceil(num_drives / 32)` and `blockDim.x = 256`
/// (supports 1D `grid = (tiles_m * tiles_n, 1, 1)` or 2D `grid = (tiles_m, tiles_n, 1)`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb10_tiled_gemm_sm70_ptx(
    mag_codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_ptr: *const u8,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    scheme_bits: u32,
    tail_cols_is_u16: u32,
    has_bias: u32,
    fused_swiglu: u32,
) {
    if m_rows == 0 || k_cols == 0 || num_drives == 0 {
        return;
    }
    let is_swiglu = fused_swiglu != 0;
    if is_swiglu && ((m_rows & 1) != 0) {
        return;
    }
    let out_rows = if is_swiglu { m_rows >> 1 } else { m_rows };
    let tiles_m = if is_swiglu {
        (((out_rows as u64) + 15) >> 4) as u32
    } else {
        (((out_rows as u64) + 31) >> 5) as u32
    };
    let tiles_n = (((num_drives as u64) + 31) >> 5) as u32;
    if tiles_m == 0 || tiles_n == 0 {
        return;
    }
    let (block_m, block_n) = resolve_tile_mn(tiles_n);
    if block_m >= tiles_m || block_n >= tiles_n {
        return;
    }

    // 4096 B codebook_f32 + 4224 B A_smem[32][33] + 4224 B B_smem[32][33] = 12,544 B
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_cb10_tile_smem[12544];\n\tcvta.shared.u64 {out}, __t4_cb10_tile_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u32 = smem_base as *mut u32;
    let a_smem = (smem_base + 4096) as *mut f32;
    let b_smem = (smem_base + 8320) as *mut f32;

    let tid = _thread_idx_x() as usize; // 0..256
    let is_cb11 = scheme_bits == 11;
    load_mag_codebook_f32_smem(mag_codebook_u16, smem_cb_u32, tid, is_cb11);
    syncthreads_ptx();

    let m_us = m_rows as usize;
    let out_rows_us = out_rows as usize;
    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let nd_us = num_drives as usize;
    let step_words: usize = if is_cb11 { 88 } else { 80 };
    let row_stride = ns_us * step_words;

    let row_local = tid >> 2; // 0..32 for tid < 128
    let l_sub = tid & 3;      // 0..4
    let (g_row, row_valid) = if tid < 128 {
        if !is_swiglu {
            let gr = (block_m as usize) * 32 + row_local;
            (gr, gr < m_us)
        } else if row_local < 16 {
            let ch = (block_m as usize) * 16 + row_local;
            (ch, ch < out_rows_us)
        } else {
            let ch = (block_m as usize) * 16 + (row_local - 16);
            (out_rows_us + ch, ch < out_rows_us)
        }
    } else {
        (0usize, false)
    };

    let (mut t_idx, t_end) = if row_valid {
        ((*tail_row_ptr.add(g_row)) as usize, (*tail_row_ptr.add(g_row + 1)) as usize)
    } else {
        (0usize, 0usize)
    };

    let drv_local = (tid.wrapping_sub(128)) >> 2;
    let g_drv = (block_n as usize) * 32 + drv_local;
    let drv_valid = tid >= 128 && g_drv < nd_us;

    let ty = tid >> 4; // 0..16
    let tx = tid & 15; // 0..16
    let mut c00 = 0.0f32;
    let mut c01 = 0.0f32;
    let mut c10 = 0.0f32;
    let mut c11 = 0.0f32;

    let num_k_tiles = (k_us + 31) >> 5;
    let mut kt = 0usize;
    while kt < num_k_tiles {
        let k0 = kt << 5;
        let col_lo = k0 + (l_sub << 3);

        if tid < 128 {
            let dst_a = a_smem.add(row_local * 33 + (l_sub << 3));
            if row_valid && col_lo < k_us {
                let s = kt >> 3;
                let stripe_lane = ((kt & 7) << 2) + l_sub;
                let sb = packed_stripes_u32.add(g_row * row_stride + s * step_words);
                let (w0, mut w1, mut w2, mut w3, mut w4, mut w5, mut w6, mut w7) =
                    unpack_cb10_lane8_f32(sb, stripe_lane, smem_cb_u32, is_cb11);
                if col_lo + 8 > k_us {
                    let rem = k_us - col_lo;
                    if rem <= 1 { w1 = 0.0; }
                    if rem <= 2 { w2 = 0.0; }
                    if rem <= 3 { w3 = 0.0; }
                    if rem <= 4 { w4 = 0.0; }
                    if rem <= 5 { w5 = 0.0; }
                    if rem <= 6 { w6 = 0.0; }
                    w7 = 0.0;
                }
                *dst_a = w0;
                *dst_a.add(1) = w1;
                *dst_a.add(2) = w2;
                *dst_a.add(3) = w3;
                *dst_a.add(4) = w4;
                *dst_a.add(5) = w5;
                *dst_a.add(6) = w6;
                *dst_a.add(7) = w7;

                while t_idx < t_end {
                    let tcol = read_tail_col(tail_col_ptr, tail_cols_is_u16, t_idx);
                    if tcol >= col_lo + 8 {
                        break;
                    }
                    if tcol >= col_lo && tcol < k_us {
                        *a_smem.add(row_local * 33 + (tcol - k0)) =
                            bf16_bits_to_f32(*tail_val_u16.add(t_idx));
                    }
                    t_idx += 1;
                }
            } else {
                *dst_a = 0.0;
                *dst_a.add(1) = 0.0;
                *dst_a.add(2) = 0.0;
                *dst_a.add(3) = 0.0;
                *dst_a.add(4) = 0.0;
                *dst_a.add(5) = 0.0;
                *dst_a.add(6) = 0.0;
                *dst_a.add(7) = 0.0;
            }
        } else {
            let dst_b = b_smem.add(drv_local * 33 + (l_sub << 3));
            if drv_valid && col_lo < k_us {
                let (x0, x1, x2, x3, x4, x5, x6, x7) =
                    load_x8_bf16_as_f32(x_bf16.add(g_drv * k_us), col_lo, k_us);
                *dst_b = x0;
                *dst_b.add(1) = x1;
                *dst_b.add(2) = x2;
                *dst_b.add(3) = x3;
                *dst_b.add(4) = x4;
                *dst_b.add(5) = x5;
                *dst_b.add(6) = x6;
                *dst_b.add(7) = x7;
            } else {
                *dst_b = 0.0;
                *dst_b.add(1) = 0.0;
                *dst_b.add(2) = 0.0;
                *dst_b.add(3) = 0.0;
                *dst_b.add(4) = 0.0;
                *dst_b.add(5) = 0.0;
                *dst_b.add(6) = 0.0;
                *dst_b.add(7) = 0.0;
            }
        }
        syncthreads_ptx();

        let a_r0 = a_smem.add(ty * 33);
        let a_r1 = a_smem.add((ty + 16) * 33);
        let b_d0 = b_smem.add((tx << 1) * 33);
        let b_d1 = b_smem.add(((tx << 1) + 1) * 33);
        let mut kk = 0usize;
        while kk < 32 {
            let a0 = *a_r0.add(kk);
            let a1 = *a_r1.add(kk);
            let b0 = *b_d0.add(kk);
            let b1 = *b_d1.add(kk);
            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
            kk += 1;
        }
        syncthreads_ptx();
        kt += 1;
    }

    let d0 = (block_n as usize) * 32 + (tx << 1);
    let d1 = d0 + 1;
    if !is_swiglu {
        let r0 = (block_m as usize) * 32 + ty;
        let r1 = r0 + 16;
        if r0 < m_us {
            let bv0 = if has_bias != 0 && !bias_u16.is_null() {
                bf16_bits_to_f32(*bias_u16.add(r0))
            } else {
                0.0f32
            };
            if d0 < nd_us { *out_bf16.add(d0 * m_us + r0) = f32_to_bf16_rne_ptx(c00 + bv0); }
            if d1 < nd_us { *out_bf16.add(d1 * m_us + r0) = f32_to_bf16_rne_ptx(c01 + bv0); }
        }
        if r1 < m_us {
            let bv1 = if has_bias != 0 && !bias_u16.is_null() {
                bf16_bits_to_f32(*bias_u16.add(r1))
            } else {
                0.0f32
            };
            if d0 < nd_us { *out_bf16.add(d0 * m_us + r1) = f32_to_bf16_rne_ptx(c10 + bv1); }
            if d1 < nd_us { *out_bf16.add(d1 * m_us + r1) = f32_to_bf16_rne_ptx(c11 + bv1); }
        }
    } else {
        let ch = (block_m as usize) * 16 + ty;
        if ch < out_rows_us {
            let (gb, ub) = if has_bias != 0 && !bias_u16.is_null() {
                (
                    bf16_bits_to_f32(*bias_u16.add(ch)),
                    bf16_bits_to_f32(*bias_u16.add(out_rows_us + ch)),
                )
            } else {
                (0.0f32, 0.0f32)
            };
            if d0 < nd_us {
                *out_bf16.add(d0 * out_rows_us + ch) =
                    f32_to_bf16_rne_ptx(silu_mul_f32_ptx(c00 + gb, c10 + ub));
            }
            if d1 < nd_us {
                *out_bf16.add(d1 * out_rows_us + ch) =
                    f32_to_bf16_rne_ptx(silu_mul_f32_ptx(c01 + gb, c11 + ub));
            }
        }
    }
}

/// Universal `SM 7.0+` zero-scratch on-chip `.shared`-SRAM `[BM=32, BN=32, BK=32]` tiled GEMM for `cb12` (`B >= 5`).
/// Uses `16,640 B` (`16.25 KB <= 24 KB`) `.shared` SRAM (`8 KB` `u16` codebook + `A_smem` + `B_smem`)
/// and `0` bytes of global unpack scratch, supporting both `fused_swiglu == 0` and `fused_swiglu != 0`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb12_tiled_gemm_sm70_ptx(
    codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    has_bias: u32,
    fused_swiglu: u32,
) {
    if m_rows == 0 || k_cols == 0 || num_drives == 0 {
        return;
    }
    let is_swiglu = fused_swiglu != 0;
    if is_swiglu && ((m_rows & 1) != 0) {
        return;
    }
    let out_rows = if is_swiglu { m_rows >> 1 } else { m_rows };
    let tiles_m = if is_swiglu {
        (((out_rows as u64) + 15) >> 4) as u32
    } else {
        (((out_rows as u64) + 31) >> 5) as u32
    };
    let tiles_n = (((num_drives as u64) + 31) >> 5) as u32;
    if tiles_m == 0 || tiles_n == 0 {
        return;
    }
    let (block_m, block_n) = resolve_tile_mn(tiles_n);
    if block_m >= tiles_m || block_n >= tiles_n {
        return;
    }

    // 8192 B codebook_u16 + 4224 B A_smem[32][33] + 4224 B B_smem[32][33] = 16,640 B
    let smem_base: usize;
    asm!(
        "{{\n\t.shared .align 16 .b8 __t4_cb12_tile_smem[16640];\n\tcvta.shared.u64 {out}, __t4_cb12_tile_smem;\n\t}}",
        out = out(reg64) smem_base,
        options(nostack, nomem, pure)
    );
    let smem_cb_u16 = smem_base as *mut u16;
    let a_smem = (smem_base + 8192) as *mut f32;
    let b_smem = (smem_base + 12416) as *mut f32;

    let tid = _thread_idx_x() as usize;
    let mut ci = tid;
    while ci < 4096 {
        *smem_cb_u16.add(ci) = *codebook_u16.add(ci);
        ci += 256;
    }
    syncthreads_ptx();

    let m_us = m_rows as usize;
    let out_rows_us = out_rows as usize;
    let k_us = k_cols as usize;
    let ns_us = num_steps as usize;
    let nd_us = num_drives as usize;
    let row_stride = ns_us * 96;

    let row_local = tid >> 2;
    let l_sub = tid & 3;
    let (g_row, row_valid) = if tid < 128 {
        if !is_swiglu {
            let gr = (block_m as usize) * 32 + row_local;
            (gr, gr < m_us)
        } else if row_local < 16 {
            let ch = (block_m as usize) * 16 + row_local;
            (ch, ch < out_rows_us)
        } else {
            let ch = (block_m as usize) * 16 + (row_local - 16);
            (out_rows_us + ch, ch < out_rows_us)
        }
    } else {
        (0usize, false)
    };

    let (mut t_idx, t_end) = if row_valid {
        ((*tail_row_ptr.add(g_row)) as usize, (*tail_row_ptr.add(g_row + 1)) as usize)
    } else {
        (0usize, 0usize)
    };

    let drv_local = (tid.wrapping_sub(128)) >> 2;
    let g_drv = (block_n as usize) * 32 + drv_local;
    let drv_valid = tid >= 128 && g_drv < nd_us;

    let ty = tid >> 4;
    let tx = tid & 15;
    let mut c00 = 0.0f32;
    let mut c01 = 0.0f32;
    let mut c10 = 0.0f32;
    let mut c11 = 0.0f32;

    let num_k_tiles = (k_us + 31) >> 5;
    let mut kt = 0usize;
    while kt < num_k_tiles {
        let k0 = kt << 5;
        let col_lo = k0 + (l_sub << 3);

        if tid < 128 {
            let dst_a = a_smem.add(row_local * 33 + (l_sub << 3));
            if row_valid && col_lo < k_us {
                let s = kt >> 3;
                let stripe_lane = ((kt & 7) << 2) + l_sub;
                let sb = packed_stripes_u32.add(g_row * row_stride + s * 96);
                let w0_u = *sb.add(stripe_lane);
                let w1_u = *sb.add(32 + stripe_lane);
                let w2_u = *sb.add(64 + stripe_lane);
                let w0 = bf16_bits_to_f32(*smem_cb_u16.add((w0_u & 0xFFF) as usize));
                let mut w1 = bf16_bits_to_f32(*smem_cb_u16.add(((w0_u >> 12) & 0xFFF) as usize));
                let mut w2 = bf16_bits_to_f32(*smem_cb_u16.add(((w0_u >> 24) | ((w1_u & 0xF) << 8)) as usize));
                let mut w3 = bf16_bits_to_f32(*smem_cb_u16.add(((w1_u >> 4) & 0xFFF) as usize));
                let mut w4 = bf16_bits_to_f32(*smem_cb_u16.add(((w1_u >> 16) & 0xFFF) as usize));
                let mut w5 = bf16_bits_to_f32(*smem_cb_u16.add(((w1_u >> 28) | ((w2_u & 0xFF) << 4)) as usize));
                let mut w6 = bf16_bits_to_f32(*smem_cb_u16.add(((w2_u >> 8) & 0xFFF) as usize));
                let mut w7 = bf16_bits_to_f32(*smem_cb_u16.add((w2_u >> 20) as usize));

                if col_lo + 8 > k_us {
                    let rem = k_us - col_lo;
                    if rem <= 1 { w1 = 0.0; }
                    if rem <= 2 { w2 = 0.0; }
                    if rem <= 3 { w3 = 0.0; }
                    if rem <= 4 { w4 = 0.0; }
                    if rem <= 5 { w5 = 0.0; }
                    if rem <= 6 { w6 = 0.0; }
                    w7 = 0.0;
                }
                *dst_a = w0;
                *dst_a.add(1) = w1;
                *dst_a.add(2) = w2;
                *dst_a.add(3) = w3;
                *dst_a.add(4) = w4;
                *dst_a.add(5) = w5;
                *dst_a.add(6) = w6;
                *dst_a.add(7) = w7;

                while t_idx < t_end {
                    let tcol = (*tail_col_u32.add(t_idx)) as usize;
                    if tcol >= col_lo + 8 {
                        break;
                    }
                    if tcol >= col_lo && tcol < k_us {
                        *a_smem.add(row_local * 33 + (tcol - k0)) =
                            bf16_bits_to_f32(*tail_val_u16.add(t_idx));
                    }
                    t_idx += 1;
                }
            } else {
                *dst_a = 0.0;
                *dst_a.add(1) = 0.0;
                *dst_a.add(2) = 0.0;
                *dst_a.add(3) = 0.0;
                *dst_a.add(4) = 0.0;
                *dst_a.add(5) = 0.0;
                *dst_a.add(6) = 0.0;
                *dst_a.add(7) = 0.0;
            }
        } else {
            let dst_b = b_smem.add(drv_local * 33 + (l_sub << 3));
            if drv_valid && col_lo < k_us {
                let (x0, x1, x2, x3, x4, x5, x6, x7) =
                    load_x8_bf16_as_f32(x_bf16.add(g_drv * k_us), col_lo, k_us);
                *dst_b = x0;
                *dst_b.add(1) = x1;
                *dst_b.add(2) = x2;
                *dst_b.add(3) = x3;
                *dst_b.add(4) = x4;
                *dst_b.add(5) = x5;
                *dst_b.add(6) = x6;
                *dst_b.add(7) = x7;
            } else {
                *dst_b = 0.0;
                *dst_b.add(1) = 0.0;
                *dst_b.add(2) = 0.0;
                *dst_b.add(3) = 0.0;
                *dst_b.add(4) = 0.0;
                *dst_b.add(5) = 0.0;
                *dst_b.add(6) = 0.0;
                *dst_b.add(7) = 0.0;
            }
        }
        syncthreads_ptx();

        let a_r0 = a_smem.add(ty * 33);
        let a_r1 = a_smem.add((ty + 16) * 33);
        let b_d0 = b_smem.add((tx << 1) * 33);
        let b_d1 = b_smem.add(((tx << 1) + 1) * 33);
        let mut kk = 0usize;
        while kk < 32 {
            let a0 = *a_r0.add(kk);
            let a1 = *a_r1.add(kk);
            let b0 = *b_d0.add(kk);
            let b1 = *b_d1.add(kk);
            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
            kk += 1;
        }
        syncthreads_ptx();
        kt += 1;
    }

    let d0 = (block_n as usize) * 32 + (tx << 1);
    let d1 = d0 + 1;
    if !is_swiglu {
        let r0 = (block_m as usize) * 32 + ty;
        let r1 = r0 + 16;
        if r0 < m_us {
            let bv0 = if has_bias != 0 && !bias_u16.is_null() {
                bf16_bits_to_f32(*bias_u16.add(r0))
            } else {
                0.0f32
            };
            if d0 < nd_us { *out_bf16.add(d0 * m_us + r0) = f32_to_bf16_rne_ptx(c00 + bv0); }
            if d1 < nd_us { *out_bf16.add(d1 * m_us + r0) = f32_to_bf16_rne_ptx(c01 + bv0); }
        }
        if r1 < m_us {
            let bv1 = if has_bias != 0 && !bias_u16.is_null() {
                bf16_bits_to_f32(*bias_u16.add(r1))
            } else {
                0.0f32
            };
            if d0 < nd_us { *out_bf16.add(d0 * m_us + r1) = f32_to_bf16_rne_ptx(c10 + bv1); }
            if d1 < nd_us { *out_bf16.add(d1 * m_us + r1) = f32_to_bf16_rne_ptx(c11 + bv1); }
        }
    } else {
        let ch = (block_m as usize) * 16 + ty;
        if ch < out_rows_us {
            let (gb, ub) = if has_bias != 0 && !bias_u16.is_null() {
                (
                    bf16_bits_to_f32(*bias_u16.add(ch)),
                    bf16_bits_to_f32(*bias_u16.add(out_rows_us + ch)),
                )
            } else {
                (0.0f32, 0.0f32)
            };
            if d0 < nd_us {
                *out_bf16.add(d0 * out_rows_us + ch) =
                    f32_to_bf16_rne_ptx(silu_mul_f32_ptx(c00 + gb, c10 + ub));
            }
            if d1 < nd_us {
                *out_bf16.add(d1 * out_rows_us + ch) =
                    f32_to_bf16_rne_ptx(silu_mul_f32_ptx(c01 + gb, c11 + ub));
            }
        }
    }
}
