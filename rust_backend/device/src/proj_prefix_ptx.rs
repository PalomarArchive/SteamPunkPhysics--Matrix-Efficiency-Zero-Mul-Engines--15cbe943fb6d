//! Pure-Rust `#![no_std]` NVIDIA PTX (`nvptx64-nvidia-cuda`, `SM 7.0+`) zero-`.local`-spill
//! GPU kernels for **Engine I Canonical Projective-Prefix Radix-5** (`Z = R * B`, `0` data
//! multiplications, `3.37x` fewer additions, `4.0x` fewer intermediate slots, `5.0x` fewer
//! per-stage global loads via 25-scalar register caching, and `8.0x` less intermediate DRAM
//! traffic in the certified `i32` fast lane), plus strided-`Z` multi-bank readout kernels
//! for zero-CPU-bounce GPU `SharedIncidenceZPanel` / `IncidenceBankGroup`.
//!
//! All 25 Latin-transversal sums per projective prefix group are unrolled in virtual PTX
//! scalar registers with zero local arrays and zero `.local` stack spill bytes.

use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};

macro_rules! emit_proj_prefix_intermediate_25 {
    ($T:ty, $base:expr, $prev:expr, $wp:expr, $out:expr, $stage_tbl:expr, $g:expr, $j:expr) => {{
        let b0 = $base;
        let b1 = $base.add($prev);
        let b2 = $base.add(2 * $prev);
        let b3 = $base.add(3 * $prev);
        let b4 = $base.add(4 * $prev);

        let x00: $T = *b0;
        let x01: $T = *b0.add($wp);
        let x02: $T = *b0.add(2 * $wp);
        let x03: $T = *b0.add(3 * $wp);
        let x04: $T = *b0.add(4 * $wp);

        let x10: $T = *b1;
        let x11: $T = *b1.add($wp);
        let x12: $T = *b1.add(2 * $wp);
        let x13: $T = *b1.add(3 * $wp);
        let x14: $T = *b1.add(4 * $wp);

        let x20: $T = *b2;
        let x21: $T = *b2.add($wp);
        let x22: $T = *b2.add(2 * $wp);
        let x23: $T = *b2.add(3 * $wp);
        let x24: $T = *b2.add(4 * $wp);

        let x30: $T = *b3;
        let x31: $T = *b3.add($wp);
        let x32: $T = *b3.add(2 * $wp);
        let x33: $T = *b3.add(3 * $wp);
        let x34: $T = *b3.add(4 * $wp);

        let x40: $T = *b4;
        let x41: $T = *b4.add($wp);
        let x42: $T = *b4.add(2 * $wp);
        let x43: $T = *b4.add(3 * $wp);
        let x44: $T = *b4.add(4 * $wp);

        let tbl = $stage_tbl.add($g * 5);
        let r0 = (*tbl) as usize;
        let r1 = (*tbl.add(1)) as usize;
        let r2 = (*tbl.add(2)) as usize;
        let r3 = (*tbl.add(3)) as usize;
        let r4 = (*tbl.add(4)) as usize;

        // c = 0: lut[0][t] = (t, t, t, t, t)
        let y0 = $out.add(r0 * $wp + $j);
        *y0 = x00.wrapping_add(x10).wrapping_add(x20).wrapping_add(x30).wrapping_add(x40);
        *y0.add($wp) = x01.wrapping_add(x11).wrapping_add(x21).wrapping_add(x31).wrapping_add(x41);
        *y0.add(2 * $wp) = x02.wrapping_add(x12).wrapping_add(x22).wrapping_add(x32).wrapping_add(x42);
        *y0.add(3 * $wp) = x03.wrapping_add(x13).wrapping_add(x23).wrapping_add(x33).wrapping_add(x43);
        *y0.add(4 * $wp) = x04.wrapping_add(x14).wrapping_add(x24).wrapping_add(x34).wrapping_add(x44);

        // c = 1 (inv = 1): s + r == t (mod 5)
        let y1 = $out.add(r1 * $wp + $j);
        *y1 = x00.wrapping_add(x14).wrapping_add(x23).wrapping_add(x32).wrapping_add(x41);
        *y1.add($wp) = x01.wrapping_add(x10).wrapping_add(x24).wrapping_add(x33).wrapping_add(x42);
        *y1.add(2 * $wp) = x02.wrapping_add(x11).wrapping_add(x20).wrapping_add(x34).wrapping_add(x43);
        *y1.add(3 * $wp) = x03.wrapping_add(x12).wrapping_add(x21).wrapping_add(x30).wrapping_add(x44);
        *y1.add(4 * $wp) = x04.wrapping_add(x13).wrapping_add(x22).wrapping_add(x31).wrapping_add(x40);

        // c = 2 (inv = 3): 2*s + r == t (mod 5)
        let y2 = $out.add(r2 * $wp + $j);
        *y2 = x00.wrapping_add(x12).wrapping_add(x24).wrapping_add(x31).wrapping_add(x43);
        *y2.add($wp) = x03.wrapping_add(x10).wrapping_add(x22).wrapping_add(x34).wrapping_add(x41);
        *y2.add(2 * $wp) = x01.wrapping_add(x13).wrapping_add(x20).wrapping_add(x32).wrapping_add(x44);
        *y2.add(3 * $wp) = x04.wrapping_add(x11).wrapping_add(x23).wrapping_add(x30).wrapping_add(x42);
        *y2.add(4 * $wp) = x02.wrapping_add(x14).wrapping_add(x21).wrapping_add(x33).wrapping_add(x40);

        // c = 3 (inv = 2): 3*s + r == t (mod 5)
        let y3 = $out.add(r3 * $wp + $j);
        *y3 = x00.wrapping_add(x13).wrapping_add(x21).wrapping_add(x34).wrapping_add(x42);
        *y3.add($wp) = x02.wrapping_add(x10).wrapping_add(x23).wrapping_add(x31).wrapping_add(x44);
        *y3.add(2 * $wp) = x04.wrapping_add(x12).wrapping_add(x20).wrapping_add(x33).wrapping_add(x41);
        *y3.add(3 * $wp) = x01.wrapping_add(x14).wrapping_add(x22).wrapping_add(x30).wrapping_add(x43);
        *y3.add(4 * $wp) = x03.wrapping_add(x11).wrapping_add(x24).wrapping_add(x32).wrapping_add(x40);

        // c = 4 (inv = 4): 4*s + r == t (mod 5)
        let y4 = $out.add(r4 * $wp + $j);
        *y4 = x00.wrapping_add(x11).wrapping_add(x22).wrapping_add(x33).wrapping_add(x44);
        *y4.add($wp) = x04.wrapping_add(x10).wrapping_add(x21).wrapping_add(x32).wrapping_add(x43);
        *y4.add(2 * $wp) = x03.wrapping_add(x14).wrapping_add(x20).wrapping_add(x31).wrapping_add(x42);
        *y4.add(3 * $wp) = x02.wrapping_add(x13).wrapping_add(x24).wrapping_add(x30).wrapping_add(x41);
        *y4.add(4 * $wp) = x01.wrapping_add(x12).wrapping_add(x23).wrapping_add(x34).wrapping_add(x40);
    }};
}

macro_rules! emit_proj_prefix_final_20_i64 {
    ($base:expr, $prev:expr, $wp:expr, $z_out:expr, $zld:expr, $zc:expr, $stage_tbl:expr, $g:expr) => {{
        let b0 = $base;
        let b1 = $base.add($prev);
        let b2 = $base.add(2 * $prev);
        let b3 = $base.add(3 * $prev);
        let b4 = $base.add(4 * $prev);

        // Note: t = 0 is pruned on final stage `d - 1`, so `x00` is never read.
        let x01 = (*b0.add($wp)) as i64;
        let x02 = (*b0.add(2 * $wp)) as i64;
        let x03 = (*b0.add(3 * $wp)) as i64;
        let x04 = (*b0.add(4 * $wp)) as i64;

        let x10 = (*b1) as i64;
        let x11 = (*b1.add($wp)) as i64;
        let x12 = (*b1.add(2 * $wp)) as i64;
        let x13 = (*b1.add(3 * $wp)) as i64;
        let x14 = (*b1.add(4 * $wp)) as i64;

        let x20 = (*b2) as i64;
        let x21 = (*b2.add($wp)) as i64;
        let x22 = (*b2.add(2 * $wp)) as i64;
        let x23 = (*b2.add(3 * $wp)) as i64;
        let x24 = (*b2.add(4 * $wp)) as i64;

        let x30 = (*b3) as i64;
        let x31 = (*b3.add($wp)) as i64;
        let x32 = (*b3.add(2 * $wp)) as i64;
        let x33 = (*b3.add(3 * $wp)) as i64;
        let x34 = (*b3.add(4 * $wp)) as i64;

        let x40 = (*b4) as i64;
        let x41 = (*b4.add($wp)) as i64;
        let x42 = (*b4.add(2 * $wp)) as i64;
        let x43 = (*b4.add(3 * $wp)) as i64;
        let x44 = (*b4.add(4 * $wp)) as i64;

        let tbl = $stage_tbl.add($g * 5);
        let r0 = (*tbl) as usize;
        let r1 = (*tbl.add(1)) as usize;
        let r2 = (*tbl.add(2)) as usize;
        let r3 = (*tbl.add(3)) as usize;
        let r4 = (*tbl.add(4)) as usize;

        // c = 0, t = 1..4
        let y0 = $z_out.add(r0 * $zld + $zc);
        *y0 = x01 + x11 + x21 + x31 + x41;
        *y0.add($zld) = x02 + x12 + x22 + x32 + x42;
        *y0.add(2 * $zld) = x03 + x13 + x23 + x33 + x43;
        *y0.add(3 * $zld) = x04 + x14 + x24 + x34 + x44;

        // c = 1, t = 1..4
        let y1 = $z_out.add(r1 * $zld + $zc);
        *y1 = x01 + x10 + x24 + x33 + x42;
        *y1.add($zld) = x02 + x11 + x20 + x34 + x43;
        *y1.add(2 * $zld) = x03 + x12 + x21 + x30 + x44;
        *y1.add(3 * $zld) = x04 + x13 + x22 + x31 + x40;

        // c = 2, t = 1..4
        let y2 = $z_out.add(r2 * $zld + $zc);
        *y2 = x03 + x10 + x22 + x34 + x41;
        *y2.add($zld) = x01 + x13 + x20 + x32 + x44;
        *y2.add(2 * $zld) = x04 + x11 + x23 + x30 + x42;
        *y2.add(3 * $zld) = x02 + x14 + x21 + x33 + x40;

        // c = 3, t = 1..4
        let y3 = $z_out.add(r3 * $zld + $zc);
        *y3 = x02 + x10 + x23 + x31 + x44;
        *y3.add($zld) = x04 + x12 + x20 + x33 + x41;
        *y3.add(2 * $zld) = x01 + x14 + x22 + x30 + x43;
        *y3.add(3 * $zld) = x03 + x11 + x24 + x32 + x40;

        // c = 4, t = 1..4
        let y4 = $z_out.add(r4 * $zld + $zc);
        *y4 = x04 + x10 + x21 + x32 + x43;
        *y4.add($zld) = x03 + x14 + x20 + x31 + x42;
        *y4.add(2 * $zld) = x02 + x13 + x24 + x30 + x41;
        *y4.add(3 * $zld) = x01 + x12 + x23 + x34 + x40;
    }};
}

/* ---------------- Certified 32-Bit (`FastI32`) Canonical Projective-Prefix Kernels ---------------- */

#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_proj_prefix_stage0_i32_ptx(
    b_mat: *const i64,
    b_ld: u32,
    col_offset: u32,
    wp: u32,
    tails: u32,
    out_a: *mut i32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let tails_us = tails as usize;
    if wp_us == 0 || tid >= tails_us * wp_us {
        return;
    }
    let tail = tid / wp_us;
    let j = tid % wp_us;
    let ld = b_ld as usize;
    let col = (col_offset as usize) + j;
    let base_r = tail * 5;

    let v0 = (*b_mat.add(base_r * ld + col)) as i32;
    let v1 = (*b_mat.add((base_r + 1) * ld + col)) as i32;
    let v2 = (*b_mat.add((base_r + 2) * ld + col)) as i32;
    let v3 = (*b_mat.add((base_r + 3) * ld + col)) as i32;
    let v4 = (*b_mat.add((base_r + 4) * ld + col)) as i32;

    let out = out_a.add(tail * 6 * wp_us + j);
    *out = v0.wrapping_add(v1).wrapping_add(v2).wrapping_add(v3).wrapping_add(v4);
    *out.add(wp_us) = v0;
    *out.add(2 * wp_us) = v1;
    *out.add(3 * wp_us) = v2;
    *out.add(4 * wp_us) = v3;
    *out.add(5 * wp_us) = v4;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_proj_prefix_stage_i32_ptx(
    cur: *const i32,
    dest: *mut i32,
    stage_tbl: *const u32,
    tails: u32,
    groups: u32,
    span: u32,
    wp: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let groups_us = groups as usize;
    let tasks_per_tail = 1 + groups_us;
    let total = (tails as usize) * tasks_per_tail * wp_us;
    if wp_us == 0 || tid >= total {
        return;
    }
    let j = tid % wp_us;
    let tmp = tid / wp_us;
    let task = tmp % tasks_per_tail;
    let tail = tmp / tasks_per_tail;

    let prev = (1 + 5 * groups_us) * wp_us;
    let next = (1 + 5 * (groups_us + (span as usize))) * wp_us;
    let f = cur.add(tail * 5 * prev);
    let out = dest.add(tail * next);

    if task == 0 {
        let v0 = *f.add(j);
        let v1 = *f.add(prev + j);
        let v2 = *f.add(2 * prev + j);
        let v3 = *f.add(3 * prev + j);
        let v4 = *f.add(4 * prev + j);
        *out.add(j) = v0.wrapping_add(v1).wrapping_add(v2).wrapping_add(v3).wrapping_add(v4);
        let c_off = (1 + groups_us * 5) * wp_us + j;
        *out.add(c_off) = v0;
        *out.add(c_off + wp_us) = v1;
        *out.add(c_off + 2 * wp_us) = v2;
        *out.add(c_off + 3 * wp_us) = v3;
        *out.add(c_off + 4 * wp_us) = v4;
    } else {
        let g = task - 1;
        let base = f.add((1 + 5 * g) * wp_us + j);
        emit_proj_prefix_intermediate_25!(i32, base, prev, wp_us, out, stage_tbl, g, j);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_proj_prefix_final_i32_to_i64_ptx(
    cur: *const i32,
    z_out: *mut i64,
    z_ld: u32,
    z_col_offset: u32,
    stage_tbl: *const u32,
    groups: u32,
    wp: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let groups_us = groups as usize;
    let tasks = 1 + groups_us;
    if wp_us == 0 || tid >= tasks * wp_us {
        return;
    }
    let j = tid % wp_us;
    let task = tid / wp_us;
    let prev = (1 + 5 * groups_us) * wp_us;
    let zld = z_ld as usize;
    let zc = (z_col_offset as usize) + j;

    if task == 0 {
        let v0 = (*cur.add(j)) as i64;
        let v1 = (*cur.add(prev + j)) as i64;
        let v2 = (*cur.add(2 * prev + j)) as i64;
        let v3 = (*cur.add(3 * prev + j)) as i64;
        let v4 = (*cur.add(4 * prev + j)) as i64;
        *z_out.add(zc) = v0 + v1 + v2 + v3 + v4;
        let top_r = 1 + groups_us * 4;
        *z_out.add(top_r * zld + zc) = v1;
        *z_out.add((top_r + 1) * zld + zc) = v2;
        *z_out.add((top_r + 2) * zld + zc) = v3;
        *z_out.add((top_r + 3) * zld + zc) = v4;
    } else {
        let g = task - 1;
        let base = cur.add((1 + 5 * g) * wp_us + j);
        emit_proj_prefix_final_20_i64!(base, prev, wp_us, z_out, zld, zc, stage_tbl, g);
    }
}

/* ---------------- Full 64-Bit (`FastI64`) Canonical Projective-Prefix Kernels ---------------- */

#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_proj_prefix_stage0_i64_ptx(
    b_mat: *const i64,
    b_ld: u32,
    col_offset: u32,
    wp: u32,
    tails: u32,
    out_a: *mut i64,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let tails_us = tails as usize;
    if wp_us == 0 || tid >= tails_us * wp_us {
        return;
    }
    let tail = tid / wp_us;
    let j = tid % wp_us;
    let ld = b_ld as usize;
    let col = (col_offset as usize) + j;
    let base_r = tail * 5;

    let v0 = *b_mat.add(base_r * ld + col);
    let v1 = *b_mat.add((base_r + 1) * ld + col);
    let v2 = *b_mat.add((base_r + 2) * ld + col);
    let v3 = *b_mat.add((base_r + 3) * ld + col);
    let v4 = *b_mat.add((base_r + 4) * ld + col);

    let out = out_a.add(tail * 6 * wp_us + j);
    *out = v0.wrapping_add(v1).wrapping_add(v2).wrapping_add(v3).wrapping_add(v4);
    *out.add(wp_us) = v0;
    *out.add(2 * wp_us) = v1;
    *out.add(3 * wp_us) = v2;
    *out.add(4 * wp_us) = v3;
    *out.add(5 * wp_us) = v4;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_proj_prefix_stage_i64_ptx(
    cur: *const i64,
    dest: *mut i64,
    stage_tbl: *const u32,
    tails: u32,
    groups: u32,
    span: u32,
    wp: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let groups_us = groups as usize;
    let tasks_per_tail = 1 + groups_us;
    let total = (tails as usize) * tasks_per_tail * wp_us;
    if wp_us == 0 || tid >= total {
        return;
    }
    let j = tid % wp_us;
    let tmp = tid / wp_us;
    let task = tmp % tasks_per_tail;
    let tail = tmp / tasks_per_tail;

    let prev = (1 + 5 * groups_us) * wp_us;
    let next = (1 + 5 * (groups_us + (span as usize))) * wp_us;
    let f = cur.add(tail * 5 * prev);
    let out = dest.add(tail * next);

    if task == 0 {
        let v0 = *f.add(j);
        let v1 = *f.add(prev + j);
        let v2 = *f.add(2 * prev + j);
        let v3 = *f.add(3 * prev + j);
        let v4 = *f.add(4 * prev + j);
        *out.add(j) = v0.wrapping_add(v1).wrapping_add(v2).wrapping_add(v3).wrapping_add(v4);
        let c_off = (1 + groups_us * 5) * wp_us + j;
        *out.add(c_off) = v0;
        *out.add(c_off + wp_us) = v1;
        *out.add(c_off + 2 * wp_us) = v2;
        *out.add(c_off + 3 * wp_us) = v3;
        *out.add(c_off + 4 * wp_us) = v4;
    } else {
        let g = task - 1;
        let base = f.add((1 + 5 * g) * wp_us + j);
        emit_proj_prefix_intermediate_25!(i64, base, prev, wp_us, out, stage_tbl, g, j);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_proj_prefix_final_i64_ptx(
    cur: *const i64,
    z_out: *mut i64,
    z_ld: u32,
    z_col_offset: u32,
    stage_tbl: *const u32,
    groups: u32,
    wp: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let wp_us = wp as usize;
    let groups_us = groups as usize;
    let tasks = 1 + groups_us;
    if wp_us == 0 || tid >= tasks * wp_us {
        return;
    }
    let j = tid % wp_us;
    let task = tid / wp_us;
    let prev = (1 + 5 * groups_us) * wp_us;
    let zld = z_ld as usize;
    let zc = (z_col_offset as usize) + j;

    if task == 0 {
        let v0 = *cur.add(j);
        let v1 = *cur.add(prev + j);
        let v2 = *cur.add(2 * prev + j);
        let v3 = *cur.add(3 * prev + j);
        let v4 = *cur.add(4 * prev + j);
        *z_out.add(zc) = v0 + v1 + v2 + v3 + v4;
        let top_r = 1 + groups_us * 4;
        *z_out.add(top_r * zld + zc) = v1;
        *z_out.add((top_r + 1) * zld + zc) = v2;
        *z_out.add((top_r + 2) * zld + zc) = v3;
        *z_out.add((top_r + 3) * zld + zc) = v4;
    } else {
        let g = task - 1;
        let base = cur.add((1 + 5 * g) * wp_us + j);
        emit_proj_prefix_final_20_i64!(base, prev, wp_us, z_out, zld, zc, stage_tbl, g);
    }
}

/* ---------------- Strided-`Z` Readout Kernels for GPU `SharedIncidenceZPanel` ---------------- */

#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_ktap_gather_strided_z_ptx(
    z_full: *const i64,
    z_ld: u32,
    p_cols: u32,
    m_rows: u32,
    c_row_ptr: *const u32,
    c_col_idx: *const u32,
    c_values: *const i64,
    c_denom: i64,
    out_mat: *mut i64,
    out_ld: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let p_us = p_cols as usize;
    let m_us = m_rows as usize;
    if p_us == 0 || tid >= m_us * p_us {
        return;
    }
    let i = tid / p_us;
    let j = tid % p_us;
    let zld = z_ld as usize;

    let cbeg = (*c_row_ptr.add(i)) as usize;
    let cend = (*c_row_ptr.add(i + 1)) as usize;
    let mut acc = 0i64;
    let mut idx = cbeg;
    while idx < cend {
        let ck = *c_values.add(idx);
        let zk = *z_full.add((*c_col_idx.add(idx) as usize) * zld + j);
        acc += ck * zk;
        idx += 1;
    }
    if c_denom > 1 {
        acc /= c_denom;
    }
    *out_mat.add(i * (out_ld as usize) + j) = acc;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn incidence_hybrid_gather_strided_z_ptx(
    b_mat: *const i64,
    b_ld: u32,
    z_full: *const i64,
    z_ld: u32,
    sum_b: *const i64,
    vb: *const i64,
    p_cols: u32,
    m_rows: u32,
    has_u: u32,
    has_v: u32,
    has_incidence: u32,
    has_e: u32,
    u_vec: *const i64,
    c_row_ptr: *const u32,
    c_col_idx: *const u32,
    c_values: *const i64,
    c_denom: i64,
    e_row_ptr: *const u32,
    e_col_idx: *const u32,
    e_values: *const i64,
    out_mat: *mut i64,
    out_ld: u32,
) {
    let tid = ((_block_idx_x() as u64) * (_block_dim_x() as u64) + (_thread_idx_x() as u64)) as usize;
    let p_us = p_cols as usize;
    let m_us = m_rows as usize;
    if p_us == 0 || tid >= m_us * p_us {
        return;
    }
    let i = tid / p_us;
    let j = tid % p_us;
    let zld = z_ld as usize;
    let bld = b_ld as usize;

    let mut total = 0i64;
    if has_u != 0 && !u_vec.is_null() && !sum_b.is_null() {
        let ui = *u_vec.add(i);
        if ui != 0 {
            total += ui * (*sum_b.add(j));
        }
    }
    if has_v != 0 && !vb.is_null() {
        total += *vb.add(j);
    }
    if has_incidence != 0 && !c_row_ptr.is_null() && !z_full.is_null() {
        let cbeg = (*c_row_ptr.add(i)) as usize;
        let cend = (*c_row_ptr.add(i + 1)) as usize;
        let mut inc_acc = 0i64;
        let mut idx = cbeg;
        while idx < cend {
            let ck = *c_values.add(idx);
            let zk = *z_full.add((*c_col_idx.add(idx) as usize) * zld + j);
            inc_acc += ck * zk;
            idx += 1;
        }
        if c_denom > 1 {
            inc_acc /= c_denom;
        }
        total += inc_acc;
    }
    if has_e != 0 && !e_row_ptr.is_null() && !b_mat.is_null() {
        let ebeg = (*e_row_ptr.add(i)) as usize;
        let eend = (*e_row_ptr.add(i + 1)) as usize;
        let mut idx = ebeg;
        while idx < eend {
            let ek = *e_values.add(idx);
            let bk = *b_mat.add((*e_col_idx.add(idx) as usize) * bld + j);
            total += ek * bk;
            idx += 1;
        }
    }
    *out_mat.add(i * (out_ld as usize) + j) = total;
}
