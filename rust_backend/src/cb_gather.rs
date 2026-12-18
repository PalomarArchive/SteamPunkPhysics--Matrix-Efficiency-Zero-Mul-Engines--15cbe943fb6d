//! Lossless CPU Row-Gather Engine for `cb12` (12-Bit Full-Word Codebook) and `cb10`/`cb11`
//! (10-Bit / 11-Bit Sign + Magnitude Split-Plane Codebook) Compressed BF16 Matrices.
//!
//! Reconstructs `[num_ids, k_cols]` exact IEEE-754 BF16 rows directly from compressed stripe
//! bit-planes and per-row sparse CSR exception tails in `O(num_ids * k_cols)` time with `0` ULP
//! loss and `0` dense `[m_rows, k_cols]` weight materialization.

use core::slice;

use crate::cb12_core::Cb12Plan;
use crate::t4_core::{T4_ERR_BAD_ARGUMENT, T4_OK};

/// Gather `num_ids` BF16 embedding rows from a compiled `Cb12Plan` into `out_bf16` (`[num_ids, k_cols]`).
///
/// - Writes `0x0000` across the entire output row whenever `id == padding_idx` (`0 <= id < m_rows`).
/// - Returns `T4_ERR_BAD_ARGUMENT` if any `id < 0 || id >= m_rows` or if pointer/shape arguments are invalid.
pub unsafe fn cb12_gather_rows_cpu_impl(
    plan: *const Cb12Plan,
    ids_i64: *const i64,
    num_ids: u32,
    padding_idx: i64,
    out_bf16: *mut u16,
) -> i32 {
    if plan.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let p = &*plan;
    cb12_gather_rows_raw_impl(
        p.codebook_u16,
        p.packed_stripes_u32,
        p.tail_row_ptr,
        p.tail_col_u32,
        p.tail_val_u16,
        p.info.m_rows,
        p.info.k_cols,
        p.info.num_steps,
        ids_i64,
        num_ids,
        padding_idx,
        out_bf16,
    )
}

/// Raw-pointer variant of `cb12` 12-bit stripe + CSR sparse-tail CPU row gather.
#[allow(clippy::too_many_arguments)]
pub unsafe fn cb12_gather_rows_raw_impl(
    codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    ids_i64: *const i64,
    num_ids: u32,
    padding_idx: i64,
    out_bf16: *mut u16,
) -> i32 {
    let m = m_rows as usize;
    let k = k_cols as usize;
    let ns = num_steps as usize;
    if m == 0 || k == 0 || ns < (k + 255) / 256 {
        return T4_ERR_BAD_ARGUMENT;
    }
    if codebook_u16.is_null() || packed_stripes_u32.is_null() || tail_row_ptr.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    if m.checked_mul(ns).and_then(|v| v.checked_mul(96)).is_none() {
        return T4_ERR_BAD_ARGUMENT;
    }
    if num_ids == 0 {
        return T4_OK;
    }
    if ids_i64.is_null() || out_bf16.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let n_ids = num_ids as usize;
    if n_ids.checked_mul(k).is_none() {
        return T4_ERR_BAD_ARGUMENT;
    }

    let ids = slice::from_raw_parts(ids_i64, n_ids);
    let m_i64 = m_rows as i64;
    for &id in ids {
        if id < 0 || id >= m_i64 {
            return T4_ERR_BAD_ARGUMENT;
        }
    }

    let cb = slice::from_raw_parts(codebook_u16, 4096);
    let row_stride_u32 = ns * 96;

    for (out_idx, &id) in ids.iter().enumerate() {
        let out_row = slice::from_raw_parts_mut(out_bf16.add(out_idx * k), k);
        if id == padding_idx {
            for dst in out_row.iter_mut() {
                *dst = 0x0000;
            }
            continue;
        }

        let r = id as usize;
        let row_stripes = packed_stripes_u32.add(r * row_stride_u32);
        for s in 0..ns {
            let sb = row_stripes.add(s * 96);
            for lane in 0..32usize {
                let k_base = s * 256 + lane * 8;
                if k_base >= k {
                    break;
                }
                let w0 = *sb.add(lane);
                let w1 = *sb.add(32 + lane);
                let w2 = *sb.add(64 + lane);
                let codes = [
                    (w0 & 0xFFF) as usize,
                    ((w0 >> 12) & 0xFFF) as usize,
                    ((w0 >> 24) | ((w1 & 0xF) << 8)) as usize,
                    ((w1 >> 4) & 0xFFF) as usize,
                    ((w1 >> 16) & 0xFFF) as usize,
                    ((w1 >> 28) | ((w2 & 0xFF) << 4)) as usize,
                    ((w2 >> 8) & 0xFFF) as usize,
                    (w2 >> 20) as usize,
                ];
                let lim = (k - k_base).min(8);
                for j in 0..lim {
                    out_row[k_base + j] = cb[codes[j]];
                }
            }
        }

        let tbeg = (*tail_row_ptr.add(r)) as usize;
        let tend = (*tail_row_ptr.add(r + 1)) as usize;
        if tbeg > tend {
            return T4_ERR_BAD_ARGUMENT;
        }
        if tbeg < tend {
            if tail_col_u32.is_null() || tail_val_u16.is_null() {
                return T4_ERR_BAD_ARGUMENT;
            }
            for idx in tbeg..tend {
                let col = (*tail_col_u32.add(idx)) as usize;
                if col >= k {
                    return T4_ERR_BAD_ARGUMENT;
                }
                out_row[col] = *tail_val_u16.add(idx);
            }
        }
    }

    T4_OK
}

/// Generic lossless CPU row-gather for `scheme_bits in {10, 11}` split sign + magnitude codebook stripes
/// with `u16` or `u32` CSR sparse exception tails.
///
/// Stripe layout per 256-column step (`32` warp lanes x `8` columns `j = 0..8`):
/// - `scheme_bits == 10` (`80` `u32`s/step, `512`-entry `mag_codebook_u16`):
///   - `sb[0..32]`: `w0` (low 8 magnitude-code bits for `j = 0..4`)
///   - `sb[32..64]`: `w1` (low 8 magnitude-code bits for `j = 4..8`)
///   - `sb[64..80]` as `*const u16 + lane`: `h2` (low byte = 8 sign bits, high byte = 8 bit-8 magnitude bits)
/// - `scheme_bits == 11` (`88` `u32`s/step, `1024`-entry `mag_codebook_u16`):
///   - `sb[0..32]`: `w0` (low 8 magnitude-code bits for `j = 0..4`)
///   - `sb[32..64]`: `w1` (low 8 magnitude-code bits for `j = 4..8`)
///   - `sb[64..72]` as `*const u8 + lane`: `signs8` (8 sign bits for `j = 0..8`)
///   - `sb[72..88]` as `*const u16 + lane`: `hi16` (2 high magnitude-code bits `[9:8]` per `j = 0..8`)
#[allow(clippy::too_many_arguments)]
pub unsafe fn cb10_gather_rows_raw_impl(
    mag_codebook_u16: *const u16,
    scheme_bits: u32,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u16: *const u16,
    tail_col_u32: *const u32,
    tail_cols_is_u16: u32,
    tail_val_u16: *const u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    ids_i64: *const i64,
    num_ids: u32,
    padding_idx: i64,
    out_bf16: *mut u16,
) -> i32 {
    if scheme_bits != 10 && scheme_bits != 11 {
        return T4_ERR_BAD_ARGUMENT;
    }
    let m = m_rows as usize;
    let k = k_cols as usize;
    let ns = num_steps as usize;
    if m == 0 || k == 0 || ns < (k + 255) / 256 {
        return T4_ERR_BAD_ARGUMENT;
    }
    if mag_codebook_u16.is_null() || packed_stripes_u32.is_null() || tail_row_ptr.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let step_words: usize = if scheme_bits == 10 { 80 } else { 88 };
    if m
        .checked_mul(ns)
        .and_then(|v| v.checked_mul(step_words))
        .is_none()
    {
        return T4_ERR_BAD_ARGUMENT;
    }
    if num_ids == 0 {
        return T4_OK;
    }
    if ids_i64.is_null() || out_bf16.is_null() {
        return T4_ERR_BAD_ARGUMENT;
    }
    let n_ids = num_ids as usize;
    if n_ids.checked_mul(k).is_none() {
        return T4_ERR_BAD_ARGUMENT;
    }

    let ids = slice::from_raw_parts(ids_i64, n_ids);
    let m_i64 = m_rows as i64;
    for &id in ids {
        if id < 0 || id >= m_i64 {
            return T4_ERR_BAD_ARGUMENT;
        }
    }

    let cb_len: usize = if scheme_bits == 10 { 512 } else { 1024 };
    let mag_cb = slice::from_raw_parts(mag_codebook_u16, cb_len);
    let row_stride_u32 = ns * step_words;
    let use_u16_tail = tail_cols_is_u16 != 0;

    for (out_idx, &id) in ids.iter().enumerate() {
        let out_row = slice::from_raw_parts_mut(out_bf16.add(out_idx * k), k);
        if id == padding_idx {
            for dst in out_row.iter_mut() {
                *dst = 0x0000;
            }
            continue;
        }

        let r = id as usize;
        let row_stripes = packed_stripes_u32.add(r * row_stride_u32);

        if scheme_bits == 10 {
            for s in 0..ns {
                let sb = row_stripes.add(s * 80);
                let h2_base = sb.add(64) as *const u16;
                for lane in 0..32usize {
                    let k_base = s * 256 + lane * 8;
                    if k_base >= k {
                        break;
                    }
                    let w0 = *sb.add(lane);
                    let w1 = *sb.add(32 + lane);
                    let h2 = (*h2_base.add(lane)) as u32;
                    let lim = (k - k_base).min(8);
                    for j in 0..lim {
                        let lo8 = if j < 4 {
                            (w0 >> (j * 8)) & 0xFF
                        } else {
                            (w1 >> ((j - 4) * 8)) & 0xFF
                        };
                        let bit8 = ((h2 >> (8 + j)) & 1) << 8;
                        let code = (lo8 | bit8) as usize;
                        let sign_mask = (((h2 >> j) & 1) as u16) << 15;
                        out_row[k_base + j] = mag_cb[code] | sign_mask;
                    }
                }
            }
        } else {
            for s in 0..ns {
                let sb = row_stripes.add(s * 88);
                let signs_base = sb.add(64) as *const u8;
                let hi16_base = sb.add(72) as *const u16;
                for lane in 0..32usize {
                    let k_base = s * 256 + lane * 8;
                    if k_base >= k {
                        break;
                    }
                    let w0 = *sb.add(lane);
                    let w1 = *sb.add(32 + lane);
                    let signs8 = (*signs_base.add(lane)) as u32;
                    let hi16 = (*hi16_base.add(lane)) as u32;
                    let lim = (k - k_base).min(8);
                    for j in 0..lim {
                        let lo8 = if j < 4 {
                            (w0 >> (j * 8)) & 0xFF
                        } else {
                            (w1 >> ((j - 4) * 8)) & 0xFF
                        };
                        let hi2 = ((hi16 >> (2 * j)) & 0x3) << 8;
                        let code = (lo8 | hi2) as usize;
                        let sign_mask = (((signs8 >> j) & 1) as u16) << 15;
                        out_row[k_base + j] = mag_cb[code] | sign_mask;
                    }
                }
            }
        }

        let tbeg = (*tail_row_ptr.add(r)) as usize;
        let tend = (*tail_row_ptr.add(r + 1)) as usize;
        if tbeg > tend {
            return T4_ERR_BAD_ARGUMENT;
        }
        if tbeg < tend {
            if tail_val_u16.is_null() {
                return T4_ERR_BAD_ARGUMENT;
            }
            if use_u16_tail {
                if tail_col_u16.is_null() {
                    return T4_ERR_BAD_ARGUMENT;
                }
                for idx in tbeg..tend {
                    let col = (*tail_col_u16.add(idx)) as usize;
                    if col >= k {
                        return T4_ERR_BAD_ARGUMENT;
                    }
                    out_row[col] = *tail_val_u16.add(idx);
                }
            } else {
                if tail_col_u32.is_null() {
                    return T4_ERR_BAD_ARGUMENT;
                }
                for idx in tbeg..tend {
                    let col = (*tail_col_u32.add(idx)) as usize;
                    if col >= k {
                        return T4_ERR_BAD_ARGUMENT;
                    }
                    out_row[col] = *tail_val_u16.add(idx);
                }
            }
        }
    }

    T4_OK
}
