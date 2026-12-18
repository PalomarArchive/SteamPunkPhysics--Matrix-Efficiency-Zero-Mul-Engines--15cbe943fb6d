//! Zero-dependency pure-Rust `safetensors` parser and multi-bank `SharedTernaryHornerT4`
//! AVX2 benchmark CLI for cached open-weight `Qwen2.5` checkpoints.

use std::env;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ptr;
use std::time::Instant;

use zero_mul_bf16_rust::t4_core::{
    bf16_decode, round_exact_big576_to_bf16, Big576, T4Counters, T4Plan, T4PlanInfo, T4_OK,
};
use zero_mul_bf16_rust::{
    t4_default_threads, t4_execute_cpu, t4_plan_create, t4_plan_destroy, t4_plan_get_info,
};

fn extract_safetensor_bf16(path: &str, tensor_name: &str) -> Result<(Vec<usize>, Vec<u16>), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len: {}", e))?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    let mut hdr_bytes = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_bytes)
        .map_err(|e| format!("read header json: {}", e))?;
    let hdr = String::from_utf8(hdr_bytes).map_err(|e| format!("utf8 header: {}", e))?;

    let needle = format!("\"{}\"", tensor_name);
    let pos = hdr
        .find(&needle)
        .ok_or_else(|| format!("tensor {} not found in {}", tensor_name, path))?;
    let tail = &hdr[pos + needle.len()..];
    let obj_end = tail
        .find('}')
        .ok_or_else(|| format!("malformed entry for {}", tensor_name))?;
    let entry = &tail[..obj_end];

    if !entry.contains("\"BF16\"") {
        return Err(format!("tensor {} is not BF16: {}", tensor_name, entry));
    }

    let parse_bracket_nums = |tag: &str| -> Result<Vec<u64>, String> {
        let tp = entry
            .find(tag)
            .ok_or_else(|| format!("missing {} in {}", tag, entry))?;
        let after = &entry[tp + tag.len()..];
        let lb = after.find('[').ok_or("missing '['")?;
        let rb = after[lb..].find(']').ok_or("missing ']'")? + lb;
        let inner = &after[lb + 1..rb];
        inner
            .split(',')
            .map(|s| {
                s.trim()
                    .parse::<u64>()
                    .map_err(|e| format!("int parse: {}", e))
            })
            .collect()
    };

    let shape_u64 = parse_bracket_nums("\"shape\"")?;
    let offsets = parse_bracket_nums("\"data_offsets\"")?;
    if offsets.len() != 2 {
        return Err("expected 2 data_offsets".to_string());
    }
    let byte_start = 8u64 + (hdr_len as u64) + offsets[0];
    let byte_len = (offsets[1] - offsets[0]) as usize;
    if byte_len % 2 != 0 {
        return Err("odd BF16 byte_len".to_string());
    }

    f.seek(SeekFrom::Start(byte_start))
        .map_err(|e| format!("seek: {}", e))?;
    let mut raw = vec![0u8; byte_len];
    f.read_exact(&mut raw)
        .map_err(|e| format!("read tensor bytes: {}", e))?;

    let words: Vec<u16> = raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let shape: Vec<usize> = shape_u64.into_iter().map(|v| v as usize).collect();
    Ok((shape, words))
}

fn oracle_bf16_dot(w_row: &[u16], x_row: &[u16]) -> u16 {
    let mut acc = Big576::zero();
    for (&w, &x) in w_row.iter().zip(x_row.iter()) {
        let (sw, ow, shw) = bf16_decode(w).unwrap();
        let (sx, ox, shx) = bf16_decode(x).unwrap();
        if sw == 0 || sx == 0 {
            continue;
        }
        let term = Big576::from_u64((ow as u64) * (ox as u64), sw * sx)
            .shl((shw as u32) + (shx as u32));
        acc.add_signed(&term, 1);
    }
    round_exact_big576_to_bf16(&acc)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        println!(
            "Usage: qwen_safetensors_cli <path/to/model.safetensors> [layer_idx=0] [drives=16]"
        );
        return;
    }
    let st_path = &args[1];
    let layer_idx: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let num_drives: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);

    let q_name = format!("model.layers.{}.self_attn.q_proj.weight", layer_idx);
    let k_name = format!("model.layers.{}.self_attn.k_proj.weight", layer_idx);
    let v_name = format!("model.layers.{}.self_attn.v_proj.weight", layer_idx);

    let (q_shape, q_w) = extract_safetensor_bf16(st_path, &q_name).expect("load q_proj");
    let (k_shape, k_w) = extract_safetensor_bf16(st_path, &k_name).expect("load k_proj");
    let (v_shape, v_w) = extract_safetensor_bf16(st_path, &v_name).expect("load v_proj");

    let cols = q_shape[1] as u32;
    assert_eq!(k_shape[1] as u32, cols);
    assert_eq!(v_shape[1] as u32, cols);

    let bank_rows = [q_shape[0] as u32, k_shape[0] as u32, v_shape[0] as u32];
    let bank_ptrs = [q_w.as_ptr(), k_w.as_ptr(), v_w.as_ptr()];
    let hw_threads = t4_default_threads();

    let t0 = Instant::now();
    let mut plan: *mut T4Plan = ptr::null_mut();
    let rc = unsafe {
        t4_plan_create(
            3,
            bank_rows.as_ptr(),
            cols,
            bank_ptrs.as_ptr(),
            hw_threads,
            &mut plan,
        )
    };
    assert_eq!(rc, T4_OK);
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut info = unsafe { core::mem::zeroed::<T4PlanInfo>() };
    unsafe { t4_plan_get_info(plan, &mut info) };

    // Deterministic synthetic BF16 activations in normal transformer range
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let drives: Vec<u16> = (0..(num_drives * cols))
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let raw = (state >> 32) as u16;
            let e = 118 + ((raw >> 7) & 0x0F);
            (raw & 0x807F) | (e << 7)
        })
        .collect();

    let mut out_q = vec![0u16; (num_drives * bank_rows[0]) as usize];
    let mut out_k = vec![0u16; (num_drives * bank_rows[1]) as usize];
    let mut out_v = vec![0u16; (num_drives * bank_rows[2]) as usize];
    let out_ptrs = [out_q.as_mut_ptr(), out_k.as_mut_ptr(), out_v.as_mut_ptr()];

    let mut cnt = T4Counters::default();
    unsafe {
        t4_execute_cpu(plan, num_drives, drives.as_ptr(), out_ptrs.as_ptr(), 1, &mut cnt);
    }

    // Spot-check 32 rows against independent 2^-266 rational oracle
    for r in 0..32usize.min(bank_rows[0] as usize) {
        let wr = &q_w[r * (cols as usize)..(r + 1) * (cols as usize)];
        let xd = &drives[0..(cols as usize)];
        assert_eq!(out_q[r], oracle_bf16_dot(wr, xd));
    }

    let iters = 15;
    let t_1t = Instant::now();
    for _ in 0..iters {
        unsafe {
            t4_execute_cpu(
                plan,
                num_drives,
                drives.as_ptr(),
                out_ptrs.as_ptr(),
                1,
                ptr::null_mut(),
            );
        }
    }
    let ms_1t = (t_1t.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

    let t_mt = Instant::now();
    for _ in 0..iters {
        unsafe {
            t4_execute_cpu(
                plan,
                num_drives,
                drives.as_ptr(),
                out_ptrs.as_ptr(),
                hw_threads,
                ptr::null_mut(),
            );
        }
    }
    let ms_mt = (t_mt.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

    println!(
        "Rust SharedTernaryHornerT4 Q/K/V [{} + {} + {}] x {} (drives={}): compile={:.2} ms, 1-thread={:.3} ms, {}-thread AVX2={:.3} ms ({:.2}x), muls={}, shifts={} (vs {} naive), 0-ULP spot-check PASS",
        bank_rows[0],
        bank_rows[1],
        bank_rows[2],
        cols,
        num_drives,
        compile_ms,
        ms_1t,
        hw_threads,
        ms_mt,
        ms_1t / ms_mt,
        cnt.general_multiplications,
        cnt.horner_shifts,
        (info.total_nonzero_weights) * (num_drives as u64),
    );

    unsafe { t4_plan_destroy(plan) };
}
