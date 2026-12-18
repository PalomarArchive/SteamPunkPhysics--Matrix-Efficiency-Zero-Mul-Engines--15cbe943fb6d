//! Standalone zero-dependency Pure-Rust benchmark & exactness verification CLI for:
//!   - **Engine I:** Projective-Pruned `F_5^d` Affine-Hyperplane Incidence (`Z = R * B`, `0` muls),
//!     Sparse `k`-Tap Gather (`C * Z / q`), and 4-Term Hybrid (`u * 1^T + 1 * v^T + C * R / q + E`)
//!     across 1-Thread Rust, Multi-Core Rust, and `SM 7.0+` Zero-Spill CUDA PTX GPU;
//!   - **Engine II:** Compact `v3 K64` Zero-Multiplier `CSD-Horner-T5` (Integer Multi-Bank),
//!     `SharedTernaryHornerT4` Exact BF16 (Single-Rounded Affine `[W | b] * [x; 1]` in `Z * 2^-266`,
//!     Unrounded Infinite-Precision 9-Limb `i576` Dyadic Residual Accumulator, `K <= 2,560`
//!     Single-Subpanel GPU PTX, and Cached `.safetensors` Open-Weight Banks), plus Zero-Multiplier
//!     `INT8 / INT64` Shared-Subset GPU PTX.

use std::env;
use std::ffi::CString;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

use zero_mul_bf16_rust::incidence_core::{
    incidence_matrix_entry, IncidenceCounters, IncidenceHybridPlan, IncidenceSource,
};
use zero_mul_bf16_rust::t4_core::{
    bf16_decode, round_exact_big576_to_bf16, Big576, T4Counters, T4Plan, T4PlanInfo, T4_OK,
    T4_OUT_LIMBS,
};
use zero_mul_bf16_rust::t5_core::{CsdHornerT5RustPlan, T5Counters, T5ExecInfo, T5PlanInfo};
use zero_mul_bf16_rust::{
    t4_cpu_has_avx2, t4_default_threads, t4_execute_cpu, t4_execute_cpu_ex, t4_execute_exact_i576,
    t4_incidence_execute_cpu, t4_incidence_hybrid_plan_from_parts, t4_incidence_ktap_plan_from_csr,
    t4_incidence_plan_destroy, t4_incidence_source_create, t4_incidence_source_destroy,
    t4_incidence_transform_z, t4_plan_create, t4_plan_create_affine, t4_plan_destroy,
    t4_plan_get_info, t4_project_i576_to_bf16, t4_t5_execute_cpu, t4_t5_plan_create,
    t4_t5_plan_destroy, t4_t5_plan_info,
};

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_i64_range(&mut self, lo: i64, hi: i64) -> i64 {
        let span = ((hi - lo) as u64) + 1;
        lo + ((self.next_u64() % span) as i64)
    }

    fn next_normal_bf16(&mut self) -> u16 {
        let raw = (self.next_u64() & 0xFFFF) as u16;
        if (raw & 0x1F) == 0 {
            return 0;
        }
        let e_clamped = 118 + (((raw >> 7) & 0xFF) % 14); // ~[2^-9, 2^+4]
        (raw & 0x807F) | (e_clamped << 7)
    }
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = samples.len();
    if n == 0 {
        0.0
    } else if (n & 1) == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    }
}

fn oracle_bf16_dot_affine(w_row: &[u16], x_row: &[u16], bias_opt: Option<u16>) -> u16 {
    let mut acc = Big576::zero();
    for (&w, &x) in w_row.iter().zip(x_row.iter()) {
        let (sw, ow, shw) = bf16_decode(w).unwrap();
        let (sx, ox, shx) = bf16_decode(x).unwrap();
        if sw == 0 || sx == 0 {
            continue;
        }
        let term =
            Big576::from_u64((ow as u64) * (ox as u64), sw * sx).shl((shw as u32) + (shx as u32));
        acc.add_signed(&term, 1);
    }
    if let Some(b) = bias_opt {
        let (sb, ob, shb) = bf16_decode(b).unwrap();
        if sb != 0 {
            acc.add_signed(&Big576::from_u64(ob as u64, sb).shl((shb as u32) + 133), 1);
        }
    }
    round_exact_big576_to_bf16(&acc)
}

fn extract_safetensor_bf16(path: &Path, tensor_name: &str) -> Result<(Vec<usize>, Vec<u16>), String> {
    let mut f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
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
        .ok_or_else(|| format!("tensor {} not found", tensor_name))?;
    let tail = &hdr[pos + needle.len()..];
    let obj_end = tail.find('}').ok_or("malformed entry")?;
    let entry = &tail[..obj_end];
    if !entry.contains("\"BF16\"") {
        return Err(format!("tensor {} is not BF16", tensor_name));
    }

    let parse_nums = |tag: &str| -> Result<Vec<u64>, String> {
        let tp = entry.find(tag).ok_or("missing tag")?;
        let after = &entry[tp + tag.len()..];
        let lb = after.find('[').ok_or("missing '['")?;
        let rb = after[lb..].find(']').ok_or("missing ']'")? + lb;
        after[lb + 1..rb]
            .split(',')
            .map(|s| s.trim().parse::<u64>().map_err(|e| e.to_string()))
            .collect()
    };
    let shape: Vec<usize> = parse_nums("\"shape\"")?
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let offsets = parse_nums("\"data_offsets\"")?;
    let byte_start = 8u64 + (hdr_len as u64) + offsets[0];
    let byte_len = (offsets[1] - offsets[0]) as usize;
    f.seek(SeekFrom::Start(byte_start))
        .map_err(|e| e.to_string())?;
    let mut raw = vec![0u8; byte_len];
    f.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let words: Vec<u16> = raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    Ok((shape, words))
}

/* ---------------- Optional Zero-Crate Dynamic CUDA + Bridge Loader for Native Rust GPU Bench ---------------- */

#[cfg(unix)]
mod dyn_gpu {
    use super::*;
    use std::ffi::c_void;

    const RTLD_LAZY: i32 = 1;
    const RTLD_LOCAL: i32 = 0;

    extern "C" {
        fn dlopen(filename: *const i8, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
    }

    pub struct DynLib(*mut c_void);
    impl DynLib {
        pub fn open(candidates: &[&str]) -> Option<Self> {
            for &c in candidates {
                if let Ok(cs) = CString::new(c) {
                    let h = unsafe { dlopen(cs.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
                    if !h.is_null() {
                        return Some(Self(h));
                    }
                }
            }
            None
        }
        pub unsafe fn sym<T: Copy>(&self, name: &str) -> Option<T> {
            let cs = CString::new(name).ok()?;
            let p = dlsym(self.0, cs.as_ptr());
            if p.is_null() {
                None
            } else {
                Some(core::mem::transmute_copy(&p))
            }
        }
    }
}

#[cfg(windows)]
mod dyn_gpu {
    use super::*;
    use std::ffi::c_void;

    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const i8) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const i8) -> *mut c_void;
    }

    pub struct DynLib(*mut c_void);
    impl DynLib {
        pub fn open(candidates: &[&str]) -> Option<Self> {
            for &c in candidates {
                if let Ok(cs) = CString::new(c) {
                    let h = unsafe { LoadLibraryA(cs.as_ptr()) };
                    if !h.is_null() {
                        return Some(Self(h));
                    }
                }
            }
            None
        }
        pub unsafe fn sym<T: Copy>(&self, name: &str) -> Option<T> {
            let cs = CString::new(name).ok()?;
            let p = GetProcAddress(self.0, cs.as_ptr());
            if p.is_null() {
                None
            } else {
                Some(core::mem::transmute_copy(&p))
            }
        }
    }
}

struct GpuBenchHarness {
    ptx_cstr: CString,
    cu_mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> i32,
    cu_mem_free: unsafe extern "C" fn(u64) -> i32,
    cu_memcpy_htod: unsafe extern "C" fn(u64, *const u8, usize) -> i32,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut u8, u64, usize) -> i32,
    cu_ctx_sync: unsafe extern "C" fn() -> i32,
    t4_gpu_plan_upload:
        unsafe extern "C" fn(*const T4Plan, *const i8, *mut *mut u8) -> i32,
    t4_gpu_plan_destroy: unsafe extern "C" fn(*mut u8),
    t4_gpu_execute_dev:
        unsafe extern "C" fn(*const u8, u32, u64, *const u64, *const u64, u64) -> i32,
    t4_gpu_inc_upload:
        unsafe extern "C" fn(*const IncidenceHybridPlan, *const i8, *mut *mut u8) -> i32,
    t4_gpu_inc_destroy: unsafe extern "C" fn(*mut u8),
    t4_gpu_inc_exec:
        unsafe extern "C" fn(*const u8, u32, u64, u64, u32, u64) -> i32,
    t4_gpu_inc_z:
        unsafe extern "C" fn(*const IncidenceSource, *const i8, u32, u64, u64, u32, u64) -> i32,
}

impl GpuBenchHarness {
    fn try_load(build_dir: &Path) -> Option<Self> {
        let ptx_path = build_dir.join("t4_zero_mul_sm70.ptx");
        if !ptx_path.exists() {
            return None;
        }
        let bridge_path = if cfg!(windows) {
            build_dir.join("zero_mul_bf16_rust.dll")
        } else {
            build_dir.join("libzero_mul_bf16_rust.so")
        };
        let bridge_str = bridge_path.to_str()?;
        let bridge = dyn_gpu::DynLib::open(&[bridge_str])?;

        let cuda_candidates: &[&str] = if cfg!(windows) {
            &["nvcuda.dll"]
        } else {
            &["libcuda.so.1", "libcuda.so", "/usr/lib/wsl/lib/libcuda.so.1"]
        };
        let cuda = dyn_gpu::DynLib::open(cuda_candidates)?;

        unsafe {
            let gpu_avail: unsafe extern "C" fn() -> i32 = bridge.sym("t4_gpu_is_available")?;
            if gpu_avail() == 0 {
                return None;
            }
            let init_ptx: unsafe extern "C" fn(*const i8) -> i32 = bridge.sym("t4_gpu_init_ptx")?;
            let ptx_cstr = CString::new(ptx_path.to_str()?).ok()?;
            if init_ptx(ptx_cstr.as_ptr()) != T4_OK {
                return None;
            }
            let cu_mem_alloc = cuda
                .sym("cuMemAlloc_v2")
                .or_else(|| cuda.sym("cuMemAlloc"))?;
            let cu_mem_free = cuda
                .sym("cuMemFree_v2")
                .or_else(|| cuda.sym("cuMemFree"))?;
            let cu_memcpy_htod = cuda
                .sym("cuMemcpyHtoD_v2")
                .or_else(|| cuda.sym("cuMemcpyHtoD"))?;
            let cu_memcpy_dtoh = cuda
                .sym("cuMemcpyDtoH_v2")
                .or_else(|| cuda.sym("cuMemcpyDtoH"))?;
            let cu_ctx_sync = cuda.sym("cuCtxSynchronize")?;

            let h = Self {
                ptx_cstr,
                cu_mem_alloc,
                cu_mem_free,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_ctx_sync,
                t4_gpu_plan_upload: bridge.sym("t4_gpu_plan_upload")?,
                t4_gpu_plan_destroy: bridge.sym("t4_gpu_plan_destroy")?,
                t4_gpu_execute_dev: bridge.sym("t4_gpu_execute_dev")?,
                t4_gpu_inc_upload: bridge.sym("t4_gpu_incidence_plan_upload")?,
                t4_gpu_inc_destroy: bridge.sym("t4_gpu_incidence_plan_destroy")?,
                t4_gpu_inc_exec: bridge.sym("t4_gpu_incidence_execute_dev")?,
                t4_gpu_inc_z: bridge.sym("t4_gpu_incidence_transform_z_dev")?,
            };
            // Leak handles intentionally for CLI lifetime so loaded symbols stay valid
            core::mem::forget(bridge);
            core::mem::forget(cuda);
            Some(h)
        }
    }

    unsafe fn alloc_and_copy<T>(&self, slice: &[T]) -> Result<u64, String> {
        let bytes = (slice.len().max(1)) * core::mem::size_of::<T>();
        let mut dptr = 0u64;
        let rc = (self.cu_mem_alloc)(&mut dptr, bytes);
        if rc != 0 {
            return Err(format!("cuMemAlloc({} B) failed: {}", bytes, rc));
        }
        if !slice.is_empty() {
            let rc2 = (self.cu_memcpy_htod)(
                dptr,
                slice.as_ptr() as *const u8,
                slice.len() * core::mem::size_of::<T>(),
            );
            if rc2 != 0 {
                (self.cu_mem_free)(dptr);
                return Err(format!("cuMemcpyHtoD failed: {}", rc2));
            }
        }
        Ok(dptr)
    }

    unsafe fn alloc_empty<T>(&self, len: usize) -> Result<u64, String> {
        let bytes = (len.max(1)) * core::mem::size_of::<T>();
        let mut dptr = 0u64;
        let rc = (self.cu_mem_alloc)(&mut dptr, bytes);
        if rc != 0 {
            return Err(format!("cuMemAlloc({} B) failed: {}", bytes, rc));
        }
        Ok(dptr)
    }

    unsafe fn copy_back<T>(&self, dptr: u64, dst: &mut [T]) -> Result<(), String> {
        let bytes = dst.len() * core::mem::size_of::<T>();
        let rc = (self.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut u8, dptr, bytes);
        if rc != 0 {
            return Err(format!("cuMemcpyDtoH failed: {}", rc));
        }
        Ok(())
    }
}

fn find_build_dir() -> PathBuf {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            if dir.join("t4_zero_mul_sm70.ptx").exists() {
                return dir.to_path_buf();
            }
        }
    }
    PathBuf::from("build")
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let include_15625 = args.iter().any(|a| a == "--include-15625");
    let mut safetensors_path: Option<PathBuf> = None;
    let mut reps = 5usize;
    let mut idx = 1usize;
    while idx < args.len() {
        if args[idx] == "--safetensors" && idx + 1 < args.len() {
            safetensors_path = Some(PathBuf::from(&args[idx + 1]));
            idx += 2;
        } else if args[idx] == "--reps" && idx + 1 < args.len() {
            reps = args[idx + 1].parse().unwrap_or(5);
            idx += 2;
        } else {
            idx += 1;
        }
    }

    let hw_threads = t4_default_threads();
    let avx2_ok = t4_cpu_has_avx2() != 0;
    let build_dir = find_build_dir();
    let gpu = GpuBenchHarness::try_load(&build_dir);

    println!("================================================================================");
    println!("  Pure-Rust + SM 7.0+ Zero-Spill CUDA PTX Matrix Engine I & Engine II CLI");
    println!(
        "  host_threads={} | runtime_cpuid_xcr0_avx2={} | gpu_ptx_available={}",
        hw_threads,
        avx2_ok,
        gpu.is_some()
    );
    println!("================================================================================");

    /* ---------------- 1. Engine I: Projective-Pruned F_5^d Incidence & 4-Term Hybrid ---------------- */
    println!("\n[1] Engine I — F_5^d Pruned Radix-5 Incidence (Z = R*B, 0 muls) + k-Tap / 4-Term Hybrid:");
    let mut rng = SplitMix64(0x2026_1215_E1E1_CAFE);
    let mut dims = vec![(4u32, 625usize, 8usize), (5u32, 128usize, 8usize)];
    if include_15625 {
        dims.push((6u32, 64usize, 8usize));
    }

    for (dim, p_cols, k_taps) in dims {
        unsafe {
            let mut src: *mut IncidenceSource = ptr::null_mut();
            assert_eq!(t4_incidence_source_create(dim, &mut src), T4_OK);
            let n = (*src).n as usize;
            let m_rows = n;

            let b_mat: Vec<i64> = (0..(n * p_cols))
                .map(|_| rng.next_i64_range(-64, 64))
                .collect();

            // Build sparse k-tap C + 4-term hybrid (u, v, C, E)
            let mut c_rptr = vec![0u32; m_rows + 1];
            let mut c_cidx = Vec::with_capacity(m_rows * k_taps);
            let mut c_vals = Vec::with_capacity(m_rows * k_taps);
            for i in 0..m_rows {
                c_rptr[i] = c_cidx.len() as u32;
                for t in 0..k_taps {
                    let col = ((i * 37 + t * 97 + 1) % (n - 1)) + 1;
                    c_cidx.push(col as u32);
                    c_vals.push(((t as i64) % 5) - 2 + if t == 0 { 5 } else { 0 });
                }
            }
            c_rptr[m_rows] = c_cidx.len() as u32;

            let u_vec: Vec<i64> = (0..m_rows)
                .map(|r| if r % 4 == 0 { ((r % 7) as i64) - 3 } else { 0 })
                .collect();
            let mut v_vec = vec![0i64; n];
            v_vec[0] = 7;
            v_vec[n / 2] = -3;
            let mut e_rptr = vec![0u32; m_rows + 1];
            let mut e_cidx = Vec::new();
            let mut e_vals = Vec::new();
            for i in 0..m_rows {
                e_rptr[i] = e_cidx.len() as u32;
                if i % 8 == 1 {
                    e_cidx.push(((i * 19) % n) as u32);
                    e_vals.push(9);
                }
            }
            e_rptr[m_rows] = e_cidx.len() as u32;

            let mut plan_ktap: *mut IncidenceHybridPlan = ptr::null_mut();
            let mut plan_hyb: *mut IncidenceHybridPlan = ptr::null_mut();
            assert_eq!(
                t4_incidence_ktap_plan_from_csr(
                    src,
                    m_rows as u32,
                    c_rptr.as_ptr(),
                    c_cidx.as_ptr(),
                    c_vals.as_ptr(),
                    1,
                    &mut plan_ktap,
                ),
                T4_OK
            );
            assert_eq!(
                t4_incidence_hybrid_plan_from_parts(
                    src,
                    m_rows as u32,
                    u_vec.as_ptr(),
                    v_vec.as_ptr(),
                    c_rptr.as_ptr(),
                    c_cidx.as_ptr(),
                    c_vals.as_ptr(),
                    1,
                    e_rptr.as_ptr(),
                    e_cidx.as_ptr(),
                    e_vals.as_ptr(),
                    &mut plan_hyb,
                ),
                T4_OK
            );

            let mut out_1t = vec![0i64; m_rows * p_cols];
            let mut out_mt = vec![0i64; m_rows * p_cols];
            let mut out_hyb = vec![0i64; m_rows * p_cols];
            let mut cnt = IncidenceCounters::default();

            let mut samples_1t = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                assert_eq!(
                    t4_incidence_execute_cpu(
                        plan_ktap,
                        p_cols as u32,
                        b_mat.as_ptr(),
                        out_1t.as_mut_ptr(),
                        1,
                        &mut cnt,
                    ),
                    T4_OK
                );
                samples_1t.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            let mut samples_mt = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                assert_eq!(
                    t4_incidence_execute_cpu(
                        plan_ktap,
                        p_cols as u32,
                        b_mat.as_ptr(),
                        out_mt.as_mut_ptr(),
                        hw_threads,
                        ptr::null_mut(),
                    ),
                    T4_OK
                );
                samples_mt.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            assert_eq!(out_1t, out_mt);

            assert_eq!(
                t4_incidence_execute_cpu(
                    plan_hyb,
                    p_cols as u32,
                    b_mat.as_ptr(),
                    out_hyb.as_mut_ptr(),
                    hw_threads,
                    ptr::null_mut(),
                ),
                T4_OK
            );

            // Spot-check 4 rows against explicit dense A * B
            for &check_i in &[0usize, 1, m_rows / 2, m_rows - 1] {
                for p in 0..p_cols.min(8) {
                    let mut s_ktap = 0i64;
                    let mut s_hyb = 0i64;
                    for j in 0..n {
                        let mut a_k = 0i64;
                        for idx in (c_rptr[check_i] as usize)..(c_rptr[check_i + 1] as usize) {
                            a_k += c_vals[idx]
                                * incidence_matrix_entry(&*src, c_cidx[idx], j as u32);
                        }
                        let mut a_h = a_k + u_vec[check_i] + v_vec[j];
                        for idx in (e_rptr[check_i] as usize)..(e_rptr[check_i + 1] as usize) {
                            if e_cidx[idx] as usize == j {
                                a_h += e_vals[idx];
                            }
                        }
                        s_ktap += a_k * b_mat[j * p_cols + p];
                        s_hyb += a_h * b_mat[j * p_cols + p];
                    }
                    assert_eq!(out_mt[check_i * p_cols + p], s_ktap);
                    assert_eq!(out_hyb[check_i * p_cols + p], s_hyb);
                }
            }

            let mut gpu_msg = String::from("n/a");
            if let Some(ref g) = gpu {
                let mut gplan_k: *mut u8 = ptr::null_mut();
                let mut gplan_h: *mut u8 = ptr::null_mut();
                assert_eq!(
                    (g.t4_gpu_inc_upload)(plan_ktap, g.ptx_cstr.as_ptr(), &mut gplan_k),
                    T4_OK
                );
                assert_eq!(
                    (g.t4_gpu_inc_upload)(plan_hyb, g.ptx_cstr.as_ptr(), &mut gplan_h),
                    T4_OK
                );
                let d_b = g.alloc_and_copy(&b_mat).unwrap();
                let d_out = g.alloc_empty::<i64>(m_rows * p_cols).unwrap();

                // Warmup + verify Z transform & both k-tap and 4-term hybrid on CUDA PTX!
                let d_z = g.alloc_empty::<i64>(n * p_cols).unwrap();
                assert_eq!(
                    (g.t4_gpu_inc_z)(src, g.ptx_cstr.as_ptr(), p_cols as u32, d_b, d_z, 1, 0),
                    T4_OK
                );
                let mut z_cpu = vec![0i64; n * p_cols];
                let mut z_gpu = vec![0i64; n * p_cols];
                assert_eq!(
                    t4_incidence_transform_z(
                        src,
                        p_cols as u32,
                        b_mat.as_ptr(),
                        z_cpu.as_mut_ptr(),
                        hw_threads,
                        ptr::null_mut(),
                    ),
                    T4_OK
                );
                (g.cu_ctx_sync)();
                g.copy_back(d_z, &mut z_gpu).unwrap();
                assert_eq!(z_cpu, z_gpu, "GPU PTX radix-5 Z mismatch at N={}", n);
                (g.cu_mem_free)(d_z);

                assert_eq!(
                    (g.t4_gpu_inc_exec)(gplan_h, p_cols as u32, d_b, d_out, 1, 0),
                    T4_OK
                );
                (g.cu_ctx_sync)();
                let mut out_hyb_gpu = vec![0i64; m_rows * p_cols];
                g.copy_back(d_out, &mut out_hyb_gpu).unwrap();
                assert_eq!(out_hyb, out_hyb_gpu, "GPU PTX 4-term hybrid mismatch at N={}", n);

                assert_eq!(
                    (g.t4_gpu_inc_exec)(gplan_k, p_cols as u32, d_b, d_out, 1, 0),
                    T4_OK
                );
                (g.cu_ctx_sync)();
                let mut samples_gpu = Vec::with_capacity(reps);
                for _ in 0..reps {
                    let t0 = Instant::now();
                    assert_eq!(
                        (g.t4_gpu_inc_exec)(gplan_k, p_cols as u32, d_b, d_out, 0, 0),
                        T4_OK
                    );
                    (g.cu_ctx_sync)();
                    samples_gpu.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let mut out_k_gpu = vec![0i64; m_rows * p_cols];
                g.copy_back(d_out, &mut out_k_gpu).unwrap();
                assert_eq!(out_mt, out_k_gpu, "GPU PTX k-tap mismatch at N={}", n);

                (g.cu_mem_free)(d_out);
                (g.cu_mem_free)(d_b);
                (g.t4_gpu_inc_destroy)(gplan_h);
                (g.t4_gpu_inc_destroy)(gplan_k);
                gpu_msg = format!("{:.3} ms (0 diff)", median_ms(&mut samples_gpu));
            }

            let dense_ops = (2u64 * (m_rows as u64) * (n as u64) - (m_rows as u64)) * (p_cols as u64);
            println!(
                "  d={} (N={:5} x P={:4}, k={}): ops_ratio={:6.2}x | Rust-1T={:7.3} ms | Rust-{}T={:7.3} ms | GPU-PTX={}",
                dim,
                n,
                p_cols,
                k_taps,
                (dense_ops as f64) / (cnt.total_scalar_ops as f64),
                median_ms(&mut samples_1t),
                hw_threads,
                median_ms(&mut samples_mt),
                gpu_msg
            );

            t4_incidence_plan_destroy(plan_hyb);
            t4_incidence_plan_destroy(plan_ktap);
            t4_incidence_source_destroy(src);
        }
    }

    /* ---------------- 2. Engine II (Integer): Compact v3 K64 Zero-Multiplier CSD-Horner-T5 ---------------- */
    println!("\n[2] Engine II (Integer) — Compact v3 K64 Zero-Multiplier CSD-Horner-T5:");
    for &(m_rows, n_inner, p_cols, num_banks) in &[
        (125usize, 125usize, 125usize, 1usize),
        (625usize, 625usize, 625usize, 1usize),
        (3125usize, 3125usize, 8usize, 3usize),
    ] {
        unsafe {
            let mut a_banks: Vec<Vec<i64>> = Vec::with_capacity(num_banks);
            for _ in 0..num_banks {
                a_banks.push(
                    (0..(m_rows * n_inner))
                        .map(|_| rng.next_i64_range(-127, 127))
                        .collect(),
                );
            }
            let b_mat: Vec<i64> = (0..(n_inner * p_cols))
                .map(|_| rng.next_i64_range(-500, 500))
                .collect();
            let bank_rows: Vec<u32> = vec![m_rows as u32; num_banks];
            let a_ptrs: Vec<*const i64> = a_banks.iter().map(|v| v.as_ptr()).collect();

            let mut plan: *mut CsdHornerT5RustPlan = ptr::null_mut();
            assert_eq!(
                t4_t5_plan_create(
                    num_banks as u32,
                    bank_rows.as_ptr(),
                    n_inner as u32,
                    a_ptrs.as_ptr(),
                    1,
                    &mut plan,
                ),
                T4_OK
            );
            let mut pinfo = T5PlanInfo::default();
            assert_eq!(t4_t5_plan_info(plan, &mut pinfo), T4_OK);

            let mut out_banks: Vec<Vec<i64>> =
                (0..num_banks).map(|_| vec![0i64; m_rows * p_cols]).collect();
            let out_ptrs: Vec<*mut i64> = out_banks.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let mut cnt = T5Counters::default();
            let mut einfo = T5ExecInfo::default();

            let mut s_1t = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                assert_eq!(
                    t4_t5_execute_cpu(
                        plan,
                        p_cols as u32,
                        b_mat.as_ptr(),
                        out_ptrs.as_ptr(),
                        0,
                        1,
                        &mut cnt,
                        &mut einfo,
                    ),
                    T4_OK
                );
                s_1t.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            assert_eq!(cnt.general_multiplications, 0);

            let mut s_mt = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                assert_eq!(
                    t4_t5_execute_cpu(
                        plan,
                        p_cols as u32,
                        b_mat.as_ptr(),
                        out_ptrs.as_ptr(),
                        0,
                        hw_threads,
                        ptr::null_mut(),
                        &mut einfo,
                    ),
                    T4_OK
                );
                s_mt.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            // Spot-check bank 0 & last bank against exact dense dot products
            for &b_chk in &[0usize, num_banks - 1] {
                for &r_chk in &[0usize, m_rows / 2, m_rows - 1] {
                    for j in 0..p_cols.min(8) {
                        let mut s = 0i64;
                        for k in 0..n_inner {
                            s += a_banks[b_chk][r_chk * n_inner + k] * b_mat[k * p_cols + j];
                        }
                        assert_eq!(out_banks[b_chk][r_chk * p_cols + j], s);
                    }
                }
            }

            println!(
                "  banks={} ({}x{} * {}x{}): subpanels={} tbl={}b/acc={}b | gen_muls={} | Rust-1T={:7.3} ms | Rust-{}T={:7.3} ms (0 diff)",
                num_banks,
                m_rows,
                n_inner,
                n_inner,
                p_cols,
                pinfo.num_subpanels,
                einfo.table_element_bits,
                einfo.accumulator_bits,
                cnt.general_multiplications,
                median_ms(&mut s_1t),
                hw_threads,
                median_ms(&mut s_mt)
            );
            t4_t5_plan_destroy(plan);
        }
    }

    /* ---------------- 3. Engine II (BF16): Single-Rounded Affine [W|b]*[x;1], Exact i576, & K=2048 Single-Subpanel ---------------- */
    println!("\n[3] Engine II (BF16) — Single-Rounded Affine [W|b]*[x;1], Exact i576, & K=2048 Single-Subpanel:");
    unsafe {
        // 3a. Single-rounded affine witness [1, 2^-8] @ [1, 1] + 2^-8 == 0x3F81
        let w_aff = [0x3F80u16, 0x3B80u16];
        let b_aff = [0x3B80u16];
        let x_aff = [0x3F80u16, 0x3F80u16];
        let rows1 = [1u32];
        let wp = [w_aff.as_ptr()];
        let bp = [b_aff.as_ptr()];
        let mut plan_aff: *mut T4Plan = ptr::null_mut();
        assert_eq!(
            t4_plan_create_affine(1, rows1.as_ptr(), 2, wp.as_ptr(), bp.as_ptr(), 1, &mut plan_aff),
            T4_OK
        );
        let mut out_scalar = [0u16; 1];
        let mut out_avx2 = [0u16; 1];
        let p_sc = [out_scalar.as_mut_ptr()];
        let p_av = [out_avx2.as_mut_ptr()];
        assert_eq!(
            t4_execute_cpu_ex(plan_aff, 1, x_aff.as_ptr(), p_sc.as_ptr(), ptr::null(), 1, 1, ptr::null_mut()),
            T4_OK
        );
        assert_eq!(
            t4_execute_cpu_ex(plan_aff, 1, x_aff.as_ptr(), p_av.as_ptr(), ptr::null(), 1, 0, ptr::null_mut()),
            T4_OK
        );
        assert_eq!(out_scalar[0], 0x3F81);
        assert_eq!(out_avx2[0], 0x3F81);

        let mut gpu_aff_hex = String::from("n/a");
        if let Some(ref g) = gpu {
            let mut gp_aff: *mut u8 = ptr::null_mut();
            assert_eq!(
                (g.t4_gpu_plan_upload)(plan_aff, g.ptx_cstr.as_ptr(), &mut gp_aff),
                T4_OK
            );
            let d_x = g.alloc_and_copy(&x_aff).unwrap();
            let d_o = g.alloc_empty::<u16>(1).unwrap();
            let d_outs = [d_o];
            assert_eq!(
                (g.t4_gpu_execute_dev)(gp_aff, 1, d_x, d_outs.as_ptr(), ptr::null(), 0),
                T4_OK
            );
            (g.cu_ctx_sync)();
            let mut out_gpu = [0u16; 1];
            g.copy_back(d_o, &mut out_gpu).unwrap();
            assert_eq!(out_gpu[0], 0x3F81, "GPU PTX single-rounded affine must equal 0x3F81");
            gpu_aff_hex = format!("0x{:04x}", out_gpu[0]);
            (g.cu_mem_free)(d_o);
            (g.cu_mem_free)(d_x);
            (g.t4_gpu_plan_destroy)(gp_aff);
        }
        t4_plan_destroy(plan_aff);

        // 3b. Unrounded infinite-precision 9-limb i576 residual cancellation
        let w_pos = [0x7BC0u16]; // +1.5 * 2^120
        let w_neg = [0xFBC0u16]; // -1.5 * 2^120
        let b_sub = [0x0001u16]; // +2^-133
        let wp_pos = [w_pos.as_ptr()];
        let wp_neg = [w_neg.as_ptr()];
        let bp_sub = [b_sub.as_ptr()];
        let mut pl_pos: *mut T4Plan = ptr::null_mut();
        let mut pl_neg: *mut T4Plan = ptr::null_mut();
        assert_eq!(
            t4_plan_create_affine(1, rows1.as_ptr(), 1, wp_pos.as_ptr(), bp_sub.as_ptr(), 1, &mut pl_pos),
            T4_OK
        );
        assert_eq!(
            t4_plan_create_affine(1, rows1.as_ptr(), 1, wp_neg.as_ptr(), bp_sub.as_ptr(), 1, &mut pl_neg),
            T4_OK
        );
        let x1 = [0x3F80u16];
        let mut acc_i576 = [0u64; T4_OUT_LIMBS];
        let acc_ptrs = [acc_i576.as_mut_ptr()];
        assert_eq!(
            t4_execute_exact_i576(pl_pos, 1, x1.as_ptr(), acc_ptrs.as_ptr(), 0, 1, ptr::null_mut()),
            T4_OK
        );
        assert_eq!(
            t4_execute_exact_i576(pl_neg, 1, x1.as_ptr(), acc_ptrs.as_ptr(), 1, 1, ptr::null_mut()),
            T4_OK
        );
        let mut proj_sub = [0u16; 1];
        assert_eq!(t4_project_i576_to_bf16(acc_i576.as_ptr(), proj_sub.as_mut_ptr(), 1), T4_OK);
        assert_eq!(proj_sub[0], 0x0002u16);
        t4_plan_destroy(pl_neg);
        t4_plan_destroy(pl_pos);

        println!(
            "  Affine witness [1, 2^-8]@[1,1]+2^-8: scalar=0x{:04x}, avx2=0x{:04x}, gpu_ptx={} | i576 +/-1.5*2^120 + 2*2^-133 -> 0x{:04x}",
            out_scalar[0], out_avx2[0], gpu_aff_hex, proj_sub[0]
        );

        // 3c. K=2,048 (Qwen2.5-3B Gate/Up shape: 2 x [11,008 x 2,048], D=16) single-subpanel verification
        let (w_gate, w_up, label) = if let Some(ref sf_path) = safetensors_path {
            let (_, wg) = extract_safetensor_bf16(sf_path, "model.layers.0.mlp.gate_proj.weight")
                .expect("extract gate_proj");
            let (_, wu) = extract_safetensor_bf16(sf_path, "model.layers.0.mlp.up_proj.weight")
                .expect("extract up_proj");
            (wg, wu, "safetensors_layer0_gate_up")
        } else {
            let m_half = 11_008usize;
            let k_in = 2_048usize;
            let wg: Vec<u16> = (0..(m_half * k_in)).map(|_| rng.next_normal_bf16()).collect();
            let wu: Vec<u16> = (0..(m_half * k_in)).map(|_| rng.next_normal_bf16()).collect();
            (wg, wu, "synthetic_3b_gate_up_22016x2048")
        };
        let k_in = 2_048u32;
        let m_half = (w_gate.len() / (k_in as usize)) as u32;
        let brows = [m_half, m_half];
        let bptrs = [w_gate.as_ptr(), w_up.as_ptr()];
        let mut plan_3b: *mut T4Plan = ptr::null_mut();
        assert_eq!(
            t4_plan_create(2, brows.as_ptr(), k_in, bptrs.as_ptr(), hw_threads, &mut plan_3b),
            T4_OK
        );
        let mut info3b = core::mem::zeroed::<T4PlanInfo>();
        assert_eq!(t4_plan_get_info(plan_3b, &mut info3b), T4_OK);
        assert_eq!(info3b.slots_is_u16, 1);

        let nd = 16u32;
        let x_batch: Vec<u16> = (0..(nd * k_in)).map(|_| rng.next_normal_bf16()).collect();
        let mut out_g = vec![0u16; (nd * m_half) as usize];
        let mut out_u = vec![0u16; (nd * m_half) as usize];
        let out_ptrs = [out_g.as_mut_ptr(), out_u.as_mut_ptr()];
        let mut cnt_3b = T4Counters::default();

        // Warmup + measure CPU multi-core
        assert_eq!(
            t4_execute_cpu(plan_3b, nd, x_batch.as_ptr(), out_ptrs.as_ptr(), hw_threads, &mut cnt_3b),
            T4_OK
        );
        assert_eq!(cnt_3b.general_multiplications, 0);
        let mut s_cpu = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            assert_eq!(
                t4_execute_cpu(plan_3b, nd, x_batch.as_ptr(), out_ptrs.as_ptr(), hw_threads, ptr::null_mut()),
                T4_OK
            );
            s_cpu.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        // Spot-check against independent 2^-266 oracle
        for &r_chk in &[0usize, (m_half as usize) / 2, (m_half as usize) - 1] {
            let xd = &x_batch[0..(k_in as usize)];
            let wg_r = &w_gate[r_chk * (k_in as usize)..(r_chk + 1) * (k_in as usize)];
            let wu_r = &w_up[r_chk * (k_in as usize)..(r_chk + 1) * (k_in as usize)];
            assert_eq!(out_g[r_chk], oracle_bf16_dot_affine(wg_r, xd, None));
            assert_eq!(out_u[r_chk], oracle_bf16_dot_affine(wu_r, xd, None));
        }

        let mut gpu_3b_msg = String::from("n/a");
        if let Some(ref g) = gpu {
            let mut gp_3b: *mut u8 = ptr::null_mut();
            assert_eq!(
                (g.t4_gpu_plan_upload)(plan_3b, g.ptx_cstr.as_ptr(), &mut gp_3b),
                T4_OK
            );
            let d_x = g.alloc_and_copy(&x_batch).unwrap();
            let d_og = g.alloc_empty::<u16>((nd * m_half) as usize).unwrap();
            let d_ou = g.alloc_empty::<u16>((nd * m_half) as usize).unwrap();
            let d_outs = [d_og, d_ou];
            assert_eq!(
                (g.t4_gpu_execute_dev)(gp_3b, nd, d_x, d_outs.as_ptr(), ptr::null(), 0),
                T4_OK
            );
            (g.cu_ctx_sync)();
            let mut s_gpu = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                assert_eq!(
                    (g.t4_gpu_execute_dev)(gp_3b, nd, d_x, d_outs.as_ptr(), ptr::null(), 0),
                    T4_OK
                );
                (g.cu_ctx_sync)();
                s_gpu.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let mut og_gpu = vec![0u16; (nd * m_half) as usize];
            let mut ou_gpu = vec![0u16; (nd * m_half) as usize];
            g.copy_back(d_og, &mut og_gpu).unwrap();
            g.copy_back(d_ou, &mut ou_gpu).unwrap();
            assert_eq!(out_g, og_gpu, "GPU PTX vs CPU 0-ULP mismatch on Gate bank");
            assert_eq!(out_u, ou_gpu, "GPU PTX vs CPU 0-ULP mismatch on Up bank");
            gpu_3b_msg = format!("{:.3} ms (0 ULP diff)", median_ms(&mut s_gpu));
            (g.cu_mem_free)(d_ou);
            (g.cu_mem_free)(d_og);
            (g.cu_mem_free)(d_x);
            (g.t4_gpu_plan_destroy)(gp_3b);
        }

        println!(
            "  {} (2x{}x{}, D={}): u16_slots=1 | gen_muls=0 | Rust-{}T={:7.3} ms | GPU-PTX={}",
            label,
            m_half,
            k_in,
            nd,
            hw_threads,
            median_ms(&mut s_cpu),
            gpu_3b_msg
        );
        t4_plan_destroy(plan_3b);
    }

    println!("\nALL PURE-RUST & SM 7.0+ PTX EXACTNESS CHECKS PASSED.");
}
