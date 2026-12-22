//! Panic-Safe C99 / C++ / C# / Python / Go FFI ABI (`nanojsllm.dll` / `libnanojsllm.so` / `libnanojsllm.a`).
//! Every entrypoint wraps execution in `std::panic::catch_unwind`, records thread-local errors
//! retrievable via `nano_last_error()`, and never unwinds across the C ABI boundary.

use crate::gguf_preflight;
use crate::native_llm::{NativeModel, NativeSession};
use crate::native_spec::{KvQuant, SampleParams};
use crate::openai_api::{json_escape, preflight_to_json};
use crate::simd;
use crate::supervisor;

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

static EMPTY_CSTR: &[u8] = b"\0";

thread_local! {
    static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: &str) {
    let clean = msg.replace('\0', " ");
    let _ = LAST_ERR.try_with(|cell| {
        *cell.borrow_mut() = CString::new(clean).unwrap_or_else(|_| CString::new("error").unwrap());
    });
}

fn clear_last_error() {
    set_last_error("");
}

#[inline]
fn finite_f64(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn into_c_string(s: String) -> *mut c_char {
    let clean = s.replace('\0', " ");
    CString::new(clean)
        .map(|cs| cs.into_raw())
        .unwrap_or(ptr::null_mut())
}

unsafe fn from_c_str(ptr: *const c_char) -> Result<String, String> {
    if ptr.is_null() {
        return Err("null string pointer".to_string());
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(|s| s.to_string())
        .map_err(|e| format!("invalid UTF-8: {}", e))
}

pub struct NanoModelHandle {
    model: Arc<NativeModel>,
}

pub struct NanoSessionHandle {
    model: Arc<NativeModel>,
    session: Mutex<NativeSession>,
    abort_flag: AtomicBool,
}

/// Streaming token callback: return non-zero to continue generation, `0` to abort immediately.
pub type NanoTokenCallback =
    Option<unsafe extern "C" fn(utf8_ptr: *const c_char, byte_len: usize, user_data: *mut c_void) -> i32>;

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

#[no_mangle]
pub extern "C" fn nano_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn nano_last_error() -> *const c_char {
    LAST_ERR
        .try_with(|cell| cell.borrow().as_ptr())
        .unwrap_or(EMPTY_CSTR.as_ptr() as *const c_char)
}

#[no_mangle]
pub unsafe extern "C" fn nano_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        let _ = CString::from_raw(ptr);
    }
}

#[no_mangle]
pub extern "C" fn nano_cpu_info_json() -> *mut c_char {
    let res = catch_unwind(|| {
        clear_last_error();
        let c = simd::detect_cpu();
        let (tot_mb, avail_mb) = supervisor::system_ram_mb();
        format!(
            "{{\"arch\":{},\"isa\":{},\"threads\":{},\"avx2_fma\":{},\"f16c\":{},\"avx512_vnni\":{},\"neon_dotprod\":{},\"ram_total_mb\":{},\"ram_avail_mb\":{},\"rss_mb\":{:.1}}}",
            json_escape(c.arch),
            json_escape(c.isa),
            c.threads,
            c.avx2_fma,
            c.f16c,
            c.avx512_vnni,
            c.neon_dotprod,
            tot_mb,
            avail_mb,
            finite_f64(supervisor::process_rss_mb())
        )
    });
    match res {
        Ok(s) => into_c_string(s),
        Err(_) => {
            set_last_error("panic in nano_cpu_info_json");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn nano_preflight_json(model_path: *const c_char) -> *mut c_char {
    let res = catch_unwind(|| {
        clear_last_error();
        let p = from_c_str(model_path)?;
        let rep = gguf_preflight::inspect_model(Path::new(&p));
        Ok::<String, String>(preflight_to_json(&rep))
    });
    match res {
        Ok(Ok(s)) => into_c_string(s),
        Ok(Err(e)) => {
            set_last_error(&e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in nano_preflight_json");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn nano_model_open(model_path: *const c_char) -> *mut NanoModelHandle {
    let res = catch_unwind(|| {
        clear_last_error();
        let p = from_c_str(model_path)?;
        let m = NativeModel::load_gguf(Path::new(&p))?;
        Ok::<NanoModelHandle, String>(NanoModelHandle { model: Arc::new(m) })
    });
    match res {
        Ok(Ok(handle)) => Box::into_raw(Box::new(handle)),
        Ok(Err(e)) => {
            set_last_error(&e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in nano_model_open");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn nano_model_enable_cuda(
    model: *const NanoModelHandle,
    reserve_mb: u32,
) -> *mut c_char {
    let res = catch_unwind(|| {
        clear_last_error();
        if model.is_null() {
            return Err("null model handle".to_string());
        }
        let m = &(*model).model;
        let msg = m.enable_cuda(reserve_mb as usize)?;
        Ok::<String, String>(format!("{{\"ok\":true,\"detail\":{}}}", json_escape(&msg)))
    });
    match res {
        Ok(Ok(s)) => into_c_string(s),
        Ok(Err(e)) => {
            set_last_error(&e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in nano_model_enable_cuda");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn nano_model_info_json(model: *const NanoModelHandle) -> *mut c_char {
    let res = catch_unwind(|| {
        clear_last_error();
        if model.is_null() {
            return Err("null model handle".to_string());
        }
        let m = &(*model).model;
        Ok(format!(
            "{{\"name\":{},\"arch\":{},\"is_moe\":{},\"layers\":{},\"dim\":{},\"ff\":{},\"heads\":{},\"kv_heads\":{},\"vocab\":{},\"ctx\":{}}}",
            json_escape(&m.name),
            json_escape(&m.arch),
            m.is_moe,
            m.layers,
            m.dim,
            m.ff,
            m.heads,
            m.kv_heads,
            m.vocab,
            m.ctx
        ))
    });
    match res {
        Ok(Ok(s)) => into_c_string(s),
        Ok(Err(e)) => {
            set_last_error(&e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in nano_model_info_json");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn nano_model_free(model: *mut NanoModelHandle) {
    if !model.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(model));
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn nano_session_new(
    model: *const NanoModelHandle,
    kv_quant: *const c_char,
) -> *mut NanoSessionHandle {
    let res = catch_unwind(|| {
        clear_last_error();
        if model.is_null() {
            return Err("null model handle".to_string());
        }
        let kv_str = if kv_quant.is_null() {
            "f32".to_string()
        } else {
            from_c_str(kv_quant)?
        };
        let m = Arc::clone(&(*model).model);
        let session = NativeSession::new(&m, KvQuant::parse(&kv_str));
        Ok(NanoSessionHandle {
            model: m,
            session: Mutex::new(session),
            abort_flag: AtomicBool::new(false),
        })
    });
    match res {
        Ok(Ok(h)) => Box::into_raw(Box::new(h)),
        Ok(Err(e)) => {
            set_last_error(&e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in nano_session_new");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn nano_session_reset(session: *mut NanoSessionHandle) {
    if !session.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let sh = &*session;
            if let Ok(mut guard) = sh.session.try_lock() {
                guard.reset();
            } else {
                set_last_error("session is busy");
            }
        }));
    }
}

/// Attach a GGUF v2/v3 or PEFT Safetensors LoRA/DoRA adapter to `session` without mutating base weights.
/// Returns total attached adapter count (`>= 1`) on success, or `-1` on error (inspect `nano_last_error()`).
#[no_mangle]
pub unsafe extern "C" fn nano_session_attach_lora(
    session: *mut NanoSessionHandle,
    path_utf8: *const c_char,
    scale: f32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if session.is_null() {
            return Err("null session handle".to_string());
        }
        if !scale.is_finite() {
            return Err("invalid non-finite lora scale".to_string());
        }
        let path_s = from_c_str(path_utf8)?;
        let adapter = Arc::new(crate::native_lora::LoraAdapter::load_from_file(Path::new(&path_s))?);
        let sh = &*session;
        let _ = sh.model.validate_lora(&adapter)?;
        let mut guard = sh
            .session
            .try_lock()
            .map_err(|_| "session is busy (generation in progress)".to_string())?;
        guard.attach_lora(adapter, scale);
        Ok(guard.loras.len() as i32)
    }));
    match res {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in nano_session_attach_lora");
            -1
        }
    }
}

/// Update the scale of an attached runtime LoRA adapter by name. Returns `1` if updated, `0` if not found, `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn nano_session_set_lora_scale(
    session: *mut NanoSessionHandle,
    name_utf8: *const c_char,
    scale: f32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if session.is_null() {
            return Err("null session handle".to_string());
        }
        if !scale.is_finite() {
            return Err("invalid non-finite lora scale".to_string());
        }
        let name = from_c_str(name_utf8)?;
        let sh = &*session;
        let mut guard = sh
            .session
            .try_lock()
            .map_err(|_| "session is busy (generation in progress)".to_string())?;
        Ok(if guard.set_lora_scale(&name, scale) { 1 } else { 0 })
    }));
    match res {
        Ok(Ok(rc)) => rc,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in nano_session_set_lora_scale");
            -1
        }
    }
}

/// Detach a single runtime LoRA adapter by name. Returns `1` if removed, `0` if not found, `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn nano_session_detach_lora(
    session: *mut NanoSessionHandle,
    name_utf8: *const c_char,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if session.is_null() {
            return Err("null session handle".to_string());
        }
        let name = from_c_str(name_utf8)?;
        let sh = &*session;
        let mut guard = sh
            .session
            .try_lock()
            .map_err(|_| "session is busy (generation in progress)".to_string())?;
        Ok(if guard.detach_lora(&name) { 1 } else { 0 })
    }));
    match res {
        Ok(Ok(rc)) => rc,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in nano_session_detach_lora");
            -1
        }
    }
}

/// Return a JSON array describing all attached runtime LoRA adapters (`nano_free_string` to release).
#[no_mangle]
pub unsafe extern "C" fn nano_session_list_loras_json(
    session: *const NanoSessionHandle,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if session.is_null() {
            return Err("null session handle".to_string());
        }
        let sh = &*session;
        let guard = sh
            .session
            .try_lock()
            .map_err(|_| "session is busy (generation in progress)".to_string())?;
        let items: Vec<String> = guard
            .list_loras()
            .into_iter()
            .map(|(name, rank, alpha, scale, rslora, dora, modules)| {
                format!(
                    "{{\"name\":{},\"rank\":{},\"alpha\":{},\"scale\":{},\"rslora\":{},\"dora\":{},\"modules\":{}}}",
                    json_escape(&name),
                    rank,
                    finite_f64(alpha as f64),
                    finite_f64(scale as f64),
                    rslora,
                    dora,
                    modules
                )
            })
            .collect();
        Ok(format!("[{}]", items.join(",")))
    }));
    match res {
        Ok(Ok(s)) => into_c_string(s),
        Ok(Err(e)) => {
            set_last_error(&e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in nano_session_list_loras_json");
            ptr::null_mut()
        }
    }
}

/// Remove all runtime LoRA adapters attached to `session` and clear its KV cache.
#[no_mangle]
pub unsafe extern "C" fn nano_session_clear_loras(session: *mut NanoSessionHandle) {
    if !session.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let sh = &*session;
            if let Ok(mut guard) = sh.session.try_lock() {
                guard.clear_loras();
            } else {
                set_last_error("session is busy");
            }
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn nano_session_abort(session: *const NanoSessionHandle) {
    if !session.is_null() {
        (*session).abort_flag.store(true, Ordering::SeqCst);
    }
}

#[no_mangle]
pub unsafe extern "C" fn nano_session_free(session: *mut NanoSessionHandle) {
    if !session.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(session));
        }));
    }
}

/// Generate a chat reply from `prompt_utf8` with optional real-time token streaming callback `cb`.
/// Returns generated token count (`>= 0`) on success, or `-1` on error (inspect `nano_last_error()`).
/// If `out_result_json` is non-null, writes a heap-allocated JSON string (`nano_free_string` to release).
#[no_mangle]
pub unsafe extern "C" fn nano_session_generate(
    session: *mut NanoSessionHandle,
    prompt_utf8: *const c_char,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    repeat_penalty: f32,
    seed: u64,
    cb: NanoTokenCallback,
    user_data: *mut c_void,
    out_result_json: *mut *mut c_char,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if !out_result_json.is_null() {
            *out_result_json = ptr::null_mut();
        }
        if session.is_null() {
            return Err("null session handle".to_string());
        }
        let prompt = from_c_str(prompt_utf8)?;
        let sh = &*session;
        let mut sess = sh.session.lock().unwrap_or_else(|e| e.into_inner());
        sh.abort_flag.store(false, Ordering::SeqCst);
        let ids = sh.model.format_prompt(&prompt);
        let sample = SampleParams {
            temperature: if temperature.is_finite() { temperature.max(0.0) } else { 0.0 },
            top_k: top_k as usize,
            top_p: if top_p.is_finite() && top_p > 0.0 { top_p.min(1.0) } else { 0.95 },
            min_p: if min_p.is_finite() { min_p.clamp(0.0, 0.99) } else { 0.0 },
            repeat_penalty: if repeat_penalty.is_finite() && repeat_penalty > 0.0 {
                repeat_penalty.clamp(0.5, 2.5)
            } else {
                1.0
            },
            repeat_last_n: 64,
            seed,
            stop_strings: Vec::new(),
        };
        let (text, _logits, st) = sh.model.generate_with_session(
            &mut *sess,
            &ids,
            (max_tokens as usize).clamp(1, 192_000),
            &sample,
            |piece| {
                if sh.abort_flag.load(Ordering::SeqCst) {
                    return false;
                }
                if let Some(f) = cb {
                    let keep = f(piece.as_ptr() as *const c_char, piece.len(), user_data);
                    if keep == 0 {
                        sh.abort_flag.store(true, Ordering::SeqCst);
                        return false;
                    }
                }
                true
            },
        );
        if !out_result_json.is_null() {
            let j = format!(
                "{{\"text\":{},\"tokens\":{},\"cached_prefix\":{},\"prefill_ms\":{:.1},\"decode_ms\":{:.1},\"tok_per_sec\":{:.2},\"ctx_used\":{},\"ctx_max\":{},\"kv_quant\":{},\"rss_mb\":{:.1}}}",
                json_escape(&text),
                st.gen_tokens,
                st.cached_prefix_tokens,
                finite_f64(st.prefill_ms),
                finite_f64(st.decode_ms),
                finite_f64(st.tok_per_sec),
                st.ctx_used,
                st.ctx_max,
                json_escape(st.kv_quant),
                finite_f64(supervisor::process_rss_mb())
            );
            *out_result_json = into_c_string(j);
        }
        Ok::<i32, String>(st.gen_tokens as i32)
    }));
    match res {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in nano_session_generate");
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_api_null_safety_and_out_json_zeroing() {
        unsafe {
            let mut out_ptr = 0x1234usize as *mut c_char;
            let rc = nano_session_generate(
                ptr::null_mut(),
                b"hello\0".as_ptr() as *const c_char,
                16,
                0.0,
                0.95,
                40,
                0.0,
                1.0,
                42,
                None,
                ptr::null_mut(),
                &mut out_ptr,
            );
            assert_eq!(rc, -1);
            assert!(out_ptr.is_null(), "out_result_json must be zeroed on error");
            let err = CStr::from_ptr(nano_last_error()).to_str().unwrap();
            assert!(err.contains("null session"));
        }
    }
}
