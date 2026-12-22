//! NanoJSLLM Embeddable Pure-Rust SDK (`rlib` + `cdylib` + `staticlib`, zero external crates).
//!
//! Embed directly into any Rust application in 5 lines:
//! ```no_run
//! use nanojsllm::{KvQuant, NanoRuntime, SampleParams};
//! let rt = NanoRuntime::open("model/js-nano.q4_0.gguf").unwrap();
//! let mut sess = rt.new_session(KvQuant::K8V4);
//! let res = sess.chat_prompt("Hello!", 64, &SampleParams::default(), |_| true);
//! println!("{} ({:.1} tok/s)", res.text, res.stats.tok_per_sec);
//! ```

pub mod c_api;
pub mod cuda_gpu;
pub(crate) mod deepseek41;
pub mod gguf_preflight;
pub mod gpu_backend;
pub mod gpu_probe;
pub mod grammar;
pub(crate) mod inkling2;
pub(crate) mod iq_grids;
pub mod mcp;
pub mod metal_gpu;
pub mod native_draft;
pub mod native_hybrid;
pub mod native_llm;
pub mod native_lora;
pub mod native_spec;
pub mod native_train;
pub mod native_vision;
pub(crate) mod nemochonk;
pub mod nvme;
pub mod openai_api;
pub mod sha256;
pub mod simd;
pub mod simd_q8;
pub mod ssd_cache;
pub mod supervisor;
pub mod uefi_builder;
pub mod vulkan_gpu;

pub use gguf_preflight::{inspect_model, PreflightReport};
pub use grammar::{CompiledSchema, JsonGrammarState};
pub use native_llm::{NativeModel, NativeSession, NativeStats, PocConfig, TokenConstraint};
pub use native_lora::{LoraAdapter, LoraProj};
pub use native_spec::{KvQuant, SampleParams};
pub use openai_api::{
    run_embed_stdio, run_embed_stdio_with_gpu, spawn_openai_server, RunningOpenAiServer,
    ServeConfig, SessionPool,
};
pub use simd::CpuCaps;

use std::path::Path;
use std::sync::Arc;

/// High-level ergonomic handle for embedding NanoJSLLM inside Rust applications.
#[derive(Clone)]
pub struct NanoRuntime {
    model: Arc<NativeModel>,
}

pub struct GenerateOutput {
    pub text: String,
    pub stats: NativeStats,
}

pub struct EmbeddedSession {
    model: Arc<NativeModel>,
    inner: NativeSession,
}

impl NanoRuntime {
    /// Run a <3 ms zero-copy streaming GGUF/PHOTON preflight & 3-tier hardware planner.
    pub fn preflight(path: impl AsRef<Path>) -> PreflightReport {
        inspect_model(path.as_ref())
    }

    /// Open a GGUF/PHOTON v1 model via zero-copy OS mmap (16 dtypes, Dense & Sparse MoE, AVX2/AVX-512 VNNI/NEON/CUDA).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let model = Arc::new(NativeModel::load_gguf(path.as_ref())?);
        Ok(Self { model })
    }

    pub fn model(&self) -> &NativeModel {
        &self.model
    }

    /// Enable zero-crate native NVIDIA CUDA PTX GPU offload with VRAM-budgeted priority pinning.
    pub fn enable_cuda(&self, reserve_mb: usize) -> Result<String, String> {
        self.model.enable_cuda(reserve_mb)
    }

    /// Returns `(gpu_name, pinned_mb, budget_mb)` if CUDA GPU offload is active.
    pub fn cuda_status(&self) -> Option<(String, usize, usize)> {
        self.model.cuda_status()
    }

    /// Load & validate a GGUF/PEFT Safetensors LoRA/DoRA adapter from file.
    pub fn load_lora(&self, path: impl AsRef<Path>) -> Result<Arc<LoraAdapter>, String> {
        let ad = LoraAdapter::load_from_file(path.as_ref())?;
        let _ = self.model.validate_lora(&ad)?;
        Ok(Arc::new(ad))
    }

    /// Spawn a new persistent multi-turn inference session sharing the immutable mmap weights.
    pub fn new_session(&self, kv_quant: KvQuant) -> EmbeddedSession {
        let inner = NativeSession::new(&self.model, kv_quant);
        EmbeddedSession {
            model: Arc::clone(&self.model),
            inner,
        }
    }
}

impl EmbeddedSession {
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// Attach a runtime LoRA/DoRA adapter (GGUF v2/v3 or PEFT Safetensors) without mutating base weights.
    pub fn attach_lora(&mut self, adapter: Arc<LoraAdapter>, scale: f32) {
        self.inner.attach_lora(adapter, scale);
    }

    /// Update the scale of an attached runtime LoRA adapter by name; returns `true` if found.
    pub fn set_lora_scale(&mut self, name: &str, scale: f32) -> bool {
        self.inner.set_lora_scale(name, scale)
    }

    /// Detach a single runtime LoRA adapter by name; returns `true` if removed.
    pub fn detach_lora(&mut self, name: &str) -> bool {
        self.inner.detach_lora(name)
    }

    /// List attached runtime LoRA adapters: `(name, rank, alpha, scale, rslora, is_dora, modules)`.
    pub fn list_loras(&self) -> Vec<(String, usize, f32, f32, bool, bool, usize)> {
        self.inner.list_loras()
    }

    /// Remove all runtime LoRA adapters from this session and reset KV cache.
    pub fn clear_loras(&mut self) {
        self.inner.clear_loras();
    }

    pub fn chat_messages(
        &mut self,
        messages: &[(String, String)],
        max_tokens: usize,
        sample: &SampleParams,
        on_piece: impl FnMut(&str) -> bool,
    ) -> GenerateOutput {
        let ids = self.model.format_chat(messages);
        let (text, _logits, stats) =
            self.model
                .generate_with_session(&mut self.inner, &ids, max_tokens, sample, on_piece);
        GenerateOutput { text, stats }
    }

    /// Generate with an incremental grammar / JSON-Schema logit constraint (`JsonGrammarState`).
    pub fn chat_messages_constrained(
        &mut self,
        messages: &[(String, String)],
        max_tokens: usize,
        sample: &SampleParams,
        constraint: &mut dyn TokenConstraint,
        on_piece: impl FnMut(&str) -> bool,
    ) -> GenerateOutput {
        let ids = self.model.format_chat(messages);
        let (text, _logits, stats) = self.model.generate_with_session_constrained(
            &mut self.inner,
            &ids,
            max_tokens,
            sample,
            Some(constraint),
            on_piece,
        );
        GenerateOutput { text, stats }
    }

    pub fn chat_prompt(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sample: &SampleParams,
        on_piece: impl FnMut(&str) -> bool,
    ) -> GenerateOutput {
        self.chat_messages(
            &[("user".to_string(), prompt.to_string())],
            max_tokens,
            sample,
            on_piece,
        )
    }
}

#[cfg(test)]
mod sdk_tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn high_level_rust_sdk_and_c_api_roundtrip() {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !p.exists() {
            return;
        }
        // 1. High-level Rust SDK
        let pf = NanoRuntime::preflight(&p);
        assert!(pf.ok && pf.rust_native_supported);
        let rt = NanoRuntime::open(&p).expect("open via NanoRuntime");
        let mut sess = rt.new_session(KvQuant::K8V4);
        let mut streamed = String::new();
        let out = sess.chat_prompt(
            "Windowsで開いているポートを確認したい",
            16,
            &SampleParams::default(),
            |chunk| {
                streamed.push_str(chunk);
                true
            },
        );
        assert!(out.stats.gen_tokens > 0);
        assert_eq!(out.text, streamed);
        assert!(out.text.contains("PowerShell"));

        // 2. C-ABI direct invocation test (verifying panic-safe FFI handles & streaming callback)
        unsafe {
            let cpath = std::ffi::CString::new(p.to_string_lossy().as_ref()).unwrap();
            let pf_j = c_api::nano_preflight_json(cpath.as_ptr());
            assert!(!pf_j.is_null());
            let pf_s = std::ffi::CStr::from_ptr(pf_j).to_str().unwrap().to_string();
            c_api::nano_free_string(pf_j);
            assert!(pf_s.contains("\"rustNativeSupported\":true"));

            let mh = c_api::nano_model_open(cpath.as_ptr());
            assert!(!mh.is_null());
            let kv = std::ffi::CString::new("k8v4").unwrap();
            let sh = c_api::nano_session_new(mh, kv.as_ptr());
            assert!(!sh.is_null());

            unsafe extern "C" fn collect_cb(
                ptr: *const std::os::raw::c_char,
                len: usize,
                ud: *mut std::os::raw::c_void,
            ) -> i32 {
                let s = std::slice::from_raw_parts(ptr as *const u8, len);
                let acc = &mut *(ud as *mut String);
                acc.push_str(&String::from_utf8_lossy(s));
                1
            }
            let prompt = std::ffi::CString::new("Windowsで開いているポートを確認したい").unwrap();
            let mut cb_buf = String::new();
            let mut res_j: *mut std::os::raw::c_char = std::ptr::null_mut();
            let n = c_api::nano_session_generate(
                sh,
                prompt.as_ptr(),
                12,
                0.0,
                0.95,
                40,
                0.0,
                1.0,
                42,
                Some(collect_cb),
                &mut cb_buf as *mut String as *mut std::os::raw::c_void,
                &mut res_j,
            );
            assert!(n > 0);
            assert!(!res_j.is_null());
            let r_str = std::ffi::CStr::from_ptr(res_j).to_str().unwrap().to_string();
            c_api::nano_free_string(res_j);
            assert!(cb_buf.contains("PowerShell") && r_str.contains("\"tok_per_sec\""));
            c_api::nano_session_free(sh);
            c_api::nano_model_free(mh);
        }
    }
}
