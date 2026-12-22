/*
 * NanoJSLLM Pure-Rust Native Embeddable C99/C++11 SDK Header
 * Zero external dependencies, zero Chrome, zero Node.
 * Link against `nanojsllm.dll` / `libnanojsllm.so` / `libnanojsllm.a`.
 */
#ifndef NANOJSLLM_H
#define NANOJSLLM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NanoModelHandle NanoModelHandle;
typedef struct NanoSessionHandle NanoSessionHandle;

/* Streaming UTF-8 token callback. Return non-zero to continue, 0 to cancel generation. */
typedef int32_t (*NanoTokenCallback)(const char* utf8_ptr, size_t byte_len, void* user_data);

/* Library version (static null-terminated string, do NOT free). */
const char* nano_version(void);

/* Thread-local last error string (do NOT free). Empty string if last call succeeded. */
const char* nano_last_error(void);

/* Release any heap-allocated JSON string returned by nano_* APIs. */
void nano_free_string(char* ptr);

/* Query host CPU ISA, thread count, RAM, and current process RSS as JSON. */
char* nano_cpu_info_json(void);

/* Instant (<3 ms) streaming GGUF/PHOTON preflight & 3-tier VRAM/RAM/SSD plan as JSON. */
char* nano_preflight_json(const char* model_path);

/* Open a GGUF/PHOTON v1 model via zero-copy OS mmap (supports 16 dtypes, Dense & Sparse MoE). */
NanoModelHandle* nano_model_open(const char* model_path);

/* Enable zero-crate native NVIDIA CUDA PTX GPU offload with VRAM safety reserve (MB). Returns JSON status or NULL. */
char* nano_model_enable_cuda(const NanoModelHandle* model, uint32_t reserve_mb);

/* Query loaded model geometry & architecture as JSON. */
char* nano_model_info_json(const NanoModelHandle* model);

/* Release a loaded model handle (safe to call once all sessions are freed or concurrently via Arc). */
void nano_model_free(NanoModelHandle* model);

/* Create a persistent multi-turn session with KV cache quantization ("f32", "q8", or "k8v4"). */
NanoSessionHandle* nano_session_new(const NanoModelHandle* model, const char* kv_quant);

/* Clear session KV cache and prefix history. */
void nano_session_reset(NanoSessionHandle* session);

/* Attach a runtime GGUF/PEFT Safetensors LoRA/DoRA adapter without mutating base weights. Returns adapter count >= 1 or -1. */
int32_t nano_session_attach_lora(NanoSessionHandle* session, const char* path_utf8, float scale);

/* Update the scale of an attached runtime LoRA adapter by name. Returns 1 if updated, 0 if not found, -1 on error. */
int32_t nano_session_set_lora_scale(NanoSessionHandle* session, const char* name_utf8, float scale);

/* Detach a single runtime LoRA adapter by name. Returns 1 if removed, 0 if not found, -1 on error. */
int32_t nano_session_detach_lora(NanoSessionHandle* session, const char* name_utf8);

/* Query all attached runtime LoRA adapters as a JSON array (free via `nano_free_string`). */
char* nano_session_list_loras_json(const NanoSessionHandle* session);

/* Detach all runtime LoRA adapters from `session` and reset its KV cache. */
void nano_session_clear_loras(NanoSessionHandle* session);

/* Thread-safe cancellation signal for an active generation call. */
void nano_session_abort(const NanoSessionHandle* session);

/* Release a session handle. */
void nano_session_free(NanoSessionHandle* session);

/*
 * Generate a chat completion on `session`.
 * - `cb` may be NULL if streaming is not required.
 * - `out_result_json` may be NULL; if non-NULL, receives JSON `{text,tokens,tok_per_sec,...}` (free via `nano_free_string`).
 * Returns generated token count (>= 0) on success, or -1 on error.
 */
int32_t nano_session_generate(
    NanoSessionHandle* session,
    const char* prompt_utf8,
    uint32_t max_tokens,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    float repeat_penalty,
    uint64_t seed,
    NanoTokenCallback cb,
    void* user_data,
    char** out_result_json
);

#ifdef __cplusplus
}
#endif

#endif /* NANOJSLLM_H */
