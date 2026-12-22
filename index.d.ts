// NanoJSLLM TypeScript Definitions — Copyright (c) 2026 kk9287lo (Phoenix_APT) (MPL-2.0)

export interface Limits {
  file: number;
  head: number;
  tensors: number;
  dims: number;
  name: number;
  kv: number;
  str: number;
  dim: number;
  elems: number;
  depth: number;
  ctx: number;
  ramBudget?: number;
  vramBudget?: number | null;
  recommendedMaxModelBytes?: number;
}

export interface HardwareInfo {
  env: 'node' | 'bun' | 'deno' | 'cloudflare-worker' | 'worker' | 'browser' | 'edge';
  ramTotal: number | null;
  ramFree: number | null;
  heapLimit: number | null;
  heapUsed: number | null;
  vramTotal: number | null;
  vramFree: number | null;
  gpuName: string | null;
  maxBuffer: number | null;
  cores: number | null;
  probed: boolean;
}

export interface EdgeProfile {
  env: HardwareInfo['env'];
  tier: 'edge-tiny' | 'mobile' | 'desktop' | 'workstation';
  maxConcurrentModels: number;
  recommendedQuant: 'Q4_0' | 'Q8_0' | 'F16';
  maxCtx: number;
  sliceMs: number;
  budgetBytes: number;
  ramBudget: number;
  vramBudget: number | null;
  gpuName: string | null;
}

export interface TensorEntry {
  name: string;
  dtype: string;
  shape: number[];
  n: number;
  off: number;
  nbytes: number;
  run: boolean;
}

export interface ParsedModel {
  ok: true;
  kind: 'safepensor' | 'gguf' | 'ppuf';
  meta: Record<string, unknown>;
  tensors: TensorEntry[];
  by: Record<string, TensorEntry>;
  u8: Uint8Array;
  bytes: number;
  dataBytes: number;
  run: boolean;
  version?: number;
  align?: number;
}

export interface ErrorResult {
  ok: false;
  why: string;
  at?: number;
}

export interface ModelInfo {
  name: string;
  kind: string;
  V: number;
  D: number;
  L: number;
  H: number;
  FF: number;
  ctx: number;
  params: number;
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ChatCompletionRequest {
  messages: ChatMessage[];
  stream?: boolean;
  max_tokens?: number;
  temperature?: number;
  top_k?: number;
  top_p?: number;
  min_p?: number;
  thinking_budget?: number;
  max_thinking_tokens?: number;
  speculative?: boolean;
  repetition_penalty?: number;
  repeat_last_n?: number;
  seed?: number;
  signal?: AbortSignal;
  stop?: string | string[];
  stop_token_ids?: number[];
  tools?: Array<{ type?: 'function'; name?: string; function?: { name: string; description?: string; parameters?: Record<string, unknown> } }>;
  tool_choice?: 'none' | 'auto' | 'required' | { type: 'function'; function: { name: string } };
  images?: Array<{ width: number; height: number; data: Uint8Array | Uint8ClampedArray | Float32Array; channels?: 3 | 4 } | unknown>;
  response_format?: { type: 'text' | 'json_object' | 'json_schema'; json_schema?: { name?: string; schema: Record<string, unknown> } };
  steering?: { layer: number; vector: Float32Array | number[]; strength?: number } | null;
  fastPrefix?: boolean | { splitRatio?: number; exactSuffix?: number; sinkAnchor?: number; anchorStride?: number; keepRecurrentExact?: boolean };
  autoBoundaryCache?: boolean;
  formatPrompt?: (messages: ChatMessage[], tok: unknown) => number[];
}

export interface ChatCompletionResponse {
  id: string;
  object: 'chat.completion';
  model: string;
  choices: Array<{ index: number; message: { role: 'assistant'; content: string | null; tool_calls?: Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }> }; finish_reason: string }>;
  usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number; cached_prefix_tokens: number };
}

export interface ChatCompletionChunk {
  id: string;
  object: 'chat.completion.chunk';
  model: string;
  choices: Array<{ index: number; delta: { content?: string; tool_calls?: Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }> }; finish_reason: string | null }>;
}

export interface DFlashDraftInfo {
  name: string;
  arch: 'dflash';
  L: number;
  D: number;
  FF: number;
  blockSize: number;
  targetLayers: number[];
  maskTok: number;
  params: number;
  compatible: boolean;
}

export interface NanoEngine {
  backend(): 'webgpu' | 'cpu';
  info(): ModelInfo | null;
  draftInfo(): DFlashDraftInfo | null;
  contextStats(msgs?: ChatMessage[]): { usedTokens: number; physicalSlots: number; logicalTokens: number; maxCtx: number; pct: number; compressionRatio: number; photonActive: boolean; compactions: number };
  compactContext(opts?: { messages?: ChatMessage[]; keepRecent?: number; maxSummaryChars?: number; aggressive?: boolean }): { ok: true; mode: string; beforeTokens: number; afterTokens: number; savedTokens: number; savingsPct: number; beforeSlots: number; afterSlots: number; compactedCount?: number; messages?: ChatMessage[] };
  trimMemory(opts?: { aggressive?: boolean; targetRamMB?: number; dropColdExperts?: boolean }): { ok: true; freedBytes: number; expRamBytes: number; cachedExperts: number; kvSlots: number; maxCtx: number; vramBytes: number; liveBuffers: number };
  setVramReserve(reserveMB: number): { ok: true; reserveMB: number; maxExpVramBytes: number; expVramBytes: number; freedBytes: number; vramBytes: number };
  rebalanceVram(targetFreeMB?: number): { ok: true; freedBytes: number; expVramBytes: number; vramBytes: number };
  saveTurnCheckpoint(tag?: string, opts?: { tier?: 'sys' | 'turn' | 'tail' | 'user'; exact?: boolean; autoExact?: boolean }): { ok: true; tag: string; tier: string; exact: boolean; pos: number; bytes: number; slots: number } | { ok: false; why: string };
  restoreTurnCheckpoint(tag: string): { ok: true; tag: string; tier: string; exact: boolean; pos: number; reusedTokens: number; bytes: number } | { ok: false; why: string };
  listCheckpoints(): Array<{ tag: string; tier: string; exact: boolean; pos: number; tokens: number; bytes: number }>;
  clearCheckpoints(): { ok: true };
  ssdCacheStats(): Promise<{ enabled: boolean; backend: string; modelKey: string | null; hotnessRestored: boolean; hasHotPack: boolean; hotPackExperts: number; hotPackBytes: number; cacheFiles: number; cacheTotalBytes: number; strata: Record<string, unknown> }>;
  saveSsdHotness(): Promise<{ ok: true; modelKey: string; totalSteps: number } | ErrorResult>;
  warmUpHotExperts(opts?: { maxMB?: number; onProgress?: (p: { layer: number; totalLayers: number; loadedExperts: number; totalExperts: number; pct: number }) => void }): Promise<{ ok: true; warmedExperts: number; bytes: number } | ErrorResult>;
  buildSsdHotPack(opts?: { maxMB?: number; includeDefault?: boolean; onProgress?: (p: { done: number; total: number; pct: number; bytes: number }) => void }): Promise<{ ok: true; backend: string; count: number; bytes: number; mounted: boolean } | ErrorResult>;
  saveSsdKvPrefix(tag?: string, opts?: { prefixLen?: number; compress?: boolean }): Promise<{ ok: true; tag: string; format: 'NJKV2'; kvQuant: string; pos: number; tokens: number; bytes: number; rawBytes: number; compressed: boolean; recurrentLayers: number; gpuResidentSynced: boolean } | ErrorResult>;
  loadSsdKvPrefix(tag?: string): Promise<{ ok: true; tag: string; format: 'NJKV1' | 'NJKV2'; kvQuant: string; pos: number; reusedTokens: number; bytes: number; recurrentLayers: number; gpuResidentSynced: boolean } | ErrorResult>;
  deleteSsdKvPrefix(tag?: string): Promise<{ ok: true; tag: string; deleted: boolean } | ErrorResult>;
  listSsdKvPrefixes(): Promise<{ ok: true; modelKey: string; tags: Array<{ tag: string; name: string; bytes: number }> } | ErrorResult>;
  memoryPressure(): { level: 'low' | 'moderate' | 'high' | 'critical'; vramBytes: number; expVramBytes: number; maxExpVramBytes: number; expRamBytes: number; cachedExperts: number; kvUsedTokens: number; kvMaxCtx: number; wasmArenaUsed: number; wasmArenaMax: number; jsHeapBytes: number | null; jsHeapLimitBytes: number | null };
  reset(): void;
  unload(): void;
  abort(): void;
  loadDraft(srcOrUrl: string | Blob | Uint8Array | ArrayBuffer | ParsedModel | { byteLength: number; readSlice(offset: number, length: number): Promise<Uint8Array> }, opts?: Record<string, unknown>): Promise<{ ok: true; draft: DFlashDraftInfo | null } | ErrorResult>;
  unloadDraft(): { ok: true };
  loadLoRA(adapterSrc: Uint8Array | ArrayBuffer | string | Record<string, unknown>, opts?: { name?: string; strength?: number; force?: boolean; adapterConfig?: Record<string, unknown> | null }): { ok: true; name: string; rank: number; alpha: number; rslora: boolean; dora?: boolean; layers: number; matched?: number; skipped?: number; doraApplied?: number; strength: number; activeCount: number } | ErrorResult;
  setLoRAScale(name: string, strength: number): { ok: true; name: string; strength: number } | ErrorResult;
  unloadLoRA(name?: string): { ok: true; name?: string; cleared?: number; activeCount: number } | ErrorResult;
  listLoRAs(): Array<{ name: string; rank: number; alpha: number; rslora: boolean; dora?: boolean; layers: number; strength: number }>;
  proposeDraft(targetHiddens: Array<ArrayLike<number> | Array<ArrayLike<number>>>, seedTok: number, startPos: number, opts?: { vocabIds?: number[] | Int32Array; maxDraftVocab?: number; contextIds?: ArrayLike<number> }): { ok: true; tokens: number[]; blockSize: number; ctxTokens: number; vocabEvaluated?: number } | ErrorResult;
  load(srcOrUrl: string | Blob | Uint8Array | ArrayBuffer | ParsedModel | { byteLength: number; readSlice(offset: number, length: number): Promise<Uint8Array> }, opts?: Record<string, unknown>): Promise<{ ok: true; info: ModelInfo; backend: 'webgpu' | 'cpu'; cached: boolean } | ErrorResult>;
  chat: {
    completions: {
      create(req: ChatCompletionRequest & { stream: true }): AsyncIterable<ChatCompletionChunk>;
      create(req: ChatCompletionRequest & { stream?: false }): Promise<ChatCompletionResponse>;
    };
  };
}

export type QuantEncodeDtype = 'F32' | 'F16' | 'BF16' | 'F8_E4M3' | 'Q8_0' | 'Q4_0' | 'Q5_0' | 'IQ4_NL' | 'MXFP4' | 'NVFP4' | 'Q2_K' | 'Q3_K' | 'Q4_K' | 'Q5_K' | 'Q6_K';
export type QuantRecipeName = 'Q4_K_M' | 'Q4_K_S' | 'Q5_K_M' | 'Q5_K_S' | 'Q3_K_M' | 'Q3_K_L' | 'Q2_K_M' | 'IQ4_NL_M' | 'NVFP4_M';

export interface LoRAModule {
  target: string;
  ggufName?: string;
  peftName?: string;
  stem?: string;
  layer?: number;
  proj?: string;
  rows: number;
  cols: number;
  rank: number;
  alpha: number;
  scale: number;
  A: Float32Array;
  B: Float32Array;
  mag?: Float32Array | null;
}

export interface LoRAAdapter {
  ok?: true;
  format?: 'nanojsllm-lora-v1' | 'nanojsllm-lora-v2' | string;
  name?: string;
  sourceFormat?: string;
  rank: number;
  alpha: number;
  rslora?: boolean;
  dora?: boolean;
  modules: LoRAModule[];
}

export interface ModelEditor {
  ok: true;
  verifyBackup(): { ok: boolean; crc32: number; expected: number; bytes: number };
  backup(): { u8: Uint8Array; crc32: number; bytes: number; kind: string };
  restoreBackup(): boolean;
  canUndo(): boolean;
  canRedo(): boolean;
  undo(): boolean;
  redo(): boolean;
  state(): { kind: string; meta: Record<string, unknown>; tensors: Array<Record<string, unknown>>; dirtyCount: number; origCrc: number; origBytes: number };
  stats(name: string): { n: number; dtype: string; shape: number[]; min: number; max: number; mean: number; rms: number; l2: number; sparsity: number; nanCount: number; infCount: number; hist: number[] } | null;
  setMeta(key: string, value: unknown): boolean;
  deleteMeta(key: string): boolean;
  renameTensor(oldName: string, newName: string): boolean;
  deleteTensor(name: string): boolean;
  cloneTensor(srcName: string, dstName: string): boolean;
  stripLayer(idx: number): number;
  transformTensor(name: string, op: { scale?: number; bias?: number; clampMin?: number; clampMax?: number; pruneThreshold?: number; prunePercent?: number; sanitize?: boolean | 'zero' | 'mean'; noise?: number; seed?: number; dtype?: string }): { ok: true; name: string; dtype: string; nbytes: number } | ErrorResult;
  requantize(dtype: QuantEncodeDtype | QuantRecipeName, opt?: { only2D?: boolean; names?: string[]; imatrix?: Record<string, Float32Array>; targetDtype?: (name: string, shape: number[], curDtype: string) => QuantEncodeDtype }): { ok: true; changed: number; dtype?: string; recipe?: boolean; dtypeCounts?: Record<string, number> } | ErrorResult;
  mergeWith(otherSrc: Uint8Array | ArrayBuffer | ParsedModel | Array<Uint8Array | ArrayBuffer | ParsedModel>, opt?: { alpha?: number; weights?: number[]; mode?: 'linear' | 'slerp' | 'ties' | 'dare' | 'model_stock' | 'della'; base?: Uint8Array | ArrayBuffer | ParsedModel; density?: number; epsilon?: number; seed?: number; skip1D?: boolean; layerAlphas?: Record<string, number | { self_attn?: number; mlp?: number; other?: number }> }): { ok: true; merged: number; mode: string; alpha: number; sources?: number } | ErrorResult;
  appendLayersFrom(otherSrc: Uint8Array | ArrayBuffer | ParsedModel, layerIndices?: number[]): { ok: true; appended: number; totalLayers: number } | ErrorResult;
  frankenmerge(extraSources: Array<Uint8Array | ArrayBuffer | ParsedModel>, recipe: Array<{ src: number; start: number; end: number }>): { ok: true; totalLayers: number; layers: number; tensors: number } | ErrorResult;
  computeImatrix(texts: string[], opt?: { maxTokens?: number }): { ok: true; imatrix: Record<string, Float32Array>; tokens: number; ms: number } | ErrorResult;
  finetuneLoRA(pairs: Array<{ user?: string; assistant?: string; prompt?: string; response?: string; text?: string }>, opt?: { rank?: number; alpha?: number; epochs?: number; lr?: number; dora?: boolean; rslora?: boolean; loraPlusRatio?: number; batchSize?: number; merge?: boolean; onStep?: (st: { epoch: number; epochs: number; loss: number; lr: number }) => void }): Promise<{ ok: true; rank: number; alpha: number; rslora: boolean; loraPlusRatio: number; dora: boolean; epochs: number; initialLoss: number; finalLoss: number; tokens: number; ms: number; adapter: LoRAAdapter } | ErrorResult>;
  applyLoRA(adapterSrc: Uint8Array | ArrayBuffer | string | LoRAAdapter, opt?: { strength?: number; adapterConfig?: Record<string, unknown> | null }): { ok: true; applied: number; skipped?: string[]; strength: number; format?: string } | ErrorResult;
  exportLoRA(adapter?: LoRAAdapter | null, opt?: { format?: 'json' | 'safetensors' | 'gguf'; dtype?: 'F32' | 'F16'; name?: string }): { ok: true; format: string; bytes: number; rank: number; u8?: Uint8Array; json?: string; adapterConfig?: string; adapter?: LoRAAdapter } | ErrorResult;
  extractLoRA(baseSrc: Uint8Array | ArrayBuffer | ParsedModel, opt?: { rank?: number; alpha?: number; rslora?: boolean; targetNames?: string[]; targetPattern?: RegExp | string; minDeltaRms?: number; powerIters?: number }): (LoRAAdapter & { ok: true; extracted: number; meanExplainedEnergy: number; ms: number }) | ErrorResult;
  abliterate(posPrompts: string[], negPrompts: string[], opt?: { layers?: number[]; perLayer?: boolean; strength?: number; includeEmbed?: boolean }): { ok: true; bestLayer: number; layer: number; strength: number; modified: number; directionNorm: number; dirNorm: number; perLayer: boolean; ms: number } | ErrorResult;
  loadModel(opt?: { ctx?: number }): Record<string, unknown> & { ok: boolean; why?: string };
  diagnose(opt?: { evalTexts?: string[] }): Record<string, unknown>;
  exportGGUF(): { ok: true; u8: Uint8Array; bytes: number; crc32: number; ms: number } | ErrorResult;
  exportGGUFStream(opt?: { onChunk?: (u8: Uint8Array) => void | Promise<void>; toBlob?: boolean }): Promise<{ ok: true; bytes: number; ms: number; blob?: Blob } | ErrorResult>;
  exportSafetensors(opt?: { dtype?: 'F32' | 'F16' | 'BF16' | 'F8_E4M3' }): { ok: true; u8: Uint8Array; bytes: number; crc32: number; ms: number } | ErrorResult;
  exportSafetensorsStream(opt?: { dtype?: 'F32' | 'F16' | 'BF16' | 'F8_E4M3'; onChunk?: (u8: Uint8Array) => void | Promise<void>; toBlob?: boolean }): Promise<{ ok: true; bytes: number; ms: number; blob?: Blob } | ErrorResult>;
  exportSafetensorsSharded(opt?: { maxShardBytes?: number; dtype?: 'F32' | 'F16' | 'BF16' | 'F8_E4M3'; prefix?: string }): { ok: true; shards: Array<{ name: string; filename: string; u8: Uint8Array; bytes: number; tensors: number }>; shardCount: number; indexName: string; indexJson: string; totalBytes: number } | ErrorResult;
}

export declare const QUANT_RECIPES: Record<QuantRecipeName, Record<string, string>>;
export declare function resolveQuantRecipe(recipeName: string, tensorName: string, shape?: number[]): QuantEncodeDtype | null;
export declare function encodeTensorTo(dtype: QuantEncodeDtype, f32: Float32Array, dstU8: Uint8Array, dstOff?: number, imatrix?: Float32Array | null): number;
export declare function openEditorStream(streamSrc: ParsedModel & { streaming: true }): {
  ok: true;
  streaming: true;
  state(): { kind: string; streaming: true; meta: Record<string, unknown>; tensors: Array<Record<string, unknown>>; dirtyCount: number };
  setMeta(key: string, value: unknown): boolean;
  deleteMeta(key: string): boolean;
  renameTensor(oldName: string, newName: string): boolean;
  deleteTensor(name: string): boolean;
  stripLayer(idx: number): number;
  applyLoRAAsync(adapterSrc: Uint8Array | ArrayBuffer | string | LoRAAdapter, opt?: { strength?: number; adapterConfig?: Record<string, unknown> | null }): Promise<{ ok: true; applied: number; strength: number } | ErrorResult>;
  requantizeAsync(dtype: QuantEncodeDtype | QuantRecipeName, opt?: { only2D?: boolean; names?: string[] }): Promise<{ ok: true; changed: number; recipe?: string | null; dtypeCounts?: Record<string, number> } | ErrorResult>;
  mergeWithStream(otherStream: ParsedModel & { streaming: true }, opt?: { alpha?: number; mode?: 'linear' | 'slerp' | 'ties' | 'dare' | 'model_stock' | 'della'; density?: number; skip1D?: boolean }): Promise<{ ok: true; merged: number; mode: string; alpha: number } | ErrorResult>;
  exportGGUFStream(opt?: { onChunk?: (u8: Uint8Array) => void | Promise<void>; write?: (u8: Uint8Array) => void | Promise<void>; toBlob?: boolean; onProgress?: (p: Record<string, unknown>) => void; signal?: AbortSignal }): Promise<{ ok: true; bytes: number; ms: number; blob?: Blob } | ErrorResult>;
  exportSafetensorsStream(opt?: { dtype?: 'F32' | 'F16' | 'BF16' | 'F8_E4M3'; onChunk?: (u8: Uint8Array) => void | Promise<void>; write?: (u8: Uint8Array) => void | Promise<void>; toBlob?: boolean; onProgress?: (p: Record<string, unknown>) => void; signal?: AbortSignal }): Promise<{ ok: true; bytes: number; ms: number; blob?: Blob } | ErrorResult>;
} | ErrorResult;
export declare function parseLoRA(src: Uint8Array | ArrayBuffer | string | LoRAAdapter, opt?: { adapterConfig?: Record<string, unknown> | null }): (LoRAAdapter & { ok: true }) | ErrorResult;
export declare function inspectLoRA(src: Uint8Array | ArrayBuffer | string | LoRAAdapter, opt?: { adapterConfig?: Record<string, unknown> | null; model?: ParsedModel | null }): { ok: true; name: string; sourceFormat: string; rank: number; ranks: number[]; alpha: number; rslora: boolean; dora: boolean; moduleCount: number; doraModules: number; layerCount: number; projections: string[]; totalParams: number; approxBytesF32: number; compatibility: { matched: number; mismatched: number; ok: boolean } | null; modules: Array<{ target: string; peftName: string; layer: number; proj: string; shape: [number, number]; rank: number; alpha: number; scale: number; dora: boolean; params: number; deltaFrob: number; compatible: boolean | null }> } | ErrorResult;
export declare function diffModels(srcA: Uint8Array | ArrayBuffer | ParsedModel, srcB: Uint8Array | ArrayBuffer | ParsedModel, opt?: { maxTensors?: number; only2D?: boolean }): { ok: true; compared: number; changed: number; meanCosSim: number; meanRmsDelta: number; onlyA: string[]; onlyB: string[]; shapeMismatch: Array<{ name: string; shapeA: number[]; shapeB: number[] }>; metaDiff: Array<Record<string, unknown>>; tensors: Array<{ name: string; matchedB: string; dtypeA: string; dtypeB: string; shape: number[]; cosSim: number; rmsDelta: number; maxAbsDelta: number; sqnrDb: number }>; ms: number } | ErrorResult;
export declare function serializeLoRA(adapter: LoRAAdapter, opt?: { format?: 'json' | 'safetensors' | 'gguf'; dtype?: 'F32' | 'F16'; name?: string }): { ok: true; format: string; bytes: number; rank: number; u8?: Uint8Array; json?: string; adapterConfig?: Record<string, unknown>; adapter?: LoRAAdapter } | ErrorResult;
export declare function resizeLoRA(adapter: LoRAAdapter, newRank: number, opt?: { alpha?: number }): (LoRAAdapter & { ok: true }) | ErrorResult;
export declare function mergeLoRAs(adapters: LoRAAdapter[], opt?: { weights?: number[]; mode?: 'linear' | 'ties' | 'orthogonal'; rank?: number; density?: number }): (LoRAAdapter & { ok: true }) | ErrorResult;

export declare const LIM: Limits;
export declare const TY: Record<string, [number, number] | [number, number, boolean]>;
export declare const PP_TY: Record<number, string>;
export declare const PP_NUM: Record<string, number>;
export declare const SPECIALS: string[];
export declare const f16tab: Float32Array;
export declare const bf16tab: Float32Array;
export declare function probeSync(): HardwareInfo;
export declare function probe(opt?: { force?: boolean }): Promise<{ hw: HardwareInfo; limits: Limits }>;
export declare function detectViewport(win?: unknown): { formFactor: 'phone' | 'tablet' | 'desktop' | 'unknown'; orientation: 'portrait' | 'landscape' | 'unknown'; width: number; height: number; dpr: number; touch: boolean };
export declare function limits(): Limits;
export declare function edgeProfile(hw?: HardwareInfo): EdgeProfile;
export declare function sniff(u8: Uint8Array): 'gguf' | 'ppuf' | 'photon' | 'safepensor' | 'code' | 'unknown';
export declare function parse(src: Uint8Array | ArrayBuffer | ArrayBufferView, opts?: { maxBytes?: number }): (ParsedModel & { photonContainer?: boolean; photonManifest?: Record<string, unknown>; hierarchyU8?: Uint8Array | null }) | ErrorResult;
export declare function parseStream(src: Blob | Uint8Array | ArrayBuffer | { byteLength: number; readSlice(offset: number, length: number): Promise<Uint8Array> }, opts?: { maxBytes?: number; headerBytes?: number }): Promise<(ParsedModel & { streaming: true; photonContainer?: boolean; photonManifest?: Record<string, unknown>; openHierarchyStream?: (() => Promise<unknown>) | null; readTensor(name: string): Promise<Uint8Array | null>; readTensorF32(name: string): Promise<Float32Array | null> }) | ErrorResult>;
export declare function parseSharded(shards: Array<Uint8Array | ArrayBuffer | ParsedModel>, opts?: { maxBytes?: number }): (ParsedModel & { sharded: true; shards: number }) | ErrorResult;
export declare function groupShards<T extends { name?: string }>(files: T[], pendingMap?: Map<string, unknown>): { ready: Array<{ baseName: string; sharded: boolean; shards: T[] }>; pending: Array<{ baseName: string; got: number; total: number; missing: number[] }> };
export declare function extractDropFiles(dataTransfer: unknown): Promise<File[]>;
export declare function resolveShardOrder<T>(shards: T[]): { ok: true; ordered: T[]; total: number; numbered: boolean } | ErrorResult;
export declare function parseShardedStream(shards: Array<Blob | Uint8Array | ArrayBuffer | { name?: string; byteLength: number; readSlice(offset: number, length: number): Promise<Uint8Array> }>, opts?: { maxBytes?: number; headerBytes?: number }): Promise<(ParsedModel & { streaming: true; sharded: true; shards: number; shardGuardGap: number; readTensor(name: string): Promise<Uint8Array | null>; readTensorF32(name: string): Promise<Float32Array | null> }) | ErrorResult>;
export declare function parseLlama2CTokenizer(src: Uint8Array | ArrayBuffer | ArrayBufferView, vocabSize?: number): { ok: true; maxTokenLength: number; vocabSize: number; tokens: string[]; scores: Float32Array } | ErrorResult;
export declare function parseLlama2C(src: Uint8Array | ArrayBuffer | ArrayBufferView, tokSrc?: Uint8Array | ArrayBuffer | ArrayBufferView | { ok: true; tokens: string[]; scores: Float32Array }, opt?: { name?: string }): ParsedModel | ErrorResult;
export type TapeScalarInput = Value | number;
export type TapeBinaryOp = 'add' | 'sub' | 'mul' | 'div';
export type TapeUnaryOp = 'neg' | 'relu' | 'tanh' | 'exp' | 'log';
/** Handle to a scalar slot on NanoJSLLM's flat SoA TypedArray Wengert tape. */
export type Value = {
  readonly _tape: unknown;
  readonly _id: number;
  data: number;
  grad: number;
  pow(p: number): Value;
  backward(): void;
} & Record<TapeBinaryOp, (other: TapeScalarInput) => Value> & Record<TapeUnaryOp, () => Value>;
export declare const Value: {
  new (initialValue: number, tape?: unknown): Value;
  readonly prototype: Value;
  resetTape(shrink?: boolean): number;
  tapeSize(): number;
  createTape(initCap?: number): { reset(shrink?: boolean): number; size(): number };
  withTape<T>(fn: (V: (v: number) => Value, tape: { reset(shrink?: boolean): number; size(): number }) => T, initCap?: number): T;
};
export declare function encodeWav(pcm: Float32Array, sampleRate?: number): Uint8Array;
export declare function detectVoiceActivity(pcm: Float32Array, threshold?: number): { active: boolean; rms: number; peak: number };
export declare function createLiveMedia(opt?: { lang?: string; facingMode?: 'user' | 'environment' }): Record<string, unknown>;
export declare function verifyCouncilConsensus(responses: Array<{ id: string; text: string; weight?: number }>, opt?: { context?: string; evidenceDocs?: string[]; minSupport?: number }): {
  ok: true;
  confidence: number;
  hallucinationRisk: number;
  consensusLevel: 'high' | 'medium' | 'low';
  agreedFacts: Array<{ claim: string; support: number; supporters: string[]; grounded: boolean }>;
  disputedPoints: Array<Record<string, unknown>>;
  ungroundedFlags: Array<{ claim: string; supporters: string[]; reason: string }>;
  agreementMatrix: number[][];
  bestResponseId: string | null;
};
export declare function createModelCouncil(opt?: { layout?: 'roundtable' | 'panel' | 'adversarial' | 'pyramid' }): Record<string, unknown>;
export declare function createMicroGPT(opt?: { nEmbd?: number; nHead?: number; nLayer?: number; blockSize?: number; vocab?: string[]; corpus?: string; seed?: number }): {
  trainStep(doc: string, opt?: { lr?: number }): { step: number; loss: number; lr: number };
  train(docs: string[], opt?: { steps?: number; lr?: number; onStep?: (r: { step: number; loss: number; lr: number }) => void }): { ok: true; steps: number; initialLoss: number; finalLoss: number; vocabSize: number; paramCount: number; ms: number };
  inspect(text: string): { tokens: number[]; chars: string[]; embeddings: number[][]; attnWeights: number[][][][]; logits: number[]; probs: number[] };
  generate(prompt?: string, opt?: { max_tokens?: number; temperature?: number; seed?: number }): string;
  vocab(): string[];
  paramCount(): number;
  config(): { nEmbd: number; nHead: number; nLayer: number; blockSize: number; vocabSize: number };
};
export declare function createOPFSStore(dirName?: string): { supported(): boolean; putStream(name: string, urlOrBlob: string | Blob | Uint8Array | ArrayBuffer, onProgress?: (p: { loaded: number; total: number | null; pct: number | null }) => void): Promise<{ ok: true; name: string; bytes: number } | ErrorResult>; openSource(name: string): Promise<{ name: string; byteLength: number; readSlice(off: number, len: number): Promise<Uint8Array> }>; list(): Promise<Array<{ name: string; bytes: number }>>; remove(name: string): Promise<{ ok: true }> };
export declare function createSsdTierCache(opts?: { dir?: string; namespace?: string; backend?: 'auto' | 'rust-nvme' | 'node-fs' | 'opfs' | 'idb' | 'memory'; preferMemory?: boolean }): {
  backend(): Promise<'rust-nvme' | 'node-fs' | 'opfs' | 'idb' | 'memory'>;
  supported(): boolean;
  fingerprint(parsed: ParsedModel | Record<string, unknown>): string;
  saveHotness(modelKey: string, profile: Record<string, unknown>): Promise<boolean>;
  loadHotness(modelKey: string): Promise<Record<string, unknown> | null>;
  writeHotPack(modelKey: string, items: Array<{ l: number; e: number; guBytes?: number; gBytes?: number; uBytes?: number; dBytes?: number; readParts(): Promise<Uint8Array[]> }>, onProgress?: (p: { done: number; total: number; pct: number; bytes: number }) => void): Promise<{ ok: true; backend: string; count: number; bytes: number } | ErrorResult>;
  openHotPack(modelKey: string): Promise<{ modelKey: string; count: number; byteLength: number; has(l: number, e: number): boolean; readExpert(l: number, e: number): Promise<{ gu: Uint8Array | null; g: Uint8Array | null; u: Uint8Array | null; d: Uint8Array | null; buf: Uint8Array } | null>; readExpertsCoalesced(l: number, eIds: ArrayLike<number>): Promise<{ map: Map<number, { gu: Uint8Array | null; g: Uint8Array | null; u: Uint8Array | null; d: Uint8Array | null }>; bufs: Uint8Array[] } | null>; close(): Promise<void> | void } | null>;
  saveKvPrefix(modelKey: string, tag: string, bytes: Uint8Array): Promise<boolean>;
  loadKvPrefix(modelKey: string, tag: string): Promise<Uint8Array | null>;
  deleteKvPrefix(modelKey: string, tag: string): Promise<boolean>;
  listKvPrefixes(modelKey: string): Promise<Array<{ tag: string; name: string; bytes: number }>>;
  putBlob(key: string, data: Uint8Array | string | ArrayBuffer): Promise<boolean>;
  getBlob(key: string): Promise<Uint8Array | null>;
  deleteBlob(key: string): Promise<boolean>;
  putJson(key: string, obj: unknown): Promise<boolean>;
  getJson(key: string): Promise<unknown>;
  listKeys(prefix?: string): Promise<Array<{ name: string; bytes: number }>>;
  stats(): Promise<{ backend: string; count: number; totalBytes: number; files: Array<{ name: string; bytes: number }> }>;
  clear(modelKey?: string): Promise<{ ok: true; removed?: number }>;
};
export declare function createWorkerPool(opts?: { threads?: number }): { mode(): 'sab-ready' | 'single'; threads(): number; sharedArrayBuffer: boolean; crossOriginIsolated: boolean; mv(W: unknown, x: Float64Array | Float32Array, y: Float64Array | Float32Array): Float64Array | Float32Array; mvAsync(W: unknown, x: Float64Array | Float32Array, y: Float64Array | Float32Array): Promise<Float64Array | Float32Array>; destroy(): void };
export declare function describe(m: ParsedModel | ErrorResult): Array<{ name: string; dtype: string; shape: number[]; n: number; bytes: number; run: boolean }>;
export declare function toF32(m: ParsedModel, name: string | TensorEntry): Float32Array | null;
export declare function metaOf(m: ParsedModel): Record<string, unknown>;
export declare function tokOf(m: ParsedModel): Record<string, unknown>;
export declare function mkTok(meta: Record<string, unknown>): Record<string, unknown>;
export declare function pretok(text: string): string[];
export declare function utf8Soft(u8: Uint8Array): string;
export declare function mv(w: Float32Array, x: Float32Array, r: number, c: number): Float32Array;
export declare function mvTokens(W: Record<string, unknown>, X: Float32Array | Float64Array, nTok: number, out?: Float32Array | Float64Array): Float32Array | Float64Array;
export declare function rowOf(W: Record<string, unknown>, r: number, dst?: Float32Array | Float64Array): Float32Array | Float64Array;
export declare function kvCompactPhoton(S: Record<string, unknown>, opts?: Record<string, unknown>): Record<string, unknown>;
export declare function rng32(seed: number): () => number;
export declare function pick(logits: Float32Array, temp?: number, topk?: number, rand?: () => number, ban?: Record<number, number> | Uint8Array | null, opts?: { topP?: number; minP?: number; repPenalty?: number; recentIds?: number[]; repWindow?: number }): number;
export declare function pickFromTopK(idxArr: Int32Array | Uint32Array, valArr: Float32Array, count: number, temp?: number, topk?: number, rand?: () => number, opts?: { topP?: number; minP?: number }): number;
export declare function addRms(x: Float32Array | Float64Array, delta: Float32Array | Float64Array, nw: Float32Array | Float64Array, eps: number, out: Float32Array | Float64Array, resSc?: number, lsc?: number, bias?: Float32Array | Float64Array | null): void;
export declare function specLookupDraft(histIds: number[] | Int32Array, histLen: number, prevTok: number, draftOut: Int32Array, minGram?: number): number;
export declare function loadDFlash(srcOrParsed: Blob | Uint8Array | ArrayBuffer | ParsedModel | { byteLength: number; readSlice(offset: number, length: number): Promise<Uint8Array> }, opts?: { maxBytes?: number; headerBytes?: number; ctx?: number }): Promise<(Record<string, unknown> & { ok: true; kind: 'dflash'; arch: 'dflash'; name: string; L: number; D: number; FF: number; H: number; H_kv: number; hd: number; blockSize: number; targetLayers: number[]; maskTok: number; params: number }) | ErrorResult>;
export declare function dflashPropose(draft: Record<string, unknown>, targetM: Record<string, unknown>, targetHiddens: Array<ArrayLike<number> | Array<ArrayLike<number>>>, seedTok: number, startPos: number, opts?: { vocabIds?: number[] | Int32Array; maxDraftVocab?: number; contextIds?: ArrayLike<number> }): { ok: true; tokens: number[]; blockSize: number; ctxTokens: number; vocabEvaluated?: number } | ErrorResult;
export declare function load(m: ParsedModel, opts?: { ctx?: number }): Record<string, unknown> & { ok: boolean; why?: string };
export declare function loadStream(m: ParsedModel & { streaming?: boolean }, opts?: { ctx?: number; onProgress?: (p: { layer: number; totalLayers: number; pct: number }) => void }): Promise<Record<string, unknown> & { ok: boolean; why?: string }>;
export declare function loadVision(src: Uint8Array | ArrayBuffer | ParsedModel): { ok: true; D: number; outDim: number; L: number; H: number; patchSize: number; imageSize: number; projectorType: string } | ErrorResult;
export declare function encodeImage(V: unknown, img: { width: number; height: number; data: Uint8Array | Uint8ClampedArray | Float32Array; channels?: 3 | 4 } | unknown): { ok: true; embeddings: Float32Array[]; count: number; dim: number } | ErrorResult;
export declare function encodeImageAsync(V: unknown, img: { width: number; height: number; data: Uint8Array | Uint8ClampedArray | Float32Array; channels?: 3 | 4 } | unknown, gpu?: unknown, isAborted?: () => boolean, onProg?: (p: Record<string, unknown>) => void): Promise<{ ok: true; embeddings: Float32Array[]; count: number; dim: number } | ErrorResult>;
export declare function encodeBert(M: unknown, ids: number[]): { ok: true; embedding: Float32Array; tokens: number } | ErrorResult;
export declare function parseWav(src: Uint8Array | ArrayBuffer): { ok: true; sampleRate: number; channels: number; bitsPerSample: number; durationSec: number; pcm: Float32Array } | ErrorResult;
export declare function computeMelSpectrogram(pcm: Float32Array, sampleRate?: number, opts?: { nFft?: number; hopLength?: number; nMels?: number; maxFrames?: number }): { ok: true; frames: number; nMels: number; sampleRate: number; durationSec: number; data: Float32Array } | ErrorResult;
export declare function prepareAttachment(input: { name?: string; type?: string; text?: string; data?: Uint8Array; buffer?: ArrayBuffer; image?: unknown; pcm?: Float32Array; sampleRate?: number }): { ok: true; kind: 'image' | 'audio' | 'document'; name: string; [key: string]: unknown } | ErrorResult;
export declare function stepEmbed(S: unknown, vec: Float32Array | Float64Array | number[], want?: boolean): boolean;
export declare function info(M: unknown): ModelInfo;
export declare function session(M: unknown, opts?: { kvQuant?: 'f32' | 'f16' | 'q8' | 'k8v4'; attentionSink?: number; photonKv?: boolean | Record<string, unknown>; steering?: { layer: number; vector: Float32Array | number[]; strength?: number } | null }): Record<string, unknown>;
export declare function zeroizeSession(S: unknown): void;
export declare function isJsonPrefix(str: string, opts?: { maxDepth?: number }): { valid: boolean; complete: boolean; inStr?: boolean };
export declare function validateJsonSchema(val: unknown, schema: Record<string, unknown>, path?: string): { ok: true } | { ok: false; error: string };
export declare function parseToolCalls(text: string, tools?: Array<{ type?: string; name?: string; function?: { name: string; description?: string; parameters?: Record<string, unknown> } }>): Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }>;
export declare function logitLens(M: unknown, ids: number[], opts?: { topK?: number; kvQuant?: 'f32' | 'f16' | 'q8' | 'k8v4' }): { ok: true; promptLen: number; layers: Array<{ layer: number; top: Array<{ id: number; token: string; prob: number; logit: number }> }> } | ErrorResult;
export declare function extractSteeringVector(M: unknown, posInput: string | number[], negInput: string | number[], layer?: number): { ok: true; layer: number; vector: Float32Array; norm: number } | ErrorResult;
export declare function encryptModel(src: Uint8Array | ArrayBuffer, passphrase: string, opts?: { iterations?: number }): Promise<{ ok: true; u8: Uint8Array; bytes: number; iterations: number } | ErrorResult>;
export declare function decryptModel(src: Uint8Array | ArrayBuffer, passphrase: string): Promise<{ ok: true; u8: Uint8Array; bytes: number } | ErrorResult>;
export declare function step(S: unknown, id: number, want?: boolean): boolean;
export type GenNumericOpts = Partial<Record<'max' | 'temp' | 'topk' | 'top_p' | 'repetition_penalty' | 'repeat_last_n' | 'seed', number>>;
export declare function gen(M: unknown, ids: number[], opts?: GenNumericOpts & { stop?: number[] }): { run(budgetMs?: number): unknown; stop(): void; out: number[]; done: boolean; why: string; ms: number; n: number };
export declare function createEtaTracker(opts?: { downAlpha?: number; upAlpha?: number; paceAlpha?: number }): {
  start(initDone: number, total: number, nowMs?: number): { done: number; total: number; pct: number; rate: number; etaSec: number };
  step(addedUnits: number, nowMs?: number): { done: number; total: number; pct: number; rate: number; etaSec: number };
  state(): { done: number; total: number; pct: number; rate: number; etaSec: number };
};
export declare function estimateResponseTokens(M: unknown, messages: ChatMessage[] | string, maxTok: number, opts?: { ctxRemaining?: number; thinkingBudget?: number; hasThinking?: boolean }): { estTokens: number; hardMaxTokens: number; explicitConstraint: boolean };
export declare function createDecodeEtaEstimator(opts?: { hardMaxTokens?: number; estTokens?: number; initMsPerTok?: number; thinkingBudget?: number; startMs?: number }): {
  step(tokCount: number, nowMs?: number, inThink?: boolean, inCodeBlock?: boolean, thinkToks?: number): { phase: 'decode'; tokens: number; maxTokens: number; estTotalTokens: number; estRemainingTokens: number; pct: number; tps: number; etaSec: number; etaMaxSec: number; ttftMs: number; decodeMs: number; elapsedMs: number; inThink: boolean; inCodeBlock: boolean };
  finish(tokCount: number, nowMs?: number): { phase: 'decode'; tokens: number; maxTokens: number; estTotalTokens: number; estRemainingTokens: number; pct: number; tps: number; etaSec: number; etaMaxSec: number; ttftMs: number; decodeMs: number; elapsedMs: number; inThink: boolean; inCodeBlock: boolean };
  paceMs(): number;
  state(): Record<string, unknown>;
};
export declare function formatChat(M: unknown, messages: ChatMessage[], customFmt?: (messages: ChatMessage[], tok: unknown) => number[]): number[];
export declare function fetchModel(url: string, opts?: { cache?: boolean; cacheName?: string; maxBytes?: number; maxRedirects?: number; retries?: number; allowLocal?: boolean; signal?: AbortSignal; onProgress?: (p: { loaded: number; total: number; pct: number | null; resumed?: boolean; retries?: number; cached: boolean }) => void }): Promise<{ ok: true; buffer: ArrayBuffer; cached: boolean; resumed?: boolean; retries?: number } | ErrorResult>;
export declare function estimateFootprint(parsed: ParsedModel, hw?: { vramMB?: number; ramMB?: number; maxStorageBufferBindingSize?: number; maxBufferSize?: number; kvQuant?: 'f32' | 'f16' | 'q8' | 'k8v4'; ctx?: number; webgpu?: boolean }): {
  ok: true;
  arch: string;
  D: number;
  L: number;
  V: number;
  ctx: number;
  attnLayers: number;
  ssmLayers: number;
  weights: { denseBytes: number; expertBytes: number; embeddingBytes: number; headBytes: number; pleTableBytes: number; totalBytes: number; shardedTensors: number };
  kvCache: { f32Bytes: number; f16Bytes: number; q8Bytes: number; k8v4Bytes: number; selectedQuant: string; selectedBytes: number };
  tiers: { vramBytes: number; ramBytes: number; ssdBytes: number; ssdStreamingRequired: boolean; ssdHotPackRecommendedMB: number };
  recommendation: { mode: 'webgpu-resident' | 'webgpu-hybrid' | 'cpu-worker-simd'; residentLayers: number; totalLayers: number; kvQuant: string; workerExpertOffload: boolean; pleOnDemandCache: boolean; oomRisk: 'low' | 'medium' | 'high'; reasons: string[] };
} | ErrorResult;
export declare function simdInfo(): { supported: boolean; int8DotProduct?: boolean; kernels: string[]; moduleBytes: number; arenaUsed: number; arenaMax: number };
export declare function runJsSandboxAsync(code: string, wsFiles?: Record<string, string>, opt?: { timeoutMs?: number }): Promise<{ ok: boolean; isolated?: boolean; blocked?: boolean; timedOut?: boolean; logs: string[]; result?: string; error?: string }>;
export declare function createGpuBackend(): Promise<{ kind: 'webgpu'; mvMatAsync(W: Record<string, unknown>, x: Float32Array | Float64Array): Promise<Float32Array | null>; mvAsync(w: Float32Array, x: Float32Array, r: number, c: number): Promise<Float32Array>; elasticRebalance(needFreeBytes?: number): { ok: true; freedBytes: number; expVramBytes: number; vramBytes: number }; probeColdLane(sampleW: Record<string, unknown>, pool?: Record<string, unknown> | null): Promise<{ lane: 'gpu-copy' | 'cpu-worker'; bestGpuMs: number; bestCpuMs: number; rounds: number }>; clearCache(): void; destroy(): void } | null>;
export declare function createEngine(opts?: { gpu?: boolean; kvQuant?: 'f32' | 'f16' | 'q8' | 'k8v4'; attentionSink?: number; vramReserveMB?: number; minP?: number; thinkingBudget?: number; speculative?: boolean; deterministic?: boolean; autoBoundaryCache?: boolean; visionIdleMs?: number; routePrior?: boolean | number | { bonus?: number; maxMargin?: number }; moeTailSkip?: boolean | 'cold-safe' | 'turbo' | { cumProb?: number; minWeight?: number; minKeep?: number; coldOnly?: boolean; maxDropMass?: number; maxEntropy?: number; renorm?: boolean; visitMin?: number; visitMax?: number }; fastPrefix?: boolean | { splitRatio?: number; exactSuffix?: number; sinkAnchor?: number; anchorStride?: number; keepRecurrentExact?: boolean }; checkpointSlots?: number; ssdCache?: boolean | { dir?: string; namespace?: string; backend?: 'auto' | 'rust-nvme' | 'node-fs' | 'opfs' | 'idb' | 'memory'; preferMemory?: boolean }; autoWarmUp?: boolean; warmUpMB?: number; photonKv?: boolean | { c1?: number; c2?: number; sink?: number; localWindow?: number; dualSlot?: boolean; bgBias?: number }; steering?: { layer: number; vector: Float32Array | number[]; strength?: number } | null; formatPrompt?: (messages: ChatMessage[], tok: unknown) => number[] }): NanoEngine & { loadEncrypted(srcOrUrl: Uint8Array | ArrayBuffer | string, passphrase: string, opts?: Record<string, unknown>): Promise<unknown>; embeddings: { create(req: { input: string | string[] }): Promise<{ object: 'list'; data: Array<{ object: 'embedding'; index: number; embedding: number[] }>; model: string; usage: { prompt_tokens: number; total_tokens: number } }> } };
export declare function openEditor(src: Uint8Array | ArrayBuffer | ParsedModel): ModelEditor | ErrorResult;
export declare function createMultiLoader(opts?: { budgetBytes?: number; maxModels?: number; autoEvict?: boolean; gpu?: boolean }): Record<string, unknown>;
export declare function recommendReplicaTopology(hw?: HardwareInfo, opts?: Record<string, unknown>): Record<string, unknown>;
export declare function createAdaptiveReplicaPool(opts?: Record<string, unknown>): Record<string, unknown>;
export declare function createPhotonRuntime(opts?: Record<string, unknown>): Record<string, unknown>;
export declare function createPhotonOrchestrator(opts?: Record<string, unknown>): Record<string, unknown>;
export declare function encodeZip(entries: Array<{ name: string; data: Uint8Array | string }>): Uint8Array;
export declare function createWorkspace(opts?: Record<string, unknown>): Record<string, unknown>;
export declare function createAutonomousAgent(opts?: Record<string, unknown>): Record<string, unknown>;
export declare function createRagFolderLoader(opts?: { chunkSize?: number; maxTotalBytes?: number }): Record<string, unknown>;
export declare function createVirtualRuntime(opts?: { budgetBytes?: number; maxModels?: number; autoEvict?: boolean; gpu?: boolean }): Record<string, unknown>;
export declare function createExternalProvider(cfg: { kind?: 'openai' | 'ollama' | 'gemini' | 'anthropic' | 'custom'; endpoint?: string; model?: string; apiKey?: string; headers?: Record<string, string>; timeoutMs?: number; allowLocal?: boolean; cbThreshold?: number; cbCooldownMs?: number; call?: (req: ChatCompletionRequest) => Promise<string> | string }): Record<string, unknown>;
export declare function createMesh(): Record<string, unknown>;
export declare function createSsdAgentTeam(opts?: {
  ssdCache?: ReturnType<typeof createSsdTierCache>;
  ssdDir?: string;
  ssdBackend?: 'auto' | 'rust-nvme' | 'node-fs' | 'opfs' | 'idb' | 'memory';
  namespace?: string;
  engine?: Record<string, unknown>;
  engines?: Record<string, Record<string, unknown>>;
  virtualRuntime?: Record<string, unknown>;
  workspace?: Record<string, unknown>;
  rag?: Record<string, unknown>;
  barrier?: Record<string, unknown>;
  maxActiveEngines?: number;
  spillThresholdBytes?: number;
  maxActiveMessages?: number;
  swapKvToSsd?: boolean;
  trimOnHibernate?: boolean;
  maxRepairRounds?: number;
  guardMode?: 'strict' | 'balanced';
  teamPreset?: 'auto' | 'code-dev' | 'research' | 'full-team';
  strategy?: 'auto' | 'autonomous' | 'guided';
  bestOfN?: number;
  episodicMemory?: boolean;
  agents?: Array<{ id: string; name?: string; role?: string; persona?: string; modelAlias?: string; engine?: Record<string, unknown>; maxSteps?: number }>;
}): {
  run(goal: string, opts?: Record<string, unknown>): Promise<Record<string, unknown>>;
  resume(runId: string, opts?: Record<string, unknown>): Promise<Record<string, unknown>>;
  listRuns(): Promise<Array<Record<string, unknown>>>;
  inspectRun(runId: string): Promise<Record<string, unknown> | null>;
  deleteRun(runId: string): Promise<{ ok: boolean; runId: string; removed: number }>;
  readScratch(runId: string, key: string): Promise<string | null>;
  queryMemory(query: string, topK?: number): Promise<Array<{ id: string; text: string; score: number }>>;
  clearMemory(): Promise<{ ok: boolean }>;
  addAgent(cfg: { id: string; name?: string; role?: string; persona?: string; modelAlias?: string; engine?: Record<string, unknown>; maxSteps?: number }): Record<string, unknown>;
  removeAgent(id: string): boolean;
  listAgents(): Array<Record<string, unknown>>;
  bindEngine(alias: string, eng: Record<string, unknown>): void;
  unbindEngine(alias: string): boolean;
  stats(): Record<string, unknown>;
  ssdCache: ReturnType<typeof createSsdTierCache>;
  roles: string[];
};
export declare function createPrivacyFirewall(opts?: { customTerms?: string[]; customRules?: Array<{ label: string; pattern: RegExp }> }): { makeCtx(): unknown; redact(text: string, ctx?: unknown): { text: string; count: number; ctx: unknown }; restore(text: string, ctx: unknown): string; wrapProvider(provider: Record<string, unknown>): Record<string, unknown> };
export declare function createSpeculativeEngine(draftM: unknown, targetM: unknown, opts?: { gamma?: number; kvQuant?: 'f32' | 'f16' | 'q8' | 'k8v4' }): { generate(input: string | number[] | ChatMessage[], opts?: { max_tokens?: number; gamma?: number; stop_token_ids?: number[] }): { ok: true; text: string; out: number[]; drafted: number; accepted: number; rounds: number; acceptanceRate: number; ms: number; paramRatio: number; speedupRecommended: boolean }; draft(): unknown; target(): unknown };
export declare function createOfflineRAG(opts?: { chunkSize?: number; chunkOverlap?: number; embedFn?: (text: string) => Promise<number[] | Float32Array> | number[] | Float32Array; k1?: number; b?: number; rrfK?: number }): { addDocument(doc: string | { id?: string; title?: string; text: string; meta?: Record<string, unknown> }): Promise<{ ok: true; docId: string; chunksAdded: number; totalChunks: number }>; removeDocument(docId: string): { ok: true; removed: number; totalChunks: number }; query(q: string, opts?: { topK?: number }): Promise<Array<{ id: string; docId: string; text: string; score: number; bm25: number; cosine: number | null; meta: Record<string, unknown> }>>; ask(engine: NanoEngine, question: string, opts?: { topK?: number; max_tokens?: number; temperature?: number; system?: string }): Promise<{ answer: string; sources: unknown[]; response: unknown }>; exportIndex(): Record<string, unknown>; importIndex(snap: Record<string, unknown>): { ok: true; chunks: number } | ErrorResult; clear(): void; stats(): { chunks: number; vocab: number; hasEmbeddings: boolean } };
export declare function createInjectionBarrier(opts?: { maxInputChars?: number; blockOnHighRisk?: boolean; riskThreshold?: number }): {
  inspect(text: string): { safe: boolean; riskScore: number; findings: string[]; sanitized: string };
  validateToolCall(call: Record<string, unknown>, allowedTools: Array<Record<string, unknown>>): { ok: true; name: string; args: Record<string, unknown> } | { ok: false; why: string };
  wrapEngine(engine: NanoEngine): Record<string, unknown>;
};
export declare function createSemanticCache(opts?: { maxEntries?: number; ttlMs?: number; threshold?: number; embedFn?: (text: string) => Promise<number[] | Float32Array> | number[] | Float32Array }): {
  get(key: string): Promise<{ hit: true; semantic: boolean; score: number; value: unknown } | null>;
  set(key: string, value: unknown): Promise<boolean>;
  clear(): void;
  stats(): { size: number; maxEntries: number; hits: number; semanticHits: number; misses: number; hitRate: number };
  wrapEngine(engine: NanoEngine): Record<string, unknown>;
};
export declare const env: {
  allowRemoteModels: boolean;
  allowLocalModels: boolean;
  localModelPath: string;
  remoteHost: string;
  useBrowserCache: boolean;
  revision: string;
};
export declare function cos_sim(a: ArrayLike<number>, b: ArrayLike<number>): number;
export declare function softmax(arr: ArrayLike<number>): number[];
export declare function resolveHFUrl<T>(src: T, opt?: { revision?: string; file?: string }): T extends string ? string : T;
export declare class TextStreamer {
  tokenizer: { decode(ids: number[]): string } | null;
  skip_prompt: boolean;
  skip_special_tokens: boolean;
  callback_function: ((text: string, streamEnd: boolean) => void) | null;
  token_callback_function: ((ids: number[]) => void) | null;
  constructor(tokenizer?: { decode(ids: number[]): string } | null, opt?: { skip_prompt?: boolean; skip_special_tokens?: boolean; callback_function?: (text: string, streamEnd: boolean) => void; token_callback_function?: (ids: number[]) => void });
  put(value: string | number): void;
  on_finalized_text(text: string, streamEnd: boolean): void;
  end(): void;
}
export interface PretrainedOptions {
  device?: 'webgpu' | 'cpu';
  gpu?: boolean;
  dtype?: 'fp32' | 'fp16' | 'q8';
  kvQuant?: 'f32' | 'f16' | 'q8' | 'k8v4';
  attentionSink?: number;
  ctx?: number;
  revision?: string;
  file?: string;
  visionModel?: string | Uint8Array | ArrayBuffer | ParsedModel;
  progress_callback?: (p: { status: 'initiate' | 'progress' | 'done' | 'ready'; file: string; progress?: number; loaded?: number; total?: number; info?: ModelInfo; backend?: string }) => void;
}
export declare const AutoTokenizer: {
  from_pretrained(srcOrUrl: string | Uint8Array | ArrayBuffer | ParsedModel, opt?: PretrainedOptions): Promise<{
    vocab_size: number;
    sp: Record<string, number>;
    encode(s: string): number[];
    decode(ids: number[]): string;
    apply_chat_template(messages: ChatMessage[], opt?: { tokenize?: boolean }): number[] | string;
  }>;
};
export declare const AutoModelForCausalLM: {
  from_pretrained(srcOrUrl: string | Uint8Array | ArrayBuffer | ParsedModel, opt?: PretrainedOptions): Promise<{
    engine: NanoEngine;
    info(): ModelInfo;
    backend(): string;
    generate(input: string | ChatMessage[] | number[] | Int32Array | Uint32Array, opt?: { max_new_tokens?: number; max_tokens?: number; do_sample?: boolean; temperature?: number; top_k?: number; top_p?: number; repetition_penalty?: number; seed?: number; stop?: string | string[]; images?: unknown[]; tools?: unknown[]; response_format?: unknown; signal?: AbortSignal; streamer?: TextStreamer }): Promise<string>;
    dispose(): void;
  }>;
};
export type PipelineTask = 'text-generation' | 'image-text-to-text' | 'feature-extraction' | 'zero-shot-classification' | 'sentiment-analysis' | 'text-classification' | 'question-answering' | 'summarization';
export declare function pipeline(task: PipelineTask, modelSrc: string | Uint8Array | ArrayBuffer | ParsedModel, opt?: PretrainedOptions): Promise<((...args: unknown[]) => Promise<unknown>) & { task: PipelineTask; engine: NanoEngine; info(): ModelInfo; backend(): string; dispose(): void }>;
export declare function createMcpClient(opts?: { endpoint?: string; url?: string; headers?: Record<string, string>; timeoutMs?: number; transport?: (req: Record<string, unknown>) => Promise<Record<string, unknown> | null> }): {
  initialize(): Promise<Record<string, unknown> | null>;
  listTools(): Promise<Array<{ name: string; description?: string; inputSchema?: Record<string, unknown> }>>;
  callTool(name: string, args?: Record<string, unknown>): Promise<Record<string, unknown> | null>;
  sendRpc(method: string, params?: Record<string, unknown>): Promise<Record<string, unknown> | null>;
  createServerHandler(engine?: NanoEngine | null, extraTools?: Record<string, { description?: string; inputSchema?: Record<string, unknown>; handler: (args: Record<string, unknown>) => unknown }>): (msg: string | Record<string, unknown>) => Promise<Record<string, unknown> | null>;
};
export declare function runner(opts?: { src?: string; worker?: boolean; hiMs?: number }): Record<string, unknown>;
export declare function crc32(u8: Uint8Array): number;
export declare function h2f(h: number): number;
export declare function f2h(v: number): number;
export declare function bf2f(h: number): number;
export declare function f2bf(v: number): number;

declare const NanoJSLLM: Record<string, unknown>;
export default NanoJSLLM;

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiI3ODA0NzhmYWFhYmVlMDI5NzE2OGU5NThkMzJlYzUwNSIsImNvbnRlbnRfc2hhMjU2IjoiODEwODRhMGViNDNhNDZjZGVlOGQyNGE3OGM3NjZlMTY5ZTJmY2ZiYjFjNTMxMmI1OTc3NDRkMTBlMmY1YjAxMCIsImZpbGUiOiJpbmRleC5kLnRzIiwiZm9ybWF0IjoibmFub2pzbGxtLXByb3ZlbmFuY2UtdjEiLCJwdWJsaWNfa2V5IjoiZDE1ZmUwMGJlZWMwZGNiZDRkNTllNGViNjc2ZThhNzFmNGVlODgyODkxZGNiNWI3OWNmOWVkYTliYzkzMmNiNiIsInNpZ25hdHVyZSI6ImE1N2YzNDgyY2UzZjU5NzMxZjkxNTk0ODZhMDQ0YzFlZTRkM2MyYjJiNDI0ZjgyOTc1YjM3ZmFlMjE5YjRkMzlhOGZmZWQyOGQ3ZTY2ZmYwOTI5YjFjZWFjNzYxNTA5YTI0ODdhZGFhM2FjZDg0NTgzOWIzZDk0YjYxNmQxOTBiIn0 */
