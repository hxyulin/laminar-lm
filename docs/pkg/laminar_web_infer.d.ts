/* tslint:disable */
/* eslint-disable */

export class LaminarWebEngine {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    backend_name(): string;
    static create(manifest_json: string, tokenizer_json: string, shard0: Uint8Array | number[], shard1: Uint8Array | number[], shard2: Uint8Array | number[], shard3: Uint8Array | number[], preferred_backend: string, max_seq: number): Promise<LaminarWebEngine>;
    decode_tokens(ids: Uint32Array | number[]): string;
    encode_chat_prompt(messages_json: string, max_prompt_len: number): Uint32Array;
    pos(): number;
    prefill_token(tok_id: number): Promise<void>;
    reset(): void;
    step_sample(tok_id: number, temperature: number, top_k: number, top_p: number, seed: bigint): Promise<number>;
    stop_token_ids(): Uint32Array;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_laminarwebengine_free: (a: number, b: number) => void;
    readonly laminarwebengine_backend_name: (a: number) => [number, number];
    readonly laminarwebengine_create: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number) => any;
    readonly laminarwebengine_decode_tokens: (a: number, b: number, c: number) => [number, number];
    readonly laminarwebengine_encode_chat_prompt: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly laminarwebengine_pos: (a: number) => number;
    readonly laminarwebengine_prefill_token: (a: number, b: number) => any;
    readonly laminarwebengine_reset: (a: number) => void;
    readonly laminarwebengine_step_sample: (a: number, b: number, c: number, d: number, e: number, f: bigint) => any;
    readonly laminarwebengine_stop_token_ids: (a: number) => [number, number];
    readonly wasm_bindgen_ebeed6771fa8826e___convert__closures_____invoke___js_sys_e6c6e47914942663___Function_fn_wasm_bindgen_ebeed6771fa8826e___JsValue_____wasm_bindgen_ebeed6771fa8826e___sys__Undefined___js_sys_e6c6e47914942663___Function_fn_wasm_bindgen_ebeed6771fa8826e___JsValue_____wasm_bindgen_ebeed6771fa8826e___sys__Undefined_______true_: (a: number, b: number, c: any, d: any) => void;
    readonly wasm_bindgen_ebeed6771fa8826e___convert__closures_____invoke___wasm_bindgen_ebeed6771fa8826e___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_ebeed6771fa8826e___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_ebeed6771fa8826e___convert__closures_____invoke___wasm_bindgen_ebeed6771fa8826e___JsValue______true_: (a: number, b: number, c: any) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_destroy_closure: (a: number, b: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
