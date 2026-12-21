import initWasm, { LaminarWebEngine } from './pkg/laminar_web_infer.js?v=6';
import {
  TOOL_DEFINITIONS,
  buildSystemPrompt,
  executeTool,
  extractToolCalls,
} from './tools.js';

const DEFAULT_HF_BASE =
  'https://huggingface.co/hxyulin/laminar-lm-458m-agent/resolve/main/webgpu';
const CACHE_NAME = 'laminar-lm-458m-agent-webgpu-v1';
const MAX_SEQ = 1536;

const params = new URLSearchParams(window.location.search);
const WEIGHTS_BASE = (params.get('weights') || DEFAULT_HF_BASE).replace(/\/$/, '');

const el = {
  statusDot: document.getElementById('status-dot'),
  statusText: document.getElementById('status-text'),
  progressBar: document.getElementById('progress-bar'),
  progressDetail: document.getElementById('progress-detail'),
  loadBtn: document.getElementById('load-btn'),
  clearCacheBtn: document.getElementById('clear-cache-btn'),
  backendSelect: document.getElementById('backend-select'),
  tempSlider: document.getElementById('temp-slider'),
  tempVal: document.getElementById('temp-val'),
  maxTokSlider: document.getElementById('max-tok-slider'),
  maxTokVal: document.getElementById('max-tok-val'),
  toolList: document.getElementById('tool-list'),
  autoNarrowTools: document.getElementById('auto-narrow-tools'),
  telBackend: document.getElementById('tel-backend'),
  telPrefill: document.getElementById('tel-prefill'),
  telDecode: document.getElementById('tel-decode'),
  telCtx: document.getElementById('tel-ctx'),
  messages: document.getElementById('messages'),
  welcome: document.getElementById('welcome'),
  chatForm: document.getElementById('chat-form'),
  promptInput: document.getElementById('prompt-input'),
  sendBtn: document.getElementById('send-btn'),
  stopBtn: document.getElementById('stop-btn'),
  resetChatBtn: document.getElementById('reset-chat-btn'),
};

let engine = null;
let isGenerating = false;
let stopRequested = false;
let history = [];
let cachedKvTokens = [];
let pendingPrompt = null;
let decodeChunkSize = 4;
const enabledTools = new Set(TOOL_DEFINITIONS.map((t) => t.name));

// Render sidebar tool checkboxes
for (const t of TOOL_DEFINITIONS) {
  const lbl = document.createElement('label');
  lbl.className = 'tool-toggle';
  lbl.innerHTML = `<input type="checkbox" checked data-tool="${t.name}" /> <code>${t.name}</code>`;
  lbl.querySelector('input').addEventListener('change', (ev) => {
    if (ev.target.checked) enabledTools.add(t.name);
    else enabledTools.delete(t.name);
  });
  el.toolList.appendChild(lbl);
}

el.tempSlider.addEventListener('input', () => {
  const v = parseFloat(el.tempSlider.value);
  el.tempVal.textContent = v <= 0.001 ? '0.00 (greedy)' : v.toFixed(2);
});
el.maxTokSlider.addEventListener('input', () => {
  el.maxTokVal.textContent = el.maxTokSlider.value;
});

function setStatus(kind, text) {
  el.statusDot.className = `dot ${kind}`;
  el.statusText.textContent = text;
}

async function fetchCachedBytes(url, onChunk) {
  let cache = null;
  try {
    if ('caches' in window) cache = await caches.open(CACHE_NAME);
  } catch {
    cache = null;
  }

  if (cache) {
    const cached = await cache.match(url);
    if (cached) {
      const buf = new Uint8Array(await cached.arrayBuffer());
      if (onChunk) onChunk(buf.byteLength, true);
      return buf;
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
  const reader = resp.body.getReader();
  const chunks = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.byteLength;
    if (onChunk) onChunk(value.byteLength, false);
  }
  const merged = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }

  if (cache) {
    try {
      await cache.put(url, new Response(merged, { headers: { 'Content-Type': 'application/octet-stream' } }));
    } catch {
      // ignore quota errors
    }
  }
  return merged;
}

async function loadModel() {
  if (isGenerating) return;
  el.loadBtn.disabled = true;
  el.sendBtn.disabled = true;
  setStatus('loading', 'Initializing Rust/WASM...');
  el.progressBar.style.width = '2%';

  try {
    await initWasm({ module_or_path: './pkg/laminar_web_infer_bg.wasm?v=6' });

    setStatus('loading', 'Fetching manifest & tokenizer...');
    const manifestBytes = await fetchCachedBytes(`${WEIGHTS_BASE}/manifest.json`);
    const tokenizerBytes = await fetchCachedBytes(`${WEIGHTS_BASE}/tokenizer.json`);
    const manifestJson = new TextDecoder().decode(manifestBytes);
    const tokenizerJson = new TextDecoder().decode(tokenizerBytes);
    const manifest = JSON.parse(manifestJson);

    const totalBytes = manifest.totalBytes || 277000000;
    let loadedBytes = 0;
    const shards = [];

    for (let i = 0; i < manifest.shards.length; i++) {
      const sh = manifest.shards[i];
      setStatus('loading', `Downloading shard ${i + 1}/${manifest.shards.length}...`);
      const bytes = await fetchCachedBytes(`${WEIGHTS_BASE}/${sh.file}`, (delta, fromCache) => {
        loadedBytes += delta;
        const pct = Math.min(96, Math.round((loadedBytes / totalBytes) * 94) + 2);
        el.progressBar.style.width = `${pct}%`;
        el.progressDetail.textContent = `${(loadedBytes / 1048576).toFixed(1)} / ${(totalBytes / 1048576).toFixed(1)} MB ${fromCache ? '(cached)' : '(streaming)'}`;
      });
      shards.push(bytes);
    }

    setStatus('loading', 'Compiling Laminar GPU shaders...');
    el.progressBar.style.width = '98%';
    const pref = el.backendSelect.value;
    engine = await LaminarWebEngine.create(
      manifestJson,
      tokenizerJson,
      shards[0],
      shards[1],
      shards[2],
      shards[3],
      pref,
      MAX_SEQ,
    );

    const bname = engine.backend_name();
    cachedKvTokens = [];
    el.telBackend.textContent = bname;
    el.progressBar.style.width = '100%';
    el.progressDetail.textContent = `Ready · ${bname}`;
    setStatus('ready', 'Model Ready');
    el.loadBtn.textContent = 'Reload Backend';
    el.loadBtn.disabled = false;
    el.sendBtn.disabled = false;

    // Quick GPU vs mapAsync diagnostic -> auto-picks chain chunk size (16 on Firefox 100ms poll, 4 on Chrome!)
    window.laminarBench = async () => {
      const raw = await engine.bench_breakdown();
      const [emptyStr, diag] = raw.split('|');
      console.log(`[laminar-lm] diag: ${diag}`);
      el.progressDetail.textContent = diag;
      return { emptyMs: parseFloat(emptyStr), diag };
    };
    try {
      const raw = await engine.bench_breakdown();
      const idx = raw.indexOf('|');
      const emptyMs = parseFloat(raw.slice(0, idx)) || 0;
      const diag = raw.slice(idx + 1);
      // Firefox has hardcoded 100ms WebGPU mapAsync polling -> chain 16 tokens per mapAsync!
      decodeChunkSize = emptyMs > 20 ? 16 : 4;
      console.log(`[laminar-lm] diag: ${diag} | auto_chain=${decodeChunkSize}`);
      el.telBackend.title = `${diag} (chain=${decodeChunkSize})`;
      el.progressDetail.textContent = `${diag} · chain=${decodeChunkSize}`;
    } catch (e) {
      console.warn('[laminar-lm] diag failed:', e);
    }

    if (pendingPrompt) {
      const p = pendingPrompt;
      pendingPrompt = null;
      await sendUserMessage(p);
    }
  } catch (err) {
    console.error(err);
    setStatus('error', 'Load failed');
    el.progressDetail.textContent = String(err?.message || err);
    el.loadBtn.disabled = false;
  }
}

el.loadBtn.addEventListener('click', loadModel);

el.clearCacheBtn.addEventListener('click', async () => {
  if ('caches' in window) {
    await caches.delete(CACHE_NAME);
    el.progressDetail.textContent = 'Browser weight cache cleared.';
    el.progressBar.style.width = '0%';
  }
});

function appendMessage(role, initialHtml = '') {
  if (el.welcome) el.welcome.style.display = 'none';
  const wrap = document.createElement('div');
  wrap.className = `msg ${role}`;
  wrap.innerHTML = `<div class="msg-role">${role}</div><div class="msg-bubble">${initialHtml}</div>`;
  el.messages.appendChild(wrap);
  el.messages.scrollTop = el.messages.scrollHeight;
  return wrap.querySelector('.msg-bubble');
}

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function renderAssistantText(bubble, rawText, toolCardsHtml = '') {
  let thinkHtml = '';
  let body = rawText;

  const thinkFull = rawText.match(/<\|think\|>([\s\S]*?)<\/\|think\|>/);
  if (thinkFull) {
    thinkHtml = `<details class="think-box"><summary>Reasoning (&lt;|think|&gt;)</summary><div class="think-body">${escapeHtml(thinkFull[1].trim())}</div></details>`;
    body = rawText.replace(thinkFull[0], '').trim();
  } else if (rawText.includes('<|think|>')) {
    const partial = rawText.split('<|think|>')[1];
    thinkHtml = `<details class="think-box" open><summary>Reasoning...</summary><div class="think-body">${escapeHtml(partial.trim())}</div></details>`;
    body = '';
  }

  // Hide raw <tool_call> tags when we render dedicated tool cards
  const cleaned = body.replace(/<tool_call>[\s\S]*?<\/tool_call>/g, '').trim();
  bubble.innerHTML = `${thinkHtml}${toolCardsHtml}${cleaned ? `<div>${escapeHtml(cleaned)}</div>` : ''}`;
  el.messages.scrollTop = el.messages.scrollHeight;
}

async function generateOneTurn(messagesForModel, bubble, existingToolHtml = '') {
  const maxNew = parseInt(el.maxTokSlider.value, 10) || 192;
  const temp = parseFloat(el.tempSlider.value) || 0.0;

  const promptIds = engine.encode_chat_prompt(JSON.stringify(messagesForModel), MAX_SEQ - maxNew - 8);
  const stopSet = new Set(Array.from(engine.stop_token_ids()));

  // Siphon-style longest-common-prefix KV cache reuse across chat turns and tool rounds!
  let lcp = 0;
  const maxLcp = Math.min(cachedKvTokens.length, Math.max(promptIds.length - 1, 0), engine.pos());
  while (lcp < maxLcp && cachedKvTokens[lcp] === promptIds[lcp]) {
    lcp += 1;
  }
  engine.truncate_pos(lcp);

  // Prefill ONLY the uncached delta prompt tokens (in 16-token batched CommandEncoders)
  const tPrefill0 = performance.now();
  let lastYield = tPrefill0;
  const prefillEnd = Math.max(promptIds.length - 1, 0);
  const newPrefillCount = Math.max(prefillEnd - lcp, 0);
  for (let i = lcp; i < prefillEnd; i += 16) {
    if (stopRequested) {
      cachedKvTokens = [];
      engine.reset();
      return '';
    }
    const end = Math.min(i + 16, prefillEnd);
    await engine.prefill_tokens(promptIds.subarray(i, end));
    if (performance.now() - lastYield > 40) {
      el.telCtx.textContent = `${end} / ${MAX_SEQ}`;
      await new Promise((r) => requestAnimationFrame(r));
      lastYield = performance.now();
    }
  }

  // Decode loop: greedy WebGPU chains `decodeChunkSize` tokens per mapAsync (with Firefox queue-kick!)
  const genIds = [];
  let curTok = promptIds[promptIds.length - 1];
  let seed = BigInt(Date.now());
  const isAsyncGpu = engine.backend_name().startsWith('WebGPU');
  const useChain = isAsyncGpu && temp <= 1e-5;

  // First token drains the prefill queue -> measure true prefill and steady-state decode separately!
  seed += 1n;
  const firstTok = await engine.step_sample(curTok, temp, 40, 0.9, seed);
  const tPrefill1 = performance.now();
  const actualPrefillToks = newPrefillCount + 1;
  const prefillTps = (actualPrefillToks / Math.max((tPrefill1 - tPrefill0) / 1000, 1e-4)).toFixed(1);
  el.telPrefill.textContent = lcp > 0 ? `${prefillTps} tok/s (${lcp} cached)` : `${prefillTps} tok/s`;

  if (!stopSet.has(firstTok) && !stopRequested) {
    genIds.push(firstTok);
    curTok = firstTok;
    renderAssistantText(bubble, engine.decode_tokens(new Uint32Array(genIds)), existingToolHtml);
    el.telCtx.textContent = `${engine.pos()} / ${MAX_SEQ}`;

    const tDec0 = performance.now();
    let lastPaint = tDec0;
    let totalGpuMs = 0;
    let totalUiMs = 0;

    while (genIds.length < maxNew && !stopRequested) {
      const remaining = maxNew - genIds.length;
      const tStep0 = performance.now();
      let chunk;
      if (useChain && remaining > 1) {
        const k = Math.min(decodeChunkSize, remaining);
        chunk = Array.from(await engine.step_greedy_chunk(curTok, k));
      } else {
        seed += 1n;
        chunk = [await engine.step_sample(curTok, temp, 40, 0.9, seed)];
      }
      const tStep1 = performance.now();
      totalGpuMs += tStep1 - tStep0;

      let stopped = false;
      for (let j = 0; j < chunk.length; j++) {
        const tok = chunk[j];
        if (stopSet.has(tok)) {
          const unused = chunk.length - 1 - j;
          if (unused > 0) engine.rewind_pos(unused);
          stopped = true;
          break;
        }
        genIds.push(tok);
        curTok = tok;
      }
      if (stopped) break;

      if (tStep1 - lastPaint > 40 || useChain) {
        const tUi0 = performance.now();
        const elapsed = (tStep1 - tDec0) / 1000;
        el.telDecode.textContent = `${((genIds.length - 1) / Math.max(elapsed, 1e-4)).toFixed(1)} tok/s`;
        el.telCtx.textContent = `${engine.pos()} / ${MAX_SEQ}`;
        const text = engine.decode_tokens(new Uint32Array(genIds));
        renderAssistantText(bubble, text, existingToolHtml);
        if (!isAsyncGpu) {
          await new Promise((r) => requestAnimationFrame(r));
        }
        const tUi1 = performance.now();
        totalUiMs += tUi1 - tUi0;
        lastPaint = tUi1;
      }
    }
    const decToks = Math.max(genIds.length - 1, 1);
    const totalDecMs = performance.now() - tDec0;
    const decTps = (decToks / Math.max(totalDecMs / 1000, 1e-4)).toFixed(1);
    el.telDecode.textContent = `${decTps} tok/s`;
    el.telDecode.title = `avg GPU+sync: ${(totalGpuMs / decToks).toFixed(1)} ms/tok | UI: ${(totalUiMs / decToks).toFixed(1)} ms/tok | chain=${useChain ? decodeChunkSize : 1}`;
    el.telCtx.textContent = `${engine.pos()} / ${MAX_SEQ}`;
    console.log(
      `[laminar-lm] prefill=${prefillTps} tok/s (${actualPrefillToks} new, ${lcp} cached / ${promptIds.length} tok) | decode=${decTps} tok/s (${decToks} tok, avg=${(totalGpuMs / decToks).toFixed(1)}ms/tok, ui=${(totalUiMs / decToks).toFixed(1)}ms/tok, chain=${useChain ? decodeChunkSize : 1}, pos=${engine.pos()})`,
    );
    renderAssistantText(bubble, engine.decode_tokens(new Uint32Array(genIds)), existingToolHtml);
  }

  // Record exact token sequence currently resident in GPU KV cache (up to `engine.pos()`)
  cachedKvTokens = Array.from(promptIds).concat(genIds).slice(0, engine.pos());
  return engine.decode_tokens(new Uint32Array(genIds)).trim();
}

async function sendUserMessage(text) {
  const clean = text.trim();
  if (!clean || isGenerating) return;
  if (!engine) {
    pendingPrompt = clean;
    await loadModel();
    return;
  }

  isGenerating = true;
  stopRequested = false;
  el.sendBtn.disabled = true;
  el.stopBtn.style.display = 'inline-flex';
  el.promptInput.value = '';

  appendMessage('user', escapeHtml(clean));
  history.push({ role: 'user', content: clean });

  const bubble = appendMessage('assistant', '<span class="mono-sm">Prefilling prompt...</span>');

  try {
    let toolCardsHtml = '';
    const MAX_TOOL_ROUNDS = 3;

    for (let round = 0; round < MAX_TOOL_ROUNDS; round++) {
      const autoNarrow = el.autoNarrowTools ? el.autoNarrowTools.checked : true;
      const fullMsgs = [
        { role: 'system', content: buildSystemPrompt(enabledTools, clean, autoNarrow) },
        ...history,
      ];
      const outText = await generateOneTurn(fullMsgs, bubble, toolCardsHtml);
      history.push({ role: 'assistant', content: outText });

      const calls = extractToolCalls(outText);
      if (calls.length === 0 || stopRequested) {
        renderAssistantText(bubble, outText, toolCardsHtml);
        break;
      }

      // Execute each requested tool live in the browser!
      const results = [];
      for (const call of calls) {
        toolCardsHtml += `<div class="tool-card"><div class="tool-card-hdr">⚡ Tool Call: ${escapeHtml(call.name)}</div><pre>${escapeHtml(JSON.stringify(call.arguments, null, 2))}</pre>`;
        renderAssistantText(bubble, '', toolCardsHtml + '<div class="mono-sm">Running tool...</div></div>');
        const res = await executeTool(call);
        results.push({ name: call.name, result: res });
        toolCardsHtml += `<div class="mono-sm" style="margin-top:6px;">Result:</div><pre>${escapeHtml(JSON.stringify(res, null, 2))}</pre></div>`;
        renderAssistantText(bubble, '', toolCardsHtml);
      }

      const payload = results.length === 1 ? JSON.stringify(results[0].result) : JSON.stringify(results);
      history.push({ role: 'tool', content: payload });
    }
  } catch (err) {
    console.error(err);
    bubble.innerHTML += `<div style="color:var(--danger);margin-top:8px;">Error: ${escapeHtml(err?.message || err)}</div>`;
  } finally {
    isGenerating = false;
    stopRequested = false;
    el.sendBtn.disabled = false;
    el.stopBtn.style.display = 'none';
  }
}

el.chatForm.addEventListener('submit', (ev) => {
  ev.preventDefault();
  sendUserMessage(el.promptInput.value);
});

el.promptInput.addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter' && !ev.shiftKey) {
    ev.preventDefault();
    sendUserMessage(el.promptInput.value);
  }
});

el.stopBtn.addEventListener('click', () => {
  stopRequested = true;
});

el.resetChatBtn.addEventListener('click', () => {
  if (isGenerating) return;
  history = [];
  cachedKvTokens = [];
  if (engine) engine.reset();
  el.messages.innerHTML = '';
  if (el.welcome) {
    el.welcome.style.display = 'block';
    el.messages.appendChild(el.welcome);
  }
  el.telCtx.textContent = `0 / ${MAX_SEQ}`;
});

document.querySelectorAll('.preset').forEach((btn) => {
  btn.addEventListener('click', () => {
    const p = btn.getAttribute('data-prompt');
    if (p) sendUserMessage(p);
  });
});
