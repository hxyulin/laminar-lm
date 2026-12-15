#!/usr/bin/env python3
"""
Lightweight local streaming Web Chat UI for Autoresearch Lab checkpoints.

Wraps `rust-infer --serve-stdio` (native Apple Silicon Metal / CPU Candle engine)
with Server-Sent Events (SSE) token streaming and zero external Python dependencies.

Usage:
    python3 chat_server.py --ckpt runs/v33_460m_vrx0_muonh_jepa_final_sft --port 8787
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Autoresearch Lab — v33 (458M) Local Chat</title>
<style>
  :root {
    --bg: #0b0d12;
    --panel: #121620;
    --panel-2: #181e2c;
    --border: #242c3d;
    --text: #e6ebf5;
    --muted: #8b96ad;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --green: #22c55e;
    --user-bg: #1d2b45;
    --asst-bg: #141926;
    --code-bg: #0a0d14;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; background: var(--bg); color: var(--text); font-family: var(--sans); }
  .app { display: flex; flex-direction: column; height: 100%; max-width: 960px; margin: 0 auto; }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 14px 18px; border-bottom: 1px solid var(--border); background: var(--panel);
  }
  .title-wrap h1 { font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .badge {
    font-size: 11px; font-family: var(--mono); padding: 2px 7px; border-radius: 999px;
    background: rgba(59,130,246,0.16); color: #93c5fd; border: 1px solid rgba(59,130,246,0.35);
  }
  .meta-line { font-size: 11px; color: var(--muted); font-family: var(--mono); margin-top: 3px; }
  .header-actions { display: flex; align-items: center; gap: 8px; }
  .btn {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    padding: 6px 11px; border-radius: 7px; font-size: 12px; cursor: pointer; font-weight: 500;
  }
  .btn:hover { border-color: #3b4760; background: #1e2638; }
  .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .btn-primary:hover { background: var(--accent-hover); }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }

  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 14px;
    padding: 10px 18px; border-bottom: 1px solid var(--border); background: #0f131c;
    font-size: 12px; color: var(--muted);
  }
  .ctrl { display: flex; align-items: center; gap: 6px; }
  .ctrl input[type="range"] { width: 84px; accent-color: var(--accent); }
  .ctrl input[type="text"] {
    background: var(--panel-2); border: 1px solid var(--border); color: var(--text);
    padding: 4px 8px; border-radius: 6px; font-size: 12px; width: 230px;
  }
  .ctx-bar-wrap { margin-left: auto; display: flex; align-items: center; gap: 8px; font-family: var(--mono); font-size: 11px; }
  .ctx-bar { width: 80px; height: 6px; background: var(--panel-2); border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .ctx-fill { height: 100%; width: 0%; background: var(--accent); transition: width 0.2s ease; }

  #chat {
    flex: 1; overflow-y: auto; padding: 20px 18px; display: flex; flex-direction: column; gap: 14px;
  }
  .empty {
    margin: auto; text-align: center; max-width: 520px; color: var(--muted);
  }
  .empty h2 { color: var(--text); font-size: 17px; margin-bottom: 8px; }
  .empty p { font-size: 13px; margin-bottom: 16px; line-height: 1.5; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }
  .chip {
    background: var(--panel); border: 1px solid var(--border); color: var(--text);
    padding: 7px 11px; border-radius: 999px; font-size: 12px; cursor: pointer;
  }
  .chip:hover { border-color: var(--accent); background: var(--panel-2); }

  .msg {
    max-width: 85%; padding: 12px 15px; border-radius: 12px; font-size: 14px; line-height: 1.55;
    border: 1px solid var(--border); white-space: pre-wrap; word-break: break-word;
  }
  .msg.user { align-self: flex-end; background: var(--user-bg); border-color: #2b4269; }
  .msg.assistant { align-self: flex-start; background: var(--asst-bg); }
  .msg-role { font-size: 10px; font-family: var(--mono); text-transform: uppercase; color: var(--muted); margin-bottom: 5px; }
  .msg-stats { font-size: 11px; font-family: var(--mono); color: var(--muted); margin-top: 8px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.06); }
  .msg pre {
    background: var(--code-bg); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; overflow-x: auto; margin: 8px 0; font-family: var(--mono); font-size: 12.5px;
  }
  .msg code { font-family: var(--mono); font-size: 12.5px; background: rgba(255,255,255,0.07); padding: 1px 4px; border-radius: 4px; }
  .msg pre code { background: none; padding: 0; }

  footer {
    padding: 12px 18px 16px; border-top: 1px solid var(--border); background: var(--panel);
  }
  .input-row { display: flex; gap: 10px; align-items: flex-end; }
  textarea {
    flex: 1; resize: none; min-height: 44px; max-height: 160px; padding: 10px 13px;
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; font-family: var(--sans); font-size: 14px; line-height: 1.4;
    outline: none;
  }
  textarea:focus { border-color: var(--accent); }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="title-wrap">
      <h1>Autoresearch Lab <span class="badge" id="modelBadge">loading...</span></h1>
      <div class="meta-line" id="metaLine">Connecting to native Rust/Candle Metal backend...</div>
    </div>
    <div class="header-actions">
      <button class="btn" id="resetBtn" title="Reset KV-cache & conversation">Reset Chat</button>
    </div>
  </header>

  <div class="controls">
    <label class="ctrl">Temp <input id="temp" type="range" min="0" max="1.3" step="0.05" value="0.7" /><span id="tempVal">0.70</span></label>
    <label class="ctrl">Top-K <input id="topk" type="range" min="0" max="100" step="5" value="40" /><span id="topkVal">40</span></label>
    <label class="ctrl">Max Tok <input id="maxtok" type="range" min="64" max="1024" step="64" value="384" /><span id="maxtokVal">384</span></label>
    <label class="ctrl">System <input id="sysPrompt" type="text" placeholder="Optional system prompt..." value="You are a helpful, concise assistant." /></label>
    <div class="ctx-bar-wrap">
      <span id="ctxLabel">0 / 2048</span>
      <div class="ctx-bar"><div class="ctx-fill" id="ctxFill"></div></div>
    </div>
  </div>

  <main id="chat">
    <div class="empty" id="emptyState">
      <h2>v33_460m_vrx0_muonh_jepa_final_sft</h2>
      <p>458M dense Transformer (Value-Residual + x0-Skip + MuonH + VICReg JEPA) trained on 3.17B tokens in 9.33h on 1x RTX 5090, running locally on Apple Silicon Metal with persistent KV-cache.</p>
      <div class="chips">
        <button class="chip" data-p="Explain how gradient descent works in simple terms.">Explain gradient descent</button>
        <button class="chip" data-p="Write a short Python function to check if a string is a palindrome.">Python palindrome function</button>
        <button class="chip" data-p="Give me 3 fun facts about octopuses.">Fun facts about octopuses</button>
        <button class="chip" data-p="Compare TCP and UDP in a short bullet list.">Compare TCP vs UDP</button>
      </div>
    </div>
  </main>

  <footer>
    <div class="input-row">
      <textarea id="input" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter for newline)"></textarea>
      <button class="btn btn-primary" id="sendBtn">Send</button>
    </div>
  </footer>
</div>

<script>
const chatEl = document.getElementById("chat");
const emptyEl = document.getElementById("emptyState");
const inputEl = document.getElementById("input");
const sendBtn = document.getElementById("sendBtn");
const resetBtn = document.getElementById("resetBtn");
const tempEl = document.getElementById("temp");
const topkEl = document.getElementById("topk");
const maxtokEl = document.getElementById("maxtok");
const sysEl = document.getElementById("sysPrompt");
let busy = false;

tempEl.oninput = () => document.getElementById("tempVal").textContent = Number(tempEl.value).toFixed(2);
topkEl.oninput = () => document.getElementById("topkVal").textContent = topkEl.value;
maxtokEl.oninput = () => document.getElementById("maxtokVal").textContent = maxtokEl.value;

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
function renderMarkdownLite(raw) {
  const parts = raw.split(/(```[\s\S]*?```)/g);
  return parts.map(p => {
    if (p.startsWith("```") && p.endsWith("```")) {
      const inner = p.slice(3, -3).replace(/^[a-zA-Z0-9_+-]+\n/, "");
      return `<pre><code>${escapeHtml(inner)}</code></pre>`;
    }
    return escapeHtml(p).replace(/`([^`]+)`/g, "<code>$1</code>");
  }).join("");
}

function updateCtx(pos, max) {
  document.getElementById("ctxLabel").textContent = `${pos} / ${max}`;
  const pct = Math.min(100, Math.round((pos / Math.max(1, max)) * 100));
  document.getElementById("ctxFill").style.width = pct + "%";
}

function addMsg(role, text) {
  if (emptyEl) emptyEl.style.display = "none";
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.innerHTML = `<div class="msg-role">${role}</div><div class="msg-body"></div><div class="msg-stats" style="display:none"></div>`;
  div.querySelector(".msg-body").innerHTML = renderMarkdownLite(text);
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
  return div;
}

async function fetchStatus() {
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    document.getElementById("modelBadge").textContent = s.ckpt_name || "v33-458M";
    document.getElementById("metaLine").textContent =
      `${s.device} | ${s.dtype} | ${s.n_layer}L/${s.n_embd}d (${s.n_head}H/${s.n_kv_head}kv) | ctx=${s.seq_len} | loaded in ${s.load_ms}ms`;
    updateCtx(s.ctx_pos || 0, s.seq_len || 2048);
  } catch (e) {
    document.getElementById("metaLine").textContent = "Backend error: " + e;
  }
}

async function sendMessage(textOverride) {
  const msg = (textOverride ?? inputEl.value).trim();
  if (!msg || busy) return;
  busy = true;
  sendBtn.disabled = true;
  inputEl.value = "";
  inputEl.style.height = "auto";

  addMsg("user", msg);
  const asstEl = addMsg("assistant", "");
  const bodyEl = asstEl.querySelector(".msg-body");
  const statsEl = asstEl.querySelector(".msg-stats");
  let full = "";

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: msg,
        system: sysEl.value,
        temperature: Number(tempEl.value),
        top_k: Number(topkEl.value),
        max_tokens: Number(maxtokEl.value),
      }),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.type === "token") {
          full += ev.text;
          bodyEl.innerHTML = renderMarkdownLite(full);
          chatEl.scrollTop = chatEl.scrollHeight;
        } else if (ev.type === "done") {
          updateCtx(ev.ctx_pos, ev.ctx_max);
          statsEl.style.display = "block";
          const pfx = (ev.prefix_cached_tok > 0)
            ? ` | prefix hit ${ev.prefix_cached_tok}/${ev.prompt_tok} tok`
            : "";
          statsEl.textContent =
            `${ev.decode_tok} tok @ ${ev.tok_per_s} tok/s | prefill ${ev.prefill_tok} tok (${ev.prefill_ms}ms)${pfx} | ctx ${ev.ctx_pos}/${ev.ctx_max}` +
            (ev.ctx_reset ? " [ctx auto-reset]" : "");
        } else if (ev.type === "error") {
          bodyEl.textContent = "Error: " + ev.message;
        }
      }
    }
  } catch (e) {
    bodyEl.textContent = "Request failed: " + e;
  } finally {
    busy = false;
    sendBtn.disabled = false;
    inputEl.focus();
  }
}

resetBtn.onclick = async () => {
  if (busy) return;
  await fetch("/api/reset", { method: "POST" });
  chatEl.innerHTML = "";
  if (emptyEl) {
    emptyEl.style.display = "block";
    chatEl.appendChild(emptyEl);
  }
  updateCtx(0, 2048);
};

sendBtn.onclick = () => sendMessage();
inputEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});
inputEl.addEventListener("input", () => {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(160, inputEl.scrollHeight) + "px";
});
document.querySelectorAll(".chip").forEach(btn => {
  btn.onclick = () => sendMessage(btn.dataset.p);
});

fetchStatus();
</script>
</body>
</html>
"""


class RustInferBackend:
    """Manages a persistent `rust-infer --serve-stdio` child process with lock-serialized requests."""

    def __init__(self, binary: Path, ckpt: Path, dtype: str = "f16", cpu: bool = False):
        cmd = [str(binary), "--ckpt", str(ckpt), "--dtype", dtype, "--serve-stdio"]
        if cpu:
            cmd.append("--cpu")
        self.ckpt = ckpt
        self.lock = threading.Lock()
        self.ctx_pos = 0
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            raise RuntimeError("rust-infer exited before sending ready handshake")
        self.info = json.loads(ready_line)
        self.info["ckpt_name"] = ckpt.name

    def reset(self) -> dict:
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps({"cmd": "reset"}) + "\n")
            self.proc.stdin.flush()
            resp = json.loads(self.proc.stdout.readline())
            self.ctx_pos = resp.get("ctx_pos", 0)
            return resp

    def stream_chat(self, payload: dict):
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            req = {
                "cmd": "chat",
                "message": payload.get("message", ""),
                "system": payload.get("system", ""),
                "temperature": payload.get("temperature", 0.7),
                "top_k": payload.get("top_k", 40),
                "max_tokens": payload.get("max_tokens", 384),
            }
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    yield {"type": "error", "message": "backend terminated unexpectedly"}
                    break
                ev = json.loads(line)
                if ev.get("type") == "done":
                    self.ctx_pos = ev.get("ctx_pos", self.ctx_pos)
                yield ev
                if ev.get("type") in ("done", "error"):
                    break


def make_handler(backend: RustInferBackend):
    class ChatHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write(f"[chat-server] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, obj: dict, status: int = 200):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/status":
                self._send_json({**backend.info, "ctx_pos": backend.ctx_pos})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if self.path == "/api/reset":
                self._send_json(backend.reset())
                return
            if self.path == "/api/chat":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for ev in backend.stream_chat(body):
                        chunk = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except BrokenPipeError:
                    pass
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return ChatHandler


class PyTorchBackend:
    """In-process PyTorch streaming backend (CUDA BF16 / MPS / CPU)."""

    def __init__(self, ckpt: Path, device_str: str = "auto"):
        import torch
        import torch.nn.functional as F
        from data.mix_config import TOKENIZER_DIR
        from data.tokenizer import MultiDomainTokenizer
        from eval.downstream import load_checkpoint

        self.torch = torch
        self.F = F
        if device_str == "auto":
            if torch.cuda.is_available():
                device_str = "cuda"
            elif torch.backends.mps.is_available():
                device_str = "mps"
            else:
                device_str = "cpu"
        self.device = torch.device(device_str)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        t0 = time.perf_counter()
        self.model, _ = load_checkpoint(str(ckpt), device=self.device)
        self.model.eval()
        self.model.cfg.use_doc_mask = False
        if self.device.type == "cuda":
            self.model = self.model.to(dtype=self.dtype)
        tok_dir = str(ckpt) if (ckpt / "tokenizer.tiktoken").exists() else TOKENIZER_DIR
        self.tok = MultiDomainTokenizer.from_directory(tok_dir)
        load_ms = round((time.perf_counter() - t0) * 1e3, 1)
        self.lock = threading.Lock()
        self.history_ids: list[int] = []
        self.ctx_pos = 0
        dev_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else self.device.type.upper()
        self.info = {
            "type": "ready",
            "device": f"PyTorch ({dev_name})",
            "dtype": str(self.dtype).replace("torch.", ""),
            "n_layer": self.model.cfg.n_layer,
            "n_embd": self.model.cfg.n_embd,
            "n_head": self.model.cfg.n_head,
            "n_kv_head": self.model.cfg.n_kv_head,
            "seq_len": self.model.cfg.seq_len,
            "load_ms": load_ms,
            "ckpt_name": ckpt.name,
        }

    def reset(self) -> dict:
        with self.lock:
            self.history_ids = []
            self.ctx_pos = 0
            return {"type": "reset", "ok": True, "ctx_pos": 0, "ctx_max": self.model.cfg.seq_len}

    def stream_chat(self, payload: dict):
        torch = self.torch
        F = self.F
        with self.lock, torch.no_grad():
            msg = (payload.get("message") or "").strip()
            sys_prompt = (payload.get("system") or "").strip()
            temp = float(payload.get("temperature", 0.7))
            top_k = int(payload.get("top_k", 40))
            max_tok = int(payload.get("max_tokens", 384))
            seq_len = self.model.cfg.seq_len

            turn_ids: list[int] = []
            if not self.history_ids:
                turn_ids.append(self.tok.bos_id)
                if sys_prompt:
                    turn_ids.append(self.tok.system_id)
                    turn_ids.extend(self.tok.encode(sys_prompt))
                    turn_ids.append(self.tok.turn_end_id)
            turn_ids.append(self.tok.user_id)
            turn_ids.extend(self.tok.encode(msg))
            turn_ids.append(self.tok.turn_end_id)
            turn_ids.append(self.tok.assistant_id)

            ctx_reset = False
            if len(self.history_ids) + len(turn_ids) + 4 >= seq_len:
                self.history_ids = [self.tok.bos_id]
                if sys_prompt:
                    self.history_ids.append(self.tok.system_id)
                    self.history_ids.extend(self.tok.encode(sys_prompt))
                    self.history_ids.append(self.tok.turn_end_id)
                turn_ids = [self.tok.user_id] + self.tok.encode(msg) + [self.tok.turn_end_id, self.tok.assistant_id]
                ctx_reset = True

            self.history_ids.extend(turn_ids)
            self.history_ids = self.history_ids[-(seq_len - 1) :]
            prefill_tok = len(turn_ids)
            t_pre = time.perf_counter()
            idx = torch.tensor([self.history_ids], dtype=torch.long, device=self.device)
            use_amp = self.device.type == "cuda"
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = self.model(idx)[0, -1, :].float()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            prefill_ms = round((time.perf_counter() - t_pre) * 1e3, 1)

            stop_ids = {self.tok.turn_end_id, self.tok.eos_id, self.tok.bos_id}
            generated = 0
            t_dec = time.perf_counter()
            for _ in range(max_tok):
                if temp <= 0.0:
                    next_id = int(torch.argmax(logits).item())
                else:
                    l = logits / temp
                    if top_k > 0 and top_k < l.numel():
                        v, _ = torch.topk(l, top_k)
                        l = l.masked_fill(l < v[-1], float("-inf"))
                    probs = F.softmax(l, dim=-1)
                    next_id = int(torch.multinomial(probs, num_samples=1).item())
                if next_id in stop_ids:
                    if len(self.history_ids) < seq_len:
                        self.history_ids.append(self.tok.turn_end_id)
                    break
                self.history_ids.append(next_id)
                piece = self.tok.decode([next_id])
                yield {"type": "token", "text": piece}
                generated += 1
                if len(self.history_ids) >= seq_len:
                    break
                idx = torch.tensor([self.history_ids], dtype=torch.long, device=self.device)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = self.model(idx)[0, -1, :].float()

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            dec_s = time.perf_counter() - t_dec
            self.ctx_pos = len(self.history_ids)
            yield {
                "type": "done",
                "prefill_tok": prefill_tok,
                "prefill_ms": prefill_ms,
                "decode_tok": generated,
                "decode_ms": round(dec_s * 1e3, 1),
                "tok_per_s": round(generated / max(dec_s, 1e-6), 1),
                "ctx_pos": self.ctx_pos,
                "ctx_max": seq_len,
                "ctx_reset": ctx_reset,
            }


class LaminarBackend:
    """High-throughput Laminar + Triton GQA Flash-Decode + CUDA Graph + Prefix-Cache backend."""

    def __init__(self, ckpt: Path, device_str: str = "cuda"):
        from infer_engine import LaminarInferenceEngine

        self.engine = LaminarInferenceEngine(
            ckpt_dir=str(ckpt),
            device=device_str,
            use_laminar=True,
            use_cuda_graph=True,
            use_compile=True,
        )
        self.lock = threading.Lock()
        self.history_ids: list[int] = []
        self.ctx_pos = 0
        dev_name = (
            self.engine.device.type.upper()
            if self.engine.device.type != "cuda"
            else __import__("torch").cuda.get_device_name(0)
        )
        self.info = {
            "type": "ready",
            "device": f"Laminar+CUDAGraph ({dev_name})",
            "dtype": str(self.engine.dtype).replace("torch.", ""),
            "n_layer": self.engine.cfg.n_layer,
            "n_embd": self.engine.cfg.n_embd,
            "n_head": self.engine.cfg.n_head,
            "n_kv_head": self.engine.model.n_kv_head,
            "seq_len": self.engine.cfg.seq_len,
            "load_ms": self.engine.load_ms,
            "ckpt_name": ckpt.name,
            "prefix_cache": True,
        }

    def reset(self) -> dict:
        with self.lock:
            self.history_ids = []
            self.ctx_pos = 0
            return {
                "type": "reset",
                "ok": True,
                "ctx_pos": 0,
                "ctx_max": self.engine.cfg.seq_len,
                "prefix_cache": self.engine.prefix_cache.stats(),
            }

    def stream_chat(self, payload: dict):
        with self.lock:
            tok = self.engine.tok
            seq_len = self.engine.cfg.seq_len
            msg = (payload.get("message") or "").strip()
            sys_prompt = (payload.get("system") or "").strip()
            temp = float(payload.get("temperature", 0.7))
            top_k = int(payload.get("top_k", 40))
            max_tok = int(payload.get("max_tokens", 384))

            turn_ids: list[int] = []
            if not self.history_ids:
                turn_ids.append(tok.bos_id)
                if sys_prompt:
                    turn_ids.append(tok.system_id)
                    turn_ids.extend(tok.encode(sys_prompt))
                    turn_ids.append(tok.turn_end_id)
            turn_ids.append(tok.user_id)
            turn_ids.extend(tok.encode(msg))
            turn_ids.append(tok.turn_end_id)
            turn_ids.append(tok.assistant_id)

            ctx_reset = False
            if len(self.history_ids) + len(turn_ids) + 4 >= seq_len:
                self.history_ids = [tok.bos_id]
                if sys_prompt:
                    self.history_ids.append(tok.system_id)
                    self.history_ids.extend(tok.encode(sys_prompt))
                    self.history_ids.append(tok.turn_end_id)
                turn_ids = [tok.user_id] + tok.encode(msg) + [tok.turn_end_id, tok.assistant_id]
                ctx_reset = True

            prompt_ids = self.history_ids + turn_ids
            for ev in self.engine.stream_generate(
                prompt_ids,
                max_new_tokens=max_tok,
                temperature=temp,
                top_k=top_k,
            ):
                if ev["type"] == "done":
                    self.history_ids = ev.pop("full_ids", prompt_ids)
                    self.ctx_pos = ev["ctx_pos"]
                    ev["prefill_tok"] = ev.get("prefill_delta_tok", len(turn_ids))
                    ev["ctx_reset"] = ctx_reset
                yield ev


def main():
    p = argparse.ArgumentParser(description="Local streaming Web Chat UI for Autoresearch Lab")
    p.add_argument("--ckpt", type=str, default="runs/v33_460m_vrx0_muonh_jepa_final_sft")
    p.add_argument("--backend", type=str, default="auto", choices=["auto", "laminar", "rust", "pytorch"])
    p.add_argument("--device", type=str, default="auto", help="PyTorch device (auto, cuda, mps, cpu)")
    p.add_argument("--binary", type=str, default="rust-infer/target/release/autoresearch-infer")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--dtype", type=str, default="f16", choices=["f16", "bf16", "f32"])
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    root = Path(__file__).resolve().parent
    binary = (root / args.binary) if not os.path.isabs(args.binary) else Path(args.binary)
    ckpt = (root / args.ckpt) if not os.path.isabs(args.ckpt) else Path(args.ckpt)

    if args.backend == "laminar":
        backend = LaminarBackend(ckpt=ckpt, device_str="cpu" if args.cpu else "cuda")
    elif args.backend == "rust":
        if not binary.exists():
            raise FileNotFoundError(
                f"Rust binary not found at {binary}. Build with: "
                "cargo build --manifest-path rust-infer/Cargo.toml --release --features metal"
            )
        backend = RustInferBackend(binary=binary, ckpt=ckpt, dtype=args.dtype, cpu=args.cpu)
    elif args.backend == "pytorch":
        backend = PyTorchBackend(ckpt=ckpt, device_str="cpu" if args.cpu else args.device)
    else:
        # auto: prefer Laminar+CUDA-Graph on CUDA, native Rust Metal on macOS, else PyTorch
        has_cuda = False
        if not args.cpu:
            try:
                import torch
                has_cuda = torch.cuda.is_available()
            except Exception:
                has_cuda = False
        if has_cuda:
            backend = LaminarBackend(ckpt=ckpt, device_str="cuda")
        elif binary.exists():
            backend = RustInferBackend(binary=binary, ckpt=ckpt, dtype=args.dtype, cpu=args.cpu)
        else:
            backend = PyTorchBackend(ckpt=ckpt, device_str="cpu" if args.cpu else args.device)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    print(f"[chat-server] Model ready: {backend.info}", flush=True)
    print(f"[chat-server] Open http://{args.host}:{args.port} in your browser", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(backend, "proc"):
            backend.proc.terminate()


if __name__ == "__main__":
    main()
