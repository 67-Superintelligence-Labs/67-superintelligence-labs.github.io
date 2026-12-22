// GPT-2 small on the CPU (WASM SIMD, one thread), for browsers without WebGPU.
import { rowStats, sample } from './stats.js';
const D = 768, L = 12, F = 3072, V = 50257, VP = 50260, CTX = 1024;
let K = null, out = 0, stop = 0, cached = [];

const yieldToMessages = () => new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); r(); }; c.port2.postMessage(0); });
const row = () => new Float32Array(K.memory.buffer, out, V);

async function init(buf, man) {
  K = (await WebAssembly.instantiate(await (await fetch(new URL('cpu.wasm', import.meta.url))).arrayBuffer())).instance.exports;
  const t = man.tensors, src = new Uint8Array(buf);
  const alloc = n => { const p = K.alloc(n); if (!p) throw new Error('not enough memory'); return p; };
  const put = name => { const p = alloc(t[name].bytes); new Uint8Array(K.memory.buffer).set(src.subarray(t[name].offset, t[name].offset + t[name].bytes), p); return p; };
  // Repacked in place of a scratch area that the attention cache does not share.
  const raw = alloc(t['wte.q'].bytes), rawS = alloc(300000);
  const load = (name, p) => new Uint8Array(K.memory.buffer).set(src.subarray(t[name].offset, t[name].offset + t[name].bytes), p);
  load('wte.q', raw); const wte = alloc(VP * D); K.pack8(raw, wte);
  const slots = [];
  for (let i = 0; i < L; i++) {
    const h = `h.${i}.`; slots.push(put(h + 'ln_1'), put(h + 'ln_2'));
    for (const [n, N, Kn] of [['attn.c_attn', 3 * D, D], ['attn.c_proj', D, D], ['mlp.c_fc', F, D], ['mlp.c_proj', D, F]]) {
      load(h + n + '.weight.q', raw); load(h + n + '.weight.s', rawS);
      const w = alloc(N * Kn / 2), s = alloc(N * Kn / 32 * 4); K.pack4(raw, rawS, w, s, N, Kn);
      slots.push(w, s, put(h + n + '.bias'));
    }
  }
  K.setup(wte, put('wte.s'), put('wpe'), put('ln_f'));
  out = alloc(VP * 4);
  new Uint32Array(K.memory.buffer, K.table(), slots.length).set(slots);
}

const step = (tok, pos) => { K.embed(tok, pos); for (let l = 0; l < L; l++) K.layer(l, pos); cached.length = pos; cached.push(tok); };

const api = {
  async generate(id, { prompt, o }) {
    const ids = prompt.slice(-512), max = Math.min(o.maxNew, CTX - ids.length), t0 = performance.now();
    let tok = 0;
    for (let i = 0; i < ids.length; i++) { step(ids[i], i); if (i % 8 === 7) { await yieldToMessages(); if (stop >= id) return; } }
    K.logits(K.xptr(), out); tok = sample(row(), ids.length - 1, o);
    postMessage({ id, prefill: performance.now() - t0, toks: [tok] });
    for (let k = 1, pos = ids.length; k < max; k++, pos++) {
      step(tok, pos); K.logits(K.xptr(), out); tok = sample(row(), pos, o);
      postMessage({ id, toks: [tok] });
      await yieldToMessages(); if (stop >= id) return;
    }
  },
  async score(id, { ids }) {
    const rows = [], n = Math.min(ids.length, CTX);
    for (let i = 0; i < n; i++) {
      step(ids[i], i); K.logits(K.xptr(), out); rows.push(rowStats(row(), ids[i + 1] ?? 0));
      if (i % 4 === 3) { postMessage({ id, progress: (i + 1) / n }); await yieldToMessages(); if (stop >= id) return null; }
    }
    return rows;
  },
  async inspect(id, { ids, pos }) {
    let from = 0; while (from < pos && cached[from] === ids[from]) from++;
    for (let i = from; i < pos; i++) { step(ids[i], i); if (i % 8 === 7) { await yieldToMessages(); if (stop >= id) return null; } }
    const layers = [], next = ids[pos + 1] ?? 0;
    K.embed(ids[pos], pos);
    for (let l = 0; l <= L; l++) { if (l) K.layer(l - 1, pos); K.logits(K.xptr(), out); layers.push(rowStats(row(), next)); }
    cached.length = pos; cached.push(ids[pos]);
    return { layers, logits: row().slice() };
  },
  init: (id, { buf, man }) => init(buf, man),
};

let chain = Promise.resolve();
onmessage = ({ data }) => {
  if (data.stop) { stop = data.stop; return; }
  chain = chain.then(async () => {
    try { postMessage({ id: data.id, done: true, value: await api[data.op](data.id, data.args) }); }
    catch (e) { postMessage({ id: data.id, done: true, error: e.message }); }
  });
};
