import { Tokenizer } from './tokenizer.js';
import { GPT2, LIMITS } from './engine.js?v=2';
import { CPU } from './cpu.js';
import { shaped } from './stats.js';

const { CTX, EOT, L } = LIMITS;
const $ = id => document.getElementById(id);
let running = null;
// Progress shows next to the button that started the work, or the Generate button before any click.
const spots = { run: $('status'), score: $('ppl-state'), bench: $('bench-state') };
let spot = 'run';
const status = { set textContent(t) { for (const [k, e] of Object.entries(spots)) e.textContent = k === spot ? t : ''; } };
const LN2 = Math.LN2, HOT = 12; // the color scale tops out at 12 bits
let model = null, tok = null, backend = '';

const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const pct = p => p >= 0.9995 ? '>99.9%' : p >= 0.1 ? (100 * p).toFixed(1) + '%' : p >= 0.001 ? (100 * p).toFixed(2) + '%' : p > 0 ? (100 * p).toPrecision(2).replace(/e-(\d+)/, 'e\u2212$1') + '%' : '0%';
const num = n => n >= 100 ? Math.round(n).toLocaleString('en-US') : n.toFixed(1);
const nll = r => r.lse + r.mx - r.nl;
const median = a => [...a].sort((x, y) => x - y)[a.length >> 1];

// A token as text for a table: spaces and newlines made visible, partial characters as bytes.
function show(id) {
  if (id === EOT) return '<end of text>';
  const b = tok.bytes(id);
  try { return new TextDecoder('utf-8', { fatal: true }).decode(b).replace(/ /g, '\u2423').replace(/\n/g, '\u21B5').replace(/\t/g, '\u21E5'); }
  catch (e) { return Array.from(b, x => '\\x' + x.toString(16).padStart(2, '0')).join(''); }
}

/* Loading */

// Keep the weights in the browser's Cache Storage so later visits skip the download.
async function cached(url) {
  let c = null;
  try { c = await caches.open('gpt2-weights-v2'); const hit = await c.match(url); if (hit) return hit; } catch (e) { c = null; }
  const r = await fetch(url);
  if (!r.ok) throw new Error('could not download the weights');
  if (c) c.put(url, r.clone()).catch(() => {});
  return r;
}

const forceCPU = new URLSearchParams(location.search).get('engine') === 'cpu';
const canGPU = !!navigator.gpu && !forceCPU, canCPU = CPU.supported();

async function load() {
  const base = new URL('./', import.meta.url);
  const [vocab, merges, man] = await Promise.all([
    fetch(new URL('vocab.json', base)).then(r => r.json()),
    fetch(new URL('merges.txt', base)).then(r => r.text()),
    fetch(new URL('weights/manifest.json', base)).then(r => r.json()),
  ]);
  tok = new Tokenizer(vocab, merges);
  const buf = new Uint8Array(man.total);
  let got = 0;
  const shardSize = 24 * 1024 * 1024;
  await Promise.all(man.shards.map(async (name, i) => {
    const r = await cached(new URL('weights/' + name, base));
    const reader = r.body.getReader();
    let o = i * shardSize;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf.set(value, o); o += value.length; got += value.length;
      status.textContent = `Downloading weights\u2026 ${Math.round(100 * got / man.total)}%`;
    }
  }));
  let m = null;
  if (canGPU) {
    status.textContent = 'Compiling kernels\u2026';
    try {
      m = await GPT2.create(buf.buffer, man);
      for await (const _ of m.generate([EOT], { maxNew: 2, batch: 1, temp: 0 })) {}
      const info = m.adapter.info || {};
      backend = 'WebGPU, ' + (info.description || [info.vendor, info.architecture].filter(Boolean).join(' ') || 'GPU not named by the browser');
      m.device.lost.then(() => { model = null; loading = null; status.textContent = 'The browser took the GPU back. Press the button to load the model again.'; buttons(); });
    } catch (e) { console.warn(e); m = null; }
  }
  if (!m) {
    if (!canCPU) throw new Error('this browser has neither WebGPU nor WebAssembly SIMD');
    status.textContent = 'Unpacking weights for the CPU\u2026';
    m = await CPU.create(buf.buffer, man);
    backend = 'CPU, WebAssembly SIMD on one thread';
  }
  model = m;
  status.textContent = 'Ready.';
}

let loading = null;
const startLoad = () => { loading ??= load(); buttons(); return loading.then(buttons); };

/* Running one job at a time: the model has a single cache. */

const jobs = [['run', 'Generate'], ['score', 'Score this text'], ['bench', 'Run the benchmark']];
function buttons() {
  for (const [id, label] of jobs) {
    const b = $(id);
    b.textContent = running === id ? 'Stop' : !model && loading ? 'Loading\u2026' : label;
    b.disabled = running ? running !== id : (!model && !!loading) || (!canGPU && !canCPU);
  }
}
let halted = false;
for (const [id] of jobs) $(id).addEventListener('click', async () => {
  try {
    if (running) { halted = true; model.stop(); return; }
    spot = id;
    if (!model) await startLoad();
    running = id; halted = false; buttons();
    const last = await work[id]();
    status.textContent = last || (halted ? 'Stopped.' : 'Ready.');
  } catch (e) { fail(e); }
  running = null; buttons();
});

function fail(e) {
  console.error(e);
  status.textContent = 'Something went wrong: ' + e.message;
  running = null; if (!model) loading = null;
  buttons();
}

/* Controls */

const ctl = { temp: $('c-temp'), topk: $('c-topk'), topp: $('c-topp'), minp: $('c-minp') };
const settings = () => ({ temp: +ctl.temp.value, topk: Math.max(0, Math.floor(+ctl.topk.value || 0)), topp: +ctl.topp.value, minp: +ctl.minp.value });
function labels() {
  const s = settings();
  $('o-temp').textContent = s.temp ? s.temp.toFixed(2) : '0';
  $('o-topk').textContent = s.topk ? '' : 'off';
  $('o-topp').textContent = s.topp < 1 ? s.topp.toFixed(2) : 'off';
  $('o-minp').textContent = s.minp ? s.minp.toFixed(2) : 'off';
}
for (const c of Object.values(ctl)) c.addEventListener('input', () => { labels(); for (const p of panes) p.reshape(); });

function segmented(id, on) {
  const box = $(id);
  box.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    for (const x of box.children) x.setAttribute('aria-pressed', x === b);
    on(b.value);
  });
}
let mode = 'sampled', tint = 'surprisal';
segmented('mode', v => { mode = v; });
segmented('tint', v => { tint = v; for (const p of panes) p.paint(); $('key').hidden = v === 'off'; hint(); });
const HINT = { surprisal: 'The bluer a word is, the more it surprised the model. ', entropy: 'The bluer a word is, the less sure the model was before picking it. ', off: '' };
function hint() { $('hint').textContent = HINT[tint] + 'Click any word to see what else it could have picked. Your own words are in italics.'; }

/* A run of tokens you can read, color, and open up. */

const tip = $('tip');
const panes = new Set();
class Pane {
  constructor(host, title, insHost, spot = 'run') {
    this.spot = spot;
    this.root = el('div'); host.append(this.root); panes.add(this);
    if (title) this.root.append(el('div', 'mono muted', title));
    this.out = el('div', 'gx-out'); this.out.setAttribute('role', 'group'); this.out.setAttribute('aria-label', 'Tokens. Use the arrow keys to move and Enter to open one.');
    this.note = el('p', 'gx-note'); this.ins = el('div', 'gx-ins'); this.ins.hidden = true;
    this.root.append(this.out, this.note); (insHost || this.root).append(this.ins);
    this.ids = [EOT]; this.spans = [null]; this.rows = null; this.dec = new TextDecoder(); this.sel = 0;
    const at = e => { const s = e.target.closest('.t'); return s ? this.spans.indexOf(s) : -1; };
    this.out.addEventListener('pointermove', e => this.hover(at(e), e.clientX, e.clientY));
    this.out.addEventListener('pointerleave', () => { tip.hidden = true; });
    this.out.addEventListener('focusin', e => { const i = at(e), r = e.target.getBoundingClientRect(); this.hover(i, r.left, r.bottom); });
    this.out.addEventListener('focusout', () => { tip.hidden = true; });
    this.out.addEventListener('click', e => { const i = at(e); if (i > 0) this.open(i); });
    this.out.addEventListener('keydown', e => {
      const i = at(e); if (i < 1) return;
      const j = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : 0;
      if (j > 0 && j < this.spans.length) { e.preventDefault(); this.spans[i].tabIndex = -1; this.spans[j].tabIndex = 0; this.spans[j].focus(); }
      else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); this.open(i); }
    });
  }

  remove() { this.root.remove(); this.ins.remove(); panes.delete(this); }

  add(ids, prompt) {
    for (const id of ids) {
      const text = this.dec.decode(tok.bytes(id), { stream: true });
      const s = el('span', 't' + (prompt ? ' p' : '') + (/^\n+$/.test(text) ? ' nl' : ''), text);
      s.tabIndex = this.spans.length === 1 ? 0 : -1;
      this.out.append(s); this.spans.push(s); this.ids.push(id);
    }
  }

  // rows[i] is the prediction made after token i, so token i was predicted by rows[i - 1].
  setRows(rows) { this.rows = rows; this.paint(); }
  paint() {
    this.spans.forEach((s, i) => {
      if (!s) return;
      const r = this.rows?.[i - 1];
      const v = !r || tint === 'off' ? 0 : (tint === 'surprisal' ? nll(r) : r.H) / LN2;
      s.style.setProperty('--a', Math.min(1, Math.max(0, v / HOT)).toFixed(3));
    });
  }

  hover(i, x, y) {
    const r = i > 0 && this.rows?.[i - 1];
    if (!r) { tip.hidden = true; return; }
    tip.replaceChildren(el('b', '', pct(Math.exp(-nll(r))) + ' chance'), `, choice number ${r.rank.toLocaleString('en-US')}`);
    if (tint === 'entropy') tip.append(el('br'), `entropy ${(r.H / LN2).toFixed(1)} bits`);
    tip.hidden = false;
    tip.style.left = Math.min(x + 12, innerWidth - 270) + 'px'; tip.style.top = Math.min(y + 18, innerHeight - 80) + 'px';
  }

  async open(i) {
    if (running || !model || !this.rows?.[i - 1]) return;
    running = 'look'; spot = this.spot; buttons();
    this.spans[this.sel]?.classList.remove('sel'); this.sel = i; this.spans[i].classList.add('sel');
    if (model instanceof CPU) status.textContent = 'Reading that position\u2026';
    try {
      const d = await model.inspect(this.ids, i - 1);
      if (d) {
        for (const p of panes) if (p !== this && p.ins.parentNode === this.ins.parentNode) { p.ins.hidden = true; p.spans[p.sel]?.classList.remove('sel'); }
        this.detail = d; this.draw();
      }
      status.textContent = 'Ready.';
    } catch (e) { fail(e); }
    running = null; buttons();
  }

  reshape() { if (this.detail && !this.ins.hidden) this.drawTop(); }

  draw() {
    const { layers } = this.detail, r = layers[L], ins = this.ins, i = this.sel;
    ins.hidden = false; ins.replaceChildren();
    const p = Math.exp(-nll(r)), name = show(this.ids[i]).replace(/^\u2423(?=.)/, '');
    ins.append(el('h4', '', `\u201C${name}\u201D had a ${pct(p)} chance`));
    ins.append(el('p', 'gx-note', (r.rank === 1 ? 'It was the model\u2019s first choice' : `It was the model\u2019s choice number ${r.rank.toLocaleString('en-US')}`) + ' out of 50,257 tokens. These were its top choices.'));
    this.top = el('div'); ins.append(this.top); this.drawTop();
    const more = el('details', 'gx-more'); more.open = !!this.more; more.addEventListener('toggle', () => { this.more = more.open; });
    more.append(el('summary', '', 'More about this word'));
    more.append(el('p', 'gx-note', `This word carried ${(nll(r) / LN2).toFixed(1)} bits of surprisal. Before picking it, the model\u2019s uncertainty was ${(r.H / LN2).toFixed(1)} bits, about the same as picking evenly between ${num(Math.exp(r.H))} tokens. These numbers use the ${i - 1} tokens before it, at temperature 1 with no other settings.`));
    more.append(el('p', 'gx-note', 'The model works through 12 layers. This table shows the word it would have guessed if it had stopped after each one.'));
    const t = el('table', 'mono'), hd = el('tr');
    for (const [h, c] of [['After', ''], ['Best guess', ''], ['Its chance', 'num'], [`Rank of \u201C${show(this.ids[i])}\u201D`, 'num']]) hd.append(el('th', c, h));
    t.append(hd);
    layers.forEach((x, k) => {
      const tr = el('tr', x.ids[0] === this.ids[i] ? 'me' : '');
      tr.append(el('td', '', k ? 'layer ' + k : 'embedding'), el('td', 'tk1', show(x.ids[0])), el('td', 'num', pct(Math.exp(-x.lse))), el('td', 'num', x.rank.toLocaleString('en-US')));
      t.append(tr);
    });
    more.append(t, el('p', 'gx-note', 'This is called a logit lens. It applies the final layer norm and output table to the state after each layer. Early layers were never trained to be read this way, so this is only a rough view.'));
    ins.append(more);
  }

  // Bars for the model's own distribution and for what is left of it after the controls.
  drawTop() {
    const { layers, logits } = this.detail, r = layers[L], me = this.ids[this.sel];
    const s = settings(), sh = shaped(logits, r.mx, s);
    const list = r.ids.includes(me) ? r.ids : [...r.ids, me];
    const t = el('table', 'mono'), hd = el('tr');
    const key = (cls, text, c) => { const th = el('th', c); th.append(el('span', 'k ' + cls), text); return th; };
    hd.append(el('th', '', 'Token'), el('th', '', ''), key('', 'Model', 'num'), key('b', 'With settings', 'num'));
    t.append(hd);
    const top = Math.max(Math.exp(-r.lse), sh.p(r.mx));
    for (const id of list) {
      const p = Math.exp(logits[id] - r.mx - r.lse), q = sh.p(logits[id]);
      const tr = el('tr', id === me ? 'me' : ''), bar = el('td', 'bar');
      for (const v of [p, q]) { const b = el('i'); b.style.width = 100 * v / top + '%'; if (!v) b.style.visibility = 'hidden'; bar.append(b); }
      tr.append(el('td', 'tk1', show(id)), bar, el('td', 'num', pct(p)), el('td', 'num', q ? pct(q) : 'cut'));
      t.append(tr);
    }
    const parts = [s.temp ? `temperature ${s.temp.toFixed(2)}` : 'greedy', s.temp && s.topk ? `top-k ${s.topk}` : '', s.temp && s.topp < 1 ? `top-p ${s.topp.toFixed(2)}` : '', s.temp && s.minp ? `min-p ${s.minp.toFixed(2)}` : ''].filter(Boolean).join(', ');
    this.top.replaceChildren(t, el('p', 'gx-note', `The white bars use your current settings (${parts}), which leave ${sh.kept.toLocaleString('en-US')} of 50,257 tokens to pick from. The \u2423 sign marks a space.`));
  }
}

const perplexity = rows => Math.exp(rows.reduce((a, r) => a + nll(r), 0) / rows.length);

/* Generate */

const work = {};
const secs = ms => ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
let shownPanes = [];
work.run = async () => {
  for (const p of shownPanes) p.remove();
  $('hint').hidden = $('ran').hidden = true;
  const s = settings(), typed = $('c-seed').value.trim();
  const seed = typed === '' ? (Math.random() * 2 ** 32) >>> 0 : (Math.floor(+typed) || 0) >>> 0;
  const maxNew = Math.min(400, Math.max(1, Math.floor(+$('c-len').value || 200)));
  let prompt = tok.encode($('prompt').value);
  const cut = prompt.length > 511; if (cut) prompt = prompt.slice(-511);
  const runs = { sampled: [['', s]], greedy: [['', { ...s, temp: 0 }]], both: [['Greedy', { ...s, temp: 0 }], ['Sampled', s]] }[mode];
  $('panes').className = 'gx-panes' + (runs.length > 1 ? ' two' : '');
  shownPanes = runs.map(([title]) => new Pane($('panes'), title, $('look')));
  $('o-seed').textContent = mode === 'greedy' || !s.temp ? 'not used last time' : `last used ${seed}`;
  for (const p of shownPanes) p.add(prompt, true);
  for (let k = 0; k < runs.length && !halted; k++) {
    const pane = shownPanes[k], o = runs[k][1];
    status.textContent = 'Writing\u2026';
    let n = 0, t0 = 0, t1 = 0, pre = 0, first = true, ended = false;
    const onPrefill = ms => { pre = ms; };
    for await (let toks of model.generate(pane.ids.slice(), { ...o, seed, maxNew, onPrefill })) {
      if (ended) continue;
      const e = toks.indexOf(EOT); if (e >= 0) { toks = toks.slice(0, e); ended = true; model.stop(); }
      pane.add(toks);
      if (first) { first = false; t0 = performance.now(); }
      else { n += toks.length; t1 = performance.now(); }
    }
    if (!first) {
      $('ran').textContent = `Ran on your ${model instanceof CPU ? 'CPU' : 'GPU'}. It read your ${prompt.length}-token prompt in ${secs(pre)}` + (n ? `, then wrote ${num(n / ((t1 - t0) / 1000))} tokens a second over the next ${n}.` : '.') + ' A token is a word or part of a word.';
      $('ran').hidden = false;
    }
    if (halted) return;
    status.textContent = 'Reading back the probabilities\u2026';
    const rows = await model.score(pane.ids);
    if (!rows) return;
    pane.setRows(rows); hint(); $('hint').hidden = false;
    pane.note.textContent = [ended ? 'The model chose to end the text here.' : '', cut ? 'Your prompt was long, so only its last 511 tokens were used.' : ''].filter(Boolean).join(' ');
  }
};

/* Perplexity of any text */

let textPane = null;
work.score = async () => {
  textPane?.remove(); textPane = null; $('ppl').hidden = true;
  const all = tok.encode($('text').value), ids = all.slice(0, CTX - 1);
  if (!ids.length) return 'Type or paste some text first.';
  const pane = textPane = new Pane($('text-pane'), '', null, 'score'); pane.add(ids);
  const rows = await model.score(pane.ids, { onProgress: f => { status.textContent = `Scoring\u2026 ${Math.round(100 * f)}%`; } });
  if (!rows) return;
  pane.setRows(rows);
  const used = rows.slice(0, ids.length), ppl = perplexity(used);
  $('ppl').hidden = false;
  $('ppl-num').textContent = ppl >= 1000 ? Math.round(ppl).toLocaleString('en-US') : ppl.toFixed(1);
  $('ppl-of').textContent = `perplexity over ${ids.length.toLocaleString('en-US')} token${ids.length > 1 ? 's' : ''}`;
  pane.note.textContent = (all.length > ids.length ? `Your text is ${all.length.toLocaleString('en-US')} tokens long. Only the first ${ids.length.toLocaleString('en-US')} fit in the model\u2019s context and were counted. ` : '') + 'The bluer words surprised the model more. Click any word to see what it expected.';
};

/* Benchmarks */

// Perplexity of the same tokens and windows outside the browser: 32-bit floats, PyTorch on a CPU.
const REF = { 1: { fp32: 15.82, int4: 17.23 }, 4: { fp32: 27.63, int4: 30.87 } };
work.bench = async () => {
  const cpu = model instanceof CPU, put = (id, text) => { $(id).textContent = text; };
  $('bench-table').hidden = false;
  for (const id of ['b-pre', 'b-dec', 'b-ppl', 'b-ref']) put(id, '\u2026');
  const text = await fetch(new URL('sample.txt', import.meta.url)).then(r => r.text());
  const ids = tok.encode(text), pre = cpu ? 128 : 512, W = cpu ? 1 : 4;
  put('b-back', backend);
  status.textContent = 'Timing the prompt pass\u2026';
  const one = async (n, maxNew) => {
    let ms = 0, t0 = 0, k = 0;
    for await (const t of model.generate(ids.slice(0, n), { temp: 0, maxNew, onPrefill: x => { ms = x; } })) { if (!t0) t0 = performance.now(); else k += t.length; }
    return { pre: n / ms * 1000, dec: k / ((performance.now() - t0) / 1000) };
  };
  await one(pre, 1);
  const P = []; for (let i = 0; i < 3 && !halted; i++) P.push((await one(pre, 1)).pre);
  if (halted) return;
  put('b-pre', num(median(P)) + ' tokens/s'); put('b-pre-c', `${pre}-token prompt, one sequence, median of 3 runs after a warm-up`);
  status.textContent = 'Timing generation\u2026';
  const D = []; for (let i = 0; i < 3 && !halted; i++) D.push((await one(16, 129)).dec);
  if (halted) return;
  put('b-dec', num(median(D)) + ' tokens/s'); put('b-dec-c', '128 tokens after a 16-token prompt, greedy, one sequence, first token not counted, median of 3 runs');
  let sum = 0, n = 0;
  for (let w = 0; w < W; w++) {
    const part = ids.slice(w * 1023, (w + 1) * 1023);
    const rows = await model.score([EOT, ...part], { onProgress: f => { status.textContent = `Measuring perplexity\u2026 ${Math.round(100 * (w + f) / W)}%`; } });
    if (!rows) return;
    for (const r of rows.slice(0, part.length)) { sum += nll(r); n++; }
  }
  put('b-ppl', Math.exp(sum / n).toFixed(2));
  const c = `first ${n.toLocaleString('en-US')} tokens of the WikiText-2 raw test set, GPT-2 tokenizer, ${W === 1 ? 'one window' : W + ' separate windows'} of 1,023 tokens`;
  put('b-ppl-c', `${c}, 4-bit weights, ${cpu ? '16-bit activations' : '32-bit math'}`);
  put('b-ref', REF[W].fp32.toFixed(2)); put('b-ref-c', `The same tokens and windows with the original 32-bit weights, run ahead of time in PyTorch. The 4-bit weights scored ${REF[W].int4.toFixed(2)} there`);
};

/* Start */

labels(); buttons();
const conn = navigator.connection;
if (!canGPU && !canCPU) for (const e of Object.values(spots)) e.textContent = 'This browser has neither WebGPU nor WebAssembly SIMD, so the model cannot run here.';
else if (!canGPU) status.textContent = 'This browser has no WebGPU, so the model will run on your CPU, which is slower. It is a 90 MB download.';
// Start downloading as soon as the page opens, unless there is no GPU or the visitor is saving data or on cellular.
else if (!(conn && (conn.saveData || conn.type === 'cellular' || /2g|3g/.test(conn.effectiveType || '')))) startLoad().catch(fail);
else status.textContent = 'The model is a 90 MB download.';
