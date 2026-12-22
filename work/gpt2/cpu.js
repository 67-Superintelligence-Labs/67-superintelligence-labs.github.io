// The CPU engine behind the same interface as the WebGPU one. The work happens in cpu-worker.js.
export class CPU {
  static supported() {
    // The smallest module that uses a SIMD instruction.
    try { return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11])); } catch (e) { return false; }
  }

  static async create(buf, man) {
    const m = new CPU();
    m.next = 1; m.jobs = new Map();
    m.worker = new Worker(new URL('cpu-worker.js', import.meta.url), { type: 'module' });
    m.worker.onmessage = ({ data }) => m.jobs.get(data.id)?.(data);
    m.worker.onerror = e => { for (const f of m.jobs.values()) f({ done: true, error: e.message || 'the worker stopped' }); };
    await m.call('init', { buf, man }, () => {}, [buf]);
    return m;
  }

  call(op, args, onPart, transfer = []) {
    const id = this.next++;
    return new Promise((ok, no) => {
      this.jobs.set(id, d => {
        if (!d.done) return onPart(d);
        this.jobs.delete(id); d.error ? no(new Error(d.error)) : ok(d.value);
      });
      this.worker.postMessage({ id, op, args }, transfer);
    });
  }

  stop() { this.worker.postMessage({ stop: this.next - 1 }); }
  score(ids, opts = {}) { return this.call('score', { ids }, d => opts.onProgress?.(d.progress)); }
  inspect(ids, pos) { return this.call('inspect', { ids, pos }, () => {}); }

  async *generate(prompt, opts = {}) {
    const o = { temp: 0.8, topk: 0, topp: 1, minp: 0.05, maxNew: 200, seed: (Math.random() * 2 ** 32) >>> 0, ...opts };
    delete o.onPrefill;
    const queue = []; let wake = () => {}, end = false, err = null;
    this.call('generate', { prompt, o }, d => { if (d.prefill) opts.onPrefill?.(d.prefill); queue.push(d.toks); wake(); })
      .catch(e => { err = e; }).finally(() => { end = true; wake(); });
    for (;;) {
      while (queue.length) yield queue.shift();
      if (err) throw err;
      if (end) return;
      await new Promise(r => { wake = r; if (queue.length || end) r(); });
    }
  }
}
