// The same per-position summary the GPU makes, for one row of logits on the CPU, plus the sampling controls.
const V = 50257;

export function rowStats(lg, next) {
  let mx = -Infinity;
  for (let i = 0; i < V; i++) if (lg[i] > mx) mx = lg[i];
  let z = 0, zd = 0, above = 0; const nl = lg[next];
  for (let i = 0; i < V; i++) { const d = mx - lg[i], e = Math.exp(-d); z += e; zd += e * d; if (lg[i] > nl) above++; }
  const ids = [];
  for (let i = 0; i < V; i++) {
    if (ids.length === 10 && lg[i] <= lg[ids[9]]) continue;
    let k = ids.length; while (k > 0 && lg[ids[k - 1]] < lg[i]) k--;
    ids.splice(k, 0, i); if (ids.length > 10) ids.pop();
  }
  return { lse: Math.log(z), H: Math.log(z) + zd / z, mx, next, nl, rank: above + 1, ids, lg: ids.map(i => lg[i]) };
}

// Largest distance below the top logit that the controls keep: temperature, top-k, top-p, then min-p.
export function cutoff(lg, mx, { temp, topk = 0, topp = 1, minp = 0 }) {
  if (!(temp > 0)) return 0;
  let cut = Infinity;
  if ((topk > 0 && topk < V) || topp < 1) {
    const d = new Float32Array(V);
    for (let i = 0; i < V; i++) d[i] = mx - lg[i];
    d.sort();
    if (topk > 0 && topk < V) cut = d[topk - 1];
    if (topp < 1) {
      let z = 0, n = 0; while (n < V && d[n] <= cut) z += Math.exp(-d[n++] / temp);
      let c = 0, i = 0; for (; i < n; i++) { c += Math.exp(-d[i] / temp); if (c >= topp * z) break; }
      cut = d[Math.min(i, n - 1)];
    }
  }
  return minp > 0 ? Math.min(cut, -temp * Math.log(minp)) : cut;
}

// Probability of a logit after the controls. Greedy puts everything on the top token.
export function shaped(lg, mx, o) {
  const cut = cutoff(lg, mx, o), T = o.temp;
  let z = 0, kept = 0;
  if (!(T > 0)) return { kept: 1, p: l => l === mx ? 1 : 0 };
  for (let i = 0; i < V; i++) { const d = mx - lg[i]; if (d <= cut) { z += Math.exp(-d / T); kept++; } }
  return { kept, p: l => mx - l <= cut ? Math.exp(-(mx - l) / T) / z : 0 };
}

const hash = x0 => { let x = (Math.imul(x0, 747796405) + 2891336453) >>> 0; x = Math.imul(((x >>> ((x >>> 28) + 4)) ^ x) >>> 0, 277803737) >>> 0; return ((x >>> 22) ^ x) >>> 0; };

// Same generator as the GPU sampler, so a seed means the same thing on both.
export function sample(lg, pos, o) {
  let mx = -Infinity, bi = 0;
  for (let i = 0; i < V; i++) if (lg[i] > mx) { mx = lg[i]; bi = i; }
  if (!(o.temp > 0)) return bi;
  const cut = cutoff(lg, mx, o), seed = hash((o.seed ^ hash(pos)) >>> 0);
  let bv = -Infinity;
  for (let i = 0; i < V; i++) {
    const d = mx - lg[i]; if (d > cut) continue;
    const u = ((hash((seed ^ Math.imul(i, 2654435761)) >>> 0) >>> 8) + 0.5) / 16777216;
    const s = -d / o.temp - Math.log(-Math.log(u));
    if (s > bv) { bv = s; bi = i; }
  }
  return bi;
}
