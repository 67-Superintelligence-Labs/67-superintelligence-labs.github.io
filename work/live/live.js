// Refreshes the numbers marked data-live from live.json. The page already holds the last published values,
// so it still reads correctly if this never runs.
const get = (o, path) => path.split('.').reduce((x, k) => x?.[k], o);
const when = t => new Date(t).toLocaleString('en-US', { timeZone: 'UTC', month: 'long', day: 'numeric', year: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false }) + ' UTC';
async function refresh() {
  try {
    const r = await fetch(new URL('live.json', import.meta.url), { cache: 'no-cache' });
    if (!r.ok) return;
    const d = await r.json();
    for (const e of document.querySelectorAll('[data-live]')) {
      const v = get(d, e.dataset.live); if (v === undefined) continue;
      e.textContent = typeof v === 'number' ? v.toLocaleString('en-US') : when(v);
    }
    for (const e of document.querySelectorAll('[data-live-width]')) { const v = get(d, e.dataset.liveWidth); if (v !== undefined) e.style.width = v + '%'; }
    for (const e of document.querySelectorAll('[data-live-show]')) e.hidden = !get(d, e.dataset.liveShow);
  } catch (e) { /* keep the published values */ }
}
refresh();
setInterval(() => { if (!document.hidden) refresh(); }, 10 * 60 * 1000);
