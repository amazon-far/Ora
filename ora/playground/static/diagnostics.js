// Routing logits from a diagnostics JSONL file. The proxy only relays appended bytes.
const esc = v => String(v).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const div = html => { const d = document.createElement('div'); d.className = 'diag'; d.innerHTML = html; return d; };

export class DiagFeed {
  constructor(index, path) { Object.assign(this, { index, path, offset: 0, ident: null, records: [] }); }
  async poll() {  // complete lines only (a partial last line is fetched again); rotation/truncation restarts at 0
    const r = await fetch(`/api/diag?i=${this.index}&offset=${this.offset}`); if (!r.ok) return false;
    const ident = r.headers.get('X-Ident'), from = +(r.headers.get('X-Offset') ?? this.offset);
    if (ident !== this.ident || from < this.offset) { this.ident = ident; this.records = []; }
    const b = new Uint8Array(await r.arrayBuffer()), end = b.lastIndexOf(10);
    this.offset = end < 0 ? from : from + end + 1; if (end < 0) return false;
    let added = 0;
    for (const line of new TextDecoder().decode(b.subarray(0, end)).split('\n')) { if (!line.trim()) continue; try { this.records.push(JSON.parse(line)); added++; } catch { } }
    if (this.records.length > 4000) this.records.splice(0, this.records.length - 4000);
    return added > 0;
  }
}

// window_records: decisions after the latest plan (window_turn > 0) of one session and subtask.
function windowRows(records, sid) {
  const rows = records.filter(e => e.type === 'routing' && (e.window_turn ?? 0) > 0);
  const mine = rows.filter(e => e.session_id === sid), pool = mine.length ? mine : rows;
  if (!pool.length) return { rows: [], foreign: false };
  const last = pool[pool.length - 1];
  return { rows: pool.filter(e => e.session_id === last.session_id && e.subtask === last.subtask), foreign: !mine.length, session: last.session_id };
}
export function routingPanel(records, sid) {
  const { rows, foreign, session } = windowRows(records, sid);
  if (!rows.length) return div('<p class="note">Waiting for a completed plan and its next routing decisions.</p>');
  const lo = Math.min(...rows.map(r => Math.min(r.think_logit, r.action_logit))) - 1, hi = Math.max(...rows.map(r => Math.max(r.think_logit, r.action_logit))) + 1;
  const minimum = rows[rows.length - 1].minimum_actions ?? 0, limit = Math.max(minimum + 1, ...rows.map(r => r.window_turn)), sp = 290 / Math.max(limit - 1, 1);
  const x = t => 45 + (t - 1) * sp, y = v => 165 - ((v - lo) / (hi - lo)) * 130, parts = ['<svg viewBox="0 0 360 205" class="chart">'];
  for (const r of rows) if (r.forced) parts.push(`<rect x="${x(r.window_turn) - sp / 2}" y="30" width="${sp}" height="135" class="forced"/>`);
  for (const v of [lo, (lo + hi) / 2, hi]) parts.push(`<path d="M45 ${y(v)} H335" class="grid"/><text x="3" y="${y(v) + 4}" class="ax">${v.toFixed(1)}</text>`);
  for (const [k, cls] of [['think_logit', 'think'], ['action_logit', 'act']]) {
    parts.push(`<polyline class="${cls}" points="${rows.map(r => `${x(r.window_turn)},${y(r[k])}`).join(' ')}"/>`);
    for (const r of rows) parts.push(`<circle class="${cls}" cx="${x(r.window_turn)}" cy="${y(r[k])}" r="3"><title>${esc(`Turn ${r.window_turn}: ${k}=${r[k].toFixed(3)}; preferred ${r.preferred_route}; selected ${r.selected_route}`)}</title></circle>`);
  }
  for (const t of [...new Set([1, limit, ...Array.from({ length: Math.ceil(limit / 5) }, (_, i) => 5 * (i + 1)).filter(t => t < limit)])]) parts.push(`<text x="${x(t)}" y="183" text-anchor="middle" class="ax">${t}</text>`);
  parts.push(`<text x="50" y="17" class="think-l">Think logit</text><text x="150" y="17" class="act-l">Best action logit</text><text x="45" y="201" class="ax">Min action turns ${minimum} · shaded = forced</text></svg>`);
  const forced = rows.filter(r => r.forced), preferred = forced.filter(r => r.preferred_route === 'text').length, last = rows[rows.length - 1];
  parts.push(`<p>After plan ${esc(last.subtask)} · ${rows.length}/${limit} decisions · model preferred planning on ${preferred}/${forced.length} forced turns.${foreign ? ` <span class="tag">session ${esc(String(session).slice(0, 8))}</span>` : ''}</p>`,
    `<p>Turn ${last.window_turn}: preferred <b>${esc(last.preferred_route)}</b>, selected <b>${esc(last.selected_route)}</b>. Think − best action = ${last.margin >= 0 ? '+' : ''}${(+last.margin).toFixed(3)}.</p>`,
    '<details><summary>Per-turn logits and selections</summary><table><tr><th>Turn</th><th>Think</th><th>Action</th><th>Preferred → selected</th></tr>',
    ...rows.map(r => `<tr><td>${r.window_turn}</td><td>${r.think_logit.toFixed(3)}</td><td>${r.action_logit.toFixed(3)}</td><td>${esc(r.preferred_route)} → ${esc(r.selected_route)}</td></tr>`),
    '</table></details><small>Raw pre-mask logits at the first assistant token. No temperature sampling.</small>');
  return div(parts.join(''));
}
