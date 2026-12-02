'use strict';
/* Forward Pass front end (vanilla JS). Routes:
   #/ home · #/path · #/problems · #/coding · #/math · #/intuition · #/puzzles · #/prep · #/playlist
   #/p/<id> · #/review · #/sprint · #/bests */

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const S = { tracks: [], items: [], byId: {}, order: [], num: {}, prog: null, cm: null, combo: 0, ctx: null, sprint: null,
  health: {}, open: new Set(), chat: {}, lists: {} };

const LEVELS = ['Random Init', 'Warmup', 'First Epoch', 'Loss Going Down', 'Converging', 'Generalizing', 'Grokked',
  'Scaling Law', 'Emergent', 'Frontier', 'Superhuman'];
const BASE_XP = { easy: 10, medium: 20, hard: 35 };
const TYPE_MULT = { code: 1.5, puzzle: 1.2, math: 1.3, recall: 1, intuition: 1.2 };
const TYPE_LABEL = { code: 'code', recall: 'recall', math: 'math', intuition: 'intuition', puzzle: 'puzzle' };
const TYPE_RANK = { intuition: 0, math: 1, recall: 2, puzzle: 3, code: 4 };
const DIFF_RANK = { easy: 0, medium: 1, hard: 2 };
const SCORE_WORD = ['MISS', 'PARTIAL', 'SOLID', 'NAILED IT'];

/* ---------- utils ---------- */
const dayKey = (d = new Date()) => { const z = n => String(n).padStart(2, '0'); return `${d.getFullYear()}-${z(d.getMonth() + 1)}-${z(d.getDate())}`; };
const yesterday = () => { const d = new Date(); d.setDate(d.getDate() - 1); return dayKey(d); };
const fmt = n => Number(n).toLocaleString();
const no = id => '#' + String(S.num[id] || 0).padStart(3, '0');
const stars = p => p ? `<span class="stars" title="Interview priority ${p} of 3">${'★'.repeat(p)}${'☆'.repeat(3 - p)}</span>` : '';
const tagT = t => `<span class="tag">${TYPE_LABEL[t] || t}</span>`;
const diffD = d => `<span class="diff ${d}">${d}</span>`;
const trackOf = id => S.tracks.find(t => t.id === id) || { title: id };
const reduced = () => window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
const status = id => S.prog.items[id]?.st || '';
const statusPill = id => { const st = status(id); return `<span class="pill ${st}"><span class="pd"></span>${st === 'solved' ? 'solved' : st === 'tried' ? 'missed' : 'unsolved'}</span>`; };

function flameSVG(size = 22) {
  const X = 'var(--amber)', O = 'var(--amber-hi)', W = '#fff7d6';
  const rows = ['...X....', '...XX...', '..XXX...', '..XXXX..', '.XXXOX..', '.XXOOXX.', 'XXOOWOXX', 'XXOWWOXX', 'XXOOOOXX', '.XXOOXX.'];
  let r = '';
  rows.forEach((row, y) => [...row].forEach((c, x) => { if (c !== '.') r += `<rect x="${x}" y="${y}" width="1" height="1" fill="${c === 'X' ? X : c === 'O' ? O : W}"/>`; }));
  return `<svg viewBox="0 0 8 10" width="${size * .8}" height="${size}" shape-rendering="crispEdges" aria-hidden="true">${r}</svg>`;
}

function toast(msg, kind = '') {
  const el = document.createElement('div');
  el.className = 'toast ' + kind;
  el.textContent = msg;
  $('#toasts').appendChild(el);
  setTimeout(() => el.remove(), 2300);
}
const DOTS = '<span class="dots" aria-label="working"><i></i><i></i><i></i></span>';
const working = msg => `<div class="working">${DOTS.replace('dots', 'dots big')}<span>${esc(msg)}</span></div>`;

/* "quest clear" bar after an item is cleared: jumps to the next uncleared item in the current list */
function questDone(it) {
  $('#questbar')?.remove();
  const n = ctxNav(it.id);
  const nextId = n.list.slice(n.i + 1).find(id => status(id) !== 'solved') || n.next;
  const bar = document.createElement('div');
  bar.id = 'questbar';
  bar.className = 'questbar';
  bar.setAttribute('role', 'status');
  bar.innerHTML = `<span class="q-k">QUEST CLEAR</span>${nextId
    ? `<span class="q-t">next · ${esc(S.byId[nextId].title)}</span><button class="btn" id="q-next">NEXT QUEST →</button>`
    : `<span class="q-t">${esc(n.label)} complete</span><a class="btn" href="#/path">back to path</a>`}<button class="q-x" id="q-x" title="Dismiss" aria-label="Dismiss">✕</button>`;
  document.body.appendChild(bar);
  if (nextId) $('#q-next').onclick = () => go(nextId);
  $('#q-x').onclick = () => bar.remove();
}

/* textarea that grows with its text (no inner scrollbar) up to a fraction of the viewport */
function autoGrow(ta, minPx, maxFrac) {
  const fit = () => {
    ta.style.height = 'auto';
    const max = Math.round(innerHeight * maxFrac), need = ta.scrollHeight + 2;
    ta.style.height = Math.max(minPx, Math.min(need, max)) + 'px';
    ta.style.overflowY = need > max ? 'auto' : 'hidden';
  };
  ta.addEventListener('input', fit);
  requestAnimationFrame(fit);
  return fit;
}

/* expand any panel to a large overlay; Esc or the scrim closes it */
function expandable(panel, onToggle) {
  if (!panel) return;
  const b = document.createElement('button');
  b.className = 'xbtn';
  b.type = 'button';
  b.title = 'Expand (Esc closes)';
  b.textContent = '⤢';
  panel.appendChild(b);
  const set = on => {
    if (on && S.closeMax) S.closeMax();
    panel.classList.toggle('max', on);
    b.textContent = on ? '✕' : '⤢';
    b.title = on ? 'Close (Esc)' : 'Expand (Esc closes)';
    let scrim = $('#scrim');
    if (on && !scrim) { scrim = document.createElement('div'); scrim.id = 'scrim'; document.body.appendChild(scrim); scrim.onclick = () => S.closeMax && S.closeMax(); }
    if (!on && scrim) scrim.remove();
    S.closeMax = on ? () => set(false) : null;
    if (onToggle) onToggle(on);
  };
  b.onclick = () => set(!panel.classList.contains('max'));
}

function celebrate(big) {
  if (!window.confetti || reduced()) return;
  confetti({ particleCount: big ? 120 : 50, spread: big ? 85 : 55, origin: { y: .8 }, shapes: ['square'], scalar: .9, ticks: 140,
    colors: ['#f59e0b', '#fbbf24', '#22c55e', '#18181b', '#e4e4e7'] });
}
let AC = null;
function sound(kind) {
  if (!S.prog?.settings.sound) return;
  try {
    AC = AC || new (window.AudioContext || window.webkitAudioContext)();
    const t = AC.currentTime;
    const seq = { win: [523.25, 659.25, 783.99, 1046.5], fail: [196, 146.83], lvl: [392, 523.25, 659.25, 783.99, 1046.5, 1318.5], ding: [880, 1174.66], coin: [987.77, 1318.5] }[kind] || [660];
    seq.forEach((f, i) => {
      const o = AC.createOscillator(), g = AC.createGain();
      o.type = 'square';
      o.frequency.value = f;
      const s = t + i * (kind === 'lvl' ? .09 : .07);
      g.gain.setValueAtTime(.0001, s);
      g.gain.exponentialRampToValueAtTime(.05, s + .01);
      g.gain.exponentialRampToValueAtTime(.0001, s + .14);
      o.connect(g).connect(AC.destination);
      o.start(s); o.stop(s + .16);
    });
  } catch (e) { /* sound is optional */ }
}
async function api(url, body) {
  try {
    const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok && !j.error) j.error = 'Server error ' + r.status;
    return j;
  } catch (e) { return { error: 'Could not reach the Forward Pass server. Start it with: python server.py' }; }
}

/* Markdown + KaTeX: protect code, lift math out, run marked, put math back. */
function md(src) {
  if (!src) return '';
  const code = [], math = [], PU = '';
  let s = String(src).replace(/```[\s\S]*?```/g, m => `${PU}C${code.push(m) - 1}${PU}`)
    .replace(/`[^`\n]+`/g, m => `${PU}C${code.push(m) - 1}${PU}`)
    .replace(/\$\$([\s\S]+?)\$\$/g, (m, t) => `${PU}M${math.push({ t, d: true }) - 1}${PU}`)
    .replace(/\\\[([\s\S]+?)\\\]/g, (m, t) => `${PU}M${math.push({ t, d: true }) - 1}${PU}`)
    .replace(/\\\(([\s\S]+?)\\\)/g, (m, t) => `${PU}M${math.push({ t, d: false }) - 1}${PU}`)
    .replace(/(^|[^\\$])\$([^$\n]+?)\$/g, (m, pre, t) => `${pre}${PU}M${math.push({ t, d: false }) - 1}${PU}`)
    .replace(new RegExp(`${PU}C(\\d+)${PU}`, 'g'), (m, i) => code[+i]);
  let html = window.marked ? marked.parse(s) : `<p>${esc(s).replace(/\n/g, '<br>')}</p>`;
  return html.replace(new RegExp(`${PU}M(\\d+)${PU}`, 'g'), (m, i) => {
    const { t, d } = math[+i];
    if (!window.katex) return esc(d ? `$$${t}$$` : `$${t}$`);
    try { return katex.renderToString(t, { displayMode: d, throwOnError: false, strict: 'ignore' }); } catch (e) { return esc(t); }
  });
}
const mdInline = s => md(s).replace(/^\s*<p>|<\/p>\s*$/g, '');

/* ---------- progress, XP, levels, streak, spaced repetition ---------- */
function blankProg() {
  return { v: 1, xp: 0, days: {}, streak: { cur: 0, best: 0, last: null }, items: {}, best_combo: 0, best_sprint: null, starred: [],
    settings: { goal: 400, theme: 'system', sound: true } };
}
const P = id => S.prog.items[id] || (S.prog.items[id] = {});
let saveT = null;
function save() {
  clearTimeout(saveT);
  saveT = setTimeout(() => fetch('/api/progress', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(S.prog) })
    .catch(() => toast('Progress not saved: server unreachable')), 500);
}
const levelOf = xp => Math.floor((1 + Math.sqrt(1 + .08 * xp)) / 2);
const lvlFloor = L => 50 * L * (L - 1);
const lvlName = L => LEVELS[Math.min(L - 1, LEVELS.length - 1)];
const itemXP = it => (BASE_XP[it.difficulty] || 15) * (TYPE_MULT[it.type] || 1);
const comboMult = () => 1 + .1 * Math.min(S.combo, 10);
const streakNow = () => (S.prog.streak.last === dayKey() || S.prog.streak.last === yesterday()) ? S.prog.streak.cur : 0;

function addXP(n, why) {
  n = Math.round(n);
  if (n <= 0) return;
  const before = levelOf(S.prog.xp);
  S.prog.xp += n;
  const k = dayKey(), prev = S.prog.days[k] || 0;
  S.prog.days[k] = prev + n;
  const st = S.prog.streak;
  if (st.last !== k) { st.cur = st.last === yesterday() ? st.cur + 1 : 1; st.last = k; st.best = Math.max(st.best, st.cur); }
  toast(`+${n} XP${why ? '  ' + why : ''}`, 'xp');
  const after = levelOf(S.prog.xp);
  if (after > before) setTimeout(() => levelUp(after), 500);
  const goal = S.prog.settings.goal;
  if (prev < goal && S.prog.days[k] >= goal) setTimeout(() => { toast(`DAILY GOAL ${goal} XP`, 'combo'); celebrate(true); }, 900);
  save();
  renderTop();
}
function levelUp(L) {
  $('#lu-n').textContent = 'LV ' + L;
  $('#lu-t').textContent = lvlName(L);
  const box = $('#levelup');
  box.hidden = false;
  sound('lvl');
  celebrate(true);
  const close = () => { box.hidden = true; document.removeEventListener('keydown', close, true); box.onclick = null; };
  setTimeout(() => { document.addEventListener('keydown', close, true); box.onclick = close; }, 250);
}
function hit(good) {
  if (good) {
    S.combo++;
    S.prog.best_combo = Math.max(S.prog.best_combo || 0, S.combo);
    if (S.combo >= 3) toast(`COMBO x${S.combo}`, 'combo');
  } else S.combo = 0;
}
function schedule(id, q) {
  const p = P(id), s = p.srs || { reps: 0, ease: 2.3, ivl: 0 };
  if (q < 2) { s.reps = 0; s.ivl = 0; s.ease = Math.max(1.3, s.ease - .2); s.due = Date.now() + 10 * 60 * 1000; }
  else {
    s.reps++;
    if (q === 3) s.ease = Math.min(3, s.ease + .1);
    s.ivl = s.reps === 1 ? (q === 3 ? 3 : 1) : Math.round(Math.max(1, s.ivl) * s.ease);
    s.due = Date.now() + s.ivl * 86400000;
  }
  p.srs = s;
}
const dueIds = () => { const now = Date.now(); return S.order.filter(id => { const s = S.prog.items[id]?.srs; return s && s.due <= now; }); };
const missedIds = () => S.order.filter(id => S.prog.items[id]?.st === 'tried');
const isStar = id => S.prog.starred.includes(id);

function buildOrder() {
  const tIdx = Object.fromEntries(S.tracks.map((t, i) => [t.id, i]));
  const cIdx = {};
  S.items.forEach((it, i) => { const k = it.track + '|' + it.concept; if (!(k in cIdx)) cIdx[k] = i; });
  S.order = S.items.map((it, i) => ({ it, i })).sort((a, b) =>
    ((tIdx[a.it.track] ?? 99) - (tIdx[b.it.track] ?? 99)) ||
    (cIdx[a.it.track + '|' + a.it.concept] - cIdx[b.it.track + '|' + b.it.concept]) ||
    ((TYPE_RANK[a.it.type] ?? 5) - (TYPE_RANK[b.it.type] ?? 5)) ||
    (DIFF_RANK[a.it.difficulty] - DIFF_RANK[b.it.difficulty]) || (a.i - b.i)).map(x => x.it.id);
  S.num = Object.fromEntries(S.order.map((id, i) => [id, i + 1]));
}

/* ---------- chrome ---------- */
function applyTheme() {
  const t = S.prog.settings.theme;
  if (t === 'light' || t === 'dark') document.documentElement.setAttribute('data-theme', t);
  else document.documentElement.removeAttribute('data-theme');
  $('#theme-btn').title = 'Theme: ' + t;
  $('#theme-btn').textContent = t === 'light' ? '☀' : t === 'dark' ? '☾' : '◐';
  $('#sound-btn').classList.toggle('off', !S.prog.settings.sound);
  $('#sound-btn').title = 'Sound ' + (S.prog.settings.sound ? 'on' : 'off');
}
function renderTop() {
  const L = levelOf(S.prog.xp), st = streakNow();
  const f = $('#flame');
  f.classList.toggle('cold', !st);
  f.innerHTML = `${flameSVG(22)}<span class="fl-txt"><span class="fl-a">Lv. ${L}</span><span class="fl-b">${st}d · ${fmt(S.prog.xp)} xp</span></span>`;
  f.title = `Level ${L} (${lvlName(L)}) · ${st}-day streak · ${fmt(S.prog.xp)} XP`;
  const due = dueIds().length, b = $('#due-badge');
  b.hidden = !due;
  b.textContent = due;
}
function closeMenus() { $$('.dd-panel').forEach(p => p.hidden = true); $$('.dd-btn').forEach(b => b.setAttribute('aria-expanded', 'false')); }

/* ---------- router ---------- */
const LIST_VIEWS = {
  problems: { title: 'Problems', eyebrow: 'Learning hub', base: it => it.track !== 'dsa', col: 'track', selects: ['track', 'type'] },
  coding: { title: 'Coding', eyebrow: 'LeetCode-style patterns', base: it => it.track === 'dsa', col: 'concept', selects: ['concept'] },
  math: { title: 'Math', eyebrow: 'Pen-and-paper derivations', base: it => it.type === 'math', col: 'track', selects: ['track'] },
  intuition: { title: 'Intuition', eyebrow: 'Invent the idea yourself', base: it => it.type === 'intuition', col: 'track', selects: ['track'] },
  puzzles: { title: 'Puzzles', eyebrow: 'Probability and brainteasers', base: it => it.type === 'puzzle', col: 'track', selects: ['track'] },
  prep: { title: 'Interview Prep', eyebrow: 'Research interview set · priority ★★★', base: it => (it.priority || 2) === 3, col: 'track', selects: ['track', 'type'] },
  playlist: { title: 'Playlist', eyebrow: 'Your starred items', base: it => isStar(it.id), col: 'track', selects: ['track', 'type'] },
};
function route() {
  const h = location.hash.replace(/^#\/?/, '');
  const [v, ...rest] = h.split('/');
  const arg = decodeURIComponent(rest.join('/'));
  S.cm = null;
  S.sprintKeys = null;
  S.closeMax = null;
  $('#scrim')?.remove();
  $('#questbar')?.remove();
  stopDictation();
  closeMenus();
  if (v !== 'sprint') S.sprint = null;
  const navKey = v === 'p' ? (S.byId[arg]?.track === 'dsa' ? 'coding' : 'problems') : (v || 'home');
  $$('#nav .nav-a[data-v], .dd-panel a').forEach(a => a.classList.toggle('on', a.dataset.v === navKey));
  $$('.dd-btn').forEach(b => b.classList.toggle('on', !!$(`#dd-${b.dataset.dd} a[data-v="${navKey}"]`)));
  const m = $('#main');
  if (!S.items.length) { m.innerHTML = `<div class="wrap narrow"><div class="panel empty"><h2>No content yet<span class="blink">_</span></h2><p class="mono small">${esc(S.warning || 'python tools/build.py --all --write')}</p></div></div>`; return; }
  if (LIST_VIEWS[v]) viewList(m, v);
  else if (v === 'path') viewPath(m);
  else if (v === 'p') viewItem(m, arg);
  else if (v === 'review') viewReview(m);
  else if (v === 'sprint') viewSprint(m);
  else if (v === 'bests') viewBests(m);
  else viewHome(m);
  m.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}
const go = id => { location.hash = '#/p/' + encodeURIComponent(id); };

/* ---------- home ---------- */
function trackStats(tid) {
  const ids = S.order.filter(id => S.byId[id].track === tid);
  const solved = ids.filter(id => status(id) === 'solved').length;
  return { ids, solved, total: ids.length, pct: ids.length ? solved / ids.length : 0 };
}
const medal = p => p >= 1 ? '<span class="medal gold">GOLD</span>' : p >= .5 ? '<span class="medal silver">SILVER</span>' : p >= .25 ? '<span class="medal bronze">BRONZE</span>' : '';
const nextUp = pred => S.order.find(id => pred(S.byId[id]) && status(id) !== 'solved' && (S.byId[id].priority || 2) === 3) || S.order.find(id => pred(S.byId[id]) && status(id) !== 'solved');

function viewHome(m) {
  const k = dayKey(), today = S.prog.days[k] || 0, goal = S.prog.settings.goal;
  const xp = S.prog.xp, L = levelOf(xp), lo = lvlFloor(L), hi = lvlFloor(L + 1);
  const solved = S.order.filter(id => status(id) === 'solved').length;
  const days = [...Array(21)].map((_, i) => { const d = new Date(); d.setDate(d.getDate() - (20 - i)); return S.prog.days[dayKey(d)] || 0; });
  const lv = x => x <= 0 ? 0 : x < goal * .34 ? 1 : x < goal ? 2 : 3;
  const nT = nextUp(it => it.track !== 'dsa'), nC = nextUp(it => it.track === 'dsa'), nP = nextUp(it => it.type === 'puzzle');
  const due = dueIds().length, missed = missedIds().length;
  const row = (id, label) => { if (!id) return ''; const it = S.byId[id];
    return `<a class="next-row" href="#/p/${encodeURIComponent(id)}"><span class="eyebrow">${label}</span><span class="t">${esc(it.title)}</span>${diffD(it.difficulty)}</a>`; };
  m.innerHTML = `<div class="wrap">
    <div class="hero">
      <div class="hero-l">
        <div><div class="eyebrow">${new Date().toLocaleDateString(undefined, { weekday: 'long', day: 'numeric', month: 'long' })}</div>
          <h1>${today >= goal ? 'Goal cleared. Keep the flame lit' : today ? 'Loss going down' : 'Press start'}<span class="blink">_</span></h1></div>
        <div class="kpis">
          <div class="kpi"><b>Lv ${L}</b><span>${esc(lvlName(L))}</span></div>
          <div class="kpi"><b>${fmt(today)}</b><span>xp today / ${goal}</span></div>
          <div class="kpi"><b>${streakNow()}d</b><span>streak · best ${S.prog.streak.best}</span></div>
          <div class="kpi"><b>${solved}</b><span>cleared / ${S.items.length}</span></div>
        </div>
        <div class="grid" style="gap:6px"><div class="row spread small mono muted"><span>LV ${L} → ${L + 1}</span><span>${fmt(xp - lo)} / ${fmt(hi - lo)} xp</span></div>
          <div class="xpbar"><i style="width:${Math.min(100, (xp - lo) / (hi - lo) * 100).toFixed(1)}%"></i></div></div>
        <div class="grid" style="gap:6px"><div class="row spread small mono muted"><span>last 21 days</span><span>${fmt(days.reduce((a, b) => a + b, 0))} xp</span></div>
          <div class="heat">${days.map(x => `<i data-l="${lv(x)}" title="${x} XP"></i>`).join('')}</div></div>
      </div>
      <section class="panel grid" style="gap:12px;align-content:start">
        <div class="row spread"><h2>Continue</h2><span class="small mono muted">${due ? due + ' due' : missed ? missed + ' missed' : 'queue clear'}</span></div>
        ${row(nT, 'theory')}${row(nC, 'coding')}${row(nP, 'puzzle')}
        <div class="row" style="margin-top:6px"><a class="btn pri" href="#/sprint">Sprint »</a><a class="btn gold" href="#/review">Review${due ? ` (${due})` : ''}</a><a class="btn" href="#/prep">Interview set</a></div>
        <div class="term crt small"><div><span class="p">$</span> code runs locally in real Python + numpy</div><div><span class="p">$</span> spoken answers graded by Claude on a rubric</div><div><span class="p">$</span> stuck? open the study assistant on any item<span class="blink">▌</span></div></div>
      </section>
    </div>
    <div class="row spread"><div><div class="eyebrow">Collections</div><h2>Tracks</h2></div><a href="#/path" class="small mono">open the path →</a></div>
    <div class="grid g3">${S.tracks.map((t, i) => { const s = trackStats(t.id); if (!s.total) return '';
      return `<a class="panel track-card" href="${t.id === 'dsa' ? '#/coding' : '#/path'}" data-t="${t.id}">
        <div class="row spread"><span class="num">${String(i + 1).padStart(2, '0')}</span>${medal(s.pct)}</div>
        <h3>${esc(t.title)}</h3><div class="small muted">${esc(t.blurb)}</div>
        <div class="xpbar ok"><i style="width:${(s.pct * 100).toFixed(1)}%"></i></div>
        <div class="row spread small mono muted"><span>${s.solved}/${s.total} cleared</span><span>${(s.pct * 100).toFixed(0)}%</span></div></a>`; }).join('')}</div>
  </div>`;
  $$('.track-card', m).forEach(c => c.onclick = () => { S.open.add(c.dataset.t); S.scrollTo = c.dataset.t; });
}

/* ---------- path (concept map) ---------- */
function viewPath(m) {
  m.innerHTML = `<div class="wrap narrow">
    <div class="row spread"><div><div class="eyebrow">Learning path · ${S.tracks.length} parts · ${new Set(S.items.map(i => i.track + i.concept)).size} concepts</div><h1>Every part is a book. Take one down<span class="blink">_</span></h1></div>
      <button class="btn sm" id="toggle-all">Expand all</button></div>
    ${S.tracks.map((t, i) => { const s = trackStats(t.id); if (!s.total) return '';
      const cs = [];
      s.ids.forEach(id => { const c = S.byId[id].concept; let g = cs.find(x => x.c === c); if (!g) cs.push(g = { c, ids: [] }); g.ids.push(id); });
      const open = S.open.has(t.id);
      return `<section class="panel part ${s.pct >= 1 ? 'done' : ''}" id="part-${t.id}">
        <div class="part-head" data-t="${t.id}" role="button" tabindex="0" aria-expanded="${open}">
          <span class="part-idx">${String(i + 1).padStart(2, '0')}</span>
          <div><h2>${esc(t.title)} ${medal(s.pct)}</h2><div class="small muted">${esc(t.blurb)}</div></div>
          <div class="part-prog"><span>${s.solved}/${s.total}</span><div class="xpbar ok"><i style="width:${(s.pct * 100).toFixed(1)}%"></i></div></div>
        </div>
        <div class="cmap" ${open ? '' : 'hidden'}>${cs.map(g => { const d = g.ids.filter(id => status(id) === 'solved').length, tr = g.ids.some(id => status(id));
          return `<div class="cnode ${d === g.ids.length ? 'done' : tr ? 'started' : ''}">
            <div class="cnode-h" role="button" tabindex="0"><b>${esc(g.c)}</b><span class="small mono muted">${d}/${g.ids.length}</span></div>
            <div class="blocks">${g.ids.map(id => `<a class="${status(id)}" href="#/p/${encodeURIComponent(id)}" title="${esc(S.byId[id].title)} · ${S.byId[id].type} · ${S.byId[id].difficulty}"></a>`).join('')}</div>
            <div class="irows" hidden>${g.ids.map(irow).join('')}</div></div>`; }).join('')}</div>
      </section>`; }).join('')}</div>`;
  $$('.part-head', m).forEach(h => {
    const tog = () => { const b = h.nextElementSibling; b.hidden = !b.hidden; h.setAttribute('aria-expanded', !b.hidden); b.hidden ? S.open.delete(h.dataset.t) : S.open.add(h.dataset.t); };
    h.onclick = tog;
    h.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); tog(); } };
  });
  $$('.cnode-h', m).forEach(h => {
    const tog = () => { const r = h.parentElement.querySelector('.irows'); r.hidden = !r.hidden; };
    h.onclick = tog;
    h.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); tog(); } };
  });
  $('#toggle-all').onclick = e => {
    const anyClosed = $$('.part-head', m).some(h => h.nextElementSibling.hidden);
    $$('.part-head', m).forEach(h => { h.nextElementSibling.hidden = !anyClosed; anyClosed ? S.open.add(h.dataset.t) : S.open.delete(h.dataset.t); });
    e.target.textContent = anyClosed ? 'Collapse all' : 'Expand all';
  };
  if (S.scrollTo) { document.getElementById('part-' + S.scrollTo)?.scrollIntoView({ block: 'start' }); S.scrollTo = null; }
}
function irow(id) {
  const it = S.byId[id];
  return `<a class="irow" href="#/p/${encodeURIComponent(id)}"><span class="sq ${status(id)}"></span><span class="no">${no(id)}</span><span class="ttl">${esc(it.title)}</span>${tagT(it.type)}${diffD(it.difficulty)}<span class="hide-sm">${stars(it.priority)}</span></a>`;
}

/* ---------- list views (problems, coding, math, intuition, puzzles, prep, playlist) ---------- */
function viewList(m, key) {
  const V = LIST_VIEWS[key];
  const F = S.lists[key] || (S.lists[key] = { q: '', track: '', type: '', concept: '', diff: '', st: '', sort: 'path' });
  const base = S.order.filter(id => V.base(S.byId[id]));
  const opts = (arr, cur, label) => `<option value="">${label}</option>` + arr.map(([v, l]) => `<option value="${esc(v)}" ${cur === v ? 'selected' : ''}>${esc(l)}</option>`).join('');
  const tracksIn = S.tracks.filter(t => base.some(id => S.byId[id].track === t.id));
  const sel = { track: `<select id="f-track">${opts(tracksIn.map(t => [t.id, t.title]), F.track, 'All tracks')}</select>`,
    type: `<select id="f-type">${opts(Object.keys(TYPE_LABEL).filter(t => base.some(id => S.byId[id].type === t)).map(t => [t, t]), F.type, 'All types')}</select>`,
    concept: `<select id="f-concept">${opts([...new Set(base.map(id => S.byId[id].concept))].map(c => [c, c]), F.concept, 'All patterns')}</select>` };
  const solvedN = base.filter(id => status(id) === 'solved').length;
  m.innerHTML = `<div class="wrap">
    <div class="list-head"><div class="eyebrow">${esc(V.eyebrow)}</div><h1>${esc(V.title)}<span class="blink">_</span></h1>
      <div class="small mono muted">${solvedN} of ${base.length} cleared</div></div>
    <div class="panel grid" style="gap:12px;padding:14px">
      <div class="row" style="gap:8px"><input id="f-q" type="search" placeholder="search titles and concepts" value="${esc(F.q)}" style="flex:1;min-width:200px">${V.selects.map(s => sel[s]).join('')}
        <select id="f-sort">${[['path', 'Path order'], ['easy', 'Easiest first'], ['hard', 'Hardest first'], ['prio', 'Priority first'], ['az', 'A–Z'], ['rand', 'Random']].map(([v, l]) => `<option value="${v}" ${F.sort === v ? 'selected' : ''}>${l}</option>`).join('')}</select></div>
      <div class="row spread" style="gap:8px"><div class="chipbar" id="c-st">${[['', 'All'], ['todo', 'Unsolved'], ['solved', 'Solved'], ['tried', 'Missed']].map(([v, l]) => `<button data-v="${v}" class="${F.st === v ? 'on' : ''}">${l}</button>`).join('')}
        <span style="width:10px"></span>${[['easy', 'Easy'], ['medium', 'Medium'], ['hard', 'Hard']].map(([v, l]) => `<button data-d="${v}" class="${F.diff === v ? 'on' : ''}">${l}</button>`).join('')}</div>
        <button class="btn sm" id="f-random">Random pick »</button></div>
    </div>
    <div class="panel" style="padding:4px 8px"><div class="tbl-wrap"><table class="tbl"><thead><tr><th></th><th>No.</th><th>Title</th><th class="hide-sm">${V.col === 'concept' ? 'Pattern' : 'Track'}</th><th>Type</th><th>Level</th><th class="hide-sm">Priority</th><th></th></tr></thead><tbody id="rows"></tbody></table></div>
      <p class="small mono muted" id="count" style="margin:10px"></p></div></div>`;
  let shown = [];
  const draw = () => {
    const q = F.q.toLowerCase();
    shown = base.filter(id => { const it = S.byId[id], st = status(id);
      return (!q || (it.title + ' ' + it.concept + ' ' + it.track).toLowerCase().includes(q)) && (!F.track || it.track === F.track) &&
        (!F.type || it.type === F.type) && (!F.concept || it.concept === F.concept) && (!F.diff || it.difficulty === F.diff) &&
        (!F.st || (F.st === 'todo' ? st !== 'solved' : st === F.st)); });
    const by = { easy: (a, b) => DIFF_RANK[S.byId[a].difficulty] - DIFF_RANK[S.byId[b].difficulty], hard: (a, b) => DIFF_RANK[S.byId[b].difficulty] - DIFF_RANK[S.byId[a].difficulty],
      prio: (a, b) => (S.byId[b].priority || 2) - (S.byId[a].priority || 2), az: (a, b) => S.byId[a].title.localeCompare(S.byId[b].title) }[F.sort];
    if (by) shown = [...shown].sort((a, b) => by(a, b) || S.num[a] - S.num[b]);
    if (F.sort === 'rand') shown = shown.map(id => [id, Math.random()]).sort((a, b) => a[1] - b[1]).map(x => x[0]);
    $('#rows').innerHTML = shown.map(id => { const it = S.byId[id];
      return `<tr class="r" data-id="${esc(id)}"><td><span class="sq ${status(id)}"></span></td><td class="no">${no(id)}</td><td class="tt">${esc(it.title)}</td>
        <td class="small muted hide-sm">${esc(V.col === 'concept' ? it.concept : trackOf(it.track).title)}</td><td>${tagT(it.type)}</td><td>${diffD(it.difficulty)}</td><td class="hide-sm">${stars(it.priority)}</td><td>${isStar(id) ? '<span class="stars">♪</span>' : ''}</td></tr>`; }).join('')
      || `<tr><td colspan="8" class="empty">${key === 'playlist' ? 'Star items with ☆ on their page to build your playlist.' : 'Nothing matches these filters.'}</td></tr>`;
    $('#count').textContent = `${shown.length} shown`;
    $$('#rows tr.r').forEach(tr => tr.onclick = () => { S.ctx = { label: V.title, ids: shown }; go(tr.dataset.id); });
  };
  draw();
  const bind = (sel, k) => { const el = $(sel); if (el) el.oninput = () => { F[k] = el.value; draw(); }; };
  bind('#f-q', 'q'); bind('#f-track', 'track'); bind('#f-type', 'type'); bind('#f-concept', 'concept'); bind('#f-sort', 'sort');
  $$('#c-st button[data-v]').forEach(b => b.onclick = () => { F.st = b.dataset.v; $$('#c-st button[data-v]').forEach(x => x.classList.toggle('on', x === b)); draw(); });
  $$('#c-st button[data-d]').forEach(b => b.onclick = () => { F.diff = F.diff === b.dataset.d ? '' : b.dataset.d; $$('#c-st button[data-d]').forEach(x => x.classList.toggle('on', x.dataset.d === F.diff)); draw(); });
  $('#f-random').onclick = () => { const pool = shown.filter(id => status(id) !== 'solved'), src = pool.length ? pool : shown; if (src.length) { S.ctx = { label: V.title, ids: shown }; go(src[Math.floor(Math.random() * src.length)]); } };
}

/* ---------- item page ---------- */
function ctxNav(id) {
  const inCtx = S.ctx && S.ctx.ids.includes(id);
  const list = inCtx ? S.ctx.ids : S.order, i = list.indexOf(id);
  return { list, i, prev: list[i - 1], next: list[i + 1], label: inCtx ? S.ctx.label : 'Path' };
}
function head(it) {
  const n = ctxNav(it.id);
  return `<div class="item-head">
    <div class="row spread"><div class="crumb"><a href="#/path">${esc(trackOf(it.track).title)}</a><span>/</span><span>${esc(it.concept)}</span><span>/</span><span>${no(it.id)}</span></div>
      <div class="row" style="gap:8px"><span class="small mono muted">${esc(n.label)} ${n.i + 1}/${n.list.length}</span>
        <button class="btn sm" id="prev" ${n.prev ? '' : 'disabled'} title="Previous (Alt+Left)">←</button><button class="btn sm" id="next" ${n.next ? '' : 'disabled'} title="Next (Alt+Right)">next →</button></div></div>
    <h1>${esc(it.title)}</h1>
    <div class="row" style="gap:8px">${statusPill(it.id)}${diffD(it.difficulty)}${tagT(it.type)}${stars(it.priority)}<span class="small mono muted">${Math.round(itemXP(it))} xp</span>
      <button class="btn sm star-btn ${isStar(it.id) ? 'on' : ''}" id="star" title="Add to playlist">${isStar(it.id) ? '★' : '☆'}</button></div>
  </div>`;
}
function bindHead(it) {
  const n = ctxNav(it.id);
  if (n.prev) $('#prev').onclick = () => go(n.prev);
  if (n.next) $('#next').onclick = () => go(n.next);
  $('#star').onclick = () => {
    const s = S.prog.starred, i = s.indexOf(it.id);
    if (i >= 0) s.splice(i, 1); else { s.push(it.id); sound('coin'); }
    $('#star').classList.toggle('on', i < 0);
    $('#star').textContent = i < 0 ? '★' : '☆';
    toast(i < 0 ? 'Added to playlist' : 'Removed from playlist');
    save();
  };
}
const links = it => it.links?.length ? `<div class="links" style="margin-top:12px">${it.links.map(l => `<a href="${esc(l.url)}" target="_blank" rel="noopener">${esc(l.label)} ↗</a>`).join('')}</div>` : '';
function hintsInto(it, host, btnHost) {
  if (!it.hints?.length) return;
  let shown = 0;
  const b = document.createElement('button');
  b.className = 'btn sm';
  b.textContent = `hint 1/${it.hints.length}`;
  b.onclick = () => {
    if (shown >= it.hints.length) return;
    const d = document.createElement('div');
    d.className = 'note prose small';
    d.style.marginTop = '10px';
    d.innerHTML = `<b class="mono">hint ${shown + 1}</b> ` + md(it.hints[shown]);
    host.appendChild(d);
    shown++;
    b.textContent = shown >= it.hints.length ? 'no more hints' : `hint ${shown + 1}/${it.hints.length}`;
    b.disabled = shown >= it.hints.length;
  };
  btnHost.appendChild(b);
}

/* study assistant: a chat about the current item, answered by Claude through the local server */
function assistant(it, host, getWork) {
  const log = S.chat[it.id] || (S.chat[it.id] = []);
  const isCode = it.type === 'code';
  const chips = isCode
    ? ['My approach is… (check it, then write the code)', 'Review my code: where does it go wrong?', 'Explain the core idea simply', 'What will an interviewer ask next?', 'What is the time and space complexity?']
    : ['Explain the core idea simply', 'What will an interviewer ask next?', 'Check my answer: what am I missing?', 'Connect this to LLMs', 'Give me a worked example'];
  host.innerHTML = `<section class="panel assist focusable" id="assist-panel">
    <div class="row spread" style="padding-right:36px"><h2>Study assistant</h2><span class="small mono muted">sees this item${isCode ? ' + your code' : ' + your answer'}${S.health.grader ? '' : ' · offline'}</span></div>
    <div class="assist-log" id="alog"></div>
    <div class="assist-in row" style="gap:8px;flex-wrap:nowrap"><textarea id="aq" rows="1" data-gramm="false" data-gramm_editor="false" data-enable-grammarly="false" placeholder="${isCode ? 'ask, or describe your idea and say “write it”' : 'ask anything: why, how, what if'}"></textarea><button class="btn sm" id="adict">mic</button><button class="btn pri sm" id="ask">ask</button></div>
    <div class="small mono muted" style="margin-top:-4px">enter sends · shift+enter new line</div>
    <div class="chipbar" id="aq-chips">${chips.map(q => `<button>${esc(q)}</button>`).join('')}</div>
  </section>`;
  const panel = $('#assist-panel', host), ta = $('#aq', host), alog = $('#alog', host);
  expandable(panel);
  const grow = autoGrow(ta, 38, .4);
  let pending = false;
  const paint = () => {
    alog.innerHTML = log.map(t => `<div class="msg ${t.role === 'user' ? 'you' : ''}"><span class="who">${t.role === 'user' ? 'you' : 'assistant'}</span>${t.role === 'user' ? esc(t.text).replace(/\n/g, '<br>') : `<div class="prose">${md(t.text)}</div>`}</div>`).join('')
      + (pending ? `<div class="msg pending"><span class="dots big"><i></i><i></i><i></i></span><span class="small mono muted">thinking</span></div>` : '');
    if (isCode && S.cm) $$('.msg:not(.you) pre', alog).forEach(pre => {
      const code = pre.textContent;
      if (!/\bdef\s+\w+\s*\(/.test(code)) return;
      const wrap = document.createElement('div');
      wrap.className = 'codeblk';
      pre.replaceWith(wrap);
      wrap.appendChild(pre);
      const b = document.createElement('button');
      b.className = 'btn sm ins';
      b.textContent = 'insert into editor';
      b.onclick = () => { const cm = S.cm; if (!cm) return; cm.replaceRange(code.replace(/\n$/, '') + '\n', CodeMirror.Pos(0, 0), CodeMirror.Pos(cm.lastLine())); cm.focus(); toast('inserted: Ctrl+Z undoes'); };
      wrap.appendChild(b);
    });
    alog.scrollTop = alog.scrollHeight;
  };
  paint();
  const send = async q => {
    q = (q || ta.value).trim();
    if (!q || pending) return;
    stopDictation();
    ta.value = '';
    grow();
    log.push({ role: 'user', text: q });
    pending = true;
    paint();
    const b = $('#ask', host);
    b.disabled = true;
    const r = await api('/api/ask', { id: it.id, question: q, history: log.slice(0, -1), work: getWork ? getWork() : '' });
    b.disabled = false;
    pending = false;
    log.push({ role: 'assistant', text: r.answer || ('**Error:** ' + (r.error || 'no reply')) });
    paint();
    if (r.answer) sound('coin');
  };
  $('#ask', host).onclick = () => send();
  ta.onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } };
  $$('#aq-chips button', host).forEach(b => b.onclick = () => {
    if (b.textContent.startsWith('My approach')) {
      ta.value = 'My approach: ' + ta.value.replace(/^My approach:\s*/, '');
      ta.dispatchEvent(new Event('input'));
      ta.focus();
      ta.setSelectionRange(ta.value.length, ta.value.length);
      toast('describe it fully (base cases too), end with "write it"');
      return;
    }
    send(b.textContent);
  });
  dictation(ta, $('#adict', host), 'mic');
}

function viewItem(m, id) {
  const it = S.byId[id];
  if (!it) { m.innerHTML = `<div class="wrap narrow"><div class="panel empty">No item <code>${esc(id)}</code>.</div></div>`; return; }
  P(id).seen = Date.now();
  if (it.type === 'code') viewCode(m, it);
  else if (it.type === 'puzzle') viewPuzzle(m, it);
  else viewAnswer(m, it);
  bindHead(it);
}

/* code items */
function viewCode(m, it) {
  const p = P(it.id);
  m.innerHTML = `<div class="wrap">${head(it)}
    <div class="split">
      <section class="panel prose" id="desc-panel">
        <div class="tabs" role="tablist" style="padding-right:40px"><button data-tab="prob" class="on">Description</button><button data-tab="expl" ${p.st === 'solved' || p.peek ? '' : 'disabled'} title="Unlocks after you pass or reveal">Explanation</button><button data-tab="sol">Solution</button></div>
        <div id="tabbody"></div><div id="hints"></div><div class="row" id="hint-row" style="margin-top:10px"></div>${links(it)}
      </section>
      <div class="grid" style="gap:22px">
        <section class="panel editor focusable" id="ed-panel">
          <div class="ed-file" style="padding-right:46px"><span class="fn">${esc(it.id.replace(/^[a-z]+-/, ''))}.py</span>${statusPill(it.id)}</div>
          <div id="ed"></div>
          <div class="ed-bar"><button class="btn pri" id="run">Run</button><button class="btn go" id="submit">Submit</button>
            <span class="small muted"><kbd>Ctrl</kbd>+<kbd>Enter</kbd> run · <kbd>+Shift</kbd> submit</span><span class="grow"></span>
            <button class="btn sm" id="copy">copy</button><button class="btn sm" id="reset">reset</button></div>
          <div class="results crt" id="res" hidden></div>
        </section>
        <div id="assist"></div>
      </div>
    </div></div>`;
  const tabs = {
    prob: () => md(it.prompt),
    expl: () => md(it.answer),
    sol: () => p.peek || p.st === 'solved' ? md('```python\n' + it.solution + '\n```')
      : `<div class="note"><p>Reveal the reference solution? First-clear XP for this problem drops by half.</p><button class="btn sm" id="peek">reveal solution</button></div>`,
  };
  const show = t => {
    $$('.tabs button', m).forEach(b => b.classList.toggle('on', b.dataset.tab === t));
    $('#tabbody').innerHTML = tabs[t]();
    const pk = $('#peek');
    if (pk) pk.onclick = () => { p.peek = true; save(); $('[data-tab=expl]').disabled = false; show('sol'); };
  };
  $$('.tabs button', m).forEach(b => b.onclick = () => !b.disabled && show(b.dataset.tab));
  show('prob');
  hintsInto(it, $('#hints'), $('#hint-row'));
  expandable($('#desc-panel'));
  expandable($('#ed-panel'), on => { if (S.cm) { S.cm.setSize(null, on ? Math.max(320, innerHeight - 260) : 400); S.cm.refresh(); S.cm.focus(); } });

  const host = $('#ed'), start = p.code ?? it.starter;
  let getCode;
  if (window.CodeMirror) {
    const cm = CodeMirror(host, { value: start, mode: 'python', lineNumbers: true, indentUnit: 4, tabSize: 4, matchBrackets: true, autoCloseBrackets: true, viewportMargin: 40,
      extraKeys: { 'Ctrl-Enter': () => doRun('run'), 'Cmd-Enter': () => doRun('run'), 'Shift-Ctrl-Enter': () => doRun('submit'), 'Shift-Cmd-Enter': () => doRun('submit'),
        Tab: c => c.somethingSelected() ? c.indentSelection('add') : c.replaceSelection('    '), 'Shift-Tab': c => c.indentSelection('subtract') } });
    S.cm = cm;
    cm.on('change', () => { p.code = cm.getValue(); save(); });
    intellisense(cm, it, host);
    setTimeout(() => { cm.refresh(); cm.focus(); cm.setCursor(cm.lineCount(), 0); }, 30);
    getCode = () => cm.getValue();
  } else {
    host.innerHTML = `<textarea class="code-fallback" spellcheck="false">${esc(start)}</textarea>`;
    const ta = $('textarea', host);
    ta.oninput = () => { p.code = ta.value; save(); };
    ta.onkeydown = e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); doRun(e.shiftKey ? 'submit' : 'run'); } };
    getCode = () => ta.value;
  }
  $('#copy').onclick = async () => { try { await navigator.clipboard.writeText(getCode()); toast('copied: paste it on DeepML or LeetCode'); } catch (e) { toast('copy failed: select and copy by hand'); } };
  $('#reset').onclick = () => { if (S.cm) S.cm.setValue(it.starter); else $('textarea', host).value = it.starter; p.code = it.starter; save(); };
  $('#run').onclick = () => doRun('run');
  $('#submit').onclick = () => doRun('submit');
  assistant(it, $('#assist'), () => 'CODE:\n' + getCode());

  let busy = false;
  async function doRun(mode) {
    if (busy) return;
    busy = true;
    const btn = mode === 'submit' ? $('#submit') : $('#run'), label = btn.textContent;
    btn.disabled = true;
    btn.innerHTML = `${DOTS} ${mode === 'submit' ? 'judging' : 'running'}`;
    const rb = $('#res');
    rb.hidden = false;
    rb.innerHTML = working(mode === 'submit' ? 'running all tests, hidden ones too' : 'running visible tests');
    const code = getCode();
    const res = await api('/api/run', { id: it.id, code, mode });
    btn.disabled = false;
    btn.textContent = label;
    busy = false;
    renderResults(res, code);
    if (mode !== 'submit' || res.error) return;
    p.n = (p.n || 0) + 1;
    p.t = Date.now();
    if (res.status === 'accepted') {
      const first = p.st !== 'solved';
      p.st = 'solved';
      hit(true);
      addXP(itemXP(it) * (first ? (p.peek ? .5 : 1) : .25) * comboMult(), first ? 'ACCEPTED' : 're-clear');
      schedule(it.id, 3);
      celebrate(first);
      sound('win');
      $('[data-tab=expl]').disabled = false;
      questDone(it);
    } else {
      if (p.st !== 'solved') p.st = 'tried';
      hit(false);
      schedule(it.id, 0);
      sound('fail');
    }
    $('.ed-file .pill').outerHTML = statusPill(it.id);
    save();
    renderTop();
  }
  function renderResults(res, code) {
    const box = $('#res');
    box.hidden = false;
    if (res.error) { box.innerHTML = `<div class="errbox">${esc(res.error)}</div>`; return; }
    let h = '';
    if (res.status === 'accepted') h += `<div class="verdict ok">${res.mode === 'submit' ? 'ACCEPTED' : 'VISIBLE TESTS PASS'} · ${res.passed}/${res.total} · ${res.ms}ms</div>`;
    else if (res.status === 'failed') h += `<div class="verdict bad">${res.mode === 'submit' ? 'WRONG ANSWER' : 'TESTS FAIL'} · ${res.passed}/${res.total}</div>`;
    else if (res.status === 'timeout') h += `<div class="verdict bad">TIME LIMIT</div><div class="errbox">${esc(res.message)}</div>`;
    else h += `<div class="verdict bad">${res.status === 'error' ? 'ERROR' : 'CRASH'}</div><div class="errbox">${esc(res.message)}</div>`;
    if (res.status === 'accepted' && res.mode === 'run') h += `<div class="small mono muted">submit runs the hidden tests too</div>`;
    (res.results || []).forEach(r => {
      h += r.hidden
        ? `<div class="tline ${r.ok ? 'ok' : 'bad'}"><span class="st">${r.ok ? 'pass' : 'fail'}</span><span>hidden test ${r.n}${r.error ? ' · ' + esc(r.error) : ''}</span></div>`
        : `<div class="tline ${r.ok ? 'ok' : 'bad'}"><span class="st">${r.ok ? 'pass' : 'fail'}</span><span>test ${r.n}</span>
            <div class="kv"><span class="muted">input</span><pre>${esc(r.call)}</pre></div>
            ${r.error ? `<div class="kv"><span class="muted">error</span><pre>${esc(r.error)}</pre></div>` : `<div class="kv"><span class="muted">output</span><pre>${esc(r.got)}</pre></div><div class="kv"><span class="muted">expected</span><pre>${esc(r.expected)}</pre></div>`}</div>`;
    });
    if (res.stdout && res.stdout.trim()) h += `<details><summary class="small mono muted">stdout</summary><div class="stdout">${esc(res.stdout)}</div></details>`;
    if (res.status !== 'accepted') h += `<div class="row"><button class="btn sm" id="why">ask Claude what's wrong</button></div><div id="whyout"></div>`;
    else if (res.mode === 'submit' && it.links?.length) h += `<div class="small muted">Log it there too: copy, then submit on ${it.links.map(l => `<a href="${esc(l.url)}" target="_blank" rel="noopener">${esc(l.label)}</a>`).join(', ')}.</div>`;
    box.innerHTML = h;
    const why = $('#why');
    if (why) why.onclick = async () => {
      why.disabled = true;
      why.innerHTML = DOTS + ' reading your code';
      const r = await api('/api/explain', { id: it.id, code, result: res });
      why.remove();
      $('#whyout').innerHTML = r.error ? `<div class="errbox">${esc(r.error)}</div>` : `<div class="note prose small">${md(r.diagnosis || '')}${r.hint ? `<p><b>nudge:</b> ${esc(r.hint)}</p>` : ''}</div>`;
    };
  }
}

/* autocomplete + signature help, backed by jedi on the local server */
const KIND = { function: 'fn', module: 'mod', class: 'class', instance: 'var', keyword: 'kw', param: 'arg', statement: 'var', attr: 'attr', property: 'prop', path: 'path' };
function intellisense(cm, it, host) {
  if (!CodeMirror.showHint || S.health.complete === false) return;
  let cache = null;
  const wordAt = () => {
    const cur = cm.getCursor(), line = cm.getLine(cur.line);
    let s = cur.ch;
    while (s > 0 && /\w/.test(line[s - 1])) s--;
    return { cur, start: s, word: line.slice(s, cur.ch), before: line.slice(0, s) };
  };
  const rank = (items, w) => {
    const lw = w.toLowerCase(), exact = [], pre = [], sub = [];
    for (const x of items) {
      const n = x.t.toLowerCase();
      if (!lw) pre.push(x);
      else if (x.t.startsWith(w)) exact.push(x);
      else if (n.startsWith(lw)) pre.push(x);
      else if (lw.length > 1 && n.includes(lw)) sub.push(x);
    }
    return exact.concat(pre, sub);
  };
  const build = (items, w, start, cur) => {
    const list = rank(items, w).filter(x => x.t !== w).slice(0, 60).map(x => ({ text: x.t,
      render: el => { el.innerHTML = `<span class="h-n">${esc(x.t)}</span><span class="h-k">${KIND[x.k] || x.k || ''}</span>`; } }));
    return list.length ? { list, from: CodeMirror.Pos(cur.line, start), to: CodeMirror.Pos(cur.line, cur.ch) } : null;
  };
  const hint = (c, done) => {
    const { cur, start, word, before } = wordAt();
    const key = `${cur.line}|${start}|${before}`;
    if (cache && cache.key === key) return done(build(cache.items, word, start, cur));
    const col = word.startsWith('_') ? cur.ch : start;   // ask at the word start so local filtering sees every candidate
    api('/api/complete', { id: it.id, code: cm.getValue(), line: cur.line + 1, col, want: 'complete' }).then(r => {
      cache = { key, items: r.items || [] };
      const now = wordAt();
      done(now.start === start && now.cur.line === cur.line ? build(cache.items, now.word, start, now.cur) : null);
    });
  };
  hint.async = true;
  const opts = { hint, completeSingle: false, alignWithWord: true, closeCharacters: /[\s()\[\]{};:>,=+\-*\/%<!&|^~"'#]/ };
  cm.on('inputRead', (c, ch) => {
    if (ch.origin !== '+input' || c.state.completionActive) return;
    const t = ch.text.join('');
    if (!/^[\w.]$/.test(t)) return;
    const tok = c.getTokenAt(c.getCursor());
    if (tok.type && /string|comment/.test(tok.type)) return;
    const { word } = wordAt();
    if (t === '.' || (word && !/^\d/.test(word))) c.showHint(opts);
  });
  cm.addKeyMap({ 'Ctrl-Space': c => c.showHint(opts) });

  const tip = document.createElement('div');
  tip.className = 'sigtip';
  tip.hidden = true;
  host.after(tip);
  let sigT = null, sigTick = 0;
  const inCall = txt => {
    let depth = 0;
    for (let i = txt.length - 1; i >= 0; i--) {
      const ch = txt[i];
      if (ch === ')' || ch === ']') depth++;
      else if (ch === '(' || ch === '[') { if (depth === 0) return ch === '('; depth--; }
    }
    return false;
  };
  cm.on('cursorActivity', () => {
    clearTimeout(sigT);
    sigT = setTimeout(async () => {
      const cur = cm.getCursor();
      const txt = cm.getRange(CodeMirror.Pos(Math.max(0, cur.line - 4), 0), cur).replace(/#[^\n]*/g, '');
      if (!inCall(txt)) { tip.hidden = true; return; }
      const my = ++sigTick;
      const r = await api('/api/complete', { id: it.id, code: cm.getValue(), line: cur.line + 1, col: cur.ch, want: 'sig' });
      if (my !== sigTick) return;
      if (!r.sig) { tip.hidden = true; return; }
      const g = r.sig;
      tip.innerHTML = `<span class="sig-n">${esc(g.name)}</span>(${g.params.map((x, i) => i === g.index ? `<b>${esc(x)}</b>` : esc(x)).join(', ')})${g.doc ? `<span class="sig-d">${esc(g.doc)}</span>` : ''}`;
      tip.hidden = false;
    }, 180);
  });
}

/* dictation via the Web Speech API (Chrome / Edge) */
let REC = null;
function stopDictation() { if (REC) { try { REC.stop(); } catch (e) { } REC = null; } }
function dictation(field, btn, idleLabel = 'dictate') {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { btn.disabled = true; btn.title = 'Voice dictation needs Chrome or Edge'; return; }
  btn.onclick = () => {
    if (REC) { stopDictation(); return; }
    const rec = new SR();
    rec.lang = 'en-IN';
    rec.continuous = true;
    rec.interimResults = true;
    const base = field.value ? field.value.replace(/\s*$/, ' ') : '';
    rec.onresult = e => {
      let fin = '', interim = '';
      for (let i = 0; i < e.results.length; i++) e.results[i].isFinal ? (fin += e.results[i][0].transcript + ' ') : (interim += e.results[i][0].transcript);
      field.value = base + fin + interim;
      field.dispatchEvent(new Event('input'));
    };
    rec.onerror = ev => { if (ev.error !== 'no-speech' && ev.error !== 'aborted') toast('mic: ' + ev.error); };
    rec.onend = () => { btn.classList.remove('rec'); btn.textContent = idleLabel; if (REC === rec) REC = null; };
    rec.start();
    REC = rec;
    btn.classList.add('rec');
    btn.textContent = 'stop';
  };
}

/* recall / math / intuition */
function viewAnswer(m, it) {
  const p = P(it.id);
  m.innerHTML = `<div class="wrap narrow">${head(it)}
    <section class="panel prose" id="prompt-panel" style="padding-right:46px">${md(it.prompt)}<div id="hints"></div></section>
    <section class="panel answer-box focusable">
      <div class="row spread"><span class="eyebrow">your answer</span><span class="small muted">answer out loud, the way you would in the room</span></div>
      <textarea id="ans" data-gramm="false" data-gramm_editor="false" data-enable-grammarly="false" placeholder="type, or hit dictate and talk · ctrl+enter grades">${esc(p.ans || '')}</textarea>
      <div class="row"><button class="btn pri" id="grade">Grade with Claude</button><button class="btn" id="dict">dictate</button><button class="btn" id="reveal">reveal answer</button><span id="hint-row"></span></div>
      <div id="gradeout"></div>
    </section>
    <section class="panel prose reveal" id="model" hidden></section>
    <div id="assist"></div>
  </div>`;
  const ta = $('#ans');
  ta.oninput = () => { p.ans = ta.value; save(); };
  autoGrow(ta, 170, .6);
  ta.onkeydown = e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $('#grade').click(); } };
  dictation(ta, $('#dict'));
  hintsInto(it, $('#hints'), $('#hint-row'));
  expandable($('#prompt-panel'));
  assistant(it, $('#assist'), () => 'ANSWER DRAFT:\n' + ta.value);
  if (!S.health.grader) { $('#grade').disabled = true; $('#grade').title = 'claude CLI not found: grading is off'; }
  const showModel = (hitI, missI) => {
    const kp = it.key_points || [], cls = i => hitI ? (hitI.includes(i) ? 'hit' : missI?.includes(i) ? 'miss' : 'na') : 'na';
    $('#model').hidden = false;
    $('#model').innerHTML = `<div class="eyebrow">model answer</div>${md(it.answer)}${kp.length ? `<div class="eyebrow" style="margin:10px 0 6px">key points</div><ul class="kp">${kp.map((k, i) => `<li class="${cls(i)}"><span>${mdInline(k)}</span></li>`).join('')}</ul>` : ''}${links(it)}`;
    $('#model').style.paddingRight = '46px';
    expandable($('#model'));
  };
  $('#grade').onclick = async () => {
    const ans = ta.value.trim();
    if (!ans) { toast('say or type an answer first'); return; }
    stopDictation();
    const b = $('#grade');
    b.disabled = true;
    b.innerHTML = DOTS + ' grading';
    $('#gradeout').innerHTML = working('grading against the rubric · about 15 s');
    const r = await api('/api/grade', { id: it.id, answer: ans });
    b.disabled = false;
    b.textContent = 'Grade again';
    const out = $('#gradeout');
    if (r.error) { out.innerHTML = `<div class="errbox">${esc(r.error)}</div>`; return; }
    const sc = Math.max(0, Math.min(3, parseInt(r.score, 10) || 0));
    out.innerHTML = `<div class="score"><div class="score-n s${sc}">${sc}</div><div><div class="verdict ${sc >= 2 ? 'ok' : 'bad'}">${SCORE_WORD[sc]}</div><div class="small">${esc(r.verdict || '')}</div></div></div>
      ${r.errors?.length ? `<div class="errbox">${r.errors.map(e => '• ' + esc(e)).join('<br>')}</div>` : ''}
      ${r.feedback ? `<div class="prose">${md(r.feedback)}</div>` : ''}
      ${r.followup ? `<div class="note prose small"><b class="mono">follow-up</b> ${md(r.followup)}</div>` : ''}`;
    showModel(r.hit || [], r.missed || []);
    const first = p.st !== 'solved';
    p.score = sc; p.n = (p.n || 0) + 1; p.t = Date.now();
    if (sc >= 2) p.st = 'solved'; else if (p.st !== 'solved') p.st = 'tried';
    schedule(it.id, sc);
    hit(sc >= 2);
    addXP(itemXP(it) * [0, .25, .6, 1][sc] * (first ? 1 : .25) * comboMult(), SCORE_WORD[sc]);
    if (sc === 3) { celebrate(first); sound('win'); } else if (sc === 2) sound('ding'); else sound('fail');
    if (sc >= 2) questDone(it);
    $('.item-head .pill').outerHTML = statusPill(it.id);
    save();
  };
  $('#reveal').onclick = () => {
    stopDictation();
    showModel();
    const out = $('#gradeout');
    out.innerHTML = `<div class="eyebrow">how did you do?</div><div class="rate"><button data-q="0">1 · again<small>blanked</small></button><button data-q="1">2 · hard<small>partial</small></button><button data-q="2">3 · good<small>core right</small></button><button data-q="3">4 · easy<small>could teach it</small></button></div>`;
    $$('.rate button', out).forEach(bt => bt.onclick = () => {
      const q = +bt.dataset.q, first = p.st !== 'solved';
      p.score = q; p.n = (p.n || 0) + 1;
      if (q >= 2) p.st = 'solved'; else if (p.st !== 'solved') p.st = 'tried';
      schedule(it.id, q);
      hit(q >= 2);
      addXP(itemXP(it) * [0, .2, .5, .7][q] * (first ? 1 : .25) * comboMult(), 'self-rated');
      if (q >= 2) sound('ding');
      out.innerHTML = `<div class="small mono muted">saved · ${q < 2 ? 'back in your review queue in 10 minutes' : 'scheduled for spaced review'}</div>`;
      if (q >= 2) questDone(it);
      $('.item-head .pill').outerHTML = statusPill(it.id);
      save();
    });
    $('#model').scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' });
  };
}

/* puzzles */
function parseNum(s) {
  s = String(s).trim().toLowerCase().replace(/\s+/g, '').replace(/,/g, '');
  if (!s) return NaN;
  const pct = s.endsWith('%');
  if (pct) s = s.slice(0, -1);
  let v;
  const fr = s.match(/^(-?\d+(?:\.\d+)?)\/(-?\d+(?:\.\d+)?)$/);
  if (fr) v = parseFloat(fr[1]) / parseFloat(fr[2]);
  else if (/^-?(\d+\.?\d*|\.\d+)(e-?\d+)?$/.test(s)) v = parseFloat(s);
  else return NaN;
  return pct ? v / 100 : v;
}
function checkPuzzle(it, input) {
  const cands = [it.final_answer, ...(it.accept || [])].map(String), x = parseNum(input);
  if (!isNaN(x)) for (const c of cands) {
    const y = parseNum(c);
    if (isNaN(y)) continue;
    const tol = it.answer_tol ?? (Number.isInteger(y) ? 1e-9 : 2e-3 * Math.abs(y));
    if (Math.abs(x - y) <= tol) return true;
  }
  const norm = s => String(s).trim().toLowerCase().replace(/\s+/g, ' ');
  return cands.some(c => norm(c) === norm(input));
}
function viewPuzzle(m, it) {
  const p = P(it.id);
  m.innerHTML = `<div class="wrap narrow">${head(it)}
    <section class="panel prose crt" id="prompt-panel" style="padding-right:46px">${md(it.prompt)}<div id="hints"></div></section>
    <section class="panel answer-box focusable">
      <label class="eyebrow" for="pans">your answer · number, fraction like 1/3, or a word</label>
      <div class="row"><input id="pans" class="big" type="text" autocomplete="off"><button class="btn pri" id="check">check</button><button class="btn" id="reveal">reveal</button><span id="hint-row"></span></div>
      <div id="pout"></div>
    </section>
    <section class="panel prose reveal" id="model" hidden></section>
    <div id="assist"></div></div>`;
  const inp = $('#pans');
  setTimeout(() => inp.focus(), 20);
  hintsInto(it, $('#hints'), $('#hint-row'));
  expandable($('#prompt-panel'));
  assistant(it, $('#assist'), () => 'MY ANSWER SO FAR: ' + inp.value);
  let tries = 0;
  const reveal = () => { $('#model').hidden = false; $('#model').style.paddingRight = '46px'; $('#model').innerHTML = `<div class="eyebrow">answer · <span class="mono">${esc(it.final_answer)}</span></div>${md(it.answer)}${links(it)}`; expandable($('#model')); };
  const check = () => {
    const v = inp.value.trim();
    if (!v) return;
    tries++;
    if (checkPuzzle(it, v)) {
      const first = p.st !== 'solved';
      p.st = 'solved'; p.n = (p.n || 0) + 1;
      hit(true);
      schedule(it.id, tries === 1 ? 3 : 2);
      addXP(itemXP(it) * (p.peek ? .3 : [1, .6, .4][Math.min(tries, 3) - 1]) * (first ? 1 : .25) * comboMult(), tries === 1 ? 'FIRST TRY' : 'solved');
      $('#pout').innerHTML = `<div class="verdict ok">CORRECT${tries === 1 ? ' · FIRST TRY' : ''}</div>`;
      questDone(it);
      celebrate(first && tries === 1);
      sound('win');
      reveal();
    } else {
      if (p.st !== 'solved') p.st = 'tried';
      hit(false);
      schedule(it.id, 0);
      sound('fail');
      $('#pout').innerHTML = `<div class="verdict bad">NOT QUITE · TRY ${tries}</div>${tries >= 3 ? '<div class="small muted">stuck? reveal shows the worked solution</div>' : ''}`;
    }
    $('.item-head .pill').outerHTML = statusPill(it.id);
    save();
  };
  $('#check').onclick = check;
  inp.onkeydown = e => { if (e.key === 'Enter') check(); };
  $('#reveal').onclick = () => { p.peek = true; save(); reveal(); };
}

/* ---------- review ---------- */
function viewReview(m) {
  const due = dueIds(), missed = missedIds().filter(id => !due.includes(id));
  const list = (ids, empty) => ids.length ? `<div class="irows">${ids.slice(0, 300).map(irow).join('')}</div>` : `<div class="empty small">${empty}</div>`;
  m.innerHTML = `<div class="wrap narrow">
    <div><div class="eyebrow">Spaced repetition</div><h1>Review<span class="blink">_</span></h1></div>
    <section class="panel grid" style="gap:10px"><div class="row spread"><h2>Due now · ${due.length}</h2>${due.length ? '<button class="btn pri" id="go-due">start »</button>' : ''}</div>${list(due, 'Nothing due. Misses return after 10 minutes; clears return after 1 to 3 days, then longer.')}</section>
    <section class="panel grid" style="gap:10px"><div class="row spread"><h2>Missed, not yet cleared · ${missed.length}</h2>${missed.length ? '<button class="btn" id="go-miss">start »</button>' : ''}</div>${list(missed, 'No misses yet.')}</section></div>`;
  const start = (ids, label) => { S.ctx = { label, ids }; go(ids[0]); };
  if ($('#go-due')) $('#go-due').onclick = () => start(due, 'Review');
  if ($('#go-miss')) $('#go-miss').onclick = () => start(missed, 'Missed');
}

/* ---------- sprint ---------- */
function viewSprint(m) {
  if (S.sprint && !S.sprint.done && S.sprint.i < S.sprint.deck.length) return sprintCard(m);
  if (S.sprint && S.sprint.done) return sprintEnd(m);
  const theory = S.tracks.filter(t => t.id !== 'dsa' && trackStats(t.id).total);
  const sel = S.sprintSel || (S.sprintSel = new Set(theory.map(t => t.id)));
  m.innerHTML = `<div class="wrap narrow">
    <div><div class="eyebrow">Compete</div><h1>Sprint<span class="blink">_</span></h1><p class="muted">Rapid flash rounds from recall, math, intuition and puzzle items. Say it out loud, reveal, rate. Good answers in a row build a combo that multiplies XP.</p></div>
    <section class="panel grid crt" style="gap:14px">
      <div class="eyebrow">tracks</div>
      <div class="chipbar" id="sp-tracks">${theory.map(t => `<button data-t="${t.id}" class="${sel.has(t.id) ? 'on' : ''}">${esc(t.title)}</button>`).join('')}</div>
      <div class="row"><button class="btn sm" id="sp-all">all</button><button class="btn sm" id="sp-llm">LLM focus</button><button class="btn sm" id="sp-none">none</button></div>
      <div class="row"><span class="eyebrow">cards</span><div class="chipbar" id="sp-n">${[10, 20, 30].map(n => `<button data-n="${n}" class="${n === 10 ? 'on' : ''}">${n}</button>`).join('')}</div>
        <label class="row small" style="gap:6px"><input type="checkbox" id="sp-prio" checked> ★★★ first</label></div>
      <div class="row"><button class="btn gold" id="sp-go">PRESS START</button><span class="small muted">keys: <kbd>space</kbd> reveal · <kbd>1</kbd>–<kbd>4</kbd> rate</span></div>
      ${S.prog.best_sprint ? `<div class="small mono muted">best: ${S.prog.best_sprint.good}/${S.prog.best_sprint.n} · +${S.prog.best_sprint.xp} xp</div>` : ''}
    </section></div>`;
  const paint = () => $$('#sp-tracks button').forEach(b => b.classList.toggle('on', sel.has(b.dataset.t)));
  $$('#sp-tracks button').forEach(b => b.onclick = () => { sel.has(b.dataset.t) ? sel.delete(b.dataset.t) : sel.add(b.dataset.t); paint(); });
  $('#sp-all').onclick = () => { theory.forEach(t => sel.add(t.id)); paint(); };
  $('#sp-none').onclick = () => { sel.clear(); paint(); };
  $('#sp-llm').onclick = () => { sel.clear(); ['transformers', 'pretraining', 'posttraining', 'inference', 'reasoning'].forEach(t => sel.add(t)); paint(); };
  let n = 10;
  $$('#sp-n button').forEach(b => b.onclick = () => { n = +b.dataset.n; $$('#sp-n button').forEach(x => x.classList.toggle('on', x === b)); });
  $('#sp-go').onclick = () => {
    let pool = S.order.filter(id => { const it = S.byId[id]; return sel.has(it.track) && it.type !== 'code'; });
    if (!pool.length) { toast('pick at least one track'); return; }
    const prio = $('#sp-prio').checked;
    const w = id => { const it = S.byId[id], st = status(id); return Math.random() + (st === 'solved' ? 0 : .6) + (st === 'tried' ? .4 : 0) + (prio ? ((it.priority || 2) - 2) * .5 : 0); };
    pool = pool.map(id => [id, w(id)]).sort((a, b) => b[1] - a[1]).slice(0, n).map(x => x[0]);
    S.sprint = { deck: pool, i: 0, res: [], xp: 0, t0: Date.now(), revealed: -1, done: false };
    S.combo = 0;
    sound('coin');
    viewSprint(m);
  };
}
function sprintCard(m) {
  const sp = S.sprint, id = sp.deck[sp.i], it = S.byId[id];
  const pip = j => j < sp.i ? (sp.res[j] >= 2 ? 'ok' : sp.res[j] === 1 ? 'mid' : 'bad') : j === sp.i ? 'cur' : '';
  m.innerHTML = `<div class="wrap narrow">
    <div class="row spread"><div class="pips">${sp.deck.map((_, j) => `<i class="${pip(j)}"></i>`).join('')}</div><span class="combo">${S.combo >= 2 ? 'COMBO x' + S.combo : ''}</span></div>
    <section class="panel flash crt">
      <div class="row spread"><div class="row" style="gap:8px">${tagT(it.type)}${diffD(it.difficulty)}<span class="small muted">${esc(trackOf(it.track).title)} / ${esc(it.concept)}</span></div><span class="small mono muted">${sp.i + 1}/${sp.deck.length} · +${sp.xp} xp</span></div>
      <h2>${esc(it.title)}</h2><div class="prose">${md(it.prompt)}</div>
      ${it.type === 'puzzle' ? `<div class="row"><input id="sp-ans" class="big" type="text" placeholder="your answer" style="flex:1;font:600 1rem var(--f-mono);padding:9px"><button class="btn pri" id="sp-check">check</button></div>` : ''}
      <div id="sp-back"></div>
      ${it.type === 'puzzle' ? '' : `<div class="row" id="sp-rev-row"><button class="btn pri" id="sp-rev">reveal <kbd style="margin-left:6px">space</kbd></button><span class="small muted">say your answer out loud first</span></div>`}
    </section>
    <div class="row spread"><a class="small mono" href="#/p/${encodeURIComponent(id)}">open full item</a><button class="btn sm" id="sp-quit">end sprint</button></div></div>`;
  const back = $('#sp-back');
  const rate = q => {
    if (sp.done || sp.res.length > sp.i) return;
    sp.res.push(q);
    const p = P(id), first = p.st !== 'solved';
    if (q >= 2) p.st = 'solved'; else if (p.st !== 'solved') p.st = 'tried';
    p.score = q;
    schedule(id, q);
    hit(q >= 2);
    const g = Math.round(itemXP(it) * (it.type === 'puzzle' ? (q >= 2 ? 1 : 0) : [0, .2, .5, .7][q]) * (first ? 1 : .4) * comboMult());
    if (g > 0) { sp.xp += g; addXP(g); }
    if (q >= 2) sound('ding'); else sound('fail');
    save();
    sp.i++;
    if (sp.i >= sp.deck.length) { sp.done = true; sprintEnd(m); } else setTimeout(() => sprintCard(m), q >= 2 ? 150 : 320);
  };
  const reveal = () => {
    if (sp.revealed === sp.i) return;
    sp.revealed = sp.i;
    $('#sp-rev-row')?.remove();
    back.innerHTML = `<div class="reveal prose" style="padding-top:12px">${md(it.answer)}${it.key_points?.length ? `<ul class="kp">${it.key_points.map(k => `<li class="na"><span>${mdInline(k)}</span></li>`).join('')}</ul>` : ''}</div>
      <div class="rate" style="margin-top:12px"><button data-q="0">1 · again<small>blanked</small></button><button data-q="1">2 · hard<small>partial</small></button><button data-q="2">3 · good<small>core right</small></button><button data-q="3">4 · easy<small>could teach it</small></button></div>`;
    $$('.rate button', back).forEach(b => b.onclick = () => rate(+b.dataset.q));
  };
  if (it.type === 'puzzle') {
    const inp = $('#sp-ans');
    setTimeout(() => inp.focus(), 20);
    const chk = () => {
      if (sp.revealed === sp.i) return;
      sp.revealed = sp.i;
      const ok = checkPuzzle(it, inp.value);
      back.innerHTML = `<div class="verdict ${ok ? 'ok' : 'bad'}">${ok ? 'CORRECT' : 'ANSWER: ' + esc(it.final_answer)}</div><div class="prose small">${md(it.answer)}</div><button class="btn pri" id="sp-next">next <kbd style="margin-left:6px">enter</kbd></button>`;
      $('#sp-next').onclick = () => rate(ok ? 3 : 0);
      setTimeout(() => $('#sp-next')?.focus(), 20);
    };
    $('#sp-check').onclick = chk;
    inp.onkeydown = e => { if (e.key === 'Enter') chk(); };
  } else $('#sp-rev').onclick = reveal;
  $('#sp-quit').onclick = () => { sp.done = true; sp.deck = sp.deck.slice(0, sp.i); sprintEnd(m); };
  S.sprintKeys = e => {
    if (!location.hash.startsWith('#/sprint') || !S.sprint || S.sprint.done || e.target.matches('input, textarea')) return;
    if (e.code === 'Space' && it.type !== 'puzzle') { e.preventDefault(); reveal(); }
    else if (/^[1-4]$/.test(e.key) && sp.revealed === sp.i && it.type !== 'puzzle') rate(+e.key - 1);
  };
}
function sprintEnd(m) {
  const sp = S.sprint;
  S.sprintKeys = null;
  const n = sp.res.length, good = sp.res.filter(q => q >= 2).length, secs = Math.round((Date.now() - sp.t0) / 1000);
  const b = S.prog.best_sprint;
  const record = n >= 5 && (!b || good / n > b.good / b.n || (good / n === b.good / b.n && sp.xp > b.xp));
  if (record) { S.prog.best_sprint = { good, n, xp: sp.xp, at: Date.now() }; save(); }
  m.innerHTML = `<div class="wrap narrow"><section class="panel grid crt" style="gap:18px;text-align:center;padding:32px">
    <div class="verdict ${good / Math.max(n, 1) >= .6 ? 'ok' : 'bad'}">${n && good === n ? 'PERFECT RUN' : 'GAME OVER'}${record ? ' · NEW RECORD' : ''}</div>
    <div class="row" style="justify-content:center;gap:44px">
      <div><div class="big-num">${good}/${n}</div><div class="small mono muted">good or better</div></div>
      <div><div class="big-num" style="color:var(--amber)">+${sp.xp}</div><div class="small mono muted">xp</div></div>
      <div><div class="big-num">${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, '0')}</div><div class="small mono muted">time</div></div></div>
    <div class="row" style="justify-content:center"><button class="btn gold" id="again">CONTINUE?</button><a class="btn" href="#/review">review misses</a></div>
  </section></div>`;
  if (n && good / n >= .8) { celebrate(true); sound('lvl'); }
  $('#again').onclick = () => { S.sprint = null; viewSprint(m); };
}

/* ---------- personal bests ---------- */
function viewBests(m) {
  const days = [...Array(21)].map((_, i) => { const d = new Date(); d.setDate(d.getDate() - (20 - i)); return { k: dayKey(d), x: S.prog.days[dayKey(d)] || 0, d }; });
  const mx = Math.max(1, ...days.map(d => d.x));
  const byType = Object.keys(TYPE_LABEL).map(t => { const ids = S.order.filter(id => S.byId[id].type === t); return [t, ids.filter(id => status(id) === 'solved').length, ids.length]; });
  const L = levelOf(S.prog.xp), b = S.prog.best_sprint;
  m.innerHTML = `<div class="wrap narrow">
    <div><div class="eyebrow">Compete</div><h1>Personal bests<span class="blink">_</span></h1></div>
    <div class="kpis"><div class="kpi"><b>Lv ${L}</b><span>${esc(lvlName(L))}</span></div><div class="kpi"><b>${fmt(S.prog.xp)}</b><span>total xp</span></div>
      <div class="kpi"><b>${S.prog.streak.best}d</b><span>best streak</span></div><div class="kpi"><b>x${S.prog.best_combo || 0}</b><span>best combo</span></div></div>
    <section class="panel grid" style="gap:10px"><div class="row spread"><h2>XP per day</h2><span class="small mono muted">last 21 days · peak ${fmt(mx)}</span></div>
      <div class="bars">${days.map(d => `<i style="height:${(d.x / mx * 100).toFixed(1)}%" title="${d.k}: ${d.x} XP"></i>`).join('')}</div>
      <div class="bars-x">${days.map((d, i) => `<span>${i % 3 === 0 ? d.d.getDate() : ''}</span>`).join('')}</div></section>
    <div class="grid g3">
      <section class="panel"><h3>Best sprint</h3><div class="big-num" style="margin-top:8px">${b ? `${b.good}/${b.n}` : '--'}</div><div class="small mono muted">${b ? `+${b.xp} xp · ${new Date(b.at).toLocaleDateString()}` : 'run a sprint to set one'}</div></section>
      <section class="panel"><h3>Cleared by type</h3><div class="grid" style="gap:6px;margin-top:10px">${byType.filter(x => x[2]).map(([t, s, n]) => `<div class="row spread small mono"><span>${t}</span><span>${s}/${n}</span></div>`).join('')}</div></section>
      <section class="panel"><h3>Medals</h3><div class="grid" style="gap:6px;margin-top:10px">${S.tracks.map(t => { const s = trackStats(t.id); return s.total && s.pct >= .25 ? `<div class="row spread small"><span>${esc(t.title)}</span>${medal(s.pct)}</div>` : ''; }).join('') || '<div class="small muted">Clear 25% of a track for bronze.</div>'}</div></section>
    </div></div>`;
}

/* ---------- global keys + boot ---------- */
document.addEventListener('keydown', e => {
  if (S.sprintKeys) S.sprintKeys(e);
  if (e.key === 'Escape') { closeMenus(); if (S.closeMax && !e.defaultPrevented) S.closeMax(); }
  if (e.key === 'Enter' && !e.defaultPrevented && $('#q-next') && !e.target.closest('input, textarea, .CodeMirror, button, a')) { e.preventDefault(); $('#q-next').click(); }
  if (e.altKey && (e.key === 'ArrowRight' || e.key === 'ArrowLeft') && location.hash.startsWith('#/p/')) {
    const b = e.key === 'ArrowRight' ? $('#next') : $('#prev');
    if (b && !b.disabled) { e.preventDefault(); b.click(); }
  }
});
document.addEventListener('click', e => {
  const btn = e.target.closest('.dd-btn');
  if (btn) {
    const panel = $('#dd-' + btn.dataset.dd), open = panel.hidden;
    closeMenus();
    panel.hidden = !open;
    btn.setAttribute('aria-expanded', String(open));
    return;
  }
  if (!e.target.closest('.dd-panel')) closeMenus();
});

async function boot() {
  try {
    const [c, p, h] = await Promise.all([
      fetch('/api/content').then(r => r.json()),
      fetch('/api/progress').then(r => r.json()),
      fetch('/api/health').then(r => r.json()).catch(() => ({})),
    ]);
    S.tracks = c.tracks || [];
    S.items = c.items || [];
    S.warning = c.warning;
    S.byId = Object.fromEntries(S.items.map(i => [i.id, i]));
    S.health = h || {};
    const b = blankProg();
    S.prog = Object.assign(b, p || {});
    S.prog.settings = Object.assign(blankProg().settings, (p && p.settings) || {});
    S.prog.streak = Object.assign(blankProg().streak, (p && p.streak) || {});
    S.prog.starred = (p && p.starred) || [];
  } catch (e) {
    $('#main').innerHTML = `<div class="wrap narrow"><div class="panel empty"><h2>Server offline<span class="blink">_</span></h2><p class="mono small">python server.py</p></div></div>`;
    return;
  }
  buildOrder();
  applyTheme();
  renderTop();
  $('#theme-btn').onclick = () => { const o = ['system', 'light', 'dark'], s = S.prog.settings; s.theme = o[(o.indexOf(s.theme) + 1) % 3]; applyTheme(); save(); };
  $('#sound-btn').onclick = () => { S.prog.settings.sound = !S.prog.settings.sound; applyTheme(); save(); if (S.prog.settings.sound) sound('coin'); };
  window.addEventListener('hashchange', route);
  route();
  setInterval(renderTop, 60000);
}
boot();
