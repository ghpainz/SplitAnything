'use strict';
const $ = id => document.getElementById(id);
const VOICE_CSS = ['#7a6bff', '#2f95ff', '#35cfee', '#3fdd7c', '#ffc23a', '#ff4d79'];
const colorOf = s => s.voice === null ? (s.kind === 'percussion' ? '#c9b8a4' : '#d5d3ea') : VOICE_CSS[s.voice];
const SOLF = { C: 'Do', D: 'Re', E: 'Mi', F: 'Fa', G: 'Sol', A: 'La', B: 'Si' };
const el = (tag, props = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'class') n.className = v; else if (k === 'style') n.style.cssText = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (k in n && k !== 'list') n[k] = v; else n.setAttribute(k, v);
  }
  n.append(...kids.flat().filter(x => x !== null && x !== undefined)); return n;
};
const svg = d => { const t = document.createElement('template'); t.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`; return t.content.firstChild; };
const voiceCount = n => `${n} ${n === 1 ? 'voice' : 'voices'}`;
const clock = t => { t = Math.max(0, Math.floor(t)); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`; };
const size = b => b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${Math.round(b / 1e6)} MB`;

async function api(url, { raw, ...opt } = {}) {
  let r;
  try { r = await fetch(url, opt); } catch { throw new Error('Can\'t reach the app engine. Reopen the app.'); }
  if (!r.ok) { let m = 'Something went wrong.'; try { const d = (await r.json()).detail; if (typeof d === 'string') m = d; } catch { /* no body */ } throw new Error(m); }
  return raw ? r : r.json();
}
const post = (url, body) => api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
const guard = fn => async (...a) => { try { return await fn(...a); } catch (e) { toast(e.message); } };

let status = null, project = null, names = localStorage.names || 'letters';
const player = new Player();

/* ---------- Home ---------- */
async function refreshHome() {
  status = await api('/api/status');
  $('hw').textContent = status.gpu ? '' : 'No supported graphics card found. Splitting runs on the processor and takes much longer.';
  const list = await api('/api/projects');
  $('library').hidden = !list.length;
  $('projects').replaceChildren(...list.map(p => el('li', {}, el('div', { class: 'proj', role: 'button', tabIndex: 0, onclick: e => { if (!e.target.closest('.icon')) openProject(p.id); }, onkeydown: e => { if (e.key === 'Enter' && e.target === e.currentTarget) openProject(p.id); } },
    el('span', { class: 'dots' }, p.voices.map((v, i) => el('i', { style: `--c:${VOICE_CSS[v]};height:${12 + [6, 14, 20, 16, 10, 5][i % 6]}px` }))),
    el('div', {}, el('b', {}, p.name), el('small', {}, `${voiceCount(p.voices.length)} · ${p.key || 'no key'} · ${clock(p.duration)}`)),
    el('button', { class: 'icon', type: 'button', 'aria-label': `Delete ${p.name}`, onclick: () => confirmDelete(p) }, svg('<path d="M5 7h14M10 7V5h4v2M7 7l1 12h8l1-12"/>'))))));
  return list;
}
function confirmDelete(p) {
  sheet.open(el('div', {}, el('h2', {}, `Delete "${p.name}"?`), el('p', { class: 'sub' }, 'The split voices are permanently deleted from this computer. Files you exported and the original recording are not touched.'),
    el('button', { class: 'pill big', style: 'background:#ff453a', type: 'button', onclick: guard(async () => { await api(`/api/projects/${p.id}`, { method: 'DELETE' }); sheet.close(); refreshHome(); }) }, 'Delete'),
    el('button', { class: 'pill big', style: 'margin-top:8px;background:rgba(255,255,255,.12)', type: 'button', onclick: () => sheet.close(), 'data-focus': '' }, 'Cancel')));
}

/* ---------- Choose a file ---------- */
const accept = guard(async file => {
  if (!file) return;
  if (!/\.(wav|mp3|flac|mpe?g|mpga|mp2)$/i.test(file.name)) throw new Error('Only WAV, MP3, FLAC and MPEG files can be opened.');
  if (status?.job?.state === 'running') throw new Error('Wait for the current split to finish, or stop it first.');
  const form = new FormData(); form.append('file', file);
  toast('Reading the file…');
  const up = await api('/api/upload', { method: 'POST', body: form });
  setupSheet(up);
});
function choice(values, value, onChange) {
  const s = el('div', { class: 'seg wide' }, values.map(([v, t]) => el('button', { type: 'button', 'data-v': v }, t)));
  s.dataset.value = value; requestAnimationFrame(() => segmented(s, onChange)); return s;
}
function setupSheet(up) {
  const opt = { mode: 'auto', voices: 'auto' };
  const modeText = { auto: 'Works out by itself whether there is accompaniment.', acapella: 'No instruments in the recording. The audio is used as is, without the vocal extraction step.', song: 'The instrumental is separated first, then the vocals from each other.' };
  const mh = el('small', {}, modeText.auto);
  sheet.open(el('div', {}, el('h2', {}, up.name), el('p', { class: 'sub' }, `${clock(up.duration)} · ${up.format} · ${(up.rate / 1000)} kHz · ${up.mono ? 'mono' : 'stereo'}`),
    el('div', { class: 'field' }, el('span', {}, 'Recording type'), choice([['auto', 'Automatic'], ['acapella', 'Acapella'], ['song', 'Song']], 'auto', v => { opt.mode = v; mh.textContent = modeText[v]; }), mh),
    el('div', { class: 'field' }, el('span', {}, 'How many voices?'), choice([['auto', 'Detect'], ['1', '1'], ['2', '2'], ['3', '3'], ['4', '4'], ['5', '5'], ['6', '6']], 'auto', v => { opt.voices = v; }),
      el('small', {}, 'If you know the number, choose it for a more accurate result.')),
    el('button', { class: 'pill tint big', type: 'button', 'data-focus': '', onclick: guard(async () => {
      if (!(await ensureModels())) return;
      await post('/api/jobs', { upload_id: up.id, mode: opt.mode, voices: opt.voices === 'auto' ? null : +opt.voices });
      sheet.close(); watch();
    }) }, 'Split voices')));
}
async function ensureModels() {
  status = await api('/api/status');
  if (status.models.ready) return true;
  await post('/api/models/download');
  const bar = el('i'), info = el('p', { class: 'sub', style: 'margin-top:10px' }, 'Connecting…');
  let live = true;
  return new Promise((ok, no) => {
    sheet.open(el('div', {}, el('h2', {}, 'Downloading the separation models'), el('p', { class: 'sub' }, `A one-time download of ${size(status.models.missing_bytes)}. If it is interrupted, it picks up where it left off.`),
      el('div', { class: 'meter' }, bar), info), () => { if (live) { live = false; post('/api/models/cancel').catch(() => {}); ok(false); } });
    (async () => {
      while (live) {
        const m = (await api('/api/status')).models;
        if (m.ready) { live = false; return ok(true); }
        if (m.error) { live = false; sheet.close(); return no(new Error(m.error)); }
        if (m.total) { bar.style.transform = `scaleX(${m.done / m.total})`; info.textContent = `${size(m.done)} / ${size(m.total)} · ${m.label}`; }
        await new Promise(r => setTimeout(r, 400));
      }
    })().catch(no);
  });
}

/* ---------- Working ---------- */
let watching = false;
const pct = new Spring(0, x => { $('work-pct').textContent = Math.max(0, Math.min(100, Math.round(x))); }, { response: 1.1, damping: 1 });
const islandSpring = new Spring(0, x => {
  const i = $('island'); i.style.transform = `translateY(${(1 - x) * -80}px) scale(${.6 + .4 * x},${.7 + .3 * x})`; i.style.opacity = Math.min(1, x * 1.6);
}, { response: .5, damping: .7 });
function island(on) {
  const i = $('island');
  if (on) { i.hidden = false; islandSpring.done = null; islandSpring.to(1); } else if (!i.hidden) { islandSpring.done = () => { i.hidden = true; }; islandSpring.to(0); }
}
async function watch() {
  if (watching) return; watching = true;
  player.pause?.(); pct.set(0); showScreen('work'); wall.energy(.75); wall.active(null);
  try {
    while (true) {
      const j = (await api('/api/status')).job;
      if (!j) break;
      if (j.state === 'done') { pct.to(100); wall.spread(1); island(false); await new Promise(r => setTimeout(r, 650)); if (screenNow.id === 'work') await openProject(j.project); else toast(`"${j.name}" is ready`); refreshHome(); break; }
      if (j.state === 'error') { toast(j.error); goHome(); break; }
      if (j.state === 'cancelled') { goHome(); break; }
      const p = j.progress * 100; pct.to(p); wall.spread(.05 + j.progress * .9);
      $('work-stage').textContent = j.stage; $('work-detail').textContent = j.eta ? `${j.detail ? j.detail + ' · ' : ''}about ${j.eta > 90 ? Math.ceil(j.eta / 60) + ' min' : Math.ceil(j.eta / 5) * 5 + ' s'} left` : j.detail || '';
      const steps = $('work-steps'); if (steps.children.length !== j.steps.length) steps.replaceChildren(...j.steps.map(s => el('li', { title: s.name })));
      j.steps.forEach((s, i) => steps.children[i].style.setProperty('--f', s.done));
      $('island-title').textContent = j.stage; $('island-sub').textContent = `${Math.round(p)}% · ${j.name}`; $('ring').style.strokeDashoffset = 100 - p;
      await new Promise(r => setTimeout(r, 300));
    }
  } catch (e) { toast(e.message); goHome(); } finally { watching = false; island(false); }
}
const stopJob = guard(() => post('/api/jobs/cancel'));
$('work-cancel').onclick = stopJob; $('island-cancel').onclick = stopJob;

function goHome() {
  player.pause?.(); player.reset(); project = null; showScreen('home', -1); wall.spread(.06); wall.energy(.25); wall.levels(null); wall.active(null); wall.dim(0); refreshHome().catch(() => {});
}
$('back').onclick = goHome;

/* ---------- Result ---------- */
const note = n => names === 'letters' ? n : n.replace(/^([A-G])/, m => SOLF[m]);
const chordText = n => n === '—' ? n : n.split('/').map(note).join('/').replace(/#/g, '♯').replace(/([A-Goaeil])b(?=$|[^a-z]|m|d|a|s)/g, '$1♭');
const toneText = n => chordText(n);
const modeText = m => m === 'major' ? 'major' : 'minor';
let ui = {};

const openProject = guard(async id => {
  const p = await api(`/api/projects/${id}`);
  project = p; player.load(p);
  $('r-name').textContent = p.name;
  $('r-meta').textContent = `${voiceCount(p.voice_count)} · ${p.instrumental ? 'song' : 'acapella'} · ${(p.rate / 1000)} kHz ${p.mono ? 'mono' : 'stereo'}`;
  $('t-end').textContent = clock(p.duration);
  renderStems(); renderChords();
  showScreen('result'); wall.spread(1); wall.energy(.35); wall.dim(.35);
  requestAnimationFrame(() => { drawWaves(); stagger($('stems').children, { delay: 180 }); });
  tick(true);
});
function renderStems() {
  ui.rows = project.stems.map((s, i) => {
    const vol = el('div', { class: 'slider no-press', role: 'slider', tabIndex: 0, 'aria-label': `${s.name} volume`, style: `--fill:${colorOf(s)}` });
    const solo = el('button', { class: 'tog', type: 'button', title: 'Solo', 'aria-label': `Solo ${s.name}`, 'aria-pressed': false, onclick: () => { player.mix[i].solo = !player.mix[i].solo; player.apply(); } }, 'S');
    const mute = el('button', { class: 'tog', type: 'button', title: 'Mute', 'aria-label': `Mute ${s.name}`, 'aria-pressed': false, onclick: () => { player.mix[i].mute = !player.mix[i].mute; player.apply(); } }, svg('<path d="M4 10v4h3l5 4V6L7 10zM16 9l5 6M21 9l-5 6"/>'));
    const wave = el('div', { class: 'wave no-press', onclick: e => { const b = wave.getBoundingClientRect(); player.seek((e.clientX - b.left) / b.width * project.duration); } }, el('canvas'), el('canvas'));
    const row = el('li', { class: 'row', style: `--c:${colorOf(s)}` }, el('div', {}, el('b', {}, s.name), el('small', {}, s.range ? s.range.split('–').map(toneText).join(' – ') : s.note || '')), wave, vol, el('div', { class: 'acts' }, solo, mute));
    slider(vol, { value: 1, onInput: v => { player.mix[i].gain = v; player.apply(); } });
    return { row, wave, solo, mute };
  });
  $('stems').replaceChildren(...ui.rows.map(r => r.row));
  $('notes').replaceChildren(...(project.notes || []).map(n => el('li', {}, svg('<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.6v.1"/>'),
    el('span', {}, n.text, ' ', (n.times || []).slice(0, 8).map(t => el('button', { class: 'link', type: 'button', onclick: () => player.seek(t) }, clock(t) + ' '))))));
}
function drawWaves() {
  if (!project) return;
  ui.rows.forEach(({ wave }, i) => {
    const s = project.stems[i], w = wave.clientWidth, h = wave.clientHeight, dpr = devicePixelRatio || 1; if (!w) return;
    const n = Math.floor(w / 4), max = Math.max(.02, ...s.peaks);
    [...wave.children].forEach((c, k) => {
      c.width = w * dpr; c.height = h * dpr; const g = c.getContext('2d'); g.scale(dpr, dpr); g.fillStyle = k ? colorOf(s) : 'rgba(255,255,255,.27)';
      for (let j = 0; j < n; j++) {
        let v = 0; const a = Math.floor(j / n * s.peaks.length), b = Math.max(a + 1, Math.floor((j + 1) / n * s.peaks.length)); for (let q = a; q < b; q++) v = Math.max(v, s.peaks[q] || 0);
        const bar = Math.max(2, (v / max) ** .8 * h); g.beginPath(); g.roundRect(j * 4, (h - bar) / 2, 2.5, bar, 1.25); g.fill();
      }
    });
  });
}
new ResizeObserver(() => drawWaves()).observe($('stems'));
player.addEventListener('mix', () => {
  if (!ui.rows) return; const on = Array(6).fill(0);
  ui.rows.forEach((r, i) => {
    const a = player.audible(i), m = player.mix[i]; r.row.classList.toggle('off', !a); r.solo.classList.toggle('on', m.solo); r.mute.classList.toggle('on', m.mute);
    r.solo.setAttribute('aria-pressed', m.solo); r.mute.setAttribute('aria-pressed', m.mute);
    const v = project.stems[i].voice; if (v !== null) on[v] = a ? 1 : 0;
  });
  wall.active(on);
});

const PX = 96; // lane pixels per second
function renderChords() {
  const c = project.chords, seg = c.segments;
  $('lane').replaceChildren(...seg.map((s, i) => el('button', { class: `chip${s.root === null ? ' none' : ''}`, type: 'button', tabIndex: -1, style: `left:${s.start * PX}px;width:${Math.max(6, (s.end - s.start) * PX - 4)}px` }, (s.end - s.start) * PX > chordText(s.name).length * 9.5 + 20 ? chordText(s.name) : '')));
  $('key').replaceChildren(el('b', {}, c.segments.some(s => s.root !== null) ? `${toneText(c.key.name)} ${modeText(c.key.mode)}` : 'No chords found'),
    el('small', {}, Math.abs(c.tuning_cents) < 4 ? 'Tuning: A = 440 Hz' : `Tuning: ${Math.abs(Math.round(c.tuning_cents))} cents ${c.tuning_cents < 0 ? 'flat' : 'sharp'}`));
  $('progs').replaceChildren(...(c.progressions.length ? c.progressions.map(p => el('button', { class: 'prog', type: 'button', onclick: () => player.seek(p.times[0]) },
    el('div', { class: 'line' }, p.chords.map(x => el('span', {}, chordText(x)))),
    el('p', {}, `${p.roman.join(' – ')}${p.name ? ` · ${p.name}` : ''} · ${p.count} times`))) : [el('p', { style: 'color:var(--ink-2);padding:4px' }, 'No repeating progression was found. The chords are listed in order below.')]));
  ui.items = seg.map(s => s.root === null ? null : el('li', {}, el('button', { type: 'button', onclick: () => player.seek(s.start + .01) }, el('time', {}, clock(s.start)), el('b', {}, chordText(s.name)), el('span', {}, s.roman), el('span', {}, s.notes.map(toneText).join(' ')))));
  $('chord-list').replaceChildren(...ui.items.filter(Boolean)); ui.cur = -2;
}
const tabs = segmented($('tabs'), v => {
  for (const k of ['voices', 'chords']) $(`pane-${k}`).hidden = k !== v;
  const pane = $(`pane-${v}`); stagger(v === 'voices' ? $('stems').children : [...pane.querySelectorAll('.chord-head,.prog,.chord-list li')], { y: 18, step: 22 });
  if (v === 'voices') drawWaves();
});
const nameSeg = segmented($('names'), v => { names = localStorage.names = v; if (project) { const m = player.mix; renderChords(); ui.rows.forEach((r, i) => { const s = project.stems[i]; if (s.range) r.row.querySelector('small').textContent = s.range.split('–').map(toneText).join(' – '); }); player.mix = m; tick(true); } });
nameSeg.set(names);
$('copy').onclick = guard(async () => {
  const c = project.chords, lines = [`${project.name} — ${toneText(c.key.name)} ${modeText(c.key.mode)}`, '', ...c.segments.filter(s => s.root !== null).map(s => `${clock(s.start)}\t${chordText(s.name)}\t${s.roman}`)];
  if (c.progressions.length) lines.push('', 'Progressions', ...c.progressions.map(p => `${p.chords.map(chordText).join(' – ')} (${p.roman.join(' – ')}) × ${p.count}`));
  await navigator.clipboard.writeText(lines.join('\n')); toast('Chord list copied');
});

const scrub = slider($('scrub'), { value: 0, step: .01, format: v => clock(v * (project?.duration || 0)), onInput: v => { $('t-now').textContent = clock(v * project.duration); ui.preview = v * project.duration; }, onEnd: v => { ui.preview = null; player.seek(v * project.duration); } });
const laneSpring = new Spring(0, x => { $('lane').style.transform = `translate3d(${-x}px,0,0)`; }, { response: .34, damping: 1 });
function tick(force) {
  if (!project) return;
  const t = ui.preview ?? player.time;
  if (!stageDrag) player.playing && !force && Math.abs(laneSpring.x - t * PX) < 30 ? laneSpring.set(t * PX) : laneSpring.target !== t * PX && laneSpring.to(t * PX);
  if (!scrub.held) { scrub.set(t / project.duration); $('t-now').textContent = clock(t); }
  const seg = project.chords.segments, i = seg.findIndex(s => t >= s.start && t < s.end);
  if (i !== ui.cur) {
    $('lane').children[ui.cur]?.classList.remove('on'); $('lane').children[i]?.classList.add('on'); ui.items[ui.cur]?.classList.remove('on'); ui.items[i]?.classList.add('on');
    if (player.playing && !$('pane-chords').hidden) ui.items[i]?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    ui.cur = i; const s = seg[i], h = $('now-chord');
    h.textContent = s ? chordText(s.name) : '—'; $('now-roman').textContent = s?.roman || ''; $('now-notes').textContent = s?.notes?.map(toneText).join('\u2002') || '';
    animate(h, [{ transform: 'scale(.82)', filter: 'blur(7px)', opacity: .1 }, { transform: 'none', filter: 'blur(0px)', opacity: 1 }], { duration: REDUCED ? 1 : 520, easing: EASE.bouncy });
  }
  const p = t / project.duration; ui.rows.forEach(r => r.wave.style.setProperty('--p', p));
}
(function loop() {
  if (project) {
    tick();
    const lv = Array(6).fill(0); if (player.playing) project.stems.forEach((s, i) => { if (s.voice !== null) lv[s.voice] = player.level(i); }); wall.levels(lv);
  }
  requestAnimationFrame(loop);
})();
player.addEventListener('state', () => { $('dock').classList.toggle('playing', player.playing); $('play').setAttribute('aria-label', player.playing ? 'Pause' : 'Play'); wall.energy(player.playing ? .85 : .35); });
$('play').onclick = guard(() => player.toggle());

/* Drag the chord lane to scrub, with momentum. */
let stageDrag = null;
$('stage').addEventListener('pointerdown', e => { if (!project) return; stageDrag = { x: e.clientX, from: laneSpring.x, lx: e.clientX, lt: e.timeStamp, v: 0, moved: false, was: player.playing }; $('stage').setPointerCapture(e.pointerId); });
$('stage').addEventListener('pointermove', e => {
  const d = stageDrag; if (!d) return; if (Math.abs(e.clientX - d.x) > 3) { if (!d.moved && d.was) player.pause(); d.moved = true; }
  if (!d.moved) return; d.v = .7 * d.v + .3 * (e.clientX - d.lx) / Math.max(1, e.timeStamp - d.lt) * 1000; d.lx = e.clientX; d.lt = e.timeStamp;
  let x = d.from - (e.clientX - d.x); const max = project.duration * PX; if (x < 0) x = -((-x) ** .75); if (x > max) x = max + (x - max) ** .75; laneSpring.set(x); ui.preview = Math.max(0, Math.min(project.duration, x / PX)); tick();
});
const stageUp = e => {
  const d = stageDrag; if (!d) return; stageDrag = null; ui.preview = null;
  if (!d.moved) { const b = $('stage').getBoundingClientRect(); if (e.clientY > b.bottom - 60) player.seek((laneSpring.x + e.clientX - b.left - b.width / 2) / PX); return; }
  const t = Math.max(0, Math.min(project.duration, (laneSpring.x - d.v * .22) / PX)); laneSpring.v = -d.v; player.seek(t).then(() => { if (d.was) player.play(); });
};
$('stage').addEventListener('pointerup', stageUp); $('stage').addEventListener('pointercancel', stageUp);

/* ---------- Export ---------- */
$('export').onclick = () => {
  const text = { wav: '32-bit float. Lossless and the safest choice.', flac: '24-bit. Lossless, and about half the size of WAV.', mp3: '320 kbps. The smallest files; this format always loses a little detail.' };
  let fmt = localStorage.fmt || 'wav'; const hint = el('small', {}, text[fmt]);
  const boxes = project.stems.map(s => el('label', { class: 'check', style: `--c:${colorOf(s)}` }, el('input', { type: 'checkbox', checked: true, value: s.id }), s.name));
  const go = el('button', { class: 'pill tint big', type: 'button', 'data-focus': '', onclick: guard(async () => {
    const stems = boxes.map(b => b.querySelector('input')).filter(i => i.checked).map(i => i.value);
    if (!stems.length) throw new Error('Choose at least one voice.');
    let folder = null;
    if (window.pywebview?.api) { folder = await window.pywebview.api.choose_folder(); if (!folder) return; }
    go.disabled = true; go.textContent = 'Saving…';
    try {
      const r = await post(`/api/projects/${project.id}/export`, { format: fmt, stems, folder });
      if (r.download) { const a = el('a', { href: r.download, download: '' }); document.body.append(a); a.click(); a.remove(); }
      sheet.close(); toast(folder ? `${r.count} files saved` : 'Download started');
    } finally { go.disabled = false; go.textContent = 'Save'; }
  }) }, 'Save');
  sheet.open(el('div', {}, el('h2', {}, 'Export'),
    el('div', { class: 'field' }, el('span', {}, 'File format'), choice([['wav', 'WAV'], ['flac', 'FLAC'], ['mp3', 'MP3']], fmt, v => { fmt = localStorage.fmt = v; hint.textContent = text[v]; }), hint),
    el('div', { class: 'field' }, el('span', {}, 'Voices'), el('div', { class: 'checks' }, boxes)), go));
};

/* ---------- Input ---------- */
$('file').onchange = e => { accept(e.target.files[0]); e.target.value = ''; };
let veil = 0;
addEventListener('dragenter', e => { e.preventDefault(); veil++; $('dropveil').hidden = false; });
addEventListener('dragover', e => e.preventDefault());
addEventListener('dragleave', () => { if (--veil <= 0) { veil = 0; $('dropveil').hidden = true; } });
addEventListener('drop', e => { e.preventDefault(); veil = 0; $('dropveil').hidden = true; accept(e.dataTransfer.files[0]); });
addEventListener('keydown', e => {
  if (!project || sheet.isOpen || screenNow?.id !== 'result') return;
  if (e.code === 'Space' && !e.target.closest('button')) { e.preventDefault(); player.toggle(); }
  if (e.target.closest('[role=slider],.seg')) return;
  if (e.key === 'ArrowRight') player.seek(player.time + 5); if (e.key === 'ArrowLeft') player.seek(player.time - 5);
});

/* ---------- Start ---------- */
lens($('drop'), { rim: 34, power: 90 }); lens($('dock'), { rim: 30, power: 84 }); lens($('back'), { rim: 20, power: 46, blur: 3 }); lens($('tabs'), { rim: 18, power: 50 }); lens($('names'), { rim: 18, power: 50 }); lens($('work-cancel'), { rim: 18, power: 50 });
wall.spread(.06);
showScreen('home');
stagger(document.querySelectorAll('#home > *'), { step: 90, delay: 120 });
refreshHome().then(() => { if (status.job?.state === 'running') watch(); }).catch(e => toast(e.message));
