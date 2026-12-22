/* Physics first: every movement is a spring, can be interrupted, and keeps its velocity. */
'use strict';
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;

class Spring {
  /* response = seconds to settle feel, damping 1 = no bounce (same parameters as SwiftUI) */
  constructor(value, onChange, { response = 0.42, damping = 0.82 } = {}) {
    this.x = this.target = value; this.v = 0; this.cb = onChange; this.raf = 0;
    this.config(response, damping);
  }
  config(response, damping) { this.k = (2 * Math.PI / response) ** 2; this.c = 4 * Math.PI * damping / response; return this; }
  set(value) { this.x = this.target = value; this.v = 0; cancelAnimationFrame(this.raf); this.raf = 0; this.cb(value, 0); return this; }
  to(target, velocity) {
    this.target = target;
    if (velocity !== undefined) this.v = velocity;
    if (REDUCED) return this.set(target);
    if (!this.raf) { this.last = performance.now(); this.raf = requestAnimationFrame(t => this.step(t)); }
    return this;
  }
  step(now) {
    let dt = Math.min((now - this.last) / 1000, 0.05); this.last = now;
    while (dt > 0) {
      const h = Math.min(dt, 1 / 240);
      this.v += (-this.k * (this.x - this.target) - this.c * this.v) * h;
      this.x += this.v * h; dt -= h;
    }
    const scale = Math.max(1e-3, Math.abs(this.target) * 1e-4);
    if (Math.abs(this.x - this.target) < scale && Math.abs(this.v) < scale * 20) {
      this.x = this.target; this.v = 0; this.raf = 0; this.cb(this.x, 0);
      if (this.done) { const d = this.done; this.done = null; d(); }
      return;
    }
    this.cb(this.x, this.v);
    this.raf = requestAnimationFrame(t => this.step(t));
  }
}

/* The same springs as CSS easings, for enter/exit of many elements at once. */
function springCurve(damping, bounceTime) {
  const pts = [], w = 2 * Math.PI, n = 40, T = bounceTime;
  for (let i = 0; i <= n; i++) {
    const t = i / n * T, wd = w * Math.sqrt(Math.max(1e-6, 1 - damping * damping));
    pts.push((1 - Math.exp(-damping * w * t) * (Math.cos(wd * t) + damping * w / wd * Math.sin(wd * t))).toFixed(4));
  }
  pts[n] = 1; return `linear(${pts.join(',')})`;
}
const EASE = { smooth: springCurve(0.98, 1.6), snappy: springCurve(0.82, 1.7), bouncy: springCurve(0.66, 2) };
for (const [k, v] of Object.entries(EASE)) document.documentElement.style.setProperty(`--${k}`, v);

function animate(el, frames, opts = {}) {
  return el.animate(frames, { duration: REDUCED ? 1 : 600, easing: EASE.smooth, fill: 'both', ...opts });
}

/* Screen change: the old one recedes and blurs, the new one arrives from the front. */
let screenNow = null;
async function showScreen(id, dir = 1) {
  const next = document.getElementById(id), prev = screenNow;
  if (prev === next) return;
  screenNow = next;
  if (prev) {
    const a = animate(prev, [{ opacity: 1, transform: 'none', filter: 'blur(0px)' },
      { opacity: 0, transform: `scale(${dir > 0 ? .94 : 1.05})`, filter: 'blur(14px)' }], { duration: REDUCED ? 1 : 320, easing: 'cubic-bezier(.4,0,.6,1)' });
    a.finished.then(() => { if (screenNow !== prev) prev.hidden = true; a.cancel(); }).catch(() => {});
  }
  next.hidden = false; next.scrollTop = 0;
  const b = animate(next, [{ opacity: 0, transform: `scale(${dir > 0 ? 1.06 : .95})`, filter: 'blur(14px)' },
    { opacity: 1, transform: 'none', filter: 'blur(0px)' }], { duration: REDUCED ? 1 : 700, delay: prev ? 90 : 0 });
  b.finished.then(() => b.cancel()).catch(() => {});
}
function stagger(nodes, { y = 26, step = 45, delay = 0 } = {}) {
  [...nodes].slice(0, 24).forEach((n, i) => {
    const a = animate(n, [{ opacity: 0, transform: `translateY(${y}px) scale(.97)` }, { opacity: 1, transform: 'none' }],
      { duration: REDUCED ? 1 : 750, delay: delay + i * step, easing: EASE.snappy });
    a.finished.then(() => a.cancel()).catch(() => {});
  });
}

/* ---- Liquid glass: a lens-shaped displacement map bends whatever is behind the edge. ---- */
const lensHost = document.getElementById('lenses');
const LENS_OK = CSS.supports('backdrop-filter', 'url(#x)') && /Chrome|Edg/.test(navigator.userAgent);
let lensId = 0;
function lensMap(w, h, r, rim) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d'), img = g.createImageData(w, h), d = img.data;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const px = x + .5 - w / 2, py = y + .5 - h / 2;
    const qx = Math.abs(px) - (w / 2 - r), qy = Math.abs(py) - (h / 2 - r);
    const ox = Math.max(qx, 0), oy = Math.max(qy, 0), len = Math.hypot(ox, oy);
    const depth = r - len - Math.min(Math.max(qx, qy), 0);   // distance inside the edge
    let nx, ny;
    if (len > 0) { nx = ox / len * Math.sign(px); ny = oy / len * Math.sign(py); }
    else if (qx > qy) { nx = Math.sign(px); ny = 0; } else { nx = 0; ny = Math.sign(py); }
    const t = Math.min(1, Math.max(0, 1 - depth / rim)), bend = 1 - Math.sqrt(1 - t * t); // circular bevel
    const i = (y * w + x) * 4;
    d[i] = 128 - nx * bend * 127; d[i + 1] = 128 - ny * bend * 127; d[i + 2] = 128; d[i + 3] = 255;
  }
  g.putImageData(img, 0, 0); return c.toDataURL();
}
function lens(el, { rim = 22, power = 60, blur = 5 } = {}) {
  if (!LENS_OK || el._lens) return;
  const id = el._lens = `lens${++lensId}`;
  const NS = 'http://www.w3.org/2000/svg', f = document.createElementNS(NS, 'filter');
  f.id = id; f.setAttribute('color-interpolation-filters', 'sRGB'); f.setAttribute('filterUnits', 'userSpaceOnUse');
  f.setAttribute('primitiveUnits', 'userSpaceOnUse');
  lensHost.append(f);
  let timer = 0, size = '';
  const build = () => {
    const w = Math.round(el.offsetWidth), h = Math.round(el.offsetHeight);
    if (!w || !h || `${w}x${h}` === size) return;
    size = `${w}x${h}`;
    const r = Math.min(parseFloat(getComputedStyle(el).borderTopLeftRadius) || 0, w / 2, h / 2);
    for (const [k, v] of Object.entries({ x: 0, y: 0, width: w, height: h })) f.setAttribute(k, v);
    f.innerHTML = `<feImage href="${lensMap(w, h, r, Math.min(rim, h / 2))}" x="0" y="0" width="${w}" height="${h}" result="m"/>
      <feGaussianBlur in="SourceGraphic" stdDeviation="${blur}" result="b"/>
      <feDisplacementMap in="b" in2="m" scale="${power}" xChannelSelector="R" yChannelSelector="G"/>`;
    el.style.backdropFilter = `url(#${id}) saturate(1.7) brightness(1.08)`;
  };
  new ResizeObserver(() => { clearTimeout(timer); timer = setTimeout(build, size ? 160 : 0); }).observe(el);
}

/* Light follows the pointer across glass and buttons. */
addEventListener('pointermove', e => {
  const el = e.target.closest?.('.glass,.pill,.round,.row');
  if (!el) return;
  const b = el.getBoundingClientRect();
  el.style.setProperty('--mx', `${e.clientX - b.left}px`); el.style.setProperty('--my', `${e.clientY - b.top}px`);
}, { passive: true });

/* Springy press for anything tappable. */
addEventListener('pointerdown', e => {
  const el = e.target.closest?.('.pill,.round,.play,.drop,.chip,.prog,.icon,.proj');
  if (!el || e.target.closest('.no-press')) return;
  const s = el._press ||= new Spring(1, x => { el.style.scale = Math.abs(x - 1) < 1e-4 ? '' : x; });
  const small = el.offsetWidth < 90;
  s.config(.22, .9).to(small ? .88 : .965);
  const up = () => { s.config(.42, .48).to(1); removeEventListener('pointerup', up); removeEventListener('pointercancel', up); };
  addEventListener('pointerup', up); addEventListener('pointercancel', up);
});

/* ---- Segmented control with a draggable liquid thumb ---- */
function segmented(el, onChange) {
  const btns = [...el.querySelectorAll('button')], thumb = document.createElement('i');
  thumb.className = 'thumb'; el.prepend(thumb);
  let w = 0;
  const draw = (x, v) => {
    const s = Math.min(.26, Math.abs(v) / 4200);
    thumb.style.transform = `translateX(${x}px) scale(${1 + s},${1 - s * .55})`;
  };
  const sp = new Spring(0, draw, { response: .38, damping: .74 });
  const pos = i => btns[i].offsetLeft;
  const index = () => Math.max(0, btns.findIndex(b => b.dataset.v === el.dataset.value));
  const paint = i => btns.forEach((b, j) => { b.classList.toggle('on', i === j); b.setAttribute(el.getAttribute('role') === 'tablist' ? 'aria-selected' : 'aria-pressed', i === j); });
  const place = () => { if (!el.offsetWidth) return; const i = index(); w = btns[i].offsetWidth; thumb.style.width = `${w}px`; sp.set(pos(i)); paint(i); };
  const pick = (i, vel) => {
    const v = btns[i].dataset.v, was = el.dataset.value;
    el.dataset.value = v; thumb.style.width = `${btns[i].offsetWidth}px`; sp.to(pos(i), vel); paint(i);
    if (v !== was) onChange?.(v);
  };
  new ResizeObserver(place).observe(el);
  let drag = null;
  el.addEventListener('pointerdown', e => {
    const i = btns.indexOf(e.target.closest('button')); if (i < 0) return;
    drag = { x0: e.clientX, from: i === index() ? sp.x : null, moved: false, i, lx: e.clientX, lt: e.timeStamp, v: 0 };
    if (drag.from !== null) { thumb.classList.add('held'); el.setPointerCapture(e.pointerId); }
  });
  el.addEventListener('pointermove', e => {
    if (!drag || drag.from === null) return;
    const dx = e.clientX - drag.x0; if (Math.abs(dx) > 4) drag.moved = true;
    drag.v = (e.clientX - drag.lx) / Math.max(1, e.timeStamp - drag.lt) * 1000; drag.lx = e.clientX; drag.lt = e.timeStamp;
    const max = pos(btns.length - 1), min = pos(0); let x = drag.from + dx;
    if (x < min) x = min - (min - x) ** .7; if (x > max) x = max + (x - max) ** .7;
    sp.to(x);
    paint(btns.reduce((b, n, j) => Math.abs(pos(j) - x) < Math.abs(pos(b) - x) ? j : b, 0));
  });
  const end = () => {
    if (!drag) return; thumb.classList.remove('held');
    const d = drag; drag = null;
    if (d.moved) { const x = sp.x + d.v * .08; pick(btns.reduce((b, n, j) => Math.abs(pos(j) - x) < Math.abs(pos(b) - x) ? j : b, 0), d.v); }
    else pick(d.i);
  };
  el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
  btns.forEach((b, i) => b.addEventListener('click', e => { if (e.detail === 0) pick(i); }));
  el.addEventListener('keydown', e => {
    const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!d) return;
    const i = Math.min(btns.length - 1, Math.max(0, index() + d)); pick(i); btns[i].focus(); e.preventDefault(); e.stopPropagation();
  });
  place();
  return { set: v => { el.dataset.value = v; place(); }, get value() { return el.dataset.value; } };
}

/* ---- iOS style slider: the track thickens under the finger, ends are rubbery ---- */
function slider(el, { value = 1, onInput, onEnd, format = v => `%${Math.round(v * 100)}`, step = .05 } = {}) {
  el.innerHTML = '<i class="track"><i class="fill"></i></i><i class="knob"></i>';
  const fill = el.querySelector('.fill'), knob = el.querySelector('.knob');
  let held = false, val = value;
  const paint = x => { fill.style.transform = `scaleX(${Math.max(0, Math.min(1, x))})`; knob.style.left = `${Math.max(0, Math.min(1, x)) * 100}%`; };
  const aria = () => { el.setAttribute('aria-valuenow', Math.round(val * 100)); el.setAttribute('aria-valuemin', 0); el.setAttribute('aria-valuemax', 100); el.setAttribute('aria-valuetext', format(val)); };
  const sp = new Spring(value, paint, { response: .3, damping: 1 });
  const pull = new Spring(0, x => { el.style.translate = x ? `${x}px` : ''; }, { response: .4, damping: .6 });
  const at = e => { const b = el.getBoundingClientRect(); return (e.clientX - b.left - pull.x) / b.width; };
  el.addEventListener('pointerdown', e => { held = true; el.classList.add('held'); el.setPointerCapture(e.pointerId); move(e); });
  const move = e => {
    if (!held) return;
    const raw = at(e), over = raw < 0 ? raw : raw > 1 ? raw - 1 : 0;
    val = Math.max(0, Math.min(1, raw)); sp.to(val); pull.to(Math.sign(over) * Math.min(9, Math.sqrt(Math.abs(over) * 260)));
    aria(); onInput?.(val);
  };
  el.addEventListener('pointermove', move);
  const up = () => { if (!held) return; held = false; el.classList.remove('held'); pull.to(0); onEnd?.(val); };
  el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
  el.addEventListener('keydown', e => {
    const d = { ArrowRight: step, ArrowUp: step, ArrowLeft: -step, ArrowDown: -step }[e.key]; if (!d) return;
    val = Math.max(0, Math.min(1, val + d)); sp.to(val); aria(); onInput?.(val); onEnd?.(val); e.preventDefault(); e.stopPropagation();
  });
  aria(); paint(value);
  return { set(v, soft) { if (held) return; val = v; soft ? sp.to(v) : sp.set(v); aria(); }, get held() { return held; }, get value() { return val; } };
}

/* ---- Sheet that can be flicked away ---- */
const sheet = (() => {
  const el = document.getElementById('sheet'), scrim = document.getElementById('scrim'), body = document.getElementById('sheet-body');
  let onClose = null, back = null, open = false;
  const H = () => el.offsetHeight + 60;
  const sp = new Spring(1, x => {
    el.style.transform = `translate(-50%, ${x * H()}px)`; const o = Math.max(0, Math.min(1, 1 - x));
    scrim.style.opacity = o; const app = document.getElementById('app');
    app.style.scale = o > .001 ? 1 - o * .035 : ''; app.style.borderRadius = o > .001 ? `${o * 38}px` : '';
  }, { response: .5, damping: .84 });
  const close = v => {
    if (!open) return; open = false;
    sp.done = () => { el.hidden = scrim.hidden = true; body.textContent = ''; };
    sp.to(1, v); const cb = onClose; onClose = null; cb?.(); back?.focus?.();
    if (REDUCED) sp.done?.();
  };
  scrim.addEventListener('click', () => close());
  addEventListener('keydown', e => { if (open && e.key === 'Escape') close(); });
  let d = null;
  el.addEventListener('pointerdown', e => { if (e.target.closest('button,input,.seg,.slider,label,a')) return; d = { y: e.clientY, x: sp.x, ly: e.clientY, lt: e.timeStamp, v: 0 }; el.setPointerCapture(e.pointerId); });
  el.addEventListener('pointermove', e => {
    if (!d) return; d.v = (e.clientY - d.ly) / Math.max(1, e.timeStamp - d.lt) * 1000; d.ly = e.clientY; d.lt = e.timeStamp;
    let y = e.clientY - d.y; if (y < 0) y = -((-y) ** .72); sp.set(d.x + y / H());
  });
  const up = () => { if (!d) return; const v = d.v / H(); d = null; (sp.x > .35 || v > 1.6) ? close(v) : sp.to(0, v); };
  el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
  return {
    open(content, cb) {
      back = document.activeElement; body.replaceChildren(content); el.hidden = scrim.hidden = false; onClose = cb; sp.done = null;
      if (!open) sp.set(1); open = true; sp.to(0); content.querySelector('[data-focus]')?.focus({ preventScroll: true });
    }, close, get isOpen() { return open; },
  };
})();

const toast = (() => {
  const el = document.getElementById('toast'); let t = 0;
  const sp = new Spring(-90, y => { el.style.transform = `translate(-50%, ${y}px)`; }, { response: .5, damping: .72 });
  return msg => {
    el.textContent = msg; el.hidden = false; sp.done = null; sp.to(0); clearTimeout(t);
    t = setTimeout(() => { sp.done = () => { el.hidden = true; }; sp.to(-120); }, 2600 + msg.length * 45);
  };
})();
