/* Sample-accurate multi-stem playback. PCM is streamed in short blocks from the local
   engine and scheduled on one clock, so stems can never drift apart. */
'use strict';
class Player extends EventTarget {
  constructor() { super(); this.reset(); }
  reset() {
    this.stop?.(); this.p = null; this.pos = 0; this.playing = false; this.gains = []; this.meters = []; this.cache = new Map(); this.token = 0;
  }
  load(project) {
    this.reset(); this.p = project;
    this.ctx ||= new AudioContext({ latencyHint: 'playback' });
    this.master ||= (() => { const g = this.ctx.createGain(); g.connect(this.ctx.destination); return g; })();
    this.mix = project.stems.map(() => ({ gain: 1, mute: false, solo: false }));
    this.nodes = project.stems.map(() => {
      const g = this.ctx.createGain(), a = this.ctx.createAnalyser(); a.fftSize = 1024;
      g.connect(a); a.connect(this.master); return { g, a, buf: new Float32Array(1024) };
    });
    this.apply(true); this.block(0).catch(() => {});
  }
  audible(i) { const solo = this.mix.some(m => m.solo), m = this.mix[i]; return !m.mute && (!solo || m.solo); }
  apply(now) {
    this.nodes.forEach((n, i) => {
      const v = this.audible(i) ? this.mix[i].gain ** 1.6 : 0;
      n.g.gain.cancelScheduledValues(this.ctx.currentTime);
      now ? n.g.gain.value = v : n.g.gain.setTargetAtTime(v, this.ctx.currentTime, .018);
    });
    this.dispatchEvent(new Event('mix'));
  }
  get time() { return this.playing ? Math.min(this.p.duration, Math.max(this.from, this.from + this.ctx.currentTime - this.at)) : this.pos; }
  static BLOCK = 2.5;
  async block(i) {
    if (this.cache.has(i)) return this.cache.get(i);
    const { id, rate, frames, stems } = this.p, size = Math.round(Player.BLOCK * rate), start = i * size;
    if (start >= frames) return null;
    const job = api(`/api/projects/${id}/pcm?start=${start}&frames=${size}`, { raw: true }).then(async r => {
      const ch = +r.headers.get('X-Channels'), n = +r.headers.get('X-Frames'), all = new Float32Array(await r.arrayBuffer());
      return stems.map((_, s) => {
        const b = this.ctx.createBuffer(ch, n, rate);
        for (let c = 0; c < ch; c++) b.copyToChannel(all.subarray((s * ch + c) * n, (s * ch + c + 1) * n), c);
        return b;
      });
    });
    job.catch(() => this.cache.delete(i));
    this.cache.set(i, job);
    for (const k of this.cache.keys()) if (k < i - 2 || k > i + 6) this.cache.delete(k);
    return job;
  }
  async play() {
    if (!this.p || this.playing) return;
    await this.ctx.resume();
    if (this.pos >= this.p.duration - .05) this.pos = 0;
    const token = ++this.token, size = Player.BLOCK;
    let i = Math.floor(this.pos / size); const first = await this.block(i);
    if (token !== this.token || !first) return;
    this.from = this.pos; this.at = this.ctx.currentTime + .06; this.playing = true; this.live = new Set();
    this.dispatchEvent(new Event('state'));
    const put = (bufs, k) => {
      const when = this.at + k * size - this.from, off = Math.max(0, this.ctx.currentTime + .01 - when, this.from - k * size);
      bufs.forEach((b, s) => {
        if (off >= b.duration) return;
        const src = this.ctx.createBufferSource(); src.buffer = b; src.connect(this.nodes[s].g);
        src.start(Math.max(when + off, this.ctx.currentTime), off); this.live.add(src); src.onended = () => this.live.delete(src);
      });
    };
    put(first, i);
    while (token === this.token) {
      i++; if (i * size >= this.p.duration) break;
      const b = await this.block(i).catch(() => null);
      if (token !== this.token || !b) break;
      put(b, i); this.block(i + 1).catch(() => {});
      while (token === this.token && this.at + i * size - this.from - this.ctx.currentTime > size * 1.2) await new Promise(r => setTimeout(r, 120));
    }
    while (token === this.token && this.time < this.p.duration - .01) await new Promise(r => setTimeout(r, 60));
    if (token === this.token) { this.stop(); this.pos = 0; this.dispatchEvent(new Event('state')); }
  }
  stop() {
    if (this.playing) this.pos = this.time;
    this.token = (this.token || 0) + 1; this.playing = false;
    this.live?.forEach(s => { try { s.stop(); } catch { /* already ended */ } }); this.live = new Set();
  }
  pause() { this.stop(); this.dispatchEvent(new Event('state')); }
  toggle() { this.playing ? this.pause() : this.play(); }
  async seek(t) {
    const was = this.playing; this.stop(); this.pos = Math.max(0, Math.min(this.p.duration, t));
    this.dispatchEvent(new Event('state')); if (was) await this.play();
  }
  level(i) {
    if (!this.playing) return 0;
    const n = this.nodes[i]; n.a.getFloatTimeDomainData(n.buf); let s = 0; for (const v of n.buf) s += v * v;
    return Math.min(1, Math.sqrt(s / n.buf.length) * 5.5);
  }
}
