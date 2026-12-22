/* The wallpaper is the subject: six voices, one ribbon each. Together they are one strand;
   separation pulls them apart, playback makes each one sing. */
'use strict';
const VOICE_RGB = [[.42, .36, 1], [.1, .52, 1], [.16, .8, .92], [.22, .86, .46], [1, .74, .18], [1, .27, .46]];
const wall = (() => {
  const cv = document.getElementById('wall');
  const gl = cv.getContext('webgl', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  const state = { spread: 0, energy: .25, levels: new Float32Array(6).fill(.3), on: new Float32Array(6).fill(1), dim: 0 };
  const want = { levels: new Float32Array(6).fill(.3), on: new Float32Array(6).fill(1) };
  const spread = new Spring(0, x => { state.spread = x; }, { response: 1.6, damping: .8 });
  const energy = new Spring(.25, x => { state.energy = x; }, { response: 1.2, damping: 1 });
  const dim = new Spring(0, x => { state.dim = x; }, { response: .9, damping: 1 });
  const api = {
    spread: v => spread.to(v), energy: v => energy.to(v), dim: v => dim.to(v),
    levels(arr) { for (let i = 0; i < 6; i++) want.levels[i] = arr ? arr[i] : .3; },
    active(arr) { for (let i = 0; i < 6; i++) want.on[i] = arr ? arr[i] : 1; },
  };
  if (!gl) { cv.style.background = 'radial-gradient(circle at 50% 60%, #3b2a7a, #0a0a18 70%)'; return api; }
  const vs = 'attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}';
  const fs = `precision highp float;
  uniform vec2 R;uniform float T,S,E,D;uniform float L[6];uniform float A[6];uniform vec3 C[6];
  float n(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
  void main(){
    vec2 uv=gl_FragCoord.xy/R; float asp=R.x/R.y; float x=(uv.x-.5)*asp; float y=uv.y-.5;
    vec3 col=mix(vec3(.020,.022,.060),vec3(.055,.040,.125),uv.y);
    col+=vec3(.10,.05,.22)*exp(-3.*length(vec2(x*.6,y+.35)));
    for(int i=0;i<6;i++){
      float k=float(i); float o=k-2.5;
      float ph=k*.9*S+k*.18;
      float w=sin(x*1.55+T*.23+ph)*.10+sin(x*2.7-T*.31+ph*1.7)*.045+sin(x*.7+T*.11-ph)*.06;
      float lv=L[i]*A[i];
      w+=sin(x*(9.+k*2.6)-T*(2.4+k*.35))*.013*lv*S*smoothstep(1.1,0.,abs(x));
      float yy=y-(o*.128*S+w*(.55+.45*S)+o*.007);
      float th=.020+.030*(.5+.5*sin(x*1.9+T*.4+k*1.3))+.028*lv;
      float up=smoothstep(th,0.,yy)*smoothstep(-th*3.6,0.,yy);
      float core=exp(-abs(yy)/(.0035+.004*lv));
      float glow=exp(-abs(yy)/(.075+.09*lv));
      vec3 c=C[i];
      float m=mix(.13,1.,A[i])*(.42+.58*S);
      col+=c*(up*up*.62+core*(.32+.5*lv)+glow*.17)*m*(.75+E);
    }
    col=col/(1.+col*.42);
    col*=1.-D*.55; col*=1.-.35*dot(uv-.5,uv-.5)*2.;
    col+=(n(gl_FragCoord.xy+fract(T))-.5)/160.;
    gl_FragColor=vec4(col,1.);}`;
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(o)); return o; };
  const pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(pr); gl.useProgram(pr);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.bindAttribLocation(pr, 0, 'p'); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const U = Object.fromEntries(['R', 'T', 'S', 'E', 'D', 'L', 'A', 'C'].map(k => [k, gl.getUniformLocation(pr, k)]));
  gl.uniform3fv(U.C, new Float32Array(VOICE_RGB.flat()));
  const fit = () => { const s = Math.min(1, 1500 / innerWidth); cv.width = innerWidth * s; cv.height = innerHeight * s; gl.viewport(0, 0, cv.width, cv.height); };
  addEventListener('resize', fit); fit();
  let T = 20, last = performance.now();
  const frame = now => {
    const dt = Math.min(.05, (now - last) / 1000); last = now; T += dt * (REDUCED ? 0 : 1 + state.energy * .8);
    for (let i = 0; i < 6; i++) {
      const up = want.levels[i] > state.levels[i];
      state.levels[i] += (want.levels[i] - state.levels[i]) * (1 - Math.exp(-dt * (up ? 22 : 7)));
      state.on[i] += (want.on[i] - state.on[i]) * (1 - Math.exp(-dt * 7));
    }
    gl.uniform2f(U.R, cv.width, cv.height); gl.uniform1f(U.T, T); gl.uniform1f(U.S, state.spread); gl.uniform1f(U.E, state.energy); gl.uniform1f(U.D, state.dim);
    gl.uniform1fv(U.L, state.levels); gl.uniform1fv(U.A, state.on);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  return api;
})();
