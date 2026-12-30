// Browser equivalents of the frozen vad_a.py and vad_b.py. Each factory owns a stream.
export const RATE = 16000;
export const FRAME = 480;
export const NAMES = ["A", "B", "WebRTC", "Silero"];

const sum = a => a.reduce((v, x) => v + x, 0);
const mean = a => sum(a) / a.length;
const span = a => Math.max(...a) - Math.min(...a);
const std = a => {
  const m = mean(a);
  return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / a.length);
};
const motion = a => {
  let acc = 0;
  for (let i = 1; i < a.length; ++i) acc += Math.abs(a[i] - a[i-1]);
  return acc;
};
const smooth = Float64Array.from({length: FRAME}, (_, i) =>
  .5 - .5 * Math.cos(2 * Math.PI * i / (FRAME - 1)));

// Evaluate each required DFT bin by a real second-order recurrence.
function frequencies(n, indices) {
  return indices.map(i => {
    const phase = 2 * Math.PI * i / n;
    return [i, Math.cos(phase), Math.sin(phase)];
  });
}
const bandsA = frequencies(96, Array.from({length:18}, (_,i) => i+4));
const bandsB = frequencies(FRAME, Array.from({length:230}, (_,i) => i)
  .filter(i => (i>=3 && i<95) || i>=155));

function spectrum(samples, bands, floor, result) {
  for (const [i, c, s] of bands) {
    const k = 2*c;
    let t = 0, z = 0;
    for (let j=0; j<samples.length; j++) {
      const next = samples[j] + k*t - z;
      z = t;
      t = next;
    }
    result[i] = Math.log(floor + Math.hypot(t-c*z, s*z));
  }
}

export function detectorA() {
  const history = [], pooled = new Float64Array(96), bins = new Float64Array(22);
  return x => {
    if (x.length !== FRAME) throw Error("Expected a complete PCM frame");
    for (let j = 0; j < FRAME; j+=5)
      pooled[j/5] = (x[j]+x[j+1]+x[j+2]+x[j+3]+x[j+4])*j*(FRAME-j);
    spectrum(pooled, bandsA, 6e7, bins);
    const v = bins.slice(4), m = mean(v);
    let first = 0, second = 0, prev = 0;
    for (let i=1; i<FRAME; i++) {
      const d = x[i-1] - x[i];
      first += Math.abs(d);
      if (i > 1) second += Math.abs(d-prev);
      prev = d;
    }
    const h = Math.log(5e3+first), p = Math.log(5e3+second);
    history.push([3*m-h, m-p, h-p, ...v.map(a => a-m)]);
    if (history.length > 14) history.shift();
    const col = j => history.map(row => row[j]);
    let dynamics = 0;
    for (let j=3; j<21; j++) {
      const values = col(j);
      dynamics += span(values)/3 - motion(values)/34;
    }
    return Math.max(...col(0).slice(-4))/2 + span(col(1)) + span(col(2)) + dynamics - 36.9;
  };
}

export function detectorB() {
  const history = [], windowed = new Float64Array(FRAME), bins = new Float64Array(230);
  return x => {
    if (x.length !== FRAME) throw Error("Expected a complete PCM frame");
    for (let i=0; i<FRAME; i++) windowed[i] = x[i]*smooth[i];
    spectrum(windowed, bandsB, 380, bins);
    const y = bins.slice(3,25), j = bins.slice(20,95), peak = Math.max(...j);
    const row = {
      p:mean(bins.subarray(5,18)), m:mean(y), h:mean(bins.subarray(155)),
      g:motion(y)/21, y, color:j.map(a => Math.exp(a-peak))
    };
    if (history.length === 0) for (let i=0; i<12; i++) history.push(row);
    history.push(row);
    if (history.length > 13) history.shift();
    const g = history.map(r => r.g);
    let d1=0, d3=0, swing=0;
    for (let i=0; i<y.length; i++) {
      const centered = history.map(r => r.y[i]-r.m);
      d1 += motion(centered);
      for (let t=3; t<13; t++) d3 += Math.abs(centered[t]-centered[t-3]);
      swing += std(history.map(r => r.y[i]));
    }
    const color = new Float64Array(75);
    for (const r of history) for (let i=0; i<75; i++) color[i] += r.color[i]/13;
    return Math.max(...history.slice(-4).map(r => r.p)) + span(history.map(r => r.m-r.h))
      + 2.5*span(g) + 2*mean(g) + 6*d3/(22*10) - 3*d1/(22*12)
      - 2.5*swing/22 - 13*std(color) - 13.4;
  };
}

export function webRTC(bytes) {
  const {memory, reset, frame} = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
  const ptr = reset();
  if (!ptr) throw Error("WebRTC reset failed");
  const view = new Int16Array(memory.buffer, ptr, FRAME);
  return x => {
    if (x.length !== FRAME) throw Error("Expected a complete PCM frame");
    view.set(x);
    return frame();
  };
}

// Native Silero v6.3 chunks and the same center-of-frame assignment as scoring.py.
export async function silero(ort, session, pcm, onProgress = () => {}) {
  const n = Math.floor(pcm.length/FRAME);
  if (n===0) throw Error("No complete frames");
  const length = n * FRAME;
  const samples = new Float32Array(576);
  const input = new ort.Tensor("float32", samples, [1,576]);
  const sr = new ort.Tensor("int64", BigInt64Array.of(BigInt(RATE)), []);
  let state = new ort.Tensor("float32", new Float32Array(256), [2,1,128]);
  const native = new Float32Array(Math.ceil(length/512));
  try {
    for (let i=0; i<length; i+=512) {
      for (let k=0; k<512; k++) samples[k+64] = i+k<length ? pcm[i+k]/32768 : 0;
      const result = await session.run({input, state, sr});
      const score = result[session.outputNames[0]];
      native[i/512] = score.data[0];
      score.dispose();
      state.dispose();
      state = result[session.outputNames[1]];
      samples.copyWithin(0,512);
      if (!(i%65536)) onProgress(i/length);
    }
  } finally {
    state.dispose(); sr.dispose(); input.dispose();
  }
  return Array.from({length:n},(_,i)=>native[Math.floor((i*FRAME+FRAME/2)/512)]>.60?"1":"0").join("");
}
