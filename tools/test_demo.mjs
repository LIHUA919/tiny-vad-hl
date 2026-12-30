import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import {detectorA, detectorB, FRAME, webRTC, silero} from "../demo/models.mjs";
import {readFixture, gate, remix, wav, stats} from "../demo/audio.mjs";

const file = async rel => readFile(new URL("../demo/"+rel, import.meta.url));
const read = async name=>readFixture(Uint8Array.from(await file("audio/"+name+".wav")).buffer);
const info = JSON.parse(await file("audio/scenes.json"));
const wasm = await file("vendor/webrtc.wasm");
let ort, session;
if (process.argv.includes("--silero")) {
  // Exercise the same optional browser runtime after tools/build_site.py.
  const base=new URL("../.site-build/vendor/",import.meta.url);
  ort=await import(new URL("ort.wasm.min.mjs",base).href);
  ort.env.wasm.numThreads=1;
  ort.env.wasm.proxy=false;
  ort.env.wasm.wasmPaths=base.href;
  ort.env.wasm.wasmBinary=new Uint8Array(await readFile(new URL("ort-wasm-simd-threaded.wasm",base)));
  const weights=new Uint8Array(await readFile(new URL("silero_vad.onnx",base)));
  session=await ort.InferenceSession.create(weights,{executionProviders:["wasm"]});
}
let frames=0;
for(const [name,row] of Object.entries(info)) {
  const base=await read(name.split("-")[0]);
  const pcm=name.includes("-")? remix(base,await read("saw-layer"),row):base;
  assert.equal(createHash("sha256").update(pcm).digest("hex"),row.pcm_sha256,name);
  assert.equal(pcm.length,row.reference.length*FRAME);
  assert.deepEqual(readFixture(await wav(pcm).arrayBuffer()),pcm);
  for(const [model,fn] of Object.entries({A:detectorA(),B:detectorB(),WebRTC:webRTC(wasm)})) {
    let mask="";
    for(let j=0; j<pcm.length;j+=FRAME) {
      const value=fn(pcm.subarray(j,j+FRAME));
      assert(Number.isFinite(value));
      mask+=value>0?"1":"0";
    }
    const diff=Array.from(mask).filter((c,i)=>c!==row.decisions[model][i]).length;
    assert.equal(diff,0,name+" "+model+" mismatches");
    const audio=gate(pcm,mask);
    for(let i=0;i<mask.length;i++) if(mask[i]==="0")
      assert(!audio.subarray(i*FRAME,(i+1)*FRAME).some(Boolean));
    assert.equal(stats(mask,null).fp,null);
    assert.equal(stats(mask,null).fn,null);
  }
  if(session) assert.equal(await silero(ort,session,pcm),row.decisions.Silero,name+" Silero mismatch");
  frames+=row.reference.length;
  console.log(name, row.reference.length, "frames matched");
}
assert.throws(()=>gate(new Int16Array(479),"1"));
for(const engine of [detectorA,detectorB,()=>webRTC(wasm)]) {
  const fn=engine();
  assert.throws(()=>fn(new Int16Array(479)));
  assert(fn(new Int16Array(480))<=0);
}
if(session) await session.release();
console.log(frames,"frames across",Object.keys(info).length,"clips.",session?4:3,"detectors checked.");
