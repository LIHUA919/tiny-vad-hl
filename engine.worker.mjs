import {FRAME, detectorA, detectorB, webRTC, silero} from "./models.mjs";

const local = async name => {
  const response = await fetch(new URL("./vendor/" + name, import.meta.url), {credentials:"omit"});
  if (!response.ok) throw Error("Detector asset unavailable");
  return response.arrayBuffer();
};

async function tinyAndWebrtc(pcm) {
  const detectors = {A:detectorA(), B:detectorB()};
  try {
    detectors.WebRTC = webRTC(await local("webrtc.wasm"));
  } catch {
    self.postMessage({type:"unavailable", model:"WebRTC"});
  }
  const handlers = Object.entries(detectors);
  const masks = Object.fromEntries(handlers.map(([key]) => [key, ""]));
  for (let i=0; i+FRAME<=pcm.length; i+=FRAME) {
    const frame = pcm.subarray(i,i+FRAME);
    for (const [key, fn] of handlers) masks[key] += fn(frame)>0 ? "1" : "0";
    if (!(i%(FRAME*180))) self.postMessage({type:"progress", value:i/pcm.length});
  }
  return masks;
}

async function neural(pcm) {
  const base = new URL("./vendor/", import.meta.url).href;
  const ort = await import("./vendor/ort.wasm.min.mjs");
  ort.env.wasm.numThreads=1;
  ort.env.wasm.proxy=false;
  ort.env.wasm.wasmPaths=base;
  const model = new Uint8Array(await local("silero_vad.onnx"));
  const session = await ort.InferenceSession.create(model,{executionProviders:["wasm"]});
  try {
    return {Silero:await silero(ort,session,pcm,value=>self.postMessage({type:"progress", value}))};
  } finally {
    await session.release();
  }
}

self.onmessage = async ({data}) => {
  try {
    const pcm = new Int16Array(data.buffer);
    const masks = await (data.neural ? neural(pcm) : tinyAndWebrtc(pcm));
    self.postMessage({type:"done", masks});
  } catch {
    self.postMessage({type:"error"});
  }
};
