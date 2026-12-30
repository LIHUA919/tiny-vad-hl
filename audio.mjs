import {FRAME, RATE} from "./models.mjs";

export function readFixture(buffer) {
  // The bundled uncompressed mono files all use a canonical 44-byte WAV header.
  const view = new DataView(buffer);
  if (view.byteLength<44 || view.getUint32(0)!==0x52494646 || view.getUint32(8)!==0x57415645 ||
      view.getUint16(20,true)!==1 || view.getUint16(22,true)!==1 || view.getUint32(24,true)!==RATE ||
      view.getUint16(34,true)!==16 || view.getUint32(36)!==0x64617461 ||
      view.getUint32(40,true)!==view.byteLength-44) throw Error("Invalid demo audio");
  return new Int16Array(buffer,44);
}

export function remix(base, layer, record) {
  if (base.length!==layer.length) throw Error("Missing noise samples");
  return Int16Array.from(base, (x,i)=> Math.round(((record.snr===null ? 0 : x) +
    record.factor*layer[i])*record.gain));
}

// Keep time aligned for A/B comparisons. Apply 3 ms fades only at a mask boundary.
export function gate(samples, mask) {
  if (!mask) return samples;
  if (mask.length * FRAME !== samples.length) throw Error("Detection length mismatch");
  const result = new Int16Array(samples.length);
  for (let t=0; t<mask.length; t++) {
    if (mask[t]!=="1") continue;
    const start=t*FRAME;
    result.set(samples.subarray(start,start+FRAME),start);
    for (let k=0; k<48; k++) {
      if (mask[t-1]!=="1") result[start+k]=Math.round(samples[start+k]*k/48);
      if (mask[t+1]!=="1") result[start+FRAME-1-k]=Math.round(samples[start+FRAME-1-k]*k/48);
    }
  }
  return result;
}

export function wav(pcm) {
  const header = new DataView(new ArrayBuffer(44));
  const u16=(i,v)=>header.setUint16(i,v,true), u32=(i,v)=>header.setUint32(i,v,true);
  const four=(i,s)=>{for(let j=0;j<4;j++)header.setUint8(i+j,s.charCodeAt(j));};
  four(0,"RIFF"); u32(4,pcm.byteLength+36); four(8,"WAVE"); four(12,"fmt ");
  u32(16,16); u16(20,1); u16(22,1); u32(24,RATE); u32(28,RATE*2); u16(32,2); u16(34,16);
  four(36,"data"); u32(40,pcm.byteLength);
  return new Blob([header,pcm],{type:"audio/wav"});
}

export function intervals(mask) {
  const spans=[];
  for(let i=0;i<mask.length;) {
    const start=i, value=mask[i];
    while(i<mask.length && mask[i]===value) i++;
    spans.push({start,end:i,value});
  }
  return spans;
}

export function stats(mask, ref) {
  let fp=0, fn=0, speech=0;
  for(let i=0;i<mask.length;i++) {
    const on=mask[i]==="1";
    speech+=Number(on);
    if (ref) {
      fp+=Number(on && ref[i]==="0");
      fn+=Number(!on && ref[i]==="1");
    }
  }
  return {speech, fp:ref?fp:null, fn:ref?fn:null};
}

export async function decodeLocal(file) {
  if (!file.size) throw Error("empty");
  if (file.size>64*1024*1024) throw Error("limit");
  let buffer;
  try {
    const reader = new OfflineAudioContext(1, 1, RATE);
    buffer = await reader.decodeAudioData(await file.arrayBuffer());
  } catch {
    throw Error("codec");
  }
  if (buffer.sampleRate!==RATE) throw Error("codec");
  if (buffer.duration>600) throw Error("limit");
  const n=buffer.length-buffer.length%FRAME;
  if (!n) throw Error("short");
  const channels=Array.from({length:buffer.numberOfChannels},(_,k)=>buffer.getChannelData(k));
  const result = new Int16Array(n);
  for(let i=0; i<n;i++) {
    let sum=0;
    for (const input of channels) sum+=input[i];
    result[i]=Math.min(32767,Math.max(-32768,Math.round(sum*32768/channels.length)));
  }
  return result;
}
