import {intervals} from "./audio.mjs";

function canvasFor(node) {
  const dpr = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
  const rect=node.getBoundingClientRect();
  // Integer pixel positions keep single-frame intervals visible without gaps.
  node.width=Math.max(1,Math.round(rect.width*dpr));
  node.height=Math.max(1,Math.round(rect.height*dpr));
  return [node.getContext("2d"), node.width, node.height, dpr];
}

export function wave(node, samples) {
  const [ctx,w,h,dpr]=canvasFor(node);
  const n=Math.max(1,Math.floor(w/(2.6*dpr)));
  const step=w/n;
  ctx.fillStyle="#9cdac8";
  for (let i=0;i<n;i++) {
    const start=Math.floor(samples.length*i/n);
    const end=Math.ceil(samples.length*(i+1)/n);
    let peak=0;
    for(let j=start;j<end;j++) peak=Math.max(peak,Math.abs(samples[j]));
    const a=Math.max(dpr*.6, (peak/32768)**.64*h*.5);
    ctx.fillRect(Math.round(i*step),h/2-a,Math.max(1,Math.round(step*.68)),2*a);
  }
}

function pattern(ctx, value, ratio) {
  const tile=document.createElement("canvas");
  const size=Math.ceil(7*ratio);
  tile.width=tile.height=size;
  const p=tile.getContext("2d");
  p.fillStyle=value==="f"?"#ffc465":"#ff8b83";
  p.fillRect(0,0,size,size);
  p.strokeStyle="rgba(44,30,18,.33)";
  p.lineWidth=ratio*2;
  p.beginPath();
  if(value==="f") {
    for(const x of [-size,0,size]) {
      p.moveTo(x,size);p.lineTo(x+size,0);
    }
  } else {
    p.moveTo(0,size/2); p.lineTo(size,size/2);
  }
  p.stroke();
  return ctx.createPattern(tile,"repeat");
}

export function band(node, mask, ref, isReference=false) {
  const [ctx,w,h,ratio]=canvasFor(node);
  const paint = {t:isReference?"#89bcff":"#76e9b8",f:pattern(ctx,"f",ratio),m:pattern(ctx,"m",ratio)};
  ctx.fillStyle="#284044";
  ctx.fillRect(0,0,w,h);
  const codes=Array.from(mask,(v,i)=>{
    if (v==="1") return ref && ref[i]==="0"?"f":"t";
    return ref && ref[i]==="1"?"m":"-";
  }).join("");
  for(const {start,end,value} of intervals(codes)) {
    if (value==="-") continue;
    const x=Math.round(start*w/mask.length);
    ctx.fillStyle=paint[value];
    ctx.fillRect(x,0,Math.max(1,Math.round(end*w/mask.length)-x),h);
  }
}
