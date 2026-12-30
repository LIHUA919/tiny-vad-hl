import {NAMES, FRAME, RATE} from "./models.mjs";
import {readFixture, remix, decodeLocal, gate, stats, wav} from "./audio.mjs";
import {translate} from "./copy.mjs";
import {Player} from "./player.mjs";
import {wave, band} from "./tracks.mjs";

const $=id=>document.getElementById(id);
const many=selector=>document.querySelectorAll(selector);
const query=new URLSearchParams(location.search);
let zh=query.has("lang")?query.get("lang")==="zh":navigator.language.toLowerCase().startsWith("zh");
let scene=null, selected="mix", generation=0, activeWorker=null, currentTask=null, lastError="";
let lastFrame=-1, dragging=false, wasPlaying=false;
const cache=new Map();
const tr=k=>translate(k,zh);
const player=new Player(update,showError);
const sec=n=>(n*FRAME/RATE).toFixed(2);
function clock(t) {
  const ticks=Math.floor(t*100+1e-8);
  return Math.floor(ticks/6000)+":"+(ticks%6000/100).toFixed(2).padStart(5,"0");
}
function metricLabel(id, key) {
  const [label,unit]=tr(key).split(" (");
  const parent=$(id);
  parent.textContent=label;
  if(unit) {
    const small=document.createElement("span");
    small.className="unit";
    small.textContent=" ("+unit;
    parent.append(small);
  }
}

function showError(key) {
  lastError=key;
  $("alert").hidden=!key;
  $("alert").textContent=key?tr(key):"";
}
function busy(key="",progress) {
  currentTask=key?{key,progress}:null;
  $("status").hidden=!key;
  $("message").textContent=key?tr(key)+(progress!==undefined?" · "+Math.floor(progress*100)+"%":""):"";
  $("deck").setAttribute("aria-busy",String(!!key));
}
function cancel() {
  generation++;
  activeWorker?.terminate();
  activeWorker=null;
  busy();
  const btn=$("runSilero");
  if(btn) btn.disabled=false;
  return generation;
}

function renderLocale() {
  document.documentElement.lang=zh?"zh-CN":"en";
  document.title=zh?"Tiny VAD · 人声检测试听":"Tiny VAD · Listening room";
  $("language").textContent=zh?"English":"中文";
  $("language").lang=zh?"en":"zh-CN";
  many("[data-i]").forEach(el=>el.textContent=tr(el.dataset.i));
  $("seek").ariaLabel=tr("seek");
  $("rewind").ariaLabel=tr("restart");
  $("choices").ariaLabel=zh?"音频选择":"Audio sources";
  $("deck").ariaLabel=zh?"逐帧试听":"Playback";
  if(currentTask) busy(currentTask.key,currentTask.progress);
  showError(lastError);
  if(scene) render();
}

function loadAsset(name) {
  if (!cache.has(name)) {
    const value=fetch("./audio/"+name,{credentials:"omit"}).then(async r=>{
      if(!r.ok) throw Error("demoError");
      return name.endsWith(".json") ? r.json() : readFixture(await r.arrayBuffer());
    }).catch(err=>{cache.delete(name);throw err;});
    cache.set(name,value);
  }
  return cache.get(name);
}

async function choose(name) {
  const token=cancel();
  showError("");
  const mode=name==="saw"?$("snr").value:"";
  const alternate=name==="saw" && mode!=="20";
  const key=alternate?"saw-"+mode:name;
  busy("wait");
  try {
    const [manifest,base,layer]=await Promise.all([
      loadAsset("scenes.json"),loadAsset(name+".wav"),alternate?loadAsset("saw-layer.wav"):null
    ]);
    if(token!==generation) return;
    const row=manifest[key];
    const samples=alternate?remix(base,layer,row):base;
    if(samples.length!==row.reference.length*FRAME) throw Error("demoError");
    busy();
    setScene({name,key,mode,samples,ref:row.reference,masks:row.decisions},scene?.name==="saw" && name==="saw");
  } catch {
    if(token!==generation) return;
    busy();showError("demoError");
    if (scene?.name==="saw") $("snr").value=scene.mode;
  }
}

function runWorker(pcm,neural,token) {
  const worker=new Worker(new URL("./engine.worker.mjs",import.meta.url),{type:"module"});
  activeWorker=worker;
  return new Promise((resolve,reject)=>{
    const finish=()=>{
      worker.terminate();
      if(activeWorker===worker) activeWorker=null;
    };
    const fail=()=>{finish();reject(Error(neural?"sileroError":"workerError"));};
    worker.onerror=fail;
    worker.onmessageerror=fail;
    worker.onmessage=({data})=>{
      if(generation!==token){finish();return;}
      if(data.type==="progress") busy("analyze",data.value);
      if(data.type==="error") fail();
      if(data.type==="done"){finish();resolve(data.masks);}
    };
    const buffer=pcm.slice().buffer;
    worker.postMessage({buffer,neural},[buffer]);
  });
}

async function own(files) {
  const token=cancel();
  showError("");
  try {
    if(files.length!==1) throw Error("oneFile");
    const file=files[0];
    if(!file.type.startsWith("audio/") && !/\.(wav|mp3|m4a|flac|ogg|oga|aac|webm|aif|aiff|opus)$/i.test(file.name))
      throw Error("extension");
    player.pause();
    busy("decode");
    const samples=await decodeLocal(file);
    if(token!==generation) return;
    busy("analyze",0);
    const masks=await runWorker(samples,false,token);
    if(token!==generation) return;
    busy();
    selected="mix";
    setScene({name:"file",label:file.name,samples,masks,ref:null});
    if(!masks.WebRTC) showError("rtcError");
  } catch(err) {
    if(token!==generation)return;
    busy();
    showError(["oneFile","extension","empty","short","limit","codec"].includes(err.message)?err.message:"workerError");
  }
}

async function extraModel() {
  const token=cancel();
  showError("");
  $("runSilero").disabled=true;
  busy("downloadSil");
  try {
    const masks=await runWorker(scene.samples,true,token);
    if(token!==generation) return;
    Object.assign(scene.masks,masks);
    busy();render();
  } catch {
    if(token!==generation) return;
    cancel();showError("sileroError");
  }
}

function setScene(item,keep=false) {
  scene=item;
  if(selected!=="mix" && !item.masks[selected]) selected="mix";
  if(!keep) {
    dragging=false;
    player.load(null);
  }
  render();
  audition(selected,keep);
}

function audition(name,keep=true) {
  if(!scene || (name!=="mix" && !scene.masks[name]))return;
  selected=name;
  $("listen").value=name;
  many(".pickTrack").forEach(btn=>{
    const on=btn.dataset.track===name;
    btn.closest(".lane").classList.toggle("active",on);
    btn.setAttribute("aria-pressed",String(on));
  });
  player.load(gate(scene.samples,scene.masks[name]),keep);
}

function newLane(name) {
  const el=document.createElement("div");
  el.className="lane";
  const btn=document.createElement("button");
  btn.type="button";btn.className="pickTrack";btn.dataset.track=name;
  btn.setAttribute("aria-label",tr("listenRow")+" · "+name);
  const active=name===selected;
  btn.setAttribute("aria-pressed",String(active));
  el.classList.toggle("active",active);
  btn.addEventListener("click",()=>audition(selected===name?"mix":name));
  btn.textContent=name;
  const label={A:"497 B",B:"434 B",WebRTC:"mode 3",Silero:"0.60"}[name];
  const small=document.createElement("small");small.textContent=label;
  btn.append(small);el.append(btn);
  const mask=scene.masks[name];
  if (!mask) {
    btn.disabled=true;
    if(name==="Silero") {
      const run=document.createElement("button");
      run.className="runExtra";run.type="button";run.id="runSilero";run.disabled=!!activeWorker;
      run.textContent=tr("run");run.addEventListener("click",extraModel);
      el.append(run);
    } else {
      const info=document.createElement("span");info.className="details";info.textContent=tr("unavailable");el.append(info);
    }
    return el;
  }
  const {speech,fp,fn}=stats(mask,scene.ref);
  const line=document.createElement("canvas");
  line.id="lane-"+name;
  line.setAttribute("role","img");
  const left=scene.ref ? sec(fp) : sec(speech);
  const right=scene.ref ? (scene.ref.includes("1")?sec(fn):"—") : (speech*100/mask.length).toFixed(1)+"%";
  line.setAttribute("aria-label",name+" · "+$("leftTitle").textContent+" "+left+" · "+$("rightTitle").textContent+" "+right);
  el.append(line);
  for (const value of [left,right]) {
    const cell=document.createElement("span");cell.className="number";cell.textContent=value;el.append(cell);
  }
  return el;
}

function render() {
  if(!scene)return;
  const own=scene.name==="file";
  const duration=scene.samples.length/RATE;
  const only=scene.mode==="only";
  many("[data-scene]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.scene===scene.name)));
  $("pick").setAttribute("aria-pressed",String(own));
  $("clearFile").hidden=!own;
  $("now").textContent=own?scene.label:tr(only?"sawOnly":scene.name+"Title");
  $("now").title=$("now").textContent;
  $("hint").textContent=(own?"":"#"+({wind:209,saw:163,steps:69}[scene.name])+" · " +
    (scene.name==="wind"?"15 dB · ":""))+tr(own?"localHint":only?"sawOnlyHint":scene.name+"Hint");
  $("snrWrap").hidden=scene.name!=="saw";
  if(scene.name==="saw")$("snr").value=scene.mode;
  $("duration").textContent=clock(duration);
  $("seek").max=String(duration);
  $("refRow").hidden=own;
  if(!own) {
    const length=sec(scene.ref.split("1").length-1);
    $("refTotal").textContent=length+" s "+tr("refTime");
    $("refLane").setAttribute("aria-label",tr("ref")+" "+length+" s");
  }
  $("ticks").replaceChildren(...[0,1,2,3,4].map(i=>{
    const tick=document.createElement("span");
    tick.textContent=i? (Math.round(scene.samples.length/FRAME*3*i/4)/100).toFixed(duration>100?0:2):"0";
    return tick;
  }));
  metricLabel("leftTitle",own?"kept":"left");
  metricLabel("rightTitle",own?"share":"right");
  many(".refKey,.falseKey,.missKey").forEach(el=>el.hidden=own);
  $("correct").textContent=tr(own?"predicted":"hit");
  $("quiet").textContent=tr(own?"suppressed":"quiet");
  for(const opt of $("listen").options) opt.disabled=opt.value!=="mix" && !scene.masks[opt.value];
  $("listen").value=selected;
  $("lanes").replaceChildren(...NAMES.map(newLane));
  ["listen","play","saveWav","saveCsv"].forEach(id=>$(id).disabled=false);
  lastFrame=-1;
  repaint();
  update(player.position);
}

function repaint() {
  if (!scene)return;
  wave($("wave"),scene.samples);
  if(scene.ref)band($("refLane"),scene.ref,null,true);
  for (const [key,mask] of Object.entries(scene.masks)) band($("lane-"+key),mask,scene.ref);
}

function update(pos) {
  $("elapsed").textContent=clock(pos);
  const playing=player.playing;
  $("play").ariaLabel=tr(playing?"pause":"play");
  $("playShape").setAttribute("d",playing?"M6 5h4v14H6zM14 5h4v14h-4z":"M7 4L21 12 7 20Z");
  if(!scene)return;
  const fraction=Math.min(1,pos*RATE/scene.samples.length);
  $("needle").style.left=(fraction*100)+"%";
  if(!dragging)$("seek").value=String(pos);
  const index=Math.min(scene.samples.length/FRAME-1,Math.floor(pos*RATE/FRAME+1e-8));
  if(index===lastFrame)return;
  lastFrame=index;
  const active=NAMES.filter(n=>scene.masks[n]?.[index]==="1");
  const ref=scene.ref?tr("ref")+" · "+tr(scene.ref[index]==="1"?"hasSpeech":"noSpeech")+"  /  ":"";
  $("inspector").textContent=ref+tr("detected")+" · "+(active.join(", ")||tr("none"));
}

function save(blob, filename) {
  const a=document.createElement("a");
  const link=URL.createObjectURL(blob);
  a.href=link;a.download=filename;a.click();
  setTimeout(()=>URL.revokeObjectURL(link),60000);
}
function exportFrames() {
  const keys=Object.keys(scene.masks);
  const lines=[["start_ms","end_ms",...(scene.ref?["reference"]:[]),...keys].join(",")];
  for(let i=0;i<scene.samples.length/FRAME;i++)
    lines.push([30*i,30*i+30,...(scene.ref?[scene.ref[i]]:[]),...keys.map(k=>scene.masks[k][i])].join(","));
  save(new Blob([lines.join("\n")+"\n"],{type:"text/csv;charset=utf-8"}),"tiny-vad-"+(scene.key||"local")+".csv");
}

$("saveCsv").onclick=exportFrames;
$("saveWav").onclick=()=>save(wav(player.pcm),"tiny-vad-"+(scene.key||"local")+"-"+selected+".wav");
$("cancel").onclick=()=>{cancel();if(scene?.name==="saw")$("snr").value=scene.mode;};
$("clearFile").onclick=()=>{cancel();scene=null;selected="mix";player.load(null);$("now").textContent="";$("now").removeAttribute("title");
  $("lanes").replaceChildren();$("clearFile").hidden=true;$("inspector").textContent="";
  $("wave").getContext("2d").clearRect(0,0,$("wave").width,$("wave").height);
  ["play","listen","saveWav","saveCsv"].forEach(id=>$(id).disabled=true);
  choose("wind");};
$("language").onclick=()=>{
  zh=!zh;
  const url=new URL(location.href);
  url.searchParams.set("lang",zh?"zh":"en");history.replaceState(null,"",url);
  renderLocale();
};
$("listen").onchange=()=>audition($("listen").value);
$("snr").onchange=()=>choose("saw");
many("[data-scene]").forEach(btn=>btn.onclick=()=>choose(btn.dataset.scene));
$("pick").onclick=()=>$("audioFile").click();
$("audioFile").onchange=()=>{
  const files=Array.from($("audioFile").files);$("audioFile").value="";
  if(files.length)own(files);
};
let exits;
window.addEventListener("dragover",e=>{
  if(!Array.from(e.dataTransfer.types).includes("Files"))return;
  e.preventDefault();e.dataTransfer.dropEffect="copy";$("drop").hidden=false;
  clearTimeout(exits);exits=setTimeout(()=>$("drop").hidden=true,350);
});
window.addEventListener("drop",e=>{
  e.preventDefault();$("drop").hidden=true;
  if(e.dataTransfer.files.length) own(Array.from(e.dataTransfer.files));
});
$("play").onclick=()=>player.playing?player.pause():player.play();
$("rewind").onclick=()=>player.seek(0);
$("seek").addEventListener("pointerdown",()=>{
  dragging=true;wasPlaying=player.playing;player.pause();
});
$("seek").oninput=()=>player.seek(Number($("seek").value));
function releaseSeek() {
  if(!dragging)return;
  dragging=false;
  if(wasPlaying&&player.position<player.duration)player.play();
}
window.addEventListener("pointerup",releaseSeek);
window.addEventListener("pointercancel",releaseSeek);
$("seek").onkeydown=e=>{
  if(["ArrowLeft","ArrowRight"].includes(e.key)){
    e.preventDefault();player.seek(player.position+(e.key==="ArrowLeft"?-1:1)*(e.shiftKey?1:.03));
  }
};
document.addEventListener("keydown",e=>{
  if(e.code==="Space" && e.target===document.body && scene) {e.preventDefault();$("play").click();}
});
window.addEventListener("pagehide",()=>{cancel();player.pause();});
new ResizeObserver(repaint).observe($("studio"));
renderLocale();
// Only allow built-in demonstrations as link targets. Never put local file details in a URL.
const initialScene=["wind","steps","saw"].includes(query.get("scene"))?query.get("scene"):"wind";
if(initialScene==="saw" && ["20","15","10","5","0","only"].includes(query.get("snr")))
  $("snr").value=query.get("snr");
choose(initialScene);
