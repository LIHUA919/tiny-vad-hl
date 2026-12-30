import {RATE} from "./models.mjs";

// Create a short-lived source for each seek. Reuse only the active audio buffer.
export class Player {
  constructor(update, report) {
    this.update = update;
    this.report = report;
    this.offset = 0;
    this.pcm = null;
    this.node = null;
    this.serial = 0;
    this.tick = this.tick.bind(this);
  }
  get playing() { return !!this.node; }
  get duration() { return this.pcm ? this.pcm.length/RATE : 0; }
  get position() {
    return Math.min(this.duration, this.offset + (this.node ? this.ctx.currentTime-this.started : 0));
  }
  tick() {
    this.update(this.position);
    if (this.playing) this.animation = requestAnimationFrame(this.tick);
  }
  pause() {
    this.serial++;
    this.offset = this.position;
    const old = this.node;
    this.node = null;
    if (old) {
      old.onended = null;
      old.stop();
      old.disconnect();
    }
    cancelAnimationFrame(this.animation);
    this.tick();
  }
  async play() {
    if (!this.pcm || this.node) return;
    const id = ++this.serial;
    try {
      this.ctx ??= new AudioContext();
      if (this.ctx.state !== "running") await this.ctx.resume();
      if (this.serial !== id) return;
      if (this.offset >= this.duration-.0001) this.offset=0;
      if (!this.buffer) {
        this.buffer = this.ctx.createBuffer(1,this.pcm.length,RATE);
        const dst=this.buffer.getChannelData(0);
        for(let i=0;i<dst.length;i++) dst[i]=this.pcm[i]/32768;
      }
      const node = this.ctx.createBufferSource();
      node.buffer=this.buffer;
      node.connect(this.ctx.destination);
      node.onended=()=>{
        if (this.node!==node) return;
        this.offset=this.duration;
        this.node=null;
        node.disconnect();
        cancelAnimationFrame(this.animation);
        this.tick();
      };
      this.started=this.ctx.currentTime;
      node.start(0,this.offset);
      this.node=node;
      this.tick();
    } catch {
      if(this.serial===id) this.report("playError");
    }
  }
  load(pcm, preserve=false) {
    const resume=preserve && this.playing;
    this.pause();
    if (!preserve || this.offset>=this.duration) this.offset=0;
    this.buffer=null;
    this.pcm=pcm;
    this.tick();
    if (resume) this.play();
  }
  seek(seconds) {
    const resume=this.playing;
    this.pause();
    this.offset=Math.max(0,Math.min(seconds,this.duration));
    this.tick();
    if (resume && this.offset<this.duration) this.play();
  }
}
