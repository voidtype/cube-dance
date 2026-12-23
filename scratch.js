// Fractional sample delays, with progressively lower cutoffs as the record
// spins faster. Build the Blackman-windowed sinc bank once, outside process().
const TAPS=32, PHASES=128, BANDS=24;
function filterBank(){
  const table=new Float32Array(TAPS*(PHASES+1)*BANDS);
  for(let b=0;b<BANDS;b++){
    const cutoff=1/(1+b*.2);
    for(let p=0;p<=PHASES;p++){
      const base=(b*(PHASES+1)+p)*TAPS;
      let sum=0;
      for(let j=0;j<TAPS;j++){
        const x=Math.PI*(j-15-p/PHASES), w=x/16;
        const s=x===0?cutoff:Math.sin(x*cutoff)/x;
        sum+=table[base+j]=s*(.42+.5*Math.cos(w)+.08*Math.cos(2*w));
      }
      for(let j=0;j<TAPS;j++)table[base+j]/=sum;
    }
  }
  return table;
}
let bank;
const clamp=(x,min,max)=>Math.max(min,Math.min(max,x));

export class Stylus {
  constructor(sr) {
    bank??=filterBank();
    this.sr=sr;
    this.rates=new Float32Array(Math.ceil(sr*.1));
    this.accel=1-Math.exp(-1/(.0025*sr));
    this.envelope=1-Math.exp(-1/(.0015*sr));
    this.gain=this.speed=0;
  }
  command({type,at,origin,channels,stamp,rate,end},frame=0) {
    if(type==='lift'){
      this.held=false;
      if(rate && this.channels){
        // Meet the scheduled music source at the same sample AND velocity.
        // This also brings a backwards-moving record through zero smoothly.
        const n=Math.max(1,Math.round(end*this.sr)-frame);
        this.glide={n,i:0,start:this.position,delta:at-this.position,v:this.speed,rate};
      }
      return;
    }
    if(channels){
      this.origin=origin;
      this.channels=channels;
    }
    if(type==='grab'){
      this.held=true;
      this.glide=null;
      this.position=this.last=at;
      this.stamp=stamp;
      this.speed=this.gain=this.read=this.write=0;
      return;
    }
    if(!this.held)return;
    // Write a continuous velocity segment for the distance travelled during
    // the event interval. Preserve individual coalesced samples. A steady
    // pull at 60 Hz must not become 60 little accelerations each second.
    const dt=clamp((stamp-this.stamp)*.001,.0005,.032);
    const distance=at-this.last;
    this.last=at;this.stamp=stamp;
    const start=Math.max(this.read,this.write);
    const room=this.rates.length-(start-this.read);
    const n=Math.min(room,Math.round(this.sr*dt));
    if(n<=0)return;
    const speed=clamp(distance/n,-5,5);
    const k=start%this.rates.length;
    this.rates.fill(speed,k,Math.min(k+n,this.rates.length));
    if(k+n>this.rates.length)this.rates.fill(speed,0,k+n-this.rates.length);
    this.write=start+n;
  }
  render(out) {
    if(!this.channels)return;
    const [left,right=left]=this.channels;
    for(let i=0;i<out[0].length;i++){
      const g=this.glide;
      let fade=1;
      if(g){
        const u=g.i/g.n;
        this.position=g.start+g.delta*u*u*(3-2*u)+g.n*u*(1-u)*((1-u)*g.v-u*g.rate);
        this.speed=(6*u*(1-u)*g.delta/g.n)+(1-u)*(1-3*u)*g.v+u*(3*u-2)*g.rate;
        fade=Math.min(1,(g.n-g.i)/(.005*this.sr));
        g.i++;
      }else{
        const target=this.read<this.write?this.rates[this.read%this.rates.length]:0;
        this.read++;
        this.speed+=(target-this.speed)*this.accel;
        this.position+=this.speed;
      }
      const speed=Math.abs(this.speed);
      const amp=this.held||g?Math.min(1,speed*18)*fade:0;
      this.gain+=(amp-this.gain)*this.envelope;
      const x=this.position-this.origin, j=Math.floor(x);
      if(this.gain>.00001 && j>=15 && j+16<left.length){
        const phase=Math.round((x-j)*PHASES);
        const band=clamp((speed-1)*5,0,BANDS-2);
        const b=Math.floor(band), blend=band-b;
        let a=(b*(PHASES+1)+phase)*TAPS, c=a+(PHASES+1)*TAPS;
        let l=0,r=0;
        for(let k=j-15;k<=j+16;k++,a++,c++){
          const weight=bank[a]+blend*(bank[c]-bank[a]);
          l+=left[k]*weight;r+=right[k]*weight;
        }
        out[0][i]=l*this.gain;
        out[1][i]=r*this.gain;
      }
      if(g && g.i>=g.n){this.channels=this.glide=null;return;}
    }
    if(!this.held && !this.glide && this.gain<.0001)this.channels=null;
  }
}

if(typeof registerProcessor==='function'){
  registerProcessor('cube-stylus',class extends AudioWorkletProcessor {
    constructor(){
      super();
      this.reader=new Stylus(sampleRate);
      this.port.onmessage=e=>this.reader.command(e.data,currentFrame);
    }
    process(inputs,outputs){
      this.reader.render(outputs[0]);
      return true;
    }
  });
}

// Keep the worklet at device rate. decodeAudioData already resamples into this
// context. The fallback is for LAN previews where AudioWorklet is unavailable.
export async function prepareScratch(ctx){
  if(!ctx.audioWorklet)return false;
  try {
    await ctx.audioWorklet.addModule(import.meta.url);
    return true;
  } catch {return false;}
}

export function stylusOutput(ctx, output, worklet){
  let send;
  if(worklet){
    const node=new AudioWorkletNode(ctx,'cube-stylus',{numberOfInputs:0,outputChannelCount:[2]});
    node.connect(output);
    send=(command,transfer)=>node.port.postMessage(command,transfer);
  } else {
    const reader=new Stylus(ctx.sampleRate);
    const node=ctx.createScriptProcessor(512,0,2);
    node.onaudioprocess=({outputBuffer:b})=>reader.render([b.getChannelData(0),b.getChannelData(1)]);
    node.connect(output);
    send=command=>reader.command(command,ctx.currentTime*ctx.sampleRate);
  }
  let origin;
  return (type,buffer,seconds,stamp,rate,end)=>{
    if(type==='lift'){send({type,at:seconds*ctx.sampleRate,rate,end});return;}
    const at=seconds*ctx.sampleRate;
    if(type==='grab'||at-origin<ctx.sampleRate*.5||at-origin>ctx.sampleRate*1.5){
      origin=Math.floor(at)-ctx.sampleRate;
      const channels=[];
      for(let ch=0;ch<Math.min(2,buffer.numberOfChannels);ch++){
        const src=buffer.getChannelData(ch), window=new Float32Array(ctx.sampleRate*2+2);
        let start=((origin%src.length)+src.length)%src.length;
        for(let n=0;n<window.length;){
          const count=Math.min(src.length-start,window.length-n);
          window.set(src.subarray(start,start+count),n);
          n+=count;start=0;
        }
        channels.push(window);
      }
      send({type,at,stamp,origin,channels},channels.map(c=>c.buffer));
    } else send({type,at,stamp});
  };
}
