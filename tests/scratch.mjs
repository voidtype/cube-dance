// Run with Node 22+. Exercise the same sample reader as the live worklet.
import assert from 'node:assert/strict';
import {Stylus} from '../web/scratch.js';

const sr=48000, ramp=Float32Array.from({length:sr*2},(_,i)=>i/(sr*2));
const reader=new Stylus(sr);
const render=(n=128)=>{
  const out=[new Float32Array(n),new Float32Array(n)];
  reader.render(out);
  return out;
};
reader.command({type:'grab',at:48000,origin:0,channels:[ramp],stamp:0});
assert.ok(render()[0].every(x=>x===0));
reader.command({type:'move',at:45600,stamp:16});
for(let i=0;i<5;i++)render();
const [back,right]=render();
assert.deepEqual(back,right);
assert.ok(back[127]>0 && back[127]<back[0]);
reader.command({type:'move',at:48000,stamp:32});
render(512);
const [forward]=render();
assert.ok(forward[127]>forward[0]);
render(4096);
assert.ok(render()[0].every(x=>Math.abs(x)<.0001));
assert.ok(Math.abs(reader.position-48000)<.01);
reader.command({type:'lift'});
render(2048);
assert.equal(reader.channels,null);

// The same steady 1x pull should sound the same at different mouse poll rates.
for(const hz of [60,120,240]){
  const n=sr/hz;
  reader.command({type:'grab',at:24000,origin:0,channels:[ramp],stamp:0});
  for(let i=1;i<=hz/2;i++){
    reader.command({type:'move',at:24000+i*n,stamp:i*1000/hz});
    render(n/2);
    if(i*n>3000)assert.ok(Math.abs(reader.speed-1)<.0001);
    render(n/2);
  }
  render(3000);
  assert.ok(Math.abs(reader.position-48000)<.01);
}

// At 4x a 16 kHz tone would fold back into the audible band.
function rmsAt4x(freq){
  const wave=Float32Array.from({length:sr},(_,i)=>Math.sin(i*2*Math.PI*freq/sr));
  reader.command({type:'grab',at:1000,origin:0,channels:[wave],stamp:0});
  reader.command({type:'move',at:4840,stamp:20});
  render(640);
  const [v]=render(300);
  return Math.sqrt(v.reduce((sum,x)=>sum+x*x,0)/v.length);
}
const bass=rmsAt4x(1000), alias=rmsAt4x(16000);
console.log('4x RMS, 1 kHz and 16 kHz:',bass,alias);
assert.ok(bass>.65 && alias<.005);

// When lifted during a reverse pull the stylus must glide into the source.
reader.command({type:'grab',at:30000,origin:0,channels:[ramp],stamp:0});
reader.command({type:'move',at:29200,stamp:16});
render(600);
reader.command({type:'lift',at:31000,end:.072,rate:1},0);
render(3456);
assert.ok(Math.abs(reader.position-31000)<2 && Math.abs(reader.speed-1)<.01);
