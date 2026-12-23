// Two independent transports. Offsets and rate changes use the Web Audio clock,
// so animation frame drops never accumulate as drift in the playheads.
const $ = selector => document.querySelector(selector);
const asset = name => new URL((/\/(play|web)\/$/.test(new URL('.', import.meta.url).pathname)
  ? '../assets/' : './assets/') + name, import.meta.url).href;
const demos = [
  [['Anchorite','./anchorite.mp3'], ['Smooth',asset('smooth.mp3')]],
  [['Moondance',asset('moondance.mp3')], ['Smooth',asset('smooth.mp3')]]
];
const clock = seconds => Math.floor(seconds/60)+':'+String(Math.floor(seconds%60)).padStart(2,'0');

// Cache the overview once on load. Sample both channels with bounded work even
// for a long set, keeping decoding and drawing out of the playback path.
function overview(buffer) {
  const peaks = new Float32Array(320);
  const width=buffer.length/peaks.length, step=Math.max(1,Math.floor(width/512));
  for(let ch=0;ch<buffer.numberOfChannels;ch++) {
    const samples=buffer.getChannelData(ch);
    for(let i=0;i<peaks.length;i++) {
      const end=Math.min(samples.length,Math.floor((i+1)*width));
      for(let j=Math.floor(i*width);j<end;j+=step)peaks[i]=Math.max(peaks[i],Math.abs(samples[j]));
    }
  }
  return peaks;
}

function makeDeck(id, ctx, output, change) {
  const root=$('#deck-'+id);
  root.append($('#deck-template').content.cloneNode(true));
  const get=selector=>root.querySelector(selector);
  get('b').textContent=id;
  const title=get('strong'), status=get('small'), play=get('.play'), seek=get('.seek');
  const wave=get('canvas'), brush=wave.getContext('2d'), time=get('time');
  const colour=getComputedStyle(root).getPropertyValue('--accent').trim();
  const gain=ctx.createGain(), low=ctx.createBiquadFilter();
  low.type='lowshelf'; low.frequency.value=240;
  low.connect(gain); gain.connect(output);
  let buffer, source, offset=0, anchor=0, rate=1, request=0, level=1, lastTime='';
  const deck={id,colour,peaks:null,title:'',playing:false,loading:false,volume:1,position,play:toggle,
              cue,seek:jump,load,update,fraction:()=>buffer?position()/buffer.duration:0,ready:()=>!!buffer};
  for(const input of root.querySelectorAll('input,button')) {
    input.setAttribute('aria-label','Deck '+id+' '+input.title);
  }
  function position() {
    if(!buffer)return 0;
    return (offset+(source?(ctx.currentTime-anchor)*rate:0))%buffer.duration;
  }
  function update() {
    if(!buffer)return;
    const t=position(), label=clock(t)+' / '+clock(buffer.duration);
    if(label!==lastTime){time.textContent=label;lastTime=label;}
    const f=t/buffer.duration;
    seek.value=f;
    get('.wave').style.setProperty('--pos',f*100+'%');
  }
  function stop() {
    if(!source)return;
    offset=position();
    source.stop(); source.disconnect(); source=null;
    deck.playing=false;
  }
  function start() {
    source=ctx.createBufferSource();
    source.buffer=buffer; source.loop=true; source.playbackRate.value=rate;
    source.connect(low); anchor=ctx.currentTime; source.start(anchor,offset);
    deck.playing=true;
  }
  function sync() {
    play.textContent=deck.playing?'Pause':'▶ Play';
    play.setAttribute('aria-pressed',String(deck.playing));
    root.classList.toggle('spinning',deck.playing);
    update(); change();
  }
  function toggle() {
    if(!buffer)return;
    if(source)stop();
    else {
      if(ctx.state!=='running')ctx.resume().catch(()=>{stop();sync();status.textContent='Tap play to enable audio';});
      start();
    }
    sync();
  }
  function cue() {stop(); offset=0; sync();}
  function jump(f) {
    if(!buffer)return;
    const resume=!!source;
    stop(); offset=Math.min(buffer.duration-.001,Math.max(0,f*buffer.duration));
    if(resume)start();
    update();
  }
  async function load(file) {
    const token=++request;
    deck.loading=true;
    status.textContent='Loading…';
    const options=file?[[file.name.replace(/\.[^.]+$/,''),null]]:demos[id==='A'?0:1];
    for(const [name,url] of options) {
      try {
        const data=file || await fetch(url);
        if(!file && !data.ok)continue;
        const decoded=await ctx.decodeAudioData(await data.arrayBuffer());
        if(token!==request)return false;
        const peaks=overview(decoded);
        stop(); buffer=decoded; offset=0;
        deck.peaks=peaks; deck.title=title.textContent=name;
        title.title=name;
        deck.loading=false;status.textContent='';
        brush.clearRect(0,0,wave.width,wave.height);
        brush.fillStyle=colour;
        peaks.forEach((v,i)=>{
          const h=Math.max(1,v*wave.height*.47);
          brush.fillRect(i*3,wave.height/2-h,2,h*2);
        });
        for(const control of [play,get('.cue'),seek])control.disabled=false;
        sync(); return true;
      } catch(error) {
        if(token!==request)return false;
      }
    }
    deck.loading=false;
    status.textContent=file?'Cannot decode file':'Load an audio file';
    return false;
  }
  play.onclick=toggle;
  get('.cue').onclick=cue;
  seek.oninput=()=>jump(+seek.value);
  get('.level').oninput=e=>{
    level=+e.target.value;
    gain.gain.setTargetAtTime(level,ctx.currentTime,.006);
    deck.volume=level;
    change();
  };
  get('.tempo').oninput=e=>{
    offset=position(); anchor=ctx.currentTime; rate=1+(+e.target.value)/100;
    if(source)source.playbackRate.setValueAtTime(rate,anchor);
    get('output').textContent=(rate>1?'+':'')+(+e.target.value).toFixed(1)+'%';
  };
  get('.tempo').ondblclick=e=>{e.target.value=0; e.target.oninput(e);};
  get('.cut').onclick=e=>{
    const cut=e.target.getAttribute('aria-pressed')!=='true';
    low.gain.setTargetAtTime(cut?-30:0,ctx.currentTime,.012);
    e.target.setAttribute('aria-pressed',String(cut));
  };
  const input=get('[type=file]');
  get('.load').onclick=()=>input.click();
  input.onchange=()=>{if(input.files[0])load(input.files[0]);input.value='';};
  return deck;
}

export function createMixer(ctx, splitter) {
  const master=ctx.createGain();
  master.channelCount=2; master.channelCountMode='explicit';
  master.connect(ctx.destination);
  master.connect(splitter);
  const channels=[ctx.createGain(),ctx.createGain()];
  channels.forEach(c=>c.connect(master));
  const fader=$('#crossfade'), sound=$('#sound');
  let paused=[], touched=false, lastTick=0;
  const decks=['A','B'].map((id,i)=>makeDeck(id,ctx,channels[i],change));
  function playing(){return decks.some(d=>d.playing);}
  function change() {
    const live=decks.filter(d=>d.playing);
    if(live.length)touched=true;
    sound.classList.toggle('on',!!live.length);
    if(touched) sound.textContent=live.length?'Ⅱ  '+live.map(d=>d.title).join(' + '):'▶ Resume mix';
    decks.forEach((d,i)=>{
      const fraction=i ? +fader.value : 1-fader.value;
      $('#deck-'+d.id).classList.toggle('audible',d.playing && fraction>0 && d.volume>0);
    });
  }
  function fade(value) {
    fader.value=value;
    const x=+fader.value;
    // Smooth parameter changes without buffering the audio. Keep headroom
    // when two mastered tracks overlap at the midpoint.
    channels.forEach((ch,i)=>{
      const target=Math.sin((i?x:1-x)*Math.PI/2)/(1+.35*Math.sin(Math.PI*x));
      ch.gain.setTargetAtTime(target,ctx.currentTime,.008);
    });
    change();
  }
  channels[1].gain.value=0;
  fader.oninput=()=>fade(fader.value);
  fader.ondblclick=()=>fade(.5);
  $('#fade-a').onclick=()=>fade(0);
  $('#fade-b').onclick=()=>fade(1);
  function open(){
    for(const d of decks)if(!d.ready()&&!d.loading)d.load();
  }
  function toggleMaster(){
    if(playing()){
      paused=decks.filter(d=>d.playing);
      paused.forEach(d=>d.play());
    } else {
      const target=paused.length?paused:[decks[+fader.value>.5?1:0]];
      target.forEach(d=>d.play()); paused=[];
    }
  }
  async function drop(file,target){
    if(target)return decks[target.id==='deck-A'?0:1].load(file);
    if(ctx.state==='suspended')await ctx.resume();
    if(await decks[0].load(file)){
      if(decks[1].playing)decks[1].play();
      fade(0); decks[0].play();
    } else sound.textContent='Cannot decode file';
  }
  return {decks,playing,fade,open,drop,toggleMaster,get blend(){return +fader.value;},
    update(now){
      if(now-lastTick<33)return;
      lastTick=now;
      for(const d of decks)if(d.playing)d.update();
    }};
}
