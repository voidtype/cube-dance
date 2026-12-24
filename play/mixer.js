// Two independent transports. Offsets and rate changes use the Web Audio clock,
// so animation frame drops never accumulate as drift in the playheads.
const scratchURL = new URL('./scratch.js',import.meta.url);
scratchURL.search = new URL(import.meta.url).search;
const {prepareScratch, stylusOutput} = await import(scratchURL.href);
const $ = selector => document.querySelector(selector);
const asset = name => new URL((/\/(play|web)\/$/.test(new URL('.', import.meta.url).pathname)
  ? '../assets/' : './assets/') + name, import.meta.url).href;
const demos = [
  [['Anchorite',new URL('./anchorite.mp3',import.meta.url).href], ['Smooth',asset('smooth.mp3')]],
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

// Observe the signal in parallel so display work adds no playback latency.
function meter(ctx,source) {
  const tap=ctx.createAnalyser();
  tap.fftSize=512;
  source.connect(tap);
  const wave=new Float32Array(tap.fftSize);
  return ()=>{
    tap.getFloatTimeDomainData(wave);
    let peak=0;
    for(let i=0;i<wave.length;i++)peak=Math.max(peak,Math.abs(wave[i]));
    return peak;
  };
}

// One amplitude peak per 10 ms, derived from the loaded PCM for the moving trace.
function detail(buffer) {
  const peaks=new Float32Array(Math.ceil(buffer.duration*100));
  const stride=buffer.sampleRate/100;
  for(let c=0;c<buffer.numberOfChannels;c++){
    const data=buffer.getChannelData(c);
    for(let i=0;i<peaks.length;i++){
      let peak=peaks[i];
      const end=Math.min(data.length,Math.floor((i+1)*stride));
      for(let j=Math.floor(i*stride);j<end;j+=4)peak=Math.max(peak,Math.abs(data[j]));
      peaks[i]=peak;
    }
  }
  return peaks;
}

function makeDeck(id, ctx, output, change, audio) {
  const root=$('#deck-'+id);
  root.append($('#deck-template').content.cloneNode(true));
  const get=selector=>root.querySelector(selector);
  get('b').textContent=id;
  const title=get('strong'), status=get('small'), play=get('.play'), seek=get('.seek');
  const wave=get('canvas'), brush=wave.getContext('2d'), time=get('time');
  const colour=getComputedStyle(root).getPropertyValue('--accent').trim();
  const gain=ctx.createGain(), low=ctx.createBiquadFilter();
  low.type='lowshelf'; low.frequency.value=240;
  const mid=ctx.createBiquadFilter(), high=ctx.createBiquadFilter();
  mid.type='peaking'; mid.frequency.value=1000; mid.Q.value=.65;
  high.type='highshelf'; high.frequency.value=4000;
  low.connect(mid); mid.connect(high); high.connect(gain); gain.connect(output);
  const filters=[high,mid,low], eq=[0,0,0];
  function setEQ(i,db) {
    eq[i]=Math.max(-30,Math.min(6,db));
    filters[i].gain.setTargetAtTime(eq[i],ctx.currentTime,.012);
    if(i===2)get('.cut').setAttribute('aria-pressed',String(eq[i]===-30));
  }
  function setSlider(selector,value) {
    const el=get(selector);
    el.value=value;
    el.oninput({target:el});
  }
  let buffer, source, envelope, offset=0, anchor=0, rate=1, request=0, level=1, lastTime='';
  let stylus, held=null;
  const cues=Array(8).fill(null);
  const deck={eq,setEQ,meter:meter(ctx,high), get rate(){return rate;},
              get duration(){return buffer?.duration||0;},
              setLevel:value=>setSlider('.level',value), setTempo:pct=>setSlider('.tempo',pct),
              browse:()=>input.click(),grab,scrub,lift,hot,cues,scratching:false,id,colour,peaks:null,title:'',playing:false,loading:false,volume:1,position,play:toggle,
              cue,seek:jump,load,update,fraction:()=>buffer?position()/buffer.duration:0,ready:()=>!!buffer};
  for(const input of root.querySelectorAll('input,button')) {
    input.setAttribute('aria-label','Deck '+id+' '+input.title);
  }
  const strip=get('.scratch');
  const pads=[...root.querySelectorAll('.hot')];
  function grab(pointer,stamp) {
    if(held || !buffer)return false;
    if(ctx.state!=='running')ctx.resume().catch(()=>{status.textContent='Tap to enable audio';});
    const resume=!!source;
    stop();
    held={pointer,resume,at:offset};
    deck.scratching=true;
    stylus??=stylusOutput(ctx,low,audio.worklet);
    stylus('grab',buffer,offset,stamp);
    root.classList.add('held');
    sync();
    return true;
  }
  function scrub(pointer,delta,stamp) {
    if(held?.pointer!==pointer || !Number.isFinite(delta))return;
    held.at+=Math.min(.35,Math.max(-.35,delta));
    offset=((held.at%buffer.duration)+buffer.duration)%buffer.duration;
    stylus('move',buffer,held.at,stamp);
  }
  function lift(pointer, tap=false) {
    if(!held || held.pointer!==pointer)return;
    const playAfter=tap?!held.resume:held.resume;
    const glide=playAfter && !tap ? .072 : 0;
    const handover=ctx.currentTime+glide;
    const end=held.at+glide*rate*.5;
    stylus('lift',buffer,end,0,glide?rate:0,handover);
    offset=((end%buffer.duration)+buffer.duration)%buffer.duration;
    held=null;
    deck.scratching=false;
    root.classList.remove('held');
    if(playAfter)start(handover);
    sync();
  }
  function release(){if(held)lift(held.pointer);}
  addEventListener('blur',release);
  document.addEventListener('visibilitychange',release);
  new MutationObserver(()=>{if(!document.body.classList.contains('booth'))release();})
    .observe(document.body,{attributes:true,attributeFilter:['class']});
  let prevX;
  strip.onpointerdown=e=>{
    if(e.button!==0 || !grab(e.pointerId,e.timeStamp))return;
    strip.setPointerCapture(e.pointerId);
    prevX=e.clientX;
  };
  strip.onpointermove=e=>{
    if(held?.pointer!==e.pointerId || !strip.hasPointerCapture(e.pointerId))return;
    const samples=e.getCoalescedEvents?.();
    const scale=.38/Math.max(140,strip.clientWidth);
    for(const point of samples?.length?samples:[e]){
      scrub(e.pointerId,(point.clientX-prevX)*scale,point.timeStamp);
      prevX=point.clientX;
    }
  };
  strip.onpointercancel=strip.onlostpointercapture=strip.onpointerup=e=>lift(e.pointerId);
  function hot(i,clear=false) {
    if(!buffer)return;
    release();
    if(clear || cues[i]===null){
      cues[i]=clear?null:position();
      pads[i].classList.toggle('saved', !clear);
      pads[i].title=clear?'Set hot cue '+'ABCDEFGH'[i]:'Jump to '+clock(cues[i])+' · Shift-click to clear';
      pads[i].setAttribute('aria-label','Deck '+id+' '+pads[i].title);
      return;
    }
    jump(cues[i]/buffer.duration);
    if(!source)toggle();
  }
  pads.forEach((pad,i)=>{
    pad.onclick=e=>hot(i,e.shiftKey);
    pad.oncontextmenu=e=>{e.preventDefault();hot(i,true);};
  });
  function position() {
    if(!buffer)return 0;
    return (offset+(source?Math.max(0,ctx.currentTime-anchor)*rate:0))%buffer.duration;
  }
  function update() {
    if(!buffer)return;
    const t=position(), label=held?clock(t)+'.'+String(Math.floor((t%1)*1000)).padStart(3,'0'):clock(t)+' / '+clock(buffer.duration);
    if(label!==lastTime){time.textContent=label;lastTime=label;}
    const f=t/buffer.duration;
    seek.value=f;
    get('.wave').style.setProperty('--pos',f*100+'%');
  }
  function stop() {
    if(!source)return;
    offset=position();
    const now=ctx.currentTime;
    envelope.gain.cancelScheduledValues(now);
    envelope.gain.setValueAtTime(now<anchor?0:Math.min(1,(now-anchor)/.004),now);
    envelope.gain.linearRampToValueAtTime(0,now+.004);
    source.stop(now+.005);
    source=null;
    deck.playing=false;
  }
  function start(when=ctx.currentTime) {
    source=ctx.createBufferSource();
    source.buffer=buffer; source.loop=true; source.playbackRate.value=rate;
    const node=source, amp=envelope=ctx.createGain();
    node.connect(amp);amp.connect(low);
    anchor=when;
    amp.gain.setValueAtTime(0,when);
    amp.gain.linearRampToValueAtTime(1,when+.004);
    node.onended=()=>{node.disconnect();amp.disconnect();};
    node.start(when,offset);
    deck.playing=true;
  }
  function sync() {
    play.textContent=held?'Hold':deck.playing?'Pause':'▶ Play';
    play.setAttribute('aria-pressed',String(deck.playing));
    root.classList.toggle('spinning',deck.playing);
    update(); change();
  }
  function toggle() {
    if(!buffer)return;
    release();
    if(source)stop();
    else {
      if(ctx.state!=='running')ctx.resume().catch(()=>{stop();sync();status.textContent='Tap play to enable audio';});
      start();
    }
    sync();
  }
  function cue() {release();stop(); offset=0; sync();}
  function jump(f) {
    if(!buffer)return;
    release();
    const resume=!!source;
    stop(); offset=Math.min(buffer.duration-.001,Math.max(0,f*buffer.duration));
    if(resume)start();
    update();
  }
  // A click while the landing track is preloading shares its request.
  // Dropping a user file still supersedes any outstanding demo download.
  let preload;
  function load(file) {
    if (file) return decode(file);
    if (!preload) preload=decode().finally(()=>{preload=null;});
    return preload;
  }
  async function decode(file) {
    const token=++request;
    deck.loading=true;
    status.textContent='Loading…';
    const options=file?[[file.name.replace(/\.[^.]+$/,''),null]]:demos[id==='A'?0:1];
    for(const [name,url] of options) {
      try {
        const data=file || await fetch(url,{priority:'low',signal:AbortSignal.timeout(30000)});
        if(!file && !data.ok)continue;
        const decoded=await ctx.decodeAudioData(await data.arrayBuffer());
        if(token!==request)return false;
        const peaks=overview(decoded);
        release();stop(); buffer=decoded; offset=0;
        pads.forEach((_,i)=>hot(i,true));
        deck.detail=detail(decoded); deck.peaks=peaks; deck.title=title.textContent=name;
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
    setEQ(2,cut?-30:0);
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
  const audio={worklet:false};
  prepareScratch(ctx).then(ready=>{audio.worklet=ready;});
  const decks=['A','B'].map((id,i)=>makeDeck(id,ctx,channels[i],change,audio));
  function playing(){return decks.some(d=>d.playing||d.scratching);}
  function change() {
    const live=decks.filter(d=>d.playing);
    if(live.length)touched=true;
    sound.classList.toggle('on',!!live.length);
    if(touched) sound.textContent=live.length?'Ⅱ  '+live.map(d=>d.title).join(' + '):'▶ Resume mix';
    decks.forEach((d,i)=>{
      const fraction=i ? +fader.value : 1-fader.value;
      $('#deck-'+d.id).classList.toggle('audible',(d.playing||d.scratching) && fraction>0 && d.volume>0);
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
  const stereo=ctx.createChannelSplitter(2);
  master.connect(stereo);
  const meters=[0,1].map(i=>{
    const channel=ctx.createGain();
    stereo.connect(channel,i);
    return meter(ctx,channel);
  });
  return {decks,meters,playing,fade,open,drop,toggleMaster,get blend(){return +fader.value;},
    update(now){
      if(now-lastTick<33)return;
      lastTick=now;
      for(const d of decks)if(d.playing||d.scratching)d.update();
    }};
}
