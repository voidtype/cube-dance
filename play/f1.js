// Gestures shared by the landing performance, the side panel and Studio.
export function pulse(button) {
  if (!button) return;
  const glow='inset 0 0 0 4px white, 0 0 0 3px #121520, 0 0 14px 6px #ffedbcbd';
  button.animate([{boxShadow:glow,filter:'brightness(1.35)'},{boxShadow:glow,offset:.18},{}],
    {duration:720,easing:'ease-out'});
}

// Cube Dance MIDI mapping: TYPE opens the palette on press. A short tap
// toggles mono only if no colour was picked. Dragging permits one-pointer use.
export function bindType(button, page, toggle, pick) {
  let held=null;
  button.title='Tap for mono · hold and drag to a swatch or colour';
  function down(id) {
    if (held) return;
    held={id,time:performance.now(),used:false};
    pulse(button);
    page(true);
  }
  function up(id,cancel=false) {
    if (held?.id!==id) return;
    const tap=!cancel && !held.used && performance.now()-held.time<280;
    held=null;
    page(false);
    if (tap) toggle();
  }
  button.onpointerdown=e=>{
    if (e.button!==0 || held) return;
    button.setPointerCapture(e.pointerId);
    down(e.pointerId);
  };
  button.onpointerup=e=>{
    if (held?.id!==e.pointerId) return;
    const target=document.elementFromPoint(e.clientX,e.clientY);
    if (target?.matches('.f1-pad')) pick(target);
    else if (target!==button) held.used=true;
    up(e.pointerId);
  };
  button.onlostpointercapture=button.onpointercancel=e=>up(e.pointerId,true);
  button.oncontextmenu=e=>e.preventDefault();
  button.onkeydown=e=>{
    if (e.key===' ' || e.key==='Enter') {
      e.preventDefault();
      if (!e.repeat) down(e.key);
    }
  };
  window.addEventListener('keyup',e=>up(e.key));
  // Screen reader activation without a pointer or physical key event.
  button.onclick=e=>{if (!e.detail && !held) {pulse(button);toggle();}};
  return {
    used(){if(held) held.used=true;},
    cancel(){if(held) up(held.id,true);}
  };
}

// One pass around the four default programs takes 48 seconds. Use the
// same faders and pad handlers as a visitor, leaving the mix at takeover.
export function landingMix({fader,select,pads,done}) {
  const input=new AbortController();
  let elapsed=0, step=-1, release, releaseAt=0, stopped=false;
  function stop() {
    if (stopped) return;
    stopped=true;
    input.abort();
    release?.();
    done();
  }
  for (const event of ['pointerdown','keydown','wheel','click','input','drop','popstate','pagehide']) {
    window.addEventListener(event,stop,{capture:true,passive:true,signal:input.signal});
  }
  // Avoid latching toggles, freeze, blackout or starting a countdown.
  const rows=[[2,3,1,0],[0,1,0,1],[0,2,1,3],[2,1,2,1]];
  return dt=>{
    if (stopped || document.hidden) return;
    elapsed+=Math.min(dt,.25);
    if (release && elapsed>=releaseAt) {release();release=null;}
    const deck=Math.floor(elapsed/12)%4, next=(deck+1)%4;
    const time=elapsed%12;
    const mix=(1-Math.cos(Math.PI*time/12))/2;
    fader(deck,1-mix);
    fader(next,mix);
    const beat=Math.floor(elapsed/3);
    if (beat===step) return;
    step=beat;
    if (beat%4===2) select(next);
    const active=time<6?deck:next;
    const row=rows[active][(beat+2)%4];
    const pad=pads[4*row+active];
    pad.press();
    release=pad.release;
    releaseAt=elapsed+.95;
    // Pin the outgoing fader exactly to zero when changing pairs.
    if (beat%4===0) fader((deck+3)%4,0);
  };
}
