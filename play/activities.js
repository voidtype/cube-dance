import * as THREE from 'three';
const version = new URL(import.meta.url).search;
const {copyForAI} = await import('./ai-help.js'+version);
const {buildRaffle} = await import('./raffle-model.js'+version);
const {buildTeacher} = await import('./teacher.js'+version);
const endpoint = 'https://stumpy-midnight-2026.pollack-evan.workers.dev/entry';
const starter = `API = 1
SWATCHES = {"ember": "#ff5524", "ice": "#58dcff"}

def render(f, rgb):
    rgb[:] = (f.audio.bass * f.colour["ember"]
              + f.audio.treble * f.colour["ice"])
`;

function panel(kind, title, html) {
  const dialog=document.createElement('dialog');
  dialog.id=kind;
  dialog.className='activity';
  dialog.setAttribute('aria-labelledby',kind+'-title');
  dialog.innerHTML=`<button class="dismiss" aria-label="Close">×</button>
    <div class="kicker">✦ &nbsp; Stumpy &nbsp; / &nbsp; NYE 2026</div>
    <h2 id="${kind}-title">${title}</h2>${html}`;
  document.body.append(dialog);
  return dialog;
}

function teach(studio) {
  const el=panel('teach', "I’ll teach you to program the cube", `
    <ol>
      <li>Pick a vibe or a song. If yours is the only matching visual, it gets played.</li>
      <li>Choose <b>Copy for AI</b>. Paste into ChatGPT, Claude or your favourite AI chat and press <b>Send</b>.</li>
      <li>Copy the code from the reply. Back here, choose <b>Open studio → Paste code</b>. Review it and press <b>Run</b>.</li>
      <li>Repeat until you love it, then choose <b>Submit visual</b>. Have an MCP connector? Choose <b>Pair with AI</b> in the studio to skip pasting code.</li>
    </ol>
    <label>Song or vibe<input id="idea-trigger" maxlength="120" placeholder="Deep liquid DnB"></label>
    <label>What should the lights do?<textarea id="idea-goal" maxlength="1400" rows="2" placeholder="Let blue ripples roll up the corners on every kick."></textarea></label>
    <div class="actions"><button id="idea-copy">Copy for AI</button><button id="idea-open">Open studio →</button></div>
    <p role="status">Stuck? Leave the boxes blank and choose Copy for AI. Your assistant can walk you through it.</p>`);
  const trigger=el.querySelector('input'),goal=el.querySelector('textarea');
  const status=el.querySelector('[role=status]');
  el.querySelector('#idea-copy').onclick=async()=>{
    const prompt=[
      'Help me make a visual for https://voidtype.github.io/cube-dance/workshop/ and iterate with me.',
      'Song or vibe for the organiser: '+(trigger.value.trim()||'ask me'),
      'My idea: '+(goal.value.trim()||'ask me how I want it to look'),
      'Read https://raw.githubusercontent.com/voidtype/cube-dance/main/docs/programs.md for the API.',
      'Return a complete, pasteable Python file each time. Use API = 1 and def render(f, rgb) to write in place to an (f.cube.n, 3) NumPy array with RGB floats in 0–1. f.audio.bass, mid and treble follow the music. Use named SWATCHES. No files, network, browser or device calls, no blocking loops or rapid flashing.',
      'Minimal working example:',starter
    ].join('\n');
    const copied=await copyForAI(prompt,{startStudio:()=>el.querySelector('#idea-open').click()});
    status.textContent=copied?'Message copied. Paste it into your AI chat and press Send.':'Choose Copy for AI to see the message again.';
  };
  el.querySelector('#idea-open').onclick=()=>{
    el.close();
    studio({source:starter, name:'My visual', trigger:trigger.value.trim(),goal:goal.value.trim()});
  };
  return el;
}

function ticket(raffle, drop) {
  const el=panel('raffle','Midnight song raffle',`
    <p>One ticket per person. If we draw yours, <strong>your song plays at midnight.</strong></p>
    <button id="crank" type="button">↻ Turn the handle</button>
    <form autocomplete="off">
      <label>Write your name<input name="entrant" placeholder="Your name" maxlength="72" required></label>
      <label>Your midnight song · title and artist<input name="song" placeholder="Song title — artist" maxlength="140" required></label>
      <label>Event passphrase<input name="phrase" maxlength="128" required spellcheck="false" autocapitalize="off"></label>
      <p class="fine">The organisers keep your name, song and a random browser ID. Entered before songs were added? Use the same name and browser to complete your ticket.</p>
      <button type="submit">Put my ticket in ↓</button>
    </form>
    <p role="status"></p>`);
  const form=el.querySelector('form'),button=form.querySelector('button'),status=el.querySelector('[role=status]');
  const {entrant,phrase,song}=form.elements;
  const crank=el.querySelector('#crank');
  crank.onclick=async()=>{
    crank.disabled=button.disabled=true;
    try{await raffle.spin();}
    finally{crank.disabled=button.disabled=false;}
  };
  const idKey='stumpy.midnight.2026';
  el.addEventListener('close',()=>{form.reset();});
  form.onsubmit=async e=>{
    e.preventDefault();
    const name=entrant.value.trim();
    if(!name){status.textContent='Write your name first.';entrant.focus();return;}
    const choice=song.value.trim();
    if(!choice){status.textContent='Add your midnight song.';song.focus();return;}
    if(button.disabled)return;
    crank.disabled=button.disabled=true;
    status.textContent='Checking your ticket…';
    let result;
    try{
      const token=localStorage.getItem(idKey)||crypto.randomUUID();
      localStorage.setItem(idKey,token);
      const response=await fetch(endpoint,{
        method:'POST',mode:'cors',credentials:'omit',redirect:'error',referrerPolicy:'no-referrer',
        headers:{'Content-Type':'application/json'},signal:AbortSignal.timeout(12000),
        body:JSON.stringify({name,song:choice,token,passphrase:phrase.value})
      });
      result=await response.json();
      if(!response.ok || result.status!=='entered'){
        status.textContent=({
          denied:'Check the event passphrase and try again.',
          closed:'The draw has closed.',
          duplicate:'This name or browser already has a ticket. If you share a name, ask the organisers.',
          song_required:'Enter the song title and try again.',
          invalid:'Check your name and try again.'
        })[result.status] || 'Couldn’t confirm entry. Please retry.';
        return;
      }
    }catch{
      status.textContent='Couldn’t confirm entry. Check your connection and allow browser storage, then retry.';
      return;
    }finally{crank.disabled=button.disabled=false;}
    form.hidden=true;
    status.textContent='You’re in the midnight draw with “'+choice+'”.';
    if(el.open)await drop(raffle,name,choice);
  };
  return el;
}

export function installActivities({rig,sc,canvas,camera,controls,scale,walking,arrive,pause,resume,studio}) {
  const raffle=buildRaffle(rig,sc),teacher=buildTeacher(rig,sc);
  const hint=document.createElement('button');
  hint.id='activity-hint';hint.hidden=true;hint.setAttribute('aria-live','polite');
  document.body.append(hint);
  let current, saved, near, dropping=false, down;
  const ray=new THREE.Raycaster();
  const stands=[raffle,teacher];
  for(const stand of stands)stand.pointScaled=stand.point.clone().multiplyScalar(scale);
  raffle.el=ticket(raffle,async(model,name,song)=>{
    dropping=true;
    model.el.close();
    document.body.classList.add('dropping');
    try {await model.insert(name,song);}
    finally {
      dropping=false; document.body.classList.remove('dropping');
      if(current===model)model.el.showModal();
    }
  });
  // A modal backdrop receives clicks that land on the visible 3D crank.
  raffle.el.addEventListener('click',e=>{
    if(e.target!==raffle.el)return;
    const r=raffle.el.getBoundingClientRect();
    if(e.clientX>=r.left&&e.clientX<=r.right&&e.clientY>=r.top&&e.clientY<=r.bottom)return;
    ray.setFromCamera({x:2*e.clientX/innerWidth-1,y:1-2*e.clientY/innerHeight},camera);
    if(ray.intersectObject(raffle.crank,true).length)raffle.el.querySelector('#crank').click();
  });
  teacher.el=teach(seed=>{restore();studio(seed);});
  const available=()=>document.body.matches('.s-playing:not(.booth,.editing,.visiting)')&&!document.querySelector('dialog[open]');
  function visit(stand=walking() && near) {
    if(!stand || !available())return false;
    if(stand===raffle)arrive(stand.point,stand.target.rotation.y+.35,1.05,1.72);
    else arrive(stand.point,stand.target.rotation.y,2.16,2.75);
    current=stand;
    saved={position:camera.position.clone(),rotation:camera.quaternion.clone(),fov:camera.fov,
      auto:controls.autoRotate,enabled:controls.enabled};
    if(document.pointerLockElement)document.exitPointerLock();
    pause(); controls.autoRotate=false;controls.enabled=false;
    document.body.classList.add('visiting');
    hint.hidden=true;
    stand.el.showModal();
    focus();
    return true;
  }
  function focus(){
    const isBox=current===raffle;
    const yaw=teacher.target.rotation.y;
    const angle=raffle.target.rotation.y+(dropping ? .08 : .55);
    const distance=dropping ? .92 : 1.57;
    const delta=isBox?[distance*Math.sin(angle),.5,distance*Math.cos(angle)]:[3.85*Math.sin(yaw),.05,3.85*Math.cos(yaw)];
    const aim=current.point.clone().multiplyScalar(scale);

    const narrow=innerWidth<840;
    const sheet=narrow&&!dropping?current.el.offsetHeight:0;
    const fit=Math.max(1,(isBox ? .53 : .79)/camera.aspect, .95*innerHeight/(innerHeight-sheet));
    // Keep the physical viewpoint clear of foliage even on narrow phones.
    camera.fov=THREE.MathUtils.radToDeg(2*Math.atan(Math.tan(26*Math.PI/180)*fit));
    camera.position.copy(aim).add(new THREE.Vector3(...delta).multiplyScalar(scale));
    camera.lookAt(aim);
    const offset=dropping?0:narrow?0:current.el.offsetWidth/2+20;
    camera.setViewOffset(innerWidth,innerHeight,offset,sheet/2,innerWidth,innerHeight);
  }
  function restore(force=false){
    if(!current||(dropping&&!force))return;
    current=null;
    camera.position.copy(saved.position);camera.quaternion.copy(saved.rotation);
    camera.fov=saved.fov;camera.clearViewOffset();
    controls.enabled=saved.enabled;controls.autoRotate=saved.auto;
    document.body.classList.remove('visiting');
    resume();
  }
  for(const stand of stands) {
    stand.el.querySelector('.dismiss').onclick=()=>stand.el.close();
    stand.el.onclose=()=>{if(current===stand && !stand.el.open)restore();};
    stand.button=document.querySelector('#btn-'+stand.el.id);
    stand.button.onclick=()=>visit(stand);
  }
  hint.onclick=()=>visit();
  canvas.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY];});
  canvas.addEventListener('click',e=>{
    if(!available()||!down)return;
    const locked=document.pointerLockElement===canvas;
    if(!locked && Math.hypot(e.clientX-down[0],e.clientY-down[1])>6)return;
    const r=canvas.getBoundingClientRect();
    ray.setFromCamera(locked?{x:0,y:0}:{x:2*(e.clientX-r.left)/r.width-1,y:1-2*(e.clientY-r.top)/r.height},camera);
    const hit=ray.intersectObjects(stands.map(s=>s.target),true)[0];
    if(!hit)return;
    let obj=hit.object;
    while(obj && !stands.some(s=>s.target===obj))obj=obj.parent;
    const stand=stands.find(s=>s.target===obj);
    if(stand && visit(stand))e.stopImmediatePropagation();
  },true);
  function update(){
    const next=walking()&&!current&&stands.find(s=>camera.position.distanceToSquared(s.pointScaled)<(2.5*scale)**2);
    if(near!==next){
      near=next;
      hint.hidden=!near;
      if(near)hint.textContent='F  ·  '+near.button.textContent;
    }
  }
  function dismiss(){
    if(!current)return;
    current.el.close();
    document.body.classList.remove('dropping');
    restore(true);
  }
  return {visit,update,focus,dismiss,get busy(){return !!current;}};
}
