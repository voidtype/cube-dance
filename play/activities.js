import * as THREE from 'three';
const version = new URL(import.meta.url).search;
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
      <li>Copy the prompt into your favourite AI chat. It includes your idea and the Cube Dance link.</li>
      <li>Paste the Python into the studio and hit <b>Run</b>. Tell your AI what to change, then try again.</li>
    </ol>
    <label>Song or vibe<input id="idea-trigger" maxlength="120" placeholder="Deep liquid DnB"></label>
    <label>What should the lights do?<textarea id="idea-goal" maxlength="1400" rows="2" placeholder="Let blue ripples roll up the corners on every kick."></textarea></label>
    <div class="actions"><button id="idea-copy">Copy AI prompt</button><button id="idea-open">Open studio →</button></div>
    <p role="status">You can also start with a two-colour example. Download your final .py to share with the organisers.</p>
    <textarea aria-label="Prompt to copy" hidden readonly rows="5"></textarea>`);
  const trigger=el.querySelector('input'),goal=el.querySelector('textarea'),manual=el.querySelector('[readonly]');
  const status=el.querySelector('[role=status]');
  el.querySelector('#idea-copy').onclick=async()=>{
    const prompt=[
      'Help me make a visual for https://voidtype.github.io/cube-dance/play/ and iterate with me.',
      'Song or vibe for the organiser: '+(trigger.value.trim()||'ask me'),
      'My idea: '+(goal.value.trim()||'ask me how I want it to look'),
      'Read https://raw.githubusercontent.com/voidtype/cube-dance/main/docs/programs.md for the API.',
      'Return a complete, pasteable Python file each time. Use API = 1 and def render(f, rgb) to write in place to an (f.cube.n, 3) NumPy array with RGB floats in 0–1. f.audio.bass, mid and treble follow the music. Use named SWATCHES. No files, network, browser or device calls, no blocking loops or rapid flashing.',
      'Minimal working example:',starter
    ].join('\n');
    try {
      await navigator.clipboard.writeText(prompt);
      manual.hidden=true;
      status.textContent='Prompt copied. Paste into your AI, then bring the Python back here.';
    } catch {
      manual.value=prompt; manual.hidden=false; manual.select();
      status.textContent='Copy the selected prompt and paste it into your AI.';
    }
  };
  el.querySelector('#idea-open').onclick=()=>{
    el.close();
    studio({source:starter, name:'My visual', trigger:trigger.value.trim(),goal:goal.value.trim()});
  };
  return el;
}

function ticket(raffle, drop) {
  const el=panel('raffle','Midnight song raffle',`
    <p>One ticket per person. If we draw your name, <strong>you choose the song that plays at midnight.</strong></p>
    <form autocomplete="off">
      <label>Write your name<input name="entrant" placeholder="Your name" maxlength="72" required></label>
      <label>Event passphrase<input name="phrase" maxlength="128" required spellcheck="false" autocapitalize="off"></label>
      <p class="fine">The organisers keep your name and a random browser ID for the draw. Use a name they’ll recognise.</p>
      <button type="submit">Put my ticket in ↓</button>
    </form>
    <p role="status"></p>`);
  const form=el.querySelector('form'),button=form.querySelector('button'),status=el.querySelector('[role=status]');
  const {entrant,phrase}=form.elements;
  const idKey='stumpy.midnight.2026';
  el.addEventListener('close',()=>{form.reset();});
  form.onsubmit=async e=>{
    e.preventDefault();
    const name=entrant.value.trim();
    if(!name){status.textContent='Write your name first.';entrant.focus();return;}
    if(button.disabled)return;
    button.disabled=true;
    status.textContent='Checking your ticket…';
    let result;
    try{
      const token=localStorage.getItem(idKey)||crypto.randomUUID();
      localStorage.setItem(idKey,token);
      const response=await fetch(endpoint,{
        method:'POST',mode:'cors',credentials:'omit',redirect:'error',referrerPolicy:'no-referrer',
        headers:{'Content-Type':'application/json'},signal:AbortSignal.timeout(12000),
        body:JSON.stringify({name,token,passphrase:phrase.value})
      });
      result=await response.json();
      if(!response.ok || result.status!=='entered'){
        status.textContent=({
          denied:'Check the event passphrase and try again.',
          closed:'The draw has closed.',
          duplicate:'This name or browser already has a ticket. If you share a name, ask the organisers.',
          invalid:'Check your name and try again.'
        })[result.status] || 'Couldn’t confirm entry. Please retry.';
        return;
      }
    }catch{
      status.textContent='Couldn’t confirm entry. Check your connection and allow browser storage, then retry.';
      return;
    }finally{button.disabled=false;}
    form.hidden=true;
    status.textContent='You’re in the midnight draw. One ticket, one chance.';
    if(el.open)await drop(raffle,name);
  };
  return el;
}

export function installActivities({rig,sc,canvas,camera,controls,scale,walking,pause,resume,studio}) {
  const raffle=buildRaffle(rig,sc),teacher=buildTeacher(rig,sc);
  const hint=document.createElement('button');
  hint.id='activity-hint';hint.hidden=true;hint.setAttribute('aria-live','polite');
  document.body.append(hint);
  let current, saved, near, dropping=false, down;
  const ray=new THREE.Raycaster();
  const stands=[raffle,teacher];
  for(const stand of stands)stand.pointScaled=stand.point.clone().multiplyScalar(scale);
  raffle.el=ticket(raffle,async(model,name)=>{
    dropping=true;
    model.el.close();
    document.body.classList.add('dropping');
    try {await model.insert(name);}
    finally {
      dropping=false; document.body.classList.remove('dropping');
      model.el.showModal();
    }
  });
  teacher.el=teach(seed=>{restore();studio(seed);});
  const available=()=>document.body.matches('.s-playing:not(.booth,.editing,.visiting)')&&!document.querySelector('dialog[open]');
  function visit(stand=walking() && near) {
    if(!stand || !available())return false;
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
    const delta=dropping?[-.2,.38,.95]:isBox?[-.38,.35,1.62]:[1.44,.13,3.4];
    const aim=current.point.clone().multiplyScalar(scale);
    camera.fov=52;
    const narrow=innerWidth<840;
    const sheet=narrow&&!dropping?current.el.offsetHeight:0;
    const fit=Math.max(1,(isBox ? .53 : .79)/camera.aspect, .95*innerHeight/(innerHeight-sheet));
    camera.position.copy(aim).add(new THREE.Vector3(...delta).multiplyScalar(scale*fit));
    camera.lookAt(aim);
    const offset=dropping?0:narrow?0:current.el.offsetWidth/2+20;
    camera.setViewOffset(innerWidth,innerHeight,offset,sheet/2,innerWidth,innerHeight);
  }
  function restore(){
    if(!current||dropping)return;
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
  return {visit,update,focus,get busy(){return !!current;}};
}
