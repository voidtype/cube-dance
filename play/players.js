// Coordinates are millimetres from the performer's side of the desk.
// Python supplies the metalwork and control centres. Only the active
// controls and printed graphic layers need separate WebGL objects.
import * as THREE from 'three';

const padInk=['#ff545e','#55f7ff','#beef18','#c893ff','#4cf13b','#ffad17','#278cff','#ffeb42'];
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
const white='#ced1d9', blue='#36a9ed', amber='#ffac25';
const clock=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t%60)).padStart(2,'0');

function surface(parent,u,z,h,w,d,scale=3,tilt=0){
  const canvas=document.createElement('canvas');
  canvas.width=Math.round(w*scale); canvas.height=Math.round(d*scale);
  const ctx=canvas.getContext('2d');
  ctx.scale(scale,scale);
  ctx.translate(w/2,d/2);
  ctx.textAlign='center'; ctx.textBaseline='middle';
  const map=new THREE.CanvasTexture(canvas);
  map.anisotropy=4;
  const mesh=new THREE.Mesh(new THREE.PlaneGeometry(w,d),
    new THREE.MeshBasicMaterial({map,transparent:true,depthWrite:false}));
  mesh.rotation.set(-Math.PI/2-tilt,0,Math.PI);
  mesh.position.set(-u,h,z);
  parent.add(mesh);
  function text(s,x,y,size=4,ink=white,weight='bold'){
    ctx.font=weight+' '+size+'px Arial,sans-serif';
    ctx.fillStyle=ink;
    ctx.fillText(s,x,-y);
  }
  const rect=(x,y,width,height,ink)=>{
    ctx.fillStyle=ink;
    ctx.fillRect(x-width/2,-y-height/2,width,height);
  };
  const circle=(x,y,r,ink)=>{
    ctx.fillStyle=ink;
    ctx.beginPath();ctx.arc(x,-y,r,0,2*Math.PI);ctx.fill();
  };
  return {ctx,map,mesh,text,rect,circle};
}

function slider(parent,u,z,w=22,d=12){
  const handle=new THREE.Group();
  parent.add(handle);
  handle.position.set(-u,87,z);
  for(const [y,width,depth,tone] of [[0,w,d,.038],[4,w-1,d-1,.14],[5,w> d?w-1:1.5,w>d?1.5:d-1,.8]]){
    const bar=new THREE.Mesh(new THREE.BoxGeometry(width,y?1:8,depth),
      new THREE.MeshBasicMaterial({color:new THREE.Color(tone,tone,tone*1.06)}));
    bar.position.y=y; handle.add(bar);
  }
  return handle;
}

function deckPrint(group,g,deck){
  const {text,rect,ctx,circle}=surface(group,0,0,84.4,329,453);
  // Brushed metal caps and engraved labels.
  for(const z of [g.play,g.cue]){
    const sheen=ctx.createConicGradient(.3,g.transport,-z);
    ['#29292b','#aaaeb5','#242528','#72767a','#212226','#949394','#29292b']
      .forEach((c,i)=>sheen.addColorStop(i/6,c));
    circle(g.transport,z,13.8,sheen);
    text(z===g.play?'▶ Ⅱ':'CUE',g.transport,z,5,'#fff');
  }
  text('PLAY / PAUSE',-137,-176,3.7);
  text('Pioneer DJ',0,-205,13,white,'italic 900');
  text('CDJ-3000',136,-214,6.5);
  text('MULTI PLAYER',93,-214,3.4);
  text('HOT CUE',0,69);
  rect(-65,69,96,.55,white);rect(65,69,96,.55,white);
  g.hotX.forEach((u,j)=>{
    text('ABCDEFGH'[j],u-6,60,4,padInk[j]);
    rect(u,54,16,1.8,padInk[j]);
  });
  for(const [s,u,z,c] of [
    ['IN / CUE',-147,46],['OUT',-122,46],['RELOOP / EXIT',-91,46],['4',-147,7,amber],
    ['8',-122,7,amber],['BEAT LOOP',-93,7],['◀',-147,-17],['▶',-122,-17],
    ['DIRECTION',-137,-36],['FWD',-128,-51],['TRACK SEARCH',-137,-76],['SEARCH',-137,-103],
    ['USB',-146,163],['SD',-139,126],['SLIP',-149,89],['VINYL',129,34,blue],
    ['JOG ADJUST',91,17],['TEMPO',137,-206],['−',120,-96],['+',120,-195],
    ['RESET',106,-156],['SYNC',121,10],['MASTER',145,10,amber],['KEY SYNC',137,-12,blue],
    ['CUE / LOOP',54,46],['MEMORY',103,46],['TOUCH / BRAKE',137,71],['BACK',121,170],
    ['TAG',145,170],['FILTER',121,112],['SHORT',145,112],['MASTER TEMPO',137,-58],
  ])text(s,u,z,3.25,c);
  for(const z of [-88,-115]){
    text('◀◀',-147,z,4,amber);text('▶▶',-127,z,4,amber);
  }
  const top=surface(group,0,g.screenZ+69*Math.cos(g.tilt),g.screenH+69*Math.sin(g.tilt)+1.3,228,14,4,g.tilt);
  ['SOURCE','BROWSE','TAG LIST','PLAYLIST','SEARCH','MENU'].forEach((s,i)=>
    top.text(s,(i-2.5)*36,0,3.7,i===0||i===5?white:blue));
  const jog=surface(group,0,g.jogZ,106,170,170,4);
  const metal=jog.ctx.createConicGradient(0,0,0);
  ['#18181c','#303036','#0e0e12','#16171b','#36363c','#111115','#18181c'].forEach((c,i)=>metal.addColorStop(i/6,c));
  jog.circle(0,0,84,metal);
  jog.ctx.strokeStyle='#05060888';jog.ctx.lineWidth=.33;
  for(let r=35;r<84;r+=1.6){
    jog.ctx.beginPath();jog.ctx.arc(0,0,r,0,Math.PI*2);jog.ctx.stroke();
  }
  jog.circle(0,0,35,'#08090e');
  jog.rect(0,0,64,19,'#197eb9');
  jog.circle(0,0,26,'#07080c');
  jog.circle(0,0,24,'#e2e2e3');
  jog.circle(0,0,20,deck.colour);
  jog.circle(0,0,17,'#08121a');
  jog.text('VINYL',0,29,4,blue);
  jog.text(deck.id,0,0,16,deck.colour);
  jog.text('BEAT SYNC',0,-29,3.2);
}

// Main waveform and full-track overview both come from the same decoded track.
function player(desk,g,deck,i){
  const group=new THREE.Group();group.position.x=-g.centres[i];desk.add(group);
  deckPrint(group,g,deck);
  const screen=surface(group,0,g.screenZ,g.screenH+1.25,199,111,2.5,g.tilt);
  const {text,rect,map}=screen;
  const tempo=slider(group,g.pitch,g.pitchZ,19,17);
  const mark=surface(group,0,g.jogZ,107,52,52,3);
  mark.rect(0,22,3,5,'#050609');
  mark.mesh.renderOrder=2;
  const lights=surface(group,0,g.hotZ,85,235,14,2);
  let last='',slots='',previous;
  return ()=>{
    const t=deck.position(), pitch=(deck.rate-1)*100;
    tempo.position.z=g.pitchZ-pitch*50/12;
    mark.mesh.rotation.z=Math.PI-t*2*Math.PI/1.8;
    const cues=deck.cues.join(',');
    if(slots!==cues){
      lights.ctx.clearRect(-118,-7,236,14);
      deck.cues.forEach((v,j)=>{if(v!=null)lights.rect(g.hotX[j],-2,18,4,padInk[j]);});
      lights.map.needsUpdate=true;slots=cues;
    }
    const key=[Math.floor(t*25),pitch,deck.playing,deck.scratching,cues].join(':');
    if(key===last && previous===deck.peaks)return;
    last=key;previous=deck.peaks;
    rect(0,0,200,112,'#03050a');
    rect(0,47,200,17,'#171c23');
    rect(-91,47,15,17,deck.colour);
    text(deck.id,-91,47,9,'#0a1016');
    text(deck.title?deck.title.slice(0,28):'BROWSE  /  LOAD',-17,47,6.4,'#f0f1f2');
    text(deck.scratching?'VINYL':deck.playing?'PLAY':'CUE',75,47,6,deck.playing?blue:amber);
    if(deck.detail){
      for(let j=0;j<398;j++){
        const n=Math.floor(t*100)+j-110;
        const v=deck.detail[n]||0;
        const x=j/2-99;
        rect(x,11,.56,38*v,j<110?'#dba051':'#1554bd');
        rect(x,11,.56,20*v*v,j<110?'#fff2da':'#ffa634');
        if(n%100===0)rect(x,34,.45,4,white);
      }
      rect(-44,12,.7,46,white);
      const fraction=t/deck.duration;
      deck.peaks.forEach((v,j)=>rect((j-160)*.54,-44,.6,12*v,j<fraction*320?'#b88e53':'#2976c7'));
      rect((fraction-.5)*173,-44,1,18,white);
      deck.cues.forEach((v,j)=>{if(v!=null)text('ABCDEFGH'[j],(v/deck.duration-.5)*173,-35,5,padInk[j]);});
    }
    text('PLAYER',-84,-18,3.7); text(i+1,-84,-26,8);
    text(clock(t)+'.'+String(Math.floor((t%1)*100)).padStart(2,'0'),-27,-23,12,'#fff','500');
    text('TEMPO',39,-17);text((pitch>0?'+':'')+pitch.toFixed(1)+'%',39,-26,7);
    text('TOTAL',80,-17,4,amber);text(clock(deck.duration),80,-26,8,amber);
    map.needsUpdate=true;
  };
}

function djm(desk,g,mixer){
  const {text,rect}=surface(desk,0,0,83.6,407,458,3);
  text('Pioneer DJ',-14,201,10,white,'italic 900');
  text('DJM-A9',168,-215,6);
  text('USB',-155,198,5);
  text('SOUND COLOR FX',-129,38,3.8);
  text('MIC',-177,144);text('MIC FX',-177,18);
  text('HEADPHONES A',-129,-92);text('HEADPHONES B',96,-80);
  text('BOOTH LEVEL',96,-5);text('MASTER',96,182,5);
  text('BEAT FX',159,121,5);
  text('LEVEL / DEPTH',159,-144,4);
  text('ON / OFF',159,-178,4);
  text('X-PAD',159,49,3.7);text('FX FREQUENCY',159,-15,3.6);
  text('CH SELECT',159,-89);text('TAP',159,0,4);
  text('BEAT',159,104,5,amber);text('FX',159,94,4);
  text('CROSSFADER ASSIGN',g.crossX,-180,3.7);
  ['SPACE','DUB','CRUSH','SWEEP','NOISE','FILTER'].forEach((name,j)=>
    text(name,j%2?-119:-139,2-20*Math.floor(j/2),2.65,'#090b12'));
  for(const u of [...g.channels,96]){
    // Printed scale markings sit below the taller knob caps.
    const rows=u===96?[163,-21]:[131,...g.eqZ,-8];
    for(const z of rows){
      const r=z===-8?13:10;
      for(let n=-5;n<=5;n++){
        const a=.44*n;
        rect(u+r*Math.sin(a),z+r*Math.cos(a),.95,n===0?2:.95,'#b7b9be');
      }
    }
  }
  text('A',-53,-202,5);text('B',22,-202,5);
  for(let j=0;j<=10;j++)rect(g.crossX-23+j*4.6,-202,.45,23,'#7d7e82');
  g.channels.forEach((u,i)=>{
    text(i+1,u-12,145,10);
    text('TRIM',u,145,3.6);
    text('LINE   PHONO',u,175,3.5);
    g.eqZ.forEach((z,j)=>text(['HI','MID','LOW'][j],u,z+14,3.4));
    text('COLOR',u,10,3.5);
    text('CUE',u-8,-46,4,'#1b1312');
    text('BEAT FX',u+10,-60,3);
    text('A   THRU   B',u,-154,3.2);
    if(i===1||i===2)text(i===1?'A':'B',u,-78,5.5,mixer.decks[i-1].colour);
  });
  const levels=surface(desk,0,89,81.4,228,101,1.5);
  const cross=slider(desk,g.crossX,g.crossZ,10,23);
  const faders=mixer.decks.map((_,i)=>slider(desk,g.channels[i+1],g.channelZ));
  const eq=mixer.decks.map((_,i)=>g.eqZ.map(z=>{
    const indicator=surface(desk,g.channels[i+1],z,101.4,16,16,3);
    indicator.rect(0,4,1.75,7,'#fff');
    return indicator.mesh;
  }));
  const peaks=g.meters.map(()=>0);
  let last='';
  return ()=>{
    cross.position.x=-g.crossX-(mixer.blend-.5)*46;
    mixer.decks.forEach((deck,i)=>{
      faders[i].position.z=g.channelZ+(deck.volume-.5)*46;
      eq[i].forEach((dial,j)=>{const db=deck.eq[j];dial.rotation.z=Math.PI-2.3*db/(db<0?30:6);});
    });
    const values=[0,mixer.decks[0].meter(),mixer.decks[1].meter(),0,...mixer.meters.map(read=>read())];
    values.forEach((v,i)=>peaks[i]=Math.max(peaks[i]-.9,clamp(18+6*Math.log10(Math.max(.0001,v)),0,20)));
    const key=peaks.map(Math.round).join();
    if(key===last)return;
    last=key; levels.ctx.clearRect(-114,-51,228,102);
    peaks.forEach((v,i)=>{
      for(let j=0;j<Math.round(v);j++)levels.rect(g.meters[i],-47+5*j,2.9,3.9,j<13?'#42de4a':j<18?'#ffb512':'#f53821');
    });
    levels.map.needsUpdate=true;
  };
}

export function mountDesk(desk,g,mixer){
  const updatePlayers=mixer.decks.map((d,i)=>player(desk,g,d,i));
  const updateMixer=djm(desk,g,mixer);
  // Keep the file buttons just above the CDJ screens as the camera moves.
  const loaders=mixer.decks.map((deck,index)=>{
    const button=document.createElement('button');
    button.className='song-loader';
    button.hidden=true;
    button.textContent='＋ Load song · '+deck.id;
    button.setAttribute('aria-describedby','song-tip-'+index);
    button.onclick=()=>deck.browse();
    const tip=document.createElement('span');
    tip.id='song-tip-'+index;
    tip.role='tooltip';
    tip.textContent='Choose an audio file, then press the green Play button. Fade toward '+deck.id+' to hear it.';
    button.append(tip);
    document.body.append(button);
    const point=new THREE.Vector3();
    return (camera,view)=>{
      if(view!==0 && view!==1+index*2){button.hidden=true;return;}
      point.set(-g.centres[index],g.screenH+80*Math.sin(g.tilt),g.screenZ+80*Math.cos(g.tilt))
        .applyMatrix4(desk.matrixWorld).project(camera);
      const left=Math.round((point.x+1)*innerWidth/2), top=Math.round((1-point.y)*innerHeight/2);
      button.hidden=point.z>1||point.z< -1||left<45||left>innerWidth-45||top<34||top>innerHeight-56;
      if(button.hidden)return;
      const position='translate('+left+'px, '+top+'px) translate(-50%, -100%)';
      if(button.style.transform!==position){
        button.style.transform=position;
        tip.style.bottom=top<135?'auto':'';
        tip.style.top=top<135?'calc(100% + 8px)':'';
        tip.style.marginLeft=(clamp(left,110,innerWidth-110)-left)+'px';
      }
    };
  });
  const ray=new THREE.Raycaster(), worldToDesk=new THREE.Matrix4();
  const pointers=new Map();
  let next=0;
  // Intersect the actual surface being grabbed. A single plane makes the
  // sloped screens and raised jogs miss the pointer at oblique angles.
  function aim(e,camera){
    ray.setFromCamera({x:e.clientX/innerWidth*2-1,y:1-e.clientY/innerHeight*2},camera);
    ray.ray.applyMatrix4(worldToDesk.copy(desk.matrixWorld).invert());
  }
  function hit(h,slope=0){
    const {origin:o,direction:d}=ray.ray;
    const k=(h-o.y+slope*(o.z-g.screenZ))/(d.y-slope*d.z);
    return k>=0 && Number.isFinite(k)?{u:-(o.x+k*d.x),z:o.z+k*d.z}:null;
  }
  function press(e,camera){
    if(e.button!==0)return false;
    aim(e,camera);
    const p=hit(82);
    if(!p)return false;
    function bind(h,move,end,initial=true,slope=0){
      pointers.set(e.pointerId,{h,slope,move,end});
      if(initial)move(hit(h,slope),e.timeStamp);
      return true;
    }
    const f=hit(91);
    if(f && Math.abs(f.u-g.crossX)<40 && Math.abs(f.z-g.crossZ)<20)
      return bind(91,q=>mixer.fade(.5+(q.u-g.crossX)/46));
    for(let i=0;i<2;i++){
      const deck=mixer.decks[i],channel=g.channels[i+1];
      if(f && Math.abs(f.u-channel)<18 && Math.abs(f.z-g.channelZ)<36)
        return bind(91,q=>deck.setLevel(.5+(q.z-g.channelZ)/46));
      const kn=hit(101);
      if(kn && Math.abs(kn.u-channel)<15){
        const band=g.eqZ.findIndex(z=>Math.abs(kn.z-z)<14);
        if(band!==-1){
          const v=deck.eq[band], start=v/(v<0?30:6);
          if(e.shiftKey){deck.setEQ(band,0);return true;}
          return bind(101,q=>{
            const n=start+(q.z-kn.z)/48;
            deck.setEQ(band,n*(n<0?30:6));
          });
        }
      }
    }
    const index=p.u<0?0:1, centre=g.centres[index], deck=mixer.decks[index];
    const dx=p.u-centre;
    if(Math.abs(dx-g.transport)<23){
      if(Math.abs(p.z-g.cue)<21){deck.cue();return true;}
      if(Math.abs(p.z-g.play)<22){deck.play();return true;}
    }
    if(Math.abs(p.z-g.hotZ)<12){
      const slot=g.hotX.findIndex(u=>Math.abs(dx-u)<14);
      if(slot>=0){deck.hot(slot,e.shiftKey);return true;}
    }
    if(Math.abs(dx-106)<10 && Math.abs(p.z+145)<11){deck.setTempo(0);return true;}
    if(f && Math.abs(f.u-centre-g.pitch)<18 && Math.abs(f.z-g.pitchZ)<61)
      return bind(91,q=>deck.setTempo((g.pitchZ-q.z)*.24));
    const slope=Math.tan(g.tilt), screen=hit(g.screenH+1.25,slope);
    if(screen){
      const u=screen.u-centre, z=(screen.z-g.screenZ)/Math.cos(g.tilt);
      if((z>58 && z<82 && u>-112 && u<-33) || (Math.abs(u-130)<22 && Math.abs(z)<23)){
        deck.browse();return true;
      }
      if(Math.abs(u)<100 && Math.abs(z)<56){
        if(!deck.ready()){deck.browse();return true;}
        const overview=z<-30, time=deck.position();
        // On the zoom trace 0.5 mm = 10 ms and the playhead sits at -44 mm.
        return bind(g.screenH+1.25,q=>deck.seek(overview?.5+(q.u-centre)/173:
          (time+(q.u-centre+44)*.02)/deck.duration),null,true,slope);
      }
    }
    const jog=hit(g.wheel);
    if(!jog || Math.hypot(jog.u-centre,jog.z-g.jogZ)>105)return false;
    if(!deck.grab(e.pointerId,e.timeStamp))return true;
    let x=jog.u-centre,y=jog.z-g.jogZ,travel=0,radial=null;
    return bind(g.wheel,(q,stamp)=>{
      const u=q.u-centre,v=q.z-g.jogZ,cross=y*u-x*v,radius=Math.hypot(x,y);
      if(radial===null){
        const distance=Math.hypot(u-x,v-y);
        if(distance<3)return;
        radial=radius>45 && Math.abs(cross)>.55*radius*distance;
      }
      const seconds=radial?Math.atan2(cross,Math.max(x*u+y*v,1500))*1.8/(2*Math.PI):(u-x)*.00115;
      travel+=Math.abs(seconds);
      deck.scrub(e.pointerId,seconds,stamp);
      x=u;y=v;
    },type=>deck.lift(e.pointerId,type==='pointerup' && travel<.012 && performance.now()-e.timeStamp<260),false);
  }
  function release(id,type){
    pointers.get(id)?.end?.(type);
    pointers.delete(id);
  }
  function cancel(){for(const id of pointers.keys())release(id,'cancel');}
  addEventListener('blur',cancel);
  return {
    press,release,cancel,
    update(now,active,camera,view){
      if(now<next)return;
      next=now+(active?33:180);
      updatePlayers.forEach(draw=>draw());updateMixer();
      if(active)for(const place of loaders)place(camera,view);
    },
    move(e,camera){
      const action=pointers.get(e.pointerId);
      if(!action)return false;
      const samples=e.getCoalescedEvents?.();
      for(const point of samples?.length?samples:[e]){
        aim(point,camera);
        const q=hit(action.h,action.slope);
        if(q)action.move(q,point.timeStamp);
      }
      return true;
    }
  };
}
