// Dimensions in rig metres. The audience faces -Z, so the ticket is read from +Z.
import * as THREE from 'three';

const tau=2*Math.PI;
const ink='#24162a', copper='#ed995c', cream='#ffdda0', mint='#8be6d5';

function artwork(w,h) {
  const canvas=document.createElement('canvas');
  canvas.width=w;
  canvas.height=h;
  const ctx=canvas.getContext('2d');
  ctx.textAlign='center';
  ctx.textBaseline='middle';
  const map=new THREE.CanvasTexture(canvas);
  map.anisotropy=4;
  return {ctx,map};
}

function marquee() {
  const {ctx:c,map}=artwork(1280,448);
  c.fillStyle='#291721';
  c.fillRect(0,0,1280,448);
  for (let i=0;i<275;i++) {
    c.fillStyle=i%2?'#ffb1700b':'#00000024';
    c.fillRect(i*119%1280,i*47%448,40+125*Math.sin(i),1+i%4);
  }
  for(const [pad,weight] of [[14,6],[28,2]]) {
    c.strokeStyle=copper;
    c.lineWidth=weight;
    c.strokeRect(pad,pad,1280-pad*2,448-pad*2);
  }
  c.save();
  c.translate(640,224);
  c.rotate(-.019);
  c.fillStyle='#783828';
  c.font='900 179px "Arial Black",Helvetica,sans-serif';
  c.fillText('MIDNIGHT',3,-65,967);
  c.fillStyle=cream;
  c.fillText('MIDNIGHT',0,-72,967);
  c.font='italic 900 137px Georgia,serif';
  c.fillStyle=mint;
  c.fillText('Song Raffle',0,82,920);
  c.restore();
  // Gold crescent and rays painted on the sides of the timber.
  for(const x of [95,1185]){
    for(let j=0;j<12;j++){
      const a=tau*j/12;
      c.beginPath();
      for(const r of [31,j%3===0?58:45])c.lineTo(x+Math.cos(a)*r,224+Math.sin(a)*r);
      c.lineWidth=4;
      c.stroke();
    }
    for(const [offset,col] of [[0,cream],[11,'#291721']]){
      c.fillStyle=col;
      c.beginPath();c.arc(x+offset,224-offset*.54,23,0,tau);c.fill();
    }
  }
  return map;
}

function ticketFace() {
  const {ctx:c,map}=artwork(576,320);
  c.fillStyle='#ffdaa0';c.fillRect(0,0,576,320);
  c.fillStyle=ink;c.fillRect(0,0,576,73);
  c.fillStyle=cream;c.font='bold 32px Georgia,serif';
  c.fillText('MIDNIGHT SONG RAFFLE',288,37);
  c.fillStyle='#9f422e';c.fillRect(27,253,522,3);
  c.font='bold 25px Arial,sans-serif';c.fillText('ONE VOTE',288,288);
  return {ctx:c,map};
}

export function buildRaffle(rig,sc) {
  const [px,pz,floor]=sc.raffle;
  const target=new THREE.Group();
  target.name='Midnight Song Raffle';
  target.position.set(px,floor,pz);
  target.rotation.y=sc.board?.yaw ?? -.89;
  rig.add(target);
  const point=target.position.clone().add(new THREE.Vector3(0,1.22,0));
  const basic=opt=>new THREE.MeshBasicMaterial(opt);
  function mesh(shape,mat,x,y,z){
    const obj=new THREE.Mesh(shape,mat);
    obj.position.set(x,y,z);
    target.add(obj);
    return obj;
  }

  // Batch the pedestal joinery, metalwork, marquee bulbs and loose paper.
  const block=new THREE.BoxGeometry(), lamp=new THREE.SphereGeometry(1,10,6);
  const parts=new Map();
  const matte=new THREE.MeshLambertMaterial();
  const lit=basic({});
  const unit=new THREE.Object3D();
  function part(col,x,y,z,w,h,d,ry=0,rx=0,rz=0,shape=block,mat=matte){
    if(!parts.has(mat))parts.set(mat,new Map());
    const bucket=parts.get(mat);
    if(!bucket.has(shape))bucket.set(shape,[]);
    unit.position.set(x,y,z);
    unit.rotation.set(rx,ry,rz,'YXZ');
    unit.scale.set(w,h,d);
    unit.updateMatrix();
    const tint=typeof col==='string'?new THREE.Color(col).convertLinearToSRGB():col;
    bucket.get(shape).push([unit.matrix.clone(),tint]);
  }
  const wood='#60392b', edge='#382332', brass='#c4844c';
  // Clearance behind the slot for the paper and the DJ's sightline.
  for(const s of [-1,1]){
    for(const z of [-.225,.225]){
      part(wood,s*.247,.37,z,.065,.94,.065);
      part(edge,s*.247,.04,z,.072,.08,.072);
      part(brass,s*.247,.762,z,.068,.052,.068);
    }
    part(wood,s*.247,.20,0,.042,.066,.43);
    part(wood,s*.278,1.285,-.258,.038,.87,.036);
    part(brass,s*.278,1.39,-.258,.042,.034,.039);
  }
  part(wood,0,.73,0,.55,.12,.04);
  part(wood,0,.20,0,.51,.065,.055);
  for(let i=-2;i<=2;i++)part(i%2?wood:'#75452f',0,.847,.124*i,.696,.052,.122);
  part(edge,0,.806,.27,.667,.054,.052);
  part(brass,0,.871,.308,.696,.01,.007);
  part(wood,0,1.595,-.255,.74,.267,.041);
  mesh(new THREE.PlaneGeometry(.73,.256),basic({map:marquee()}),0,1.595,-.233);
  for(const s of [-1,1]){
    for(let i=-3;i<=3;i++){
      part(new THREE.Color(1.56,.8,.27),.103*i,1.595+s*.136,-.225,.009,.009,.009,0,0,0,lamp,lit);
    }
  }
  const shadow=mesh(new THREE.CircleGeometry(.54,30),basic({
    color:0x000000,transparent:true,opacity:.46,depthWrite:false
  }),0,.005,0);
  shadow.rotation.set(-Math.PI/2-.12,.11,0,'YXZ');
  shadow.scale.y=.86;

  // The end plates lie in YZ. Only the axle, crank and drum turn.
  const axis=1.15, radius=.223, span=.49, flat=radius*Math.cos(Math.PI/6);
  const top=axis+flat, slotZ=.055;
  const drum=new THREE.Group(), crank=new THREE.Group();
  drum.position.y=axis;
  target.add(drum);
  drum.add(crank);
  function flush(parent){
    for(const [mat,shapes] of parts)for(const [shape,items] of shapes){
      const batch=new THREE.InstancedMesh(shape,mat,items.length);
      items.forEach(([matrix,color],i)=>{batch.setMatrixAt(i,matrix);batch.setColorAt(i,color);});
      parent.add(batch);
    }
    parts.clear();
  }
  const rod=new THREE.CylinderGeometry(1,1,1,24).rotateZ(Math.PI/2);
  const bronze='#ba7040',gold='#c2874a',steel='#9bafb4';
  for(const s of [-1,1]){
    // A-frame bearing supports stay fixed on the table.
    for(const dir of [-1,1]){
      part(brass,s*.272,1.006,dir*.061,.031,.298,.025,0,-dir*.402,0,block,lit);
      part(edge,s*.272,.89,dir*.12,.081,.028,.082);
    }
    part(edge,s*.274,axis,0,.055,.045,.045,0,0,0,rod,lit);
    part(gold,s*.303,axis,0,.008,.033,.033,0,0,0,rod,lit);
  }
  const badge=artwork(768,144);
  badge.ctx.fillStyle=ink;badge.ctx.fillRect(0,0,768,144);
  badge.ctx.fillStyle=cream;badge.ctx.font='900 68px Arial,sans-serif';
  badge.ctx.fillText('ONE VOTE EACH',384,73,716);
  mesh(new THREE.PlaneGeometry(.34,.064),basic({map:badge.map}),0,.835,.313);
  flush(target);

  const glass=basic({color:0x80e4fa,transparent:true,opacity:.105,depthWrite:false,side:THREE.DoubleSide});
  glass.forceSinglePass=true;
  const end=new THREE.CircleGeometry(radius,6,Math.PI/6);
  for(const s of [-1,1]){
    const plate=new THREE.Mesh(end,glass);
    plate.rotation.y=Math.PI/2;
    plate.position.x=s*span/2;
    drum.add(plate);
    part(bronze,s*.24,0,0,.016,.052,.052,0,0,0,rod,lit);
  }
  part(steel,0,0,0,.667,.012,.012,0,0,0,rod,lit);
  part(gold,-.337,0,0,.018,.022,.022,0,0,0,rod,lit);

  // A real opening through the upper rectangular pane, offset to clear the shaft.
  const pane=new THREE.Shape();
  const x=span/2, z=radius/2;
  pane.moveTo(-x,-z).lineTo(x,-z).lineTo(x,z).lineTo(-x,z).closePath();
  const slot=new THREE.Path();
  slot.moveTo(-.098,-slotZ-.01).lineTo(.098,-slotZ-.01)
    .lineTo(.098,-slotZ+.01).lineTo(-.098,-slotZ+.01).closePath();
  pane.holes.push(slot);
  const plain=new THREE.PlaneGeometry(span,radius);
  for(let i=0;i<6;i++){
    const a=i*tau/6, c=Math.cos(a),s=Math.sin(a);
    const panel=new THREE.Mesh(i===0?new THREE.ShapeGeometry(pane):plain,glass);
    panel.rotation.x=a-Math.PI/2;
    panel.position.set(0,flat*c,flat*s);
    drum.add(panel);
    const y=radius*Math.cos(a+Math.PI/6),vz=radius*Math.sin(a+Math.PI/6);
    part('#76aaa9',0,y,vz,span,.006,.006,0,a,0,block,lit);
    for(const side of [-1,1]){
      part(bronze,side*x,flat*c,flat*s,.015,.015,radius+.005,0,a,0,block,lit);
      part(mint,side*x,(flat+.008)*c,(flat+.008)*s,.003,.002,radius,0,a,0,block,lit);
      part(gold,side*x,y,vz,.022,.011,.011,0,0,0,rod,lit);
    }
  }
  for(const s of [-1,1]){
    part(bronze,0,flat+.002,slotZ+s*.018,.23,.006,.016,0,0,0,block,lit);
    part(ink,0,flat-.011,slotZ+s*.011,.196,.027,.004,0,0,0,block,lit);
    part(bronze,s*.107,flat+.002,slotZ,.016,.006,.022,0,0,0,block,lit);
  }
  flush(drum);
  // Offset handle with a turned red grip, on the end nearest the visitor.
  part(bronze,.337,.069,0,.02,.158,.026,0,0,0,block,lit);
  for(const y of [0,.14])part(gold,.343,y,0,.033,.021,.021,0,0,0,rod,lit);
  part('#bd3529',.41,.14,0,.114,.023,.023,0,0,0,rod,lit);
  for(const x of [.368,.452])part(gold,x,.14,0,.009,.026,.026,0,0,0,rod,lit);
  part('#c64f30',.467,.14,0,.022,.029,.029,0,0,0,lamp,lit);
  flush(crank);
  crank.rotation.x=.72;

  // Folded paper is loose inside the moving drum. Each slip lifts with a
  // facet, then falls back onto the pile under gravity at its own release time.
  let seed=71;
  const rand=()=>((seed=seed*16807%2147483647)/2147483647);
  const stock=new THREE.InstancedMesh(block,lit,88);
  target.add(stock);
  const slips=Array.from({length:44},(_,i)=>{
    const colour=new THREE.Color([cream,mint,'#ed9076','#ffd090','#c29aa3'][i%5]).convertLinearToSRGB().multiplyScalar(.66);
    stock.setColorAt(2*i,colour);stock.setColorAt(2*i+1,colour);
    return {x:(rand()-.5)*.36,depth:(rand()-.5)*.126,level:.17-.09*i/44,yaw:rand()*tau,delay:rand()*.37};
  });
  function shuffle(seconds){
    slips.forEach((slip,i)=>{
      const t=Math.max(0,seconds-slip.delay);
      const angle=Math.min(t*4.8,1.72);
      const fall=Math.max(0,t-1.72/4.8);
      const y=Math.max(-slip.level,-slip.level*Math.cos(angle)-4.9*fall*fall);
      const z=THREE.MathUtils.lerp(-slip.level*Math.sin(angle),slip.depth,
        Math.min(1,Math.max(0,1-t*8)+fall*5));
      for(const side of [-1,1]){
        unit.rotation.set(angle*(1-Math.min(1,fall*5)),slip.yaw,-side*.37,'XYZ');
        unit.position.set(slip.x,axis+y,z);
        unit.translateX(side*.023);
        unit.scale.set(.048,.002,.054);
        unit.updateMatrix();
        stock.setMatrixAt(2*i+(side===1?1:0),unit.matrix);
      }
    });
    stock.instanceMatrix.needsUpdate=true;
  }
  shuffle(0);
  function spin(){
    const start=performance.now();
    return new Promise(resolve=>{
      function step(now){
        const p=Math.min(1,(now-start)/1400);
        drum.rotation.x=tau*THREE.MathUtils.smootherstep(p,0,1);
        shuffle(p*1.4);
        if(p<1)requestAnimationFrame(step);
        else{drum.rotation.x=0;resolve();}
      }
      requestAnimationFrame(step);
    });
  }
  let running=null;
  function insert(name,song){
    if(running)return running;
    const {ctx,map}=ticketFace();
    ctx.font='bold italic 62px "Bradley Hand", "Segoe Print", cursive';
    ctx.fillStyle=ink;
    ctx.fillText(name,288,125,515);
    ctx.font='bold 41px Georgia,serif';
    ctx.fillText(song,288,204,530);
    const paper=mesh(new THREE.PlaneGeometry(.166,.092),basic({map,color:new THREE.Color(.68,.68,.68),side:THREE.DoubleSide}),0,top+.143,.138);
    const start=performance.now();
    running=new Promise(done=>{
      function tick(now){
        const t=Math.max(0,(now-start)/1000-.52);
        // Carry to slot, slide edge-first into the throat, then tumble onto the pile.
        if(t<.68){
          const f=THREE.MathUtils.smootherstep(t,0,.68);
          paper.position.set(-.046*(1-f),top+.145-.079*f,slotZ+.138*(1-f));
          paper.rotation.set(-.38*(1-f),-.12*(1-f),.09*(1-f));
        }else if(t<1.08){
          paper.position.set(0,top+.066-.14*THREE.MathUtils.smoothstep(t,.68,1.08),slotZ);
          paper.rotation.set(0,0,0);
        }else if(t<1.69){
          const f=THREE.MathUtils.smoothstep(t,1.08,1.49);
          const fall=t-1.08;
          paper.position.set(.026*f,Math.max(axis-.068,top-.074-3.65*fall*fall),slotZ+.032*f);
          paper.rotation.set(-1.48*f,.45*f,.19*Math.sin(Math.PI*f));
        }else{
          target.remove(paper);
          paper.geometry.dispose();paper.material.dispose();
          ctx.clearRect(0,0,576,320);map.dispose();
          running=null;
          done();return;
        }
        requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    });
    return running;
  }
  return {target,point,insert,spin,crank};
}
