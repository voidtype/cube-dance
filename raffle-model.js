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
  const sub=sc.boxes.find(b=>b.model==='KS118' && b.kind==='speaker');
  const floor=sub?sub.center[1]-sub.size[1]/2:-1.35;
  const target=new THREE.Group();
  target.name='Midnight Song Raffle';
  target.position.set(2.02,floor,1.78);
  target.rotation.y=-.23;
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
      part(wood,s*.247,.42,z,.065,.84,.065);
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
  shadow.rotation.x=-Math.PI/2;
  shadow.scale.y=.86;

  const radius=.305, bottom=.903, top=1.309;
  const hex=new THREE.CylinderGeometry(radius,radius,top-bottom,6,1,true,Math.PI/6);
  const glass=basic({color:0x80e4fa,transparent:true,opacity:.105,depthWrite:false,side:THREE.DoubleSide});
  glass.forceSinglePass=true;
  mesh(hex,glass,0,(bottom+top)/2,0);
  const plate=new THREE.Shape();
  const apothem=radius*Math.cos(Math.PI/6);
  for(let i=0;i<6;i++) {
    const a=i*tau/6, x=Math.sin(a), z=Math.cos(a);
    const vx=radius*Math.sin(a+Math.PI/6), vz=radius*Math.cos(a+Math.PI/6);
    if(i===0)plate.moveTo(vx,-vz);else plate.lineTo(vx,-vz);
    // Brass frame with a narrow reflected edge on the inside of each panel.
    for(const h of [bottom,top]){
      part(brass,x*apothem,h,z*apothem,radius+.006,.016,.013,a);
      part(mint,x*apothem,h+.007,z*apothem,radius,.002,.014,a,0,0,block,lit);
    }
    part('#74b4bb',vx,(bottom+top)/2,vz,.006,top-bottom,.006,a);
    part('#e6f9ee',vx*.998,(bottom+top)/2,vz*.998,.003,top-bottom,.003,a,0,0,block,lit);
    for(const h of [bottom,top])part(brass,vx,h,vz,.016,.029,.016,a);
  }
  plate.closePath();
  const slot=new THREE.Path();
  slot.moveTo(-.098,-.01).lineTo(.098,-.01).lineTo(.098,.01).lineTo(-.098,.01).closePath();
  plate.holes.push(slot);
  const lid=mesh(new THREE.ShapeGeometry(plate),basic({
    color:0x8addff,transparent:true,opacity:.21,side:THREE.DoubleSide,depthWrite:false
  }),0,top,0);
  lid.rotation.x=-Math.PI/2;
  mesh(new THREE.CylinderGeometry(radius,radius,.03,6,1,false,Math.PI/6),
       new THREE.MeshLambertMaterial({color:0x341830}),0,bottom-.015,0);
  for(const s of [-1,1]){
    part(brass,0,top+.002,s*.022,.235,.005,.023);
    part(edge,0,top-.015,s*.011,.20,.035,.005);
    part(brass,s*.107,top+.002,0,.019,.005,.023);
  }
  const badge=artwork(768,144);
  badge.ctx.fillStyle=ink;badge.ctx.fillRect(0,0,768,144);
  badge.ctx.fillStyle=cream;badge.ctx.font='900 68px Arial,sans-serif';
  badge.ctx.fillText('ONE VOTE EACH',384,73,716);
  mesh(new THREE.PlaneGeometry(.282,.053),basic({map:badge.map}),0,1.173,apothem+.001);

  // Anonymous folded ticket stock. Seed the placement for repeatable views.
  let seed=71;
  const rand=()=>((seed=seed*16807%2147483647)/2147483647);
  for(let i=0;i<37;i++){
    const theta=i*2.4,r=Math.sqrt(rand())*.182;
    const y=bottom+.018+i*.0028;
    const angle=rand()*tau;
    const col=[cream,mint,'#ed9076','#ffd090','#c29aa3'][i%5];
    for(const s of [-1,1]){
      part(col,Math.cos(theta)*r+s*.031*Math.cos(angle),y,
           Math.sin(theta)*r-s*.031*Math.sin(angle),.068,.002,.071,angle,0,-s*.36);
    }
  }
  for(const [mat,shapes] of parts)for(const [shape,items] of shapes){
    const batch=new THREE.InstancedMesh(shape,mat,items.length);
    items.forEach(([matrix,color],i)=>{batch.setMatrixAt(i,matrix);batch.setColorAt(i,color);});
    target.add(batch);
  }

  let running=null;
  function insert(name){
    if(running)return running;
    const {ctx,map}=ticketFace();
    ctx.font='bold italic 82px "Bradley Hand", "Segoe Print", cursive';
    ctx.fillStyle=ink;
    ctx.fillText(String(name),288,168,515);
    const paper=mesh(new THREE.PlaneGeometry(.166,.092),basic({map,color:new THREE.Color(.68,.68,.68),side:THREE.DoubleSide}),0,top+.143,.138);
    const start=performance.now();
    running=new Promise(done=>{
      function tick(now){
        const t=Math.max(0,(now-start)/1000-.52);
        // Carry to slot, slide edge-first into the throat, then tumble onto the pile.
        if(t<.68){
          const f=THREE.MathUtils.smootherstep(t,0,.68);
          paper.position.set(-.046*(1-f),top+.145-.079*f,.138*(1-f));
          paper.rotation.set(-.38*(1-f),-.12*(1-f),.09*(1-f));
        }else if(t<1.08){
          paper.position.set(0,top+.066-.14*THREE.MathUtils.smoothstep(t,.68,1.08),0);
          paper.rotation.set(0,0,0);
        }else if(t<1.69){
          const f=THREE.MathUtils.smoothstep(t,1.08,1.49);
          const fall=t-1.08;
          paper.position.set(.026*f,Math.max(1.048,top-.074-2.65*fall*fall),.076*f);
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
  return {target,point,insert};
}
