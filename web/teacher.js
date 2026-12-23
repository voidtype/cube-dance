// A workshop hidden in the trees behind the stage.
import * as THREE from 'three';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';

function marquee() {
  const canvas=document.createElement('canvas');
  canvas.width=1536; canvas.height=384;
  const c=canvas.getContext('2d');
  c.fillStyle='#132038'; c.fillRect(0,0,1536,384);
  for (let i=0;i<300;i++) {
    c.fillStyle=i%2?'#082342':'#1b2940';
    c.fillRect((177*i)%1536,(181*i)%384,32+96*Math.sin(i),1+(i%4));
  }
  for(const margin of [12,24]) {
    c.strokeStyle=margin===12?'#dc7c4a':'#916043';
    c.lineWidth=margin===12?6:2;
    c.strokeRect(margin,margin,1536-2*margin,384-2*margin);
  }
  c.textAlign='center'; c.textBaseline='middle';
  c.font='italic bold 124px Georgia, serif'; c.fillStyle='#ffd998';
  c.fillText("I'll teach you to",768,104,1000);
  c.font='900 161px "Arial Black", Helvetica, sans-serif';
  c.fillStyle='#27464f'; c.fillText('program the cube',771,261,1380);
  c.fillStyle='#76e9d8'; c.fillText('program the cube',768,253,1380);
  for (const x of [174,1362]) {
    c.strokeStyle='#ef9e60'; c.lineWidth=6;
    c.beginPath();
    for(let i=0;i<16;i++){
      const a=i*Math.PI/8, r=i%2?15:i%4?36:58;
      c.lineTo(x+Math.cos(a)*r,106+Math.sin(a)*r);
    }
    c.closePath(); c.stroke();
  }
  const texture=new THREE.CanvasTexture(canvas);
  texture.anisotropy=4;
  return texture;
}

export function buildTeacher(rig,sc) {
  const [x,z,ground]=sc.workshop;
  const target=new THREE.Group();
  target.name='Cube workshop';
  // The uphill end of the two-metre counter is 39 cm above centre grade.
  target.position.set(x,ground+.40,z);
  target.rotation.y=-1.00;
  rig.add(target);

  // Bake the booth lights into two static batches. No extra scene lights or
  // per-frame work for the small details on the teacher and his desk.
  const parts=[];
  const vector=p=>new THREE.Vector3(...p);
  function add(shape,col,p,rotation,lit=true) {
    if(rotation?.isQuaternion) shape.applyQuaternion(rotation);
    else if(rotation) shape.applyQuaternion(new THREE.Quaternion().setFromEuler(new THREE.Euler(...rotation)));
    shape.translate(...p);
    const rgb=new THREE.Color(col).convertLinearToSRGB();
    const n=shape.attributes.normal;
    const colors=new Float32Array(n.count*3);
    for(let i=0;i<n.count;i++) {
      const key=lit ? .46+.53*Math.max(0,-.42*n.getX(i)+.55*n.getY(i)+.72*n.getZ(i)) : 1;
      const rim=lit ? .24*Math.max(0,n.getX(i)-.4*n.getZ(i)) : 0;
      colors.set([rgb.r*key,rgb.g*(key+rim*.8),rgb.b*(key+rim)],3*i);
    }
    shape.setAttribute('color',new THREE.BufferAttribute(colors,3));
    shape.deleteAttribute('uv');
    parts.push(shape.index?shape.toNonIndexed():shape);
  }
  function box(col,p,size,r=0,rot) {
    add(r?new RoundedBoxGeometry(...size,2,r):new THREE.BoxGeometry(...size),col,p,rot);
  }
  function oval(col,p,size,roll=0,lit=true) {
    add(new THREE.SphereGeometry(1,16,12).scale(...size),col,p,[0,0,roll],lit);
  }
  function bar(col,a,b,r,tip=r,lit=true) {
    const dir=vector(b).sub(vector(a)), length=dir.length();
    const q=new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0),dir.normalize());
    add(new THREE.CylinderGeometry(tip,r,length,10),col,vector(a).lerp(vector(b),.5).toArray(),q,lit);
  }
  function stitch(col,points,r) {
    const path=new THREE.CatmullRomCurve3(points.map(vector));
    add(new THREE.TubeGeometry(path,12,r,6),col,[0,0,0]);
  }
  const teak=0x985637, wood=0x643524, brass=0xfbb55a, ink=0x151124;
  const skin=0xeab699, blush=0xd68572, hair=0x42261e;
  const green=0x175448, lapel=0x327462, linen=0xf5e3c0;
  const mint=0x69ffdf, coral=0xff7655;

  // A dark back and side keep the lit sign out of sight from the dancefloor.
  box(0x201a21,[0,1.2,-.56],[1.95,2.6,.055]);
  box(0x2a2026,[.955,1.2,-.07],[.05,2.6,1.0]);
  // Level plinth with timber skirting down to the uneven bank.
  box(wood,[0,-.06,0],[2.08,.12,1.27]);
  for(let i=0;i<10;i++)box(i%2?0x412921:0x523227,[0,-.16-i*.085,0],[2,.081,1.08]);
  for(const side of [-1,1])box(wood,[side*.92,-.49,.55],[.075,.95,.045]);
  // Solid timber counter, striped awning and a string of warm globe lamps.
  for(const s of [-1,1]) {
    box(wood,[s*.926,1.26,.045],[.083,2.58,.083]);
    box(teak,[s*.926,.028,.01],[.17,.13,.92]);
    for(const y of [.93,1.02,1.87,1.90,1.93,2.45]) box(brass,[s*.926,y,.045],[.091,.019,.091]);
    box(wood,[s*.88,.46,.286],[.085,.97,.44]);
  }
  box(wood,[0,.48,.48],[1.82,.94,.065]);
  for(let i=-7;i<=7;i++) {
    box(i%2?teak:0xb06a40,[i*.118,.48,.519],[.114,.89,.025]);
    const col=i%2?0x3b938f:0xe08855;
    box(col,[i*.14,2.549,0],[.14,.046,1.15],0,[.12,0,0]);
    oval(col,[i*.14,2.46,.57],[.07,.073,.016]);
  }
  box(teak,[0,.957,.285],[2.04,.082,.614],.016);
  box(brass,[0,.953,.59],[2,.012,.01]);
  box(wood,[0,2.184,.454],[2.16,.554,.11],.02);
  for(const s of [-1,1]) box(wood,[s*.926,2.36,.244],[.075,.075,.46]);
  const sign=new THREE.Mesh(new THREE.PlaneGeometry(2.09,.5225),
    new THREE.MeshBasicMaterial({map:marquee()}));
  sign.position.set(0,2.184,.511);
  target.add(sign);
  for(let i=-6;i<=6;i++) {
    const x=i*.157;
    const y=1.826+.067*(x*x);
    bar(ink,[x,1.91,.426],[x,y,.426],.006);
    oval(0xffcc73,[x,y,.426],[.019,.026,.019],0,false);
  }
  // A stylised audio waveform inlaid into the front of the counter.
  for(let i=-26;i<=26;i++) {
    const h=.035+.24*(.5+.5*Math.cos(i*.65))*(.2+.8*Math.abs(Math.sin(i*4.16+.65)));
    bar(i%7===0?coral:mint,[i*.031,.49-h,.538],[i*.031,.49+h,.538],.006);
  }

  // Green blazer, cuffed sleeves and a palm-up gesture to the demo cube.
  for(const s of [-1,1]) {
    bar(ink,[s*.131,.09,-.25],[s*.092,.91,-.25],.061,.099);
    box(ink,[s*.13,.07,-.20],[.138,.12,.274],.047);
    oval(green,[s*.20,1.403,-.25],[.099,.102,.119]);
    const elbow=[s*.313,1.139,-.146];
    const wrist=s>0?[.473,1.224,.048]:[-.365,1.044,.094];
    bar(green,[s*.224,1.41,-.25],elbow,.088,.067);
    oval(green,elbow,[.067,.067,.067]);
    const cuff=vector(wrist).lerp(vector(elbow),.08).toArray();
    bar(green,elbow,cuff,.068,.051);
    bar(linen,cuff,wrist,.047);
    const hand=s>0?[.525,1.233,.086]:[-.354,1.029,.137];
    oval(skin,hand,[.049,.028,.069],s*.12);
    for(let j=0;j<4;j++){
      const d=(j-1.5)*.019;
      const p=s>0?[.574,1.25,.104+d]:[-.354+d,1.026,.197];
      oval(skin,p,s>0?[.049,.012,.011]:[.011,.012,.042],s*.30);
    }
    oval(skin,[hand[0]-s*.034,hand[1]+.014,hand[2]+.019],[.016,.017,.038],.4);
  }
  bar(skin,[0,1.427,-.25],[0,1.61,-.25],.075,.067);
  add(new THREE.CylinderGeometry(.228,.178,.563,20).scale(1,1,.63),green,[0,1.157,-.25]);
  oval(green,[0,1.421,-.25],[.246,.085,.122]);
  add(new THREE.CylinderGeometry(.124,.001,.304,12).scale(1,1,.41),linen,[0,1.315,-.108]);
  for(const s of [-1,1]) {
    box(lapel,[s*.081,1.302,-.087],[.055,.347,.021],0,[0,0,-s*.40]);
    box(linen,[s*.064,1.448,-.057],[.058,.082,.016],0,[0,0,s*.62]);
  }
  // Open collar and a folded pocket square.
  add(new THREE.CylinderGeometry(.053,.001,.078,12).scale(1,1,.38),skin,[0,1.437,-.051]);
  for(const y of [1.29,1.34,1.384])oval(wood,[0,y,-.071],[.006,.006,.006]);
  box(0xffba50,[.153,1.31,-.124],[.068,.025,.021],0,[0,0,.16]);
  for(const y of [1.049,1.13]) oval(brass,[0,y,-.126],[.011,.011,.01]);

  // Warm face, arched brows and round tortoiseshell glasses.
  oval(skin,[0,1.651,-.25],[.126,.158,.117]);
  oval(skin,[0,1.598,-.224],[.108,.109,.104]);
  for(const s of [-1,1]) {
    oval(skin,[s*.125,1.632,-.25],[.024,.043,.026]);
    oval(blush,[s*.132,1.634,-.233],[.012,.025,.009]);
    oval(hair,[s*.11,1.707,-.253],[.023,.077,.086],s*.20);
    oval(linen,[s*.046,1.661,-.136],[.025,.016,.01]);
    oval(0x425665,[s*.044,1.66,-.126],[.012,.013,.006]);
    oval(ink,[s*.044,1.66,-.121],[.007,.008,.003]);
    oval(linen,[s*.044-.004,1.665,-.118],[.003,.003,.002],0,false);
    add(new THREE.TorusGeometry(.036,.0045,6,28),0x392320,[s*.047,1.658,-.111]);
    bar(wood,[s*.082,1.662,-.114],[s*.131,1.663,-.244],.004);
    stitch(hair,[[s*.021,1.692,-.136],[s*.046,1.699,-.14],[s*.077,1.692,-.156]],.006);
  }
  stitch(0x392320,[[-.012,1.661,-.11],[0,1.665,-.106],[.012,1.661,-.11]],.004);
  oval(skin,[0,1.633,-.123],[.017,.028,.021]);
  stitch(0x903e35,[[-.042,1.589,-.127],[0,1.575,-.12],[.042,1.592,-.127]],.004);
  // Crop the sides and vary the curl heights around the crown.
  oval(hair,[0,1.738,-.265],[.135,.079,.131]);
  const browns=[hair,0x573126,0x63382a,0x38221c];
  for(let i=0;i<16;i++) {
    const a=i*Math.PI/8, r=.034+.006*Math.cos(i*2.4);
    oval(browns[i%4],[.111*Math.sin(a),1.753+.011*Math.sin(5*a),-.25+.097*Math.cos(a)],[r,r*1.15,r]);
  }
  for(let i=-2;i<=2;i++) {
    oval(browns[(i+2)%4],[i*.041,1.797-.006*i*i,-.222+.014*Math.sin(4*i)],[.043,.036,.069],i*.18);
  }

  // Open laptop and a wireframe miniature, with a different colour per axis.
  box(ink,[-.57,1.014,.27],[.48,.027,.29],.008);
  box(0x454868,[-.57,1.159,.427],[.48,.302,.024],.011,[.15,0,0]);
  box(mint,[-.57,1.159,.443],[.059,.059,.007],0,[.15,0,.785]);
  box(ink,[.61,1.025,.313],[.39,.055,.359],.012);
  const vertex=(x,y,z)=>[.61+.131*x+.063*z,1.207+.144*y,.313+.131*z-.063*x];
  for(const a of [-1,1]) for(const b of [-1,1]) {
    bar(mint,vertex(-1,a,b),vertex(1,a,b),.007,.007,false);
    bar(coral,vertex(a,-1,b),vertex(a,1,b),.007,.007,false);
    bar(brass,vertex(a,b,-1),vertex(a,b,1),.007,.007,false);
  }
  const batch=new THREE.Mesh(mergeGeometries(parts),new THREE.MeshBasicMaterial({vertexColors:true}));
  target.add(batch);
  const point=target.position.clone();
  point.y+=1.47;
  return {target,point};
}
