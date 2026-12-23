import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

const clamp = THREE.MathUtils.clamp;
const group = (parent,x=0,y=0,z=0) => {
  const g = new THREE.Group(); g.position.set(x,y,z); parent.add(g); return g;
};

// The joints and garment dimensions are in metres. Local -Z is forwards.
function person(root) {
  const body = group(root);
  const fabric = color => new THREE.MeshLambertMaterial({color:new THREE.Color(color).convertLinearToSRGB()});
  const jacket=fabric(0x27364a), cuffs=fabric(0x111a29), denim=fabric(0x172235);
  const skin=fabric(0xba7353), sole=fabric(0x899096);
  const tape = new THREE.MeshBasicMaterial({color:0x62d8dc});
  const ball = new THREE.SphereGeometry(1,18,12);
  function mesh(parent,shape,mat,x,y,z) {
    const o=new THREE.Mesh(shape,mat); o.position.set(x,y,z); parent.add(o); return o;
  }
  function oval(parent,mat,x,y,z,w,h,d) {
    const o=mesh(parent,ball,mat,x,y,z); o.scale.set(w,h,d); return o;
  }
  function tube(parent,mat,y,r1,r2,h) {
    return mesh(parent,new THREE.CylinderGeometry(r1,r2,h,18),mat,0,y,0);
  }
  const chest=group(body);
  oval(body,denim,0,.01,0,.18,.116,.126);
  tube(chest,jacket,.296,.231,.165,.5).scale.z=.62;
  tube(chest,cuffs,.065,.175,.17,.052).scale.z=.65;
  oval(chest,jacket,0,.507,0,.262,.106,.131);
  oval(chest,cuffs,0,.499,.097,.173,.129,.097);
  oval(chest,jacket,0,.514,.108,.157,.113,.095);
  const limbs=[];
  for (const side of [-1,1]) {
    const thigh=group(body,side*.096,0,0), shin=group(thigh,0,-.422,0);
    tube(thigh,denim,-.205,.096,.073,.436);
    oval(shin,denim,0,0,0,.075,.087,.079);
    tube(shin,denim,-.20,.072,.046,.39);
    tube(shin,cuffs,-.37,.056,.054,.064);
    const shoe=group(shin,0,-.419,0);
    mesh(shoe,new RoundedBoxGeometry(.119,.106,.261,3,.042),cuffs,0,-.018,-.057);
    mesh(shoe,new RoundedBoxGeometry(.122,.031,.264,2,.014),sole,0,-.063,-.058);
    const arm=group(chest,.231*side,.507,0), fore=group(arm,0,-.294,0);
    oval(arm,jacket,0,-.008,0,.09,.087,.094);
    tube(arm,jacket,-.15,.087,.066,.295);
    tube(arm,tape,-.121,.081,.080,.012);
    oval(fore,jacket,0,0,0,.067,.068,.067);
    tube(fore,jacket,-.12,.068,.05,.246);
    tube(fore,cuffs,-.25,.051,.048,.046);
    oval(fore,skin,0,-.309,0,.034,.064,.05);
    oval(fore,skin,-side*.02,-.307,-.042,.018,.044,.022);
    for (let i=0;i<4;i++) oval(fore,skin,0,-.357,(i-1.5)*.019,.016,.038,.012);
    limbs.push({side,thigh,shin,shoe,arm,fore});
  }
  const shadow=mesh(root,new THREE.CircleGeometry(.37,24),new THREE.MeshBasicMaterial({
    color:0x000000,transparent:true,opacity:.45,depthWrite:false}),0,.012,0);
  shadow.rotation.x=-Math.PI/2;
  return (phase, stride, dx, dz, time, elevation, impact) => {
    const tuck=clamp(elevation*2,0,1)+impact*.5;
    shadow.position.y=.012-elevation;
    shadow.material.opacity=.45-.24*tuck;
    body.position.y=.912 - .06*impact + .025*stride*Math.cos(phase*2);
    chest.rotation.y=.095*Math.sin(phase)*stride;
    chest.rotation.x=-.055*stride+.008*Math.sin(time*2);
    for(const {side,thigh,shin,shoe,arm,fore} of limbs) {
      const swing=side*Math.sin(phase)*stride, bend=Math.max(0,side*Math.cos(phase))*stride;
      thigh.rotation.x=.10 + .45*swing*dz + .32*bend + .61*tuck;
      thigh.rotation.z=.035*side + .32*swing*dx;
      shin.rotation.x=-.19-.72*bend-.85*tuck;
      shoe.rotation.x=-thigh.rotation.x-shin.rotation.x-.16*bend;
      arm.rotation.x=-.08-.38*swing+.49*tuck;
      arm.rotation.z=side*(.12+.05*stride+.19*tuck);
      fore.rotation.x=.31+.16*stride;
    }
  };
}

export function makeWalker(rig, camera, scale, sc, heights) {
  const root=group(rig), animate=person(root);
  root.visible=false;
  // Bilinear samples of the same Hill.height as the desktop viewer.
  function height(x,z) {
    const n=Math.sqrt(heights.length);
    const a=(x+24)*4,b=(z+24)*4,i=Math.floor(a),j=Math.floor(b);
    const row=k=>THREE.MathUtils.lerp(heights[k*n+i],heights[k*n+i+1],a-i);
    return THREE.MathUtils.lerp(row(j),row(j+1),b-j);
  }
  const circles=sc.boxes.filter(b=>b.kind==='speaker').map(b=>
    [b.center[0],b.center[2],b.model==='KS118' ? .71 : .58]);
  if (sc.stump) circles.push([...sc.stump.position,1.52]);
  if (sc.tripod[2]) for(const side of [-1,1]) circles.push([side*sc.tripod[0],sc.tripod[1],sc.tripod[2]+.22]);
  circles.push([-3.55,-3.55,.65], [...sc.fire,1.15]);
  circles.push([sc.raffle[0],sc.raffle[1],.63],[sc.workshop[0],sc.workshop[1],1.16]); // raffle and teaching stall
  function nearBoard(x,z) {
    const b=sc.board;
    if(!b)return false;
    const c=Math.cos(b.yaw),s=Math.sin(b.yaw);
    const across=(x-b.x)*c-(z-b.z)*s, depth=(x-b.x)*s+(z-b.z)*c;
    return Math.abs(across)<b.width/2+.36 && depth<.43 && depth>-(Math.abs(across)>1?1.02:.47);
  }
  function blocked(x,z) {
    return nearBoard(x,z) || Math.hypot(x,z-5)>15 || (Math.abs(x)<1.70 && Math.abs(z)<1.70) ||
      (x>-.18 && x<4.81 && Math.abs(z+4.45)<.89) ||
      circles.some(([cx,cz,r])=> (cx-x)**2+(cz-z)**2<r*r);
  }
  let phase=0, stride=0, airborne=false, velocity=0, impact=0;
  const state={yaw:0,pitch:.02,keys:new Set(),stick:new THREE.Vector2()};
  const pos=root.position;
  const eyeHeight=1.61, eyeForward=.265;
  pos.set(.18,0,6.4);
  const key=k=>Number(state.keys.has(k));
  state.stop=()=>{state.keys.clear(); state.stick.set(0,0);};
  state.show=on=>{
    root.visible=on;state.stop();
    airborne=false;velocity=impact=0;
  };
  state.jump=()=>{
    if(airborne||!root.visible)return;
    pos.y=height(pos.x,pos.z);
    velocity=3.25;
    airborne=true;
    impact=0;
  };
  state.visit=(x,z,yaw)=>{pos.set(x,0,z);state.yaw=yaw;state.pitch=0;};
  // Stand on the actual slope facing the destination. Leave enough room for
  // the whole sign on narrow screens, measured from the eyes, not the feet.
  state.face=(point,yaw,width,minDistance)=>{
    const halfWidthAtOneMetre=Math.tan(THREE.MathUtils.degToRad(camera.fov/2))*camera.aspect;
    const distance=clamp(width*.61/halfWidthAtOneMetre,minDistance,5.5);
    const x=point.x+(distance+eyeForward)*Math.sin(yaw);
    const z=point.z+(distance+eyeForward)*Math.cos(yaw);
    state.visit(x,z,yaw);
    state.pitch=Math.atan2(point.y-height(x,z)-eyeHeight,distance);
    stride=0;
    state.update(0,0);
  };
  // Mouse or finger right looks right, up looks up.
  state.look=(right,down)=>{state.yaw-=right;state.pitch=clamp(state.pitch-down,-1.4,1.4);};
  state.update=(dt,t)=>{
    state.yaw+=(key('ArrowLeft')-key('ArrowRight'))*dt*1.9;
    const dx=key('KeyD')-key('KeyA')+state.stick.x, dz=key('KeyW')+key('ArrowUp')-key('KeyS')-key('ArrowDown')+state.stick.y;
    const norm=Math.max(1,Math.hypot(dx,dz)), speed=(key('Shift')?3.65:1.74)/norm;
    const s=Math.sin(state.yaw),c=Math.cos(state.yaw);
    const x=pos.x+(dx*c-dz*s)*speed*dt,z=pos.z-(dz*c+dx*s)*speed*dt;
    const ox=pos.x,oz=pos.z;
    if(!blocked(x,pos.z))pos.x=x;
    if(!blocked(pos.x,z))pos.z=z;
    const travel=Math.hypot(ox-pos.x,oz-pos.z);
    stride=THREE.MathUtils.damp(stride,!airborne && travel>0?1:0,15,dt);
    if(!airborne)phase+=travel*4.4;
    // Integrate in world space, landing against the terrain at the new X/Z.
    const floor=height(pos.x,pos.z);
    impact*=Math.exp(-dt*18);
    if(airborne){
      pos.y+=velocity*dt-4.905*dt*dt;
      velocity-=9.81*dt;
      if(velocity<=0 && pos.y<=floor){
        airborne=false;impact=1;
      }
    }
    if(!airborne)pos.y=floor;
    root.rotation.y=state.yaw;
    camera.rotation.set(state.pitch,state.yaw,0,'YXZ');
    animate(phase,stride,dx/norm,dz/norm,t,pos.y-floor,impact);
    camera.position.copy(pos);
    camera.position.y+=eyeHeight - .06*impact + .012*stride*Math.cos(phase*2);
    camera.position.x-=s*eyeForward;
    camera.position.z-=c*eyeForward;
    camera.position.multiplyScalar(scale);
  };
  return state;
}
