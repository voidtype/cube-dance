// The Python bridge owns the model in metres. Copy arrays before releasing
// Pyodide's view, since a later wasm allocation can detach the whole buffer.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

function array(proxy) {
  const view = proxy.getBuffer('f32');
  try { return new Float32Array(view.data); }
  finally { view.release(); proxy.destroy(); }
}

function geometry(data, fields) {
  const geom = new THREE.BufferGeometry();
  const buffer = new THREE.InterleavedBuffer(data, Object.values(fields).reduce((a,b) => a+b));
  let offset = 0;
  for (const [name, n] of Object.entries(fields)) {
    geom.setAttribute(name, new THREE.InterleavedBufferAttribute(buffer, n, offset));
    offset += n;
  }
  return geom;
}

function texture(w, h, data = new Float32Array(w*h*4)) {
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.FloatType);
  tex.needsUpdate = true;
  return tex;
}

function upload(tex, proxy) {
  const view = proxy.getBuffer('f32'), rgb = view.data, rgba = tex.image.data;
  for (let i=0, j=0; i<rgb.length; i+=3, j+=4) {
    rgba[j] = rgb[i]; rgba[j+1] = rgb[i+1]; rgba[j+2] = rgb[i+2];
  }
  view.release();
  tex.needsUpdate = true;
}

export function buildPanels(rig, bridge, sc, gain, width) {
  const panels = bridge.panels;
  const geom = geometry(array(panels.vertices), {position:3, normal:3, localXY:2, panel:1, faceSide:1});
  const half = array(panels.half), count = half.length/2;
  const table = array(panels.strips);
  panels.destroy();
  const strips = texture(table.length/(count*4), count, table);
  // Keep both texture dimensions well under mobile limits.
  const leds = texture(128, Math.ceil(bridge.n / 128)), average = texture(count, 2);
  for (let i=0; i<count; i++) {
    average.image.data[4*(count+i)] = half[2*i];
    average.image.data[4*(count+i)+1] = half[2*i+1];
  }
  const material = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, side: THREE.DoubleSide, defines: { BROWSER: 1 },
    uniforms: { u_colors:{value:leds}, u_strips:{value:strips}, u_average:{value:average},
      u_gain:gain, u_width:width },
    vertexShader: `
      in vec2 localXY;
      in float panel, faceSide;
      out vec3 v_n;
      out vec2 v_local;
      flat out int v_panel;
      flat out int v_side;
      void main() {
        v_n = normal;
        v_local = localXY;
        v_panel = int(panel);
        v_side = int(faceSide);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader: sc.shaders.panel
  });
  rig.add(new THREE.Mesh(geom, material));
  const out = bridge.out, means = bridge.panel_means;
  const left = new THREE.Color(), right = new THREE.Color();
  const nLeft = sc.left.filter(Boolean).length;
  return () => {
    upload(leds, out);
    upload(average, means);
    left.setRGB(0,0,0); right.setRGB(0,0,0);
    const rgb = average.image.data;
    for (let i=0; i<count; i++) {
      const side = sc.left[i] ? left : right;
      side.r += rgb[4*i]; side.g += rgb[4*i+1]; side.b += rgb[4*i+2];
    }
    left.multiplyScalar(gain.value/nLeft);
    right.multiplyScalar(gain.value/(count-nLeft));
    return [left, right];
  };
}

export function buildBooth(rig, bridge, sc, mixer) {
  const geom = geometry(array(bridge.gear()), {position:3, normal:3, color:3});
  const mat = new THREE.ShaderMaterial({
    vertexColors:true, side:THREE.DoubleSide,
    vertexShader: `
      varying vec3 paint;
      void main() {
        float peak = max(color.r, max(color.g, color.b));
        float light = .26 + .44 * max(0.,dot(normal,normalize(vec3(.6,1.,-.3))));
        paint = color * (peak > 1. ? 1.05 : light);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader: 'varying vec3 paint; void main(){gl_FragColor=vec4(paint,1.);}'
  });
  rig.add(new THREE.Mesh(geom, mat));
  const table=sc.boxes.find(b=>b.name==='DJ table');
  if(!table)return;
  const desk=new THREE.Group();
  desk.position.set(...table.center);
  desk.position.y+=table.size[1]/2;
  rig.add(desk);
  // Local +x is the crowd's right, so the DJ sees deck A at +0.374.
  const screens=mixer.decks.map((deck,i)=>{
    const x=i?-.374:.374;
    const canvas=document.createElement('canvas');
    canvas.width=320;canvas.height=156;
    const ctx=canvas.getContext('2d'), map=new THREE.CanvasTexture(canvas);
    const screen=new THREE.Mesh(new THREE.PlaneGeometry(.224,.116),new THREE.MeshBasicMaterial({map}));
    screen.rotation.set(-Math.PI/2-.51,0,Math.PI);
    screen.position.set(x,.155,.151);
    desk.add(screen);
    const mark=new THREE.Mesh(new THREE.BoxGeometry(.006,.002,.023),new THREE.MeshBasicMaterial({color:deck.colour}));
    desk.add(mark);
    const pads=deck.cues.map((_,j)=>{
      const pad=new THREE.Mesh(new THREE.BoxGeometry(.026,.004,.012),
        new THREE.MeshBasicMaterial({color:deck.colour}));
      pad.position.set(x+(3.5-j)*.032,.104,.071);
      desk.add(pad);
      return pad;
    });
    let last=-1, previous=null;
    return ()=>{
      const t=deck.position();
      pads.forEach((pad,j)=>{pad.visible=deck.cues[j]!==null;});
      const angle=t*3.49;
      mark.position.set(x-.061*Math.sin(angle),.122,-.066+.061*Math.cos(angle));
      mark.rotation.y=-angle;
      mark.scale.x=deck.scratching?3:1;
      const pixel=deck.ready()?Math.floor(deck.fraction()*320):0;
      if(last===pixel && previous===deck.peaks)return;
      last=pixel;previous=deck.peaks;
      ctx.fillStyle='#020610';ctx.fillRect(0,0,320,156);
      ctx.fillStyle=deck.colour;ctx.font='bold 24px system-ui';
      ctx.fillText(deck.id+'   '+(deck.title||'Load audio'),10,32,300);
      if(deck.peaks)deck.peaks.forEach((v,j)=>{
        const h=v*47;
        ctx.fillStyle=j<pixel?'#36485d':deck.colour;
        ctx.fillRect(j,93-h,1,2*h+1);
      });
      ctx.fillStyle='white';ctx.fillRect(pixel,40,3,116);
      map.needsUpdate=true;
    };
  });
  const handle=new THREE.Mesh(new THREE.BoxGeometry(.017,.009,.034),new THREE.MeshBasicMaterial({color:0xe0e8ed}));
  handle.position.set(0,.12,-.195);desk.add(handle);
  const ray=new THREE.Raycaster(), point=new THREE.Vector3(), plane=new THREE.Plane(new THREE.Vector3(0,1,0),-.106);
  function hit(e,camera){
    ray.setFromCamera({x:e.clientX/innerWidth*2-1,y:1-e.clientY/innerHeight*2},camera);
    ray.ray.applyMatrix4(new THREE.Matrix4().copy(desk.matrixWorld).invert());
    return ray.ray.intersectPlane(plane,point);
  }
  const pointers=new Map();
  let next=0;
  return {
    update(now,active){
      if(now<next)return;
      next=now+(active?33:150);
      screens.forEach(draw=>draw());
      handle.position.x=(.5-mixer.blend)*.126;
    },
    press(e,camera){
      if(e.button!==0)return false;
      const p=hit(e,camera);
      if(!p)return false;
      const dx=p.x-Math.sign(p.x)*.374, deck=mixer.decks[p.x>0?0:1];
      if(Math.abs(p.x)<.095 && Math.abs(p.z+.195)<.036){
        const fade=x=>mixer.fade(.5-x/.126);
        pointers.set(e.pointerId,fade);fade(p.x);
      } else if(Math.abs(dx-.139)<.035 && Math.abs(p.z+.125)<.026)deck.cue();
      else if(Math.abs(dx-.139)<.035 && Math.abs(p.z+.18)<.03)deck.play();
      else if(Math.hypot(dx,p.z+.066)<.11){
        if(!deck.grab(e.pointerId,e.timeStamp))return true;
        // A stroke through the label moves linearly. Grabbing the rim
        // follows the vinyl at 33 1/3 rpm, unwrapping across twelve o'clock.
        const centre=p.x-dx;
        let x=-dx,y=p.z+.066, travel=0, radial=null;
        const steer=(next,z,stamp)=>{
          const u=centre-next, v=z+.066;
          const cross=y*u-x*v, radius=Math.hypot(x,y);
          // Straight swipes from an edge through the centre should not
          // flip by half a revolution when they cross the spindle.
          if(radial===null){
            const distance=Math.hypot(u-x,v-y);
            if(distance<.003)return;
            radial=radius>.045 && Math.abs(cross)>.55*radius*distance;
          }
          const seconds=radial
            ? Math.atan2(cross,Math.max(x*u+y*v,.0015))*1.8/(2*Math.PI)
            : (u-x)*1.15;
          travel+=Math.abs(seconds);
          deck.scrub(e.pointerId,seconds,stamp);
          x=u;y=v;
        };
        steer.end=type=>deck.lift(e.pointerId,type==='pointerup' && travel<.012 && performance.now()-e.timeStamp<260);
        pointers.set(e.pointerId,steer);
      }
      else if(p.z>=.044 && p.z<=.088 && dx>=.032 && dx<=.128){
        deck.hot(Math.min(2,Math.round((.112-dx)/.032)),e.shiftKey);
      }
      else if(Math.abs(dx)<.15 && p.z>.075 && p.z<.37){
        const centre=Math.sign(p.x)*.374;
        const seek=x=>deck.seek(.5-(x-centre)/.224);
        pointers.set(e.pointerId,seek);seek(p.x);
      } else return false;
      return true;
    },
    move(e,camera){
      const control=pointers.get(e.pointerId);
      if(!control)return false;
      const samples=e.getCoalescedEvents?.();
      for(const sample of samples?.length?samples:[e]){
        const p=hit(sample,camera);
        if(p)control(p.x,p.z,sample.timeStamp);
      }
      return true;
    },
    release(id,type){
      pointers.get(id)?.end?.(type);
      pointers.delete(id);
    }
  };
}
// Resolve assets from either root, /play/ or the local /web/ folder.
const asset = name => new URL((/\/(play|web)\/$/.test(new URL('.', import.meta.url).pathname)
  ? '../assets/' : './assets/') + name, import.meta.url).href;

function foliage() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 256;
  const c = canvas.getContext('2d');
  c.fillStyle = c.strokeStyle = 'white';
  let seed = 53;
  const rand = () => (seed = seed*16807 % 2147483647) / 2147483647;
  for (let i=0; i<58; i++) {
    const a = rand()*Math.PI*2, r = 96*Math.sqrt(rand());
    const x = 128+r*Math.cos(a), y = 120+r*Math.sin(a);
    c.beginPath(); c.moveTo(128,128); c.lineTo(x,y); c.stroke();
    for (let j=0; j<17; j++) {
      c.beginPath();
      c.ellipse(x+rand()*24-12, y+rand()*24, .6+rand(), 4+rand()*9, rand()*1.5-.75, 0, 2*Math.PI);
      c.fill();
    }
  }
  return new THREE.CanvasTexture(canvas);
}

export function buildClearing(rig, bridge, sc, scale, camera) {
  const photo = new THREE.TextureLoader().load(asset('ground.jpg'));
  photo.wrapS = photo.wrapT = THREE.RepeatWrapping;
  const bytes = new Uint8Array(128*128);
  crypto.getRandomValues(bytes);
  const noise = new THREE.DataTexture(bytes,128,128,THREE.RedFormat);
  noise.wrapS = noise.wrapT = THREE.RepeatWrapping;
  noise.minFilter = noise.magFilter = THREE.LinearFilter;
  noise.needsUpdate = true;
  const uniforms = {
    u_fire:{value:new THREE.Vector3(sc.fire[0],sc.fireY,sc.fire[1])},
    u_time:{value:0}, u_eye:{value:new THREE.Vector3()}, u_noise:{value:noise},
    u_left:{value:new THREE.Color()}, u_right:{value:new THREE.Color()},
    u_ambient:{value:.55}, u_image:{value:photo}, u_leaf:{value:foliage()},
    u_sub0:{value:sc.subs[0]}, u_sub1:{value:sc.subs[1]}, u_tripod:{value:sc.tripod}, u_wood:{value:true},
    u_stump:{value:sc.stump ? [...sc.stump.position,1] : [0,0,0]}
  };
  campfire(rig, uniforms);
  const sky = new THREE.Mesh(new THREE.SphereGeometry(70, 24, 12), new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, side: THREE.BackSide, depthWrite: false,
    vertexShader: `
      out vec3 ray;
      void main() {
        ray=position;
        gl_Position=projectionMatrix * vec4(mat3(viewMatrix)*position,1.);
        gl_Position.z=gl_Position.w;
      }`,
    fragmentShader: sc.shaders.air + `
      in vec3 ray;
      out vec4 result;
      void main(){result=vec4(nightSky(normalize(ray)),1.);}`
  }));
  sky.frustumCulled = false;
  sky.renderOrder = -2;
  rig.add(sky);
  const stars = new THREE.Points(geometry(array(bridge.stars()), {position:3, photometry:2}),
    new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, depthWrite:false, transparent:true,
      blending:THREE.AdditiveBlending, uniforms:{pixels:{value:Math.min(devicePixelRatio,1.5)}},
      vertexShader: sc.shaders.starlight + `
        in vec2 photometry;
        uniform float pixels;
        void main() { star(position,photometry.x,photometry.y,viewMatrix,projectionMatrix,pixels); }`,
      fragmentShader: sc.shaders.stars
    }));
  stars.frustumCulled = false;
  stars.renderOrder = -1;
  rig.add(stars);
  function add(data, fields, shader) {
    const mat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, side: THREE.DoubleSide, uniforms, defines:{CAMPFIRE:1},
      vertexShader: `
        in vec3 tint;
        in float shade, bark;
        out vec3 v_n, v_color, v_pos;
        out vec2 v_uv;
        out float v_shade, v_bark;
        void main() {
          v_n=normal; v_color=tint; v_pos=position; v_uv=uv; v_shade=shade; v_bark=bark;
          gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
        }`,
      fragmentShader: sc.shaders.air + shader
    });
    rig.add(new THREE.Mesh(geometry(data, fields), mat));
  }
  const base = {position:3, normal:3};
  add(array(bridge.ground()), base, sc.shaders.ground);
  if (sc.board) {
    add(array(bridge.board_mesh()), {...base,tint:3}, sc.shaders.solid);
    const canvas = document.createElement('canvas');
    canvas.width = 1800;
    canvas.height = 1080;
    const map = new THREE.CanvasTexture(canvas);
    map.flipY = false;
    map.anisotropy = 4;
    const face = new THREE.Mesh(geometry(array(bridge.notice), {position:3,uv:2}),
      new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        uniforms: {...uniforms, u_image:{value:map}},
        vertexShader: `out vec3 v_pos; out vec2 v_uv;
          void main(){
            v_pos=position; v_uv=uv;
            gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
          }`,
        fragmentShader: sc.shaders.air + sc.shaders.set_times
      }));
    rig.add(face);
    sc.notice = {face, map, url:asset('set-times.json')};
  }
  add(array(bridge.trees()), {...base,tint:3}, sc.shaders.solid);
  add(array(bridge.leaves), {position:3,uv:2,shade:1}, sc.shaders.leaf);
  add(array(bridge.wood()), {...base,tint:3,bark:1}, sc.shaders.wood);

  if (sc.stump) {
    add(array(bridge.lamps()), {...base,tint:3}, sc.shaders.solid);
    const shaft = new THREE.ShaderMaterial({
      uniforms, glslVersion:THREE.GLSL3, side:THREE.DoubleSide,
      transparent:true, depthWrite:false, blending:THREE.AdditiveBlending,
      premultipliedAlpha:true, forceSinglePass:true,
      vertexShader:`
        in vec3 tint;
        in float fraction;
        out vec3 v_pos, energy;
        out float reach;
        void main(){
          v_pos=position; energy=tint; reach=fraction;
          gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
        }`,
      fragmentShader:sc.shaders.beam
    });
    rig.add(new THREE.Mesh(geometry(array(bridge.beams),{position:3,tint:3,fraction:1}),shaft));
    const [x,z] = sc.stump.position, [fx,fz] = sc.stump.faces;
    new GLTFLoader().load(asset('stumpy.glb'), ({scene}) => {
      scene.rotation.y = Math.atan2(fx-x, fz-z);
      scene.scale.setScalar(sc.stump.scale);
      scene.position.set(x, sc.stumpY, z);
      const white = texture(1,1,new Float32Array([1,1,1,1]));
      const materials = new Map();
      scene.traverse(o => {
        if (!o.isMesh) return;
        // GLTFLoader groups a multi-material node's primitives under its named parent.
        const name = o.parent === scene ? o.name : o.parent.name;
        const response = Object.entries(sc.uvResponse).find(([prefix])=>name.startsWith(prefix))?.[1] ?? 0;
        if (name === 'ground_patch') { o.visible=false; return; }
        const source = o.material;
        const key=source.uuid+":"+response;
        if (!materials.has(key)) {
          // The shared UV shader works with the original display-referred paint.
          const map = source.map || white;
          map.colorSpace = THREE.NoColorSpace;
          if (source.map) map.anisotropy = 4;
          materials.set(key,new THREE.ShaderMaterial({
            glslVersion:THREE.GLSL3, side:THREE.DoubleSide,
            uniforms:{...uniforms,u_image:{value:map},paint:{value:source.color.clone().convertLinearToSRGB()},
                      unit:{value:scale},response:{value:response}},
            vertexShader:`
              uniform vec3 paint;
              uniform float unit, response;
              out float v_response;
              out vec3 v_n,v_color,v_pos;
              out vec2 v_uv;
              void main(){
                v_n=normalize(mat3(modelMatrix)*normal);
                v_response=response; v_color=paint; v_uv=uv; v_pos=(modelMatrix*vec4(position,1.)).xyz/unit;
                gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
              }`,
            fragmentShader:sc.shaders.air+sc.shaders.stump
          }));
        }
        o.material=materials.get(key);
      });
      rig.add(scene);
    });
  }
  return (seconds, left, right) => {
    uniforms.u_eye.value.copy(camera.position).divideScalar(scale);
    uniforms.u_time.value = seconds;
    uniforms.u_left.value = left;
    uniforms.u_right.value = right;
  };
}

// A closed, perforated metal cover catches light from the nearby panels.
// Fade the holes out at distance so they don't shimmer during an orbit.
export function cabinetMaterial(grille, bounce) {
  return new THREE.ShaderMaterial({
    uniforms: { bounce, grille: {value:grille} },
    vertexShader: `
      varying vec3 local, n, view;
      varying float facing;
      void main(){
        local = position;
        n = normalMatrix*normal;
        vec3 toRig = -(modelMatrix*vec4(position,1.)).xyz;
        facing = max(0.,dot(normalize(mat3(modelMatrix)*normal), normalize(toRig)));
        vec4 p = modelViewMatrix*vec4(position,1.);
        view = -p.xyz;
        gl_Position = projectionMatrix*p;
      }`,
    fragmentShader: `
      varying vec3 local, n, view;
      varying float facing;
      uniform vec3 bounce;
      uniform bool grille;
      void main() {
        vec3 normal = normalize(n);
        float rim = pow(1.-clamp(dot(normal,normalize(view)),0.,1.),3.);
        float glint = max(dot(normal,normalize(vec3(-.5,.7,.55))),0.);
        vec3 c = vec3(.031,.037,.054) + glint*.045 + rim*.055;
        c += bounce*(facing*(.046 + glint*.052) + rim*.11);
        if (grille) {
          vec2 tile = local.xy/.006;
          float fade = 1.-smoothstep(.21,.68,length(fwidth(tile)));
          tile.x += .5*mod(floor(tile.y),2.);
          float hole = 1.-smoothstep(.29,.38,length(fract(tile)-.5));
          c *= 1.30 * (1.-.75*mix(.36,hole,fade));
        }
        gl_FragColor = vec4(c,1.);
      }`
  });
}

// Crossed flame sheets in a stone ring. The ground shader uses this same
// position and clock to throw light across the sloping bank.
function campfire(rig, uniforms) {
  const fire=new THREE.Group();
  fire.position.copy(uniforms.u_fire.value);
  rig.add(fire);
  const stone=new THREE.DodecahedronGeometry(.123,0);
  const rock=new THREE.MeshLambertMaterial({color:0x60564f,emissive:0x391708});
  for(let i=0;i<16;i++){
    const a=i*Math.PI/8, mesh=new THREE.Mesh(stone,rock);
    mesh.position.set(.52*Math.cos(a),.045,.52*Math.sin(a));
    mesh.rotation.set(0,i*1.3,i);
    fire.add(mesh);
  }
  const log=new THREE.CylinderGeometry(.067,.084,.77,8);
  const char=new THREE.MeshLambertMaterial({color:0x25170c,emissive:0x692104});
  for(let i=0;i<6;i++){
    const mesh=new THREE.Mesh(log,char);
    mesh.rotation.set(0,i*2.4,1.23,'YXZ');
    mesh.position.set(.12*Math.sin(i),.14+.022*i,.15*Math.cos(i));
    fire.add(mesh);
  }
  const flame = new THREE.ShaderMaterial({
    uniforms, transparent:true, blending:THREE.AdditiveBlending, side:THREE.DoubleSide,
    depthWrite:false, forceSinglePass:true,
    vertexShader:`
      varying vec2 v;
      void main(){
        v=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
      }`,
    fragmentShader:`
      varying vec2 v;
      uniform sampler2D u_noise;
      uniform float u_time;
      void main(){
        vec2 p=vec2(v.x-.5,v.y);
        vec2 q=vec2(p.x*6.,p.y*3.-u_time*3.);
        float curl=texture2D(u_noise,q/128.).r-.5;
        float spark=texture2D(u_noise,q*2.8/128.).r;
        float x=p.x+curl*(.14+.19*p.y)-.085*p.y;
        float heat=1.-length(vec2(x*2.7,p.y*1.21))+.32*curl+.18*spark;
        float f=smoothstep(.09,.59,heat);
        gl_FragColor=vec4(vec3(1.55,.12+.72*f*f,.022+.28*pow(f,6.)), .52*f*(1.-smoothstep(.87,1.,p.y)));
      }`
  });
  const plane=new THREE.PlaneGeometry(1.28,1.21);
  for(let i=0;i<4;i++){
    const sheet=new THREE.Mesh(plane,flame);
    sheet.position.y=.65;sheet.rotation.y=i*Math.PI/4;fire.add(sheet);
  }
  const sparks=new THREE.BufferGeometry();
  sparks.setAttribute('position',new THREE.BufferAttribute(new Float32Array(64*3),3));
  const embers=new THREE.Points(sparks,new THREE.ShaderMaterial({
    uniforms,transparent:true,blending:THREE.AdditiveBlending,depthWrite:false,
    vertexShader:`
      uniform float u_time;
      varying float age;
      void main(){
        float i=float(gl_VertexID);
        age=fract(i*.618+u_time*(.35+.08*sin(i)));
        vec3 p=vec3(.24*sin(i*2.3+age*4.)+.41*age*age,.3+age*(1.9+sin(i)),.25*cos(i*.73+age*4.));
        vec4 mv=modelViewMatrix*vec4(p,1.);
        gl_Position=projectionMatrix*mv;
        gl_PointSize=clamp(88./-mv.z,1.,5.);
      }`,
    fragmentShader:`
      varying float age;
      void main(){gl_FragColor=vec4(1.5,.44,.045,1.-age);}
    `
  }));
  embers.frustumCulled=false;
  fire.add(embers);
}
