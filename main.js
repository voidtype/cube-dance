// Cube Dance — browser preview. Loads the REAL cube_dance engine in Pyodide
// (zero edits to the package), renders the LEDs with Three.js, drives reactivity
// from Web Audio, and previews dragged-in audio files or .py effects.

import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { OrbitControls }   from 'three/addons/controls/OrbitControls.js';
import { EffectComposer }  from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass }      from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';

const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.4/full/';
// Cache-bust the engine zip + bridge with this module's own ?v=… (set in index.html),
// so a fresh deploy never serves a stale mix of main.js + engine to a cached browser.
const ASSET_V = new URL(import.meta.url).search || '';
const POS_SCALE = 5.5;     // model metres -> scene units
const [
  {buildPanels,buildBoards,buildBooth,buildClearing,cabinetMaterial,createNotice}, {pulse,bindType,landingMix},
  {createMixer}, {isolatedPlayer}, {createEditor}, {installTimes}, {installActivities,starter},
  {initialRoute,installRoutes}, {makeWalker}
]=await Promise.all(['stage','f1','mixer','isolated','editor','times','activities','routes','walk']
  .map(name=>import('./'+name+'.js'+ASSET_V)));
const player=isolatedPlayer(PYODIDE);
let activities;
const gain = {value:1}, width = {value:1};
const bounce = {value:new THREE.Color()};
let updatePanels, updateBoards, updateClearing, N = 0;

const $ = s => document.querySelector(s);
const prog = $('#prog');
const setProg = m => { prog.textContent = m; };

// ---------------------------------------------------------------- Three.js
setProg('Starting 3D graphics…');
let renderer, canvasMode=false;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true });
  if (!renderer.extensions.has('EXT_color_buffer_float') && !renderer.extensions.has('EXT_color_buffer_half_float')) {
    renderer.dispose();
    throw new Error('WebGL 2 cannot render the floating-point lighting buffer.');
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  // The shared shaders already output display values.
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
} catch (error) {
  console.error('WebGL startup failed',error);
  setProg('Starting the Canvas preview…');
  const {createCanvasRenderer}=await import('./canvas.js'+ASSET_V);
  renderer=createCanvasRenderer();
  canvasMode=true;
  document.body.classList.add('canvas-mode');
}
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(.055,.082,.12);
const camera = new THREE.PerspectiveCamera(58, innerWidth / innerHeight, 0.1, 2000);
camera.position.set(7, 4, 16);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = false;
controls.autoRotate = true; controls.autoRotateSpeed = 0.55;

// --- responsive: a phone gets a touch-first layout (no desktop F1 hardware sim) ---
function isMobile() {
  return matchMedia('(max-width: 760px)').matches || matchMedia('(pointer: coarse)').matches || /[?&]mobile\b/.test(location.search);
}
let MOBILE = isMobile();
function applyMobile() { MOBILE = isMobile(); document.body.classList.toggle('mobile', MOBILE); }
applyMobile();

// --- fit + centre the cube for the current aspect (so it's centred on ANY screen,
//     and pulls back so it never clips on a tall/narrow phone) ---
let _rmax = 1;
function frameCube() {
  const vfov = camera.fov * Math.PI / 180;
  const hfov = 2 * Math.atan(Math.tan(vfov / 2) * camera.aspect);
  const d = _rmax * (camera.aspect < .8 ? .93 : 1.25) / Math.sin(Math.min(vfov, hfov) / 2);   // fit the tighter of the two axes
  camera.position.copy(new THREE.Vector3(0.27, 0.115, 0.95).normalize().multiplyScalar(d));
  controls.update();
}

let composer, bloom={strength:.76};
if (!canvasMode) {
  const target = new THREE.WebGLRenderTarget(innerWidth, innerHeight, {
    type: THREE.HalfFloatType, samples: MOBILE ? 0 : 2
  });
  composer = new EffectComposer(renderer, target);
  composer.setSize(innerWidth, innerHeight);
  composer.addPass(new RenderPass(scene, camera));
  bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), .76, .38, .72);
  // A pure blue or red emitter also blooms. Luminance alone misses both.
  // Keep both passes in the same display-referred space as the shared panel shader.
  bloom.materialHighPassFilter.fragmentShader = `
    uniform sampler2D tDiffuse;
    uniform float luminosityThreshold;
    varying vec2 vUv;
    void main(){
      vec4 source = texture2D(tDiffuse,vUv);
      vec3 c = source.rgb;
      float peak = max(c.r,max(c.g,c.b));
      // A broad white wash has much more energy than a short coloured chase.
      // Keep it from filling the negative space inside the corner crosses.
      float neutral = min(c.r,min(c.g,c.b))/max(.001,peak);
      float gain = mix(1.,.29,smoothstep(.42,.94,neutral));
      float highlight = smoothstep(luminosityThreshold,luminosityThreshold+.38,peak);
      // Only the opaque stump writes a reduced alpha. Additive lights can exceed one.
      // Keep that optical scatter separate from the colour of the paint.
      if (source.a < .99) highlight = 1.30 * source.a;
      gl_FragColor = vec4(min(c,vec3(1.9))*gain*highlight,1.);
    }`;
  composer.addPass(bloom);
}

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  if (inBooth) setDeskView(deskView);
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); composer?.setSize(innerWidth, innerHeight);
  if (controls.autoRotate) frameCube();
  applyMobile();
  if(f1ui)sizeF1();
});

// ---------------------------------------------------------------- the rig: panels, truss, stage
const rig = new THREE.Group(); rig.scale.setScalar(POS_SCALE); scene.add(rig);
rig.add(new THREE.HemisphereLight(0x9fb2d8, 0x3a322c, 1.5));
const keyLight = new THREE.DirectionalLight(0xcfdcff, 1.6); keyLight.position.set(2, 3, 4); rig.add(keyLight);
function buildRig(sc, trussFlat) {
  const inter = new THREE.InterleavedBuffer(trussFlat, 6), tg = new THREE.BufferGeometry();
  tg.setAttribute('position', new THREE.InterleavedBufferAttribute(inter, 3, 0));
  tg.setAttribute('normal', new THREE.InterleavedBufferAttribute(inter, 3, 3));
  rig.add(new THREE.Mesh(tg, new THREE.MeshLambertMaterial({ color: 0x6d7178, side: THREE.DoubleSide })));

  const lam = c => new THREE.MeshLambertMaterial({ color: new THREE.Color(c).convertLinearToSRGB().multiplyScalar(.54) });
  const mats = {
    table: lam(0x565d68), deck: lam(0x4a3d33), strap: lam(0x6d7178),
    speaker: cabinetMaterial(false, bounce), grille: cabinetMaterial(true, bounce)
  };
  const led = new THREE.MeshBasicMaterial({ color: new THREE.Color(.08,.3,.65) });
  for (const b of sc.boxes) {
    const [w, h, d] = b.size, g = new THREE.Group(), r = b.rot;
    let shape;
    if (b.kind === 'speaker' || b.kind === 'grille') shape = new RoundedBoxGeometry(w,h,d,2,.014);
    else shape = new THREE.BoxGeometry(w,h,d);
    g.add(new THREE.Mesh(shape, mats[b.kind]));
    if (b.kind === 'speaker') {
      const dot = new THREE.Mesh(new THREE.CircleGeometry(0.008, 12), led); dot.position.set(0, -h * 0.45, d / 2 + 0.022); g.add(dot);
    }
    g.setRotationFromMatrix(new THREE.Matrix4().set(r[0],r[1],r[2],0, r[3],r[4],r[5],0, r[6],r[7],r[8],0, 0,0,0,1));
    g.position.set(...b.center); rig.add(g);
  }
  booth = buildBooth(rig, BRIDGE, sc, mixer);
}

// ---------------------------------------------------------------- Web Audio
let actx, analyserL, analyserR, splitter, dataL, dataR, band, mixer, booth;
const FFT = 2048;
const WAVE_M = 96;                               // scope samples per channel (-> feat[25..])
const _wL = new Float32Array(WAVE_M), _wR = new Float32Array(WAVE_M);
// downsample an analyser's time-domain signal into dst (the oscilloscope feed)
function waveOf(an, dst) { an.getFloatTimeDomainData(tbuf); const step = tbuf.length / WAVE_M;
  for (let i = 0; i < WAVE_M; i++) dst[i] = tbuf[(i * step) | 0]; }
function ensureAudio() {
  if (actx) return actx;
  actx = new (window.AudioContext || window.webkitAudioContext)();
  splitter = new ChannelSplitterNode(actx, { numberOfOutputs: 2 });
  analyserL = new AnalyserNode(actx, { fftSize: FFT, smoothingTimeConstant: 0.6 });
  analyserR = new AnalyserNode(actx, { fftSize: FFT, smoothingTimeConstant: 0.6 });
  splitter.connect(analyserL, 0); splitter.connect(analyserR, 1);
  dataL = new Float32Array(analyserL.frequencyBinCount);
  dataR = new Float32Array(analyserR.frequencyBinCount);
  band = computeBands(actx.sampleRate, FFT);
  mixer = createMixer(actx,splitter);
  return actx;
}
function computeBands(sr, fft) {
  const binCount = fft / 2, hzPerBin = (sr / 2) / binCount;
  const toBin = hz => Math.max(1, Math.min(binCount - 1, Math.round(hz / hzPerBin)));
  const LO = 30, HI = Math.min(16000, sr * 0.49), edges = [];
  for (let i = 0; i <= 8; i++) edges.push(toBin(LO * Math.pow(HI / LO, i / 8)));
  const buckets = [];
  for (let i = 0; i < 8; i++) buckets.push([edges[i], Math.max(edges[i] + 1, edges[i + 1])]);
  return { binCount, bass: [toBin(20), toBin(250)], mid: [toBin(250), toBin(4000)],
           treble: [toBin(4000), toBin(16000)], buckets };
}
const DB_MIN = -100, DB_MAX = -30;
const dbN = db => isFinite(db) ? Math.min(1, Math.max(0, (db - DB_MIN) / (DB_MAX - DB_MIN))) : 0;
function bandLvl(d, [a, b]) { let s = 0, n = 0; for (let i = a; i < b; i++) { s += dbN(d[i]); n++; } return n ? s/n : 0; }
const tbuf = new Float32Array(FFT);
function rms(an) { an.getFloatTimeDomainData(tbuf); let s = 0; for (let i = 0; i < tbuf.length; i++) s += tbuf[i]*tbuf[i]; return Math.sqrt(s/tbuf.length); }
let prevSpec = null, fluxAvg = 0, fluxVar = 1e-6, lastKick = 0, beatPeriod = 0.5, lastBeat = 0;
function detect(mono, now) {
  let kick = false;
  if (prevSpec) {
    let flux = 0; for (let i = 0; i < mono.length; i++) { const dd = mono[i]-prevSpec[i]; if (dd>0) flux += dd; }
    const a = 0.05, diff = flux - fluxAvg; fluxAvg += a*diff; fluxVar = (1-a)*(fluxVar + a*diff*diff);
    if (flux > fluxAvg + 1.5*Math.sqrt(fluxVar) && (now-lastKick) > 0.12) {
      kick = true; const ioi = now - lastKick; if (ioi>0.25 && ioi<1.0) beatPeriod += 0.2*(ioi-beatPeriod);
      lastKick = now; lastBeat = now;
    }
  } else prevSpec = new Float32Array(mono.length);
  prevSpec.set(mono);
  let beat = ((now - lastBeat) / beatPeriod) % 1; if (beat < 0) beat += 1;
  return { kick, beat };
}
const ZERO = { level:0,bass:0,mid:0,treble:0,bass_l:0,bass_r:0,buckets_l:new Float32Array(8),buckets_r:new Float32Array(8),beat:0,kick:false,waveL:new Float32Array(WAVE_M),waveR:new Float32Array(WAVE_M) };
function analyse() {
  if (!actx || actx.state !== 'running') return ZERO;
  analyserL.getFloatFrequencyData(dataL); analyserR.getFloatFrequencyData(dataR);
  const bl = bandLvl(dataL, band.bass), br = bandLvl(dataR, band.bass);
  const buckets_l = new Float32Array(8), buckets_r = new Float32Array(8);
  for (let i = 0; i < 8; i++) { buckets_l[i] = bandLvl(dataL, band.buckets[i]); buckets_r[i] = bandLvl(dataR, band.buckets[i]); }
  const mono = new Float32Array(band.binCount);
  for (let i = 0; i < band.binCount; i++) mono[i] = (dbN(dataL[i]) + dbN(dataR[i])) * 0.5;
  const { kick, beat } = detect(mono, actx.currentTime);
  waveOf(analyserL, _wL); waveOf(analyserR, _wR);   // the real stereo waveform -> scope
  return {
    level: (rms(analyserL)+rms(analyserR))*0.5, bass: (bl+br)*0.5,
    mid: (bandLvl(dataL,band.mid)+bandLvl(dataR,band.mid))*0.5,
    treble: (bandLvl(dataL,band.treble)+bandLvl(dataR,band.treble))*0.5,
    bass_l: bl, bass_r: br, buckets_l, buckets_r, beat, kick, waveL: _wL, waveR: _wR,
  };
}
// ---------------------------------------------------------------- Pyodide bridge
let pyodide, BRIDGE, featProxy, studioPixels, feat = new Float32Array(25 + 2 * WAVE_M);

// A gentle synthetic beat so the cube is ALWAYS alive — on load, and any time no
// real audio is playing. Real audio takes over the moment a track starts.
function synthFeatures(t) {
  const b = (t * 1.9) % 1;                       // ~114 bpm
  const env = Math.exp(-b / 0.15) + 0.18;        // pulse with a floor (sparsity comes from the fx, not a strobe)
  const sweep = 0.5 + 0.5 * Math.sin(t * 0.25);
  const bl = new Float32Array(8), br = new Float32Array(8);
  const ctr = (0.5 + 0.5 * Math.sin(t * 0.33)) * 7;   // a spectral PEAK sweeping the buckets
  for (let i = 0; i < 8; i++) {                  // bright near the peak, OFF far from it -> sparse
    bl[i] = Math.min(1, Math.max(0, 1 - Math.abs(i - ctr) * 0.75) * (0.25 + 0.85 * env));
    br[i] = Math.min(1, Math.max(0, 1 - Math.abs(i - (ctr - 1)) * 0.75) * (0.25 + 0.85 * env));
  }
  const bass = Math.min(1, 0.12 + 0.9 * env);    // pulses toward 0 between beats -> corners breathe off
  for (let i = 0; i < WAVE_M; i++) {             // a synthetic wave so the scope lives pre-audio
    const ph = (i / WAVE_M) * Math.PI * 6 + t * 6;
    _wL[i] = Math.sin(ph) * (0.2 + 0.6 * env);
    _wR[i] = Math.sin(ph + 0.6) * (0.2 + 0.6 * env) * 0.9;
  }
  return { level: Math.min(1, 0.15 + 0.55 * env), bass, mid: (0.2 + 0.4 * sweep) * env,
    treble: (0.2 + 0.35 * (1 - sweep)) * env, bass_l: bass, bass_r: bass * 0.9,
    buckets_l: bl, buckets_r: br, beat: b, kick: b < 0.04, waveL: _wL, waveR: _wR };
}

// The INTRO idle: a calm, silent, slowly-drifting glow (no beat) — a clearly-lit
// cube that reads as one wireframe, just serene rather than dancing.
function idleFeatures(t) {
  const bl = new Float32Array(8), br = new Float32Array(8);
  const ctr = (0.5 + 0.5 * Math.sin(t * 0.12)) * 7;       // a very slow spectral drift
  for (let i = 0; i < 8; i++) {
    bl[i] = Math.max(0, 1 - Math.abs(i - ctr) * 0.62) * 0.8;
    br[i] = Math.max(0, 1 - Math.abs(i - (ctr - 0.7)) * 0.62) * 0.72;
  }
  for (let i = 0; i < WAVE_M; i++) { _wL[i] = Math.sin(i * 0.25 + t * 1.1) * 0.18; _wR[i] = _wL[i] * 0.9; }
  return { level: 0.3, bass: 0.42, mid: 0.22, treble: 0.12, bass_l: 0.42, bass_r: 0.38,
    buckets_l: bl, buckets_r: br, beat: 0, kick: false, waveL: _wL, waveR: _wR };
}

let STATE = 'boot';   // boot -> intro -> listening -> playing  (drives the landing experience)
const toObj = p => { const o = p.toJs({ dict_converter: Object.fromEntries }); p.destroy(); return o; };

async function bootPython() {
  setProg('Loading the Python runtime…');
  const { loadPyodide } = await import(PYODIDE + 'pyodide.mjs');
  pyodide = await loadPyodide({ indexURL: PYODIDE });
  setProg('Loading the maths libraries…');
  await pyodide.loadPackage(['numpy', 'scipy']);
  setProg('Downloading the cube engine…');
  const zip = await (await fetch('./cube_dance.zip' + ASSET_V)).arrayBuffer();
  await pyodide.unpackArchive(zip, 'zip');           // -> /home/pyodide/cube_dance (on sys.path)
  setProg('Building the stage and lights…');
  const src = await (await fetch('./bridge.py' + ASSET_V)).text();
  pyodide.FS.writeFile('bridge.py', src);
  const mod = pyodide.pyimport('bridge');
  BRIDGE = mod.BRIDGE;
  featProxy = BRIDGE.feat;
  studioPixels = BRIDGE.studio_rgb;
  window.__py = pyodide; window.__bridge = BRIDGE;   // debug handles
  // geometry
  const sc = JSON.parse(BRIDGE.scene_json());
  N = BRIDGE.n;
  site=sc;
  _rmax = sc.radius * POS_SCALE * 1.12;
  frameCube();
  if (canvasMode) {
    controls.enablePan=false;
    controls.minDistance=_rmax*1.1;
    renderer.attach(BRIDGE,POS_SCALE);
    activities=installActivities({});
    if (sc.board) installTimes(createNotice(),BRIDGE);
    return;
  }
  sc.shaders = JSON.parse(BRIDGE.shaders());
  const hp=BRIDGE.heights(), hv=hp.getBuffer('f32');
  walker=makeWalker(rig,camera,POS_SCALE,sc,new Float32Array(hv.data));
  hv.release();hp.destroy();
  if(!sc.stump) $('#btn-stump').hidden=true;
  const deck = sc.boxes.find(b => b.kind === 'deck');
  const table = sc.boxes.find(b => b.name === 'DJ table');
  if (!table || !deck) $('#btn-dj').hidden = true;
  updatePanels = buildPanels(rig, BRIDGE, sc, gain, width);
  if (sc.boards) updateBoards = buildBoards(rig, BRIDGE, sc, gain);
  updateClearing = buildClearing(rig, BRIDGE, sc, POS_SCALE, camera);
  // Move the visitor before showing the overlay. Closing it, including via
  // Escape, reveals the world at the destination without restarting orbit.
  function arrive(point,yaw,width,minDistance){
    view('walk',false);
    walker.face(point,yaw,width,minDistance);
  }
  activities=installActivities({
    rig, sc, canvas:renderer.domElement, camera, controls, scale:POS_SCALE,
    walking:()=>walking, arrive, pause:()=>walker.show(false),
    resume:()=>{if(walking)walker.show(true);},
    studio:()=>openEditor(undefined,true)
  });
  if (sc.notice) installTimes(sc.notice, BRIDGE, renderer.domElement, camera, new THREE.Raycaster(), () => {
    const {x,y,z,centre,yaw,width}=sc.board;
    arrive(new THREE.Vector3(x,y+centre+.12,z),yaw,width,2.8);
  });
  const tp = BRIDGE.truss(), tb = tp.getBuffer('f32'); buildRig(sc, new Float32Array(tb.data)); tb.release(); tp.destroy();
}

// ---------------------------------------------------------------- controller UI
const perDeck = new Map();
let focus = 0, colourPage = false, previousErrors = '';
const hex = rgb => '#' + rgb.map(x => x.toString(16).padStart(2,'0')).join('');
// The lighting deck carrying Studio stays fixed while the operator focuses
// another F1 column or changes either audio transport.
let studioDeck=0, studioName='', activeSchema=null;
const onStudio=i=>!!player.schema && i===studioDeck;
function studioLevel() {
  const level=f1fader[studioDeck];
  $('#ed-deck').value=studioDeck;
  $('#ed-level').value=level;
  $('#ed-volume').textContent=level<=.005?'Muted':Math.round(level*100)+'%';
  $('#ed-base').textContent=player.schema?'· Live':'';
}
function surfaceSchema(base) {
  if (!player.schema) return base;
  const decks=base.decks.slice();
  decks[studioDeck]=studioName;
  return {...base,decks,...(base.deck===studioDeck ? {...player.schema,name:studioName} : {})};
}
function updateStudioDeck() {
  activeSchema=player.schema;
  studioLevel();
  buildControls(toObj(BRIDGE.schema()));
  refreshList();
  $('#preset').value=onStudio(focus)?'@studio':cur.name;
}
function stopStudio() {
  player.stop();
  if (activeSchema) updateStudioDeck();
}
function bindPad(el,deck,row) {
  let owner, remote;
  function release() {
    if (owner != null) {
      if (remote) player.control('release',0,row);
      else BRIDGE.release(owner,row);
    }
    owner = null;
  }
  function press() {
    if (owner != null) return;
    owner = deck();
    pulse(f1ui.pads[4*row+owner]);
    if (colourPage) f1ui.type.used();
    else if (owner===focus) pulse($('#pads').children[row]);
    remote=onStudio(colourPage ? focus : owner);
    if (remote) player.control('press',colourPage?owner:0,row,colourPage);
    else BRIDGE.press(owner,row);
    if (colourPage) {
      if (!remote) refreshSwatches(toObj(BRIDGE.schema()));
      renderLights();
    }
  }
  el.addEventListener('pointerdown',e=>{
    if (e.button !== 0) return;
    el.setPointerCapture(e.pointerId);
    press();
  });
  for(const type of ['pointerup','pointercancel','lostpointercapture','blur']) el.addEventListener(type,release);
  el.addEventListener('keydown',e=>{
    if(e.key===' '||e.key==='Enter'){e.preventDefault();if(!e.repeat)press();}
  });
  el.addEventListener('keyup',e=>{if(e.key===' '||e.key==='Enter')release();});
  return {press,release};
}
function refreshSwatches(schema) {
  const tray=$('#swatches');
  tray.replaceChildren();
  schema.swatches.forEach(([name,rgb],i)=>{
    const label=document.createElement('label'), chip=document.createElement('input');
    chip.type='color'; chip.value=hex(rgb); chip.setAttribute('aria-label',name+' colour');
    chip.oninput=()=>{
      if (onStudio(focus)) player.control('assign',i,chip.value);
      else BRIDGE.assign(i,chip.value);
      renderLights();
    };
    label.append(chip,name);
    tray.append(label);
  });
}
function changeKnob(i,v) {
  const k=curSchema.knobs[i];
  if(!k)return;
  k.value=v;
  const node=$('#knobs').children[i];
  node.querySelector('input').value=v;
  node.querySelector('output').textContent=(k.low+v*(k.high-k.low)).toFixed(2);
  if(i<4)setKnob(i,v);
  if (onStudio(focus)) player.control('knob',i,v);
  else BRIDGE.set_knob(i,v);
}
function showLevel(value) {
  $('#deck-volume').value=value;
  $('#curtag').textContent='Deck '+(focus+1)+' · '+(value<=.005?'Muted · raise level':N.toLocaleString()+' px');
}
function buildControls(schema) {
  const err = $('#err');
  if (!schema.ok) { err.style.display='block'; err.textContent=schema.error; $('#preset').value=cur.name; return; }
  err.style.display='none';
  schema=surfaceSchema(schema);
  curSchema=schema;
  focus=schema.deck;
  $('#curname').textContent=schema.name;
  const nav=$('#program-decks');
  nav.replaceChildren();
  schema.decks.forEach((name,i)=>{
    const b=document.createElement('button');
    b.textContent=(i+1)+' '+name;b.title='Select deck '+(i+1)+', '+name;
    b.setAttribute('aria-pressed',i===focus);
    b.onclick=()=>pressSelector(i);
    nav.appendChild(b);
  });
  showLevel(schema.volumes[focus]);
  const kw=$('#knobs'); kw.replaceChildren();
  schema.knobs.forEach((k,i)=>{
    const d=document.createElement('div'); d.className='knob';
    d.innerHTML='<div class="k"><span></span><output></output></div><input type="range" min="0" max="1" step="0.001">';
    d.querySelector('span').textContent=k.label;
    const inp=d.querySelector('input');
    inp.setAttribute('aria-label',k.label);
    inp.oninput=()=>changeKnob(i,+inp.value);
    kw.append(d);changeKnob(i,k.value);
  });
  refreshSwatches(schema);
  const pw=$('#pads');pw.replaceChildren();
  schema.triggers.forEach((t,i)=>{
    const b=document.createElement('button');
    b.className='pad'+(t.hold?' hold':'');
    b.textContent=t.label; b.title=t.label+(t.hold?' · hold':'');
    b.style.background=hex(t.color);
    bindPad(b,()=>schema.deck,i);
    pw.append(b);
  });
  if(f1ui)updateF1(schema);
}
function selectDeck(i) {
  if(i===focus)return;
  perDeck.set(focus,cur);
  const schema=toObj(BRIDGE.select(i));
  cur=perDeck.get(i) || {name:schema.name,source:BRIDGE.preset_source(schema.name),isUser:false};
  buildControls(schema);
  $('#preset').value=onStudio(focus)?'@studio':cur.name;
}
function pressSelector(deck) {
  selectDeck(deck);
  pulse(f1ui.selectors[deck]);
  pulse($('#program-decks').children[deck]);
}
function setPage(on) {
  BRIDGE.page(on);
  player.control('page',on);
  colourPage=on;
  $('#pads').hidden=on;
  f1ui.btn.TYPE.classList.toggle('painting',on);
  f1ui.hint.textContent=on?'Top row selects · lower rows paint':'Tap TYPE for mono · hold & drag for colour';
  renderLights();
}
function renderLights() {
  if(!f1ui)return;
  const [cells,errors]=JSON.parse(BRIDGE.feedback());
  if (player.lights && !f1ui.btnOn.CAPTURE) {
    if (colourPage && onStudio(focus)) {
      cells.splice(0,16,...player.lights);
    } else if (!colourPage) {
      for(let i=0;i<16;i+=4) cells[i+studioDeck]=player.lights[i];
    }
  }
  cells.forEach(([label,rgb,selected],i)=>{
    const el=f1ui.pads[i];
    const colour=hex(rgb);
    const key=label+colour+selected;
    if(el.dataset.state!==key){
      el.dataset.state=key;
      el.textContent=label;
      el.style.background=colour;
      el.style.color=(rgb[0]*.3+rgb[1]*.6+rgb[2]*.1)>126?'#090916':'#fff';
      el.classList.toggle('selected',selected);
      el.setAttribute('aria-label',(colourPage?(i<4?'Target ':'Apply '):'Deck '+(i%4+1)+' ')+(label||'empty'));
    }
    if(!colourPage && i%4===focus && label){
      const b=$('#pads').children[Math.floor(i/4)];
      if(b && b.dataset.state!==key){b.dataset.state=key;b.style.background=colour;b.style.color=el.style.color;}
    }
  });
  const error=errors.filter(Boolean).join(' · ');
  if(error!==previousErrors){
    previousErrors=error;
    if(error){
      errors.forEach((e,i)=>{if(e)perDeck.delete(i);});
      const schema=toObj(BRIDGE.schema());
      if(errors[focus]){
        editor.runtimeError(errors[focus]);
        cur={name:schema.name,source:userFx[schema.name]||BRIDGE.preset_source(schema.name),isUser:schema.name in userFx};
        $('#preset').value=cur.name;
      }
      buildControls(schema);
      $('#err').style.display='block';$('#err').textContent=error;
    }
  }
}
// effect state + the saved-effects ("your effects") library
let cur = { name: '', source: '', isUser: false };
let BUILTIN = [];
const userFx = Object.create(null);
function opt(v) { const o = document.createElement('option'); o.value = o.textContent = v; return o; }
function uniqueName(base) {
  base = (base || 'effect').replace(/\s*\(edit\)$/, '').trim() || 'effect';
  const taken = n => BUILTIN.includes(n) || (n in userFx);
  if (!taken(base)) return base;
  let i = 2; while (taken(base + ' ' + i)) i++; return base + ' ' + i;
}
function refreshList() {
  const sel = $('#preset'), val = sel.value; sel.innerHTML = '';
  if (player.schema) {
    const live=opt('@studio');
    live.textContent='Studio · '+studioName;
    live.disabled=true;
    sel.append(live);
  }
  BUILTIN.forEach(n => sel.appendChild(opt(n)));
  const names = Object.keys(userFx);
  if (names.length) {
    const g = document.createElement('optgroup'); g.label = '— your effects —';
    names.forEach(n => g.appendChild(opt(n))); sel.appendChild(g);
  }
  if ([...sel.options].some(o => o.value === val)) sel.value = val;
}
function persist() { try { localStorage.setItem('cubeUserFx', JSON.stringify(userFx)); } catch (_) {} }
function addUserFx(name, src) { userFx[name] = src; refreshList(); persist(); }

function loadPreset(name) {
  const sc=toObj(BRIDGE.load(name));
  if(sc.ok && onStudio(focus)) stopStudio();
  buildControls(sc);if(!sc.ok)return;
  cur = { name, source: BRIDGE.preset_source(name) || '', isUser: false };
  $('#preset').value = name;
}
function loadUser(name) {
  const src = userFx[name]; if (src == null) return;
  const sc=toObj(BRIDGE.load_code(src,name));
  if(sc.ok && onStudio(focus)) stopStudio();
  buildControls(sc);if(!sc.ok)return;
  cur = { name, source: src, isUser: true };
  $('#preset').value = name;
}
function fillPresetSelect() {
  BUILTIN = toObj(BRIDGE.preset_list());
  try { Object.assign(userFx, JSON.parse(localStorage.getItem('cubeUserFx') || '{}')); } catch (_) {}
  refreshList();
  $('#preset').addEventListener('change', e => { const n = e.target.value; (n in userFx) ? loadUser(n) : loadPreset(n); });
}

// ---------------------------------------------------------------- drag & drop
function installDnD() {
  const body = document.body, stop = e => { e.preventDefault(); e.stopPropagation(); };
  ['dragenter','dragover'].forEach(ev => body.addEventListener(ev, e => { stop(e); e.dataTransfer.dropEffect='copy'; body.classList.add('drag'); }));
  ['dragleave','drop'].forEach(ev => body.addEventListener(ev, e => { stop(e); body.classList.remove('drag'); }));
  body.addEventListener('drop', async e => {
    stop(e);
    if(activities?.busy || $('#times')?.open)return;
    const f = e.dataTransfer.files && e.dataTransfer.files[0]; if (!f) return;
    if (/\.py$/i.test(f.name)) {
      const src = await f.text();
      const name = uniqueName(f.name.replace(/\.py$/i, ''));
      openEditor({source:src, name, fresh:true});
    } else if (/^audio\//.test(f.type) || /\.(mp3|wav|flac|ogg|m4a|aac|aiff)$/i.test(f.name)) {
      await mixer.drop(f, e.target.closest('.deck'));
    }
  });
}

// ---------------------------------------------------------------- toolbar + python editor
function download(filename, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/x-python' }));
  const a = document.createElement('a'); a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 100);
}
function layoutEditor() {
  const box = $('#editor').getBoundingClientRect();
  const below = box.width > 0 && box.left < 1;
  const w = Math.round(below ? innerWidth : innerWidth - box.width);
  const h = Math.round(below ? innerHeight - box.height : innerHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  composer?.setSize(w, h);
  frameCube();
}
addEventListener('resize', () => {
  if ($('#editor').classList.contains('show')) layoutEditor();
});
const editor = createEditor({
  download, layout:layoutEditor,
  preview(source,result) {
    const title=$('#ed-name').value.trim() || 'Studio';
    player.start(source,N*3,site.left.length*3,message=>{
      if (!message) {
        studioName=title;
        player.control('page',colourPage);
        for (const [btn,flag] of Object.entries(flags)) {
          if (f1ui.btnOn[btn] && flag!=='sync_pulse' && flag!=='blackout') player.control('flag',flag,true);
        }
        updateStudioDeck();
      } else if (!player.schema) updateStudioDeck();
      result(message,!!player.schema);
    });
  },
  warm:()=>player.warm(N*3,site.left.length*3),
  stopPreview: stopStudio,
  previewActive:()=>!!player.schema,
  changeTool(tool) {
    if (tool==='decks') mixer.open();
    sizeF1();
  },
  run(src, requested, save, draftKey) {
    selectDeck(studioDeck);
    const name = save ? uniqueName(requested || cur.name) : cur.name;
    const sc = toObj(BRIDGE.load_code(src, save ? name : (requested || name) + ' (edit)'));
    if (!sc.ok) return sc;
    if (save) addUserFx(name, src);
    cur = { name, source:src, isUser:true, draftKey:save ? null : draftKey };
    buildControls(sc);
    $('#preset').value = name;
    return {ok:true, name, muted:sc.volumes[sc.deck] <= .005};
  }
});
function soloVisual(deck) {
  player.control('cancel');
  studioDeck=deck;
  for (let i=0;i<4;i++) setFader(i,Number(i===deck));
  selectDeck(deck);
  updateStudioDeck();
}
function openEditor(seed,studio=false) {
  if (walking || inBooth || document.body.matches('.at-stump,.at-fire')) view('outside');
  // Snapshot the chosen preset before changing focus. A user can edit deck
  // three, for example, without accidentally opening deck one's source.
  const draft={
    base:cur.name, draftKey:studio?'studio:starter':cur.draftKey,
    seeded:!!seed, fresh:seed?.fresh, guided:studio || (seed && !seed.fresh),
    name:studio?'My visual':seed?.name || uniqueName(cur.name), source:studio?starter:seed?.source ?? cur.source ?? '',
    trigger:seed?.trigger || '', goal:seed?.goal || ''
  };
  const movePreset=!studio && !seed && focus!==0 && BUILTIN.includes(cur.name);
  soloVisual(0);
  if (movePreset) loadPreset(draft.base);
  editor.open(draft);
}
let inBooth = false, walking = false, drag, walker, site, lastFrame = 0;
const eye = new THREE.Vector3();
let deskView=0;
const views=[...document.querySelectorAll('#desk-views button')];
function setDeskView(index){
  if(canvasMode)index=4;
  deskView=index;
  landing=0;
  views.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
  document.body.classList.toggle('mix-panel',index===4);
  if(canvasMode)return;
  const table=site.boxes.find(b=>b.name==='DJ table');
  const close=index>=1 && index<=3;
  const offset=index===1?site.booth.centres[0]:index===3?site.booth.centres[1]:0;
  // Clear the navigation at the bottom and leave enough room for the front lip.
  const pitch=close ? 1.38 : index===4 ? .41 : 1.03;
  const distance=close ? .64 : .84;
  camera.position.set(-offset/1000,table.center[1]+table.size[1]/2+.085+distance*Math.sin(pitch),
                      table.center[2]-distance*Math.cos(pitch)).multiplyScalar(POS_SCALE);
  camera.rotation.set(-pitch,Math.PI,0,'YXZ');
  const halfHeight=close?Math.max(.30,.23/camera.aspect):Math.max(.34,.68/camera.aspect);
  camera.fov=index===4?86:THREE.MathUtils.radToDeg(2*Math.atan(halfHeight/distance));
  camera.updateProjectionMatrix();
}
views.forEach((b,i)=>b.onclick=()=>setDeskView(i));
function spin(on) {
  controls.autoRotate=on;
  if(on) controls.target.set(0,0,0);
  $('#btn-orbit').setAttribute('aria-pressed',String(on));
  $('#btn-orbit').textContent=on?'Pause orbit':'Auto orbit';
}
controls.addEventListener('start',()=>spin(false));
let fromWalk=false, landing=0;
// Walking looks around with the bare mouse, like a game. Browsers that refuse to hold
// the pointer (and touch screens) still get drag-to-look.
const looking=()=>document.pointerLockElement===renderer.domElement;
function mouseDenied(){
  if(walking && !looking())$('#walk-hint .free').textContent='Mouse lock unavailable · drag to look or click to retry';
}
document.addEventListener('pointerlockerror',mouseDenied);
function holdMouse() {
  if(matchMedia("(pointer:coarse)").matches||looking())return;
  if(!renderer.domElement.requestPointerLock)return mouseDenied();
  try { renderer.domElement.requestPointerLock()?.catch?.(mouseDenied); } catch(_) { mouseDenied(); }
}
function jumpToDecks(){
  view(inBooth?(fromWalk?'walk':'outside'):'booth');
}
function view(mode,capture=true) {
  booth?.cancel();
  if(mode==='booth')fromWalk=walking;
  landing=0;
  const fromStump=document.body.classList.contains('at-stump');
  const fromFire=document.body.classList.contains('at-fire');
  walking=mode==='walk'; inBooth=mode==='booth';
  controls.enabled=!walking&&!inBooth;
  spin(mode==='orbit');
  walker?.show(walking);
  drag=null;
  if(walking&&capture)holdMouse(); else if(looking())document.exitPointerLock();
  document.body.classList.toggle('booth',inBooth);
  document.body.classList.toggle('walking',walking);
  document.body.classList.toggle('at-stump',mode==='stump');
  document.body.classList.toggle('at-fire',mode==='fire');
  $('#btn-walk').textContent=walking?'Exit walk':'Walk';
  $('#btn-dj').textContent=inBooth?(fromWalk?'Step down':'Outside view'):(walking?'Jump to decks · E':'DJ decks');
  $('#btn-stump').textContent=mode==='stump'?'Cube':'Stumpy';
  $('#btn-dj').setAttribute('aria-pressed',String(inBooth));
  camera.fov=walking?74:58;
  camera.updateProjectionMatrix();
  if(inBooth) {
    mixer.open();
    setDeskView(0);
    if(fromWalk && !matchMedia('(prefers-reduced-motion: reduce)').matches)landing=performance.now();
    eye.copy(camera.position);
  } else if(walking&&fromFire) {
    const [x,z]=site.fire;
    walker.visit(x+1.5,z-3.3,Math.atan2(1.5,-3.3));
  } else if(mode==='fire') {
    const [x,z]=site.fire;
    controls.target.set(x,site.fireY+.63,z).multiplyScalar(POS_SCALE);
    camera.position.copy(controls.target).add(new THREE.Vector3(1.5,1.05,-3.3).multiplyScalar(POS_SCALE));
    controls.update();
  } else if(mode==='stump' || (walking && fromStump)) {
    const [x,z]=site.stump.position, [fx,fz]=site.stump.faces;
    const yaw=Math.atan2(fx-x,fz-z);
    if(walking) walker.visit(x+4.2*Math.sin(yaw),z+4.2*Math.cos(yaw),yaw);
    else {
      controls.target.set(x,site.stumpY+1.42,z).multiplyScalar(POS_SCALE);
      const d=POS_SCALE*Math.max(4.6,4.3/camera.aspect);
      camera.position.copy(controls.target).add(new THREE.Vector3(d*Math.sin(yaw),.08,d*Math.cos(yaw)));
      controls.update();
    }
  } else if(!walking) {
    controls.target.set(0,0,0);
    frameCube();
  }
}
function installToolbar() {
  const lens = [v=>gain.value=v,v=>bloom.strength=v,v=>width.value=v,v=>controls.autoRotateSpeed=v];
  document.querySelectorAll('#lens input').forEach((input,i)=>{
    input.oninput=()=>lens[i](+input.value);
  });
  $('#btn-orbit').onclick=()=>controls.autoRotate?spin(false):view('orbit');
  $('#btn-walk').onclick=()=>view(walking?'outside':'walk');
  $('#btn-stump').onclick=()=>view(document.body.classList.contains('at-stump')?'outside':'stump');
  $('#btn-dj').onclick=jumpToDecks;
  $('#mix-centre').onclick=()=>mixer.fade(.5);
  const moveKeys=['KeyW','KeyA','KeyS','KeyD','ArrowLeft','ArrowRight','ArrowUp','ArrowDown'];
  $('#jump').onclick=()=>walker.jump();
  const stick=$('#stick');
  let steering=null;
  function release() {
    walker?.stop();
    drag=null;
    steering=null;
    stick.firstChild.style.transform='';
  }
  const editing=e=>e.target.isContentEditable || e.target.closest?.('input,textarea,select');
  // macOS can suppress letter keyup while Command is held. After an interruption
  // only a fresh press may start moving, even if the OS keeps repeating a key.
  addEventListener('keydown',e=>{
    if(document.querySelector('dialog[open]') || activities?.busy)return;
    if(inBooth && (e.code==='Escape'||(e.code==='KeyE'&&!e.repeat&&!e.metaKey&&!e.ctrlKey&&!e.altKey))){
      e.preventDefault();jumpToDecks();return;
    }
    if(e.altKey||e.ctrlKey||e.metaKey||editing(e)) return release();
    if(STATE!=='playing'||$('#editor').classList.contains('show'))return;
    if(!canvasMode && e.code==='KeyF' && !e.repeat && activities?.visit()){e.preventDefault();return;}
    if(e.code==='KeyT' && !e.repeat && !$('#btn-times').hidden){
      e.preventDefault();
      $('#btn-times').click();
      return;
    }
    if(e.code==='KeyE' && !e.repeat && !$('#btn-dj').hidden){jumpToDecks();return;}
    if(canvasMode)return;
    if(e.code==='Escape' && walking)view('outside');
    if(e.code==='Space' && !inBooth && (walking || !e.target.closest?.('button'))){
      e.preventDefault();
      if(e.repeat)return;
      if(!walking)view('walk');
      walker.jump();
      return;
    }
    if(!moveKeys.includes(e.code))return;
    e.preventDefault();
    if(e.repeat)return;
    if(!walking)view('walk');
    if(e.shiftKey)walker.keys.add('Shift');
    walker.keys.add(e.code);
  },true);
  addEventListener('keyup',e=>{
    if(e.key==='Meta'||e.key==='Control'||e.key==='Alt')return release();
    walker?.keys.delete(e.code);
  },true);
  for(const type of ['keydown','keyup','pointerdown','pointermove']) {
    addEventListener(type,e=>{
      if(walking && e.shiftKey)walker.keys.add('Shift');
      else walker?.keys.delete('Shift');
    },true);
  }
  for(const type of ['blur','pagehide','contextmenu','pointercancel'])addEventListener(type,release);
  addEventListener('focusin',e=>{if(editing(e))release();});
  document.addEventListener('visibilitychange',release);
  const canvas=renderer.domElement;
  document.addEventListener('pointerlockchange',()=>{
    if(!looking())release(); else drag=null;
    document.body.classList.toggle('looking',looking());
    if(looking())$('#walk-hint .free').textContent='Click to lock the mouse';
    if(looking()&&!walking)document.exitPointerLock();
  });
  document.addEventListener('mousemove',e=>{
    if(!walking||!looking())return;
    if(Math.abs(e.movementX)>300||Math.abs(e.movementY)>300)return;   // some browsers report a jump on entry
    walker.look(e.movementX*.0023,e.movementY*.0023);
  });
  canvas.addEventListener('pointerdown',e=>{
    if(canvasMode||(!inBooth&&!walking)||looking())return;
    try { canvas.setPointerCapture(e.pointerId); } catch(_) {}
    if(inBooth && booth?.press(e,camera))return;
    drag={id:e.pointerId,x:e.clientX,y:e.clientY};
  });
  canvas.addEventListener('click',()=>{if(walking)holdMouse();});   // after any drag: capture and lock can't overlap
  canvas.addEventListener('pointermove',e=>{
    if(inBooth && booth?.move(e,camera))return;
    if(drag?.id!==e.pointerId)return;
    const k=3/innerHeight, right=(e.clientX-drag.x)*k, down=(e.clientY-drag.y)*k;
    drag.x=e.clientX; drag.y=e.clientY;
    if(walking)walker.look(right,down);
    else camera.rotation.set(THREE.MathUtils.clamp(camera.rotation.x-down,-1.4,1.4),camera.rotation.y-right,0,'YXZ');
  });
  for(const type of ['lostpointercapture','pointerup','pointercancel'])canvas.addEventListener(type,e=>{
    booth?.release(e.pointerId,e.type);
    if(drag?.id===e.pointerId)drag=null;
  });
  function steer(e) {
    const rect=stick.getBoundingClientRect();
    walker.stick.set((e.clientX-rect.left-52)/34,(rect.top+52-e.clientY)/34).clampLength(0,1);
    stick.firstChild.style.transform=`translate(${walker.stick.x*34}px,${-walker.stick.y*34}px)`;
  }
  stick.onpointerdown=e=>{steering=e.pointerId;stick.setPointerCapture(steering);steer(e);};
  stick.onpointermove=e=>{if(steering===e.pointerId && e.buttons)steer(e);};
  stick.onpointerup=stick.onpointercancel=stick.onlostpointercapture=e=>{
    if(steering!==e.pointerId)return;
    steering=null;
    walker.stick.set(0,0);
    stick.firstChild.style.transform='';
  };
  $('#btn-controls').addEventListener('click', () => {
    const p = $('#panel'), b = $('#btn-controls'), show = !p.classList.contains('show');
    p.classList.toggle('show', show); b.classList.toggle('active', show);
  });
  $('#btn-f1').addEventListener('click', () => {
    if(MOBILE&&document.body.classList.contains('f1-view'))return applyRoute('play');
    f1ui.type.cancel();
    const f = $('#f1'), b = $('#btn-f1'), show = !f.classList.contains('show');
    f.classList.toggle('show', show); b.classList.toggle('active', show);
  });
  $('#btn-edit').onclick=()=>openEditor(undefined,true);
  $('#ed-deck').onchange=e=>soloVisual(+e.target.value);
  $('#ed-level').oninput=e=>setFader(studioDeck,+e.target.value);
  $('#ed-focus').onclick=()=>selectDeck(studioDeck);
  $('#ed-unload').onclick=()=>{
    stopStudio();
    $('#ed-status').textContent='Studio layer off. Run or request a new version to bring it back.';
  };
  $('#edit-preset').onclick=()=>openEditor(undefined,onStudio(focus));
  $('#sheet-grip').addEventListener('click', () => $('#panel').classList.toggle('expanded'));  // mobile sheet peek/expand
}

// ---------------------------------------------------------------- simulated Traktor F1
const F1L = {
  W: 360, H: 880, knobsX: [54, 142, 230, 318], knobY: 118, knobR: 34,
  faderTop: 180, faderBot: 344, faderHW: 12,
  buttons: { SYNC:[14,372,98,408], QUANT:[104,372,188,408], CAPTURE:[194,372,278,408],
    SHIFT:[10,420,70,456], REVERSE:[76,420,138,456], TYPE:[144,420,206,456], SIZE:[212,420,274,456], BROWSE:[280,420,346,456] },
  display:[282,364,324,406], encX:343, encY:385, encR:14, pads:[16,474,344,812], stop:[16,822,344,858],
  btnColor:{SYNC:[240,120,20],QUANT:[240,120,20],CAPTURE:[240,120,20],SHIFT:[220,220,225],REVERSE:[240,120,20],TYPE:[240,120,20],SIZE:[240,120,20],BROWSE:[40,90,230]},
};
let F1S = 0.55, f1ui = null, curSchema = null;
const f1knob = [0,0,0,0], f1fader = [1,0,0,0];
const flags={SYNC:'sync_pulse',QUANT:'quant',CAPTURE:'blackout',SHIFT:'freeze',REVERSE:'reverse',TYPE:'mono',SIZE:'size_boost'};
const fpx = v => v + 'px';   // natural panel coords; the whole #f1 is CSS-scaled by F1S

function setKnob(i, v) { f1knob[i] = v; if (f1ui) f1ui.inds[i].style.transform = `rotate(${-135 + 270 * v}deg)`; }
function setFader(i, v) { f1fader[i] = v; const f = f1ui.faders[i];
  f.th.style.top = ((1 - v) * (F1L.faderBot - F1L.faderTop) - 7) + 'px'; BRIDGE.volume(i,v); if(i===focus)showLevel(v); if(i===studioDeck)studioLevel(); }
function allEffects() { return [...BUILTIN, ...Object.keys(userFx)]; }
function cycleEffect(d) {
  if (colourPage) {
    if (onStudio(focus)) player.control('target',d);
    else BRIDGE.target_step(d);
    renderLights();
    return;
  }
  const a=allEffects(), i=(a.indexOf(cur.name)+d+a.length)%a.length;
  (a[i] in userFx) ? loadUser(a[i]) : loadPreset(a[i]);
}

function sizeF1(){
  const f1=$('#f1');
  if (f1.parentNode.id==='ed-dock') {
    const dock=$('#ed-dock');
    const scale=Math.min(1,dock.clientWidth/F1L.W,Math.max(.64,(innerHeight-dock.getBoundingClientRect().top-20)/F1L.H));
    f1.style.transform='scale('+scale+')';
    f1.style.top='0px';
    dock.style.height=(F1L.H*scale)+'px';
    return;
  }
  F1S=MOBILE ? Math.min(.85,Math.max(.24,(innerHeight-180)/F1L.H),.76*innerWidth/F1L.W)
    : Math.max(.45,Math.min(.9,(innerHeight-30)/F1L.H,innerWidth*.27/F1L.W));
  f1.style.transform='scale('+F1S+')';
  f1.style.top=(innerHeight-F1L.H*F1S)/2+'px';
}
function buildF1() {
  const f1 = $('#f1'); f1.style.width = F1L.W + 'px'; f1.style.height = F1L.H + 'px';
  sizeF1();
  f1.innerHTML = '';
  const node = (cls, x, y, w, h) => { const d = document.createElement(['f1-btn','f1-stop','f1-pad'].includes(cls)?'button':'div'); d.className = cls;
    d.style.left = fpx(x); d.style.top = fpx(y); if (w != null) { d.style.width = fpx(w); d.style.height = fpx(h); } f1.appendChild(d); return d; };
  const lab = (text, x, y, w) => { const d = node('lab', x, y); d.style.width = fpx(w); d.textContent = text; return d; };
  f1ui = { inds: [], klab: [], faders: [], pads: [], btn: {}, btnOn: {}, trigs: [] };

  f1ui.heading=lab('KONTROL F1',10,21,340);
  f1ui.heading.classList.add('heading');
  f1ui.hint=lab('',10,48,340);
  f1ui.selectors=[];
  $('#deck-volume').oninput=e=>setFader(focus,+e.target.value);
  const cancel=()=>{f1ui.type.cancel();BRIDGE.cancel();player.control('cancel');};
  addEventListener('blur',cancel);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)cancel();});
  F1L.knobsX.forEach((cx, i) => {
    const k = node('f1-knob', cx - F1L.knobR, F1L.knobY - F1L.knobR, F1L.knobR * 2, F1L.knobR * 2);
    const ind = document.createElement('div'); ind.className = 'ind'; k.appendChild(ind); f1ui.inds.push(ind);
    f1ui.klab.push(lab('', cx - 40, F1L.knobY + F1L.knobR + 6, 80));
    k.addEventListener('pointerdown', e => { e.preventDefault(); const sy = e.clientY, s0 = f1knob[i];
      const mv = ev => { const v = Math.max(0, Math.min(1, s0 + (sy - ev.clientY) / 150)); changeKnob(i,v); };
      const up = () => { removeEventListener('pointermove', mv); removeEventListener('pointerup', up); };
      addEventListener('pointermove', mv); addEventListener('pointerup', up); });
  });
  F1L.knobsX.forEach((cx, i) => {
    const tk = node('f1-fader', cx - F1L.faderHW, F1L.faderTop, F1L.faderHW * 2, F1L.faderBot - F1L.faderTop);
    const th = document.createElement('div'); th.className = 'f1-fthumb'; tk.appendChild(th);
    f1ui.faders.push({ tk, th, label:lab('',cx-40,F1L.faderBot+6,80) });
    tk.addEventListener('pointerdown', e => { e.preventDefault(); const r = tk.getBoundingClientRect();
      const set = ev => setFader(i, Math.max(0, Math.min(1, 1 - (ev.clientY - r.top) / r.height)));
      set(e); const up = () => { removeEventListener('pointermove', set); removeEventListener('pointerup', up); };
      addEventListener('pointermove', set); addEventListener('pointerup', up); });
    setFader(i, f1fader[i]);
  });
  f1ui.disp = node('f1-disp', F1L.display[0], F1L.display[1], F1L.display[2] - F1L.display[0], F1L.display[3] - F1L.display[1]);
  const enc = node('f1-enc', F1L.encX - F1L.encR, F1L.encY - F1L.encR, F1L.encR * 2, F1L.encR * 2);
  enc.addEventListener('wheel', e => { e.preventDefault(); cycleEffect(e.deltaY > 0 ? 1 : -1); }, { passive: false });
  enc.addEventListener('pointerdown', e => { e.preventDefault(); let last = e.clientY;
    const mv = ev => { if (Math.abs(ev.clientY - last) > 16) { cycleEffect(ev.clientY > last ? 1 : -1); last = ev.clientY; } };
    const up = () => { removeEventListener('pointermove', mv); removeEventListener('pointerup', up); };
    addEventListener('pointermove', mv); addEventListener('pointerup', up); });
  for (const [name, [x0, y0, x1, y1]] of Object.entries(F1L.buttons)) {
    const b = node('f1-btn', x0, y0, x1 - x0, y1 - y0); b.textContent = name; f1ui.btn[name] = b; f1ui.btnOn[name] = false;
    function toggle() {
      if (name === 'BROWSE') {
        const values=onStudio(focus)?player.schema.knobs.map(k=>k.initial):toObj(BRIDGE.reset_knobs());
        values.forEach((v,i)=>changeKnob(i,v)); return;
      }
      const on = !f1ui.btnOn[name]; f1ui.btnOn[name] = on; const col = F1L.btnColor[name];
      b.style.background = on ? `rgb(${col[0]},${col[1]},${col[2]})` : '#23262d'; b.style.color = on ? '#05060a' : '#9aa0ac';
      BRIDGE.set_flag(flags[name],on);
      if (name!=='SYNC' && name!=='CAPTURE') player.control('flag',flags[name],on);
      b.setAttribute('aria-pressed',on);
      renderLights();
    }
    if (name==='TYPE') {
      f1ui.type=bindType(b,setPage,toggle,el=>{
        const pad=f1ui.trigs[f1ui.pads.indexOf(el)];
        pad.press();pad.release();
      });
    } else b.onclick=()=>{pulse(b);toggle();};
  }
  const [px0, py0, px1, py1] = F1L.pads, g = 8, pw = ((px1 - px0) - 3 * g) / 4, ph = ((py1 - py0) - 3 * g) / 4;
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    const el = node('f1-pad', px0 + c * (pw + g), py0 + r * (ph + g), pw, ph);
    f1ui.pads.push(el);
    f1ui.trigs.push(bindPad(el,()=>c,r));
  }
  const [sx0, sy0, sx1, sy1] = F1L.stop, sw = ((sx1 - sx0) - 3 * g) / 4;
  for(let c=0;c<4;c++){
    const el=node('f1-stop',sx0+c*(sw+g),sy0,sw,sy1-sy0);
    el.onclick=()=>pressSelector(c);
    f1ui.selectors.push(el);
  }
  setPage(false);
  if(curSchema)updateF1(curSchema);
}
function updateF1(schema){
  schema.decks.forEach((name,i)=>{
    const k=schema.knobs[i];
    f1ui.inds[i].parentElement.style.opacity=k?1:.3;
    f1ui.klab[i].textContent=k?.label||'';
    const label=f1ui.faders[i].label;
    label.textContent=name;
    label.title=name;
    label.style.fontSize=name.length>8?'10px':'';
    label.style.textOverflow='ellipsis';
    f1ui.selectors[i].textContent='Deck '+(i+1);
    f1ui.selectors[i].setAttribute('aria-pressed',focus===i);
    setKnob(i,k?.value||0);
  });
  $('#ed-focus').textContent='Focus deck '+(studioDeck+1);
  $('#ed-focus').disabled=focus===studioDeck;
  $('#ed-unload').hidden=!player.schema;
  f1ui.disp.textContent=onStudio(focus)?'AI':String(Math.max(0,allEffects().indexOf(schema.name))%100).padStart(2,'0');
  renderLights();
}
let demo=null;
let lastLights=0, programTime=0, audioClock=null;
// ---------------------------------------------------------------- frame loop
let t0 = performance.now(), frames = 0, fps = 0, lastFps = t0;
function frame() {
  const now = performance.now(), t = (now - t0) / 1000;
  const dt=Math.min(.06,(now-lastFrame)/1000);
  demo?.((now-lastFrame)/1000);
  lastFrame=now;
  activities?.update?.();
  if(activities?.busy) activities.focus();
  else if(walking) walker.update(dt,t);
  else if(!inBooth && !document.body.classList.contains('editing')) controls.update(dt);
  else {
    if(landing){
      const f=Math.min(1,(now-landing)/360);
      camera.position.y=eye.y+POS_SCALE*.21*Math.sin(Math.PI*f);
      if(f===1)landing=0;
    }
  }
  if (inBooth || $('#mixer').parentNode.id==='ed-dock') mixer.update(now);
  booth?.update(now,inBooth,camera,deskView);
  // 1. features -> Python's feature buffer (zero-copy view). Synthetic beat keeps
  //    the cube alive until a real track is playing.
  const m = (STATE === 'intro') ? idleFeatures(t) : (mixer.playing() ? analyse() : synthFeatures(t));
  feat[0]=m.level; feat[1]=m.bass; feat[2]=m.mid; feat[3]=m.treble; feat[4]=m.bass_l; feat[5]=m.bass_r;
  feat[6]=m.beat; feat[7]=m.kick?1:0; feat[8]=m.kick?Math.min(1,m.bass*1.5+0.4):0;
  feat.set(m.buckets_l, 9); feat.set(m.buckets_r, 17);
  feat.set(m.waveL, 25); feat.set(m.waveR, 25 + WAVE_M);   // stereo scope -> atlas oscilloscope
  let stepMs = 0;
  if (BRIDGE) {
    const t1 = performance.now();
    const fb = featProxy.getBuffer('f32'); fb.data.set(feat); fb.release();
    const sampleTime = mixer.playing() && actx ? actx.currentTime : null;
    programTime += sampleTime!=null && audioClock!=null ? Math.max(0,sampleTime-audioClock) : dt;
    audioClock=sampleTime;
    const confidence=sampleTime==null?1:(lastKick>0 && sampleTime-lastKick<1.5 ? .6 : 0);
    const pixels=player.step(feat, programTime, confidence);
    if (pixels) {
      const buffer=studioPixels.getBuffer('f32');
      buffer.data.set(pixels.rgb);
      buffer.release();
      if (activeSchema!==player.schema) {
        activeSchema=player.schema;
        if (onStudio(focus)) {
          curSchema.knobs=activeSchema.knobs;
          curSchema.swatches=activeSchema.swatches;
          refreshSwatches(activeSchema);
        }
      }
    }
    BRIDGE.step(programTime,confidence,pixels?studioDeck:-1);
    if(now-lastLights>=50 && STATE==='playing' && !walking && !inBooth){
      lastLights=now;
      renderLights();
    }
    if (updatePanels) {
      const [left, right] = updatePanels();
      updateBoards?.();
      bounce.value.copy(left).lerp(right,.5);
      updateClearing(t, left, right);
    }
    stepMs = performance.now() - t1;
  }
  const t2 = performance.now();
  if (canvasMode) renderer.render(camera,gain.value,width.value,bloom.strength);
  else composer.render();
  const renderMs = performance.now() - t2;
  frames++; if (now - lastFps > 500) { fps = Math.round(frames * 1000 / (now - lastFps)); frames = 0; lastFps = now;
    window.__perf = { fps, stepMs: +stepMs.toFixed(1), renderMs: +renderMs.toFixed(1) };
    $('#hud').innerHTML = `<span class="fps">${fps} fps</span> · ${N.toLocaleString()} px<br><b></b>` +
      `<br><span style="color:#525c73">eng ${stepMs.toFixed(0)}ms · gfx ${renderMs.toFixed(0)}ms</span>` +
      (m.level>0?`<br>lvl ${m.level.toFixed(2)} · bass ${m.bass.toFixed(2)}`:'');
    $('#hud b').textContent=$('#curname').textContent;
  }
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------- experience flow
// A direct destination skips the intro. The homepage still starts with the story.
const SKIP_INTRO = !!initialRoute;
let example=null;
async function loadExample() {
  if (initialRoute!=='studio' || new URLSearchParams(location.search).get('example')!=='ocean') return;
  // Only this bundled example is addressable. Never run a source URL from a link.
  const url=new URL('../examples/ocean.py'+ASSET_V,import.meta.url);
  const file=await fetch(url,{signal:AbortSignal.timeout(12000)});
  if (!file.ok) return;
  example={name:'Cross swell',source:await file.text(),goal:'Ocean swell with foam on the waterline'};
}


function setState(s) {
  STATE = s;
  document.body.classList.remove('s-intro', 's-listening', 's-playing');
  document.body.classList.add('s-' + s);
  controls.enabled = (s === 'playing');
  if (s === 'playing') window.scrollTo(0, 0);       // land on the cube, not mid-scroll
}

async function beginAudio() {
  const sound=$('#sound');
  if (sound.disabled) return;
  sound.disabled=true;
  try {
    if(actx.state==='suspended')await actx.resume();
    if (!mixer.decks.some(d=>d.ready())) {
      sound.textContent='Loading audio…';
      if (!await mixer.decks[0].load()) {
        sound.textContent='Load audio at the decks';
        sound.classList.add('show');
        return;
      }
      if (mixer.playing()) return;
    }
    mixer.toggleMaster();
  } catch {
    sound.textContent='Tap to retry sound';
    sound.classList.add('show');
  } finally {sound.disabled=false;}
}

// The address describes a destination, never a visitor's private form or draft.
const deckRoutes=['decks','cdj-a','djm-a9','cdj-b','mix'];
function currentRoute(){
  if($('#links').open)return 'links';
  if($('#times')?.open)return 'settimes';
  if($('#raffle').open||document.body.classList.contains('dropping'))return 'raffle';
  if($('#editor').classList.contains('show'))return 'studio';
  if(inBooth)return deckRoutes[deskView];
  if(walking)return 'walk';
  if(document.body.classList.contains('at-stump'))return 'stumpy';
  if(document.body.classList.contains('at-fire'))return 'fire';
  const panel=$('#panel').classList.contains('show'),f1=$('#f1').classList.contains('show');
  if(f1&&!panel)return 'f1';
  if(panel&&!f1&&(!MOBILE||document.body.classList.contains('controls-view')))return 'controls';
  return 'play';
}
function applyRoute(key){
  activities.dismiss();
  for(const dialog of document.querySelectorAll('dialog[open]'))dialog.close();
  if($('#editor').classList.contains('show'))$('#ed-close').click();
  const controller=key==='f1'||key==='controls';
  document.body.classList.toggle('f1-view',key==='f1');
  document.body.classList.toggle('controls-view',key==='controls');
  const panel=key!=='f1',f1=key==='f1'||(!controller&&!MOBILE);
  $('#panel').classList.toggle('show',panel);
  $('#panel').classList.toggle('expanded',MOBILE&&panel);
  $('#btn-controls').classList.toggle('active',panel);
  $('#f1').classList.toggle('show',f1);
  $('#btn-f1').classList.toggle('active',f1);
  if(key==='walk')return view('walk',false);
  if(key==='stumpy'&&site.stump)return view('stump');
  if(key==='fire')return view('fire');
  const deck=deckRoutes.indexOf(key);
  if(deck>=0){
    if(!inBooth)view('booth');
    return setDeskView(deck);
  }
  view('orbit');
  if(key==='studio') {
    if (example) openEditor(example);
    else openEditor(undefined,true);
  }
  const button={settimes:'times',raffle:'raffle',links:'links'}[key];
  if(button)$('#btn-'+button).click();
}
function enterPlaying(){
  setState('playing');
  if(!initialRoute)applyRoute('play');
  installRoutes({canvasMode,apply:applyRoute,current:currentRoute,pause(){
    walker?.stop();drag=null;
    if(looking())document.exitPointerLock();
  }});
}

function installStory() {
  const story = $('#story');
  // reveal each line as it snaps to the middle of the screen (#story is the scroller)
  const io = new IntersectionObserver((es) => es.forEach(e => { if (e.isIntersecting) e.target.classList.add('in'); }),
    { root: story, threshold: 0.55 });
  story.querySelectorAll('.line, .cta').forEach(s => io.observe(s));
  // fade the scroll hint out once they're moving
  const sh = $('#scrollhint');
  story.addEventListener('scroll', () => {
    if (STATE !== 'listening') return;
    sh.classList.toggle('show', story.scrollTop < innerHeight * 0.4);
  }, { passive: true });
  $('#play-btn').addEventListener('click', ()=>{
    enterPlaying();
    f1ui.heading.textContent='KONTROL F1  ·  AUTO MIX';
    f1ui.hint.textContent='Touch a control to take over';
    demo=landingMix({
      fader:setFader,select:pressSelector,pads:f1ui.trigs,
      done(){demo=null;f1ui.heading.textContent='KONTROL F1';setPage(false);}
    });
  },{once:true});
}

// Keep optional audio out of the startup path. Direct links fetch a track
// only on a sound or deck action, saving a full decode on mobile.
async function boot() {
  setState('intro');
  setProg('Setting up audio controls…');
  ensureAudio();
  if (!SKIP_INTRO) mixer.decks[0].load();
  await Promise.all([bootPython(),loadExample().catch(()=>{})]);
  setProg('Preparing the controls…');
  fillPresetSelect();
  loadPreset('atlas');
  installDnD();
  installToolbar();
  buildF1();
  // Keep the first draw inside the loader's error boundary.
  setProg('Drawing the first frame…');
  frame();
  const intro=$('#intro'), sound=$('#sound');
  sound.addEventListener('click',beginAudio);
  if (SKIP_INTRO) {
    enterPlaying();
    intro.classList.add('gone');
    sound.classList.add('show');
  } else {
    installStory();
    intro.classList.remove('booting');
    intro.addEventListener('click', () => {
      if (STATE!=='intro') return;
      beginAudio();
      intro.classList.add('gone');
      setState('listening');
      $('#scrollhint').classList.add('show');
    },{once:true});
  }
}
// Propagate startup failures, including top-level imports, to the page loader.
await boot();
