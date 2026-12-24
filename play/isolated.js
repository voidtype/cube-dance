// Only the trusted page fetches runtime assets. Never forward a URL supplied by
// a program. A fresh, opaque-origin frame and dedicated worker own each revision.
const version = new URL(import.meta.url).search;
let assets;
async function runtime(cdn) {
  const get = async url => {
    const r=await fetch(url,{credentials:'omit'});
    if (!r.ok) throw Error('Cannot load player asset '+url);
    return r.arrayBuffer();
  };
  const decoder=new TextDecoder();
  const lock=await get(cdn+'pyodide-lock.json');
  const packages=JSON.parse(decoder.decode(lock)).packages;
  const names=['pyodide.js','pyodide.asm.js','python_stdlib.zip','pyodide.asm.wasm',
    packages.numpy.file_name,packages.scipy.file_name];
  const files=Object.fromEntries(await Promise.all(names.map(async name=>[name,await get(cdn+name)])));
  files['pyodide-lock.json']=lock;
  const engine=await get(new URL('./cube_dance.zip'+version,import.meta.url));
  const bridge=await get(new URL('./bridge.py'+version,import.meta.url));
  const worker=new Blob([files['pyodide.js'],'\n',files['pyodide.asm.js'],'\n(',player.toString(),')();'],{type:'text/javascript'});
  delete files['pyodide.js'];delete files['pyodide.asm.js'];
  return {files,engine,bridge,worker};
}

// This function is serialized into the worker script. Nothing from the page's
// JS scope, origin, credentials or storage crosses into Python.
function player() {
  let bridge, feat, out, means, schema, lights;
  const send=self.postMessage.bind(self);
  function copy(proxy) {
    const view=proxy.getBuffer('f32');
    try {return Float32Array.from(view.data);}
    finally {view.release();}
  }
  function describe() {
    const info=bridge.schema();
    try {schema=JSON.stringify(info.toJs({dict_converter:Object.fromEntries}));}
    finally {info.destroy();}
  }
  self.onmessage=async ({data})=>{
    try {
      if (data.files) {
        const files=data.files;
        self.fetch=async url=>{
          const name=String(url.url || url).split('/').pop();
          if (!Object.hasOwn(files,name)) throw Error('Network disabled in preview');
          return new Response(files[name],{headers:{'Content-Type':name.endsWith('.wasm')?'application/wasm':'application/octet-stream'}});
        };
        const py=await loadPyodide({indexURL:'https://runtime.invalid/'});
        await py.loadPackage(['numpy','scipy']);
        await py.unpackArchive(data.engine,'zip');
        py.FS.writeFile('bridge.py',new Uint8Array(data.bridge));
        bridge=py.pyimport('bridge').BRIDGE;
        feat=bridge.feat;out=bridge.out;means=bridge.panel_means;
        self.fetch=async()=>{throw Error('Network disabled in preview');};
        send('ready');
      } else if (typeof data.code==='string') {
        const result=bridge.load_code(data.code,'Studio');
        const error=result.get('error');
        result.destroy();
        if (error) throw Error(error);
        describe();
        send('loaded');
      } else if (data.control) {
        const [action,...args]=data.control;
        switch(action) {
          case 'knob': bridge.set_knob(...args); break;
          case 'press': bridge.press(args[0],args[1]); if (args[2]) describe(); break;
          case 'release': bridge.release(...args); break;
          case 'cancel': bridge.cancel(); break;
          case 'assign': bridge.assign(...args); describe(); break;
          case 'page': bridge.page(...args); break;
          case 'target': bridge.target_step(...args); break;
          case 'flag': bridge.set_flag(...args); break;
        }
      } else {
        const f=feat.getBuffer('f32');
        f.data.set(data.feat);f.release();
        bridge.step(data.t,data.confidence);
        const [cells,errors]=JSON.parse(bridge.feedback());
        const error=errors[0];
        if (error) throw Error(error);
        const rgb=copy(out),average=copy(means);
        const state=JSON.stringify(cells);
        send({rgb,average,schema,lights:lights===state?null:state},[rgb.buffer,average.buffer]);
        schema=null;lights=state;
      }
    } catch(err) {send({error:String(err).slice(-2000)});}
  };
}

// This trusted relay lives in a sandboxed srcdoc with no allow-same-origin.
// The blob worker inherits its network-denying CSP. Only this relay has the port.
function relay() {
  addEventListener('message',event=>{
    if (event.source!==parent || !event.ports[0]) return;
    const port=event.ports[0];
    const url=URL.createObjectURL(event.data.worker);
    const worker=new Worker(url);
    URL.revokeObjectURL(url);
    worker.onerror=e=>port.postMessage({error:e.message || 'Player could not start.'});
    worker.onmessage=({data})=>{
      if (data?.rgb instanceof Float32Array && data?.average instanceof Float32Array) {
        if (data.rgb.length!==event.data.n || data.average.length!==event.data.m) return;
        const meta=v=>typeof v==='string' && v.length<=16384 ? v : null;
        port.postMessage({rgb:data.rgb,average:data.average,schema:meta(data.schema),lights:meta(data.lights)},
          [data.rgb.buffer,data.average.buffer]);
      } else if (data==='ready'||data==='loaded') port.postMessage(data);
      else if (typeof data?.error==='string') port.postMessage({error:data.error.slice(-2000)});
    };
    port.onmessage=e=>worker.postMessage(e.data);
    const {files,engine,bridge}=event.data;
    worker.postMessage({files,engine,bridge},[engine,bridge,...Object.values(files)]);
  },{once:true});
}

// Only bounded strings, numbers and colours can cross into controller UI.
function controls(json) {
  const schema=JSON.parse(json);
  const list=(a,n)=>Array.isArray(a)?a.slice(0,n):[];
  const label=v=>typeof v==='string'?v.slice(0,48):'';
  const rgb=a=>[0,1,2].map(i=>Math.max(0,Math.min(255,a?.[i]|0)));
  const num=(x,fallback=0)=>Number.isFinite(x)?x:fallback;
  if (Array.isArray(schema)) {
    if (schema.length!==16) throw Error('Invalid pad feedback');
    return schema.map(([name,c,active])=>[label(name),rgb(c),!!active]);
  }
  return {
    knobs:list(schema.knobs,16).map(k=>({label:label(k.label),low:num(k.low),high:num(k.high,1),
      initial:Math.max(0,Math.min(1,num(k.value))),value:Math.max(0,Math.min(1,num(k.value)))})),
    triggers:list(schema.triggers,4).map(t=>({label:label(t.label),hold:!!t.hold,color:rgb(t.color)})),
    swatches:list(schema.swatches,32).map(([name,c])=>[label(name),rgb(c)])
  };
}

export function isolatedPlayer(cdn) {
  let current=null, candidate=null, spare=null, refill;
  function dispose(s) {
    if (!s) return;
    clearTimeout(s.timer);
    s.port.close();
    s.frame.remove();
    if (s===current) current=null;
    if (s===candidate) candidate=null;
    if (s===spare) spare=null;
  }
  function stop() {
    clearTimeout(refill);
    dispose(candidate);
    dispose(current);
    dispose(spare);
  }
  // Only an unused, blank sandbox can be a spare. Never reuse a Python
  // interpreter after it has seen an artist's program.
  function warm(n,m) {
    if (!spare && !candidate) boot(n,m);
  }
  function start(code,n,m,onResult) {
    clearTimeout(refill);
    // Keep rendering the last good program until its successor draws a frame.
    dispose(candidate);
    warm(n,m);
    candidate=spare;
    spare=null;
    Object.assign(candidate,{code,onResult});
    if (candidate.stage==='warm') candidate.load();
  }
  function control(...args) {
    current?.port.postMessage({control:args});
  }
  async function boot(n,m) {
    const frame=document.createElement('iframe');
    frame.hidden=true;
    frame.setAttribute('sandbox','allow-scripts');
    frame.title='Isolated visual preview';
    const {port1:port,port2}=new MessageChannel();
    const s=spare={frame,port,stage:'boot',pixels:null};
    function fail(error) {
      if (s!==candidate && s!==current && s!==spare) return;
      dispose(s);
      s.onResult?.(error);
    }
    function limit(ms) {
      clearTimeout(s.timer);
      s.timer=setTimeout(()=>fail('Preview timed out. Simplify the program or try again.'),ms);
    }
    s.limit=limit;
    s.load=()=>{
      s.stage='loading';limit(5000);port.postMessage({code:s.code});
    };
    limit(60000);
    port.onmessage=({data})=>{
      if (s!==current && s!==candidate && s!==spare) return;
      if (typeof data?.error==='string') return fail(data.error);
      if (s.stage==='boot' && data==='ready') {
        s.stage='warm';clearTimeout(s.timer);
        if (s===candidate) s.load();
      } else if (s.stage==='loading' && data==='loaded') {
        s.stage='ready';clearTimeout(s.timer);
      } else if (s.stage==='drawing' && data?.rgb instanceof Float32Array && data.average instanceof Float32Array) {
        if (data.rgb.length!==n || data.average.length!==m) return fail('Invalid preview frame.');
        for (const buf of [data.rgb,data.average]) {
          for(let i=0;i<buf.length;i++) buf[i]=Math.max(0,Math.min(1,buf[i])) || 0;
        }
        clearTimeout(s.timer);s.stage='ready';
        try {
          if (data.schema) {
            const parsed=controls(data.schema);
            if (!parsed.knobs) throw Error();
            if (s.schema) {
              parsed.knobs.forEach((k,i)=>{k.initial=s.schema.knobs[i]?.initial ?? k.initial;});
            }
            s.schema=parsed;
          }
          if (data.lights) {
            const parsed=controls(data.lights);
            if (!Array.isArray(parsed)) throw Error();
            s.lights=parsed;
          }
        } catch {return fail('Invalid controller data.');}
        if (!s.schema || !s.lights) return fail('Missing controller data.');
        s.pixels=data;
        if (s===candidate) {
          dispose(current);
          current=s; candidate=null;
          s.onResult('');
          refill=setTimeout(()=>{if (s===current) warm(n,m);},300);
        }
      }
    };
    try {
      const bundle=await (assets ??=runtime(cdn).catch(err=>{assets=null;throw err;}));
      if (s!==current && s!==candidate && s!==spare) return;
      const nonce=Array.from(crypto.getRandomValues(new Uint32Array(4))).join('');
      frame.srcdoc=`<!doctype html><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'nonce-${nonce}' 'unsafe-eval'; worker-src blob:; connect-src 'none'; base-uri 'none'"><script nonce="${nonce}">(${relay.toString()})();</script>`;
      frame.onload=()=>{
        if (s===candidate || s===spare) frame.contentWindow.postMessage({...bundle,n,m},'*',[port2]);
      };
      document.body.append(frame);
    } catch(err) {fail(String(err));}
  }
  function step(feat,t,confidence) {
    for (const slot of [current,candidate]) {
      if (slot?.stage!=='ready') continue;
      slot.stage='drawing';
      slot.limit(2500);
      slot.port.postMessage({feat,t,confidence});
    }
    return current?.pixels;
  }
  return {start,stop,step,warm,control,
    get schema(){return current?.schema;},
    get lights(){return current?.lights;}
  };
}
