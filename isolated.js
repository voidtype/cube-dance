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
  const engine=await get('./cube_dance.zip'+version);
  const bridge=await get('./bridge.py'+version);
  const worker=new Blob([files['pyodide.js'],'\n',files['pyodide.asm.js'],'\n(',player.toString(),')();'],{type:'text/javascript'});
  delete files['pyodide.js'];delete files['pyodide.asm.js'];
  return {files,engine,bridge,worker};
}

// This function is serialized into the worker script. Nothing from the page's
// JS scope, origin, credentials or storage crosses into Python.
function player() {
  let bridge, feat, out, means;
  const send=self.postMessage.bind(self);
  function copy(proxy) {
    const view=proxy.getBuffer('f32');
    try {return Float32Array.from(view.data);}
    finally {view.release();}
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
        send('loaded');
      } else {
        const f=feat.getBuffer('f32');
        f.data.set(data.feat);f.release();
        bridge.step(data.t,data.confidence);
        const error=JSON.parse(bridge.feedback())[1][0];
        if (error) throw Error(error);
        const rgb=copy(out),average=copy(means);
        send({rgb,average},[rgb.buffer,average.buffer]);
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
        port.postMessage({rgb:data.rgb,average:data.average},[data.rgb.buffer,data.average.buffer]);
      } else if (data==='ready'||data==='loaded') port.postMessage(data);
      else if (typeof data?.error==='string') port.postMessage({error:data.error.slice(-2000)});
    };
    port.onmessage=e=>worker.postMessage(e.data);
    const {files,engine,bridge}=event.data;
    worker.postMessage({files,engine,bridge},[engine,bridge,...Object.values(files)]);
  },{once:true});
}

export function isolatedPlayer(cdn) {
  let current=null, spare=null, refill;
  function dispose(s) {
    if (!s) return;
    clearTimeout(s.timer);
    s.port.close();
    s.frame.remove();
    if (s===current) current=null;
    if (s===spare) spare=null;
  }
  function stop() {
    clearTimeout(refill);
    dispose(current);
    dispose(spare);
  }
  // Only an unused, blank sandbox can be a spare. Never reuse a Python
  // interpreter after it has seen an artist's program.
  function warm(n,m) {
    if (!spare) boot(n,m);
  }
  function start(code,n,m,onResult) {
    clearTimeout(refill);
    const previous=current?.pixels || current?.previous;
    dispose(current);
    warm(n,m);
    current=spare;
    spare=null;
    Object.assign(current,{code,onResult,previous});
    if (current.stage==='warm') current.load();
  }
  async function boot(n,m) {
    const frame=document.createElement('iframe');
    frame.hidden=true;
    frame.setAttribute('sandbox','allow-scripts');
    frame.title='Isolated visual preview';
    const {port1:port,port2}=new MessageChannel();
    const s=spare={frame,port,stage:'boot',pixels:null};
    function fail(error) {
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
      if (s!==current && s!==spare) return;
      if (typeof data?.error==='string') return fail(data.error);
      if (s.stage==='boot' && data==='ready') {
        s.stage='warm';clearTimeout(s.timer);
        if (s===current) s.load();
      } else if (s.stage==='loading' && data==='loaded') {
        s.stage='ready';clearTimeout(s.timer);
      } else if (s.stage==='drawing' && data?.rgb instanceof Float32Array && data.average instanceof Float32Array) {
        if (data.rgb.length!==n || data.average.length!==m) return fail('Invalid preview frame.');
        for (const buf of [data.rgb,data.average]) {
          for(let i=0;i<buf.length;i++) buf[i]=Math.max(0,Math.min(1,buf[i])) || 0;
        }
        clearTimeout(s.timer);s.stage='ready';
        if (!s.pixels) {
          s.previous=null;
          s.onResult('');
          refill=setTimeout(()=>{if (s===current) warm(n,m);},300);
        }
        s.pixels=data;
      }
    };
    try {
      const bundle=await (assets ??=runtime(cdn).catch(err=>{assets=null;throw err;}));
      if (s!==current && s!==spare) return;
      const nonce=Array.from(crypto.getRandomValues(new Uint32Array(4))).join('');
      frame.srcdoc=`<!doctype html><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'nonce-${nonce}' 'unsafe-eval'; worker-src blob:; connect-src 'none'; base-uri 'none'"><script nonce="${nonce}">(${relay.toString()})();</script>`;
      frame.onload=()=>{
        if (s===current || s===spare) frame.contentWindow.postMessage({...bundle,n,m},'*',[port2]);
      };
      document.body.append(frame);
    } catch(err) {fail(String(err));}
  }
  function step(feat,t,confidence) {
    if (current?.stage==='ready') {
      current.stage='drawing';
      current.limit(2500);
      current.port.postMessage({feat,t,confidence});
    }
    return current?.pixels || current?.previous;
  }
  return {start,stop,step,warm};
}
