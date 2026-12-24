// Run against a local Pages build and Worker or pass the deployed Studio URL.
// This scripted client measures the browser round trip, excluding AI generation.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {join}=require('node:path');

async function test() {
  const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']});
  const page=await browser.newPage({permissions:['clipboard-read','clipboard-write']});
  const endpoint=new URL(process.argv[2] || 'http://127.0.0.1:8162/studio/');
  const code=readFileSync(join(__dirname,'../examples/ocean.py'),'utf8');
  let owner,server;
  async function send(path,body,key) {
    const headers={'Content-Type':'application/json','User-Agent':'CubeDanceStudio/1.0'};
    if (key) headers.Authorization='Bearer '+key;
    const r=await fetch(server+path,{method:'POST',headers,body:JSON.stringify(body),
      redirect:'error',signal:AbortSignal.timeout(12000)});
    assert.equal(r.status,200);
    return r.json();
  }
  try {
    // Keep the default track silent. The idle visual receives simulated features.
    await page.route(/\.mp3/,route=>route.abort());
    await page.goto(endpoint.href);
    await page.waitForSelector('#editor.show',{timeout:60000});
    await page.fill('#ed-change','Swishing ocean with a sound-reactive waterline across all four posts.');
    const pending=page.waitForResponse(r=>r.url().endsWith('/invite'));
    await page.click('#ed-copy');
    const invite=await pending;
    server=new URL(invite.url()).origin;
    owner=(await invite.json()).owner;
    await page.waitForFunction(()=>document.querySelector('#ed-instruction').textContent.includes('Copied'));
    const prompt=await page.evaluate(()=>navigator.clipboard.readText());
    const lines=prompt.split('\n').filter(Boolean);
    const first=JSON.parse(lines[lines.indexOf(server+'/live')+1]);
    assert.equal(first.action,'connect');
    const start=performance.now();
    const ack=await send('/live',first);
    let response=ack;
    for (let i=0;!response.connected && i<6;i++) {
      await new Promise(resolve=>setTimeout(resolve,1000));
      response=await send('/live',{key:first.key,action:'read'});
    }
    assert.ok(response.connected && response.packet===ack.packet && response.draft);
    const connected=performance.now();
    const revision=response.revision+1;
    const frame=page.waitForRequest(r=>r.url().endsWith('/preview') &&
      r.postDataJSON()?.revision===revision,{timeout:45000});
    await send('/live',{key:first.key,action:'update',revision:response.revision,name:'Cross swell',code});
    assert.equal((await frame).postDataJSON().result,'running');
    await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>resolve())));
    const elapsed=(performance.now()-start)/1000;
    assert.equal(await page.inputValue('#ed-code'),code);
    assert.deepEqual(await page.locator('.f1-fthumb').evaluateAll(nodes=>nodes.map(n=>parseFloat(n.style.top))),
      [-7,157,157,157]);
    console.log('Connected in %ss. First ocean frame confirmed in %ss. %s',
      ((connected-start)/1000).toFixed(2),elapsed.toFixed(2),elapsed<=30?'On target':'Missed 30s target');
    assert.ok(elapsed<=45,'Exceeded the 45s limit');
  } finally {
    try { if (owner) await send('/disconnect',{},owner); }
    finally { await browser.close(); }
  }
}
test().catch(err=>{console.error(err);process.exitCode=1;});
