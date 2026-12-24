// With Chrome and Playwright installed, run node tests/startup.cjs [Pages root URL].
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const desktop=process.argv.includes('--desktop');
const root=new URL(process.argv[2] || 'http://127.0.0.1:8162/');

async function test() {
  // GitHub's Linux VM has no GPU. Use software WebGL only inside this
  // disposable browser and test the Canvas fallback separately below.
  const browser=await chromium.launch({channel:'chrome',headless:!process.env.DISPLAY,
    args:process.env.CI ? ['--use-angle=swiftshader'] : []});
  console.log(process.platform,'Chrome',browser.version());
  try {
    const context=await browser.newContext(desktop?{}:{isMobile:true,hasTouch:true,viewport:{width:390,height:844}});
    const page=await context.newPage();
    page.on('pageerror',e=>console.log('Page error',e.message.slice(0,250)));
    page.on('console',m=>{if(m.type()==='error')console.log('Browser error',m.text().slice(0,220));});
    page.on('requestfailed',r=>console.log('Request failed',new URL(r.url()).pathname,r.failure()?.errorText));
    page.on('response',r=>{if(!r.ok()&&r.status()>=400)console.log(r.status(),new URL(r.url()).pathname);});
    const webgl=await page.evaluate(()=>!!document.createElement('canvas').getContext('webgl2'));
    console.log('WebGL2 available',webgl);
    const go=path=>page.goto(new URL(path,root).href,{waitUntil:'commit'});
    const audio=[];
    await page.route(/\.mp3/,route=>{audio.push(route);}); // withhold every byte
    const modules='**/npm/three@**';
    await page.route(modules,r=>r.abort());
    await go('./');
    await page.waitForSelector('#intro.failed #retry');
    assert.match(await page.innerText('#prog'),/3D scene/);
    await page.unroute(modules);
    const start=Date.now();
    await Promise.all([page.waitForEvent('domcontentloaded'),page.click('#retry')]);
    await page.waitForSelector('#intro.failed, #intro .readytext',{timeout:60000})
      .catch(async err=>{console.log('Last stage',await page.textContent('#prog'));throw err;});
    assert.ok(await page.isVisible('#intro .readytext'),await page.textContent('#prog'));
    if (webgl) assert.equal(await page.isVisible('#canvas-info'),false);
    assert.equal(audio.length,1);
    await page.click('#intro');
    await page.waitForSelector('#story');
    assert.equal(audio.length,1,'starting must reuse the in-flight download');
    console.log('PASS blocked dependency, retry and landing without audio',Date.now()-start,'ms');
    // Closing the landing page can cancel its preload and race a retry.
    // Count requests from a fresh direct Studio visit independently.
    const direct=await context.newPage();
    await page.close();
    const studio=Date.now(), downloads=[];
    await direct.route(/\.mp3/,r=>{downloads.push(r.request().url());return r.abort();});
    await direct.goto(new URL('studio/',root).href,{waitUntil:'commit'});
    await direct.waitForSelector('#editor.show',{timeout:60000});
    await direct.waitForFunction(()=>document.querySelector('#ed-status').textContent.startsWith('Playing in isolation'),null,{timeout:60000});
    assert.deepEqual(downloads,[],'opening Studio must not download a song');
    console.log('PASS direct Studio with a live preview and no audio',Date.now()-studio,'ms');
  } finally {await browser.close();}
  const disabled=await chromium.launch({channel:'chrome',args:['--disable-webgl','--disable-gpu']});
  try {
    const page=await disabled.newPage({permissions:['clipboard-read','clipboard-write']});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.route(/\.mp3/,r=>r.abort());
    await page.route('**/routes.json*',async route=>{
      await page.evaluate(()=>console.error('Test console marker','key=secret-sample','https://example.org/app?private=secret-sample'));
      await route.continue();
    });
    await page.goto(new URL('play/?private=secret-sample',root).href,{waitUntil:'commit'});
    await page.waitForSelector('#canvas-info',{timeout:60000});
    assert.ok(await page.isHidden('#btn-walk'));
    assert.ok(await page.isHidden('#btn-stump'));
    await page.click('#canvas-info');
    assert.match(await page.innerText('#canvas-help'),/WebGL 2/);
    await page.click('#canvas-help summary');
    const report=await page.inputValue('#boot-log');
    assert.match(report,/Test console marker/);
    assert.match(report,/WebGL/i);
    assert.doesNotMatch(report,/secret-sample/);
    await page.click('#copy-report');
    await page.waitForFunction(()=>document.querySelector('#copy-result').textContent.startsWith('Copied'));
    assert.equal(await page.evaluate(()=>navigator.clipboard.readText()),report);
    await page.keyboard.press('Escape');
    console.log('PASS Canvas warning and redacted WebGL clipboard report');
    await page.click('#btn-orbit');
    await page.keyboard.press('w');
    assert.ok(!await page.locator('body.walking').count());
    for (const [button,dialog] of [['times','times'],['raffle','raffle']]) {
      await page.click('#btn-'+button);
      await page.waitForSelector('#'+dialog+'[open]');
      await page.keyboard.press('Escape');
    }
    await page.click('#btn-dj');
    await page.waitForSelector('#mixer');
    assert.ok(await page.isHidden('#desk-views'));
    await page.keyboard.press('Escape');
    await page.waitForSelector('#f1.show');
    console.log('PASS Canvas toolbar, event dialogs and mixer');
    await page.goto(new URL('studio/?example=ocean',root).href,{waitUntil:'commit'});
    await page.waitForSelector('#canvas-info',{timeout:60000});
    await page.waitForFunction(()=>document.querySelector('#ed-status')?.textContent.startsWith('Playing in isolation'),null,{timeout:60000});
    // Studio holds the camera still. Only a working LED renderer changes these pixels.
    await page.waitForFunction(()=>{
      const c=document.querySelector('body>canvas'),ctx=c.getContext('2d');
      const {data}=ctx.getImageData(0,0,c.width,c.height);
      let light=0;
      for(let i=2;i<data.length;i+=16) if(data[i]>150) light+=data[i];
      const previous=window.__lastLight;
      window.__lastLight=light;
      return previous>0 && light>0 && previous!==light;
    },null,{polling:250});
    for(const [tool,id] of [['f1','f1'],['decks','mixer']]) {
      await page.click('[data-tool='+tool+']');
      await page.waitForSelector('#ed-dock #'+id);
    }
    await page.click('#ed-close');
    await page.waitForSelector('#f1.show');
    assert.deepEqual(errors,[]);
    console.log('PASS live Canvas ocean pixels, Studio F1, deck controls and return to cube');
  } finally {await disabled.close();}
}
test().catch(error=>{console.error(error);process.exitCode=1;});
