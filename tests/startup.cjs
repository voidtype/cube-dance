// With Chrome and Playwright installed, run node tests/startup.cjs [Pages root URL].
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const desktop=process.argv.includes('--desktop');
const root=new URL(process.argv[2] || 'http://127.0.0.1:8162/');

async function test() {
  // GitHub's Linux VM has no GPU. Use software WebGL only inside this
  // disposable browser and test platform-default failure separately below.
  const browser=await chromium.launch({channel:'chrome',headless:!process.env.DISPLAY,
    args:process.env.CI ? ['--use-angle=swiftshader'] : []});
  console.log(process.platform,'Chrome',browser.version());
  try {
    const page=await browser.newPage(desktop?{}:{isMobile:true,hasTouch:true,viewport:{width:390,height:844}});
    page.on('pageerror',e=>console.log('Page error',e.message.slice(0,250)));
    page.on('console',m=>{if(m.type()==='error')console.log('Browser error',m.text().slice(0,220));});
    page.on('requestfailed',r=>console.log('Request failed',new URL(r.url()).pathname,r.failure()?.errorText));
    page.on('response',r=>{if(!r.ok()&&r.status()>=400)console.log(r.status(),new URL(r.url()).pathname);});
    console.log('WebGL2 available',await page.evaluate(()=>!!document.createElement('canvas').getContext('webgl2')));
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
    assert.equal(audio.length,1);
    await page.click('#intro');
    await page.waitForSelector('#story');
    assert.equal(audio.length,1,'starting must reuse the in-flight download');
    console.log('PASS blocked dependency, retry and landing without audio',Date.now()-start,'ms');
    const studio=Date.now();
    await go('studio/');
    await page.waitForSelector('#editor.show',{timeout:60000});
    assert.equal(audio.length,1,'opening Studio must not download a song');
    await page.waitForFunction(()=>document.querySelector('#ed-status').textContent.startsWith('Playing in isolation'),null,{timeout:60000});
    console.log('PASS direct Studio with a live preview and no audio',Date.now()-studio,'ms');
  } finally {await browser.close();}
  const disabled=await chromium.launch({channel:'chrome',args:['--disable-webgl','--disable-gpu']});
  try {
    const page=await disabled.newPage({permissions:['clipboard-read','clipboard-write']});
    await page.route(/\.mp3/,r=>r.abort());
    await page.route('**/routes.json*',async route=>{
      await page.evaluate(()=>console.error('Test console marker','key=secret-sample','https://example.org/app?private=secret-sample'));
      await route.continue();
    });
    await page.goto(new URL('play/?private=secret-sample',root).href,{waitUntil:'commit'});
    await page.waitForSelector('#intro.failed #retry');
    assert.match(await page.innerText('#prog'),/3D graphics/);
    const report=await page.inputValue('#boot-log');
    assert.match(report,/Test console marker/);
    assert.match(report,/WebGL/i);
    assert.doesNotMatch(report,/secret-sample/);
    await page.click('#copy-report');
    await page.waitForFunction(()=>document.querySelector('#copy-result').textContent.startsWith('Copied'));
    assert.equal(await page.evaluate(()=>navigator.clipboard.readText()),report);
    console.log('PASS WebGL failure, retry and redacted clipboard report');
  } finally {await disabled.close();}
}
test().catch(error=>{console.error(error);process.exitCode=1;});
