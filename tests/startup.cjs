// With Chrome and Playwright installed, run node tests/startup.cjs [Pages root URL].
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const root=new URL(process.argv[2] || 'http://127.0.0.1:8162/');

async function test() {
  const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']});
  try {
    const page=await browser.newPage({isMobile:true,hasTouch:true,viewport:{width:390,height:844}});
    const go=path=>page.goto(new URL(path,root).href,{waitUntil:'commit'});
    const audio=[];
    await page.route(/\.mp3/,route=>{audio.push(route);}); // withhold every byte
    const modules='**/npm/three@**';
    await page.route(modules,r=>r.abort());
    await go('./');
    await page.waitForSelector('#intro.failed #retry');
    assert.match(await page.innerText('#prog'),/3D scene/);
    await page.unroute(modules);
    await page.click('#retry');
    await page.waitForSelector('#intro .readytext',{timeout:60000});
    assert.equal(audio.length,1);
    await page.click('#intro');
    await page.waitForSelector('#story');
    assert.equal(audio.length,1,'starting must reuse the in-flight download');
    console.log('PASS blocked dependency, retry and landing without audio');
    await go('studio/');
    await page.waitForSelector('#editor.show',{timeout:60000});
    assert.equal(audio.length,1,'opening Studio must not download a song');
    console.log('PASS direct Studio without audio');
    await page.addInitScript(()=>{
      const original=HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext=function(name,...options){
        return name.startsWith('webgl')?null:original.call(this,name,...options);
      };
    });
    await go('play/');
    await page.waitForSelector('#intro.failed #retry');
    assert.match(await page.innerText('#prog'),/3D graphics/);
    console.log('PASS graphics failure with retry');
  } finally {await browser.close();}
}
test().catch(error=>{console.error(error);process.exitCode=1;});
