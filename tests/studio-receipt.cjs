// node tests/studio-receipt.cjs [Pages root URL]
// Intercept all writes. No real submission or public PR is created.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const root=new URL(process.argv[2] || 'http://127.0.0.1:8162/');

async function test() {
  const browser=await chromium.launch({channel:'chrome',args:['--disable-webgl']});
  try {
    const page=await browser.newPage({serviceWorkers:'block'});
    const receipt={receipt:17,revision:1,credit:'Test artist',title:'Cross swell',pr:null};
    let submitted=0, ready=false, payload;
    await page.route('**/*',route=>{
      const r=route.request(), path=new URL(r.url()).pathname;
      if (/\.mp3$/.test(path)) return route.abort();
      if (r.method()==='GET') return route.continue();
      const reply=json=>route.fulfill({json,headers:{'Access-Control-Allow-Origin':root.origin}});
      if (path==='/manual') return reply({owner:'test',expires:Date.now()/1000+600,revision:1});
      if (path==='/submit') {submitted++;payload=r.postDataJSON();return reply(receipt);}
      if (path==='/review' && r.postDataJSON().receipt===17) return reply({...receipt,pr:ready?31:null});
      return route.abort();
    });
    await page.goto(new URL('studio/?example=ocean',root).href);
    await page.waitForSelector('#editor.show',{timeout:60000});
    await page.click('#ed-submit');
    assert.match(await page.innerText('#send-dialog form'),/Python will be public on GitHub/);
    assert.equal(await page.innerText('#send-dialog .primary'),'Publish Python for review');
    await page.fill('#send-credit',receipt.credit);
    await page.click('#send-dialog .primary');
    await page.waitForSelector('#send-dialog .review-links');
    assert.match(await page.innerText('#send-dialog'),/Waiting for GitHub/);
    assert.match(await page.getAttribute('#send-dialog a','href'),/\/library\/#17$/);
    assert.equal(await page.locator('#send-dialog a[href*="github.com"]').count(),0);
    ready=true;
    const url='https://github.com/voidtype/cube-dance/pull/31';
    await page.waitForSelector('#send-dialog a[href="'+url+'"]',{timeout:10000});
    await page.click('#send-dialog .dismiss');
    assert.equal(await page.getAttribute('#ed-link a','href'),url);
    await page.click('#ed-submit');
    assert.ok(await page.isHidden('#send-dialog form'));
    assert.equal(await page.getAttribute('#send-dialog a','href'),url);
    assert.equal(submitted,1);
    assert.deepEqual(payload,{credit:receipt.credit,revision:1,publicSource:true});
    assert.match(await page.innerText('#send-dialog'),/Python is public on GitHub/);
    console.log('PASS saved -> pending -> GitHub link, independent receipt and PR numbers, no resubmission');
  } finally {await browser.close();}
}
test().catch(err=>{console.error(err);process.exitCode=1;});
