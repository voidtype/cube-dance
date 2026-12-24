import test from 'node:test';
import {livePrompt,isHelpMessage} from '../web/ai-help.js';
import assert from 'node:assert/strict';
import {Client} from '@modelcontextprotocol/sdk/client/index.js';
import {StreamableHTTPClientTransport} from '@modelcontextprotocol/sdk/client/streamableHttp.js';

const url = 'http://127.0.0.1:8797';
const admin = 'local-test-library-key-only-123';
const draft = {name:'Dawn',trigger:'Drum and bass',goal:'Blue lights',code:'API = 1\ndef render(f, rgb): rgb[:] = (0,0,f.audio.bass)\n'};
async function api(path, body, key='', status=200) {
  const res = await fetch(url+path,{method:'POST',headers:{'Content-Type':'application/json',
    'Authorization':'Bearer '+key},body:JSON.stringify(body)});
  const data = await res.json();
  assert.equal(res.status, status, data.error);
  return data;
}

test('one draft, two clients, versioned edits and immutable receipts',async t=>{
  const client = new Client({name:'test',version:'1'});
  await client.connect(new StreamableHTTPClientTransport(new URL(url+'/mcp')));
  t.after(()=>client.close());
  const tools = await client.listTools();
  assert.deepEqual(tools.tools.map(x=>x.name),['pair_studio','read_studio','update_visual','submit_visual']);
  const call = async (name,args,error=false) => {
    const r=await client.callTool({name,arguments:args});
    assert.equal(!!r.isError,error,r.content[0].text);
    return r.structuredContent;
  };
  const {code,owner}=await api('/start',draft);
  assert.match(code,/^[A-Z2-9]{8}$/);
  const {key}=await call('pair_studio',{code});
  await call('pair_studio',{code},true);
  await call('read_studio',{key:owner},true);
  await api('/read',{since:0},key,410);
  const initial=await call('read_studio',{key});
  assert.deepEqual(initial.draft,draft);
  assert.equal(initial.paired,true);
  assert.ok(!JSON.stringify(initial).includes(owner));
  const change={...draft,name:'Dusk',code:draft.code+'# Sunset'};
  const edits=await Promise.all([change,draft].map(draft=>client.callTool({
    name:'update_visual',arguments:{key,revision:1,draft}})));
  assert.equal(edits.filter(x=>x.isError).length,1);
  const saved=await api('/read',{since:1},owner);
  assert.equal(saved.revision,2);
  assert.equal(saved.draft.name,edits[0].isError?'Dawn':'Dusk');
  await api('/preview',{revision:2,result:'error',error:'test'},owner);
  assert.equal((await call('read_studio',{key})).preview.error,'test');
  await api('/write',{revision:2,draft:change},owner);
  assert.equal((await call('read_studio',{key})).preview,null);
  await call('submit_visual',{key,revision:2,publicSource:true,credit:'DJ'},true);
  await call('submit_visual',{key,revision:3,credit:'Artist'},true);
  assert.equal((await call('read_studio',{key})).receipt,null);
  const sent=await call('submit_visual',{key,revision:3,publicSource:true,credit:'Artist'});
  assert.ok(sent.receipt>0);
  assert.equal(sent.pr,null);
  assert.deepEqual(await api('/submit',{revision:3,publicSource:true,credit:'Other'},owner),sent);
  assert.equal((await api('/read',{since:3},owner)).receipt,sent.receipt);
  await api('/write',{revision:3,draft},owner);
  assert.equal((await api('/read',{since:4},owner)).receipt,null);
  assert.deepEqual(await api('/review',{receipt:sent.receipt},owner),sent);
  await api('/review',{receipt:sent.receipt},key,404);
  const unrelated=await api('/manual',draft);
  await api('/review',{receipt:sent.receipt},unrelated.owner,404);
  await api('/disconnect',{},unrelated.owner);
  await api('/disconnect',{},owner);
  await api('/review',{receipt:sent.receipt},owner,404);
  await call('read_studio',{key},true);
  await api('/api/library',{},owner,403);
  await api('/api/library',{receipt:sent.receipt},key,403);
  const list=await api('/api/library',{},admin);
  assert.equal(list.items.find(row=>row.receipt===sent.receipt).credit,'Artist');
  const file=await api('/api/library',{receipt:sent.receipt},admin);
  assert.equal(file.source,change.code);
  assert.equal(file.pr,null);
});

test('direct submit, size and origin checks',async()=>{
  const {owner,code}=await api('/manual',draft);
  assert.equal(code,null);
  await api('/submit',{revision:1,publicSource:true,credit:'  '},owner,400);
  const deniedPublish=await api('/submit',{revision:1,credit:'Local artist'},owner,400);
  assert.match(deniedPublish.error,/public on GitHub/);
  assert.equal((await api('/read',{since:1},owner)).receipt,null);
  const {receipt}=await api('/submit',{revision:1,publicSource:true,credit:'Local artist'},owner);
  assert.ok(receipt>0);
  await api('/disconnect',{},owner);
  await api('/start',{...draft,code:'x'.repeat(65537)},'',400);
  const denied=await fetch(url+'/mcp',{headers:{Origin:'https://untrusted.example'}});
  assert.equal(denied.status,403);
});

test('private Studio credentials cannot be published in code',async()=>{
  const key=crypto.randomUUID();
  const {owner}=await api('/invite',{draft,key});
  let revision=1;
  for (const secret of [owner,key]) {
    await api('/write',{revision,draft:{...draft,code:'# '+secret}},owner);
    revision++;
    const denial=await api('/submit',{revision,credit:'Artist',publicSource:true},owner,400);
    assert.match(denial.error,/private Studio key/);
    assert.equal((await api('/read',{since:revision},owner)).receipt,null);
  }
  await api('/disconnect',{},owner);
});

import {openReview} from './review.js';
test('queued review rejects a different repo and retries avoid duplicate PRs', async()=>{
  const row={receipt:17,source:'# 🌅\r\nAPI = 1',title:'@someone'};
  const info={id:1254918790,full_name:'voidtype/cube-dance',default_branch:'main'};
  await assert.rejects(openReview(row,'test',async()=>Response.json({...info,id:999})),/destination/);
  await assert.rejects(openReview({receipt:17},'test'),/Missing submitted Python/);
  await assert.rejects(openReview({...row,receipt:-1},'test'),/Invalid receipt/);
  let created=false;
  const writes=[];
  const mock=async (url,{method,body})=>{
    if (method==='GET') {
      if (url.endsWith('/pulls?state=all&head=voidtype:studio-review-17')) return Response.json(created?[{number:31}]:[]);
      if (url.endsWith('/git/ref/heads/studio-review-17')) return new Response(null,{status:404});
      if (url.endsWith('/git/ref/heads/main')) return Response.json({object:{sha:'head'}});
      return Response.json(info);
    }
    if (method==='PUT') assert.ok(url.endsWith('/contents/submissions/17.py'));
    writes.push(JSON.parse(body));
    if (url.endsWith('/pulls')) created=true;
    return Response.json({number:31});
  };
  assert.equal(await openReview(row,'test',mock),31);
  assert.equal(await openReview(row,'test',mock),31);
  assert.equal(writes.length,3);
  assert.deepEqual(Buffer.from(writes[1].content,'base64'),Buffer.from(row.source));
  assert.equal(writes[1].branch,'studio-review-17');
  assert.match(writes[2].body,/submissions\/17\.py/);
  assert.match(writes[2].body,/library\/#17/);
  assert.ok(!JSON.stringify(writes).includes('@someone'));
  // A retry after a successful PUT may reuse that file, never overwrite another one.
  created=false;
  const resume=(content)=>(url,init)=>{
    if (url.endsWith('/git/ref/heads/studio-review-17')) return Response.json({object:{sha:'head'}});
    if (url.endsWith('/contents/submissions/17.py?ref=studio-review-17')) return Response.json({content});
    return mock(url,init);
  };
  await assert.rejects(openReview(row,'test',resume('different')),/Conflicting/);
  assert.equal(await openReview(row,'test',resume(writes[1].content+'\n')),31);
  assert.deepEqual(writes.slice(3),[writes[2]]);
});

test('GitHub requests reject redirects without a fetch mode unsupported by Workers',async()=>{
  let calls=0;
  await assert.rejects(openReview({receipt:1,source:'API = 1'},'test',async (url,init)=>{
    calls++;
    assert.equal(init.redirect,'manual');
    return Response.redirect('https://example.org/',302);
  }),/GitHub 302/);
  assert.equal(calls,1);
});

test('one-paste session, live wakeups, feedback, explicit review and revocation',async t=>{
  const key=crypto.randomUUID();
  const {owner,room,expires}=await api('/invite',{key,draft,check:true});
  assert.ok(expires-Date.now()/1000>6.99*86400);
  assert.equal((await api('/read',{since:0},owner)).paired,false);
  const socket=new WebSocket(url.replace('http','ws')+'/watch/'+room);
  t.after(()=>socket.close());
  const wait=type=>new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>reject(Error('Missing WebSocket '+type)),5000);
    socket.addEventListener(type,e=>{clearTimeout(timer);resolve(e.data);},{once:true});
  });
  await wait('open');
  const call=(action,data={},status)=>api('/live',{action,key,...data},'',status);
  const signal=wait('message');
  // Exercise the exact first request copied to an assistant, including the
  // explicit HTTP client name needed by urllib on the published endpoint.
  const message=livePrompt(url,key,draft,'','');
  assert.ok(isHelpMessage(message));
  assert.ok(!message.includes(owner) && !message.includes(room));
  assert.ok(message.includes('User-Agent: CubeDanceStudio/1.0'));
  const lines=message.split('\n').filter(Boolean);
  const endpoint=lines.indexOf(url+'/live');
  assert.ok(endpoint>0);
  await call('read',{},409);
  const first=JSON.parse(lines[endpoint+1]);
  assert.equal(first.action,'connect');
  assert.equal(first.wait,true);
  const pending=await api('/live',{...first,wait:false});
  assert.equal(await signal,'sync');
  assert.equal(pending.connected,false);
  assert.deepEqual(await call('read'),pending);
  await call('update',{revision:1,code:'ignored'},409);
  await call('submit',{revision:1,publicSource:true,credit:'ignored'},409);
  const secondSignal=wait('message');
  const opening=api('/live',first);
  assert.equal(await secondSignal,'sync');
  const {packet}=await api('/read',{since:1},owner);
  assert.notEqual(packet,pending.packet);
  await api('/ack',{packet},key,409);
  await api('/ack',{packet:pending.packet},owner,409);
  const check=await api('/read',{since:1},owner);
  assert.equal(check.packet,packet);
  assert.equal(check.paired,false);
  await api('/ack',{packet},owner);
  const initial=await opening;
  assert.equal(initial.packet,packet);
  assert.equal(initial.connected,true);
  assert.equal(initial.revision,1);
  assert.equal(initial.preview,null);
  assert.deepEqual(initial.draft,draft);
  assert.equal(initial.owner,undefined);
  assert.equal(initial.room,undefined);
  await call('read',{key:owner},410);
  await api('/disconnect',{},key);
  const changed=wait('message');
  const code=draft.code+'# Moonrise 🌙';
  assert.equal((await call('update',{revision:1,code})).revision,2);
  assert.equal(await changed,'sync');
  await call('update',{revision:1,code},409);
  const browser=await api('/read',{since:1},owner);
  assert.deepEqual(browser.draft,{...draft,code});
  assert.equal(browser.room,room);
  assert.equal(browser.paired,true);
  assert.equal(browser.receipt,null);
  await api('/preview',{revision:2,result:'running',error:''},owner);
  const status=await call('status');
  assert.equal(status.preview.result,'running');
  assert.equal(status.draft,undefined);
  await call('submit',{revision:1,publicSource:true,credit:'Demo'},409);
  await call('submit',{revision:2,credit:'Demo',publicSource:false},400);
  assert.equal((await call('status')).receipt,null);
  const receipt=await call('submit',{revision:2,publicSource:true,credit:'Demo'});
  assert.ok(receipt.receipt>0);
  assert.equal((await call('status')).receipt,receipt.receipt);
  await api('/disconnect',{},owner);
  await call('read',{},410);
});
