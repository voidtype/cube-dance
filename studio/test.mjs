import test from 'node:test';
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
  await call('submit_visual',{key,revision:2,credit:'DJ'},true);
  const sent=await call('submit_visual',{key,revision:3,credit:'Artist'});
  assert.ok(sent.receipt>0);
  assert.deepEqual(await api('/submit',{revision:3,credit:'Other'},owner),sent);
  assert.equal((await api('/read',{since:3},owner)).receipt,sent.receipt);
  await api('/write',{revision:3,draft},owner);
  await api('/disconnect',{},owner);
  await call('read_studio',{key},true);
  await api('/api/library',{},owner,403);
  await api('/api/library',{receipt:sent.receipt},key,403);
  const list=await api('/api/library',{},admin);
  assert.equal(list.items.find(row=>row.receipt===sent.receipt).credit,'Artist');
  assert.equal((await api('/api/library',{receipt:sent.receipt},admin)).source,change.code);
});

test('direct submit, size and origin checks',async()=>{
  const {owner,code}=await api('/manual',draft);
  assert.equal(code,null);
  await api('/submit',{revision:1,credit:'  '},owner,400);
  const {receipt}=await api('/submit',{revision:1,credit:'Local artist'},owner);
  assert.ok(receipt>0);
  await api('/disconnect',{},owner);
  await api('/start',{...draft,code:'x'.repeat(65537)},'',400);
  const denied=await fetch(url+'/mcp',{headers:{Origin:'https://untrusted.example'}});
  assert.equal(denied.status,403);
});

import {openReview} from './review.js';
test('queued review rejects a different repo and retries avoid duplicate PRs', async()=>{
  const row={receipt:17,source:'# 🌅\nAPI = 1\n',title:'@someone'};
  const info={id:1254918790,full_name:'voidtype/cube-dance',default_branch:'main'};
  await assert.rejects(openReview(row,'test',async()=>Response.json({...info,id:999})),/destination/);
  let created=false;
  const writes=[];
  const mock=async (url,{method,body})=>{
    if (method==='GET') {
      if (url.endsWith('/pulls?state=all&head=voidtype:studio-review-17')) return Response.json(created?[{number:31}]:[]);
      if (url.endsWith('/git/ref/heads/studio-review-17')) return new Response(null,{status:404});
      if (url.endsWith('/git/ref/heads/main')) return Response.json({object:{sha:'head'}});
      return Response.json(info);
    }
    writes.push(JSON.parse(body));
    if (url.endsWith('/pulls')) created=true;
    return Response.json({number:31});
  };
  assert.equal(await openReview(row,'test',mock),31);
  assert.equal(await openReview(row,'test',mock),31);
  assert.equal(writes.length,3);
  const published=JSON.parse(Buffer.from(writes[1].content,'base64').toString());
  assert.deepEqual(Object.keys(published),['receipt','review']);
  assert.ok(published.review.endsWith('/library/#17'));
  assert.ok(!JSON.stringify(writes).includes('@someone'));
});

test('GitHub requests reject redirects without a fetch mode unsupported by Workers',async()=>{
  let calls=0;
  await assert.rejects(openReview({receipt:1},'test',async (url,init)=>{
    calls++;
    assert.equal(init.redirect,'manual');
    return Response.redirect('https://example.org/',302);
  }),/GitHub 302/);
  assert.equal(calls,1);
});
