import {watch} from './updates.js';
export {DraftUpdates} from './updates.js';
import {z} from 'zod';
import {studio, Problem, draft, preview, update, submit, access} from './sessions.js';
import {deliverReview} from './review.js';
import {mcp} from './mcp.js';

async function library(db, key, secret, body) {
  const bytes = new TextEncoder();
  const digest=value=>crypto.subtle.digest('SHA-256',bytes.encode(value));
  if (!secret || !key || !crypto.subtle.timingSafeEqual(await digest(key),await digest(secret))) {
    throw new Problem(403,'Check your event passphrase.');
  }
  if (body.receipt) {
    const row = await db.prepare('SELECT title,source,song,pr FROM submissions LEFT JOIN review_queue USING(receipt) WHERE receipt=?')
      .bind(z.number().int().positive().parse(body.receipt)).first();
    if (!row) throw new Problem(404,'Submission not found.');
    return row;
  }
  const before = z.number().int().positive().optional().parse(body.before) || Number.MAX_SAFE_INTEGER;
  const {results} = await db.prepare(`SELECT receipt,revision,created,title,song,credit FROM submissions
    WHERE receipt < ? ORDER BY receipt DESC LIMIT 100`).bind(before).all();
  return {items:results};
}

// A single plain HTTPS endpoint for chat tools with no MCP installation.
// The bearer capability is scoped to one visual. Keep it out of URLs and logs.
async function live(db, data, notify) {
  const {key}=access.parse(data);
  const agent=studio(db,'agent',key,notify);
  switch(data.action) {
    case 'connect': {
      const check=await agent.connect();
      // Let a chat tool get the acknowledged draft in one call. Polling
      // clients can omit wait and follow with read when convenient.
      if (data.wait===true) {
        for (const delay of [150,300,600,1000,2000]) {
          await new Promise(resolve=>setTimeout(resolve,delay));
          const result=await agent.read();
          if (result.packet!==check.packet) throw new Problem(409,'A newer connection check replaced this one.');
          if (result.connected) return result;
        }
      }
      return check;
    }
    case 'read': return agent.read();
    case 'status': {
      const {draft,...status}=await agent.read();
      return status;
    }
    case 'update': {
      const {draft:base}=await agent.read();
      if (!base) throw new Problem(409,'Wait for the browser connection before programming.');
      const {revision,code,name=base.name,trigger=base.trigger}=data;
      return agent.write(update.parse({revision,draft:{...base,name,code,trigger}}));
    }
    case 'submit': return agent.submit(submit.parse(data));
    default: throw new Problem(400,'Choose connect, read, status, update or submit.');
  }
}

async function api(path, request, env, notify) {
  const key = request.headers.get('Authorization')?.match(/^Bearer (.+)$/)?.[1] || '';
  const data = z.record(z.string(),z.unknown()).parse(await request.json());
  if (path==='/api/library') return library(env.DB,key,env.EVENT_PASSPHRASE,data);
  if (path==='/live') return live(env.DB,data,notify);
  const owner = studio(env.DB,'owner',key,notify);
  if (path==='/invite') return owner.start(draft.parse(data.draft),true,access.parse(data).key,data.check===true);
  if (path==='/start' || path==='/manual') return owner.start(draft.parse(data),path==='/start');
  if (!access.safeParse({key}).success) throw new Problem(403,'Invalid session.');
  switch(path) {
    case '/ack': return owner.acknowledge(z.string().uuid().parse(data.packet));
    case '/read': return owner.read(z.number().int().nonnegative().parse(data.since));
    case '/write': return owner.write(update.parse(data));
    case '/preview': return owner.feedback(preview.parse(data));
    case '/submit': return owner.submit(submit.parse(data));
    case '/review': return owner.review(z.number().int().positive().parse(data.receipt));
    case '/disconnect': return owner.disconnect();
    default: throw new Problem(404,'Not found.');
  }
}

export default {
  async scheduled(event, env) {
    await env.DB.prepare('DELETE FROM sessions WHERE expires<=unixepoch()').run();
    await deliverReview(env);
  },
  async fetch(request, env, ctx) {
    const url = new URL(request.url), path = url.pathname;
    const origin = request.headers.get('Origin');
    const local = ['localhost','127.0.0.1'].includes(url.hostname);
    const allowed = path==='/api/library' ? origin===url.origin : origin==='https://voidtype.github.io' ||
      (local && /^http:\/\/(localhost|127\.0\.0\.1):\d+$/.test(origin));
    if (origin && !allowed) return new Response(null,{status:403});
    const headers = {'Cache-Control':'no-store','Vary':'Origin',
      'Access-Control-Allow-Origin':origin || 'https://voidtype.github.io',
      'Access-Control-Allow-Headers':'Content-Type, Authorization, MCP-Protocol-Version',
      'Access-Control-Allow-Methods':'POST','Access-Control-Max-Age':'3600'};
    const reply = (data,status=200) => Response.json(data,{status,headers});
    if(path.startsWith('/watch/')) return watch(request,env,path.slice(7));
    if(request.method==='OPTIONS') return new Response(null,{status:204,headers});
    if(request.method!=='POST') return new Response(null,{status:405,headers:{Allow:'POST'}});
    if(request.headers.get('Content-Type')?.split(';')[0]!=='application/json')
      return reply({error:'JSON required.'},415);
    // Some remote MCP clients stream the request body without a Content-Length.
    const limit=256*1024;
    const tooLarge=()=>reply({error:'Request too large. Keep Python under 64K.'},413);
    if (request.headers.has('Content-Length')) {
      if (Number(request.headers.get('Content-Length'))>limit) return tooLarge();
    } else if (request.body) {
      const buffer=new Uint8Array(limit);
      let size=0;
      for await (const chunk of request.body) {
        if (size+chunk.length>limit) return tooLarge();
        buffer.set(chunk,size);
        size+=chunk.length;
      }
      request=new Request(url,{headers:request.headers,method:'POST',body:buffer.subarray(0,size)});
    }
    try {
      if(['/mcp','/live','/invite','/start','/manual','/submit','/api/library','/write'].includes(path)) {
        const ip = request.headers.get('CF-Connecting-IP') || 'dev';
        if(!(await env.LIMIT.limit({key:path+ip})).success)
          return reply({error:'Too many requests. Wait a minute and try again.'},429);
      }
      const wake=room=>env.UPDATES.getByName(room).changed().catch(()=>{});
      const notify=(room,receipt)=>{
        ctx.waitUntil(wake(room));
        if (receipt) ctx.waitUntil(deliverReview(env,receipt).then(pr=>pr && wake(room)));
      };
      if(path==='/mcp') return await mcp(request,env.DB,notify);
      return reply(await api(path,request,env,notify));
    } catch(e) {
      if(e instanceof Problem) return reply({error:e.message},e.status);
      if(e instanceof z.ZodError && e.issues.some(i=>i.path[0]==='publicSource'))
        return reply({error:'Submitting now makes your Python public on GitHub. Reload Studio to review and confirm. AI clients must get explicit approval before sending publicSource:true.'},400);
      if(e instanceof SyntaxError || e instanceof z.ZodError)
        return reply({error:'Check your input. Use a short name, song and idea, and at most 65,536 characters of Python.'},400);
      return reply({error:'Studio unavailable. Try again shortly.'},503);
    }
  }
};
