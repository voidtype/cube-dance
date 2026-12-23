// The public route can enter a ticket only. The draw uses the organiser's D1 access.
const origin='https://voidtype.github.io';
const headers={
  'Access-Control-Allow-Origin':origin,
  'Access-Control-Allow-Methods':'POST',
  'Access-Control-Allow-Headers':'Content-Type',
  'Cache-Control':'no-store'
};
const reply=(status,code)=>Response.json({status},{status:code,headers});
const encoder=new TextEncoder();
const digest=value=>crypto.subtle.digest('SHA-256',encoder.encode(value));

export default {
  async fetch(request,env) {
    if(new URL(request.url).pathname!=='/entry')return reply('missing',404);
    if(request.headers.get('Origin')!==origin)return reply('denied',403);
    if(request.method==='OPTIONS')return new Response(null,{status:204,headers});
    if(request.method!=='POST')return reply('unsupported',405);
    if(request.headers.get('Content-Type')?.split(';')[0]!=='application/json' ||
       Number(request.headers.get('Content-Length')??Infinity)>2048)return reply('invalid',400);
    const body=await request.json().catch(()=>null);
    if(typeof body?.passphrase!=='string' || typeof body.name!=='string' ||
       typeof body.token!=='string'|| !/^[0-9a-f-]{36}$/i.test(body.token))return reply('invalid',400);
    const name=body.name.trim().replace(/\s+/gu,' ');
    if(!name || name.length>72 || /[\p{Cc}\p{Cf}]/u.test(name))return reply('invalid',400);
    const song=typeof body.song==='string'?body.song.trim().replace(/\s+/gu,' '):'';
    if(!song || song.length>140 || /[\p{Cc}]/u.test(song))return reply('song_required',400);
    if(!env.EVENT_PASSPHRASE)return reply('unavailable',503);
    const [actual,expected]=await Promise.all([digest(body.passphrase),digest(env.EVENT_PASSPHRASE)]);
    if(!crypto.subtle.timingSafeEqual(actual,expected))return reply('denied',403);
    const normalized=name.normalize('NFKC').toLowerCase();
    try {
      // One atomic write, including the closing condition. Identical retries are safe
      // even if the first response was lost on festival Wi-Fi.
      const inserted=await env.DB.prepare(
        `INSERT OR IGNORE INTO tickets(name,normalized,token,song)
         SELECT ?,?,?,? WHERE NOT EXISTS (SELECT 1 FROM draw)
         ON CONFLICT(token) DO UPDATE SET song=excluded.song
         WHERE tickets.normalized=excluded.normalized AND tickets.song IS NULL`
      ).bind(name,normalized,body.token,song).run();
      if(inserted.meta.changes)return reply('entered',201);
      const existing=await env.DB.prepare(
        'SELECT EXISTS(SELECT 1 FROM draw) AS closed, EXISTS(SELECT 1 FROM tickets WHERE token=? AND normalized=? AND song=?) AS retry'
      ).bind(body.token,normalized,song).first();
      if(existing.closed)return reply('closed',409);
      return existing.retry?reply('entered',200):reply('duplicate',409);
    }catch{return reply('unavailable',503);}
  }
};
