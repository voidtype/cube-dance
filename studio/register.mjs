// One-time, loopback-only GitHub App manifest handoff. No login tokens are
// taken from the browser. GitHub sends the app key directly to this process.
import {createServer} from 'node:http';
import {mkdirSync,writeFileSync,existsSync} from 'node:fs';
import {randomBytes} from 'node:crypto';
import {homedir} from 'node:os';
import {join} from 'node:path';
import {repository} from './github-app.js';

const folder=join(homedir(),'Library','Application Support','Cube Dance','Studio');
const file=join(folder,'github-app.json');
if (existsSync(file)) throw Error('App already registered. Refusing to replace its private key.');
const state=randomBytes(32).toString('hex');
const base='http://127.0.0.1:8798';
const manifest={
  name:'Cube Dance Reviews '+randomBytes(3).toString('hex'),
  url:'https://github.com/'+repository,
  redirect_url:base+'/registered',
  public:false,
  // The scheduled queue needs no webhooks. Even an inactive hook object
  // requires its own URL in GitHub's manifest schema, so omit it entirely.
  default_permissions:{contents:'write',pull_requests:'write'}
};
const server=createServer(async(req,res)=>{
  res.setHeader('Cache-Control','no-store');
  res.setHeader('Referrer-Policy','no-referrer');
  res.setHeader('Content-Type','text/html; charset=utf-8');
  res.setHeader('Content-Security-Policy',"default-src 'none'; frame-ancestors 'none'; form-action https://github.com");
  if(req.headers.host!=='127.0.0.1:8798'||req.method!=='GET') return res.writeHead(403).end();
  const url=new URL(req.url,base);
  if (url.pathname==='/') {
    return res.end(`<title>Cube Dance · Connect GitHub</title>
      <h1>Connect Cube Dance to GitHub</h1>
      <p>Register a private app on the voidtype account. Grant repository contents and pull request access only for <b>${repository}</b>.</p>
      <form action="https://github.com/settings/apps/new?state=${state}" method="post">
      <input type="hidden" name="manifest" value='${JSON.stringify(manifest)}'>
      <button>Create private GitHub App</button></form>`);
  }
  const code=url.searchParams.get('code');
  if (url.pathname!=='/registered'||url.searchParams.get('state')!==state||!code)
    return res.writeHead(404).end();
  try {
    const response=await fetch('https://api.github.com/app-manifests/'+encodeURIComponent(code)+'/conversions',
      {method:'POST',redirect:'error',headers:{Accept:'application/vnd.github+json','User-Agent':'Cube-Dance-Studio'}});
    if (!response.ok) throw Error();
    const {client_id,pem,slug,owner}=await response.json();
    if (!client_id||!pem||owner?.login!=='voidtype'||!/^[a-z0-9-]+$/.test(slug)) throw Error();
    mkdirSync(folder,{recursive:true,mode:0o700});
    writeFileSync(file,JSON.stringify({client_id,pem}),{mode:0o600,flag:'wx'});
    console.log('App registered. Install only on '+repository);
    res.writeHead(303,{Location:'https://github.com/apps/'+slug+'/installations/new'}).end();
    server.close();
  } catch {res.writeHead(400).end('Registration failed. Check you are signed into voidtype.');}
});
server.listen(8798,'127.0.0.1',()=>console.log('Open '+base));
