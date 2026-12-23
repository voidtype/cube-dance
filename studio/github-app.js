// Only the backend can mint a short-lived token, limited to this repository.
import {sign} from 'node:crypto';
import {Buffer} from 'node:buffer';

export const repository='voidtype/cube-dance';
export const repoId=1254918790;
const encode=part=>Buffer.from(JSON.stringify(part)).toString('base64url');

export async function installationToken(secret,send=fetch) {
  const {client_id,pem}=JSON.parse(secret);
  const now=Math.floor(Date.now()/1000);
  const data=encode({alg:'RS256',typ:'JWT'})+'.'+encode({iss:client_id,iat:now-60,exp:now+540});
  const jwt=data+'.'+sign('RSA-SHA256',Buffer.from(data),pem).toString('base64url');
  const headers={'User-Agent':'Cube-Dance-Studio','Accept':'application/vnd.github+json',
    Authorization:'Bearer '+jwt,'Content-Type':'application/json'};
  const api='https://api.github.com';
  const installation=await send(api+'/repos/'+repository+'/installation',{headers,redirect:'manual'});
  if (!installation.ok) throw Error('Check the GitHub App installation.');
  const {id}=await installation.json();
  const result=await send(api+'/app/installations/'+id+'/access_tokens',{
    method:'POST',headers,redirect:'manual',
    body:JSON.stringify({repository_ids:[repoId],permissions:{contents:'write',pull_requests:'write'}})
  });
  if (!result.ok) throw Error('GitHub App permission check failed.');
  return (await result.json()).token;
}
