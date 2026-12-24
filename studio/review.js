// The optional GitHub integration has a fixed destination. No caller
// controls a path, ref, commit message, PR title or Markdown.
import {installationToken,repository as repo,repoId} from './github-app.js';
const base='https://api.github.com/repos/'+repo;
function encode(text) {
  const bytes=new TextEncoder().encode(text);
  let str='';
  for(let i=0;i<bytes.length;i+=8192) str+=String.fromCharCode(...bytes.subarray(i,i+8192));
  return btoa(str);
}
export async function openReview(row,token,send=fetch) {
  async function github(path,method='GET',data,missing=false) {
    const response=await send(base+path,{method,redirect:'manual',headers:{
      'User-Agent':'Cube-Dance-Studio','Accept':'application/vnd.github+json',
      Authorization:'Bearer '+token,'Content-Type':'application/json'
    },body:data ? JSON.stringify(data) : undefined});
    if (missing && response.status===404) return null;
    if (!response.ok) throw Error('GitHub '+response.status);
    return response.json();
  }
  const info=await github('');
  if (info.id!==repoId || info.full_name!==repo || !Number.isSafeInteger(row.receipt))
    throw Error('Unexpected destination repository.');
  const branch='studio-review-'+row.receipt, path='/contents/submissions/'+row.receipt+'.json';
  const review='https://cube-dance-studio.pollack-evan.workers.dev/library/#'+row.receipt;
  const title='Review Cube Dance visual #'+row.receipt;
  const [existing]=await github('/pulls?state=all&head=voidtype:'+branch);
  if (existing) return existing.number;
  const ref=await github('/git/ref/heads/'+branch,'GET',null,true);
  if (!ref) {
    const main=await github('/git/ref/heads/'+info.default_branch);
    await github('/git/refs','POST',{ref:'refs/heads/'+branch,sha:main.object.sha});
  }
  const content=encode(JSON.stringify({receipt:row.receipt,review},null,2)+'\n');
  const file=ref && await github(path+'?ref='+branch,'GET',null,true);
  if (!file) await github(path,'PUT',{branch,message:title,content});
  else if (file.content?.replace(/\s/g,'')!==content) throw Error('Conflicting review file.');
  const pr=await github('/pulls','POST',{title,base:info.default_branch,head:branch,
    body:'[Review the source in the event library]('+review+'). The event passphrase is required. This PR contains a receipt only. Merging does not execute or publish the visual.'});
  return pr.number;
}

// Fast path claims only this submission. Cron recovers missed work and retries
// failures. Both paths take the same lease, and openReview checks GitHub on retry.
export async function deliverReview(env,receipt=null) {
  if (!env.GITHUB_APP) return;
  const db=env.DB;
  const row=await db.prepare(`UPDATE review_queue SET retry_at=unixepoch()+120
    WHERE receipt=(SELECT receipt FROM review_queue WHERE pr IS NULL AND retry_at<=unixepoch()
                   AND (?1 IS NULL OR receipt=?1)
                   ORDER BY retry_at,receipt LIMIT 1) RETURNING receipt`).bind(receipt).first();
  if (!row) return;
  const pr=await openReview(row,await installationToken(env.GITHUB_APP));
  if (!Number.isSafeInteger(pr) || pr<1) throw Error('Missing GitHub PR number.');
  await db.prepare('UPDATE review_queue SET pr=? WHERE receipt=?').bind(pr,row.receipt).run();
  return pr;
}
