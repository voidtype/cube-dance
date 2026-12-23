// Run against a disposable local Wrangler instance only. See README.md.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {randomUUID} from 'node:crypto';

const url='http://127.0.0.1:8796/entry';
const origin='https://voidtype.github.io';
const token=randomUUID();
async function enter(name,device=token,passphrase='rehearsal',site=origin) {
  const res=await fetch(url,{method:'POST',headers:{origin:site,'Content-Type':'application/json'},
    body:JSON.stringify({name,token:device,passphrase})});
  assert.equal(res.headers.get('Access-Control-Allow-Origin'),origin);
  return (await res.json()).status;
}
const sql=(...args)=>JSON.parse(execFileSync('wrangler',
  ['d1','execute','stumpy-midnight-2026','--local','--json',...args],{encoding:'utf8'}));
assert.equal((await fetch(url,{headers:{origin}})).status,405);
assert.equal(await enter('Guest',token,'wrong'),'denied');
assert.equal(await enter('Guest',token,'rehearsal','https://example.org'),'denied');
assert.equal(await enter('  '),'invalid');
assert.equal(await enter('One Guest'),'entered');
assert.equal(await enter('One Guest'),'entered'); // lost response
assert.equal(await enter('Other Guest'),'duplicate');
assert.equal(await enter('  ONE   guest ',randomUUID()),'duplicate');
const race=await Promise.all([enter('Second',randomUUID()),enter('second',randomUUID())]);
assert.deepEqual(race.sort(),['duplicate','entered']);
const count=()=>sql('--command','SELECT count(*) AS n FROM tickets')[0].results[0].n;
assert.equal(count(),2);
const draw=()=>sql('--file','draw.sql').at(-1).results[0];
const winner=draw();
assert.ok(winner.name);
assert.deepEqual(draw(),winner);
assert.equal(await enter('Late',randomUUID()),'closed');
assert.equal(count(),2);
console.log('Passed validation, duplicates, concurrent entry, replay, draw and closing checks.');
