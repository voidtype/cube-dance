import {z} from 'zod';

const token = z.string().uuid();
const revision = z.number().int().positive();
const line = max => z.string().trim().max(max).regex(/^[^\p{Cc}\p{Cf}]*$/u);
export const credit = line(72).min(1);
export const draft = z.object({
  name: line(100), trigger: line(160), goal: z.string().max(1800),
  code: z.string().max(65536).refine(s => !s.includes('\0'))
}).strict();
export const update = z.object({revision, draft});
export const submit = z.object({revision, credit});
export const pairing = z.object({code:z.string().trim().toUpperCase().regex(/^[A-Z2-9]{8}$/)});
export const access = z.object({key:token});
export const preview = z.object({revision, result:z.enum(['running','error']), error:z.string().max(2000)});
export class Problem extends Error {
  constructor(status, message) { super(message); this.status = status; }
}
const WEEK = 7*86400;
const now = () => Math.floor(Date.now()/1000);
const pin = () => Array.from(crypto.getRandomValues(new Uint8Array(8)),
  n => 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'[n & 31]).join('');
const expired = () => new Problem(410, 'Session expired or disconnected. Pair again in Studio.');

export function studio(db, role, key, notify=()=>{}) {
  // Role is selected by the endpoint. An agent key can never authenticate as an owner.
  const match = (role === 'agent' ? 'agent' : 'owner') + ' = ? AND expires > unixepoch()';
  const sql = (query, ...values) => db.prepare(query).bind(...values);
  const changed = async () => {
    if (!await sql('SELECT 1 FROM sessions WHERE '+match,key).first()) throw expired();
    throw new Problem(409,'Draft changed. Read the latest revision before editing or submitting.');
  };
  return {
    async start(initial, pairable, agent=null) {
      const owner = crypto.randomUUID(), code = pairable ? pin() : null, expires = now()+(pairable ? WEEK : 600);
      const room=crypto.randomUUID();
      await sql('INSERT INTO sessions(id,owner,pin,expires,draft,agent) VALUES(?,?,?,?,?,?)',
        room,owner,code,expires,JSON.stringify(initial),agent).run();
      return {owner, code, expires, room, revision:1};
    },
    async pair({code}) {
      const agent = crypto.randomUUID();
      const row = await sql(`UPDATE sessions SET agent=coalesce(agent,?), pin=NULL, expires=unixepoch()+${WEEK}
        WHERE pin=? AND expires>unixepoch() RETURNING id,agent,expires,revision`,agent,code).first();
      if (!row) throw new Problem(410,'Code expired or already used. Ask for a new code.');
      notify(row.id);
      return {key:row.agent,expires:row.expires,revision:row.revision};
    },
    async read(since=0) {
      // Only an actual assistant request claims a live invitation. Browser
      // reconciliation never extends an idle session on its own.
      if (role==='agent') {
        const contact=await sql(`UPDATE sessions SET pin=NULL, expires=unixepoch()+${WEEK}
          WHERE ${match} AND (pin IS NOT NULL OR expires<unixepoch()+${WEEK-60}) RETURNING id`,key).first();
        if (contact) notify(contact.id);
      }
      const row = await sql(`SELECT id, revision, expires, agent IS NOT NULL AND pin IS NULL AS paired, preview,
        CASE WHEN revision!=? THEN draft END AS draft,
        (SELECT receipt FROM submissions WHERE session_id=sessions.id AND revision=sessions.revision) AS receipt
        FROM sessions WHERE ${match}`,since,key).first();
      if (!row) throw expired();
      const {id,...data}=row;
      return {...data,...(role==='owner'?{room:id}:{}), paired:!!row.paired, preview:JSON.parse(row.preview),
        draft:row.draft ? JSON.parse(row.draft) : undefined};
    },
    async write({revision,draft}) {
      const row = await sql(`UPDATE sessions SET draft=?, revision=revision+1, preview=NULL, expires=unixepoch()+${WEEK}
        ${role==="agent"?",pin=NULL":""}
        WHERE ${match} AND revision=? RETURNING id,revision,expires`,JSON.stringify(draft),key,revision).first();
      if (!row) return changed();
      notify(row.id);
      return {revision:row.revision,expires:row.expires};
    },
    async feedback({revision,result,error}) {
      const row = await sql(`UPDATE sessions SET preview=? WHERE ${match} AND revision=? RETURNING revision`,
        JSON.stringify({result,error}),key,revision).first();
      return row || changed();
    },
    async submit({revision,credit}) {
      // Copy the exact requested version in one statement, even if an edit races submission.
      const row = await sql(`INSERT INTO submissions(session_id,revision,credit,title,song,source)
        SELECT id, revision, ?, json_extract(draft,'$.name'), json_extract(draft,'$.trigger'), json_extract(draft,'$.code')
        FROM sessions WHERE ${match} AND revision=? AND length(trim(json_extract(draft,'$.name')))>0
        AND length(trim(json_extract(draft,'$.code')))>0
        ON CONFLICT(session_id,revision) DO NOTHING RETURNING session_id,receipt,revision,credit,title`,credit,key,revision).first();
      if (row) {
        const {session_id,...receipt}=row;
        notify(session_id);
        return receipt;
      }
      const current = await this.read();
      if (current.revision !== revision) return changed();
      if (!current.receipt) throw new Problem(400,'Give the program a name and add Python code first.');
      return sql('SELECT receipt,revision,credit,title FROM submissions WHERE receipt=?',current.receipt).first();
    },
    async disconnect() {
      const row=await sql('DELETE FROM sessions WHERE owner=? RETURNING id',key).first();
      if (row) notify(row.id);
      return {disconnected:true};
    }
  };
}
