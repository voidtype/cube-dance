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
const now = () => Math.floor(Date.now()/1000);
const pin = () => Array.from(crypto.getRandomValues(new Uint8Array(8)),
  n => 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'[n & 31]).join('');
const expired = () => new Problem(410, 'Session expired or disconnected. Pair again in Studio.');

export function studio(db, role, key) {
  // Role is selected by the endpoint. An agent key can never authenticate as an owner.
  const match = (role === 'agent' ? 'agent' : 'owner') + ' = ? AND expires > unixepoch()';
  const sql = (query, ...values) => db.prepare(query).bind(...values);
  const changed = async () => {
    if (!await sql('SELECT 1 FROM sessions WHERE '+match,key).first()) throw expired();
    throw new Problem(409,'Draft changed. Read the latest revision before editing or submitting.');
  };
  return {
    async start(initial, pairable) {
      const owner = crypto.randomUUID(), code = pairable ? pin() : null, expires = now()+600;
      await sql('INSERT INTO sessions(id,owner,pin,expires,draft) VALUES(?,?,?,?,?)',
        crypto.randomUUID(),owner,code,expires,JSON.stringify(initial)).run();
      return {owner, code, expires, revision:1};
    },
    async pair({code}) {
      const agent = crypto.randomUUID();
      const row = await sql(`UPDATE sessions SET agent=?, pin=NULL, expires=unixepoch()+7200
        WHERE pin=? AND expires>unixepoch() RETURNING expires, revision`,agent,code).first();
      if (!row) throw new Problem(410,'Code expired or already used. Ask for a new code.');
      return {key:agent,...row};
    },
    async read(since=0) {
      const row = await sql(`SELECT revision, expires, agent IS NOT NULL AS paired, preview,
        CASE WHEN revision!=? THEN draft END AS draft,
        (SELECT receipt FROM submissions WHERE session_id=sessions.id AND revision=sessions.revision) AS receipt
        FROM sessions WHERE ${match}`,since,key).first();
      if (!row) throw expired();
      return {...row, paired:!!row.paired, preview:JSON.parse(row.preview),
        draft:row.draft ? JSON.parse(row.draft) : undefined};
    },
    async write({revision,draft}) {
      const row = await sql(`UPDATE sessions SET draft=?, revision=revision+1, preview=NULL
        WHERE ${match} AND revision=? RETURNING revision`,JSON.stringify(draft),key,revision).first();
      return row || changed();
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
        ON CONFLICT(session_id,revision) DO NOTHING RETURNING receipt,revision,credit,title`,credit,key,revision).first();
      if (row) return row;
      const current = await this.read();
      if (current.revision !== revision) return changed();
      if (!current.receipt) throw new Problem(400,'Give the program a name and add Python code first.');
      return sql('SELECT receipt,revision,credit,title FROM submissions WHERE receipt=?',current.receipt).first();
    },
    async disconnect() {
      await sql('DELETE FROM sessions WHERE owner=?',key).run();
      return {disconnected:true};
    }
  };
}
