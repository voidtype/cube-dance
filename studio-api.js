export const endpoint = ['localhost','127.0.0.1'].includes(location.hostname)
  ? 'http://127.0.0.1:8794' : 'https://cube-dance-studio.pollack-evan.workers.dev';

export async function request(path, body, key) {
  const headers = {'Content-Type':'application/json'};
  if (key) headers.Authorization = 'Bearer ' + key;
  const response = await fetch(endpoint + path,{
    method:'POST',headers,body:JSON.stringify(body),signal:AbortSignal.timeout(12000),
    credentials:'omit',referrerPolicy:'no-referrer'
  }).catch(()=>{ throw new Error('Studio offline. Check your connection and retry.'); });
  const data = await response.json().catch(()=>({error:'Studio unavailable. Try again shortly.'}));
  if (!response.ok || data.error) throw Object.assign(new Error(data.error),{status:response.status});
  return data;
}
