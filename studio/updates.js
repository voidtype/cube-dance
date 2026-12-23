import {DurableObject} from 'cloudflare:workers';

// Per-draft doorbell. The socket can only signal a new read. No source or
// credentials flow through the room, and D1 remains the authority on versions.
export class DraftUpdates extends DurableObject {
  fetch() {
    const [client,server]=Object.values(new WebSocketPair());
    this.ctx.acceptWebSocket(server);
    return new Response(null,{status:101,webSocket:client});
  }
  changed() {
    for (const socket of this.ctx.getWebSockets()) {
      try { socket.send('sync'); } catch { /* the reconnect reads current state */ }
    }
  }
  webSocketMessage(socket) { socket.close(1008,'Receive only'); }
  webSocketClose(socket,code) {
    if (code!==1006) socket.close(1000);
  }
}

export async function watch(request,env,room) {
  if (request.headers.get('Upgrade')?.toLowerCase()!=='websocket')
    return new Response(null,{status:426});
  if (!/^[a-f0-9-]{36}$/.test(room) ||
      !await env.DB.prepare('SELECT 1 FROM sessions WHERE id=? AND expires>unixepoch()').bind(room).first())
    return new Response(null,{status:404});
  return env.UPDATES.getByName(room).fetch(request);
}
