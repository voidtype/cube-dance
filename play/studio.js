const {livePrompt} = await import('./ai-help.js'+new URL(import.meta.url).search);
const {endpoint,request} = await import('./studio-api.js'+new URL(import.meta.url).search);
const $ = id => document.getElementById(id);
const pairing = $('pair-dialog'), sending = $('send-dialog');
const pairNote = pairing.querySelector('[role=status]'), sendNote = sending.querySelector('[role=status]');
const form = sending.querySelector('form'), link = $('ed-link');
const STORE = 'cube.studio.live.v1';
const same = (a,b) => ['name','trigger','code','goal'].every(k=>a[k]===b[k]);
const clean = s => s.trim().replace(/\s+/g,' ');
function externalLink(text,url) {
  return Object.assign(document.createElement('a'),{textContent:text,href:url,target:'_blank',rel:'noopener noreferrer'});
}
const pullLink=pr=>externalLink('GitHub PR #'+pr+' ↗','https://github.com/voidtype/cube-dance/pull/'+pr);

export function connectStudio({snapshot,apply,warm}) {
  let session, editing, conflict, timer, busy=false, retry=0, feedback, manual, pending;
  let socket, reconnect, backoff=1000, again=false, creating=false;
  let copiedUntil=0;
  const instruction=$('ed-instruction');
  const current = () => {
    const {name,trigger,goal,code} = snapshot();
    return {name:clean(name),trigger:clean(trigger),goal,code};
  };
  try {
    session=JSON.parse(localStorage.getItem(STORE) || sessionStorage.getItem('cube.studio.tab.v1'));
    sessionStorage.removeItem('cube.studio.tab.v1');
  } catch {}
  function persist() {
    try {
      if (session) localStorage.setItem(STORE,JSON.stringify(session));
      else localStorage.removeItem(STORE);
    } catch {} // Private browsing can still pair until reload.
  }
  function active(s) {return !!s && s===session && editing===s.draftKey;}
  function display(message) {
    const s=session;
    const entry=$('btn-edit');
    entry.textContent=active(s) ? (conflict?'Studio · conflict':s.paired?'Studio · v'+s.revision:'Studio · linking') : 'Studio';
    entry.classList.toggle('active',active(s) && s.paired);
    $('ed-pair').textContent=s?.paired && active(s) ? 'AI connected' : 'Connection';
    $('pair-intro').hidden=!!s;
    $('pair-live').hidden=!s;
    $('pair-wait').hidden=!s?.code;
    $('pair-code').textContent=s?.code || '';
    $('ed-conflict').hidden=!conflict;
    $('ed-submit').disabled=!!conflict;
    $('ed-copy').disabled=creating || !!conflict;
    $('pair-start').disabled=creating;
    $('ed-copy').textContent=creating ? 'Connecting…' : 'Copy for AI';
    if (s) {
      $('pair-progress').textContent=(active(s) ? '' : 'Another draft is connected. Open it from History or disconnect it first. ')+
        (s.paired ? 'Your AI can edit and publish this Python on GitHub.' : 'Waiting for your AI to open the draft.')+
        ' Access expires after seven days of inactivity. Disconnect to revoke it now. Your local copy and submissions stay saved.';
    }
    instruction.textContent=creating ? 'Starting your live preview…' :
      !s ? 'Copy once, paste into your AI chat and press Send.' :
      !active(s) ? 'A different draft is linked. See Connection.' :
      copiedUntil>Date.now() ? 'Copied! Paste into your AI chat (⌘V or Ctrl+V) and press Send.' :
      !s.paired ? 'Paste the message into your AI chat and press Send. Keep Studio open.' :
      'Keep chatting. New versions play even after you go back to the cube.';
    const saved=s && active(s) ? s : manual;
    const submitted=saved?.receipt && same(current(),saved.base) && !conflict;
    $('ed-submit').textContent=submitted ? 'View receipt' : 'Submit visual ↗';
    if (submitted && !message) {
      link.replaceChildren(saved.pr ? pullLink(saved.pr) : 'Saved #'+saved.receipt+' · PR pending');
      return;
    }
    link.textContent=message ?? (s ? (!active(s) ? 'Other draft linked' :
      conflict ? 'Choose a version' : !same(current(),s.base) ? 'Syncing…' :
      s.paired ? 'Version '+s.revision : 'Waiting for AI…') : '');
  }
  function unwatch() {
    clearTimeout(reconnect);
    const old=socket;
    socket=null;
    old?.close();
  }
  function watch() {
    const s=session;
    if (!active(s) || !s.room || socket) return;
    const lost=()=>{
      socket=null;
      if (!active(s)) return;
      reconnect=setTimeout(watch,backoff);
      backoff=Math.min(backoff*2,30000);
      queue(0);
    };
    try {
      const ws=socket=new WebSocket(endpoint.replace(/^http/,'ws')+'/watch/'+s.room);
      ws.onopen=()=>{if (socket===ws) {backoff=1000;queue(0);}};
      ws.onmessage=e=>{if (socket===ws && e.data==='sync') queue(0);};
      ws.onclose=()=>{if (socket===ws) lost();};
    } catch {lost();}
  }
  function queue(delay=0) {
    clearTimeout(timer);
    if (!active(session) || conflict || document.hidden) return;
    if (busy) {again=true;return;}
    timer=setTimeout(sync,delay);
  }
  function clear(message) {
    clearTimeout(timer);
    unwatch();
    session=conflict=feedback=null;
    copiedUntil=0;
    $('pair-wait').open=false;
    $('pair-manual').value='';
    $('pair-manual').hidden=true;
    persist(); display(message);
  }
  function accept(s,row) {
    if ((!s.paired && row.paired) || row.draft) copiedUntil=0;
    Object.assign(s,{paired:row.paired,expires:row.expires,receipt:row.receipt,pr:row.pr});
    if (!s.room && row.room) {s.room=row.room;watch();}
    if (row.paired) delete s.code;
    if (row.draft) {
      if (!same(current(),s.base) && !same(current(),row.draft)) {
        conflict=row; display(); return;
      }
      s.base=row.draft; s.revision=row.revision;
      if (!same(current(),s.base) || s.paired) {
        feedback=null; apply(s.base);
      }
    }
    persist(); display();
  }
  async function sync() {
    const s=session;
    if (!s || !active(s) || conflict || busy) return;
    busy=true;
    try {
      const draft=current();
      if (!same(draft,s.base)) {
        const row=await request('/write',{revision:s.revision,draft},s.owner);
        if (s!==session) return;
        Object.assign(s,{base:draft,revision:row.revision,expires:row.expires,receipt:null});
        again=true; // a connection check may have arrived during this write
        persist(); display();
      } else {
        const row=await request('/read',{since:s.revision},s.owner);
        if (!active(s)) return;
        // A real browser round trip, even when WebSockets fall back to polling.
        // Never acknowledge a different draft, unresolved conflict or stale packet.
        if (row.packet && !row.connected && !document.hidden && same(current(),s.base)) {
          display('Checking AI connection…');
          await request('/ack',{packet:row.packet},s.owner);
          if (!active(s)) return;
          row.connected=row.paired=true;
          copiedUntil=0;
        }
        accept(s,row);
      }
      if (active(s) && feedback && same(feedback.draft,s.base)) {
        const sent=feedback;
        await request('/preview',{revision:s.revision,result:sent.result,error:sent.error},s.owner);
        if (feedback===sent) feedback=null;
      }
      retry=0;
    } catch(err) {
      if (!active(s)) return;
      if (err.status===410) clear('Session ended. Choose Copy for AI again.');
      else if (err.status===409) {
        try {
          const row=await request('/read',{since:0},s.owner);
          if (active(s)) accept(s,row);
        } catch {display('Reconnect to sync');retry=5000;}
      } else { display(err.message); retry=Math.min(30000,(retry||2000)*2); }
    } finally {
      busy=false;
      const idle=socket?.readyState===1 ? 30000 : 2000;
      queue(retry || (again ? 0 : active(session) && !same(current(),session.base) ? 350 : idle));
      again=false;
    }
  }
  function resolve(useAI) {
    const row=conflict;
    conflict=null;
    if (useAI) {feedback=null; apply(row.draft);}
    session.base=row.draft; session.revision=row.revision;
    persist(); display(); queue(0);
  }
  $('ed-theirs').onclick=()=>resolve(true);
  $('ed-mine').onclick=()=>resolve(false);
  document.addEventListener('visibilitychange',()=>queue());
  window.addEventListener('online',()=>{watch();queue();});
  window.addEventListener('pagehide',unwatch);
  window.addEventListener('pageshow',()=>{watch();queue();});

  for (const dialog of [pairing,sending]) dialog.querySelector('.dismiss').onclick=()=>dialog.close();
  pairing.addEventListener('close',()=>{
    $('pair-manual').value='';
    $('pair-manual').hidden=true;
  });
  $('ed-library').href=endpoint+'/library/';
  $('pair-url').value=endpoint+'/mcp';
  $('pair-url').onclick=e=>e.target.select();
  $('ed-pair').onclick=()=>{
    pairNote.textContent='';
    display(); pairing.showModal();
  };
  $('pair-address').onclick=async()=>{
    try { await navigator.clipboard.writeText($('pair-url').value); pairNote.textContent='Server address copied.'; }
    catch { $('pair-url').select(); pairNote.textContent='Copy the selected address.'; }
  };
  // Start the clipboard operation in the click gesture, including on Safari.
  // Only the draft-scoped agent key goes into the prompt, never the owner key.
  async function clipboard(message) {
    try {await navigator.clipboard.writeText(message);return true;}
    catch {return false;}
  }
  function selectMessage(message) {
    const manual=$('pair-manual');
    manual.value=message;manual.hidden=false;
    if (!pairing.open) pairing.showModal();
    manual.focus();manual.select();
    pairNote.textContent='Copy the selected message (⌘C or Ctrl+C), paste it into your AI chat and press Send.';
  }
  async function invite(mcp=false) {
    if (creating || conflict) return;
    if (session && (!active(session) || !session.key)) {
      $('ed-pair').click();
      pairNote.textContent='Disconnect the previous session before starting a new one.';
      return;
    }
    const base=current(),draftKey=editing;
    const key=session?.key || crypto.randomUUID();
    const message=livePrompt(endpoint,key,base,snapshot().change.trim(),$('ed-err').textContent);
    const copied=!mcp && clipboard(message);
    creating=true;
    display();
    warm();
    try {
      if (!session) {
        const row=await request('/invite',{key,draft:base,check:true});
        session={...row,key,base,draftKey};
        persist();
      }
      creating=false;
      display();watch();queue();
      if (mcp) {$('pair-wait').open=true;return;}
      if (!await copied) selectMessage(message);
      else {
        copiedUntil=Date.now()+12000;
        display();
      }
    } catch(err) {
      creating=false;
      display();
      const note=err.message+' Choose Copy for AI again before pasting.';
      if (pairing.open) pairNote.textContent=note;
      else instruction.textContent=note;
    }
  }
  $('pair-start').onclick=()=>invite(true);
  $('pair-copy').onclick=async()=>{
    const message=[
      'Use my Cube Dance Studio MCP server at '+endpoint+'/mcp.',
      'Call pair_studio with code '+session.code+' once. Keep the key private. Before programming, call read_studio until it returns connected:true and my draft. If still waiting after ten seconds, stop and help me reconnect.',
      'Use update_visual for each revision. Studio previews automatically. Read the result and fix any errors.',
      'Only call submit_visual with publicSource:true after I approve my credit and publishing this exact Python revision publicly on GitHub, including comments.'
    ].join('\n');
    if (await clipboard(message)) pairNote.textContent='Copied. Paste into your AI chat and press Send.';
    else selectMessage(message);
  };
  $('pair-end').onclick=async()=>{
    const s=session;
    try {
      await request('/disconnect',{},s.owner);
      if (session===s) clear('Disconnected');
      pairing.close();
    } catch(err){pairNote.textContent=err.message;}
  };
  // Track the immutable receipt, even if an agent edits the draft while GitHub works.
  let tracking;
  function showReceipt(target,row) {
    form.hidden=true;
    $('send-title').textContent='Saved to the library';
    const receipt=row.receipt, started=Date.now();
    const watch=tracking={};
    const library=externalLink('Library #'+receipt+' ↗',endpoint+'/library/#'+receipt);
    const status=document.createElement('p');
    const links=document.createElement('div');
    links.className='review-links';
    links.append(library);
    sendNote.replaceChildren(row.title+(row.credit?' by '+row.credit:''),status,links);
    async function refresh() {
      if (watch!==tracking) return;
      if (row.pr) {
        status.textContent='Your Python is public on GitHub and ready for review.';
        links.prepend(pullLink(row.pr));
        if (target.receipt===receipt) {
          target.pr=row.pr;
          if (target===session) persist();
          display();
        }
        return;
      }
      const elapsed=Date.now()-started;
      status.textContent=elapsed<20000 ? 'Waiting for GitHub to create your pull request…' :
        'GitHub review is still pending. Your file is saved. Check the library later without resubmitting.';
      if (elapsed>300000 || target.expires*1000<=Date.now()) return;
      setTimeout(async()=>{
        if (watch!==tracking) return;
        try {row=await request('/review',{receipt},target.owner);}
        catch { /* A status check cannot undo a successful submission. */ }
        refresh();
      },elapsed<20000 ? 1800 : 15000);
    }
    refresh();
  }
  $('ed-submit').onclick=()=>{
    pending=current();
    const target=active(session) ? session : manual;
    if (target?.receipt && same(pending,target.base)) {
      showReceipt(target,{receipt:target.receipt,pr:target.pr,title:pending.name});
      sending.showModal();
      return;
    }
    tracking=null;
    $('send-title').textContent='Submit visual';
    form.hidden=false;
    sendNote.textContent='';
    $('send-summary').textContent=[pending.name,pending.trigger].filter(Boolean).join(' · ');
    sending.showModal();
    $('send-credit').focus();
  };
  form.onsubmit=async e=>{
    e.preventDefault();
    const button=form.querySelector('button'), credit=clean($('send-credit').value);
    const s=session && active(session) ? session : null;
    if (!pending.name || !pending.code.trim()) {sendNote.textContent='Add a program name and Python code first.';return;}
    if (!credit) {sendNote.textContent='Enter your name or alias.';return;}
    if (!same(current(),pending) || conflict) {sendNote.textContent='The draft changed. Close this window and review the new version first.';return;}
    if (s && !same(pending,s.base)) {sendNote.textContent='Wait for your changes to sync, then try again.';queue(0);return;}
    button.disabled=true;
    const submitted=pending;
    sendNote.textContent='Saving to the event library…';
    try {
      // Manual submissions never upload the private idea or AI question.
      if (!s && (!manual || !same(manual.base,submitted) || manual.expires*1000<=Date.now()))
        manual={...await request('/manual',{...submitted,goal:''}),base:submitted};
      const target=s || manual;
      const row=await request('/submit',{revision:target.revision,credit,publicSource:true},target.owner);
      if (target.revision===row.revision) Object.assign(target,{receipt:row.receipt,pr:row.pr});
      if (s) persist();
      if (pending===submitted) showReceipt(target,row);
      display();
    } catch(err) {sendNote.textContent=err.message;queue(0);}
    finally {button.disabled=false;}
  };
  return {
    copy:()=>invite(),
    connected() {return !!session && active(session);},
    resume() {
      return session && {key:session.draftKey,isolated:true,...session.base};
    },
    rename(key) {
      if (session && active(session)) {
        session.draftKey=key;
        persist();
      }
      editing=key;
      display();
      queue(0);
    },
    open(key) {
      editing=key; conflict=feedback=null;
      unwatch();
      if (active(session)) {warm();watch();}
      display();queue(0);
    },
    changed() {
      feedback=null;
      if (session && active(session)) {display();queue(350);}
      else display();
    },
    preview(error='') {
      if (session && active(session)) {
        feedback={draft:current(),result:error?'error':'running',error:error.slice(-2000)};
        queue(0);
      }
    }
  };
}
