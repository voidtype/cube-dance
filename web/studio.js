const {endpoint,request} = await import('./studio-api.js'+new URL(import.meta.url).search);
const $ = id => document.getElementById(id);
const pairing = $('pair-dialog'), sending = $('send-dialog');
const pairNote = pairing.querySelector('[role=status]'), sendNote = sending.querySelector('[role=status]');
const form = sending.querySelector('form'), link = $('ed-link');
const STORE = 'cube.studio.tab.v1';
const same = (a,b) => ['name','trigger','code','goal'].every(k=>a[k]===b[k]);
const clean = s => s.trim().replace(/\s+/g,' ');

export function connectStudio({snapshot,apply}) {
  let session, editing, conflict, timer, busy=false, retry=0, feedback, manual, pending;
  const current = () => {
    const {name,trigger,goal,code} = snapshot();
    return {name:clean(name),trigger:clean(trigger),goal,code};
  };
  try { session=JSON.parse(sessionStorage.getItem(STORE)); } catch {}
  function persist() {
    try {
      if (session) sessionStorage.setItem(STORE,JSON.stringify(session));
      else sessionStorage.removeItem(STORE);
    } catch {} // Private browsing can still pair until reload.
  }
  function display(message) {
    const s=session;
    $('ed-pair').textContent = !s ? 'Pair with AI' : s.paired ? 'AI connected' : 'Pairing…';
    $('pair-intro').hidden=!!s;
    $('pair-live').hidden=!s;
    $('pair-wait').hidden=!!s?.paired;
    $('pair-code').textContent=s?.code || '';
    $('ed-conflict').hidden=!conflict;
    $('ed-submit').disabled=!!conflict;
    if (s) {
      const time = new Date(s.expires*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
      $('pair-progress').textContent=s.paired
        ? 'Connected until '+time+'. New AI revisions preview automatically in an isolated player. Ask your AI to submit when ready, or use Submit visual.'
        : 'Waiting for your AI until '+time+'.';
    }
    link.textContent=message ?? (s ? (s.draftKey!==editing ? 'Other draft paired' :
      conflict ? 'Choose a version' : !same(current(),s.base) ? 'Syncing…' :
      s.receipt ? 'Sent #'+s.receipt+' · v'+s.revision : 'Version '+s.revision) : '');
  }
  function queue(delay=2500) {
    clearTimeout(timer);
    if (session && editing===session.draftKey && !conflict && !document.hidden)
      timer=setTimeout(sync,delay);
  }
  function active(s) {return s===session && editing===s.draftKey;}
  function clear(message) {
    clearTimeout(timer);
    session=conflict=feedback=null;
    persist(); display(message);
  }
  function accept(s,row) {
    Object.assign(s,{paired:row.paired,expires:row.expires,receipt:row.receipt});
    if (row.paired) {
      delete s.code;
      $('pair-manual').value='';
      $('pair-manual').hidden=true;
      pairNote.textContent='';
    }
    if (row.draft) {
      if (!same(current(),s.base) && !same(current(),row.draft)) {
        conflict=row; display(); return;
      }
      s.base=row.draft; s.revision=row.revision;
      if (!same(current(),s.base)) { feedback=null; apply(s.base); }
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
        Object.assign(s,{base:draft,revision:row.revision,receipt:null});
        persist(); display();
      } else {
        const row=await request('/read',{since:s.revision},s.owner);
        if (!active(s)) return;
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
      if (err.status===410) clear('Session ended. Pair again.');
      else if (err.status===409) {
        try {
          const row=await request('/read',{since:0},s.owner);
          if (active(s)) accept(s,row);
        } catch {display('Reconnect to sync');retry=5000;}
      } else { display(err.message); retry=Math.min(30000,(retry||2000)*2); }
    } finally {
      busy=false;
      queue(retry || (session && !same(current(),session.base) ? 650 : 2500));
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
  document.addEventListener('visibilitychange',()=>queue(0));

  for (const dialog of [pairing,sending]) dialog.querySelector('.dismiss').onclick=()=>dialog.close();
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
  $('pair-start').onclick=async()=>{
    const base=current(),draftKey=editing;
    $('pair-start').disabled=true;
    try {
      const row=await request('/start',base);
      session={...row,base,draftKey};
      pairNote.textContent=''; $('pair-manual').hidden=true;
      persist();display();queue();
    } catch(err) {pairNote.textContent=err.message;}
    finally {$('pair-start').disabled=false;}
  };
  $('pair-copy').onclick=async()=>{
    const message=[
      'Connect to my Cube Dance Studio using the remote MCP server at '+endpoint+'/mcp.',
      'Call pair_studio with code '+session.code+' once. Keep the returned key private. Use read_studio to see my draft and ask me what I want.',
      'Use update_visual for each revision. Studio previews updates automatically in isolation. Read the preview result before fixing errors.',
      'Only call submit_visual when I explicitly ask, with my chosen name and the revision I approve.',
      'If you cannot access these tools, explain how to add the server, or guide me through Copy for AI and Paste code instead.'
    ].join('\n');
    try {await navigator.clipboard.writeText(message);pairNote.textContent='Copied. Paste into your AI chat and press Send.';}
    catch {
      const manual=$('pair-manual');manual.value=message;manual.hidden=false;manual.select();
      pairNote.textContent='Copy the selected message and paste it into your AI chat.';
    }
  };
  $('pair-end').onclick=async()=>{
    const s=session;
    try {
      await request('/disconnect',{},s.owner);
      if (session===s) clear('Disconnected');
      pairing.close();
    } catch(err){pairNote.textContent=err.message;}
  };
  $('ed-submit').onclick=()=>{
    pending=current();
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
    try {
      // Manual submissions never upload the private idea or AI question.
      if (!s && (!manual || !same(manual.base,pending) || manual.expires*1000<=Date.now()))
        manual={...await request('/manual',{...pending,goal:''}),base:pending};
      const target=s || manual;
      const row=await request('/submit',{revision:target.revision,credit},target.owner);
      if (target.revision===row.revision) target.receipt=row.receipt;
      if (s) persist();
      form.hidden=true;
      sendNote.textContent='Received #'+row.receipt+' · '+row.title+' by '+row.credit+'. You can close this window.';
      display('Sent #'+row.receipt);
    } catch(err) {sendNote.textContent=err.message;queue(0);}
    finally {button.disabled=false;}
  };
  return {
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
      if (session?.paired && session.expires*1000<=Date.now()) clear();
      display();queue(0);
    },
    close() {editing=null;clearTimeout(timer);},
    changed() {
      feedback=null;
      if (session && active(session)) {display();queue(650);}
      else display(manual?.receipt && same(current(),manual.base) ? 'Sent #'+manual.receipt : '');
    },
    preview(error='') {
      if (session && active(session)) {
        feedback={draft:current(),result:error?'error':'running',error:error.slice(-2000)};
        queue(0);
      }
    }
  };
}
