// Drafts are text only. Opening, pasting, restoring and downloading never run Python.
const {copyForAI, isHelpMessage} = await import('./ai-help.js'+new URL(import.meta.url).search);
const {connectStudio} = await import('./studio.js'+new URL(import.meta.url).search);
const STORE = 'cubePythonDrafts.v1';
const TRIGGER = /(?:^|\n)# Cube Dance trigger: ([^\r\n]*)\r?\n?$/;
const clean = value => value.replace(/\s+/g, ' ').trim();

function fileSource(code, trigger) {
  // Keep the hint below the program so Python line numbers stay in sync with the editor.
  const hint = clean(trigger);
  if (!hint) return code;
  return code.replace(/\n?$/, '\n') + '# Cube Dance trigger: ' + hint + '\n';
}

function pythonOnly(text) {
  // Accept the whole assistant answer if it has exactly one fenced Python block.
  const blocks = [...text.matchAll(/^```(?:python|py)?[ \t]*\r?\n([\s\S]*?)^```[ \t]*\r?$/gim)];
  return blocks.length === 1 ? blocks[0][1] : text;
}

export function createEditor({ run, download, layout, preview:playIsolated, stopPreview }) {
  const panel = document.getElementById('editor');
  const el = id => document.getElementById('ed-' + id);
  const code = el('code'), status = el('status'), error = el('err');
  const fields = ['name', 'goal', 'trigger', 'change', 'code'];
  const snapshot = () => Object.fromEntries(fields.map(id => [id, el(id).value]));
  const studio = connectStudio({snapshot, apply(draft) {
    for (const id of ['name','trigger','goal','code']) el(id).value = draft[id];
    code.scrollTop = code.scrollLeft = 0;
    previous = null;
    error.textContent = '';
    isolated = true;
    changed();
    remember();
    isolate();
  }});
  let isolated = false, initial = true, lastPreview, drafts = [], key, runs = [], previous, storageOK = true;
  try {
    const saved = JSON.parse(localStorage.getItem(STORE) || '[]');
    if (Array.isArray(saved)) drafts = saved.filter(d => d && typeof d.code === 'string');
  } catch { /* Private browsing may allow in-memory drafts only. */ }

  function remember() {
    const draft = { ...snapshot(), isolated, runs, key, error: error.textContent };
    const switched = drafts[0]?.key !== key;
    drafts = [draft, ...drafts.filter(d => d.key !== key)].slice(0, 8);
    if (switched) historyMenu();
    try {
      localStorage.setItem(STORE, JSON.stringify(drafts));
      storageOK = true;
    } catch {
      storageOK = false;
      status.textContent = 'Storage unavailable. Download a copy before leaving.';
    }
  }
  function historyMenu() {
    const menu = el('resume');
    menu.replaceChildren(new Option('History', ''));
    for (const [i, run] of runs.entries()) {
      const label = run.note || run.trigger || 'Preview';
      menu.add(new Option('Run ' + run.number + ' · ' + label.slice(0,42), 'run:' + i));
    }
    for (const [i, d] of drafts.entries()) {
      if (d.key !== key) menu.add(new Option('Draft · ' + [d.name, d.trigger || d.goal].filter(Boolean).join(' / ').slice(0,50), 'draft:' + i));
    }
    menu.hidden = menu.length < 2;
  }
  function changed() {
    const good = runs[0];
    el('restore').disabled = !good || (good.code === code.value && good.trigger === el('trigger').value);
  }
  function setSource(source) {
    const match = source.match(TRIGGER);
    if (match) el('trigger').value = match[1];
    code.value = match ? source.slice(0, match.index) + '\n' : source;
    code.scrollTop = code.scrollLeft = 0;
  }
  function show(draft) {
    stopPreview();
    isolated = !!draft.isolated;
    key = draft.key;
    runs = draft.runs || [];
    previous = null;
    historyMenu();
    for (const id of fields) el(id).value = draft[id] || '';
    setSource(draft.code);
    error.textContent = draft.error || '';
    el('brief').open = false;
    status.textContent = drafts.includes(draft)
      ? 'Draft restored. Run to preview it.'
      : 'Paste a Python file or edit this one. Press ⌘ / Ctrl + Enter to run.';
    changed();
    studio.open(key);
  }
  function open({ base, name, source, goal, trigger, deck, seeded, fresh, draftKey }) {
    if (panel.classList.contains('show')) remember();
    el('base').textContent = '· Deck ' + (deck + 1);
    const id = seeded ? JSON.stringify(['idea',name,goal,trigger]) : draftKey || 'program:' + base;
    const resume = initial && !seeded && !fresh && studio.resume();
    initial = false;
    show((!fresh && drafts.find(d => d.key === (resume?.key || id))) || resume ||
      { key:id, name, goal, trigger, code:source });
    panel.classList.add('show');
    document.body.classList.add('editing');
    layout();
    panel.scrollTop = 0;
    if (matchMedia('(pointer:fine)').matches) code.focus({preventScroll:true});
    else el('close').focus({preventScroll:true});
  }
  function close() {
    stopPreview();
    studio.close();
    remember();
    panel.classList.remove('show');
    document.body.classList.remove('editing');
    layout();
    document.getElementById('btn-edit').focus({preventScroll:true});
  }
  function fail(message) {
    error.textContent = message;
    error.scrollTop = error.scrollHeight;
    el('copy').scrollIntoView({block:'nearest'});
    status.textContent = 'Choose Copy for AI below. It includes this error and your code.';
    changed();
    remember();
  }
  function isolate() {
    status.textContent='Starting isolated preview…';
    const source=code.value;
    playIsolated(source, message=>{
      if (source!==code.value) return;
      studio.preview(message);
      if (message) {
        if (previous) runs=previous;
        previous=null;
        fail(message);
        status.textContent='Isolated preview stopped. Ask your assistant to fix this version.';
        historyMenu();
        return;
      }
      record(false,{ok:true});
      status.textContent='Playing in isolation · live on this device only.';
    });
  }
  function preview(save) {
    if (isolated || studio.connected()) {
      isolated=true;
      if (save) {
        key='copy:'+Date.now();
        remember();
        studio.rename(key);
        historyMenu();
      }
      previous=null;
      return isolate();
    }
    const src = fileSource(code.value, el('trigger').value);
    let result;
    try { result = run(src, clean(el('name').value), save, key); }
    catch (err) { result = {ok:false,error:String(err)}; }
    studio.preview(result.ok ? '' : result.error || 'Could not load Python.');
    if (!result.ok) return fail(result.error || 'Python could not load this file.');
    if (save) {
      key = 'program:' + result.name;
      el('name').value = result.name;
      studio.rename(key);
    }
    record(save,result);
  }
  function record(save,result) {
    lastPreview = code.value;
    previous = runs;
    const trigger = el('trigger').value;
    if (!runs.length || runs[0].code !== code.value || runs[0].trigger !== trigger) {
      runs = [{code:code.value, trigger, note:el('change').value, number:(runs[0]?.number || 0)+1}, ...runs].slice(0,8);
    }
    error.textContent = '';
    changed();
    remember();
    historyMenu();
    if (storageOK) {
      const state = save ? 'Saved as ' + result.name + ' in this browser.' : 'Running on the cube.';
      status.textContent = result.muted ? 'Deck muted. Close the editor and raise its level.' : state;
    }
  }
  function runtimeError(message) {
    if (!panel.classList.contains('show')) return;
    if (isolated || code.value !== lastPreview) return;
    studio.preview(message);
    if (previous) runs = previous;
    fail(message);
    historyMenu();
  }
  panel.addEventListener('input', e => {
    if (e.target === el('resume')) return;
    if (e.target !== el('change')) studio.changed();
    if (e.target === code) {
      stopPreview();
      error.textContent = '';
      status.textContent = 'Draft changed. Run to update the cube.';
    }
    changed();
    remember();
  });
  panel.addEventListener('keydown', e => {
    if (e.isComposing) return;
    if (e.key === 'Escape') { e.preventDefault(); close(); }
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); preview(false); }
    if (e.target === code && e.key === 'Tab' && !e.shiftKey) {
      e.preventDefault();
      code.setRangeText('    ', code.selectionStart, code.selectionEnd, 'end');
      code.dispatchEvent(new Event('input', {bubbles:true}));
    }
  });
  function restore(run) {
    el('trigger').value = run.trigger;
    setSource(run.code);
    code.dispatchEvent(new Event('input', {bubbles:true}));
    status.textContent = 'Run ' + run.number + ' restored. Press Run to preview it again.';
  }
  el('resume').onchange = e => {
    const [kind, index] = e.target.value.split(':');
    e.target.selectedIndex = 0;
    if (kind === 'run') restore(runs[index]);
    if (kind === 'draft') {
      const draft = drafts[index];
      remember();
      show(draft);
    }
  };
  el('close').onclick = close;
  el('run').onclick = () => preview(false);
  el('save').onclick = () => preview(true);
  el('restore').onclick = () => restore(runs[0]);
  el('download').onclick = () => {
    const name = el('name').value.trim().replace(/[^\w.-]+/g, '_') || 'effect';
    download(/\.py$/i.test(name) ? name : name + '.py', fileSource(code.value, el('trigger').value));
  };
  function paste(text) {
    if (isHelpMessage(text)) {
      status.textContent = 'That’s the help message. Paste it into your AI chat first, then copy the Python code from the reply.';
      return;
    }
    setSource(pythonOnly(text));
    code.dispatchEvent(new Event('input', {bubbles:true}));
    code.focus();
  }
  code.onpaste = e => {
    if (code.selectionStart !== 0 || code.selectionEnd !== code.value.length) return;
    const text = e.clipboardData?.getData('text/plain');
    if (text) { e.preventDefault(); paste(text); }
  };
  el('paste').onclick = async () => {
    try {
      const text = await navigator.clipboard.readText();
      if (text.trim()) return paste(text);
    } catch { /* Browser blocked clipboard reads. Leave the selection ready to paste. */ }
    code.focus(); code.select();
    status.textContent = 'Paste the reply’s code here with ⌘V or Ctrl+V. On a phone, hold and tap Paste.';
  };
  el('copy').onclick = async () => {
    const d = snapshot();
    const prompt = [
      'Help me with this visual. Read ' + panel.querySelector('a[href*="docs/programs.md"]').href,
      'Preview at https://voidtype.github.io/cube-dance/studio/',
      'Return the full replacement Python file in one code block. Use API = 1 and def render(f, rgb).',
      'Use the supplied music data and NumPy. No file, network or device access. Avoid rapid full-cube flashing.',
      'Program: ' + d.name,
      'Visual goal: ' + (d.goal || 'Keep the character of the current effect.'),
      'Preferred song or vibe (for the event library): ' + (d.trigger || 'unspecified'),
      'My question or change: ' + (d.change.trim() || 'Help me work out the next step.'),
      error.textContent && 'Explain the error simply and fix it. I need the whole corrected program.',
      error.textContent && 'Python error:\n' + error.textContent,
      'Current code:\n```python\n' + fileSource(d.code, d.trigger) + '\n```',
    ].filter(Boolean).join('\n\n');
    const copied = await copyForAI(prompt, {hasError:!!error.textContent});
    status.textContent = copied ? 'Message copied. Paste it into your AI chat and press Send.' : 'Choose Copy for AI to see the message again.';
  };
  return { open, runtimeError };
}
