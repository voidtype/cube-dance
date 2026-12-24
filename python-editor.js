// A native textarea owns the value, selection, undo and IME. Paint a read-only
// mirror after typing settles. Never interpret source as HTML or execute it here.
const keywords=new Set('and as assert async await break case class continue def del elif else except finally for from global if import in is lambda match nonlocal not or pass raise return try while with yield'.split(' '));
const builtins=new Set('True False None range len float int str bool min max sum abs zip print enumerate round list tuple dict set isinstance super'.split(' '));
const tokens=/#.*|(?:[rRuUbBfF]{0,2})(?:"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?)|\b(?:0[xbo][\da-fA-F_]+|\d[\d_]*(?:\.[\d_]*)?(?:[eE][+-]?\d+)?)|\.\d+|[A-Za-z_]\w*/g;
function kind(word,source,end) {
  if(word[0]==='#') return 'comment';
  if(/['"]/.test(word)) return 'string';
  if(/^[.\d]/.test(word)) return 'number';
  if(keywords.has(word)) return 'keyword';
  if(builtins.has(word) || /^[A-Z][A-Z_0-9]*$/.test(word)) return 'constant';
  if(source[end]==='(') return 'function';
  return '';
}
export function highlightPython(source) {
  const fragment=document.createDocumentFragment();
  let offset=0;
  for(const match of source.matchAll(tokens)) {
    const word=match[0],end=match.index+word.length;
    const type=kind(word,source,end);
    if(!type) continue;
    const span=document.createElement('span');
    span.className='py-'+type;
    span.textContent=word;
    fragment.append(source.slice(offset,match.index),span);
    offset=end;
  }
  fragment.append(source.slice(offset)+'\n');
  return fragment;
}
export function installPythonEditor(code) {
  const mirror=document.getElementById('ed-colours'),gutter=document.getElementById('ed-lines');
  const parent=code.parentElement;
  let timer;
  const sync=()=>{
    mirror.scrollTop=gutter.scrollTop=code.scrollTop;
    mirror.scrollLeft=code.scrollLeft;
  };
  function schedule() {
    clearTimeout(timer);
    parent.classList.remove('painted');
    timer=setTimeout(()=>{
      if (!code.getClientRects().length || code.value.length>65536) return;
      const text=code.value;
      mirror.replaceChildren(highlightPython(text));
      gutter.textContent=Array.from({length:text.split('\n').length},(_,i)=>i+1).join('\n')+'\n';
      parent.classList.add('painted');
      sync();
    },420);
  }
  code.addEventListener('input',schedule);
  code.addEventListener('scroll',sync,{passive:true});
  code.addEventListener('keydown',event=>{
    if (event.isComposing || event.ctrlKey || event.metaKey || event.altKey || event.key!=='Enter') return;
    const before=code.value.slice(0,code.selectionStart).split('\n').pop();
    const indent=before.match(/^[ \t]*/)[0]+(/:\s*(?:#.*)?$/.test(before)?'    ':'');
    if (!indent) return;
    event.preventDefault();
    // Keep the indentation in the textarea's native undo stack where supported.
    if(!document.execCommand('insertText',false,'\n'+indent)) {
      code.setRangeText('\n'+indent,code.selectionStart,code.selectionEnd,'end');
      code.dispatchEvent(new Event('input',{bubbles:true}));
    }
  });
  return schedule;
}
