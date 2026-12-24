const $ = selector=>document.querySelector(selector);
const status=$('[role=status]'), nav=$('nav'), article=$('article');
let key='', items=[], selected, generation=0;

async function get(body) {
  const res=await fetch('/api/library',{method:'POST',headers:{'Content-Type':'application/json',Authorization:'Bearer '+key},
    body:JSON.stringify(body),credentials:'omit',signal:AbortSignal.timeout(12000)});
  const result=await res.json();
  if (!res.ok) throw new Error(result.error);
  return result;
}
function lock() {
  generation++;
  key=$('#key').value=$('#search').value='';
  items=[];selected=null;
  $('form').hidden=false;
  $('section').hidden=article.hidden=$('#lock').hidden=true;
  nav.replaceChildren();
  for(const tag of ['h2','#details','pre']) $(tag).textContent='';
  status.textContent='Library locked.';
}
function filter() {
  const term=$('#search').value.toLowerCase().trim();
  nav.replaceChildren();
  for (const item of items) {
    const title='#'+item.receipt+' · '+item.title;
    const detail=item.credit+' · v'+item.revision+' · '+(item.song || 'Any song');
    if (!(title+' '+detail).toLowerCase().includes(term)) continue;
    const button=document.createElement('button'),sub=document.createElement('small');
    button.textContent=title;
    sub.textContent=detail;
    if (selected===item) button.setAttribute('aria-current','true');
    button.append(sub);nav.append(button);
    button.onclick=()=>openFile(item);
  }
  status.textContent=items.length ? nav.childElementCount+' of '+items.length+' submissions' : 'No submissions yet.';
}
async function openFile(item) {
  const id=++generation;
  selected=item;
  article.hidden=true;
  filter();
  try {
    const file=await get({receipt:item.receipt});
    if (id!==generation) return;
    $('h2').textContent=file.title;
    $('#details').textContent=[item.credit,file.song || 'Any song',new Date(item.created*1000).toLocaleString()].join(' · ');
    if (file.pr) {
      const link=document.createElement('a');
      link.href='https://github.com/voidtype/cube-dance/pull/'+file.pr;
      link.target='_blank';
      link.rel='noopener noreferrer';
      link.textContent='GitHub PR #'+file.pr+' ↗';
      $('#details').append(' · ',link);
    } else $('#details').append(' · GitHub PR pending. Refresh to check again.');
    $('pre').textContent=file.source;
    article.hidden=false;
    $('pre').scrollTop=$('pre').scrollLeft=0;
  } catch(err) {if (id===generation) status.textContent=err.message;}
}
async function refresh() {
  const id=++generation;
  selected=null;
  article.hidden=true;
  status.textContent='Loading…';
  try {
    const all=[];
    let before;
    for (;;) {
      const page=await get({before});
      if (id!==generation) return;
      all.push(...page.items);
      if (page.items.length<100) break;
      before=all.at(-1).receipt;
    }
    items=all;
    $('form').hidden=true;
    $('section').hidden=$('#lock').hidden=false;
    filter();
    const target=items.find(item=>String(item.receipt)===location.hash.slice(1));
    if (target) await openFile(target);
    else if (location.hash) status.textContent='Receipt not found.';
    else if (nav.firstChild) nav.firstChild.click();
  } catch(err) {
    if (id!==generation) return;
    lock();
    status.textContent=err.message;
  }
}
$('#download').onclick=()=>{
  const a=document.createElement('a');
  const source=$('pre').textContent;
  const hint=selected.song ? '\n# Cube Dance trigger: '+selected.song+'\n' : '';
  a.href=URL.createObjectURL(new Blob([source,hint],{type:'text/x-python'}));
  a.download=selected.receipt+'-'+selected.title.replace(/[^\w.-]+/g,'_').replace(/\.py$/i,'')+'.py';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$('#search').oninput=()=>{
  filter();
  if (!nav.querySelector('[aria-current]')) {
    generation++; article.hidden=true; selected=null;
  }
};
$('#lock').onclick=lock;
$('#refresh').onclick=refresh;
$('form').onsubmit=e=>{e.preventDefault();key=$('#key').value.trim();$('#key').value='';refresh();};
addEventListener('pagehide',lock);
