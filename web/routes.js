// The static build gives each destination an index page using the same /play/ assets.
// The source-only /web/ server can use the same links as fragments.
const here=new URL('.',import.meta.url);
const local=here.pathname.endsWith('/web/');
const root=here.pathname.endsWith('/play/')?new URL('../',here):here;
const names=await (await fetch(new URL('routes.json'+new URL(import.meta.url).search,here))).json();
const known=key=>Object.hasOwn(names,key);
const url=key=>new URL(local?'#'+key:key+'/',root);
function read(){
  const path=location.pathname.slice(root.pathname.length).replace(/(?:index\.html)?\/?$/,'');
  const hash=location.hash.slice(1);
  return known(hash)?hash:known(path)?path:null;
}
export const initialRoute=read();

export function installRoutes({apply,current,pause,canvasMode}) {
  const aliases={workshop:'studio'};
  if(canvasMode) Object.assign(aliases,{
    walk:'play',stumpy:'play',fire:'play',decks:'mix','cdj-a':'mix','cdj-b':'mix','djm-a9':'mix'
  });
  const menu=document.querySelector('#links'),list=menu.querySelector('nav');
  const status=menu.querySelector('[role=status]'),manual=menu.querySelector('input');
  function update(key,replace=false){
    document.title=names[key]+' · Cube Dance';
    if(read()===key)return;
    history[replace?'replaceState':'pushState'](null,'',url(key));
  }
  function navigate(key){
    // Old invitation links open the same Studio without a separate brief.
    const destination=aliases[key]||key;
    apply(destination);
    update(destination,key!==destination);
  }
  for(const [key,name] of Object.entries(names)){
    if(aliases[key])continue;
    const row=document.createElement('div');
    const link=document.createElement('a');
    link.textContent=name;
    link.href=url(key);
    link.onclick=e=>{
      if(e.ctrlKey||e.metaKey||e.altKey||e.shiftKey||e.button!==0)return;
      e.preventDefault();
      if(key!=='links')navigate(key);
    };
    const copy=document.createElement('button');
    copy.textContent='Copy';
    copy.setAttribute('aria-label','Copy link to '+name);
    copy.onclick=async()=>{
      manual.hidden=true;
      try{
        await navigator.clipboard.writeText(link.href);
        status.textContent=name+' link copied.';
      }catch{
        manual.value=link.href;manual.hidden=false;manual.focus();manual.select();
        status.textContent='Copy the selected link.';
      }
    };
    row.append(link,copy);list.append(row);
  }
  menu.querySelector('.dismiss').onclick=()=>menu.close();
  document.querySelector('#btn-links').onclick=()=>{
    pause();
    manual.hidden=true;status.textContent='';
    menu.showModal();
  };
  // Read the final UI state once per action, including Escape and in-world clicks.
  // Never serialize form fields or the contents of a Python draft into history.
  const observer=new MutationObserver(()=>update(current()));
  for(const el of [document.body,document.querySelector('#editor'),document.querySelector('#f1'),document.querySelector('#panel')]){
    observer.observe(el,{attributes:true,attributeFilter:['class']});
  }
  for(const el of document.querySelectorAll('dialog'))observer.observe(el,{attributes:true,attributeFilter:['open']});
  for(const el of document.querySelectorAll('#desk-views button'))observer.observe(el,{attributes:true,attributeFilter:['aria-pressed']});
  addEventListener('popstate',()=>navigate(read()||'play'));
  if(initialRoute)navigate(initialRoute);
  else update('play',true);
}
