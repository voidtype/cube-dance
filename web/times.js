// Only the encrypted envelope is fetched or exported. Keys live for this page.
const bytes = new TextEncoder();
const decode = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const encode = b => btoa(String.fromCharCode(...new Uint8Array(b)));
const cipher = iv => ({name:'AES-GCM', iv, additionalData:bytes.encode('cube-set-times-v1')});

export async function unlockTimes({salt,iv,ciphertext}, password) {
  const source = await crypto.subtle.importKey('raw', bytes.encode(password), 'PBKDF2', false, ['deriveKey']);
  const key = await crypto.subtle.deriveKey({
    name:'PBKDF2', hash:'SHA-256', iterations:600000, salt:decode(salt)
  }, source, {name:'AES-GCM', length:256}, false, ['encrypt','decrypt']);
  const raw = await crypto.subtle.decrypt(cipher(decode(iv)), key, decode(ciphertext));
  return {key, salt, days:JSON.parse(new TextDecoder().decode(raw))};
}

export async function sealTimes({key,salt,days}) {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const encrypted = await crypto.subtle.encrypt(cipher(iv), key, bytes.encode(JSON.stringify(days)));
  return {salt, iv:encode(iv), ciphertext:encode(encrypted)};
}

function paint(map, bridge, days) {
  const ctx = map.image.getContext('2d');
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const commands = JSON.parse(bridge.board_art(days ? JSON.stringify(days) : ''));
  for (const command of commands) {
    const [shape,colour,x,y,a,b,c] = command;
    if (shape === 'tilt') {
      ctx.save();
      ctx.translate(x,y);
      ctx.rotate(a*Math.PI/180);
      ctx.translate(-x,-y);
      continue;
    }
    if (shape === 'untilt') { ctx.restore(); continue; }
    ctx.fillStyle = ctx.strokeStyle = colour;
    if (shape === 'poly') {
      ctx.beginPath();
      ctx.moveTo(x,y);
      for (let i=4;i<command.length;i+=2) ctx.lineTo(command[i],command[i+1]);
      ctx.fill();
    }
    if (shape === 'rect') ctx.fillRect(x,y,a,b);
    if (shape === 'line') {
      ctx.lineWidth = c;
      ctx.beginPath(); ctx.moveTo(x,y); ctx.lineTo(a,b); ctx.stroke();
    }
    if (shape === 'circle') {
      ctx.beginPath(); ctx.arc(x,y,a,0,Math.PI*2); ctx.fill();
    }
    if (shape === 'text') {
      ctx.font = '900 ' + a + 'px "Arial Black", "Helvetica Neue", sans-serif';
      ctx.fillText(b,x,y,c);
    }
  }
  map.needsUpdate = true;
}

const dates = ['Wed 30 Dec', 'Thu 31 Dec', 'Fri 01 Jan'];

export function parseDay(value) {
  const lines = value.split('\n').map(s => s.trim()).filter(Boolean);
  if (lines.length > 24) throw Error('Use up to 24 slots per day.');
  return lines.map(line => {
    const [slot,artist,...extra] = line.split(/[|\t]/).map(s => s.trim());
    if (!slot || !artist || extra.length) throw Error('Give each slot a time and a name separated by |.');
    if (slot.length>24 || artist.length>64) throw Error('Keep times under 25 characters and names under 65.');
    return [slot,artist];
  });
}

export function installTimes({face,map,url}, bridge, canvas, camera, ray, pause) {
  const button = document.querySelector('#btn-times');
  const dialog = document.createElement('dialog');
  dialog.id = 'times';
  dialog.setAttribute('aria-label','Set Times');
  dialog.innerHTML = `
    <button class="shut" aria-label="Close set times">×</button>
    <form>
      <input aria-label="Set Times passphrase" required type="password" autocomplete="off" placeholder="Passphrase">
      <button>Unlock</button>
    </form>
    <section hidden>
      <h2>✴ &nbsp; SET TIMES &nbsp; ✴</h2>
      <p class="hint"></p>
      <div class="days"></div>
      <footer>
        <button class="edit">Edit</button>
        <button class="cancel">Cancel</button>
        <button class="export">Download encrypted file</button>
        <button class="lock">Lock</button>
      </footer>
    </section>
    <div role="status"></div>`;
  document.body.append(dialog);
  const $ = selector => dialog.querySelector(selector);
  const form = $('form'), field = $('input'), status = $('[role=status]');
  map.image.setAttribute('aria-label', 'Set Times, 30 and 31 December 2026 and 1 January 2027');
  dialog.prepend(map.image);
  let session, editing = false, revision = 0;
  function display(edit = false) {
    editing = edit;
    status.textContent = '';
    form.hidden = map.image.hidden = !!session;
    $('section').hidden = !session;
    $('.days').replaceChildren();
    if (!session) return;
    $('.edit').textContent = edit ? 'Apply locally' : 'Edit';
    $('.cancel').hidden = !edit;
    $('.export').hidden = edit;
    $('.hint').textContent = edit ? 'One slot per line, e.g. 18:00–19:00 | DJ name. Edits stay in this tab until you lock or reload.'
      : 'Stumpy NYE 2026  ·  Local time  ·  Late sets stay with the night they start';
    session.days.forEach((day,i) => {
      const card = document.createElement('article');
      const heading = document.createElement('h3');
      heading.textContent = dates[i];
      card.append(heading);
      if (edit) {
        const box = document.createElement('textarea');
        box.setAttribute('aria-label',dates[i]);
        box.spellcheck = false;
        box.rows = 18;
        box.value = day.map(pair => pair.join(' | ')).join('\n');
        card.append(box);
      } else {
        for (const [slot,artist] of day) {
          const row = document.createElement('div'), time = document.createElement('b');
          row.className = 'ticket';
          const name = document.createElement('strong');
          name.textContent = artist;
          time.textContent = slot;
          row.append(time,name);
          card.append(row);
        }
      }
      $('.days').append(card);
    });
  }
  function lock() {
    revision++;
    session = null;
    field.value = '';
    display();
    paint(map, bridge);
  }
  lock();
  addEventListener('pagehide',lock);
  $('.lock').onclick = () => { lock(); field.focus(); };
  $('.shut').onclick = () => dialog.close();
  dialog.onclose = () => { revision++; field.value = ''; status.textContent = ''; };
  form.onsubmit = async e => {
    e.preventDefault();
    const attempt = ++revision;
    const password = field.value;
    field.value = '';
    status.textContent = 'Opening the board…';
    try {
      if (!crypto.subtle) throw Error('Open the site over HTTPS or localhost to unlock.');
      const response = await fetch(url,{cache:'no-store'});
      if (!response.ok) throw Error('Could not load the lineup. Try again when online.');
      const opened = await unlockTimes(await response.json(), password);
      if (attempt !== revision) return;
      paint(map,bridge,opened.days);
      session = opened;
      display();
      $('.shut').focus();
    } catch (err) {
      if (attempt !== revision) return;
      status.textContent = err.name === 'OperationError' ? 'Couldn’t unlock. Check the passphrase.' : err.message;
      field.focus();
    }
  };
  $('.edit').onclick = () => {
    if (!editing) return display(true);
    try {
      const days = Array.from(dialog.querySelectorAll('textarea'), box => parseDay(box.value));
      paint(map,bridge,days);
      session.days = days;
      display();
      status.textContent = 'Updated in this tab. Download the encrypted file to keep your edits.';
    } catch (err) { status.textContent = err.message; }
  };
  $('.cancel').onclick = () => display();
  $('.export').onclick = async () => {
    const link = document.createElement('a');
    const output = await sealTimes(session);
    link.href = URL.createObjectURL(new Blob([JSON.stringify(output)+'\n'], {type:'application/json'}));
    link.download = 'set-times.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    status.textContent = 'Replace cube_dance/assets/set-times.json and redeploy to update the site.';
  };
  button.hidden = false;
  button.onclick = () => {
    pause();
    dialog.showModal();
    if (!session) field.focus();
  };
  let down;
  canvas.addEventListener('pointerdown',e => { down = [e.clientX,e.clientY]; });
  canvas.addEventListener('click',e => {
    if (!document.body.classList.contains('s-playing') || !down) return;
    const locked = document.pointerLockElement === canvas;
    if (!locked && Math.hypot(e.clientX-down[0],e.clientY-down[1]) > 6) return;
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(locked ? {x:0,y:0} : {
      x:2*(e.clientX-rect.left)/rect.width-1,
      y:1-2*(e.clientY-rect.top)/rect.height
    },camera);
    if (!ray.intersectObject(face,false).length) return;
    e.stopImmediatePropagation();
    button.click();
  },true);
}
