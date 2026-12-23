// Both the booth and the editor use the same hand-off. Nothing is sent by the site.
const intro = 'I’m making a Cube Dance visual. Please guide me one step at a time in plain English.';
export const isHelpMessage = text => text.trimStart().startsWith(intro);

export async function copyForAI(request, {startStudio, hasError = false} = {}) {
  const message = [
    intro, request,
    'If I seem lost, explain what to click. If needed, ask one short question about what I see.',
    'When you give me code, tell me to copy the entire code block, return to Cube Dance, choose Paste code, review it, then press Run. If it fails, tell me to use Copy for AI again.'
  ].join('\n\n');
  let copied = false;
  try {
    await navigator.clipboard.writeText(message);
    copied = true;
  } catch { /* Manual copy is also available on browsers without clipboard access. */ }

  const box = document.createElement('dialog');
  box.id = 'ai-help';
  box.setAttribute('aria-labelledby', 'ai-help-title');
  const contents = startStudio ? 'your idea and a starter example' :
    hasError ? 'your idea, code and the error message' : 'your idea and current code';
  box.innerHTML = `
    <button class="dismiss" aria-label="Close help">×</button>
    <b class="eyebrow">CUBE DANCE &nbsp; / &nbsp; AI HELP</b>
    <h2 id="ai-help-title">${copied ? 'Message copied' : 'Copy this message'}</h2>
    <p>It includes ${contents}. Only you can send it.</p>
    <details ${copied ? '' : 'open'}>
      <summary>${copied ? 'See what you copied' : 'Select the text and choose Copy'}</summary>
      <textarea readonly rows="4" aria-label="Message for your AI"></textarea>
      <small>Copy with ⌘C on Mac or Ctrl+C on Windows. On a phone, hold the text and tap Copy.</small>
    </details>
    <ol>
      <li><b>Open your AI chat.</b> Use <a href="https://chatgpt.com/" target="_blank" rel="noopener noreferrer">ChatGPT ↗</a>, <a href="https://claude.ai/" target="_blank" rel="noopener noreferrer">Claude ↗</a> or your usual assistant. Keep this tab open.</li>
      <li><b>Paste into the chat’s message box</b> and press <b>Send</b>. You can add “I’m lost. What do I click next?”<small>Mac ⌘V &nbsp; · &nbsp; Windows Ctrl+V &nbsp; · &nbsp; Phone hold → Paste</small></li>
      <li><b>Copy the Python code</b> in the reply using the code block’s Copy button. Return here, ${startStudio ? 'open the studio, ' : ''}choose <b>Paste code</b>, review it and press <b>Run</b>.</li>
    </ol>
    <button class="back">${startStudio ? 'Open studio →' : 'Back to my code'}</button>`;
  const preview = box.querySelector('textarea');
  preview.value = message;
  preview.onclick = () => preview.select();
  box.querySelector('.dismiss').onclick = () => box.close();
  box.querySelector('.back').onclick = () => { box.close(); startStudio?.(); };
  box.onclose = () => box.remove();
  document.body.append(box);
  box.showModal();
  if (!copied) { preview.focus(); preview.select(); }
  return copied;
}
