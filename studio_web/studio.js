import {database} from './history.js';
import {selection} from './selection.js';
import {assessPose, sourceSkinMask} from './garment.js';
const $ = id => document.getElementById(id);
const hide = (id, hidden = true) => { $(id).hidden = hidden; };
const say = (id, message) => { if ($(id).textContent !== (message || '')) $(id).textContent = message || ''; };
const fail = err => say('error', err.message || String(err));
const url = blob => URL.createObjectURL(blob);
const revoke = urls => urls.forEach(item => URL.revokeObjectURL(item));
const reveal = id => $(id).scrollIntoView({block:'start', behavior:matchMedia('(prefers-reduced-motion:reduce)').matches ? 'auto' : 'smooth'});
const idKey = 'qwen.current', draftKey = 'qwen.prompt';
let deviceInvite = new URLSearchParams(location.hash.slice(1)).get('device');
if (deviceInvite !== null) {
  // The fragment is never sent in the page request and leaves the address bar before login.
  history.replaceState(history.state, '', location.pathname + location.search);
  hide('deviceHint', false);
}
const stageGroups = {upload:0, queued:1, allocating:1, uncertain:1, loading:2, preparing:2,
  editing:2, decoding:2, saving:3, done:3};
let files = [], previews = [], resultUrls = [], current = null, displayed = null, index = 0;
let polling = false, sending = false, finishing = false, busy = false, activeSubmit = false;
let started = 0, tick, nextPoll;
const phases = {queued:'ממתין בתור', allocating:'מקצה כרטיס גרפי', loading:'הפעלה קרה · טוען את המודל', preparing:'מכין את התמונות', editing:'מעבד את העריכה', decoding:'מפענח את התמונה', saving:'שומר את התוצאה', done:'העריכה הושלמה', uncertain:'ממתין לאישור מהשרת', cancelled:'העריכה בוטלה', failed:'העריכה נכשלה'};
const templates = {realism:'Edit the requested area as a natural photograph. Preserve realistic texture, perspective, lighting and shadows; avoid artificial smoothing. Keep unrelated details unchanged.',background:'החלף את הרקע ב[תיאור הרקע]. שמור על המצולם ועל כיוון האור.',light:'Adjust the lighting to soft natural daylight. Preserve the scene and its original details.',remove:'הסר את [שם האובייקט] ושחזר את הרקע בהתאם למרקם ולפרספקטיבה.'};
function lock(value) {
  busy = value;
  $('submit').disabled = value;
  $('editor').inert = value; $('media').inert = value;
  $('variation').disabled = value;
}
function stopTimer() { clearInterval(tick); clearTimeout(nextPoll); }
function beginStatus(ms) {
  started = ms; hide('status', false); $('status').dataset.phase = 'working'; stopTimer();
  const update = () => { const s = Math.max(0,Math.floor((Date.now()-started)/1000)); say('elapsed',Math.floor(s/60)+' דק׳ '+s%60+' שנ׳'); };
  tick = setInterval(update, 1000); update();
}
function stage(message, value, max, phase) {
  say('phase', message);
  hide('progress', !max);
  const active = stageGroups[phase];
  hide('timeline', active === undefined);
  const timeline = $('timeline');
  if (timeline.dataset.step !== String(active)) {
    timeline.dataset.step = active;
    [...timeline.children].forEach((item, i) => {
      item.dataset.state = i < active ? 'past' : i === active ? 'current' : 'future';
      if (i === active) item.setAttribute('aria-current', 'step');
      else item.removeAttribute('aria-current');
    });
  }
  if (max) { $('progress').max = max; $('progress').value = value; }
}
async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = 'שגיאת שרת ('+response.status+')';
    try { message = (await response.json()).detail || message; } catch {}
    const err = new Error(message); err.status = response.status; throw err;
  }
  return response;
}
const dollars = new Intl.NumberFormat('en-US', {style:'currency',currency:'USD'});
let budgetPending = false;
let checkedAt = 0;
let budgetSnapshot;

async function refreshBudget() {
  if ($('budget').hidden || document.hidden || budgetPending || Date.now() - checkedAt < 30000) return;
  budgetPending = true;
  checkedAt = Date.now();
  try {
    budgetSnapshot = await (await api('/v1/budget')).json();
    say('budgetAmount', dollars.format(Number(budgetSnapshot.remaining_usd)));
    say('budgetUsage', `נוצלו ${dollars.format(Number(budgetSnapshot.used_usd))} מתוך ${dollars.format(Number(budgetSnapshot.limit_usd))}. היתרה משוערת לפי הדיווח של Modal.`);
    $('budgetUpdated').dateTime = budgetSnapshot.updated_at;
    say('budgetUpdated', 'עודכן ' + new Date(budgetSnapshot.updated_at).toLocaleString('he-IL'));
  } catch {
    if (!budgetSnapshot) say('budgetAmount','—');
    say('budgetUsage', budgetSnapshot ? 'מוצגת היתרה האחרונה. כרגע אין עדכון מ־Modal.' : 'יתרת Modal אינה זמינה כרגע.');
  } finally {
    budgetPending = false;
  }
}
$('budget').addEventListener('toggle', () => { if ($('budget').open) void refreshBudget(); });
setInterval(refreshBudget, 180000);
window.addEventListener('online', refreshBudget);
document.addEventListener('visibilitychange', refreshBudget);
document.addEventListener('click', event => {
  for (const id of ['budget','studioMenu']) if (!$(id).contains(event.target)) $(id).open = false;
});

function loginView() {
  hide('boot'); hide('login',false);
  ['workspace','result','status','exit','openHistory','budget'].forEach(id => hide(id));
  $('studioMenu').open = false;
  hide('studioMenu', $('install').hidden);
}
function inviteFromLink(value) {
  const link = new URL(value);
  const token = new URLSearchParams(link.hash.slice(1)).get('device') || '';
  if (link.origin !== location.origin || !/^[a-zA-Z0-9_-]{43}$/.test(token)) {
    throw new Error('יש להדביק את קישור הכניסה הפרטי המלא לסטודיו.');
  }
  return token;
}
async function enter() {
  hide('boot'); hide('login'); ['workspace','exit','openHistory','budget','studioMenu'].forEach(id => hide(id,false)); say('loginError','');
  void refreshBudget();
  $('prompt').value = localStorage.getItem(draftKey) || '';
  const key = localStorage.getItem(idKey);
  if (key && !sending) {
    current = await database('get',key);
    if (!current) { localStorage.removeItem(idKey); return; }
    files = [...current.files];
    renderFiles();
    $('qualityProfile').value = current.options.quality_profile || 'preview';
    selection.restore(current.options);
    if (current.status === 'done' && current.outputs?.length) { await showResult(current); return; }
    lock(true); beginStatus(current.created); stage('משחזר את המשימה'); await poll();
  }
}
let installPrompt;
const standalone = matchMedia('(display-mode: standalone)');
hide('install', standalone.matches || navigator.standalone === true);
window.addEventListener('beforeinstallprompt', event => {
  event.preventDefault();
  installPrompt = event;
});
window.addEventListener('appinstalled', () => {
  installPrompt = undefined;
  hide('install');
  hide('studioMenu', $('exit').hidden);
});
$('install').onclick = async () => {
  $('studioMenu').open = false;
  if (!installPrompt) {
    $('installHelp').showModal();
    return;
  }
  const prompt = installPrompt;
  installPrompt = undefined;
  try { await prompt.prompt(); } catch { $('installHelp').showModal(); }
};
$('closeInstall').onclick = () => $('installHelp').close();

$('togglePass').onclick = () => {
  const show = $('pass').type === 'password';
  $('pass').type = show ? 'text' : 'password';
  $('togglePass').setAttribute('aria-pressed', String(show));
  say('togglePass', show ? 'הסתרה' : 'הצגה');
};
$('auth').onsubmit = async event => {
  event.preventDefault();
  const button = event.currentTarget.querySelector('button[type=submit]');
  if (button.disabled) return;
  button.disabled = true;
  say('loginError', '');
  say('loginStatus', 'מתחבר לסטודיו…');
  try {
    const link = $('pairLink').value.trim();
    let invite = deviceInvite;
    if (link) {
      try { invite = inviteFromLink(link); }
      catch { throw new Error('יש להדביק את קישור הכניסה הפרטי המלא לסטודיו.'); }
    }
    await api('/session', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({password: $('pass').value, deviceInvite: invite}),
    });
    deviceInvite = null;
    $('pairLink').value = '';
    $('pairDevice').open = false;
    hide('deviceHint');
    $('pass').value = '';
    await enter();
  } catch (error) {
    if (!deviceInvite && error.status === 401) $('pairDevice').open = true;
    say('loginError', error.message);
  } finally {
    button.disabled = false;
    say('loginStatus', '');
  }
};
$('exit').onclick = async () => {try {await api('/session',{method:'DELETE'}); location.reload();} catch(err){fail(err);}};
$('prompt').oninput = () => {
  const value = $('prompt').value;
  localStorage.setItem(draftKey, value);
};
function propose(text) {say('proposed',text); hide('proposal',false);}
$('template').onchange = e => {if(e.target.value) propose(templates[e.target.value]); e.target.value='';};
$('improve').onclick = () => {
  const p=$('prompt').value.trim(); if(!p){$('prompt').focus(); return;}
  propose(p+(/[א-ת]/.test(p)?'\nשמור על הפרטים, התאורה והקומפוזיציה באזורים שמחוץ לעריכה.':'\nPreserve the details, lighting and composition outside the requested change.'));
};
$('apply').onclick=()=>{if($('proposed').textContent.length>4000){fail(new Error('ההצעה ארוכה מדי'));return;} $('prompt').value=$('proposed').textContent; $('prompt').oninput();hide('proposal');};
$('dismiss').onclick=()=>hide('proposal');
$('cfg').oninput=()=>{$('negative').disabled=Number($('cfg').value)<=1;};
function dimensions(w,h) {
  const scale=Math.min(1,2048/Math.max(w,h)); w=Math.max(1,Math.round(w*scale)); h=Math.max(1,Math.round(h*scale));
  const factor=1024/Math.sqrt(w*h);
  return [w,h,...[w,h].map(n=>Math.max(16,16*Math.round(n*factor/16)))];
}
function sizeLabel(width, height) {
  const label = document.createElement('bdi');
  label.dir = 'ltr';
  label.textContent = width + '×' + height;
  return label;
}
function renderFiles() {
  selection.primary(files[0]);
  revoke(previews);previews=files.map(f=>url(f.blob));$('files').replaceChildren();
  hide('preview',!files.length);hide('empty',!!files.length);
  hide('dimensions',!files.length);
  $('stage').classList.toggle('has-photo', !!files.length);
  say('pickLabel', files.length ? 'הוספת ייחוס' : 'בחירת תמונה');
  hide('sourcePick', files.length >= 3);
  if(files.length) $('preview').src=previews[0]; else $('preview').removeAttribute('src');
  files.forEach((item,i)=>{
    const row=document.createElement('div');row.className='file';
    const img=new Image();img.src=previews[i];img.alt='';
    const label=document.createElement('span');
    label.append((i?'ייחוס '+i:'ראשית')+' · ', sizeLabel(item.w,item.h));
    const remove=document.createElement('button');remove.textContent='הסרה';remove.setAttribute('aria-label','הסרת '+label.textContent);
    remove.onclick=()=>{files.splice(i,1);renderFiles();};row.append(img,label,remove);
    const replace=document.createElement('label');replace.className='button';replace.textContent='החלפה';
    const input=document.createElement('input');input.type='file';input.accept='image/jpeg,image/png,image/webp';input.onchange=async()=>{try{if(input.files[0])files[i]=await inspect(input.files[0]);renderFiles();}catch(e){fail(e);}};
    replace.append(input);row.append(replace);$('files').append(row);
  });
  updateDimensions();
  hide('referenceNote',files.length<2);
}
function updateDimensions() {
  if(files.length){
    const [w,h,ow,oh]=dimensions(files[0].w,files[0].h);
    const local = selection.hasGarment() || $('qualityProfile').value !== 'preview';

    $('dimensions').replaceChildren('מקור ',sizeLabel(files[0].w,files[0].h),' · קלט ',sizeLabel(w,h),
      ' · פלט מתוכנן ',sizeLabel(local ? w : ow, local ? h : oh));
  }
}
$('stage').addEventListener('selectionchange', updateDimensions);
$('qualityProfile').onchange = updateDimensions;
async function inspect(blob) {
  if(blob.size>17*1024*1024) throw new Error('מגבלת ההעלאה היא 17 MiB לתמונה.');
  if(!['image/jpeg','image/png','image/webp'].includes(blob.type)) throw new Error('יש לבחור JPEG, PNG או WebP.');
  const src=url(blob), img=new Image(); img.src=src;
  try {await img.decode();const w=img.naturalWidth,h=img.naturalHeight;
    if(w*h>25000000 || Math.max(w,h)>8*Math.min(w,h))throw new Error('עד 25 מגה־פיקסל וביחס ממדים של עד 8:1.');
    return {blob,w,h};
  } finally {URL.revokeObjectURL(src);}
}
async function add(items) {
  try {if(files.length+items.length>3) throw new Error('אפשר לבחור מקור ועד שתי תמונות ייחוס.');
    const additions=await Promise.all(Array.from(items,inspect));files.push(...additions);renderFiles();say('error','');
  } catch(e){fail(e);}
}
for(const id of ['pick','camera']) $(id).onchange=async e=>{await add(e.target.files);e.target.value='';};
$('stage').ondragover = event => {
  event.preventDefault();
  if (!busy) $('stage').classList.add('dragging');
};
$('stage').ondragleave = event => {
  if (!$('stage').contains(event.relatedTarget)) $('stage').classList.remove('dragging');
};
$('stage').ondrop = event => {
  event.preventDefault();
  $('stage').classList.remove('dragging');
  if (!busy) void add(event.dataTransfer.files);
};
function options() {
  for(const id of ['steps','count','cfg','seed']) if(!$(id).checkValidity() || (id!=='seed' && !$(id).value)) throw new Error('בדוק את ההגדרות המתקדמות.');
  const selected = selection.value();
  const configured = $('qualityProfile').value;
  if (configured !== 'preview' && !selected.garment_mask && !selected.selection.length) {
    $('area').open = true;
    throw new Error('למצב האיכות שנבחר יש לזהות בגד או לסמן אזור.');
  }
  const quality_profile = ['skin', 'portrait'].includes(selected.mask_target) ? 'precision'
    : selected.garment_mask && configured === 'preview' ? 'realism' : configured;
  return {...selected, quality_profile, prompt:$('prompt').value.trim(),negative_prompt:$('negative').disabled?'':$('negative').value,seed:$('seed').value===''?null:Number($('seed').value),num_inference_steps:Number($('steps').value),num_images:Number($('count').value),true_cfg_scale:Number($('cfg').value)};
}
function encode(blob) {return new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>res(r.result.split(',')[1]);r.onerror=()=>rej(new Error('קריאת קובץ נכשלה'));r.readAsDataURL(blob);});}
function post(job, payload) {return new Promise((resolve,reject)=>{
  const xhr=new XMLHttpRequest();xhr.open('POST','/v1/jobs/'+job.id);xhr.setRequestHeader('Content-Type','application/json');
  xhr.upload.onprogress=e=>{if(e.lengthComputable)stage('מעלה תמונות',e.loaded,e.total,'upload');};
  xhr.upload.onload=()=>stage('בודק קבצים בשרת',undefined,undefined,'upload');
  xhr.onload=()=>{if(xhr.status<300 && xhr.status>=200){resolve();return;}const err=new Error('השליחה נכשלה');try{err.message=JSON.parse(xhr.responseText).detail;}catch{}err.status=xhr.status;reject(err);};
  xhr.onerror=xhr.ontimeout=()=>reject(new Error('החיבור לשרת נותק'));xhr.timeout=180000;xhr.send(JSON.stringify(payload));
});}
async function transmit() {
  if(sending || !current)return;sending=true; lock(true);hide('retry');hide('discard');hide('cancel');say('delay','');
  try {stage('מכין את הקבצים להעלאה',undefined,undefined,'upload');const images=await Promise.all(current.files.map(f=>encode(f.blob)));stage('מעלה תמונות',undefined,undefined,'upload');
    await post(current,{...current.options,images});
  } catch(e){if(e.status===401){loginView();return;}
    if(e.status>=400 && e.status<500){await terminal('failed',e.message);return;}say('delay','בודק אם השרת קיבל את הבקשה.');}
  finally{sending=false;}
  await poll();
}
async function submit() {
  if(busy || activeSubmit)return;activeSubmit=true;
  try {say('error','');
    if(!files.length){reveal('media'); $('pick').focus({preventScroll:true}); throw new Error('יש לבחור תמונת מקור.');}
    if(!$('prompt').value.trim()){$('prompt').focus(); throw new Error('יש לכתוב הוראת עריכה.');}
    if(!$('permission').checked){$('permission').focus(); throw new Error('יש לאשר את השימוש בתמונות לפני השליחה.');}
    const settings=options();
    lock(true);
    const job={id:crypto.randomUUID().replaceAll('-',''),created:Date.now(),files:[...files],options:settings,status:'pending'};
    hide('result');beginStatus(job.created);reveal('status');
    if (settings.quality_profile === 'precision' && !settings.garment_mask) {
      stage('מזהה עור לשימור המרקם המקורי', undefined, undefined, 'upload');
      const mask = await sourceSkinMask(job.files[0].blob).catch(() => null);
      if (mask) settings.skin_mask = mask;
    }
    await database('put',job); localStorage.setItem(idKey,job.id);current=job;
    await transmit();
  } catch(e){
    if(!current || current.status!=='pending'){stopTimer();hide('status');lock(false);}
    fail(e);
  }finally{activeSubmit=false;}
}
$('submit').onclick=submit;
async function terminal(status,message) {
  stopTimer();lock(false);$('status').dataset.phase=status;stage(message||phases[status]);['cancel','retry','discard'].forEach(i=>hide(i));
  if(current){current.status=status;await database('put',current);}
  localStorage.removeItem(idKey);say('delay','');
}
function schedule(){clearTimeout(nextPoll);if(current && current.status==='pending' && !document.hidden)nextPoll=setTimeout(poll,1800);}
async function poll(){
  if(polling||sending||!current||current.status!=='pending')return;polling=true;
  try {const state=await (await api('/v1/jobs/'+current.id)).json();hide('retry');hide('discard');
    stage((phases[state.stage]||'ממתין לשרת')+(state.total?' · '+state.completed+' / '+state.total:''),state.completed,state.total,state.stage);
    hide('cancel',state.stage!=='queued');
    const age=Date.now()/1000-(state.updated||state.created);
    say('delay',age>90?'השרת עדיין לא דיווח על שלב חדש. אין לשלוח שוב; אפשר לצאת ולחזור לעריכה.':state.stage==='loading'?'המודל נטען לזיכרון. בהפעלה קרה ייתכן עיכוב.':state.inputs>1?'עריכה עם תמונת ייחוס עשויה להימשך יותר זמן.':'');
    if(state.stage==='done'){await finish(state);return;}
    if(state.stage==='failed'||state.stage==='cancelled'){await terminal(state.stage,state.error);return;}
  }catch(e){
    if(e.status===401){stopTimer();loginView();return;}
    if(e.status===404){stage('המשימה לא נמצאה בשרת');say('delay','אפשר לשלוח מחדש באותו מזהה או לסגור את המשימה.');
      hide('retry',Date.now()-current.created>=7*86400000);hide('discard',false);return;}
    say('delay',e.status===425?'העיבוד הסתיים והשרת משלים את שמירת הקובץ.':navigator.onLine?'ממתין לחיבור תקין לשרת.':'אין חיבור לאינטרנט.');}
  finally{polling=false;}schedule();
}
$('cancel').onclick=async()=>{try{await api('/v1/jobs/'+current.id,{method:'DELETE'});await poll();}catch(e){fail(e);}};
$('retry').onclick=transmit;$('discard').onclick=()=>terminal('failed','המשימה נסגרה במכשיר');
async function finish(state) {
  if(finishing)return;finishing=true;
  try {stage('מוריד את התוצאה',undefined,undefined,'done'); const outputs=[];
    for(let i=0;i<state.count;i++)outputs.push(await (await api('/v1/jobs/'+current.id+'/output/'+i)).blob());
    const completed={...current,status:'done',outputs,seed:state.seed,seconds:state.seconds,
      model:state.metrics?.model, base:state.metrics?.base, scheduler:state.metrics?.scheduler,
      reviews:state.metrics?.reviews || []};
    try{await database('put',completed);}catch{say('error','אין די מקום להיסטוריה. אפשר להוריד את התוצאה כעת.');}
    current=completed;stopTimer();lock(false);await showResult(completed);
    void refreshBudget();
    if (completed.options.quality_profile === 'precision') {
      $('result').dataset.poseReview = 'checking';
      void assessPose(completed.files[0].blob, completed.outputs[0]).then(warning => {
        if (displayed === completed) $('result').dataset.poseReview = 'done';
        if (!warning) return;
        completed.poseWarning = warning;
        if (displayed === completed && index === 0) showReview(completed, 0);
        return database('put', completed);
      }).catch(() => {
        if (displayed === completed) $('result').dataset.poseReview = 'unavailable';
      });
    }
  }finally{finishing=false;}
}
async function showResult(job){
  displayed=job;index=0;revoke(resultUrls);resultUrls=job.outputs.map(url);resultUrls.push(url(job.files[0].blob));
  $('switcher').replaceChildren();job.outputs.forEach((_,i)=>{if(job.outputs.length<2)return;const button=document.createElement('button');button.textContent='תוצאה '+(i+1);button.onclick=()=>select(i);$('switcher').append(button);});
  hide('processingDetails', !job.model);
  $('processingDetails').open = false;
  $('resultTools').open = false;
  if (job.model) {
    say('processingInfo', [job.base, job.model, job.scheduler,
      job.options.num_inference_steps + ' steps', 'CFG ' + job.options.true_cfg_scale].filter(Boolean).join(' · '));
  }
  hide('status');hide('result',false);select(0);reveal('result');
}
function resetCompare(){hide('before');hide('slideLabel');$('viewer').classList.remove('side','zoom');$('before').style.clipPath='';}
function showReview(job, which) {
  const warnings = [];
  if (job.reviews?.[which]?.warning === 'weak_edit') warnings.push('השינוי באזור המסומן קטן. כדאי לבדוק את התוצאה.');
  if (which === 0 && job.poseWarning) warnings.push('כדאי לבדוק את התנוחה ותווי הפנים בהשוואה למקור.');
  say('reviewNote', warnings.join(' '));
  hide('reviewNote', !warnings.length);
}
function select(i) {
  index=i;resetCompare(); showReview(displayed, i);
  const result = $('after');
  result.onload=()=>{
    const {naturalWidth: width, naturalHeight: height} = result;
    $('viewer').style.setProperty('--result-ratio', String(width / height));
    $('meta').replaceChildren(sizeLabel(width,height),' · PNG · '+displayed.seconds+' שנ׳ · Seed '+displayed.seed);
  };
  $('after').src=resultUrls[i];$('before').src=resultUrls.at(-1);$('download').href=resultUrls[i];
  [...$('switcher').children].forEach((b,n)=>b.setAttribute('aria-pressed',String(n===i)));
  hide('share',!navigator.canShare?.({files:[new File([displayed.outputs[i]],'qwen-edit.png',{type:'image/png'})]}));
}
$('compare').onclick=()=>{const was=!$('slideLabel').hidden;resetCompare();if(was)return;hide('before',false);hide('slideLabel',false);$('slide').oninput();};
$('slide').oninput=()=>{$('before').style.clipPath='inset(0 '+(100-Number($('slide').value))+'% 0 0)';};
$('side').onclick=()=>{const was=$('viewer').classList.contains('side');resetCompare();if(!was){hide('before',false);$('viewer').classList.add('side');}};
$('zoom').onclick=()=>{const was=$('viewer').classList.contains('zoom');resetCompare();if(!was)$('viewer').classList.add('zoom');};
$('full').onclick=async()=>{try{if($('viewer').requestFullscreen)await $('viewer').requestFullscreen();else $('viewer').classList.add('expanded');}catch(e){fail(e);}};
$('viewer').onclick=()=>{$('viewer').classList.remove('expanded');};
$('share').onclick=async()=>{try{await navigator.share({files:[new File([displayed.outputs[index]],'qwen-edit.png',{type:'image/png'})]});}catch(e){if(e.name!=='AbortError')fail(e);}};
function loadOptions(job){const o=job.options;$('qualityProfile').value=o.quality_profile||'preview';$('prompt').value=o.prompt;$('prompt').oninput();$('cfg').value=o.true_cfg_scale;$('cfg').oninput();$('negative').value=o.negative_prompt;$('steps').value=o.num_inference_steps;$('count').value=o.num_images;$('seed').value=job.seed??o.seed??'';}
async function reuse(source,variation=false){
  if(busy)return;const job=displayed;
  files=source?[...job.files]:[await inspect(job.outputs[index])];loadOptions(job);
  if (!source) $('qualityProfile').value = 'preview';
  if(!variation){$('prompt').value=source?job.options.prompt:'';$('prompt').oninput();}
  else $('seed').value='';
  renderFiles();if(source)await selection.restore(job.options);localStorage.removeItem(idKey);hide('result');reveal('media');
  if(variation)await submit();else $('prompt').focus();
}
$('continue').onclick=()=>reuse(false).catch(fail);$('original').onclick=()=>reuse(true).catch(fail);
$('variation').onclick=()=>reuse(true,true).catch(fail);
$('reuseSeed').onclick=()=>{loadOptions(displayed);files=[...displayed.files];renderFiles();selection.restore(displayed.options);$('seed').value=displayed.seed;$('seed').closest('details').open=true;reveal('editor');};
$('openHistory').onclick=async()=>{
  $('studioMenu').open = false;
  try {const jobs=(await database('getAll')).sort((a,b)=>b.created-a.created);$('entries').replaceChildren();
    for(const job of jobs){const row=document.createElement('div');row.className='entry';
      const title=document.createElement('p');title.textContent=job.options.prompt;
      const meta=document.createElement('small');meta.textContent=new Date(job.created).toLocaleString('he-IL')+' · '+({pending:'ממתינה',done:'הושלמה',failed:'נכשלה',cancelled:'בוטלה'}[job.status]);
      const actions=document.createElement('div');
      if(job.status==='done'){const open=document.createElement('button');open.textContent='פתיחה';open.disabled=busy;open.onclick=async()=>{$('history').close();await showResult(await database('get',job.id));};actions.append(open);}
      const del=document.createElement('button');del.textContent='מחיקה מהמכשיר';del.disabled=job.status==='pending';
      del.onclick=async()=>{await database('delete',job.id);if(localStorage.getItem(idKey)===job.id)localStorage.removeItem(idKey);
        if(displayed?.id===job.id){hide('result');displayed=null;revoke(resultUrls);resultUrls=[];}row.remove();};
      actions.append(del);row.append(title,meta,actions);$('entries').append(row);}
    if(!jobs.length)say('entries','כאן יופיעו העריכות שיישמרו במכשיר הזה.');$('history').showModal();
  }catch(e){fail(e);}
};
$('closeHistory').onclick=()=>$('history').close();
function connectivity(){hide('network',false);say('network',navigator.onLine?'החיבור חזר.':'אין חיבור לאינטרנט. המשימה שכבר התקבלה ממשיכה בשרת.');if(navigator.onLine && !deviceInvite){if(!$('login').hidden){api('/session').then(enter).catch(()=>{});}else poll();}}
window.addEventListener('online',connectivity);window.addEventListener('offline',connectivity);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)poll();});
if('serviceWorker' in navigator)navigator.serviceWorker.register('/sw.js').catch(()=>{});
try{if(deviceInvite){loginView();}else{await api('/session');await enter();}}catch(e){if(e.status===401)loginView();else{loginView();say('loginError','השרת אינו זמין. יש להתחבר לאינטרנט ולנסות שוב.');}}
