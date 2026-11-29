import {garmentOverlay, recognizeGarments, selectGarment} from './garment.js';
const byId = id => document.getElementById(id);
const canvas = byId('outline'), ctx = canvas.getContext('2d');
let image = null, shapes = [], path = [], drawing = false;
let labels, garment, overlay, maskTarget = 'garment', choosing = false, loading = false, revision = 0;
const targets = {
  garment: {name: 'בגד', label: 'הבגד', classes: [4], selected: 'הבגד המסומן יוחלף. בדוק שהסימון מכסה את הפריט הרצוי.'},
  background: {name: 'רקע', label: 'הרקע', classes: [0], selected: 'הרקע המסומן יוחלף. בדוק את קווי המתאר.'},
  skin: {name: 'עור', label: 'העור', classes: [2, 3], selected: 'העור הגלוי מסומן. העריכה תשמר פרטים מהצילום המקורי.'},
  portrait: {name: 'עור הפנים', label: 'הפנים', classes: [3], selected: 'עור הפנים מסומן. המודל יתמקד במרקם טבעי ובתאורה של הצילום.'},
};
const targetType = () => targets[byId('smartTarget').value];
const notify = () => byId('stage').dispatchEvent(new Event('selectionchange'));
function status(message = '') {
  byId('garmentStatus').textContent = message;
  byId('garmentStatus').hidden = !message;
}

function clearGarment() {
  revision++;
  labels = garment = overlay = null;
  choosing = loading = false;
  status();
}
function paint() {
  byId('area').hidden = !image;
  canvas.hidden = !image || !(drawing || choosing || shapes.length || garment);
  canvas.classList.toggle('drawing', drawing || choosing);
  byId('garment').disabled = !image || drawing || loading || choosing;
  byId('smartTarget').disabled = drawing || loading || choosing;
  byId('garment').textContent = 'זיהוי ' + targetType().name;
  byId('draw').disabled = drawing || shapes.length >= 16;
  byId('undoVertex').disabled = !path.length;
  byId('closeShape').disabled = path.length < 3;
  byId('resetShape').disabled = !(drawing || choosing || loading || shapes.length || garment);
  byId('vertices').textContent = drawing ? 'נקודות בסימון: '+path.length : (shapes.length ? 'אזורים לעריכה: '+shapes.length : '');
  if (canvas.hidden) return;
  const stage=byId('stage');
  const scale=Math.min(stage.clientWidth/image.w,stage.clientHeight/image.h);
  const w=Math.round(scale*image.w),h=Math.round(scale*image.h);
  canvas.style.width=w+'px';canvas.style.height=h+'px';
  const dpr=Math.min(window.devicePixelRatio || 1, 3);
  canvas.width=w*dpr;canvas.height=h*dpr;ctx.scale(dpr,dpr);
  if (overlay) ctx.drawImage(overlay, 0, 0, w, h);
  ctx.fillStyle='rgba(177,244,110,.26)';ctx.strokeStyle='#d8ffaa';ctx.lineWidth=2;
  for (const points of [...shapes,path]) {
    if (!points.length) continue;
    ctx.beginPath();ctx.moveTo(points[0][0]*w,points[0][1]*h);
    for(const [x,y] of points.slice(1)) ctx.lineTo(x*w,y*h);
    if(points!==path)ctx.closePath();
    ctx.fill();ctx.stroke();
    if(points===path)for(const [x,y] of points){ctx.beginPath();ctx.arc(x*w,y*h,3,0,Math.PI*2);ctx.fill();ctx.stroke();}
  }
}
byId('draw').onclick=()=>{
  clearGarment(); drawing=true; paint(); notify();
  byId('stage').scrollIntoView({block:'center'});
};
byId('smartTarget').onchange = paint;
byId('garment').onclick=async()=>{
  if (!image) return;
  const request = ++revision;
  loading = true;
  status('מזהה ' + targetType().name + ' במכשיר…');
  paint();
  try {
    const preview = byId('preview');
    await preview.decode();
    const detected = await recognizeGarments(preview);
    if (request !== revision) return;
    const target = targetType();
    if (!target.classes.some(label => detected.labels.includes(label))) {
      status('לא זוהה ' + targetType().name + ' באופן ברור. אפשר לסמן אזור ידנית.');
      return;
    }
    labels = detected;
    choosing = true;
    status('הקש על ' + target.label + '. אפשר לעבור לסימון ידני לבחירה מדויקת יותר.');
    byId('stage').scrollIntoView({block:'center'});
  } catch {
    if (request === revision) status('הזיהוי לא זמין כרגע. אפשר לסמן אזור ידנית.');
  } finally {
    if (request === revision) {loading = false; paint();}
  }
};
byId('undoVertex').onclick=()=>{path.pop();paint();};
byId('closeShape').onclick=()=>{if(path.length>=3){shapes.push(path);path=[];drawing=false;paint();}};
byId('resetShape').onclick=()=>{shapes=[];path=[];drawing=false;clearGarment();paint();notify();};
canvas.onclick=async e=>{
  if (!drawing && !choosing) return;
  const bounds=canvas.getBoundingClientRect();
  const clamp=n=>Math.min(1,Math.max(0,n));
  const x=clamp((e.clientX-bounds.left)/bounds.width);
  const y=clamp((e.clientY-bounds.top)/bounds.height);
  if (choosing) {
    const target = byId('smartTarget').value;
    const selected = selectGarment(labels, x, y, target);
    if (!selected) {status('הקש בתוך שטח ' + targets[target].label + ' או עבור לסימון ידני.'); return;}
    const request = ++revision;
    choosing = false;
    loading = true;
    paint();
    try {
      const nextOverlay = await garmentOverlay(selected);
      if (request !== revision) return;
      shapes = [];
      garment = selected;
      maskTarget = target;
      overlay = nextOverlay;
      status(targets[target].selected);
    } catch {
      if (request === revision) status('לא ניתן להציג את הבחירה. אפשר לסמן ידנית.');
    } finally {
      if (request === revision) {loading = false; paint(); notify();}
    }
  } else if (path.length < 128) {
    path.push([x,y]); paint();
  }
};
new ResizeObserver(paint).observe(byId('stage'));
export const selection={
  primary(next) {
    if (next?.blob !== image?.blob) {
      shapes = []; path = []; drawing = false; clearGarment();
    }
    image = next; paint();
  },
  restore(options) {
    clearGarment();
    shapes = structuredClone(options.selection || []);
    path = []; drawing = false; paint(); notify();
    if (!options.garment_mask) return;
    const request = revision;
    garment = options.garment_mask;
    maskTarget = options.mask_target || 'garment';
    byId('smartTarget').value = maskTarget;
    loading = true;
    paint(); notify();
    return garmentOverlay(garment).then(nextOverlay => {
      if (request !== revision) return;
      overlay = nextOverlay;
      status('הבחירה בעריכה המקורית שוחזרה.');
    }).catch(() => {
      if (request === revision) {
        garment = null;
        status('לא ניתן לשחזר את הסימון. בחר את הבגד מחדש.');
      }
    }).finally(() => {
      if (request === revision) {loading = false; paint(); notify();}
    });
  },
  hasGarment() {return Boolean(garment);},
  value() {
    if (drawing || choosing || loading) throw new Error('יש לסיים או לנקות את הסימון לפני העריכה.');
    return {selection: structuredClone(shapes), ...(garment && {garment_mask: garment, mask_target: maskTarget})};
  }
};
