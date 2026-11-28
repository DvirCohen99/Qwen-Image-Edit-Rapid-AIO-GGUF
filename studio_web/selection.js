const byId = id => document.getElementById(id);
const canvas = byId('outline'), ctx = canvas.getContext('2d');
let image = null, shapes = [], path = [], drawing = false;
function paint() {
  byId('area').hidden = !image;
  canvas.hidden = !image || !(drawing || shapes.length);
  canvas.classList.toggle('drawing', drawing);
  byId('draw').disabled = drawing || shapes.length >= 16;
  byId('undoVertex').disabled = !path.length;
  byId('closeShape').disabled = path.length < 3;
  byId('resetShape').disabled = !(drawing || shapes.length);
  byId('vertices').textContent = drawing ? 'נקודות בסימון: '+path.length : (shapes.length ? 'אזורים לעריכה: '+shapes.length : '');
  if (canvas.hidden) return;
  const stage=byId('stage');
  const scale=Math.min(stage.clientWidth/image.w,stage.clientHeight/image.h);
  const w=Math.round(scale*image.w),h=Math.round(scale*image.h);
  canvas.style.width=w+'px';canvas.style.height=h+'px';
  const dpr=Math.min(window.devicePixelRatio || 1, 3);
  canvas.width=w*dpr;canvas.height=h*dpr;ctx.scale(dpr,dpr);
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
byId('draw').onclick=()=>{drawing=true;paint();byId('stage').scrollIntoView({block:'center'});};
byId('undoVertex').onclick=()=>{path.pop();paint();};
byId('closeShape').onclick=()=>{if(path.length>=3){shapes.push(path);path=[];drawing=false;paint();}};
byId('resetShape').onclick=()=>{shapes=[];path=[];drawing=false;paint();};
canvas.onclick=e=>{
  if(!drawing || path.length>=128)return;
  const r=canvas.getBoundingClientRect();
  const clamp=n=>Math.min(1,Math.max(0,n));
  path.push([clamp((e.clientX-r.left)/r.width),clamp((e.clientY-r.top)/r.height)]);paint();
};
new ResizeObserver(paint).observe(byId('stage'));
export const selection={
  primary(next){if(next?.blob!==image?.blob){shapes=[];path=[];drawing=false;}image=next;paint();},
  restore(items){shapes=structuredClone(items);path=[];drawing=false;paint();},
  value(){if(drawing)throw new Error('יש לסגור את הסימון או לנקות אותו לפני העריכה.');return structuredClone(shapes);}
};
