<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>装配路径回放 · PegCheck</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f4ef;color:#20342e;font:15px "Microsoft YaHei UI",sans-serif}header{padding:20px 4vw;background:#163d35;color:white;display:flex;align-items:center;justify-content:space-between}header b{letter-spacing:1px}header span,small{font-size:12px}main{max-width:1440px;margin:auto;padding:20px 4vw}h1{font-size:clamp(22px,3vw,36px);margin:0 0 14px}.grid{display:grid;grid-template-columns:minmax(0,1.9fr) minmax(290px,1fr);gap:18px}.stage,aside,.controls{background:#fff;border:1px solid #d6ded6;border-radius:12px;overflow:hidden}.stage{position:relative;min-height:450px;background:#e9eee8}aside{max-height:540px;overflow-y:auto}canvas{width:100%;height:100%;position:absolute;touch-action:none}.hint{position:absolute;bottom:12px;left:14px;background:#ffffffe0;padding:6px 10px;border-radius:5px;font-size:12px;pointer-events:none}aside{padding:18px}h2{font-size:17px;margin:0 0 8px}hr{border:0;border-top:1px solid #dbe2dc;margin:14px 0}p{margin:6px 0;line-height:1.55}#verdict{font-size:20px;font-weight:bold}.bad{color:#ae3f27}.ok{color:#21634e}.meta{color:#526660;font-size:13px}.controls{margin-top:16px;padding:14px 20px}.line{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.line strong{margin-left:auto;font-variant-numeric:tabular-nums}button{font:inherit;border:1px solid #bdccc4;border-radius:6px;background:#f1f5f0;padding:6px 10px;color:#254d43;cursor:pointer}button:disabled{opacity:.45}input{width:100%;accent-color:#236e5c;margin:14px 0 4px}#legend p{display:flex;align-items:center;gap:8px;font-size:13px;overflow-wrap:anywhere}i{display:inline-block;flex:none;width:10px;height:10px;border-radius:50%}#point{font-family:Consolas,monospace}footer{margin-top:10px;color:#526660;font-size:12px}@media(max-width:780px){.grid{grid-template-columns:1fr}.stage{min-height:380px}main{padding:12px}}
</style><header><b>PegCheck　/　装配路径回放</b><span>直线插入 · mm</span></header><main><h1 id="title"></h1><div class="grid"><div class="stage"><canvas></canvas><label style="position:absolute;top:12px;left:14px;background:#ffffffe0;padding:5px;border-radius:5px"><input id="all" type="checkbox" style="width:auto;margin:4px">显示全部已装件</label><div class="hint">拖动旋转　滚轮缩放　双击复位　｜　显示网格已简化</div></div><aside><h2>路径检测</h2><div id="verdict"></div><p id="detail"></p><p id="point"></p><hr><h2>当前姿态</h2><div id="legend"></div><hr><h2>终位复核</h2><div id="seat" class="meta"></div></aside></div><div class="controls"><div class="line"><button id="play">播放</button><button id="prev">上一帧</button><button id="next">下一帧</button><button id="jump">首次越阈</button><button id="end">到位</button><strong id="travel"></strong></div><input type="range" id="slider" aria-label="已推进行程"><div class="meta" id="status"></div></div><footer id="params"></footer></main>
<script>
const D=__PAYLOAD__;
const $=s=>document.getElementById(s), fmt=(x,n=3)=>x.toFixed(n), events=D.events, hit=events[0];
const palette=['#208374','#809498','#b38d59','#7e81ab','#ac7189'];
const color=i=>palette[i%palette.length];
function node(parent,tag,str){const el=document.createElement(tag);el.textContent=str;parent.append(el);return el}
$('title').textContent=D.parts[0].name+'装入回放';
$('verdict').textContent=hit?(hit.hi===0?'起点已重叠':hit.hi===D.travel?'终位首次越阈':'途中受阻'):'各采样姿态均未越阈';
$('verdict').className=hit?'bad':'ok';
if(hit){const ties=events.filter(e=>e.lo<=hit.hi && e.hi>=hit.lo);
 $('detail').textContent=D.parts[0].name+' × '+ties.map(e=>D.parts[e.i+1].name).join('、')+'　｜　推进 '+fmt(hit.lo,4)+'–'+fmt(hit.hi,4)+' mm '+(ties.length>1?'（区间重叠，先后未分辨）':'');
 $('point').textContent='XYZ ('+hit.xyz.map(x=>fmt(x)).join(', ')+') mm';
}else $('detail').textContent='从起点到装配终位，各采样的零件对交叠体积均在容差内。';
function visible(i){return all.checked || i<2 || D.parts[i].name.startsWith('右手 ') || events.some(e=>e.i+1===i)}
function seats(){ seat.replaceChildren();D.seat.forEach((a,i)=>(visible(i+1)||a.volume>0||a.gap!==null&&a.gap<0.05)&&node($('seat'),'p',D.parts[i+1].name.replace(/^[pmr]_/, '')+'　'+fmt(a.volume,4)+' mm³ · '+(a.volume>D.tol?'终位干涉':a.gap!==null&&a.gap<0.05?'贴合候选，表面距离 '+fmt(a.gap,4)+' mm':'表面距离 ≥ 0.05 mm')));}
$('params').textContent='已检测 '+(D.parts.length-1)+' 个已装件　·　插入方向 ('+D.direction.map(x=>fmt(x,4)).join(', ')+')　·　采样步长 '+D.step+' mm　·　交叠阈值 '+D.tol+' mm³　·　首次越阈局部二分 ≤ 0.01 mm';
const slider=$('slider'), frames=D.frames,idxHit=hit?frames.findIndex(f=>f.s===hit.hi):-1;
slider.min=0;slider.max=frames.length-1;slider.value=hit?idxHit:frames.length-1;$('jump').disabled=!hit;
let yaw=-0.32,pitch=0.14,zoom=1,timer=null;
const canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d');
function draw(){
 const w=canvas.clientWidth,h=canvas.clientHeight,ratio=devicePixelRatio||1;canvas.width=w*ratio;canvas.height=h*ratio;ctx.scale(ratio,ratio);
 const frame=frames[+slider.value], d=D.direction.map(x=>x*(frame.s-D.travel));
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 function proj(v){const z=v[0]*sy+v[2]*cy;return [v[0]*cy-v[2]*sy,v[1]*cp-z*sp,v[1]*sp+z*cp]}
 let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
 const pp=D.models.map((m,i)=>!visible(i)?[]:m.v.map(v=>{const p=proj(v);const update=q=>{x0=Math.min(x0,q[0]);x1=Math.max(x1,q[0]);y0=Math.min(y0,q[1]);y1=Math.max(y1,q[1])};update(p);if(i)return p;update(proj(v.map((x,k)=>x-D.direction[k]*D.travel)));return proj(v.map((x,k)=>x+d[k]))}));
 const scale=Math.min(w*.9/(x1-x0||1),h*.84/(y1-y0||1))*zoom;
 const screen=p=>[(p[0]-(x0+x1)/2)*scale+w/2,(p[1]-(y0+y1)/2)*scale+h/2,p[2]*scale];
 const polys=[];
 D.models.forEach((m,i)=>{if(!visible(i))return;const pts=pp[i].map(screen),hex=(i&&frame.vol[i-1]>D.tol?'#c17854':color(i)).slice(1);
 const rgb=[0,2,4].map(k=>parseInt(hex.slice(k,k+2),16));
 for(const f of m.f){const a=pts[f[0]],b=pts[f[1]],c=pts[f[2]],u=b.map((n,k)=>n-a[k]),v=c.map((n,k)=>n-a[k]);
 const nx=u[1]*v[2]-u[2]*v[1],ny=u[2]*v[0]-u[0]*v[2],nz=u[0]*v[1]-u[1]*v[0];if(nz<=0)continue;
 const shade=.66+.36*Math.max(0,(-nx*.35-ny*.45+nz*.8)/(Math.hypot(nx,ny,nz)||1));
 polys.push([a,b,c,a[2]+b[2]+c[2],'rgb('+rgb.map(n=>Math.round(n*shade)).join(',')+')'])}});
 polys.sort((a,b)=>a[3]-b[3]);for(const [a,b,c,z,col] of polys){ctx.beginPath();ctx.moveTo(...a.slice(0,2));ctx.lineTo(...b.slice(0,2));ctx.lineTo(...c.slice(0,2));ctx.closePath();ctx.fillStyle=ctx.strokeStyle=col;ctx.lineWidth=.45;ctx.fill();ctx.stroke()}
 for(const e of events.filter(e=>e.hi===frame.s)){const [x,y]=screen(proj(e.xyz));ctx.strokeStyle='white';ctx.lineWidth=5;ctx.beginPath();ctx.arc(x,y,9,0,2*Math.PI);ctx.stroke();ctx.strokeStyle='#cb351d';ctx.lineWidth=2.5;ctx.stroke();ctx.beginPath();ctx.arc(x,y,2,0,2*Math.PI);ctx.fillStyle='#cb351d';ctx.fill()}
 $('legend').replaceChildren();seats();D.parts.forEach((p,i)=>{if(!visible(i))return;const row=node($('legend'),'p',''),dot=node(row,'i','');dot.style.background=color(i);node(row,'span',p.name+'　'+(i?fmt(frame.vol[i-1],4)+' mm³':'移动件'))});
 $('travel').textContent='已推进 '+fmt(frame.s,4)+' / '+fmt(D.travel,2)+' mm';
 $('status').textContent='剩余 '+fmt(D.travel-frame.s,4)+' mm　·　'+(frame.vol.some(v=>v>D.tol)?'当前姿态交叠超阈值':frame.s===D.travel?'已到位，当前交叠在容差内':'当前姿态在容差内')+(events.some(e=>e.hi===frame.s)?'　·　红圈为交叠区代表点（透视标记）':'');
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='播放'}
function go(i){slider.value=Math.max(0,Math.min(frames.length-1,i));draw()}
slider.oninput=()=>{stop();draw()};$('prev').onclick=()=>{stop();go(+slider.value-1)};$('next').onclick=()=>{stop();go(+slider.value+1)};$('jump').onclick=()=>{stop();go(idxHit)};$('end').onclick=()=>{stop();go(frames.length-1)};
$('play').onclick=()=>{if(timer){stop();return}if(+slider.value===frames.length-1)go(0);$('play').textContent='暂停';timer=setInterval(()=>{go(+slider.value+1);if(+slider.value===frames.length-1)stop()},120)};
let last;canvas.onpointerdown=e=>{last=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(last){yaw+=(e.clientX-last[0])*.009;pitch+=(e.clientY-last[1])*.009;last=[e.clientX,e.clientY];draw()}};canvas.onpointerup=canvas.onpointercancel=()=>last=null;canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.3,Math.min(5,zoom*Math.exp(-e.deltaY*.001)));draw()};canvas.ondblclick=()=>{yaw=-.32;pitch=.14;zoom=1;draw()};all.checked=D.parts.length<=3 || !D.parts[0].name.includes('蝴蝶结');all.onchange=draw;window.onresize=draw;draw();
</script></html>


