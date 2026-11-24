
"use strict";
const W=800,H=600,cv=document.getElementById('c'),ctx=cv.getContext('2d');
const DPR=Math.min(2,devicePixelRatio||1);
cv.width=W*DPR;cv.height=H*DPR;cv.style.width=W+'px';cv.style.height=H+'px';ctx.scale(DPR,DPR);

// ---- tiny synth ----
let AC=null;
function ac(){if(!AC)AC=new (window.AudioContext||window.webkitAudioContext)();if(AC.state==='suspended')AC.resume();return AC;}
function beep(f,d,type='square',vol=.15,slide=0){
  const a=ac(),t=a.currentTime,o=a.createOscillator(),g=a.createGain();
  o.type=type;o.frequency.setValueAtTime(f,t);
  if(slide)o.frequency.exponentialRampToValueAtTime(Math.max(30,f+slide),t+d);
  g.gain.setValueAtTime(vol,t);g.gain.exponentialRampToValueAtTime(.001,t+d);
  o.connect(g).connect(a.destination);o.start(t);o.stop(t+d);
}
// ---- state ----
let state='title'; // title, play, pause, dead, over
let score=0,combo=0,best=0,lives=3,level=1,slow=1,shake=0,flash=0,flashCol='255,255,255';
const paddle={x:W/2,y:H-34,w:110,h:14,glow:0};
let balls=[],bricks=[],parts=[],pops=[],pows=[],lasers=[];
let keys={};
function launch(b){b.stuck=false;b.vy=-520;b.vx=(Math.random()*2-1)*180;beep(300,.12,'triangle',.2,300);}
function startGame(){score=0;combo=0;lives=3;level=1;slow=1;state='play';newLevel();}
function respawn(){balls=[{x:paddle.x,y:paddle.y-12,vx:0,vy:0,stuck:true,r:7}];slow=1;state='play';}
function newLevel(){
  bricks=[];pows=[];lasers=[];balls=[{x:paddle.x,y:paddle.y-12,vx:0,vy:0,stuck:true,r:7}];
  const cols=12,rows=8,bw=62,bh=26,gap=6,ox=(W-cols*(bw+gap)+gap)/2,oy=70;
  for(let r=0;r<rows;r++)for(let c=0;c<cols;c++){
    const x=ox+c*(bw+gap),y=oy+r*(bh+gap);
    if(level%2===1&&r>0&&r<rows-1&&c>0&&c<cols-1&&((r+c)%2===0&&Math.random()<.25))continue; // checker holes
    if(level%2===0&&Math.hypot(c-cols/2,r-rows/2)>rows*1.15)continue; // oval
    const hp=r<2?2:1;
    bricks.push({x,y,w:bw,h:bh,hp,max:hp,flash:0,dead:false});
  }
}
addEventListener('keydown',e=>{keys[e.code]=true;
  if(e.code==='Space'){ac();
    if(state==='title'||state==='over')startGame();
    else if(state==='play'&&balls.some(b=>b.stuck))balls.forEach(b=>b.stuck&&launch(b));
    else if(state==='dead')respawn();
  }
  if(e.code==='KeyP'&&(state==='play'||state==='pause'))state=state==='pause'?'play':'pause';
});
addEventListener('keyup',e=>keys[e.code]=false);
cv.addEventListener('mousemove',e=>{const r=cv.getBoundingClientRect();paddle.x=(e.clientX-r.left)*W/r.width;});
cv.addEventListener('mousedown',()=>{ac();
  if(state==='title'||state==='over')startGame();
  else if(state==='play'&&balls.some(b=>b.stuck))balls.forEach(b=>b.stuck&&launch(b));
  else if(state==='dead')respawn();
});
// ---- physics ----
function hitBrick(b,br){
  br.hp--;br.flash=1;
  if(br.hp<=0){
    br.dead=true;combo++;shake=Math.min(14,4+combo*.8);flash=.25;
    const col=br.col||'#fff';
    burst(b.x,b.y,col,18+combo*2);
    const pts=10*combo;score+=pts;
    pops.push({x:b.x,y:b.y-10,t:1,txt:'+'+pts,col});
    beep(220+Math.min(combo,12)*60,.15,'square',.18,120);
    if(Math.random()<.18)dropPow(br.x+br.w/2,br.y+br.h/2);
    if(!bricks.some(x=>!x.dead)){ // level clear
      score+=500*level;pops.push({x:W/2,y:H/2,t:2,txt:'LEVEL CLEAR +'+500*level,col:'#fff'});
      flash=.6;flashCol='120,255,180';shake=16;
      level++;setTimeout(()=>{if(state==='play')newLevel();},900);
    }
  } else beep(160,.08,'square',.12,-40);
}
function stepBall(b,dt){
  const steps=Math.ceil(Math.abs(b.vx)*dt/8),n=Math.max(1,steps);
  for(let i=0;i<n;i++){
    b.x+=b.vx*dt/n;b.y+=b.vy*dt/n;
    if(b.x<b.r){b.x=b.r;b.vx=Math.abs(b.vx);beep(140,.06,'sine',.1);} 
    if(b.x>W-b.r){b.x=W-b.r;b.vx=-Math.abs(b.vx);beep(140,.06,'sine',.1);}
    if(b.y<b.r){b.y=b.r;b.vy=Math.abs(b.vy);beep(140,.06,'sine',.1);}
    // paddle
    if(b.vy>0&&b.y+b.r>=paddle.y&&b.y-b.r<=paddle.y+paddle.h&&Math.abs(b.x-paddle.x)<paddle.w/2+b.r){
      const rel=Math.max(-1,Math.min(1,(b.x-paddle.x)/(paddle.w/2+b.r)));
      const sp=Math.hypot(b.vx,b.vy)*1.01;
      const ang=rel*1.05; // up to ~60deg
      b.vx=sp*Math.sin(ang);b.vy=-Math.abs(sp*Math.cos(ang));
      b.y=paddle.y-b.r;paddle.glow=1;combo=0;
      beep(500,.08,'triangle',.15,200);
    }
    // bricks
    for(const br of bricks){
      if(br.dead)continue;
      if(b.x+b.r>br.x&&b.x-b.r<br.x+br.w&&b.y+b.r>br.y&&b.y-b.r<br.y+br.h){
        const ox=Math.min(b.x+b.r-br.x,b.x-b.r-(br.x+br.w));
        const oy=Math.min(b.y+b.r-br.y,b.y-b.r-(br.y+br.h));
        if(ox<oy){b.vx=-b.vx;b.x=ox<0?br.x-b.r:br.x+br.w+b.r;}
        else{b.vy=-b.vy;b.y=oy<0?br.y-b.r:br.y+br.h+b.r;}
        hitBrick(b,br);break;
      }
    }
  }
  const sp=Math.hypot(b.vx,b.vy),mx=760;
  if(sp>mx){b.vx*=mx/sp;b.vy*=mx/sp;}
  if(b.y-b.r>H){b.dead=true;}
}
function dropPow(x,y){
  const t=['wide','laser','slow','life','multi'][Math.floor(Math.random()*5)];
  pows.push({x,y,vy:120,t,rot:0});
}
// ---- power-ups ----
function applyPow(t){
  flash=.5;flashCol='120,255,200';
  if(t==='wide'){paddle.w=Math.min(200,paddle.w+30);}
  else if(t==='laser'){paddle.laser=6;}
  else if(t==='slow'){slow=.55;setTimeout(()=>slow=1,5000);}
  else if(t==='life'){lives=Math.min(6,lives+1);}
  else if(t==='multi'){for(const b of balls.slice(0,2)){balls.push({x:b.x,y:b.y,vx:-b.vx+80,vy:b.vy,r:b.r,stuck:false});balls.push({x:b.x,y:b.y,vx:b.vx+80,vy:b.vy,r:b.r,stuck:false});}}
  beep(700,.2,'sawtooth',.15,500);
}
function hitBrick(b,br){
  br.hp--;combo++;
  const pts=10*combo*level;
  score+=pts;
  pops.push({x:br.x+br.w/2,y:br.y,txt:'+'+pts,t:1,col:br.col});
  shake=Math.min(14,3+combo*.8);
  for(let i=0;i<8+combo;i++)parts.push({x:br.x+br.w/2,y:br.y+br.h/2,vx:(Math.random()*2-1)*260,vy:(Math.random()*2-1)*260-60,life:.6+Math.random()*.4,col:br.col,r:2+Math.random()*3});
  beep(200+combo*40,.09,'square',.12,120);
  if(br.hp<=0){br.dead=true;shake+=4;flash=Math.max(flash,.25);flashCol=br.col;
    for(let i=0;i<18;i++)parts.push({x:br.x+br.w/2,y:br.y+br.h/2,vx:(Math.random()*2-1)*380,vy:(Math.random()*2-1)*380,life:.5+Math.random()*.5,col:br.col,r:2+Math.random()*4});
    if(Math.random()<.18)dropPow(br.x+br.w/2,br.y+br.h/2);
  } else beep(120,.05,'sine',.08);
  if(!bricks.some(x=>!x.dead)){level++;flash=1;flashCol='255,255,255';pops.push({x:W/2,y:H/2,txt:'LEVEL '+level,t:2,col:'120,200,255'});setTimeout(newLevel,900);}
}
function updateFx(dt){
  for(const p of parts){p.x+=p.vx*dt;p.y+=p.vy*dt;p.vy+=500*dt;p.life-=dt;}
  parts=parts.filter(p=>p.life>0);
  for(const p of pops){p.y-=40*dt;p.t-=dt;}pops=pops.filter(p=>p.t>0);
  for(const l of lasers){l.y-=700*dt;if(l.y<0)l.dead=true;}
  lasers=lasers.filter(l=>!l.dead);
  for(const pw of pows){pw.y+=pw.vy*dt;pw.rot+=dt*4;
    if(pw.y+paddle.h/2>paddle.y&&Math.abs(pw.x-paddle.x)<paddle.w/2+10){applyPow(pw.t);pw.dead=true;}
    if(pw.y>H)pw.dead=true;}
  pows=pows.filter(p=>!p.dead);
  if(paddle.laser>0){paddle.laser-=dt;if(Math.random()<dt*12){lasers.push({x:paddle.x-paddle.w/2+6,y:paddle.y-8});lasers.push({x:paddle.x+paddle.w/2-6,y:paddle.y-8});beep(900,.05,'sawtooth',.06,-400);}}
  for(const l of lasers)for(const br of bricks){if(br.dead)continue;if(l.x>br.x&&l.x<br.x+br.w&&l.y>br.y&&l.y<br.y+br.h){br.hp--;l.dead=true;if(br.hp<=0){br.dead=true;for(let i=0;i<10;i++)parts.push({x:br.x+br.w/2,y:br.y+br.h/2,vx:(Math.random()*2-1)*300,vy:(Math.random()*2-1)*300,life:.5,col:br.col,r:3});}break;}}
  shake=Math.max(0,shake-dt*30);flash=Math.max(0,flash-dt*2);paddle.glow=Math.max(0,paddle.glow-dt*3);
}
// ---- rendering ----
function draw(){
  ctx.save();
  if(shake>0)ctx.translate((Math.random()*2-1)*shake,(Math.random()*2-1)*shake);
  const g=ctx.createLinearGradient(0,0,0,H);g.addColorStop(0,'#0a0e2a');g.addColorStop(1,'#1a0a2a');
  ctx.fillStyle=g;ctx.fillRect(-20,-20,W+40,H+40);
  for(const br of bricks){if(br.dead)continue;const a=br.hp/br.maxHp;
    ctx.fillStyle=`rgba(${br.col},${.35+.65*a})`;ctx.fillRect(br.x,br.y,br.w,br.h);
    ctx.fillStyle='rgba(255,255,255,.25)';ctx.fillRect(br.x,br.y,br.w,3);}
  for(const pw of pows){ctx.save();ctx.translate(pw.x,pw.y);ctx.rotate(pw.rot);
    ctx.fillStyle=pw.col;ctx.fillRect(-12,-12,24,24);ctx.restore();
    ctx.fillStyle='#fff';ctx.font='bold 12px monospace';ctx.textAlign='center';ctx.fillText(pw.t.toUpperCase(),pw.x,pw.y+4);}
  for(const l of lasers){ctx.fillStyle='#ff4466';ctx.fillRect(l.x-2,l.y-14,4,14);}
  for(const b of balls){const rg=ctx.createRadialGradient(b.x-3,b.y-3,1,b.x,b.y,b.r+6);
    rg.addColorStop(0,'#fff');rg.addColorStop(.5,'#88ddff');rg.addColorStop(1,'rgba(80,150,255,0)');
    ctx.fillStyle=rg;ctx.beginPath();ctx.arc(b.x,b.y,b.r+6,0,7);ctx.fill();}
  ctx.fillStyle='#e8f4ff';ctx.shadowColor='#66ccff';ctx.shadowBlur=18+paddle.glow*20;
  ctx.fillRect(paddle.x-paddle.w/2,paddle.y-paddle.h/2,paddle.w,paddle.h);
  ctx.shadowBlur=0;ctx.fillStyle='rgba(255,255,255,.5)';ctx.fillRect(paddle.x-paddle.w/2,paddle.y-paddle.h/2,paddle.w,3);
  for(const p of parts){ctx.globalAlpha=Math.max(0,p.life);ctx.fillStyle=`rgb(${p.col})`;ctx.fillRect(p.x-p.r/2,p.y-p.r/2,p.r,p.r);}
  ctx.globalAlpha=1;
  for(const p of pops){ctx.globalAlpha=Math.min(1,p.t);ctx.fillStyle=`rgb(${p.col})`;ctx.font='bold 16px monospace';ctx.textAlign='center';ctx.fillText(p.txt,p.x,p.y);}
  ctx.globalAlpha=1;
  ctx.fillStyle='#fff';ctx.font='bold 20px monospace';ctx.textAlign='left';ctx.fillText('SCORE '+score,16,28);
  ctx.textAlign='right';ctx.fillText('BEST '+best,W-16,28);
  ctx.textAlign='center';ctx.fillText('LVL '+level,W/2,28);
  for(let i=0;i<lives;i++){ctx.beginPath();ctx.arc(W/2-40+i*18,44,5,0,7);ctx.fill();}
  if(flash>0){ctx.fillStyle=`rgba(${flashCol},${flash*.4})`;ctx.fillRect(-20,-20,W+40,H+40);}
  if(state==='title'){ctx.fillStyle='rgba(0,0,0,.5)';ctx.fillRect(0,0,W,H);
    ctx.fillStyle='#88ddff';ctx.font='bold 52px monospace';ctx.fillText('NEON BREAKER',W/2,H/2-40);
    ctx.fillStyle='#fff';ctx.font='18px monospace';ctx.fillText('move: mouse / arrows   launch: click / space',W/2,H/2+10);
    ctx.fillText('press any key to start',W/2,H/2+40);}
  if(state==='over'){ctx.fillStyle='rgba(0,0,0,.6)';ctx.fillRect(0,0,W,H);
    ctx.fillStyle='#ff6688';ctx.font='bold 48px monospace';ctx.fillText('GAME OVER',W/2,H/2-30);
    ctx.fillStyle='#fff';ctx.font='20px monospace';ctx.fillText('score '+score+'   best '+best,W/2,H/2+10);
    ctx.fillText('press any key to restart',W/2,H/2+40);}
  ctx.restore();
}
// ---- main loop ----
let last=0;
function loop(t){
  const dt=Math.min(.033,(t-last)/1000);last=t;
  if(state==='play'||state==='dead'){
    if(keys.ArrowLeft)paddle.x-=paddle.spd*dt;
    if(keys.ArrowRight)paddle.x+=paddle.spd*dt;
    paddle.x=Math.max(paddle.w/2,Math.min(W-paddle.w/2,paddle.x));
    const sp=slow>0?.55:1;
    for(const b of balls){b.x+=b.vx*sp*dt;b.y+=b.vy*sp*dt;
      if(b.x<b.r){b.x=b.r;b.vx=Math.abs(b.vx);beep(200,.05,'square',.05);}
      if(b.x>W-b.r){b.x=W-b.r;b.vx=-Math.abs(b.vx);beep(200,.05,'square',.05);}
      if(b.y<b.r){b.y=b.r;b.vy=Math.abs(b.vy);beep(200,.05,'square',.05);}
      if(b.y>H+20){b.dead=true;continue;}
      if(b.vy>0&&b.y+b.r>=paddle.y-paddle.h/2&&b.y+b.r<=paddle.y+paddle.h/2&&Math.abs(b.x-paddle.x)<paddle.w/2+b.r){
        const rel=(b.x-paddle.x)/(paddle.w/2);b.vy=-Math.abs(b.vy);
        b.vx+=rel*260;beep(320,.06,'square',.08);burst(b.x,paddle.y,6,'#88ddff');}
      for(const br of bricks){if(br.dead)continue;
        if(b.x+b.r>br.x&&b.x-b.r<br.x+br.w&&b.y+b.r>br.y&&b.y-b.r<br.y+br.h){
          const ox=Math.min(b.x+b.r-br.x,b.x-b.r-(br.x+br.w));
          const oy=Math.min(b.y+b.r-br.y,b.y-b.r-(br.y+br.h));
          if(ox<oy)b.vx=-b.vx;else b.vy=-b.vy;
          hitBrick(br,b);break;}}}
    balls=balls.filter(b=>!b.dead);
    if(balls.length===0&&state==='play'){lives--;beep(120,.4,'sawtooth',.15);shake=12;flash=.8;flashCol='255,60,60';
      if(lives<0){state='over';if(score>best){best=score;localStorage.setItem('nb_best',best);}}
      else respawn();}
    updateFx(dt);
    if(slow>0)slow-=dt;
    if(paddle.glow>0)paddle.glow-=dt;
    if(shake>0)shake*=.85;if(shake<.3)shake=0;
    if(flash>0)flash-=dt*2;
  }
  draw();
  requestAnimationFrame(loop);
}
// ---- input ----
cv.addEventListener('mousemove',e=>{const r=cv.getBoundingClientRect();paddle.x=(e.clientX-r.left)*(W/r.width);});
cv.addEventListener('mousedown',()=>{if(state==='play')launch();});
addEventListener('keydown',e=>{keys[e.key]=true;
  if(state==='title'||state==='over'){startGame();}
  if(e.key===' '&&state==='play')launch();
  if(e.key==='p'&&state==='play')state='pause';
  if(e.key==='p'&&state==='pause')state='play';});
addEventListener('keyup',e=>{keys[e.key]=false;});
newLevel();state='title';requestAnimationFrame(loop);
