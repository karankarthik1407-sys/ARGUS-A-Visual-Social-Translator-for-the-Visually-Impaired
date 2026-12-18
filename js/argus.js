/* ARGUS v2 — Visual Social Translator
 *
 * Pipeline per frame:
 *   camera -> MediaPipe hands (+ faces, + objects) -> hand-shape features
 *   -> gesture interpretation (unchanged ARGUS rules)
 *   -> social context: who is it for, what is it pointing at, head cues
 *   -> event manager (stable cues only) -> caption, sound cue, voice, timeline
 */
import {LANGUAGE_META,DIR_WORDS,voiceSupportedForLanguage,localizedSpeech,objectName} from "./i18n.js";
import {FaceAnalyzer,ownerFace,pointingTarget,pointingRay} from "./social.js";
import {feedback,cueFamily} from "./feedback.js";
import {simulateStep,DEMO_STEPS,SIM_W,SIM_H} from "./simulator.js";

const TASKS_URL="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";
const WASM_URL="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm";
const MODEL={
  gesture:"https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/gesture_recognizer.task",
  face:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
  object:"https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite"
};

const $=id=>document.getElementById(id);
const video=$("video");
const canvas=$("canvas");
const ctx=canvas.getContext("2d");

let model=null;          // GestureRecognizer (required)
let faceModel=null;      // FaceLandmarker (optional)
let objectModel=null;    // ObjectDetector (optional)
let stream=null;
let running=false;       // live camera running
let demoRunning=false;
let demoStart=0;
let lastVideoTime=-1;
let frameCounter=0, lastFpsTime=performance.now();
let voiceOn=true;
let speechPrimed=false;
let selectedLanguage="en-IN";
let faceAnalyzer=new FaceAnalyzer();
let lastFaceRun=0, lastObjectRun=0;
let lastHandCount=0;
let frameCostAvg=16;          // ms spent on models per frame (moving average)
let lastDetections=[], lastDetectionsAt=0;
let frameNo=0;
let lastSpoken=null;

/* ---------- boot ---------- */
let bootValue=0, bootMinimumDone=false, bootModelDone=false;
function setBoot(v,label){
  bootValue=Math.max(bootValue,Math.min(100,v));
  $("bootProgress").style.width=`${bootValue}%`;
  $("bootPercent").textContent=`${Math.round(bootValue)}%`;
  if(label) $("bootSub").textContent=label;
}
const bootTick=setInterval(()=>{
  if(bootValue<86) setBoot(bootValue+(bootValue<50?4:1.2),bootValue<45?"Loading perception runtime":"Preparing models");
},90);
setTimeout(()=>{bootMinimumDone=true;finishBoot();},1400);
// Never leave the user on the boot screen: continue after 9 s even on a slow network.
setTimeout(()=>{bootModelDone=true;finishBoot();},9000);
function finishBoot(){
  if(!bootMinimumDone||!bootModelDone) return;
  clearInterval(bootTick);
  setBoot(100,"Ready");
  setTimeout(()=>$("boot").classList.add("done"),300);
}

function setChip(id,state,title){
  const el=$(id);
  if(!el) return;
  el.dataset.state=state;
  if(title) el.title=title;
}

const D2=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
const D3=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y,(a.z||0)-(b.z||0));
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));

function angle3(a,b,c){
  const ux=a.x-b.x, uy=a.y-b.y, uz=(a.z||0)-(b.z||0);
  const vx=c.x-b.x, vy=c.y-b.y, vz=(c.z||0)-(b.z||0);
  const dot=ux*vx+uy*vy+uz*vz;
  const den=Math.hypot(ux,uy,uz)*Math.hypot(vx,vy,vz);
  if(den<1e-7) return 0;
  return Math.acos(clamp(dot/den,-1,1))*180/Math.PI;
}

function makeCue(key,title,detail,speech,conf,stableMs,priority,social,source){
  return {key,title,detail,speech,conf:clamp(conf,0,1),stableMs,priority,social,source};
}

/* ---------- 3D finger state ---------- */

function palmScale3(w){
  return Math.max(.015, (D3(w[0],w[9]) + D3(w[5],w[17])) / 2);
}

function handState(w){
  const scale=palmScale3(w);

  const ang={
    i1:angle3(w[5],w[6],w[7]), i2:angle3(w[6],w[7],w[8]),
    m1:angle3(w[9],w[10],w[11]),m2:angle3(w[10],w[11],w[12]),
    r1:angle3(w[13],w[14],w[15]),r2:angle3(w[14],w[15],w[16]),
    p1:angle3(w[17],w[18],w[19]),p2:angle3(w[18],w[19],w[20])
  };

  const straight = (a,b) => {
    const joint=Math.min(a,b);
    return clamp((joint-105)/60,0,1);
  };

  const s={
    i:straight(ang.i1,ang.i2),
    m:straight(ang.m1,ang.m2),
    r:straight(ang.r1,ang.r2),
    p:straight(ang.p1,ang.p2)
  };

  return {
    scale,
    ang,
    s,
    thumbIndex:D3(w[4],w[8])/scale,
    thumbMiddle:D3(w[4],w[12])/scale,
    thumbSpread:D3(w[4],w[5])/scale,
    thumbPinky:D3(w[4],w[20])/scale
  };
}

/* ---------- tuning ---------- */

const TUNE_KEY="argus_demo_tune_v1";
let tune={
  pointThreshold:.63,
  waveSpan:.72,
  wavePath:1.35,
  waveOpen:.34
};

try{
  const saved=JSON.parse(localStorage.getItem(TUNE_KEY)||"null");
  if(saved) tune={...tune,...saved};
}catch{}

function saveTune(){
  try{ localStorage.setItem(TUNE_KEY,JSON.stringify(tune)); }catch{}
  $("tuneDiag").textContent=`P ${tune.pointThreshold.toFixed(2)} • W ${tune.wavePath.toFixed(1)}x`;
}

saveTune();

let tuneMode=false;
let tuneStage=-1;
let tuneStarted=0;
let tuneSamples=[];
let tuneWaveTrack=[];

function openTune(){
  $("tuneOverlay").classList.add("show");
  tuneMode=false;
  tuneStage=-1;
  $("tuneInstruction").textContent="ARGUS can adapt pointing and waving thresholds to this camera and your hand.";
  $("tuneCount").textContent="READY";
  $("tuneBar").style.width="0%";
  $("beginTune").style.display="";
}

function closeTune(){
  $("tuneOverlay").classList.remove("show");
  tuneMode=false;
  tuneStage=-1;
}

function startTune(){
  if(!running){
    $("tuneInstruction").textContent="Start ARGUS first, then run accuracy tuning.";
    return;
  }
  tuneMode=true;
  tuneStage=0;
  tuneSamples=[];
  tuneWaveTrack=[];
  tuneStarted=performance.now();
  $("beginTune").style.display="none";
  $("tuneInstruction").textContent="STEP 1/3 — Hold an OPEN PALM steady.";
}

function updateTune(result){
  if(!tuneMode) return;
  const now=performance.now();
  const elapsed=now-tuneStarted;
  const duration=tuneStage===2 ? 2600 : 1500;
  $("tuneBar").style.width=`${clamp(elapsed/duration*100,0,100)}%`;
  $("tuneCount").textContent=`${Math.max(0,Math.ceil((duration-elapsed)/100)/10).toFixed(1)}s`;

  if(result.landmarks?.[0] && result.worldLandmarks?.[0]){
    const lm=result.landmarks[0];
    const w=result.worldLandmarks[0];
    const st=handState(w);

    if(tuneStage===0){
      tuneSamples.push((st.s.i+st.s.m+st.s.r+st.s.p)/4);
    }

    if(tuneStage===1){
      const point=pointMetrics(lm,w,st);
      if(point) tuneSamples.push(point.score);
    }

    if(tuneStage===2){
      const ps=Math.max(.025,D2(lm[5],lm[17]));
      const x=(lm[0].x+lm[5].x+lm[9].x+lm[13].x+lm[17].x)/5;
      const y=(lm[0].y+lm[5].y+lm[9].y+lm[13].y+lm[17].y)/5;
      tuneWaveTrack.push({x,y,s:ps,t:now});
    }
  }

  if(elapsed<duration) return;

  if(tuneStage===0){
    const avg=tuneSamples.length ? tuneSamples.reduce((a,b)=>a+b,0)/tuneSamples.length : .65;
    tune.waveOpen=clamp(avg*.55,.28,.52);
    tuneSamples=[];
    tuneStage=1;
    tuneStarted=now;
    $("tuneInstruction").textContent="STEP 2/3 — Point clearly to your RIGHT.";
    return;
  }

  if(tuneStage===1){
    const avg=tuneSamples.length ? tuneSamples.reduce((a,b)=>a+b,0)/tuneSamples.length : .72;
    tune.pointThreshold=clamp(avg*.84,.56,.72);
    tuneSamples=[];
    tuneStage=2;
    tuneStarted=now;
    $("tuneInstruction").textContent="STEP 3/3 — Wave naturally LEFT → RIGHT → LEFT.";
    return;
  }

  if(tuneStage===2){
    const metrics=motionMetrics(tuneWaveTrack);
    if(metrics){
      tune.waveSpan=clamp(metrics.span*.55,.55,.95);
      tune.wavePath=clamp(metrics.pathX*.55,1.05,1.65);
    }
    saveTune();
    tuneMode=false;
    tuneStage=3;
    $("tuneCount").textContent="DONE";
    $("tuneBar").style.width="100%";
    $("tuneInstruction").textContent="Accuracy tune saved. Close this and test normally.";
    $("beginTune").style.display="";
    $("beginTune").textContent="Tune Again";
  }
}

/* ---------- pointing ---------- */

function pointMetrics(lm,w,st){
  const index=st.s.i;
  const otherCurl=((1-st.s.m)+(1-st.s.r)+(1-st.s.p))/3;

  const indexReach=clamp((D3(w[5],w[8])/st.scale-.55)/.75,0,1);
  const wristAdv=clamp((D3(w[0],w[8])-D3(w[0],w[6]))/st.scale/.65,0,1);

  const rawScore=.52*index + .31*otherCurl + .10*indexReach + .07*wristAdv;

  const dx=-(lm[8].x-lm[5].x);
  const dy=lm[8].y-lm[5].y;
  const palmWidth=Math.max(.025,D2(lm[5],lm[17]));
  const vectorMag=Math.hypot(dx,dy)/palmWidth;

  if(vectorMag<.48) return null;

  return {score:rawScore,dx,dy,vectorMag};
}

function direction8(dx,dy){
  const deg=Math.atan2(dy,dx)*180/Math.PI;
  const dirs=[
    ["right",0],["down-right",45],["down",90],["down-left",135],
    ["left",180],["up-left",-135],["up",-90],["up-right",-45]
  ];
  let best=dirs[0],err=999;
  for(const d of dirs){
    const e=Math.abs(((deg-d[1]+180)%360)-180);
    if(e<err){err=e;best=d}
  }
  return {dir:best[0],deg,err};
}


function detectVictory(lm,w,st,raw,rawScore){
  const s=st.s;

  // A V-sign is INDEX + MIDDLE straight, with RING + PINKY curled.
  // We deliberately check this BEFORE pointing so MediaPipe's Pointing_Up
  // misclassification cannot steal the two-finger gesture.
  const shapeScore =
    .34*s.i +
    .34*s.m +
    .16*(1-s.r) +
    .16*(1-s.p);

  const palmWidth=Math.max(.025,D2(lm[5],lm[17]));
  const tipSeparation=D2(lm[8],lm[12])/palmWidth;

  // The two fingertips should be visibly separated. This rejects a single
  // index finger whose middle finger is only partially extended.
  const geometryGood =
    s.i>.56 &&
    s.m>.54 &&
    s.r<.52 &&
    s.p<.52 &&
    tipSeparation>.32 &&
    shapeScore>.63;

  const modelGood = raw==="Victory" && rawScore>.30;

  if(!(geometryGood || modelGood)) return null;

  const confidence = clamp(
    Math.max(
      modelGood ? rawScore : 0,
      .78 + (shapeScore-.63)*.45 + Math.min(tipSeparation,.9)*.08
    ),
    .79,.97
  );

  return makeCue(
    "victory",
    "✌ VICTORY / TWO FINGERS",
    "Two raised fingers are visible.",
    "",
    confidence,
    300,
    7,
    false,
    geometryGood ? "two-finger geometry" : "MediaPipe"
  );
}

function detectPoint(lm,w,st,raw){
  // v2 fix: a pointing hand has its other fingers curled. Without this check an
  // open palm (all fingers straight) scored high enough to be called "pointing up".
  const otherCurl=((1-st.s.m)+(1-st.s.r)+(1-st.s.p))/3;
  if(otherCurl<.45) return null;
  const m=pointMetrics(lm,w,st);
  if(!m) return null;

  const modelBoost=raw==="Pointing_Up" ? .05 : 0;
  const required=tune.pointThreshold-modelBoost;

  if(m.score<required) return null;

  const d=direction8(m.dx,m.dy);
  $("pointDiag").textContent=`${d.dir} • ${d.deg.toFixed(0)}° • ${m.score.toFixed(2)}`;

  return makeCue(
    `point-${d.dir}`,
    `👉 POINTING ${d.dir.toUpperCase()}`,
    `Someone is indicating ${d.dir}.`,
    `Someone is pointing ${d.dir}.`,
    clamp(.76+(m.score-required)*.55+(1-d.err/45)*.05,.77,.96),
    260,
    6,
    true,
    "point"
  );
}

/* ---------- motion ---------- */

const tracks=new Map();

function trackFor(key){
  if(!tracks.has(key)){
    tracks.set(key,{
      palm:[],
      indexAngles:[],
      lastWave:0,
      lastSweep:0,
      lastBeckon:0
    });
  }
  return tracks.get(key);
}

function trim(arr,now,ms){
  while(arr.length && now-arr[0].t>ms) arr.shift();
}

function smoothPath(points){
  if(!points.length) return [];
  let sx=points[0].x, sy=points[0].y;
  return points.map(p=>{
    sx=sx*.58+p.x*.42;
    sy=sy*.58+p.y*.42;
    return {...p,x:sx,y:sy};
  });
}

function motionMetrics(points){
  if(points.length<6) return null;

  const pts=smoothPath(points);
  const widths=pts.map(p=>p.s).sort((a,b)=>a-b);
  const palmWidth=Math.max(.025,widths[Math.floor(widths.length/2)] || .05);

  let pathX=0,pathY=0;
  let minX=Infinity,maxX=-Infinity;

  for(let i=0;i<pts.length;i++){
    minX=Math.min(minX,pts[i].x);
    maxX=Math.max(maxX,pts[i].x);

    if(i){
      pathX+=Math.abs(pts[i].x-pts[i-1].x)/palmWidth;
      pathY+=Math.abs(pts[i].y-pts[i-1].y)/palmWidth;
    }
  }

  // Detect sustained horizontal direction runs rather than frame jitter.
  // A natural LEFT → RIGHT → LEFT wave contains ONE direction reversal.
  let runs=[];
  let current=0;
  let runDistance=0;

  for(let i=2;i<pts.length;i++){
    const dx=(pts[i].x-pts[i-2].x)/palmWidth;
    const sign=Math.abs(dx)>.045 ? Math.sign(dx) : 0;

    if(!sign) continue;

    if(sign!==current){
      if(current && runDistance>.12) runs.push(current);
      current=sign;
      runDistance=Math.abs(dx);
    }else{
      runDistance+=Math.abs(dx);
    }
  }

  if(current && runDistance>.12) runs.push(current);

  const compact=[];
  for(const r of runs){
    if(!compact.length || compact.at(-1)!==r) compact.push(r);
  }

  return {
    pathX,
    pathY,
    span:(maxX-minX)/palmWidth,
    turns:Math.max(0,compact.length-1),
    netX:(pts.at(-1).x-pts[0].x)/palmWidth
  };
}

function detectDynamicRaw(lm,w,st,handKey,raw){
  const now=performance.now();
  const tr=trackFor(handKey);
  const ps=Math.max(.025,D2(lm[5],lm[17]));
  const palmX=(lm[0].x+lm[5].x+lm[9].x+lm[13].x+lm[17].x)/5;
  const palmY=(lm[0].y+lm[5].y+lm[9].y+lm[13].y+lm[17].y)/5;

  const openGeom=(st.s.i+st.s.m+st.s.r+st.s.p)/4;
  const openScore=Math.max(openGeom, raw==="Open_Palm" ? .90 : 0, raw==="Victory" ? .52 : 0);

  tr.palm.push({x:palmX,y:palmY,s:ps,o:openScore,t:now});
  trim(tr.palm,now,1500);

  tr.indexAngles.push({a:st.ang.i1,t:now});
  trim(tr.indexAngles,now,1300);

  const metrics=motionMetrics(tr.palm);

  if(metrics){
    const openFrac=tr.palm.filter(p=>p.o>=tune.waveOpen).length/tr.palm.length;
    $("waveDiag").textContent=`span ${metrics.span.toFixed(1)}x • path ${metrics.pathX.toFixed(1)}x • turns ${metrics.turns}`;

    // Natural waving only needs one genuine reversal:
    // e.g. LEFT → RIGHT → LEFT.
    // We also cap tuned thresholds so a bad calibration cannot make waving impossible.
    const requiredSpan=Math.min(tune.waveSpan,.6);
    const requiredPath=Math.min(tune.wavePath,1.05);

    if(
      metrics.span>=requiredSpan &&
      metrics.pathX>=requiredPath &&
      metrics.turns>=1 &&
      metrics.pathX>metrics.pathY*.72 &&
      openFrac>=.2 &&
      now-tr.lastWave>1350
    ){
      tr.lastWave=now;
      return makeCue(
        "wave",
        "👋 WAVING",
        "Someone is waving to get your attention.",
        "Someone is waving to get your attention.",
        .96,
        100,
        7,
        true,
        "motion"
      );
    }

    if(
      metrics.turns<=1 &&
      Math.abs(metrics.netX)>1.05 &&
      metrics.pathX>1.45 &&
      metrics.pathX>metrics.pathY*1.25 &&
      openFrac>.45 &&
      now-tr.lastSweep>1700
    ){
      tr.lastSweep=now;
      const dir=metrics.netX<0 ? "right" : "left";
      return makeCue(
        `sweep-${dir}`,
        `🫱 MOTIONING ${dir.toUpperCase()}`,
        `An open-palm sweep is indicating ${dir}.`,
        `Someone is motioning ${dir}, as if indicating this way.`,
        .90,
        160,
        5,
        true,
        "motion"
      );
    }
  }

  const othersCurl=((1-st.s.m)+(1-st.s.r)+(1-st.s.p))/3;
  if(othersCurl>.58 && tr.indexAngles.length>=8){
    let seq=[];
    for(const p of tr.indexAngles){
      const state=p.a>148 ? 1 : p.a<108 ? -1 : 0;
      if(state && (!seq.length || seq.at(-1)!==state)) seq.push(state);
    }

    if(seq.length>=5 && now-tr.lastBeckon>1900){
      tr.lastBeckon=now;
      return makeCue(
        "beckon",
        "🫴 BECKONING",
        "Repeated index-finger curling suggests “come here.”",
        "Someone appears to be beckoning you to come closer.",
        .91,
        120,
        7,
        true,
        "motion"
      );
    }
  }

  return null;
}

/* ---------- static gestures ---------- */

function detectStatic(lm,w,st,raw,rawScore){
  const s=st.s;
  const raised=[s.i,s.m,s.r,s.p].filter(v=>v>.62).length;

  if(st.thumbIndex<.29 && s.m>.55 && s.r>.50 && s.p>.46){
    return makeCue(
      "ok","👌 OK / CONFIRMATION",
      "Thumb and index form an OK sign.",
      "Someone is signaling OK.",
      .92,340,5,true,"geometry"
    );
  }

  if(st.thumbIndex<.20){
    return makeCue(
      "pinch","🤏 PINCH",
      "Thumb and index are pinched together.",
      "",
      .86,450,1,false,"geometry"
    );
  }

  if(s.i<.42 && s.m<.42 && s.r<.42 && s.p>.60 && st.thumbSpread>.58){
    return makeCue(
      "call-me","🤙 CALL-ME GESTURE",
      "Thumb and pinky are extended.",
      "Someone is making a call-me gesture.",
      .88,430,4,true,"geometry"
    );
  }

  if(s.i>.64 && s.m<.42 && s.r<.42 && s.p>.58){
    return makeCue(
      "horns","🤘 HORNS SIGN",
      "Index and pinky are extended.",
      "",
      .86,480,1,false,"geometry"
    );
  }

  if(raw==="Thumb_Up" && rawScore>.43){
    return makeCue(
      "thumb-up","👍 THUMBS UP",
      "Positive confirmation gesture.",
      "Someone is giving a thumbs up.",
      rawScore,330,5,true,"model"
    );
  }

  if(raw==="Thumb_Down" && rawScore>.43){
    return makeCue(
      "thumb-down","👎 THUMBS DOWN",
      "Negative confirmation gesture.",
      "Someone is giving a thumbs down.",
      rawScore,330,5,true,"model"
    );
  }


  if(raw==="ILoveYou" && rawScore>.43){
    return makeCue(
      "ily","🤟 I-LOVE-YOU SIGN",
      "Recognized hand sign.",
      "An I love you hand sign is visible.",
      rawScore,460,4,true,"model"
    );
  }

  if(raw==="Closed_Fist" && rawScore>.44){
    return makeCue(
      "fist","✊ CLOSED FIST",
      "A closed-fist hand shape is visible.",
      "",
      rawScore,520,1,false,"model"
    );
  }

  if(raised>=4 || (raw==="Open_Palm" && rawScore>.42)){
    return makeCue(
      "open-palm","✋ OPEN PALM / STOP",
      "Open hand visible. ARGUS is also watching for a wave.",
      "An open hand attention gesture is visible.",
      Math.max(rawScore,.80),1050,2,true,"hybrid"
    );
  }

  if(s.i>.62 && s.m>.60 && s.r>.56 && s.p<.43){
    return makeCue(
      "three","3️⃣ THREE FINGERS",
      "Three raised fingers are visible.",
      "",
      .83,550,1,false,"geometry"
    );
  }

  return null;
}
/* ---------- motion cue latch ----------
 * A wave, sweep or beckon is recognised on a single frame, but the event
 * manager only announces cues that stay stable for a moment. Holding the
 * motion cue for ~1.3 s fixes the v1 bug where waves were detected but never
 * announced.
 */
function detectDynamic(lm,w,st,handKey,raw){
  const now=performance.now();
  const tr=trackFor(handKey);
  const fresh=detectDynamicRaw(lm,w,st,handKey,raw);
  if(fresh){
    tr.latch={cue:fresh,until:now+(fresh.key==="beckon"?1600:1300)};
    return fresh;
  }
  if(tr.latch && now<tr.latch.until) return tr.latch.cue;
  return null;
}

/* ---------- social context fusion ---------- */

const ICONS={
  wave:"👋","wave-you":"👋","wave-away":"👋",beckon:"🫴","beckon-you":"🫴",nod:"↕",shake:"↔",
  wobble:"∿","look-you":"👀",smile:"🙂",ok:"👌","call-me":"🤙","thumb-up":"👍","thumb-down":"👎",
  ily:"🤟","open-palm":"✋",victory:"✌",pinch:"🤏",horns:"🤘",fist:"✊",three:"3"
};
function iconFor(c){
  if(!c) return "·";
  if(c.key==="point-you") return "🫵";
  if(c.key.startsWith("point")) return "👉";
  if(c.key.startsWith("sweep")) return "🫱";
  return ICONS[c.key]||"•";
}
const TITLES={
  "wave-you":"Waving at you","wave-away":"Waving, not at you","wave":"Waving",
  beckon:"Beckoning","beckon-you":"Calling you over",nod:"Nodding · yes",shake:"Shaking head · no",
  wobble:"Head wobble · okay","look-you":"Looking at you",smile:"Smiling at you",
  ok:"OK sign","call-me":"Call-me sign","thumb-up":"Thumbs up","thumb-down":"Thumbs down",
  ily:"I-love-you sign","open-palm":"Open palm",victory:"Two fingers",pinch:"Pinch",horns:"Horns sign",
  fist:"Closed fist",three:"Three fingers"
};
function titleFor(c){
  if(!c) return "Nothing yet";
  if(c.key==="point-you") return "Pointing at you";
  if(c.key.startsWith("point-at-")) return `Pointing at the ${objectName(c.target.label)}`;
  if(c.key.startsWith("point-")) return `Pointing ${c.key.slice(6).replace("-"," ")}`;
  if(c.key.startsWith("sweep-")) return `Motioning ${c.key.slice(6)}`;
  return TITLES[c.key]||c.title.replace(/[^\x20-\x7E]/g,"").trim();
}

function panFromX(rawX){
  // the stage is mirrored, so screen-left is 1-rawX
  return clamp(((1-rawX)-.5)*2,-1,1);
}

// Pointing straight at the camera (= at the user). Seen from the front, the
// finger looks very short in 2D, so the normal pointing detector ignored it.
// Here: the index finger is straight in 3D, the other fingers are curled,
// the finger looks short compared with the palm, and its tip is closer to the
// camera than its knuckle.
function detectPointAtYou(lm,w,st,W,H){
  const otherCurl=((1-st.s.m)+(1-st.s.r)+(1-st.s.p))/3;
  if(st.s.i<.62 || otherCurl<.5 || st.s.m>.45) return null;
  const ar=H/W;
  const vx=lm[8].x-lm[5].x, vy=(lm[8].y-lm[5].y)*ar, vz=(lm[8].z||0)-(lm[5].z||0);
  const vxy=Math.hypot(vx,vy);
  const palm=Math.max(.008,Math.hypot(lm[5].x-lm[17].x,(lm[5].y-lm[17].y)*ar));
  const short=vxy/palm;                 // ~1.2+ when pointing sideways, small when aimed at the camera
  const toward=-vz/Math.max(vxy,.004);  // > 1 when the finger leans toward the camera
  $("pointDiag").textContent=`at-you check: length ${short.toFixed(2)} · depth ${toward.toFixed(2)}`;
  if(!(short<.8 && (toward>.9 || short<.42))) return null;
  const conf=clamp(.78+(.8-short)*.25+Math.min(toward,3)*.03,.78,.96);
  return makeCue("point-you","🫵 POINTING AT YOU","The finger is aimed straight at the camera, so at you.","",conf,340,9,true,"geometry");
}

function fingerIsCurling(handKey){
  const tr=tracks.get(handKey);
  if(!tr || tr.indexAngles.length<6) return false;
  let seq=[];
  for(const p of tr.indexAngles){
    const state=p.a>148 ? 1 : p.a<120 ? -1 : 0;
    if(state && (!seq.length || seq.at(-1)!==state)) seq.push(state);
  }
  return seq.length>=3;
}

function contextualize(c,lm,faces,detections,W,H){
  const owner=ownerFace(lm,faces,W,H);
  c.who=owner ? (owner.facing?"you":"away") : "unknown";
  c.face=owner;
  c.pan=panFromX(lm[0].x);
  c.smiling=!!(owner && owner.smile>.5);

  if(c.key==="wave" && owner){
    if(owner.facing){
      c={...c,key:"wave-you",title:"👋 WAVING AT YOU",detail:"They are facing you, so this is meant for you.",priority:9};
    }else{
      c={...c,key:"wave-away",title:"👋 WAVING (NOT AT YOU)",detail:"They are facing away, so they are probably signalling someone else.",priority:4};
    }
  }
  if(c.key==="beckon" && owner?.facing){
    c={...c,key:"beckon-you",title:"🫴 CALLING YOU OVER",detail:"They are facing you and beckoning you closer.",priority:9};
  }
  if(c.key==="point-you"){ c.who="you"; c.dir="you"; return c; }
  if(c.key.startsWith("point-") && detections?.length){
    const t=pointingTarget(lm,detections,W,H);
    if(t){
      const dir=c.key.slice(6);
      const name=objectName(t.label);
      c={...c,key:`point-at-${t.label}`,target:t,dir,
         title:`👉 POINTING AT THE ${name.toUpperCase()}`,
         detail:`Pointing ${dir.replace("-"," ")}, towards the ${name}.`,
         priority:8,conf:clamp(c.conf*.6+t.score*.4,.6,.97),stableMs:320};
    }
  }
  if(c.key.startsWith("point-") && !c.dir) c.dir=c.key.slice(6);
  return c;
}

const FACE_CUES={
  nod:{title:"NODDING",detail:"Up-and-down head movement: usually yes.",priority:8,stableMs:260},
  shake:{title:"SHAKING HEAD",detail:"Side-to-side head movement: usually no.",priority:8,stableMs:260},
  wobble:{title:"HEAD WOBBLE",detail:"Side-to-side head tilt: in India this usually means okay or I understand.",priority:7,stableMs:320},
  "look-you":{title:"LOOKING AT YOU",detail:"Someone has turned to face you.",priority:6,stableMs:160},
  smile:{title:"SMILING",detail:"The person facing you is smiling.",priority:3,stableMs:900}
};

let scene={hands:[],faces:[],detections:[],ray:null,target:null,W:1280,H:720};

// Assign each detected hand to a persistent track by position, not by the
// left/right label, which flips during fast motion and split the wave history.
let handSlots=[];
let nextHandSlot=1;
function handTrackKeys(landmarks){
  const now=performance.now();
  handSlots=handSlots.filter(h=>now-h.t<500);
  const used=new Set();
  return landmarks.map(lm=>{
    const x=(lm[0].x+lm[9].x)/2, y=(lm[0].y+lm[9].y)/2;
    let best=null,bestD=.28;
    for(const h of handSlots){
      if(used.has(h)) continue;
      const d=Math.hypot(h.x-x,h.y-y);
      if(d<bestD){bestD=d;best=h;}
    }
    if(!best){ best={id:nextHandSlot++,x,y,t:now}; handSlots.push(best); }
    used.add(best);
    best.x=x; best.y=y; best.t=now;
    return "hand"+best.id;
  });
}

function classify(result,faces,detections,W,H){
  const count=result?.landmarks?.length||0;
  $("handsDiag").textContent=count;
  scene={hands:result?.landmarks||[],faces,detections,ray:null,target:null,W,H,pointing:-1,pointYou:0};

  const candidates=[];
  const keys=count ? handTrackKeys(result.landmarks) : [];

  for(let i=0;i<count;i++){
    const lm=result.landmarks[i];
    const w=result.worldLandmarks?.[i]||lm;
    const handed=keys[i];
    const raw=result.gestures?.[i]?.[0]?.categoryName||"None";
    const rawScore=result.gestures?.[i]?.[0]?.score||0;
    const st=handState(w);

    $("rawDiag").textContent=`${raw} ${Math.round(rawScore*100)}%`;
    $("fingerDiag").textContent=`I${st.s.i.toFixed(1)} M${st.s.m.toFixed(1)} R${st.s.r.toFixed(1)} P${st.s.p.toFixed(1)}`;

    const handCands=[];
    const dyn=detectDynamic(lm,w,st,handed,raw); if(dyn) handCands.push(dyn);
    const victory=detectVictory(lm,w,st,raw,rawScore); if(victory) handCands.push(victory);
    // A finger that is repeatedly curling is beckoning, not pointing.
    const curling=fingerIsCurling(handed);
    const atYou=curling ? null : detectPointAtYou(lm,w,st,W,H); if(atYou) handCands.push(atYou);
    const pt=(curling||atYou) ? null : detectPoint(lm,w,st,raw); if(pt) handCands.push(pt);
    const stat=detectStatic(lm,w,st,raw,rawScore); if(stat) handCands.push(stat);

    for(const c of handCands){
      const cc=contextualize({...c},lm,faces,detections,W,H);
      cc.hand=i;
      candidates.push(cc);
      if(cc.key==="point-you"){
        scene.pointYou=i+1;
      }else if(cc.key.startsWith("point-")){
        scene.pointing=i;
        scene.ray=pointingRay(lm,W,H);
        if(cc.target) scene.target=cc.target;
      }
    }
  }

  if(!count){
    $("rawDiag").textContent="—"; $("fingerDiag").textContent="—";
    $("pointDiag").textContent="—"; $("waveDiag").textContent="—";
  }

  for(const fc of faceAnalyzer.cues(performance.now())){
    const meta=FACE_CUES[fc.type];
    const c=makeCue(fc.type,meta.title,meta.detail,"",clamp(.78+fc.strength*.3,.78,.96),meta.stableMs,meta.priority,true,"face");
    c.who=fc.face.facing||fc.type==="shake"?"you":"away";
    c.face=fc.face;
    c.pan=panFromX(fc.face.nx);
    c.smiling=fc.face.smile>.5;
    candidates.push(c);
  }

  if(!candidates.length) return null;
  candidates.sort((a,b)=>(b.priority-a.priority)||(b.conf-a.conf));
  return candidates[0];
}

/* ---------- voice ---------- */

let availableVoices=[];
function refreshVoices(){ if("speechSynthesis" in window) availableVoices=speechSynthesis.getVoices()||[]; }
if("speechSynthesis" in window){ refreshVoices(); speechSynthesis.addEventListener?.("voiceschanged",refreshVoices); }

function stopActiveSpeech(){ if("speechSynthesis" in window){ try{speechSynthesis.cancel();}catch{} } }

function preferredVoice(lang){
  refreshVoices();
  const exact=availableVoices.find(v=>v.lang?.toLowerCase()===lang.toLowerCase());
  if(exact) return exact;
  const base=lang.split("-")[0].toLowerCase();
  return availableVoices.find(v=>v.lang?.toLowerCase().startsWith(base))||null;
}

// Spoken guidance is limited to English and Hindi; other languages are shown as text.
function speak(text,lang,onEnd){
  if(!text || !voiceSupportedForLanguage(lang) || !("speechSynthesis" in window)){ onEnd?.(); return; }
  stopActiveSpeech();
  try{
    const u=new SpeechSynthesisUtterance(text);
    u.lang=lang;
    const v=preferredVoice(lang); if(v) u.voice=v;
    u.rate=1.02;
    u.onend=()=>onEnd?.(); u.onerror=()=>onEnd?.();
    speechSynthesis.speak(u);
  }catch{ onEnd?.(); }
}

/* ---------- interface ---------- */

function sentenceFor(c){ return localizedSpeech(c,selectedLanguage)||c.detail; }

function whereText(c){
  if(c.key==="point-you") return "At you";
  if(c.target) return `At the ${objectName(c.target.label)}`;
  if(c.dir) return c.dir.replace("-"," ");
  if(c.key.startsWith("sweep-")) return c.key.slice(6);
  const p=c.pan??0;
  return p<-.33?"Your left":p>.33?"Your right":"Ahead";
}

function toneFor(c){
  if(!c) return "idle";
  if(c.who==="you"||c.key==="look-you"||["nod","shake","wobble","smile"].includes(c.key)) return "you";
  return "info";
}

let lastUiKey="";
function showCue(c){
  const cap=$("caption"), now=$("nowCard");
  if(!c){
    cap.dataset.tone="idle"; now.dataset.tone="idle";
    $("capMain").textContent=running||demoRunning?"Watching for a clear social cue":"Waiting for a clear social cue";
    $("capSub").textContent="";
    $("nowIcon").textContent="·";
    $("currentCue").textContent=running||demoRunning?"Scanning":"Nothing yet";
    $("currentDetail").textContent=running||demoRunning?"No clear, user-relevant cue right now.":"Start the camera or watch the demo.";
    $("whoVal").textContent="—"; $("fWho").dataset.v="none";
    $("whereVal").textContent="—"; $("moodVal").textContent="—";
    $("confidence").textContent="0%"; $("confidenceBar").style.width="0%";
    setStage(running||demoRunning?"Scanning":"Waiting","");
    lastUiKey="";
    return;
  }
  const tone=toneFor(c);
  const pct=Math.round(c.conf*100);
  cap.dataset.tone=tone; now.dataset.tone=tone;
  const main=sentenceFor(c);
  $("capMain").textContent=main;
  const en=localizedSpeech(c,"en-IN")||c.detail;
  $("capSub").textContent=selectedLanguage!=="en-IN" ? en : (c.detail!==main ? c.detail : "");
  $("nowIcon").textContent=iconFor(c);
  $("currentCue").textContent=titleFor(c);
  $("currentDetail").textContent=c.detail;
  const who=c.who||"unknown";
  $("fWho").dataset.v=who;
  $("whoVal").textContent=who==="you"?"Yes":who==="away"?"No":"Not sure";
  $("fWho").title=who==="you"?"The person is facing you":who==="away"?"The person is facing away":"No face visible for this hand";
  $("whereVal").textContent=whereText(c);
  $("moodVal").textContent=c.smiling?"Smiling":c.face?"Neutral":"—";
  $("confidence").textContent=`${pct}%`;
  $("confidenceBar").style.width=`${pct}%`;
  if(c.key!==lastUiKey){
    cap.classList.remove("flash"); void cap.offsetWidth; cap.classList.add("flash");
    lastUiKey=c.key;
  }
}

function setStage(text,s){
  const el=$("sideStage");
  el.textContent=text;
  el.dataset.s=s||"";
}

function addEvent(c){
  const log=$("eventLog");
  log.querySelector(".empty")?.remove();
  const li=document.createElement("li");
  li.className="ev"+(toneFor(c)==="you"?" you":"");
  const time=new Date().toLocaleTimeString([],{hour:"2-digit",minute:"2-digit",second:"2-digit"});
  const ic=document.createElement("span"); ic.className="ic"; ic.textContent=iconFor(c);
  const body=document.createElement("div");
  const b=document.createElement("b"); b.textContent=titleFor(c);
  const p=document.createElement("p"); p.textContent=sentenceFor(c);
  body.append(b,p);
  const t=document.createElement("time"); t.textContent=time;
  li.append(ic,body,t);
  log.prepend(li);
  while(log.children.length>30) log.lastChild.remove();
}

function announce(text){
  const live=$("live");
  live.textContent="";
  setTimeout(()=>{live.textContent=text;},40);
}

function setVoiceState(t){ $("voiceState").textContent=t; }

/* ---------- event manager: only stable, meaningful cues reach the user ---------- */

class EventManager{
  constructor(){
    this.candidate=null; this.candidateSince=0; this.active=null; this.lastSeen=0;
    this.speaking=false; this.pending=null; this.lastSpeechEnd=0; this.minGap=120; this.flushTimer=null;
    this.activeSeen=0; this.shown=false; this.sticky=false;
  }
  observe(c){
    const now=performance.now();
    if(!c){
      if(now-this.lastSeen>260){
        this.candidate=null; this.candidateSince=0;
        if(!this.active) setStage(running||demoRunning?"Scanning":"Waiting","");
      }
      // Forget the active cue after a short gap so the same gesture can be announced again later.
      if(this.active && now-this.activeSeen>850){ this.active=null; setStage(running||demoRunning?"Scanning":"Waiting",""); }
      // Keep the last message on screen long enough to read (until the next one in the demo).
      if(this.shown && !this.sticky && now-this.activeSeen>2600){ this.shown=false; showCue(null); }
      if(!this.speaking) setVoiceState(voiceOn?"Quiet":"Muted");
      return;
    }
    this.lastSeen=now;
    if(!this.candidate || this.candidate.key!==c.key){
      this.candidate=c; this.candidateSince=now;
      if(!this.active || this.active.key!==c.key) setStage("Verifying","verifying");
    }else{
      this.candidate=c;
    }
    if(now-this.candidateSince<c.stableMs) return;

    if(this.active && this.active.key===c.key){
      this.activeSeen=now;
      this.active=c;
      showCue(c);
      return;
    }
    // A new, stable cue: show it, log it, cue sound, speak it.
    this.active=c; this.activeSeen=now; this.shown=true;
    setStage("Stable","stable");
    showCue(c);
    addEvent(c);
    lastSpoken=c;
    if(c.social) feedback.cue(cueFamily(c.key),c.pan||0);
    const text=localizedSpeech(c,selectedLanguage);
    if(voiceOn && voiceSupportedForLanguage(selectedLanguage) && text){
      this.queue(c);
    }else if(text){
      // No voice for this language (or voice muted): screen readers still get the message.
      announce(text);
      setVoiceState(voiceOn?"Text only":"Muted");
    }
  }
  queue(c){
    if(this.speaking){
      if(!this.pending || c.priority>=this.pending.priority) this.pending=c;
      setVoiceState("Next cue queued");
      return;
    }
    this.pending=c; this.flush();
  }
  flush(){
    if(!voiceOn || this.speaking || !this.pending) return;
    const delay=Math.max(0,this.minGap-(performance.now()-this.lastSpeechEnd));
    if(delay>0){
      clearTimeout(this.flushTimer);
      this.flushTimer=setTimeout(()=>{this.flushTimer=null;this.flush();},delay);
      return;
    }
    const c=this.pending; this.pending=null; this.speaking=true;
    setVoiceState("Speaking");
    // A short gap lets the directional sound cue play first.
    setTimeout(()=>speak(localizedSpeech(c,selectedLanguage),selectedLanguage,()=>this.finish()),170);
  }
  finish(){
    this.speaking=false; this.lastSpeechEnd=performance.now();
    setVoiceState(this.pending?"Next cue queued":"Quiet");
    if(this.pending) this.flush();
  }
  cancel(){
    this.pending=null; this.speaking=false; clearTimeout(this.flushTimer); this.flushTimer=null;
    stopActiveSpeech(); setVoiceState(voiceOn?"Quiet":"Muted");
  }
  reset(){ this.cancel(); this.active=null; this.candidate=null; this.shown=false; this.activeSeen=0; }
}
const manager=new EventManager();

/* ---------- drawing ---------- */

const HAND_LINKS=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const COL={accent:"#5eead4",you:"#ffb547",away:"#7d8a99",text:"#edf2f7",obj:"rgba(237,242,247,.55)"};

function roundRect(x,y,w,h,r){
  ctx.beginPath();
  ctx.moveTo(x+r,y); ctx.arcTo(x+w,y,x+w,y+h,r); ctx.arcTo(x+w,y+h,x,y+h,r);
  ctx.arcTo(x,y+h,x,y,r); ctx.arcTo(x,y,x+w,y,r); ctx.closePath();
}
function pill(text,x,y,bg,fg,size){
  ctx.font=`600 ${size}px Inter, system-ui, sans-serif`;
  const w=ctx.measureText(text).width+size*1.2, h=size*1.75;
  roundRect(x-w/2,y-h,w,h,h/2); ctx.fillStyle=bg; ctx.fill();
  ctx.fillStyle=fg; ctx.textAlign="center"; ctx.textBaseline="middle";
  ctx.fillText(text,x,y-h/2+1);
}
function corners(x,y,w,h,len,color,lw){
  ctx.strokeStyle=color; ctx.lineWidth=lw; ctx.beginPath();
  for(const [cx,cy,dx,dy] of [[x,y,1,1],[x+w,y,-1,1],[x,y+h,1,-1],[x+w,y+h,-1,-1]]){
    ctx.moveTo(cx+dx*len,cy); ctx.lineTo(cx,cy); ctx.lineTo(cx,cy+dy*len);
  }
  ctx.stroke();
}

// Everything is drawn in raw image coordinates, mirrored horizontally so it
// lines up with the mirrored video.
function drawScene(active,isDemo){
  const {W,H}=scene;
  if(canvas.width!==W) canvas.width=W;
  if(canvas.height!==H) canvas.height=H;
  ctx.clearRect(0,0,W,H);
  const u=W/1280;
  const mx=x=>W-x;              // mirror a pixel x
  const MX=p=>W-p.x*W, MY=p=>p.y*H;

  if(isDemo) drawSilhouette(u);

  // objects
  for(const d of scene.detections||[]){
    const cat=d.categories?.[0]; const b=d.boundingBox;
    if(!cat||!b||cat.categoryName==="person") continue;
    const hit=scene.target && scene.target.box===b;
    const x=mx(b.originX+b.width);
    if(isDemo){ ctx.fillStyle="rgba(237,242,247,.035)"; roundRect(x,b.originY,b.width,b.height,10*u); ctx.fill(); }
    corners(x,b.originY,b.width,b.height,16*u,hit?COL.you:COL.obj,(hit?3:1.6)*u);
    pill(`${objectName(cat.categoryName)} ${Math.round(cat.score*100)}%`,x+b.width/2,b.originY-6*u,
         hit?"rgba(255,181,71,.92)":"rgba(6,9,13,.75)",hit?"#2a1700":COL.text,13*u);
  }

  // faces
  for(const f of scene.faces||[]){
    const x=mx(f.box.x+f.box.w), y=f.box.y, w=f.box.w, h=f.box.h;
    const col=f.facing?COL.you:COL.away;
    ctx.save();
    if(!f.facing) ctx.setLineDash([8*u,7*u]);
    ctx.lineWidth=2.4*u; ctx.strokeStyle=col;
    roundRect(x-8*u,y-8*u,w+16*u,h+16*u,22*u); ctx.stroke();
    ctx.restore();
    const label=(f.facing?"Facing you":"Looking away")+(f.smile>.5?" · smiling":"");
    pill(label,x+w/2,y-14*u,f.facing?"rgba(255,181,71,.92)":"rgba(6,9,13,.78)",f.facing?"#2a1700":COL.text,13*u);
  }

  // pointing ray (glow = a wide faint stroke under a thin bright one; canvas
  // shadowBlur was too slow for every frame)
  if(scene.ray && !scene.pointYou){
    const {tip,dir}=scene.ray;
    const end=scene.target?scene.target.hit:{x:tip.x+dir.x*W*.32,y:tip.y+dir.y*W*.32};
    const a={x:mx(tip.x),y:tip.y}, b={x:mx(end.x),y:end.y};
    const g=ctx.createLinearGradient(a.x,a.y,b.x,b.y);
    g.addColorStop(0,"rgba(255,181,71,.95)"); g.addColorStop(1,scene.target?"rgba(255,181,71,.95)":"rgba(255,181,71,0)");
    ctx.save();
    ctx.lineCap="round";
    ctx.strokeStyle="rgba(255,181,71,.16)"; ctx.lineWidth=11*u;
    ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
    ctx.strokeStyle=g; ctx.lineWidth=3*u; ctx.setLineDash([12*u,8*u]);
    ctx.lineDashOffset=-(performance.now()/30)%40;
    ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
    ctx.restore();
    if(scene.target){
      ctx.fillStyle=COL.you; ctx.beginPath(); ctx.arc(b.x,b.y,6*u,0,Math.PI*2); ctx.fill();
      ctx.strokeStyle="rgba(255,181,71,.45)"; ctx.lineWidth=2*u;
      ctx.beginPath(); ctx.arc(b.x,b.y,(12+4*Math.sin(performance.now()/180))*u,0,Math.PI*2); ctx.stroke();
    }
  }

  // hands
  scene.hands.forEach((lm,i)=>{
    const isActive=active && active.hand===i;
    const color=isActive && toneFor(active)==="you"?COL.you:COL.accent;
    ctx.save();
    ctx.lineCap="round"; ctx.lineJoin="round";
    ctx.beginPath();
    for(const [a,b] of HAND_LINKS){ ctx.moveTo(MX(lm[a]),MY(lm[a])); ctx.lineTo(MX(lm[b]),MY(lm[b])); }
    ctx.strokeStyle=color==COL.you?"rgba(255,181,71,.22)":"rgba(94,234,212,.22)"; ctx.lineWidth=10*u; ctx.stroke();
    ctx.strokeStyle=color; ctx.lineWidth=3.2*u; ctx.stroke();
    ctx.restore();
    ctx.fillStyle=COL.text;
    for(const p of lm){ ctx.beginPath(); ctx.arc(MX(p),MY(p),3.2*u,0,Math.PI*2); ctx.fill(); }
    if(scene.pointing===i){
      ctx.fillStyle=COL.you; ctx.beginPath(); ctx.arc(MX(lm[8]),MY(lm[8]),6*u,0,Math.PI*2); ctx.fill();
    }
    if(scene.pointYou===i+1){
      // finger aimed at the camera: pulsing target rings on the fingertip
      const x=MX(lm[8]), y=MY(lm[8]), k=(performance.now()%900)/900;
      ctx.strokeStyle=`rgba(255,181,71,${.9*(1-k)})`; ctx.lineWidth=2.5*u;
      ctx.beginPath(); ctx.arc(x,y,(10+34*k)*u,0,Math.PI*2); ctx.stroke();
      ctx.fillStyle=COL.you; ctx.beginPath(); ctx.arc(x,y,7*u,0,Math.PI*2); ctx.fill();
    }
  });
}

// Demo only: a simple figure with a visible face, so the viewer can see the
// simulated person turn, nod, tilt and smile.
function drawSilhouette(u){
  const f=scene.faces?.[0];
  if(!f) return;
  const W=scene.W, H=scene.H;
  const cx=W-f.cx, cy=f.cy, r=f.w/2;
  const skin="#2a3a4c", body="#1a2532";
  ctx.save();

  // torso
  const g=ctx.createLinearGradient(0,cy,0,H);
  g.addColorStop(0,body); g.addColorStop(1,"#0f161e");
  ctx.fillStyle=g;
  ctx.beginPath();
  ctx.moveTo(cx-r*3.1,H);
  ctx.bezierCurveTo(cx-r*3.1,cy+r*2.6,cx-r*1.9,cy+r*1.9,cx-r*.6,cy+r*1.7);
  ctx.lineTo(cx+r*.6,cy+r*1.7);
  ctx.bezierCurveTo(cx+r*1.9,cy+r*1.9,cx+r*3.1,cy+r*2.6,cx+r*3.1,H);
  ctx.closePath(); ctx.fill();
  // neck
  ctx.fillStyle=skin; ctx.fillRect(cx-r*.32,cy+r*.9,r*.64,r*.9);

  // arm: shoulder -> elbow -> wrist
  const lm=scene.hands?.[0];
  if(lm){
    const wx=W-lm[0].x*W, wy=lm[0].y*H;
    const side=wx<cx?-1:1;
    const sx=cx+side*r*2.15, sy=cy+r*2.35;
    const ex=(sx+wx)/2+side*r*.9, ey=Math.max(sy,wy)+r*.6;
    ctx.strokeStyle=body; ctx.lineCap="round"; ctx.lineJoin="round"; ctx.lineWidth=r*.62;
    ctx.beginPath(); ctx.moveTo(sx,sy); ctx.lineTo(ex,ey); ctx.lineTo(wx,wy); ctx.stroke();
  }

  // head
  ctx.translate(cx,cy); ctx.rotate(-f.roll*Math.PI/180);
  ctx.fillStyle=skin;
  ctx.beginPath(); ctx.ellipse(0,0,r*.98,r*1.24,0,0,Math.PI*2); ctx.fill();
  ctx.setTransform(1,0,0,1,0,0);

  // face features from the simulated landmarks (mirrored like the video)
  const L=scene.simFace;
  if(L){
    const P=i=>({x:W-L[i].x*W,y:L[i].y*H});
    const eL=P(33), eR=P(263), nose=P(1), chin=P(152);
    const turned=Math.min(1,Math.abs(f.yaw)/.45);
    ctx.fillStyle="#cfe3f2";
    for(const e of [eL,eR]){ ctx.beginPath(); ctx.ellipse(e.x,e.y,r*.11,r*.07*(1-.35*turned),0,0,Math.PI*2); ctx.fill(); }
    const em={x:(eL.x+eR.x)/2,y:(eL.y+eR.y)/2};
    ctx.strokeStyle="rgba(207,227,242,.55)"; ctx.lineWidth=2.2*u; ctx.lineCap="round";
    ctx.beginPath(); ctx.moveTo(em.x,em.y+r*.08); ctx.lineTo(nose.x,nose.y); ctx.stroke();
    // mouth: curves up with the smile
    const m={x:nose.x+(chin.x-nose.x)*.5,y:nose.y+(chin.y-nose.y)*.5};
    const sm=scene.simSmile||0, wM=r*(.30+.12*sm);
    ctx.strokeStyle="#cfe3f2"; ctx.lineWidth=2.6*u;
    ctx.beginPath(); ctx.moveTo(m.x-wM,m.y-r*.06*sm);
    ctx.quadraticCurveTo(m.x,m.y+r*(.04+.26*sm),m.x+wM,m.y-r*.06*sm); ctx.stroke();
  }
  ctx.restore();
}

/* ---------- "around you" radar ---------- */

const R0={x:160,y:164};
const FOV=70;
const radar=$("radar");
radar.innerHTML=`
  <path class="fov" d="M${R0.x} ${R0.y} L ${R0.x-150*Math.sin(FOV/2*Math.PI/180)} ${R0.y-150*Math.cos(FOV/2*Math.PI/180)} A 150 150 0 0 1 ${R0.x+150*Math.sin(FOV/2*Math.PI/180)} ${R0.y-150*Math.cos(FOV/2*Math.PI/180)} Z"/>
  <path class="arc" d="M${R0.x-75*Math.sin(FOV/2*Math.PI/180)} ${R0.y-75*Math.cos(FOV/2*Math.PI/180)} A 75 75 0 0 1 ${R0.x+75*Math.sin(FOV/2*Math.PI/180)} ${R0.y-75*Math.cos(FOV/2*Math.PI/180)}"/>
  <text class="lbl" x="${R0.x-138}" y="${R0.y-4}">left</text>
  <text class="lbl" x="${R0.x+118}" y="${R0.y-4}">right</text>
  <g id="radarDyn"></g>
  <circle class="me-ring" cx="${R0.x}" cy="${R0.y}" r="11"/>
  <circle class="me" cx="${R0.x}" cy="${R0.y}" r="5"/>
  <text class="lbl" x="${R0.x+14}" y="${R0.y+2}">you</text>`;
let lastRadar=0;
function polar(rawX,r){
  const th=((1-rawX)-.5)*FOV*Math.PI/180;
  return {x:R0.x+r*Math.sin(th),y:R0.y-r*Math.cos(th)};
}
function updateRadar(force){
  const now=performance.now();
  if(!force && now-lastRadar<200) return;
  lastRadar=now;
  const {W,H}=scene;
  let svg="";
  const objPos=new Map();
  for(const d of scene.detections||[]){
    const cat=d.categories?.[0], b=d.boundingBox;
    if(!cat||!b||cat.categoryName==="person") continue;
    // lower in the frame = closer to the camera
    const r=clamp(58+(1-(b.originY+b.height)/H)*230,58,146);
    const p=polar((b.originX+b.width/2)/W,r);
    objPos.set(b,p);
    const hit=scene.target && scene.target.box===b;
    svg+=`<rect class="obj${hit?" hit":""}" x="${p.x-6}" y="${p.y-6}" width="12" height="12" rx="3"/>`;
    const left=p.x<R0.x;
    svg+=`<text class="lbl" x="${left?p.x-10:p.x+10}" y="${p.y+4}" text-anchor="${left?"end":"start"}">${objectName(cat.categoryName)}</text>`;
  }
  for(const f of scene.faces||[]){
    const dist=clamp(.16/Math.max(.02,f.w/W),.4,3.5);
    const r=clamp(28+dist*48,44,140);
    const p=polar(f.nx,r);
    if(f.facing){
      svg+=`<line class="gaze" x1="${p.x}" y1="${p.y}" x2="${R0.x}" y2="${R0.y-12}"/>`;
      svg+=`<circle class="p-halo" cx="${p.x}" cy="${p.y}" r="13"/>`;
    }
    svg+=`<circle class="${f.facing?"p-you":"p-away"}" cx="${p.x}" cy="${p.y}" r="7"/>`;
    if(scene.target && objPos.has(scene.target.box)){
      const q=objPos.get(scene.target.box);
      svg+=`<line class="ray" x1="${p.x}" y1="${p.y}" x2="${q.x}" y2="${q.y}"/>`;
    }
    svg+=`<text class="lbl" x="${p.x}" y="${p.y+22}" text-anchor="middle">${f.facing?"facing you":"looking away"} · ~${dist.toFixed(1)} m</text>`;
  }
  $("radarDyn").innerHTML=svg;
}

/* ---------- MediaPipe models ---------- */

async function createTask(Cls,vision,base,opts){
  try{
    return {task:await Cls.createFromOptions(vision,{baseOptions:{...base,delegate:"GPU"},...opts}),gpu:true};
  }catch(e){
    console.warn("GPU unavailable, using CPU for",Cls?.name,e);
    return {task:await Cls.createFromOptions(vision,{baseOptions:{...base,delegate:"CPU"},...opts}),gpu:false};
  }
}

async function loadModels(){
  let mp;
  try{
    mp=await import(TASKS_URL);
  }catch(e){
    console.error(e);
    for(const id of ["mHands","mFaces","mObjects"]) setChip(id,"off","Could not load MediaPipe (offline?)");
    $("emptyNote").textContent="The perception models could not be downloaded (no internet?). The camera needs them once; the demo works offline.";
    $("emptyNote").hidden=false;
    setBoot(96,"Offline: demo mode available");
    bootModelDone=true; finishBoot();
    return;
  }
  const vision=await mp.FilesetResolver.forVisionTasks(WASM_URL);
  setBoot(60,"Loading hand model");

  try{
    const r=await createTask(mp.GestureRecognizer,vision,{modelAssetPath:MODEL.gesture},{
      runningMode:"VIDEO",numHands:2,minHandDetectionConfidence:.40,minHandPresenceConfidence:.40,
      minTrackingConfidence:.43,cannedGesturesClassifierOptions:{scoreThreshold:.34}
    });
    model=r.task;
    setChip("mHands",r.gpu?"ready":"cpu",r.gpu?"Hand model on GPU":"Hand model on CPU");
    $("start").disabled=false;
    document.querySelector('[data-action="start"]').disabled=false;
  }catch(e){
    console.error(e);
    setChip("mHands","off","Hand model failed to load");
  }
  setBoot(85,"Loading face and object models");
  bootModelDone=true; finishBoot();

  // Faces and objects are optional extras: ARGUS keeps working without them.
  createTask(mp.FaceLandmarker,vision,{modelAssetPath:MODEL.face},{
    runningMode:"VIDEO",numFaces:3,outputFaceBlendshapes:true,
    minFaceDetectionConfidence:.5,minFacePresenceConfidence:.5,minTrackingConfidence:.5
  }).then(r=>{faceModel=r.task;setChip("mFaces",r.gpu?"ready":"cpu");})
    .catch(e=>{console.warn(e);setChip("mFaces","off","Face model unavailable");});

  createTask(mp.ObjectDetector,vision,{modelAssetPath:MODEL.object},{
    runningMode:"VIDEO",scoreThreshold:.38,maxResults:8
  }).then(r=>{objectModel=r.task;setChip("mObjects",r.gpu?"ready":"cpu");})
    .catch(e=>{console.warn(e);setChip("mObjects","off","Object model unavailable");});
}

/* ---------- camera ---------- */

async function enumerateCameras(){
  try{
    const cams=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==="videoinput");
    const sel=$("camera"), prev=sel.value;
    sel.innerHTML='<option value="">Default camera</option>';
    cams.forEach((d,i)=>{const o=document.createElement("option");o.value=d.deviceId;o.textContent=d.label||`Camera ${i+1}`;sel.appendChild(o);});
    if([...sel.options].some(o=>o.value===prev)) sel.value=prev;
  }catch{}
}

function setMode(mode){
  document.body.classList.toggle("is-live",mode==="live");
  document.body.classList.toggle("is-demo",mode==="demo");
  const b=$("modeBadge"); b.dataset.mode=mode==="live"?"live":mode==="demo"?"demo":"idle";
  $("modeText").textContent=mode==="live"?"Live":mode==="demo"?"Demo":"Standby";
  $("simBadge").hidden=mode!=="demo";
  $("demo").setAttribute("aria-pressed",mode==="demo"?"true":"false");
  $("demo").querySelector("span").textContent=mode==="demo"?"Stop demo":"Demo";
  $("stop").disabled=mode!=="live";
  $("start").querySelector("span").textContent=mode==="live"?"Restart camera":"Start camera";
}

function stopCamera(){
  running=false;
  if(stream){ stream.getTracks().forEach(t=>t.stop()); stream=null; }
  video.srcObject=null;
}

function stopAll(){
  stopCamera();
  demoRunning=false;
  $("demoCard").hidden=true;
  $("demoEnd").hidden=true;
  manager.reset();
  manager.sticky=false;
  scene={hands:[],faces:[],detections:[],ray:null,target:null,W:canvas.width||1280,H:canvas.height||720};
  ctx.clearRect(0,0,canvas.width,canvas.height);
  updateRadar(true);
  setMode("idle");
  showCue(null);
}

async function startCamera(){
  if(!model) return;
  feedback.unlock();
  demoRunning=false;
  stopCamera();
  try{
    const id=$("camera").value;
    stream=await navigator.mediaDevices.getUserMedia({audio:false,video:id
      ?{deviceId:{exact:id},width:{ideal:960},height:{ideal:540},frameRate:{ideal:30}}
      :{facingMode:"user",width:{ideal:960},height:{ideal:540},frameRate:{ideal:30}}});
    video.srcObject=stream;
    await video.play();
    running=true;
    faceAnalyzer=new FaceAnalyzer();
    manager.reset();
    manager.sticky=false;
    $("demoCard").hidden=true;
    $("demoEnd").hidden=true;
    setMode("live");
    await enumerateCameras();
    if(!speechPrimed){
      speechPrimed=true;
      if(voiceOn) speak(LANGUAGE_META[selectedLanguage]?.ready||"ARGUS ready.",selectedLanguage);
    }
    requestAnimationFrame(liveLoop);
  }catch(e){
    console.error(e);
    setMode("idle");
    $("capMain").textContent="Camera unavailable. Allow camera access or choose another camera.";
    $("caption").dataset.tone="info";
  }
}

function tickFps(){
  frameCounter++;
  const now=performance.now();
  if(now-lastFpsTime>1000){ $("fps").textContent=`${frameCounter} fps`; frameCounter=0; lastFpsTime=now; }
}

function liveLoop(){
  if(!running) return;
  if(video.readyState>=2 && video.currentTime!==lastVideoTime){
    lastVideoTime=video.currentTime;
    const W=video.videoWidth||960, H=video.videoHeight||540;
    const ts=performance.now();
    frameNo++;
    try{
      // Hands run on every frame. At most ONE extra model runs per frame, so a
      // frame never waits for three models in a row (the cause of the lag).
      const hands=model.recognizeForVideo(video,ts);
      lastHandCount=hands.landmarks?.length||0;
      const slow=frameCostAvg>34;                 // the laptop is struggling: run extras less often
      const faceEvery=slow?5:3;
      const objectGap=lastHandCount ? (slow?1400:800) : 2500;  // objects only matter when a hand is visible
      if(objectModel && ts-lastObjectRun>objectGap && frameNo%faceEvery!==0){
        lastObjectRun=ts;
        lastDetections=objectModel.detectForVideo(video,ts)?.detections||[];
        lastDetectionsAt=ts;
      }else if(faceModel && frameNo%faceEvery===0){
        lastFaceRun=ts;
        faceAnalyzer.update(faceModel.detectForVideo(video,ts),W,H,ts);
      }
      if(ts-lastDetectionsAt>3500) lastDetections=[];
      frameCostAvg=frameCostAvg*.9+(performance.now()-ts)*.1;
      updateDiag(faceAnalyzer.faces,lastDetections);
      if(tuneMode){
        updateTune(hands);
        scene={hands:hands.landmarks||[],faces:faceAnalyzer.faces,detections:lastDetections,ray:null,target:null,W,H};
      }else{
        manager.observe(classify(hands,faceAnalyzer.faces,lastDetections,W,H));
      }
      drawScene(manager.candidate,false);
      updateRadar();
    }catch(e){ console.error(e); }
  }
  tickFps();
  requestAnimationFrame(liveLoop);
}

/* ---------- guided demo (simulated person) ---------- */

const demo={step:0,stepStart:0,paused:false,pausedAt:0,ended:false};

function buildDemoDots(){
  $("demoDots").innerHTML=DEMO_STEPS.map(()=>"<i></i>").join("");
}
function showDemoStep(){
  const st=DEMO_STEPS[demo.step];
  $("demoStep").textContent=`Step ${demo.step+1} of ${DEMO_STEPS.length}`;
  $("demoTitle").textContent=st.title;
  $("demoExplain").textContent=st.explain;
  [...$("demoDots").children].forEach((d,i)=>{d.className=i<demo.step?"done":i===demo.step?"now":"";});
}
function goDemoStep(i){
  demo.step=Math.max(0,Math.min(DEMO_STEPS.length-1,i));
  demo.stepStart=performance.now();
  if(demo.paused) demo.pausedAt=demo.stepStart;
  manager.reset();
  manager.sticky=true;
  showCue(null);
  showDemoStep();
}
function setDemoPaused(p){
  const now=performance.now();
  if(p && !demo.paused){ demo.pausedAt=now; }
  if(!p && demo.paused){ demo.stepStart+=now-demo.pausedAt; }
  demo.paused=p;
  $("demoPauseIcon").setAttribute("d",p?"M8 5v14l11-7z":"M7 5h4v14H7zM13 5h4v14h-4z");
  $("demoPause").setAttribute("aria-label",p?"Play":"Pause");
}

function startDemo(){
  feedback.unlock();
  stopCamera();
  faceAnalyzer=new FaceAnalyzer();
  // Let the simulated person "already be there", so the demo does not open
  // with a "someone is looking at you" announcement.
  const now=performance.now();
  for(let k=0;k<80;k++){
    const f=simulateStep(0,0);
    faceAnalyzer.update(f.faces,f.W,f.H,now-3000+k*33);
    faceAnalyzer.cues(now-3000+k*33);
  }
  manager.reset();
  manager.sticky=true;
  demoRunning=true;
  demo.ended=false;
  $("demoEnd").hidden=true;
  $("demoCard").hidden=false;
  buildDemoDots();
  setDemoPaused(false);
  goDemoStep(0);
  setMode("demo");
  requestAnimationFrame(demoLoop);
}

function endDemo(){
  demo.ended=true;
  $("demoCard").hidden=true;
  $("demoEnd").hidden=false;
}

function demoLoop(){
  if(!demoRunning) return;
  const now=performance.now();
  if(!demo.paused && !demo.ended){
    let st=DEMO_STEPS[demo.step];
    let t=(now-demo.stepStart)/1000;
    if(t>=st.duration){
      if(demo.step<DEMO_STEPS.length-1) goDemoStep(demo.step+1);
      else endDemo();
      // continue with the new step's own clock (using the old one for a frame
      // made the head jump, which looked like a head shake)
      st=DEMO_STEPS[demo.step];
      t=(now-demo.stepStart)/1000;
    }
    $("demoBar").style.width=`${Math.min(100,t/st.duration*100)}%`;
    const f=simulateStep(demo.step,Math.min(t,st.duration-.001));
    faceAnalyzer.update(f.faces,f.W,f.H,now);
    updateDiag(faceAnalyzer.faces,f.objects.detections);
    manager.observe(classify(f.hands,faceAnalyzer.faces,f.objects.detections,f.W,f.H));
    scene.simFace=f.faces.faceLandmarks[0]||null;
    scene.simSmile=f.face?.smile||0;
    drawScene(manager.candidate,true);
    updateRadar();
  }
  tickFps();
  requestAnimationFrame(demoLoop);
}

function updateDiag(faces,dets){
  $("facesDiag").textContent=faces.length;
  $("objectsDiag").textContent=(dets||[]).filter(d=>d.categories?.[0]?.categoryName!=="person").length;
  const f=faces[0];
  $("tuneDiag").title=`model time ${frameCostAvg.toFixed(0)} ms/frame`;
  $("headDiag").textContent=f?`yaw ${f.yaw.toFixed(2)} · pitch ${f.pitch.toFixed(2)} · roll ${f.roll.toFixed(0)}°`:"—";
}

/* ---------- controls ---------- */

$("start").addEventListener("click",startCamera);
$("stop").addEventListener("click",stopAll);
$("demo").addEventListener("click",()=>demoRunning?stopAll():startDemo());
document.querySelector('[data-action="start"]').addEventListener("click",startCamera);
document.querySelector('[data-action="start"]').disabled=true;
document.querySelector('[data-action="demo"]').addEventListener("click",startDemo);
$("camera").addEventListener("change",()=>{ if(running) startCamera(); });
$("demoPrev").addEventListener("click",()=>goDemoStep(demo.step-1));
$("demoNext").addEventListener("click",()=>demo.step<DEMO_STEPS.length-1?goDemoStep(demo.step+1):endDemo());
$("demoPause").addEventListener("click",()=>setDemoPaused(!demo.paused));
$("demoExit").addEventListener("click",stopAll);
$("demoReplay").addEventListener("click",startDemo);
$("demoCamera").addEventListener("click",()=>{ stopAll(); startCamera(); });
$("clearLog").addEventListener("click",()=>{ $("eventLog").innerHTML='<li class="empty">No events yet. Stable cues appear here.</li>'; });

$("language").addEventListener("change",()=>{
  selectedLanguage=$("language").value;
  manager.cancel();
  if(manager.active) showCue(manager.active);
  if(voiceOn && voiceSupportedForLanguage(selectedLanguage)){
    speak(LANGUAGE_META[selectedLanguage]?.ready||"ARGUS ready.",selectedLanguage);
  }else if(voiceOn){
    setVoiceState("Text only");
  }
});

function setVoice(on){
  voiceOn=on;
  $("voice").setAttribute("aria-pressed",String(on));
  if(!on) manager.cancel();
  setVoiceState(!on?"Muted":voiceSupportedForLanguage(selectedLanguage)?"Quiet":"Text only");
}
$("voice").addEventListener("click",()=>setVoice(!voiceOn));

function setSound(on){
  feedback.sound=on; feedback.haptics=on;
  $("sound").setAttribute("aria-pressed",String(on));
  if(on){ feedback.unlock(); feedback.cue("soft",0); }
}
$("sound").addEventListener("click",()=>setSound(!feedback.sound));

$("advancedBtn").addEventListener("click",()=>{
  const d=$("advanced"); d.hidden=!d.hidden;
  $("advancedBtn").setAttribute("aria-expanded",String(!d.hidden));
});
$("tuneBtn").addEventListener("click",openTune);
$("cancelTune").addEventListener("click",closeTune);
$("beginTune").addEventListener("click",startTune);

document.addEventListener("keydown",e=>{
  if(e.target.closest("select,input,textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k=e.key.toLowerCase();
  if(k===" " && !e.target.closest("button")){ e.preventDefault(); running?stopAll():startCamera(); }
  else if(k==="d"){ demoRunning?stopAll():startDemo(); }
  else if(demoRunning && e.key==="ArrowRight"){ demo.step<DEMO_STEPS.length-1?goDemoStep(demo.step+1):endDemo(); }
  else if(demoRunning && e.key==="ArrowLeft"){ goDemoStep(demo.step-1); }
  else if(demoRunning && k==="p"){ setDemoPaused(!demo.paused); }
  else if(k==="v"){ setVoice(!voiceOn); }
  else if(k==="s"){ setSound(!feedback.sound); }
  else if(k==="r" && lastSpoken){
    const text=localizedSpeech(lastSpoken,selectedLanguage);
    if(voiceOn && voiceSupportedForLanguage(selectedLanguage)) speak(text,selectedLanguage); else announce(text);
  }
});

window.addEventListener("beforeunload",()=>{ stopCamera(); manager.cancel(); });

setMode("idle");
showCue(null);
updateRadar(true);
setBoot(10,"Loading perception runtime");
enumerateCameras();
loadModels();
