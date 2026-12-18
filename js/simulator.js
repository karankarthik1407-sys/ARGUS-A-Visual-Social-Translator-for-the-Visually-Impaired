/* ARGUS scene simulator.
 *
 * Produces data in exactly the shape MediaPipe returns (hand landmarks, world
 * landmarks, gestures, face landmarks, blendshapes, object detections) for a
 * scripted scene. Demo mode feeds this through the same detection pipeline as
 * the live camera, so it shows the real logic working when no camera or
 * internet is available. It is always labelled as simulated in the interface.
 */

export const SIM_W=1280, SIM_H=720;

/* ---------- small vector helpers ---------- */
const rotX=(p,a)=>({x:p.x,y:p.y*Math.cos(a)-p.z*Math.sin(a),z:p.y*Math.sin(a)+p.z*Math.cos(a)});
const rotY=(p,a)=>({x:p.x*Math.cos(a)+p.z*Math.sin(a),y:p.y,z:-p.x*Math.sin(a)+p.z*Math.cos(a)});
const rotZ=(p,a)=>({x:p.x*Math.cos(a)-p.y*Math.sin(a),y:p.x*Math.sin(a)+p.y*Math.cos(a),z:p.z});
const add=(a,b)=>({x:a.x+b.x,y:a.y+b.y,z:a.z+b.z});
const mul=(a,s)=>({x:a.x*s,y:a.y*s,z:a.z*s});
const norm=a=>{const l=Math.hypot(a.x,a.y,a.z)||1;return mul(a,1/l);};
const lerp=(a,b,t)=>a+(b-a)*t;
const ease=t=>t<0?0:t>1?1:t*t*(3-2*t);
const D=Math.PI/180;

/* ---------- hand model ----------
 * Hand-local frame: x across the palm, y along the fingers, z = palm normal.
 * Each finger has bends (degrees) at MCP, PIP and DIP that curl it toward +z.
 */
const FINGERS=[
  {mcp:{x:.36,y:1.00,z:0},dir:{x:.12,y:1,z:0},len:[.44,.27,.22]},  // index  5-8
  {mcp:{x:.12,y:1.06,z:0},dir:{x:.02,y:1,z:0},len:[.48,.31,.24]},  // middle 9-12
  {mcp:{x:-.12,y:1.00,z:0},dir:{x:-.08,y:1,z:0},len:[.44,.29,.22]},// ring  13-16
  {mcp:{x:-.36,y:.90,z:0},dir:{x:-.20,y:1,z:0},len:[.34,.22,.20]}  // pinky 17-20
];
const THUMB_OPEN=[{x:.28,y:.28,z:.02},{x:.55,y:.48,z:.06},{x:.76,y:.66,z:.08},{x:.93,y:.82,z:.1}];
const THUMB_TUCK=[{x:.24,y:.30,z:.08},{x:.32,y:.52,z:.22},{x:.20,y:.68,z:.32},{x:.06,y:.78,z:.36}];

function buildHand(bends,thumbTuck){
  const pts=new Array(21);
  pts[0]={x:0,y:0,z:0};
  for(let i=0;i<4;i++) pts[1+i]={
    x:lerp(THUMB_OPEN[i].x,THUMB_TUCK[i].x,thumbTuck),
    y:lerp(THUMB_OPEN[i].y,THUMB_TUCK[i].y,thumbTuck),
    z:lerp(THUMB_OPEN[i].z,THUMB_TUCK[i].z,thumbTuck)};
  FINGERS.forEach((f,k)=>{
    const e1=norm(f.dir), e2={x:0,y:0,z:1};
    let p=f.mcp, phi=0;
    const base=5+k*4;
    pts[base]=p;
    for(let j=0;j<3;j++){
      phi+=bends[k][j]*D;
      const d=add(mul(e1,Math.cos(phi)),mul(e2,Math.sin(phi)));
      p=add(p,mul(d,f.len[j]));
      pts[base+1+j]=p;
    }
  });
  return pts;
}

// Pose -> MediaPipe-shaped hand output.
function handOutput(pose){
  let pts=buildHand(pose.bends,pose.thumbTuck??0);
  pts=pts.map(p=>rotZ(rotY(rotX(p,pose.rx||0),pose.ry||0),pose.rz||0));
  const s=pose.scale||82; // pixels per hand unit
  const lm=pts.map(p=>({x:(pose.x*SIM_W+p.x*s)/SIM_W,y:(pose.y*SIM_H-p.y*s)/SIM_H,z:-p.z*s/SIM_W}));
  const c=pts.reduce((a,p)=>add(a,p),{x:0,y:0,z:0});
  const cm=mul(c,1/21);
  const world=pts.map(p=>({x:(p.x-cm.x)*.085,y:-(p.y-cm.y)*.085,z:-(p.z-cm.z)*.085}));
  return {lm,world,gesture:pose.gesture||"None",gscore:pose.gscore??.8};
}

const OPEN=[[4,4,3],[2,3,2],[4,3,2],[6,4,3]];
const POINT=[[2,4,3],[78,95,55],[80,95,55],[78,92,50]];
const CURLED=[[70,90,50],[80,95,55],[80,95,55],[78,92,50]];

/* ---------- face model ----------
 * Head-local frame (units = half face width): x right, y down, z toward camera.
 */
const FACE_KEY={
  1:{x:0,y:.15,z:1.05},      // nose tip
  33:{x:-.42,y:-.25,z:.75},  // eye
  263:{x:.42,y:-.25,z:.75},  // eye
  152:{x:0,y:1.15,z:.6},     // chin
  234:{x:-1,y:.05,z:0},      // face side
  454:{x:1,y:.05,z:0},       // face side
  10:{x:0,y:-1.15,z:.55}     // forehead
};
const FACE_N=478;

function faceOutput(f){
  const r=f.r||74;
  const out=new Array(FACE_N);
  for(let i=0;i<FACE_N;i++){
    let p=FACE_KEY[i];
    if(!p){
      const a=(i/FACE_N)*Math.PI*2;
      p={x:Math.cos(a)*.98,y:Math.sin(a)*1.22,z:.35};
    }
    // head rotation: pitch (x), yaw (y), roll (z)
    let q=rotX(p,-(f.pitch||0)*D);
    q=rotY(q,(f.yaw||0)*D);
    q=rotZ(q,(f.roll||0)*D);
    out[i]={x:(f.x*SIM_W+q.x*r)/SIM_W,y:(f.y*SIM_H+q.y*r)/SIM_H,z:-q.z*.02};
  }
  const sm=f.smile||0;
  const blend={categories:[
    {categoryName:"mouthSmileLeft",score:sm},{categoryName:"mouthSmileRight",score:sm},
    {categoryName:"jawOpen",score:.05},{categoryName:"browInnerUp",score:.05}
  ]};
  return {lm:out,blend};
}

/* ---------- objects (raw, un-mirrored image coordinates) ---------- */
const OBJECTS=[
  {label:"chair",score:.83,x:.76,y:.40,w:.17,h:.36},
  {label:"laptop",score:.78,x:.06,y:.46,w:.18,h:.17},
  {label:"bottle",score:.71,x:.26,y:.38,w:.035,h:.14}
];

/* ---------- the guided demo ----------
 * Nine short steps. Each has a title and an explanation for the viewer, and
 * phases [duration, builder]. The builder returns the pose of the person.
 */
const PERSON={x:.50,y:.30};
const WAVE=(t,yaw=0,smile=.2)=>({face:{yaw,smile},hand:{
  x:.63+.042*Math.sin(t*2*Math.PI/.85),y:.46,rz:(-8+12*Math.sin(t*2*Math.PI/.85))*D,
  bends:OPEN,gesture:"Open_Palm",gscore:.86}});
const IDLE=(yaw=0)=>()=>({face:{yaw}});

export const DEMO_STEPS=[
  {title:"Someone waves at you",
   explain:"The hand moves side to side and the face is turned towards you, so ARGUS knows the wave is meant for you.",
   phases:[[1.0,IDLE()],[4.0,t=>WAVE(t)],[1.6,IDLE()]]},
  {title:"Someone points at you",
   explain:"Aimed at the camera, the finger looks short. ARGUS reads the depth of the fingertip and knows it is pointing at you.",
   phases:[[1.0,IDLE()],[3.4,t=>({face:{},hand:{x:.56,y:.52,rx:72*D,ry:-6*D,rz:(4*Math.sin(t*3))*D,bends:POINT,thumbTuck:1,gesture:"Pointing_Up",gscore:.55}})],[1.6,IDLE()]]},
  {title:"Someone points at an object",
   explain:"ARGUS extends a line from the fingertip and finds the first object it hits, here the chair.",
   phases:[[1.0,IDLE()],[3.6,()=>({face:{yaw:-6},hand:{x:.57,y:.54,rz:-96*D,ry:12*D,bends:POINT,thumbTuck:1,gesture:"Pointing_Up",gscore:.72}})],[1.6,IDLE()]]},
  {title:"Someone calls you over",
   explain:"Palm up, the index finger curling in and out again and again: this means come here.",
   phases:[[1.0,IDLE()],[3.6,t=>{
     const c=(Math.sin(t*2*Math.PI/.46)+1)/2;
     const b=[[lerp(4,60,c),lerp(8,88,c),lerp(6,55,c)],[80,95,55],[80,95,55],[78,92,50]];
     return {face:{},hand:{x:.60,y:.62,rx:80*D,bends:b,thumbTuck:1,gesture:"None",gscore:.3}};
   }],[1.6,IDLE()]]},
  {title:"A nod",
   explain:"The head moves up and down. In most places this means yes.",
   phases:[[0.8,IDLE()],[3.0,t=>({face:{pitch:18*Math.sin(t*2*Math.PI/.7)}})],[1.8,IDLE()]]},
  {title:"A head shake",
   explain:"The head turns left and right. This usually means no.",
   phases:[[0.8,IDLE()],[3.0,t=>({face:{yaw:26*Math.sin(t*2*Math.PI/.75)}})],[1.8,IDLE()]]},
  {title:"The Indian head wobble",
   explain:"The head tilts side to side while still facing you. In India this usually means okay, or I understand.",
   phases:[[0.8,IDLE()],[3.2,t=>({face:{roll:15*Math.sin(t*2*Math.PI/.62)}})],[1.8,IDLE()]]},
  {title:"A wave that is not for you",
   explain:"The person waves, but their face is turned away. ARGUS tells you it is probably meant for someone else.",
   phases:[[1.0,t=>({face:{yaw:42*ease(t)}})],[4.0,t=>WAVE(t,42,0)],[1.4,IDLE(42)]]},
  {title:"Someone turns to you and smiles",
   explain:"ARGUS notices when a person turns to look at you, and when they smile at you.",
   phases:[[1.0,t=>({face:{yaw:42*(1-ease(t))}})],[2.2,IDLE()],[3.2,()=>({face:{smile:.82}})],[1.4,()=>({face:{smile:.82}})]]}
];
for(const st of DEMO_STEPS) st.duration=st.phases.reduce((a,p)=>a+p[0],0);

function frameFor(st){
  const hands={landmarks:[],worldLandmarks:[],handednesses:[],handedness:[],gestures:[]};
  if(st.hand){
    const h=handOutput(st.hand);
    hands.landmarks.push(h.lm);
    hands.worldLandmarks.push(h.world);
    hands.handednesses.push([{categoryName:"Right",score:.97}]);
    hands.handedness.push([{categoryName:"Right",score:.97}]);
    hands.gestures.push([{categoryName:h.gesture,score:h.gscore}]);
  }
  const faces={faceLandmarks:[],faceBlendshapes:[]};
  if(st.face){
    const f=faceOutput({x:PERSON.x,y:PERSON.y,...st.face});
    faces.faceLandmarks.push(f.lm);
    faces.faceBlendshapes.push(f.blend);
  }
  const detections=OBJECTS.map(o=>({
    categories:[{categoryName:o.label,score:o.score}],
    boundingBox:{originX:o.x*SIM_W,originY:o.y*SIM_H,width:o.w*SIM_W,height:o.h*SIM_H}
  }));
  // The person themself, as an object detector would report them.
  detections.push({categories:[{categoryName:"person",score:.9}],
    boundingBox:{originX:.33*SIM_W,originY:.08*SIM_H,width:.40*SIM_W,height:.92*SIM_H}});
  return {hands,faces,objects:{detections},W:SIM_W,H:SIM_H,face:st.face};
}

// Frame for a given demo step at `t` seconds into that step.
export function simulateStep(index,t){
  const step=DEMO_STEPS[Math.max(0,Math.min(DEMO_STEPS.length-1,index))];
  let acc=0, phase=step.phases.at(-1), local=phase[0];
  for(const ph of step.phases){
    if(t<acc+ph[0]){ phase=ph; local=t-acc; break; }
    acc+=ph[0];
  }
  return frameFor(phase[1](Math.max(0,local)));
}

// Continuous timeline through all steps (used by the automated tests).
export const SIM_LOOP=DEMO_STEPS.reduce((a,s)=>a+s.duration,0);
export function simulateFrame(seconds){
  let t=((seconds%SIM_LOOP)+SIM_LOOP)%SIM_LOOP;
  for(let i=0;i<DEMO_STEPS.length;i++){
    if(t<DEMO_STEPS[i].duration){
      const f=simulateStep(i,t);
      f.caption=DEMO_STEPS[i].title; f.step=i; f.t=t;
      return f;
    }
    t-=DEMO_STEPS[i].duration;
  }
  return simulateStep(0,0);
}
