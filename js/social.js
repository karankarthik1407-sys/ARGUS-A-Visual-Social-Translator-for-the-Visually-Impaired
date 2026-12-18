/* ARGUS social-context engine.
 *
 * Turns raw face landmarks, face blendshapes and object detections into the
 * context a visually impaired user actually needs:
 *   - is the person facing me (so the gesture is probably for me)?
 *   - are they nodding, shaking their head, doing a head wobble, smiling?
 *   - did someone just turn to look at me?
 *   - what object is a pointing finger aimed at?
 *
 * All geometry is computed in pixel space (normalised x * width, y * height)
 * so angles are not distorted by the video's aspect ratio.
 */

const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));

// Face-mesh landmark indices used here (MediaPipe Face Landmarker, 478 points).
const NOSE=1, EYE_L=33, EYE_R=263, CHIN=152, SIDE_L=234, SIDE_R=454, FOREHEAD=10;

/* ---------- helpers for oscillation (nod / shake / wobble) ---------- */

// Counts genuine direction reversals in a 1-D series, ignoring jitter smaller
// than `step`. Returns {range, reversals}.
function oscillation(values,step){
  if(values.length<6) return {range:0,reversals:0};
  let min=Infinity,max=-Infinity;
  for(const v of values){min=Math.min(min,v);max=Math.max(max,v);}
  let dir=0, anchor=values[0], reversals=0;
  for(const v of values){
    const d=v-anchor;
    if(Math.abs(d)<step) continue;
    const s=Math.sign(d);
    if(dir && s!==dir) reversals++;
    dir=s; anchor=v;
  }
  return {range:max-min,reversals};
}

/* ---------- face analysis ---------- */

export class FaceAnalyzer{
  constructor(){
    this.tracks=[];        // persistent per-person state
    this.nextId=1;
    this.faces=[];         // latest per-frame summary for UI and fusion
  }

  // result: MediaPipe FaceLandmarkerResult (faceLandmarks, faceBlendshapes)
  update(result,W,H,now){
    const faces=[];
    const list=result?.faceLandmarks||[];
    for(let i=0;i<list.length;i++){
      const f=measureFace(list[i],result.faceBlendshapes?.[i],W,H);
      if(f) faces.push(f);
    }
    this.match(faces,now);
    this.faces=faces;
    return faces;
  }

  match(faces,now){
    const used=new Set();
    for(const f of faces){
      let best=null,bestD=Infinity;
      for(const t of this.tracks){
        if(used.has(t)) continue;
        const d=Math.hypot(t.cx-f.cx,t.cy-f.cy);
        if(d<bestD && d<f.w*1.2){bestD=d;best=t;}
      }
      if(!best){
        best={id:this.nextId++,hist:[],facing:false,facingSince:0,notFacingSince:now-99999,
              born:now,lookFired:-99999,lookUntil:0,cx:f.cx,cy:f.cy};
        this.tracks.push(best);
      }
      used.add(best);
      best.cx=f.cx; best.cy=f.cy; best.seen=now;
      best.hist.push({t:now,yaw:f.yaw,pitch:f.pitch,roll:f.roll});
      while(best.hist.length && now-best.hist[0].t>1500) best.hist.shift();

      // Facing with hysteresis so the state does not flicker at the boundary.
      const enter=Math.abs(f.yaw)<.13 && f.pitch>.16 && f.pitch<.66;
      const stay=Math.abs(f.yaw)<.19 && f.pitch>.10 && f.pitch<.72;
      const facing=best.facing ? stay : enter;
      if(facing && !best.facing) best.facingSince=now;
      if(!facing && best.facing) best.notFacingSince=now;
      best.facing=facing;

      f.id=best.id;
      f.facing=facing;
      f.track=best;
    }
    // Forget people who left the frame for more than two seconds.
    this.tracks=this.tracks.filter(t=>now-(t.seen||0)<2000);
  }

  // Head-movement and attention cues for people who are facing the camera.
  cues(now){
    const out=[];
    for(const f of this.faces){
      const t=f.track;
      if(!t) continue;
      const h=t.hist;
      const span=h.length ? h.at(-1).t-h[0].t : 0;

      if(span>700){
        const yaw=oscillation(h.map(p=>p.yaw),.035);
        const pitch=oscillation(h.map(p=>p.pitch),.03);
        const roll=oscillation(h.map(p=>p.roll),2.5);
        const meanYaw=h.reduce((a,p)=>a+Math.abs(p.yaw),0)/h.length;

        // Nod: pitch goes up and down, the head does not turn sideways much.
        if(pitch.range>.11 && pitch.reversals>=2 && yaw.range<pitch.range*.9 && meanYaw<.2){
          out.push({type:"nod",face:f,strength:pitch.range});
        }
        // Shake: yaw swings left and right, little pitch change.
        else if(yaw.range>.22 && yaw.reversals>=2 && pitch.range<.12){
          out.push({type:"shake",face:f,strength:yaw.range});
        }
        // Head wobble: the head tilts side to side (roll) while still facing you.
        else if(roll.range>9 && roll.reversals>=2 && yaw.range<.16 && pitch.range<.1 && f.facing){
          out.push({type:"wobble",face:f,strength:roll.range/30});
        }
      }

      // Someone turns to face you after looking elsewhere (or newly appears facing you).
      if(f.facing && now-t.facingSince>550 && now-t.facingSince<1700){
        const wasAway=t.facingSince-t.notFacingSince>1200 || t.facingSince-t.born<400;
        if(wasAway && now-t.lookFired>6000){
          t.lookFired=now;
          t.lookUntil=now+1300;   // hold the cue long enough for the event manager to confirm it
        }
      }
      if(f.facing && now<t.lookUntil){
        out.push({type:"look-you",face:f,strength:1});
      }

      if(f.facing && f.smile>.52){
        out.push({type:"smile",face:f,strength:f.smile});
      }
    }
    return out;
  }
}

function blend(bs,name){
  const c=bs?.categories?.find(c=>c.categoryName===name);
  return c ? c.score : 0;
}

function measureFace(lm,bs,W,H){
  if(!lm || lm.length<455) return null;
  const P=i=>({x:lm[i].x*W,y:lm[i].y*H});
  let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
  for(const p of lm){
    const x=p.x*W,y=p.y*H;
    if(x<minX)minX=x; if(x>maxX)maxX=x; if(y<minY)minY=y; if(y>maxY)maxY=y;
  }
  const nose=P(NOSE), eL=P(EYE_L), eR=P(EYE_R), chin=P(CHIN), sL=P(SIDE_L), sR=P(SIDE_R);
  const sideMid={x:(sL.x+sR.x)/2,y:(sL.y+sR.y)/2};
  const faceW=Math.max(1,Math.hypot(sR.x-sL.x,sR.y-sL.y));
  const eyeMid={x:(eL.x+eR.x)/2,y:(eL.y+eR.y)/2};
  const rollRad=Math.atan2(eR.y-eL.y,eR.x-eL.x);
  const cos=Math.cos(-rollRad), sin=Math.sin(-rollRad);
  // De-rotate the nose offset by the head roll so a tilted head is not read as a turned head.
  const nx=(nose.x-sideMid.x), ny=(nose.y-sideMid.y);
  const yaw=(nx*cos-ny*sin)/faceW;                    // ~0 when facing the camera
  const eyeChin=Math.max(1,Math.hypot(chin.x-eyeMid.x,chin.y-eyeMid.y));
  const pitch=((nose.x-eyeMid.x)*sin+(nose.y-eyeMid.y)*cos)/eyeChin; // ~0.35-0.45 when level
  let roll=rollRad*180/Math.PI;
  if(roll>90) roll-=180; if(roll<-90) roll+=180;
  const smile=(blend(bs,"mouthSmileLeft")+blend(bs,"mouthSmileRight"))/2;
  return {
    box:{x:minX,y:minY,w:maxX-minX,h:maxY-minY},
    cx:(minX+maxX)/2, cy:(minY+maxY)/2, w:maxX-minX, h:maxY-minY,
    yaw, pitch, roll, smile,
    nx:((minX+maxX)/2)/W   // normalised centre x (raw, un-mirrored)
  };
}

/* ---------- which face owns a hand ---------- */

export function ownerFace(lm,faces,W,H){
  if(!faces?.length) return null;
  const wx=lm[0].x*W, wy=lm[0].y*H;
  let best=null,bestScore=Infinity;
  for(const f of faces){
    const dx=Math.abs(wx-f.cx)/f.w;
    const dy=(wy-f.cy)/f.h;               // positive when the hand is below the face
    if(dx>3.2 || dy>4.2 || dy<-2.2) continue;
    const score=dx+Math.max(0,dy-1)*.6;
    if(score<bestScore){bestScore=score;best=f;}
  }
  return best;
}

/* ---------- what is the finger pointing at ---------- */

// Ray from the index fingertip in the direction knuckle -> tip, tested against
// each detected object box (slab method). Boxes are slightly enlarged so a
// near miss still counts; the pointing person's own body box is ignored.
export function pointingTarget(lm,detections,W,H){
  if(!detections?.length) return null;
  const tip={x:lm[8].x*W,y:lm[8].y*H};
  const base={x:(lm[5].x*.6+lm[6].x*.4)*W,y:(lm[5].y*.6+lm[6].y*.4)*H};
  let dx=tip.x-base.x, dy=tip.y-base.y;
  const len=Math.hypot(dx,dy);
  if(len<4) return null;
  dx/=len; dy/=len;
  const wrist={x:lm[0].x*W,y:lm[0].y*H};

  let best=null;
  for(const d of detections){
    const cat=d.categories?.[0];
    if(!cat) continue;
    const b=d.boundingBox;
    if(!b) continue;
    // Skip the box of the person doing the pointing.
    if(cat.categoryName==="person" && wrist.x>=b.originX && wrist.x<=b.originX+b.width && wrist.y>=b.originY && wrist.y<=b.originY+b.height) continue;
    const padX=b.width*.06, padY=b.height*.06;
    const x0=b.originX-padX, x1=b.originX+b.width+padX, y0=b.originY-padY, y1=b.originY+b.height+padY;
    // Ignore boxes that contain the fingertip itself (e.g. a table under the hand).
    if(tip.x>x0 && tip.x<x1 && tip.y>y0 && tip.y<y1 && cat.categoryName!=="person"){
      if(b.width*b.height>W*H*.25) continue;
    }
    let tmin=0,tmax=Infinity;
    for(const [o,v,lo,hi] of [[tip.x,dx,x0,x1],[tip.y,dy,y0,y1]]){
      if(Math.abs(v)<1e-6){ if(o<lo||o>hi){tmin=Infinity;break;} continue; }
      let t1=(lo-o)/v, t2=(hi-o)/v;
      if(t1>t2)[t1,t2]=[t2,t1];
      tmin=Math.max(tmin,t1); tmax=Math.min(tmax,t2);
    }
    if(tmin<=tmax && tmin<Infinity){
      // Prefer the nearest box, then the more confident one.
      const rank=tmin-cat.score*20;
      if(!best || rank<best.rank){
        best={rank,label:cat.categoryName,score:cat.score,box:b,hit:{x:tip.x+dx*tmin,y:tip.y+dy*tmin},
              tip,dir:{x:dx,y:dy},dist:tmin};
      }
    }
  }
  return best;
}

// Ray used only for drawing when nothing is hit.
export function pointingRay(lm,W,H){
  const tip={x:lm[8].x*W,y:lm[8].y*H};
  const base={x:(lm[5].x*.6+lm[6].x*.4)*W,y:(lm[5].y*.6+lm[6].y*.4)*H};
  let dx=tip.x-base.x, dy=tip.y-base.y;
  const len=Math.hypot(dx,dy)||1;
  return {tip,dir:{x:dx/len,y:dy/len}};
}

export {clamp};
