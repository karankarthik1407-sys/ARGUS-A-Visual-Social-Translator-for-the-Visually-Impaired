/* ARGUS non-speech feedback: short directional sound cues and vibration.
 *
 * Browser speech cannot be panned, so ARGUS plays a brief tone from the side
 * the person is on (left ear / right ear) just before speaking, and uses a
 * distinct vibration pattern on phones that support it.
 */

let ctx=null;

export const feedback={
  sound:true,
  haptics:true,

  // Must be called from a user gesture (button click) so browsers allow audio.
  unlock(){
    try{
      if(!ctx){
        const AC=window.AudioContext||window.webkitAudioContext;
        if(AC) ctx=new AC();
      }
      if(ctx?.state==="suspended") ctx.resume();
    }catch{}
  },

  // pan: -1 = fully left, +1 = fully right (from the user's point of view)
  cue(type,pan=0){
    if(this.sound) playEarcon(type,pan);
    if(this.haptics) vibrate(type);
  }
};

const EARCONS={
  attention:[[880,.0,.09],[1175,.11,.12]],          // waving / looking at you: rising two-tone
  call:[[660,.0,.07],[660,.12,.07],[660,.24,.07]],  // beckoning: three soft pulses
  point:[[988,.0,.14]],                             // pointing: single ping
  yes:[[523,.0,.09],[784,.1,.12]],                  // nod
  no:[[784,.0,.09],[523,.1,.12]],                   // head shake
  soft:[[740,.0,.1]]                                // anything else
};

const VIBES={
  attention:[60,60,60],
  call:[40,50,40,50,40],
  point:[120],
  yes:[40,40,80],
  no:[80,40,40],
  soft:[30]
};

export function cueFamily(key=""){
  if(key.startsWith("wave")||key==="look-you") return "attention";
  if(key.startsWith("beckon")) return "call";
  if(key.startsWith("point")||key.startsWith("sweep")) return "point";
  if(key==="nod"||key==="thumb-up"||key==="ok") return "yes";
  if(key==="shake"||key==="thumb-down") return "no";
  return "soft";
}

function playEarcon(type,pan){
  if(!ctx) return;
  try{
    const now=ctx.currentTime+.01;
    const panner=ctx.createStereoPanner ? ctx.createStereoPanner() : null;
    const out=ctx.createGain();
    out.gain.value=.22;
    if(panner){
      panner.pan.value=Math.max(-1,Math.min(1,pan));
      out.connect(panner).connect(ctx.destination);
    }else{
      out.connect(ctx.destination);
    }
    for(const [f,start,dur] of (EARCONS[type]||EARCONS.soft)){
      const o=ctx.createOscillator(), g=ctx.createGain();
      o.type="sine";
      o.frequency.value=f;
      g.gain.setValueAtTime(0,now+start);
      g.gain.linearRampToValueAtTime(1,now+start+.012);
      g.gain.exponentialRampToValueAtTime(.001,now+start+dur);
      o.connect(g).connect(out);
      o.start(now+start);
      o.stop(now+start+dur+.02);
    }
  }catch{}
}

function vibrate(type){
  try{
    if(navigator.vibrate) navigator.vibrate(VIBES[type]||VIBES.soft);
  }catch{}
}
