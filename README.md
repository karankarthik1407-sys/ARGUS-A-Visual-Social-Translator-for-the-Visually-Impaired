# ARGUS

**A visual social translator for people who are blind or have low vision.**

ARGUS watches through an ordinary webcam and tells the listener what the people around them are silently saying: who is signalling, whether it is meant for them, and what they are pointing at.

> *"Someone facing you is waving at you."*
> *"Someone is pointing at the chair."*
> *"The person facing you is nodding. That usually means yes."*

**Live demo:** [karankarthik1407-sys.github.io/ARGUS-A-Visual-Social-Translator-for-the-Visually-Impaired](https://karankarthik1407-sys.github.io/ARGUS-A-Visual-Social-Translator-for-the-Visually-Impaired/). Open it in Chrome or Edge and press **Start camera**, or press **Demo** for a guided walkthrough that needs no camera.

![ARGUS v2: a simulated person points at a chair, and ARGUS reports it](docs/argus-v2.png)

## What's new in v2

| | v1 | v2 |
| --- | --- | --- |
| **Who is it for?** | "Someone is waving" | Checks whether the person is facing you: *"waving at you"* vs *"waving, but probably not at you"* |
| **Pointing** | Eight directions | Eight directions, **at you**, and **at an object** (*"pointing at the chair"*) |
| **Head and face** | Not understood | Nod (yes), head shake (no), the Indian head wobble (okay), smiling, someone turning to look at you |
| **Feedback** | Voice | Voice, live captions, a directional tone from the side the person is on, phone vibration |
| **Demo** | None | Guided 9-step walkthrough with a simulated person, works offline |
| **Interface** | Diagnostic console | Captions, a "Right now" card (*For you? / Where / Expression*), a top-down "Around you" map, timeline |

v2 also fixes three v1 bugs: waves, beckons and sweeps were detected but never announced; an open palm could be read as "pointing up"; and fast waving split one hand into two tracks because MediaPipe's left/right label flips mid-motion.

## Challenge track

**Problem Statement 3: Healthcare Technology.** ARGUS is assistive technology that improves accessibility for people living with vision impairment. It gives blind and low-vision users independent access to the non-verbal half of everyday communication, so they no longer have to depend on someone else to tell them who is waving, pointing or calling them over. That gap is linked to social isolation, especially in older adults.

| Guideline | How ARGUS meets it |
| --- | --- |
| **A genuine real-world problem** | Gestures like waving, beckoning and pointing carry real messages, and people who can't see them miss those messages entirely. At least 2.2 billion people live with some form of vision impairment. See [The problem](#the-problem). |
| **An innovative and practical solution** | ARGUS translates social intent, not objects: it fuses hand, face and object models with its own geometry, motion and direction engine, works out whether a cue is meant for the listener, and decides when speaking is worth it. It runs on an ordinary laptop and webcam with nothing to install. See [The solution](#the-solution) and [Technical implementation](#technical-implementation). |
| **Functionality** | A working prototype recognises hand gestures, head movements and pointing targets live, with speech in English and Hindi and text in 11 Indian languages. Try the [live demo](https://karankarthik1407-sys.github.io/ARGUS-A-Visual-Social-Translator-for-the-Visually-Impaired/) or [run it locally](#running-it-locally). |
| **Creativity and impact** | It answers the questions a blind person actually has (*is that for me? what are they pointing at?*), treats silence as a feature, understands Indian gestures such as the head wobble, and reads gesture context, never identity. See [User experience](#user-experience) and [Impact](#impact). |

---

## The problem

A lot of everyday communication never uses words. A friend waves at you across a canteen. A teacher beckons you to the front. A shopkeeper points at the counter you should go to. Someone nods when you ask a question.

If you can't see these signals, you don't get a slightly worse version of the message. You get nothing. The other person assumes you saw and ignored them, and you have no idea anything happened.

This affects a lot of people. According to the [World Health Organization](https://www.who.int/news-room/fact-sheets/detail/blindness-and-visual-impairment), at least 2.2 billion people worldwide have a near or distance vision impairment, and in older adults vision impairment can contribute to social isolation.

Most assistive vision tools focus on reading text or describing objects and scenes. Those matter, but they don't answer the questions that come up constantly in a room full of people: *is someone trying to tell me something right now, is it meant for me, and what do they mean?*

## The solution

ARGUS translates visual social cues into speech, in real time, on any laptop with a webcam.

- **It knows who a gesture is for.** A face model checks whether the person signalling is facing you. A wave aimed at you is announced as one; a wave at someone else is reported as probably not for you.
- **It knows what is being pointed at.** ARGUS extends a ray from the fingertip and reports the object it hits (*chair, laptop, bottle…*), or that the finger is aimed at you.
- **It reads the head, not just the hands.** Nodding, head shaking, the Indian head wobble, smiling, and someone turning to look at you.
- **It reads intent, not shapes.** ARGUS doesn't say "hand detected". It says what the other person meant.
- **It's quiet by design.** A stability check, a priority speech queue and short sentences mean one useful message, not a stream of guesses.
- **It needs nothing new.** No special hardware, no account and no installation.

## Key features

- Hand gestures: wave, beckon, open-palm sweep, pointing in eight directions, OK, thumbs up/down, call-me, I-love-you, open palm
- Pointing **at you** and **at an object** (80 everyday object types)
- Head and face cues: nod, head shake, head wobble, smile, turning to look at you
- "For you?" check on every gesture, using head direction
- Spoken output in English and Hindi; captions and timeline in 11 Indian languages
- Directional sound cue (left/right ear) and phone vibration before each message
- Guided demo mode with a simulated person, works with no camera and no internet
- "Around you" top-down map of people and objects
- Six-second calibration for each person's camera and hand
- Keyboard control and screen-reader announcements
- Nothing recorded; no face recognition or identification

### What ARGUS says

| Cue | What ARGUS says |
| --- | --- |
| Wave, facing you | Someone facing you is waving at you. |
| Wave, facing away | Someone is waving, but they are facing away, so it is probably not for you. |
| Point at you | Someone is pointing at you. |
| Point at an object | Someone is pointing at the *chair / laptop / bottle / …* |
| Point (8 directions) | Someone is pointing *left / up and to the right / …* |
| Beckon, facing you | Someone facing you is beckoning you to come closer. |
| Nod | The person facing you is nodding. That usually means yes. |
| Head shake | The person facing you is shaking their head. That usually means no. |
| Head wobble | The person facing you is doing a head wobble. That usually means okay, or I understand. |
| Turning to you | Someone is now looking at you. |
| Smile | The person facing you is smiling. |
| Open-palm sweep | Someone is motioning *left / right*, as if indicating this way. |
| OK, thumbs up/down, call-me, I-love-you, open palm | Short descriptions of each sign |

## Technical implementation

```mermaid
flowchart LR
    A[Webcam frame] --> B[Hand model<br/>every frame]
    A --> C[Face model<br/>every 3rd frame]
    A --> D[Object model<br/>~1 Hz, only with a hand]
    B --> E[3D hand geometry<br/>+ motion tracks]
    E --> F[Gesture detectors]
    C --> G[Head pose, nod/shake/wobble,<br/>smile, attention]
    D --> H[Fingertip ray → target]
    F --> I[Social fusion:<br/>who is it for? what at?]
    G --> I
    H --> I
    I --> J[Stability window]
    J --> K[Caption · sound cue · vibration · speech]
```

**1. Perception.** Three MediaPipe Tasks Vision models run in the browser on the GPU, falling back to the CPU if needed: `GestureRecognizer` (21 3D landmarks per hand, up to two hands), `FaceLandmarker` (face mesh and blendshapes, up to three faces) and `ObjectDetector` (EfficientDet-Lite0, 80 COCO object types). The hand model runs every frame; at most one other model runs on any frame, and objects are only checked while a hand is visible. If a laptop struggles, the extra models slow down automatically.

**2. Hand geometry.** ARGUS measures the angle at every finger joint in world coordinates and scores each finger's straightness, `straight = clamp((θ − 105°) / 60°, 0, 1)`. Distances are divided by palm size, so the same gesture reads the same near or far from the camera. Hands are followed between frames by position.

**3. Gesture detectors.**
- **Motion.** A 1.5 s track of the palm centre. A wave needs at least 0.6 palm widths of sideways span, a horizontal path of about one palm width, more sideways than vertical movement, and at least one real left-right reversal. Sweeps use the same track; beckoning uses a 1.3 s history of the index-finger joint angle.
- **Point.** Index straight and the other fingers curled; the finger's direction (`atan2`) is snapped to the nearest of eight 45° sectors.
- **Point at you.** Seen head-on, a pointing finger looks short. ARGUS checks that the finger is straight in 3D, short in 2D compared with the palm, and that its tip is closer to the camera than its knuckle.
- **Static.** OK, call-me, horns, pinch, three fingers, and the model's thumbs up/down, I-love-you, fist and open palm.

**4. Social fusion.**
- **Who is it for?** Each hand is matched to the nearest face. Head yaw and pitch come from the nose position relative to the face edges, eyes and chin, corrected for head tilt; a face within about ±14° counts as facing you.
- **Head cues.** Nods, shakes and wobbles are oscillations in pitch, yaw and roll over 1.5 s; smiles come from the face model's smile blendshapes.
- **Pointing target.** A ray from the index knuckle through the fingertip is intersected with each detected object box; the nearest hit wins, and the pointer's own body is ignored.

**5. Deciding what to say.** Candidates are ranked by priority, then confidence, and a cue must hold for its own stability window before it is announced. A short directional tone plays first, from the side the person is on, then one sentence is spoken. A more important cue replaces whatever is waiting.

### Tech stack

| Layer | Technology |
| --- | --- |
| Perception | MediaPipe Tasks Vision: GestureRecognizer, FaceLandmarker, ObjectDetector (WebAssembly, GPU with CPU fallback) |
| Recognition logic | Custom JavaScript engine: 3D joint angles, palm-scale normalisation, motion tracking, 8-way direction, head-pose oscillation, ray casting |
| Decision layer | Event state machine with a priority speech queue |
| Feedback | Web Speech API (English, Hindi), Web Audio API (directional tones), Vibration API |
| Interface | HTML5, CSS3, Canvas 2D overlay, SVG map, ARIA live regions |
| Launcher | Python's built-in `http.server` (no packages) |

## User experience

ARGUS is built for a listener who may never look at the screen, so the design favours sound and restraint:

- **One sentence per cue**, saying what the gesture means and whether it is for you.
- **Directional sound first.** A soft tone in the left or right ear tells the listener where to turn before the sentence starts.
- **Silence is a feature.** ARGUS speaks only once a cue is stable and never repeats an active cue.
- **Text where there's no voice.** Languages without a reliable system voice are shown as captions and sent to screen readers.
- **Sighted helpers can follow along.** Captions on the video, a "Right now" card, an "Around you" map and a timeline show exactly what ARGUS understood. Diagnostics show raw model output, finger states, wave metrics and head pose.
- **Guided demo.** Nine short steps with a simulated person show every feature, each with an explanation, and work offline.
- **Keyboard.** Space start/stop camera, D demo, V voice, S sound cues, R repeat the last message; arrow keys and P in the demo.

## Impact

- **Everyday inclusion.** Classrooms, offices, family gatherings and shop counters are full of gestures. ARGUS lets a blind or low-vision person respond to them in the moment instead of finding out later, or never.
- **Fewer awkward moments for everyone.** The person waving gets a response, and the listener isn't left looking rude for something they couldn't see.
- **Low cost to adopt.** It uses hardware people already own and is free and open source.
- **Built for India.** Hindi speech, captions in 11 Indian languages, and Indian gestures such as the head wobble.
- **Private by default.** ARGUS reads gesture context, never identity. Face landmarks are used only for head direction and expression; nobody is recognised or identified, nothing is recorded, and video never leaves the device.

## Running it locally

There is no build step and nothing to install. ARGUS needs a camera, and an internet connection the first time to fetch the MediaPipe runtime and models. Demo mode works offline.

**Windows:** double-click `RUN_ARGUS.bat`.

**macOS / Linux:** `./run_argus.sh`, or on any system `python server.py`.

All of them start a local server on port 8765 and open `http://localhost:8765/index.html`. Any static server works too, as long as the page is served over `localhost` or HTTPS, because browsers block the camera and JavaScript modules on `file://` pages.

| Control | What it does |
| --- | --- |
| Start camera / Stop | Starts and stops recognition |
| Demo | Guided walkthrough with a simulated person |
| Voice | Mutes speech; captions still appear |
| Cues | Directional sound and vibration on/off |
| Language | Language for speech and captions |
| Camera | Picks between connected cameras |
| Tune | Six-second calibration for your camera and hand |
| Diagnostics | Raw model output, finger states, wave metrics, head pose |

## Limitations

- Recognition is rule-based on top of pre-trained models. It has not yet been evaluated on a labelled dataset, and accuracy varies with lighting, camera angle and distance.
- The face thresholds (how far a head can turn and still count as facing you, how big a nod must be) are first estimates.
- The object model knows 80 everyday COCO object types; it does not know doors, walls or people's names.
- Voice is English and Hindi; object names are translated for those two and shown in English inside the other languages' sentences.
- The model and runtime load from a CDN, so the first camera start needs a connection.

## Roadmap

- Measure accuracy and latency across cameras, lighting and users, and publish the numbers
- Test with blind and low-vision users, and rewrite the spoken phrasing around their feedback
- A small learned model for Indian gestures, trained on our own recorded dataset
- Bundle the models for fully offline use
- A phone and wearable-camera build

## Project structure

```
index.html        page structure
css/argus.css     interface styles (desktop, tablet, phone)
js/argus.js       models, camera loop, gesture rules, social fusion, decisions, drawing
js/social.js      head pose, nod/shake/wobble/smile, attention, pointing-target ray
js/feedback.js    directional tones and vibration
js/i18n.js        all messages in 11 languages
js/simulator.js   simulated person for the guided demo
server.py         cross-platform local launcher
RUN_ARGUS.bat     Windows launcher
run_argus.sh      macOS / Linux launcher
v1/index.html     the original single-file prototype
docs/             screenshots
```

## Author

**K. Karan Murugan**, Department of Artificial Intelligence and Machine Learning, Dayananda Sagar University, Bengaluru

## License

[MIT](LICENSE) © 2026 K. Karan Murugan
