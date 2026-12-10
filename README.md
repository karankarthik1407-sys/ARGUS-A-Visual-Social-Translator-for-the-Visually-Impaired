# ARGUS

**A visual social translator for people who are blind or have low vision.**

ARGUS watches through an ordinary webcam, recognises the silent gestures people use to communicate, and says what they mean out loud.

> *"Someone is waving to get your attention."*
> *"Someone is pointing up and to the right."*

**Live demo:** [karankarthik1407-sys.github.io/ARGUS-A-Visual-Social-Translator-for-the-Visually-Impaired](https://karankarthik1407-sys.github.io/ARGUS-A-Visual-Social-Translator-for-the-Visually-Impaired/). Open it in Chrome or Edge, allow the camera, and press **Start ARGUS**.

![ARGUS console](docs/console.png)

## Challenge track

**Problem Statement 3: Healthcare Technology.** ARGUS is assistive technology that improves accessibility for people living with vision impairment. It gives blind and low-vision users independent access to the non-verbal half of everyday communication, so they no longer have to depend on someone else to tell them who is waving, pointing or calling them over. That gap is linked to social isolation, especially in older adults.

| Guideline | How ARGUS meets it |
| --- | --- |
| **A genuine real-world problem** | Gestures like waving, beckoning and pointing carry real messages, and people who can't see them miss those messages entirely. At least 2.2 billion people live with some form of vision impairment. See [The problem](#the-problem). |
| **An innovative and practical solution** | ARGUS translates social intent, not objects: it combines a pre-trained hand model with its own 3D geometry, motion and direction engine, and decides when speaking is worth it. It runs on an ordinary laptop and webcam with nothing to install. See [The solution](#the-solution) and [Technical implementation](#technical-implementation). |
| **Functionality** | A working prototype recognises 15 gesture types live, with eight-direction pointing, two-hand tracking, speech in English and Hindi, and per-user calibration. Try the [live demo](https://karankarthik1407-sys.github.io/ARGUS-A-Visual-Social-Translator-for-the-Visually-Impaired/) or [run it locally](#running-it-locally). |
| **Creativity and impact** | It treats silence as a feature and phrases every cue as what the person meant. It is built for India's languages and is private by default, reading gesture context and never identity. See [User experience](#user-experience) and [Impact](#impact). |

---

## The problem

A lot of everyday communication never uses words. A friend waves at you across a canteen. A teacher beckons you to the front. A shopkeeper points at the counter you should go to. Someone gives you a thumbs up after you speak.

If you can't see these signals, you don't get a slightly worse version of the message. You get nothing. The other person assumes you saw and ignored them, and you have no idea anything happened.

This affects a lot of people. According to the [World Health Organization](https://www.who.int/news-room/fact-sheets/detail/blindness-and-visual-impairment), at least 2.2 billion people worldwide have a near or distance vision impairment, and in older adults vision impairment can contribute to social isolation.

Most assistive vision tools focus on reading text or describing objects and scenes. Those matter, but they don't answer the question that comes up constantly in a room full of people: *is someone trying to tell me something right now?*

## The solution

ARGUS translates visual social cues into speech, in real time.

It runs on any laptop with a webcam. It recognises 15 kinds of hand gesture, including waving, beckoning, pointing in eight directions, OK and thumbs up. When a gesture is meant for the listener, ARGUS speaks a short, plain sentence describing it. It speaks only when a cue is stable and meaningful, so it doesn't fill the room with noise.

What makes it different:

- **It reads intent, not objects.** ARGUS doesn't say "hand detected". It says "Someone is beckoning you to come closer", the meaning the other person intended.
- **It understands movement.** Waving, beckoning and sweeping are recognised from how the hand moves over time, not from a single frame.
- **It knows direction.** Pointing is resolved to one of eight directions, so the listener knows *where*, not just *that*.
- **It's quiet by design.** A stability check and a priority speech queue mean ARGUS speaks one useful sentence, not a stream of guesses.
- **It needs nothing new.** No special hardware, no account and no installation: a webcam and a laptop are enough.

## Key features

- 15 gesture types, 10 of them spoken, recognised live at camera frame rate
- Eight-direction pointing and motion gestures (wave, beckon, sweep)
- Up to two hands tracked at once
- Spoken output in English and Hindi
- On-screen interpretation in 11 Indian languages
- Six-second calibration that adapts to each person's camera and hand
- Live overlay of the 21 tracked points on each hand
- Event log of every confirmed cue
- Diagnostics panel showing exactly what the recogniser sees
- No face detection, no identification and no recording

### What ARGUS understands

| Gesture | What ARGUS says |
| --- | --- |
| Wave | Someone is waving to get your attention. |
| Beckon | Someone appears to be beckoning you to come closer. |
| Point (8 directions) | Someone is pointing *left / up and to the right / …* |
| Open-palm sweep | Someone is motioning *left / right*, as if indicating this way. |
| OK sign | Someone is signaling OK. |
| Thumbs up / down | Someone is giving a thumbs up / thumbs down. |
| Call-me | Someone is making a call-me gesture. |
| I-love-you sign | An I love you hand sign is visible. |
| Open palm | An open hand attention gesture is visible. |

Victory, pinch, horns, closed fist and three fingers are recognised and shown on screen but not spoken, because they rarely carry a message for the listener.

Speech is in **English and Hindi**. The on-screen interpretation is available in English, Hindi, Kannada, Tamil, Telugu, Malayalam, Marathi, Bengali, Gujarati, Punjabi and Odia. Voice is limited to the two languages where system voices are reliably clear; I'd rather ARGUS stay silent than speak in a voice nobody can understand.

## Technical implementation

```mermaid
flowchart LR
    A[Webcam frame] --> B[MediaPipe<br/>GestureRecognizer]
    B --> C[3D hand geometry]
    C --> D[Detectors<br/>motion · two-finger · point · static]
    D --> E[Rank by priority,<br/>then confidence]
    E --> F[Stability window]
    F --> G[Speech queue]
    G --> H[Spoken + on-screen cue]
```

**1. Landmarks.** Each frame goes to MediaPipe's `GestureRecognizer` in video mode on the GPU. It returns 21 3D landmarks per hand for up to two hands, plus handedness and seven built-in gesture labels.

**2. Hand geometry.** The built-in labels alone aren't enough. They don't cover waving, beckoning, direction or several of the shapes above, and they confuse some gestures: a V sign is often reported as *Pointing_Up*. So ARGUS computes its own state from the landmarks. It measures the angle at every finger joint in world coordinates and scores each finger's straightness:

```
straight = clamp((θ − 105°) / 60°, 0, 1)
```

Distances are divided by palm size, so the same gesture reads the same near or far from the camera.

**3. Detectors.** Four detectors run on every hand, every frame:

- **Motion.** A 1.5 s track of the palm centre, smoothed with an exponential filter. A wave needs at least 0.72 palm widths of sideways span, a horizontal path of 1.25 palm widths, enough sideways movement relative to vertical, and at least one real left-to-right reversal, measured as sustained direction runs rather than frame-to-frame jitter. Sweeps use the same track. Beckoning uses a 1.3 s history of the index-finger joint angle.
- **Two-finger.** Checks for a V sign *before* pointing, so it can't be misread as a point.
- **Point.** Scores the gesture as `0.52·index + 0.31·curl + 0.10·reach + 0.07·advance`, then snaps the finger's direction (`atan2`) to the nearest of eight 45° sectors.
- **Static.** OK, call-me, horns, pinch, three fingers, and the model's thumbs up/down, I-love-you, fist and open palm.

**4. Deciding what to say.** Candidates are ranked by priority (1–7), then confidence. A cue only counts once it has held for its own stability window: 100 ms for a wave, which its motion history has already confirmed, and up to 1,050 ms for an open palm, which is easy to show by accident. Speech goes through a small state machine (*verifying → stable → next cue → speaking*). Only one sentence plays at a time, a more important cue replaces whatever is waiting, and a 100 ms gap keeps the voice from stuttering.

### Tech stack

| Layer | Technology |
| --- | --- |
| Hand tracking | MediaPipe Tasks Vision `GestureRecognizer` (WebAssembly, GPU delegate) |
| Recognition logic | Custom JavaScript engine: 3D joint angles, palm-scale normalisation, temporal motion tracking, 8-way direction |
| Decision layer | Event state machine with a priority speech queue |
| Speech | Web Speech API (`speechSynthesis`), English and Hindi |
| Interface | HTML5, CSS3, Canvas 2D for the live landmark overlay |
| Calibration storage | `localStorage` |
| Launcher | Python's built-in `http.server` (no packages) |

## User experience

ARGUS is built for a listener who may never look at the screen, so the design choices favour sound and restraint:

- **One sentence per cue.** Each message is short, starts with "Someone", and says what the gesture means rather than what the hand looks like.
- **Silence is a feature.** ARGUS speaks only once a cue is stable, never repeats an active cue, and drops low-value gestures from speech entirely.
- **Urgent first.** If a wave arrives while a thumbs up is waiting, the wave is spoken next.
- **Personal calibration.** **Tune Accuracy** asks you to hold an open hand, point, then wave. It takes about six seconds and adapts the thresholds to your camera and hand. The wave thresholds are capped, so a bad calibration can't make waving impossible.
- **Visible state for sighted helpers.** The console shows the camera feed with tracked points, the current interpretation, the voice state (*quiet, verifying, speaking*), frames per second and a log of confirmed cues. A diagnostics panel shows raw model output, finger states and wave metrics, which helps when setting it up for someone else.
- **One-click start.** On Windows, double-click `RUN_ARGUS.bat` and it opens itself.

## Impact

- **Everyday inclusion.** Classrooms, offices, family gatherings and shop counters are full of gestures. ARGUS lets a blind or low-vision person respond to them in the moment instead of finding out later, or never.
- **Fewer awkward moments for everyone.** The person waving gets a response, and the listener isn't left looking rude for something they couldn't see.
- **Low cost to adopt.** It uses hardware people already own and is free and open source.
- **Built for India.** Hindi speech and on-screen cues in 11 Indian languages make it usable well beyond English speakers.
- **Private by default.** It reads gesture context, never identity. It doesn't detect faces or recognise people, nothing is recorded, and video is processed on the device and never leaves it.

## Running it locally

ARGUS is a single `index.html` with no build step and no dependencies to install. It needs a camera, and an internet connection on first load to fetch the MediaPipe runtime and model.

**Windows:** double-click `RUN_ARGUS.bat`.

**macOS / Linux:**

```sh
./run_argus.sh
```

Both start a local server on port 8765 and open `http://localhost:8765/index.html`. Any static server works too, as long as the page is served over `localhost` or HTTPS, because browsers block camera access on `file://` pages.

| Control | What it does |
| --- | --- |
| Start ARGUS / Stop Camera | Starts and stops recognition |
| Voice ON / OFF | Mutes speech; cues still appear on screen |
| Camera | Picks between connected cameras |
| Language | Sets the language for speech and on-screen text |
| Tune Accuracy | Six-second calibration for your camera and hand |
| Diagnostics | Live view of raw model output, finger states and wave metrics |

## Limitations

- Recognition is rule-based on top of a pre-trained landmark model. It has not yet been evaluated on a labelled dataset, and accuracy varies with lighting, camera angle and distance.
- It currently understands hand gestures only, not head movements or facial expressions.
- The model and runtime load from a CDN, so the first start needs a connection.

## Roadmap

- Measure accuracy across cameras, lighting and users, and publish the numbers
- Test with blind and low-vision users, and rewrite the spoken phrasing around their feedback
- Bundle the model for fully offline use
- More social cues (nodding, head shakes, raised hands) and more spoken languages
- A phone build, so it can be carried rather than sitting on a desk

## Project structure

```
index.html       the whole app: UI, recognition, speech
RUN_ARGUS.bat    Windows launcher (local server on port 8765)
run_argus.sh     macOS / Linux launcher
docs/            screenshots
```

## Author

**K. Karan Murugan**, Department of Artificial Intelligence and Machine Learning, Dayananda Sagar University, Bengaluru

## License

[MIT](LICENSE) © 2026 K. Karan Murugan
