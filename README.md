# ARGUS

**A visual social translator for people who are blind or have low vision.**

A wave across the room, someone beckoning you over, a finger pointing at the door. People say a lot without speaking, and if you can't see it, you miss it. ARGUS watches through an ordinary webcam, recognises these social gestures as they happen, and says what they mean out loud.

> *"Someone is waving to get your attention."*
> *"Someone is pointing up and to the right."*

![ARGUS console](docs/console.png)

## What it recognises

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

Victory, pinch, horns, closed fist and three fingers are detected and shown on screen but not spoken, because they rarely carry a message for the person listening.

Spoken output is in **English and Hindi**. The on-screen interpretation is available in 11 languages: English, Hindi, Kannada, Tamil, Telugu, Malayalam, Marathi, Bengali, Gujarati, Punjabi and Odia. Voice is limited to the two languages where system voices are reliably good; I'd rather ARGUS stay silent than speak in a voice nobody can understand.

## Running it

ARGUS is a single `index.html` with no build step and no dependencies to install. It needs a camera and an internet connection on first load, to fetch the MediaPipe runtime and model.

**Windows:** double-click `RUN_ARGUS.bat`.

**macOS / Linux:**

```sh
./run_argus.sh
```

Both start a local server on port 8765 and open `http://localhost:8765/index.html`. Any static server works too, as long as the page is served from `localhost` (camera access is blocked on `file://` pages).

Then press **Start ARGUS** and allow camera access.

| Control | What it does |
| --- | --- |
| Start ARGUS / Stop Camera | Starts and stops recognition |
| Voice ON / OFF | Mutes speech; cues still appear on screen |
| Camera | Picks between connected cameras |
| Language | Sets the language for speech and on-screen text |
| Tune Accuracy | A short calibration for your camera and hand (see below) |
| Diagnostics | Live view of raw model output, finger states and wave metrics |

## How it works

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

**2. Hand geometry.** The built-in labels alone aren't enough: they don't cover waving, beckoning, direction or several of the shapes above, and they confuse some gestures (a V sign is often reported as *Pointing_Up*). So ARGUS computes its own state from the landmarks. It measures the angle at every finger joint in world coordinates and scores each finger's straightness:

```
straight = clamp((θ − 105°) / 60°, 0, 1)
```

Distances are divided by palm size, so the same gesture reads the same near or far from the camera.

**3. Detectors.** Four detectors run on every hand, every frame:

- **Motion.** A 1.5 s track of the palm centre, smoothed with an exponential filter. A wave needs at least 0.72 palm widths of sideways span, a horizontal path of 1.25 palm widths, enough sideways movement relative to vertical, and at least one real left-to-right reversal, measured as sustained direction runs rather than frame-to-frame jitter. Sweeps use the same track. Beckoning uses a 1.3 s history of the index-finger joint angle.
- **Two-finger.** Checks for a V sign *before* pointing, so it can't be misread as a point.
- **Point.** Scores the gesture as `0.52·index + 0.31·curl + 0.10·reach + 0.07·advance`, then snaps the finger's direction (`atan2`) to the nearest of eight 45° sectors.
- **Static.** OK, call-me, horns, pinch, three fingers, and the model's thumbs up/down, I-love-you, fist and open palm.

**4. Deciding what to say.** Candidates are ranked by priority (1–7), then confidence. A cue only counts once it has held for its own stability window: 100 ms for a wave, which is already confirmed by its motion history, and up to 1,050 ms for an open palm, which is easy to show by accident. Speech goes through a small state machine (*verifying → stable → next cue → speaking*). Only one utterance plays at a time, a more important cue replaces whatever is waiting, and a 100 ms gap keeps the voice from stuttering.

### Calibration

**Tune Accuracy** takes about six seconds: hold an open hand, point, then wave. ARGUS adjusts its pointing and wave thresholds to your camera and hand and saves them in the browser (`localStorage`). The wave thresholds are capped, so a bad calibration can't make waving impossible to trigger.

## Privacy

ARGUS reads gesture context, never identity. It doesn't detect faces or recognise people, and nothing is recorded. Video frames are processed on the device and never leave it.

## Limitations

- Recognition is rule-based on top of a pre-trained landmark model. It has not yet been evaluated on a labelled dataset, and accuracy varies with lighting, camera angle and distance.
- The model and runtime load from a CDN, so the first start needs a connection.

## Roadmap

- Measure accuracy across cameras, lighting and users, and publish the numbers
- Test with blind and low-vision users, and rewrite the spoken phrasing around their feedback
- Bundle the model for fully offline use
- More social cues (nodding, head shakes, hand raises) and more spoken languages
- A phone build, so it can be worn or carried rather than sitting at a desk

## Project structure

```
index.html       the whole app: UI, recognition, speech
RUN_ARGUS.bat    Windows launcher (local server on port 8765)
run_argus.sh     macOS / Linux launcher
docs/            screenshots
```

## License

[MIT](LICENSE) © 2026 K. Karan Murugan
