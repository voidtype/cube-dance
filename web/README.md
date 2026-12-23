# `web/` — the cube, in a browser (effect preview)

This is the presentation view of the Python engine. The desktop viewer is the
live tool. They share the physical layout, terrain, panel shading and LED map.
The browser adds bloom and a camera at the decks.

```sh
uv run python web/serve.py
```

Open [the preview](http://localhost:8137/web/#play). Drag to orbit and scroll to zoom.
Press **E** or **DJ decks** to take the booth. Press **E** again to return.
Start either side with Play or tap its jog wheel. Click the green ring to
toggle playback, the amber ring to cue to the start, or the waveform to seek.
Drag across a platter or the Scratch strip to move the record in either
direction. Turn its rim for circular scratches. Release to restore the prior
transport state. Click a numbered pad to save a cue, click again to play
from there and Shift-click to clear it. The desktop mixer has the same strip
and three hot cues per player.
Drag the crossfader between A and B. A is selected initially. Centre blends both.
Tempo changes pitch with speed. Low cut attenuates the bass on that player.
The browser uses the post-fader stereo mix for both sound and lighting.

Load a local audio file using either deck’s Load button or drop it onto a deck.
Dropping audio outside the mixer replaces A and plays it. The built-in tracks
are Anchorite and Moondance, with Smooth as a fallback when available.
Mixing runs locally, independently of any networked player or hardware mixer.
Use the sound button, drop an audio file or load a Python effect. The default
preview runs silently on simulated beats until you start playback.

## How it works

| layer | tech | notes |
|---|---|---|
| effects engine | **Pyodide** (CPython + numpy, WASM) | the real `cube_dance` engine + all 57 presets, imported from a live zip of the package (`/cube_dance.zip`). ~5 ms/frame. |
| render | **Three.js** (r184) | the **real hardware layout** — 11,236 LEDs (`HardwareCubeModel`, from `cube_dance/hardware/fixture_map.toml`) sampled directly by the shared panel shader, with Three.js bloom, truss, stage and speakers (`cube_dance/stage.toml`); OrbitControls. |
| audio | **Web Audio** | stereo FFT → bass/mid/treble/8 buckets/beat/kick, in the same shape as the engine's `Features`. |
| controller | HTML | preset picker, the preset's knobs + trigger pads. |
| glue | `web/bridge.py` | the only new Python — imports the engine, owns the colour + feature buffers, exposes `step(t)`. Includes one WASM compat shim (`np.choose` int dtype). |

**Drag in a `.py`** with a `build(engine)` (and optional `KNOBS`/`TRIGGERS`), or
an `Element` subclass named `Effect`, and it previews live — the same contract as
a preset module.

Note: it's a **preview / source for effects**, not an output device — no sACN
here. The effects you make are real `Element`s, so they also run on the desktop
app and the physical rig.

The web renderer lives in `main.js` and `stage.js`. The Python bridge loads the same meshes and GLSL files as the desktop viewer.

### Exploring the clearing

**Walk** or **WASD** enters the scene on foot. Drag or use the arrow keys to look,
hold Shift to run, press Space to jump, and press Escape
to leave. On touch screens the thumb pad moves the character. Dragging the
outside camera stops rotation. **Auto orbit** returns to the centre of the cube.
**Stumpy** frames the wired canopy lights and the two outward-facing PAR beams.

The offline star field uses the [Yale Bright Star Catalogue](https://github.com/brettonw/YaleBrightStarCatalog)
through visual magnitude 6.5 and [sidereal time](https://aa.usno.navy.mil/faq/GAST).
The setup in `cube_dance/stage.toml` uses an approximate Watagans location at
midnight on 1 January 2027 AEDT. Set `crowd_bearing` to the compass bearing
from the DJ towards the crowd when known. The sky is a fixed stellar snapshot
with approximate colours and brightness. It omits planets, the Moon and weather.

### Set Times

Click the timber board, choose **Set times** or press **T**. Unlocking fills
the three cards in both the reader and the clearing. Close to keep them in
view, or choose **Lock** to clear the lineup and discard local edits.

Use **Edit** to change the running order. Enter one slot per line, for example
`23:00–00:00 | DJ name`. Keep after-midnight slots on the previous evening's
card. **Apply locally** previews changes in the current tab. **Download encrypted
file** saves a new `set-times.json` using the same passphrase. Replace
`cube_dance/assets/set-times.json` with this file and deploy the usual way.
Never commit the readable schedule or the passphrase. Anyone can download
the encrypted file and try guesses offline. Old versions remain in Git history.

The Python model shows the same sign. Run
`uv run --extra lineup cube-dance --unlock-times` to open it with a
passphrase prompt. Both renderers use the placement in `cube_dance/stage.toml`
and the artwork in `cube_dance/set_times.py`.
