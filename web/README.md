# `web/` — the cube, in a browser (effect preview)

This is the presentation view of the Python engine. The desktop viewer is the
live tool. They share the physical layout, terrain, panel shading and LED map.
The browser adds bloom and a camera at the decks.

```sh
uv run python web/serve.py
```

Open [the preview](http://localhost:8137/web/#play). Drag to orbit and scroll to zoom.
Press **E** or **DJ decks** to take the booth. Press **E** again to return.
The shared 3D model uses the published [CDJ-3000](https://www.pioneerdj.com/en/product/dj-players-turntables/cdj-3000/)
and [DJM-A9](https://www.pioneerdj.com/en/product/dj-mixers/djm-a9/) dimensions.
Control centres are estimates from top views. Choose CDJ A, DJM-A9 or CDJ B
for a close-up, or **Mix panel** for the compact controls.

Click the green ring to play, amber to return to the start, or **Browse**
to load a file. Seek on the full waveform or pick a point on the scrolling
detail. Drag the pitch fader for ±12% and tap Reset to return to zero.
Drag across the jog to scratch or turn the rim. Tap a hot cue A–H to
store it, tap again to play and Shift-click to clear. The desktop mixer
also has eight hot cues and a scratch strip.

Use channels 2 and 3 for A and B. Drag a channel fader for level or drag up
and down on HI, MID and LOW for EQ. Shift-click a knob to reset it. The
crossfader starts at A. The channel meters show pre-fader audio and the
master pair shows the mix. Other controls, including Beat FX and the outer
two channels, are visual details. The booth is a two-player simulation.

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
| effects engine | **Pyodide** (CPython + numpy, WASM) | the real `cube_dance` engine + all 58 presets, imported from a live zip of the package (`/cube_dance.zip`). |
| render | **Three.js** (r184) | the **real hardware layout** — 11,236 LEDs (`HardwareCubeModel`, from `cube_dance/hardware/fixture_map.toml`) sampled directly by the shared panel shader, with Three.js bloom, truss, stage and speakers (`cube_dance/stage.toml`); OrbitControls. |
| audio | **Web Audio** | stereo FFT → bass/mid/treble/8 buckets/beat/kick, in the same shape as the engine's `Features`. |
| controller | HTML | four lighting decks, live pad feedback, swatches and knobs. |
| glue | `web/bridge.py` | the only new Python — imports the engine, owns the colour + feature buffers, exposes `step(t)`. Includes one WASM compat shim (`np.choose` int dtype). |

**Drag in a trusted `.py`** with `API = 1` and `render(frame, rgb)`, or paste
it into **Edit Python**. See the [author guide](../docs/programs.md). Start on
deck 1 or raise the matching fader. Legacy `build(engine)` and `Effect` files
still load. The browser previews the mix. Use the desktop app for hardware.

The web renderer lives in `main.js` and `stage.js`. The Python bridge loads the same meshes and GLSL files as the desktop viewer.

### Exploring the clearing

**Walk** or **WASD** enters first person and requests mouse lock. Move the mouse to look,
hold Shift to run and press Space to jump. Escape releases the mouse.
Click to recapture it, or drag if the browser declines pointer lock. On touch screens the thumb pad moves the character. Dragging the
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
card. **Apply locally** previews changes in the current tab.
Never commit the readable schedule or the passphrase. Anyone can download
the encrypted file and try guesses offline. Old versions remain in Git history.

The Python model shows the same sign. Run
`uv run --extra lineup cube-dance --unlock-times` to open it with a
passphrase prompt. Both renderers use the placement in `cube_dance/stage.toml`
and the artwork in `cube_dance/set_times.py`.
