# Make a Cube Dance program

## Stuck? Ask your AI to walk you through it

You don’t need to know Python. You can start with “I want blue waves that move with the bass.”

1. Open [Make a visual](https://voidtype.github.io/cube-dance/workshop/) or choose it from the Cube Dance toolbar. If you’re already editing, stay there.
2. Choose **Copy for AI**. You can leave the boxes blank. In the editor this copies your current code and any error, so you don’t need to explain what broke.
3. Open [ChatGPT](https://chatgpt.com/), [Claude](https://claude.ai/) or your usual assistant in another tab. Click **where you normally type a message**, paste and press **Send**. Use **⌘V** on Mac, **Ctrl+V** on Windows, or press and hold on a phone and choose **Paste**.
4. In the reply, use **Copy** on the box containing the Python code. Return to the cube, open the studio if needed and choose **Paste code**. Review the code and press **Run** if you trust it.
5. Want a change? Type something like “Make the blue waves slower” below the code. Choose **Copy for AI** again and paste into the same chat.

**Can’t find the button?** Copy the message below into your AI chat. Add a screenshot if you need help finding a control.

```text
I’m new to Cube Dance. Walk me through making my first visual one click at a time.
Start at https://voidtype.github.io/cube-dance/workshop/
The guide is https://github.com/voidtype/cube-dance/blob/main/docs/programs.md
Ask what I see on my screen and what I want the lights to do.
When we’re ready, give me one complete Python file in one code block.
Show me how to copy it, use Paste code and Run, then ask what I want to change.
```

## Your first Python file

A program is one Python file with two essentials.

```python
API = 1

def render(f, rgb):
    rgb[:] = (f.audio.bass, f.audio.mid, f.audio.treble)
```

**Open studio** gives you a starter file. You can also go straight to the [Python editor](https://voidtype.github.io/cube-dance/studio/). On desktop you can drag in a `.py` file. **Paste code** accepts a reply containing a single Python code block.

**Restore last run** brings back the last working source for another pass. **History** keeps up to eight recent runs per draft and lets you switch between eight recent drafts. Selecting a version puts the source in the editor for review. Drafts and saved programs live in this browser.

## Send your visual

Choose **Submit visual**, enter your name or DJ alias and press **Send to library**. Keep the receipt number. Anyone with the event passphrase can review the title, credit, Python and song preference under **Library**. Leave secrets and personal details out of your code. To change it, keep editing and submit the new version. Submission doesn’t start playback or schedule a song. **Download .py** still saves a copy with the song preference in a comment.

## Let an assistant edit this tab

You can skip the copy and paste loop if your assistant supports a remote MCP connector.

1. In Studio choose **Pair with AI**. Copy the server address into your assistant’s connector settings. Choose Streamable HTTP and no login. If your assistant has no connector option, use the paste instructions above.
2. Choose **Create pairing code** and **Copy pairing message**. Paste into your connected chat and press **Send**. The eight-character code works once within ten minutes. Treat it like a password. Whoever pairs can read, edit and submit this draft for two hours.
3. Tell the assistant what you want. Keep Studio visible. Its edits appear in the editor and automatically preview on the cube in an isolated player on your device. Your assistant can read the result and fix errors. Try “Make the ripples half as fast.”
4. When happy, say “Submit version 3 as DJ Star” using your actual version and chosen credit. Check the receipt in Studio. You can also press **Submit visual** yourself.
5. Choose **AI connected → Disconnect** to delete the shared draft. Your local draft and any submissions stay available.

Pairing shares the current Python file, title, idea, song preference and preview results. Keep personal information out of them. Opening Studio alone does not upload a draft.

For MCP clients, call `pair_studio` once, keep the returned key private and call `read_studio`. Pass the full draft and the revision you read to `update_visual`. If a write conflicts, re-read and reconcile with the artist. Read the automatic preview result. A null preview means it hasn’t reported a result yet. Only call `submit_visual` for the specific revision and credit the artist has approved.

See the [organiser and development guide](../studio/README.md) for the submission library.

Start with deck 1. Raise the matching fader if you choose a silent deck. Try your own track from the DJ booth with **E**.

**Only run unpaired Python you’ve reviewed and trust.** This applies to the checker, manual editor and saved effects. A file can run arbitrary code or stall the show. The host tries two frames before swapping and handles exceptions during playback. Only the paired player uses the isolated preview. Keep imports, setup and drawing free of external side effects. Setup can run more than once.

## A prompt to give your assistant

> Read docs/programs.md and examples/tide.py in https://github.com/voidtype/cube-dance. Write one self-contained Python API 1 program for my idea below. Return the whole file and a short performance guide. Use NumPy and the supplied music data. Keep it responsive on 11,236 LEDs, handle silence, and use named swatches for the colours I can change. Use up to four meaningful knobs and four playable pads if useful. Avoid rapid full-cube flashing. No file, network or device access. My idea is …

## Run locally

From the repository root with [uv](https://docs.astral.sh/uv/) installed, try these commands.

```sh
uv run python -m cube_dance.check_program examples/bands.py examples/tide.py
uv run cube-dance --program examples/tide.py
uv run cube-dance --program examples/tide.py --audio track.wav
uv run cube-dance --program examples/tide.py --live
```

The checker plays 120 simulated frames including silence, beats and pad actions. It prints peak output and CPU mix time. A black program can be intentional, so check the peak and look at the result. Desktop defaults to demo audio for a file. Press **C** for the controller. Try holding **dawn** on [Tide](../examples/tide.py) or changing its water swatch.

## The frame

Write into `rgb` in place. The host clears it to black before every frame. It is a float32 NumPy array with one row per pixel, shape `(f.cube.n, 3)`, RGB in 0–1. Use `rgb[:] = ...` or indexed assignment. The host adds decks with their own gains and clips the result. Never keep a reference to this buffer.

| Input | Meaning |
| --- | --- |
| `f.t`, `f.dt` | Seconds on the playback or capture clock and elapsed seconds. On the first frame or a jump, dt is zero. |
| `f.discontinuity` | Time went backwards or advanced over half a second between renders. Reset trails as needed. Silent decks skip rendering and discard momentary hits. |
| `f.audio` | Level, bands, waveform and detected events, detailed below. |
| `f.energy` | Smoothed level for slower movement, 0–1. |
| `f.state` | The result of optional `setup(cube)`, defaulting to an empty dictionary. Use it for per-deck state and precomputed arrays. |
| `f.reverse`, `f.freeze`, `f.size` | Performance hints for your code. The mixer handles faders, output clipping, mono, sync pulse and blackout. |

Read `f.audio.level`, `bass`, `mid`, `treble`, `bass_l`, `bass_r` and `beat` (estimated phase) as 0–1 values. Check `beat_confidence` before relying on phase. `mono` indicates a known single-channel input. The two spectrum arrays `buckets_l` and `buckets_r`, and the short stereo waveform `wave` of shape (samples, 2), may be None. Iterate over `f.audio.events or ()` for each onset's `kind` and `strength`. Check `event_kinds` for available classifications. The browser supplies kicks, and native analysis also supports hats, snares and percussion.

## Optional geometry

Paint any rows directly or combine these helpers. Use vectorised NumPy operations and precompute fixed geometry in setup.

- `cube.xyz` is centred on the cube in metres with Y up. `xyz01` maps each axis to 0–1. `normals` gives outward directions.
- Use boolean masks like `rgb[cube.posts] = f.colour["water"]`. Other masks include `rails`, `edges`, `corners`, `diagonals`, `top` and `bottom`. Top and bottom each cover half the cube.
- `corner[i]` indexes one of eight corners. `corner_xyz[i]` gives its centre. Adjacent corners differ by one bit, 4 for X, 2 for Y or 1 for Z.
- `idx, progress = cube.route(0, 2)` travels up a post including its corner pieces. Try `rgb[idx] = (progress < f.audio.bass)[:, None] * f.colour["water"]`.
- `paths` contains 12 edge index arrays in spatial order. `regions` maps names to indices. `runs` contains wiring slices and `panels` groups slices by panel. `rng` is a seeded NumPy generator per instance.

## Playable controls

Declare any of these at module level. Dictionary order sets the control order.

```python
from cube_dance.program import Knob, Pad

SWATCHES = {"water": "#8352ff", "sun": "#ffae38"}
KNOBS = {"speed": Knob(0.6, 0, 3)}
PADS = {"dawn": Pad("hold", "sun"), "reverse": Pad("toggle", "water")}
```

- A swatch is **one assignable colour**. Give it a hex string or an RGB triple in 0–1. Use `f.colour["water"]` anywhere in the drawing or on pads. Changes are local to this deck and reset on reload. Edit the file to change the defaults.
- `Knob(default, low, high)` provides a value in your chosen range as `f.knob["speed"]`. The first four map to the F1.
- Up to four pads per program. Read `f.pad["dawn"]`. Use `pressed` for a one-shot (`fire`), `held` and `released` for `hold`, or `active` for `toggle` and mutually exclusive `choose` pads with the same `group`. `strength` stores the last press strength. For multiple inputs between frames, iterate `for name, action, strength in f.events`. Actions are `"press"` and hold `"release"`.
- The second pad argument names the default swatch for feedback. Override it each frame with `f.light("reverse", f.colour["water"], 0.2 + 0.8 * f.audio.beat)`. This can show progress independently of the light sent to the cube.

Study [Snake](../cube_dance/presets/snake.py) for routes, [Impulse](../cube_dance/presets/impulse.py) for launching waves, [Cymatics](../cube_dance/presets/cymatics.py) for mode selection and [Countdown](../cube_dance/presets/countdown.py) for a pad that shows time. Legacy `build(engine)` presets and `Effect` classes still load. On older presets colour assignment changes trigger feedback only.

## Operating the F1

Each column plays one deck. Select it with the bottom button, mix with its fader and shape it with the knobs. In Colour mode pick a target across the top, then press any of the 12 colours below. Turn the encoder for more targets. Return to Play to perform. QUANT queues hits to a kick or phase wrap with a 0.6 second fallback. Holds and colour changes are immediate.

The browser uses the virtual controller. Native MIDI expects a single Kontrol F1 in MIDI mode with the following **custom** Controller Editor assignments. Hardware verification is pending.

| Control | Input on channel 1 |
| --- | --- |
| Knobs, faders, relative encoder | CC 0–3, CC 4–7, CC 8 (1 or 127) |
| Pads, top left to bottom right | Gate notes 0–15, or gate CC 16–31 detected on input |
| Deck selectors | Notes 16–19 |
| SYNC, QUANT, CAPTURE, SHIFT, REVERSE, TYPE, SIZE, BROWSE | Notes 20–27 in order. Hold TYPE for colour selection, tap for mono. |

Set pad LEDs to **For MIDI In** with **HSB** colour mode. For device 1 the host sends changed hue, saturation and brightness values on channels 1, 2 and 3 respectively at up to 20 updates per second. See the [Native Instruments Controller Editor manual, pp. 318–319](https://docs.native-instruments.com/pdf-guides/CONTROLLER_EDITOR_Manual_English.pdf#page=318).
