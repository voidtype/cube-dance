# Make a Cube Dance program

## Make a visual by chatting

1. Open [Studio](https://voidtype.github.io/cube-dance/studio/). Start right away or expand **Idea & song preference** to add details at any time.
2. Choose **Copy for AI**. Paste once into the message box of your AI chat and press **Send**. Use ⌘V on Mac, Ctrl+V on Windows, or press and hold on a phone and choose Paste.
3. Keep the Cube Dance tab visible next to the chat. Look for **AI connected** and a version number. Say “slow the waves down” or “make the corners pink”. Each revision previews automatically. Your assistant can check for errors and fix them.
4. When you love a version, ask “Submit version 3 as DJ Star” with your version and credit. Check the receipt in Studio.

**Keep the message private.** It gives access to read, change and submit this draft. The shared draft includes the file, title, idea, song preference and preview feedback. Opening Studio alone uploads nothing. Reopen [Studio](https://voidtype.github.io/cube-dance/studio/) in the same browser to resume. After seven days of inactivity, choose **Copy for AI** again. **AI connected → Disconnect** deletes the shared draft and leaves your local copy and submissions intact.

**Stuck?** Tell your AI “I’m lost. Show me where to click next.” It needs a tool that can send an HTTPS POST. If your current chat can’t, ask which mode in the same product can and paste the same message there. Only if none can, ask for a complete Python block and use **Python → Paste code → Run**. A temporary connection failure can be retried.

[Open the ocean example in Studio](https://voidtype.github.io/cube-dance/studio/?example=ocean). Watch the white crest where each post cuts through the water. Bass lifts the waterline and treble widens the foam. Try holding **surge** on the F1, then change **swell** to soften the waves.

## Keep mixing while you edit

Open **Studio** from the toolbar, including while walking or in the booth. Choose **Back to cube** or press Esc to walk away. Your visual stays on its deck and the next AI edit plays automatically. Keep the site open. Switching to another browser tab can suspend rendering until you return.

- **Python** shows the editable source and line numbers. Highlighting catches up after a short pause. Press **Run** or ⌘/Ctrl + Enter to audition your own changes. If an incoming version fails to load, the previous one keeps playing.
- **DJ decks** gives you the booth’s two audio decks. Load a song on A or B and press Play. The crossfader changes the audio driving the visual.
- **F1 controller** mixes four lighting decks. Opening Studio solos visual deck 1 at full level. **Visual output** moves the solo to another deck. Mix other visuals back in with the faders. Your audio mix stays intact. The bottom buttons focus the knobs without moving the Studio layer. Tap **TYPE** for mono. Hold **TYPE** to select a swatch on the top row and paint it with the lower rows. With a mouse, drag from **TYPE** to a pad and release, then repeat to pick a colour. In the starter visual, try **Run**, adjust **glow**, then hold **flare**.
- **Unload** reveals the previous preset until another version arrives. To end the connection, choose **AI connected → Disconnect**.

## Timing a visual to live sound

In the desktop app, use `f.t` for time, `f.audio.beat_hit` for the beat and `f.audio.events` for every other hit.

| Input | Meaning |
| --- | --- |
| `f.audio.beat_hit` | True on the frame of each beat. |
| `f.audio.beat` | Place in the beat, 0 on it and 0.5 halfway to the next. |
| `f.audio.beats` | Beats so far. `int((beats + beat) * 4)` counts sixteenths. |
| `f.audio.bpm` | Tempo, 0 until it is found. |
| `f.audio.beat_confidence` | 0 to 1. Below about 0.4 there is no steady beat to rely on. |

While PRO DJ LINK reports where the heard deck is in its beat, the beat comes from there, pitch fader and breakdowns included, once the sound has confirmed the tempo. The delay between deck and sound is measured and taken off. Half and double BPM tags are put right. That choice uses the track's own BPM, so pitching a track up or down never flips it to half or double speed.

The tempo can move at any time. Measure lengths in beats (`60 / f.audio.bpm` seconds each) rather than fixed seconds, and a program keeps its shape at any pitch. Without a deck, or after LINK drops out, the beat is followed in the sound, which works best on music with a clear kick. The beat stops 0.4 seconds after the input goes dead silent, or two seconds after the music stops on an input with some hiss.

This is separate from the waveform forecasts below. The deck's beat position leads `beat`, `beat_hit` and `bpm`, while forecasts such as `is_drop()` never move the beat or fire anything.

The clock and onsets follow audio samples. The deck display can keep scrolling independently when the input is silent or disconnected.

With direct PRO DJ LINK, `f.is_riser()`, `f.is_quiet()`, `f.is_drop(4.0)` and `f.drop_in()` are waveform forecasts. For example, `is_drop(4.0)` can be true **four seconds before** a predicted drop. Use it to prepare a colour or effect. Seconds allow for the deck's pitch. Trigger the accent on a fresh kick or bass attack in the live mix. Keep reacting to live sound when the prediction is missing or wrong. The helpers return `False` or `None` when no forecast is available.

## A steadier ear

`f.audio.events` reports every onset, several a beat on a full mix. `Listener` sorts out the ones worth moving to, and tells a breakdown from a drop:

```python
from cube_dance.listen import Listener

def setup(cube):
    return {"ear": Listener()}

def render(f, rgb):
    ear = f.state["ear"].hear(f)  # once a frame
    if ear.beat: ...              # each beat, or each kick when there's no steady beat
    if ear.drop: ...              # the weight of the track has just come back
    glow = ear.thump * ear.drive  # drive is 0 in a breakdown and 1 at full weight
```

It also has `kick`, `snap`, `crack`, `rumble`, `voice`, `air`, `burst`, and `lift`, which climbs from 0 to 1 over the last eight bars before a chorus when there's a deck to ask. See [listen.py](../cube_dance/listen.py).

## Programs for genres

| Program | Made for |
| --- | --- |
| [neuro](../cube_dance/presets/neuro.py) | Drum & bass. Kicks launch razors round the frame, snares crack the corners. |
| [mirrorball](../cube_dance/presets/mirrorball.py) | House. Flecks from a turning mirror ball over light that pumps with the kick. |
| [cabinet](../cube_dance/presets/cabinet.py) | Dubstep and glitch hop. Jaws of blocks that open with the bass, and an equaliser. |
| [mandala](../cube_dance/presets/mandala.py) | Psytrance. A kaleidoscope folded eight ways that rolls forward on each beat. |
| [piston](../cube_dance/presets/piston.py) | Techno. One part of the frame per kick, in patterns, and a red scanner. |
| [boombox](../cube_dance/presets/boombox.py) | Hip-hop, rap and R&B. Two sides are speakers, then a lowrider, then a record. The voice opens a white bar. |
| [streamers](../cube_dance/presets/streamers.py) | Pop and dance. Dots that hop on the beat, a pinwheel, streamers and confetti. |
| [amps](../cube_dance/presets/amps.py) | Rock, indie and blues. The edges are strings the chords pluck, then feedback. |
| [lantern](../cube_dance/presets/lantern.py) | A cappella, classics, soundtracks and slow songs. Three lanterns pass the voice between them. |
| [circuit](../cube_dance/presets/circuit.py) | Electronic music and anything else. Turning solids, lit where the frame cuts them, and a sequencer. |
| [sandstorm](../cube_dance/presets/sandstorm.py) | One song, start to finish. The riff is heard note by note and is always the brightest thing. A bare intro, a fade to black before each drop, and two storms. The fade needs a deck. |

Start the desktop app with `--dj-link-udp --genre-looks` and the F1 deck showing the last song's look changes program as each song goes on air. Before any song has, it's the focused deck. A look you saved for that song or genre with **B** wins. Each genre has an order, starting with the program made for it, and every new song gets the next one that isn't already showing. Songs with no genre go by their tempo: 80-115 BPM as hip-hop, 118-130 as house and 165-180 as drum & bass. The rest, and most "Electronic", have an order of their own. A song without any details changes the program after a few seconds. Press **L** to make a [profile](../README.md#profiles-your-own-looks) with your own orders. If the focused deck's fader is down, the loudest deck changes instead.

## Programs for one song

Say which song a program is for with a plain `SONG` dictionary. Only `title` is needed, but the more it has, the surer the match:

```python
SONG = {"title": "Night Swim (Late Remix)", "artist": "Luke", "bpm": 124, "seconds": 312}
```

The crowd stands at the front, where `z` is positive. If a show looks best from another side, `CROWD_TURN = 1`, `2` or `3` turns the whole
picture that many quarters clockwise, seen from above. `CROWD_TURN = 2` brings the back to the front.

Put these programs in a folder and start the desktop app with it:

```bash
uv run cube-dance --live --dj-link-udp --song-programs songs --genre-looks
```

When a song goes on air, the closest program replaces the last song's look wherever that is showing, or loads on the focused F1 deck. Titles and artists are compared by the three-letter pieces they share, so track numbers, "Extended Mix", swapped fields and small typos don't matter. A title without an artist also needs the right length. If nothing is close enough, the next program for its genre is used with `--genre-looks` or a profile. Without either, a plain look takes over from the last song's own show. A look you pick by hand stays until the next song, or until you press `G` to go back to the song's own. `F` finds any song's program by name. A look you saved for that song with **B** comes first.

`--match-tolerance` sets how close is close enough:

| Value | Takes |
| --- | --- |
| `0` | That version of the song only |
| `0.5` (default) | Remixes and other edits too. A remix with a program of its own gets that one. |
| `1` | Anything that looks similar |

[songkit.py](../cube_dance/songkit.py) has the ears and timing for these programs. `Hero` hears the sound a song is known for (a lead, a voice, a bass, stabs or drums) note by note. `Score` follows the song: intro, breakdown, the fade to black, the drop on the beat and what comes after. `Place` says where each light is. What it looks like is up to you.

It also has solids to cut through the frame: `slab`, `ball`, `box`, `tube`, `cone` and `donut` give each light's distance to a surface, negative inside. `turned` moves and turns them. `inside` lights the solid with a hard side and `skin` only its outline. `max(a, b)` is where two solids meet. `Walkers` are dots that walk along the edges and pick a way at each corner.

```python
from cube_dance import songkit as kit
block = kit.turned(f.cube.xyz, yaw=f.t)
rgb += kit.inside(np.maximum(kit.box(block), kit.ball(f.cube.xyz, 1.4)))[:, None] * f.colour["hot"]
```

The [songs](../songs) folder has one program for each song of a real set. Check a folder of them on your computer, without any music files, with:

```bash
uv run python -m cube_dance.songcheck songs
```

## Reading the song that's playing

`f.track` describes the song on the deck the audience is hearing. It is `None` in the browser, without PRO DJ LINK, when no deck is on air, and while the live input is silent. **Always check for `None`** and make the visual work without it. Text fields are empty when the DJ's library doesn't have them.

| Input | Meaning |
| --- | --- |
| `title`, `artist`, `album`, `genre`, `key`, `label`, `comment`, `year` | From the DJ's library. `comment` is a good place for a DJ to leave a note for the lights. |
| `id` | Changes when a different track is loaded. Store it in `f.state` to notice a new song. |
| `bpm`, `rate` | Tempo now, and playback speed where 1.0 is normal pitch. |
| `elapsed`, `remaining`, `duration`, `progress` | Position in the track in track seconds, and 0–1. |
| `bar`, `beat`, `next_bar_in`, `next_beat_in` | From the track's own beat grid. |
| `phrase`, `next_phrase`, `next_phrase_in`, `phrase_progress`, `in_fill` | rekordbox's phrase analysis. A phrase has `name` ("Chorus 1"), `kind` ("chorus"), `time` and `end`. Kinds are intro, verse, bridge, up, down, chorus and outro. |
| `mood` | rekordbox's "high", "mid" or "low", or empty. It decides which phrase kinds are used: up, down and chorus for high, verse, bridge and chorus for the others. |
| `cues`, `next_cue`, `next_cue_in` | Hot cues, memory points and saved loops, each with `time`, `name`, `hot` ("A"–"H" or empty), `colour` and `loop_end`. |

Everything ending in `_in` is real seconds from now, or `None` when there is nothing ahead or it isn't known. A DJ can loop, jump or mix out before it arrives. While two decks are on air, `f.track` stays with the one that was there first.

**Prepare with the track and fire from the sound.** The deck data can be late or wrong, so never flash because a phrase or cue time was reached. Arm the effect and wait for a kick in `f.audio.events`.

```python
def render(f, rgb):
    near = f.track.next_phrase_in if f.track else None
    if near is not None and near < 4 and f.track.next_phrase.kind == "chorus":
        f.state["armed"] = f.t
    hit = any(e.kind == "kick" for e in f.audio.events or ())
    if hit and f.t - f.state.pop("armed", -9) < 5 and (near is None or near > 4):
        ...  # the chorus has landed, and we heard it
```

[Phrases](../examples/phrases.py) is a complete example. Through Beat Link Trigger only the title, artist, genre, key, album, label, mood, position and the current and next phrase are available. Phrases need the track to have been analysed for them in rekordbox.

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

Choose **Submit visual** and enter your name or DJ alias. **Publish Python for review** puts your full Python file, including comments, in a public GitHub pull request immediately. Remove secrets and personal details before publishing. Studio keeps the title, credit and song fields in the event library. Keep the receipt number. Anyone with the event passphrase can review the title, credit, Python and song preference under **Library**. To change it, keep editing and submit the new version. Submission doesn’t start playback or schedule a song. **Download .py** still saves a copy with the song preference in a comment.

## Optional MCP connection

If you already use a remote MCP connector, choose **Connection → Optional MCP connector**. Use Streamable HTTP with no login. Choose **Create pairing code** and **Copy pairing message**. Send the message in your connected chat. The eight-character code works once.

For MCP clients, call `pair_studio` once, keep the returned key private and call `read_studio`. Pass the full draft and the revision you read to `update_visual`. If a write conflicts, re-read and reconcile with the artist. Read the automatic preview result. A null preview means it hasn’t reported a result yet. Before using `submit_visual` or the live `submit` action, confirm the artist approves posting this exact Python revision publicly on GitHub and confirm their credit. Only then send `publicSource:true`.

See the [organiser and development guide](../studio/README.md) for the submission library.

Start with deck 1. Raise the matching fader if you choose a silent deck. Try your own track from the DJ booth with **E**.

**Only run unpaired Python you’ve reviewed and trust.** This applies to the checker, manual editor and saved effects. A file can run arbitrary code or stall the show. The host tries two frames before swapping and handles exceptions during playback. Live AI updates and the Paste code button use the isolated player. Keep imports, setup and drawing free of external side effects. Setup can run more than once.

## Manual fallback for assistants without web requests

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
| `f.track` | The song on the deck being heard, or `None`. See [Reading the song that's playing](#reading-the-song-thats-playing). |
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
- Slots you leave empty are filled for you, so every program has four knobs and four pads to play. Knobs: `colour` turns every colour round the wheel, `power` is dimmer or brighter, `trails` makes light linger, and `pump` breathes with the beat. Pads: `flash`, `ring`, and `spin` and `sparks` for as long as they're held. They work on the finished picture and change nothing until they're used, and your program never sees them. Yours come first, so declare your own if you want something better.
- The second pad argument names the default swatch for feedback. Override it each frame with `f.light("reverse", f.colour["water"], 0.2 + 0.8 * f.audio.beat)`. This can show progress independently of the light sent to the cube.

Study [Snake](../cube_dance/presets/snake.py) for routes, [Impulse](../cube_dance/presets/impulse.py) for launching waves, [Cymatics](../cube_dance/presets/cymatics.py) for mode selection and [Countdown](../cube_dance/presets/countdown.py) for a pad that shows time. Legacy `build(engine)` presets and `Effect` classes still load. On older presets colour assignment changes trigger feedback only.

## Operating the F1

Each column plays one deck. Select it with the bottom button, mix with its fader and shape it with the knobs. In Colour mode pick a target across the top, then press any of the 12 colours below. Turn the encoder for more targets. Return to Play to perform. QUANT queues hits to a kick or phase wrap with a 0.6 second fallback. Holds and colour changes are immediate.

Plug a real F1 into the computer and it works by itself, lights included: no Native Instruments software, and you can plug it in or out at any time. The Terminal says `[f1] Traktor Kontrol F1 connected`. Close Traktor and Controller Editor first, as they use it too. Nothing jumps when it connects. A fader takes over as soon as you move it, and a knob once it reaches the value on screen.

The browser uses the virtual controller. An F1 in MIDI mode also works, through Controller Editor with the following **custom** assignments. That way hasn't been tried on real hardware.

| Control | Input on channel 1 |
| --- | --- |
| Knobs, faders, relative encoder | CC 0–3, CC 4–7, CC 8 (1 or 127) |
| Pads, top left to bottom right | Gate notes 0–15, or gate CC 16–31 detected on input |
| Deck selectors | Notes 16–19 |
| SYNC, QUANT, CAPTURE, SHIFT, REVERSE, TYPE, SIZE, BROWSE | Notes 20–27 in order. Hold TYPE for colour selection, tap for mono. |

Set pad LEDs to **For MIDI In** with **HSB** colour mode. For device 1 the host sends changed hue, saturation and brightness values on channels 1, 2 and 3 respectively at up to 20 updates per second. See the [Native Instruments Controller Editor manual, pp. 318–319](https://docs.native-instruments.com/pdf-guides/CONTROLLER_EDITOR_Manual_English.pdf#page=318).
