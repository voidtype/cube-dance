# Cube Dance

Sound-reactive LED control software and 3D simulation for a **2.6 m F34 truss cube**
used at dance-music events. The lights are primarily sound-reactive and evolve over time;
downstream mapping software (MadMapper) drives the physical pixels.

![Cube Dance running — the glowing LED truss cube with the on-screen Traktor F1 deck mixer](docs/hero.png)

*The simulator running: rainbow spectrum beams and bass-lit corners on the truss cube, with
the on-screen Traktor Kontrol F1 (press `C`) driving the 4-deck preset mixer.*

This repo is built **spec-first** with [OpenSpec](https://github.com/Fission-AI/OpenSpec)
and developed in **phases** — see [`openspec/project.md`](openspec/project.md) for the
full roadmap and the physical cube facts.

## Make your own music visualisation

Tell Claude or ChatGPT what the music should do to the cube. Give it the
[program guide and prompt](docs/programs.md) and [Tide](examples/tide.py).
The smallest [working file](examples/bands.py) is just a version and a draw function.
You can paint every LED freely or use helpers for the posts, edges and corners.

Over 2,000 songs have a show of their own. [Search them all](docs/shows.csv), or see [our favourites](docs/favourite-shows.md).
After adding shows, rebuild the list with `python tools/index_shows.py`.

Drag a trusted Python file onto the [desktop browser preview](https://voidtype.github.io/cube-dance/play/)
or run it locally with demo audio. Only run code you've reviewed. The checker also executes Python.

```sh
uv run python -m cube_dance.check_program examples/tide.py
uv run cube-dance --program examples/tide.py
```

Open the F1 with **C** on desktop. Each column is a lighting deck. Try **Colour**,
select a swatch in the top row and give it a new colour with the lower three rows.

## Practise without CDJs

Simple CDJ is a separate app with two decks that play from the rekordbox library on this computer. It sends
Cube Dance the sound and the same Pro DJ Link messages as two CDJ-3000s, so the lights follow it exactly as they
do real players. The library is only read, and nothing leaves this computer.

Double-click `Simple CDJ.command` to open both, or start them yourself:

```bash
uv run cube-dance --cdj
uv run --extra rekordbox simple-cdj
```

Drag a song from the list onto a deck, or double-click it to load the free one. The list starts with the songs that have
a look of their own, marked `*`. Click the search box or press **L** and type to find any other; **Up**, **Down** and **Enter** work too.
Your playlists are down the left: click one to open it, and typing finds playlists by name as well. The number
beside each is how many of its songs have a look of their own, like `91/98`, and turns green when they all do. Smart playlists aren't listed.
**1** and **2** play or pause deck A and B. **Left** and **Right** jump four
beats on the deck you touched last (sixteen with **Shift**), and **Y** syncs it to the other one. Grab the
top waveform to drag or scratch it, and click the lower one to seek. Hot cues from rekordbox are on A to H. **CUE** goes back to the cue
point, or sets it while paused. Key lock is on, like MASTER TEMPO on a CDJ, so a song keeps its pitch when its tempo changes:
**K** or the **Key** button turns it off and on for a deck.

Click **Automix** (or press **A**) at any time and it takes over from whatever is playing. It picks songs from the open
playlist, close in tempo and in key where it can, and brings each one in beat-matched without its bass, so its drop lands as
the last song leaves and the lights change with it. A song you load on the free deck goes next. Click it again, or move the
crossfader, to take the decks back. `simple-cdj --automix "My playlist"` starts that way.

To test Pro DJ Link over a real network, run Simple CDJ on one computer and Cube Dance on another:

```bash
uv run --extra rekordbox simple-cdj --network    # where the music is: it prints its address
uv run cube-dance --cdj 192.168.1.20            # where the lights are, with that address
```

It then behaves as real players do: it broadcasts its beats and positions, and sends its status only to a Cube Dance that has
announced itself. `--live --dj-link-udp --dj-link-announce`, as on the night, sees the decks too, but takes its sound from
your audio input. The sound goes unencrypted to any Cube Dance that joins, so use a network you trust, preferably by cable.
Don't use it with real players on the network, and quit rekordbox first. It doesn't copy how players agree on their numbers.

## Two-track audio mixer

Run `uv run cube-dance --mix` to start the desktop mixer with the local showcase
tracks, or demo beats if the audio files are unavailable. For your own music run
`uv run cube-dance --mix first.flac second.wav`. A starts playing, B is cued,
and the crossfader starts at A. Use `--mute` to rehearse silently.

Use the waveforms to seek. Each player has play/pause, cue to the beginning,
level, low cut and ±12% tempo with pitch change. The players loop. Press **K**
to pause or resume the mix, **J** to return both tracks to the start, and **C**
to switch between the mixer and the F1 lighting controls. The stereo output
drives the lighting analysis and recording. This mode uses local files and
leaves live inputs and external DJ hardware alone.

In the [browser](https://voidtype.github.io/cube-dance/play/), press **E** to
enter or leave the booth. Load a file on either side or use the bundled tracks.

## Pioneer PRO DJ LINK display

On the configured development Mac, connect the player to the Mac's Ethernet network,
load a rekordbox-analyzed track, and double-click [Start Cube Live](tools/prolink_lab/Start%20Cube%20Live.command).
It runs the receiver and listens on the default mono input. Click a deck waveform
to toggle scrolling detail independently. Missing track metadata and waveforms
stay unavailable until the equipment supplies them. See [hardware setup](tools/prolink_lab/README.md)
for input selection, simulator limitations and troubleshooting.

Below the waveform, Cube displays available genre, key, release, date and
rekordbox mood. **PHRASE** follows the playhead. **NEXT @0:44** means the next
phrase starts 44 seconds into the recording. A dash indicates a missing field.
Mood and phrase names are supplied labels. Cube makes no energy or drop predictions.

Preview the desktop panel with two simulated players and a repeating crossfade.

```bash
uv run cube-dance --demo --dj-link-demo
```

For a network test on the configured development Mac, see the
[two-player Lumi VM setup](tools/prolink_lab/README.md). It sends PRO DJ LINK
packets to a Beat Link Trigger receiver on the host.

For a separate Beat Link Trigger installation, connect to the players' PRO DJ LINK network.
Run [Beat Link Trigger](https://github.com/Deep-Symmetry/beat-link-trigger/releases)
on the same computer, go online, then open **Network → OBS Overlay Web Server**
and check **Run**. Leave the port at 17081 or supply your port after
`--dj-link`. OBS itself is optional.

```bash
uv run cube-dance --live --dj-link
```

Or read the players directly, without Beat Link Trigger. Close it first, because
only one program can use the LINK ports. This shows playback, tempo, beats and on-air
state. Times appear when the player sends its position, as a CDJ-3000 does. Titles and
waveforms come from the players themselves. This is tested against simulated players
only, not real CDJs. Players before the CDJ-3000 give titles only when another deck
on the network has its track loaded from somewhere else. Otherwise use Beat Link Trigger.

```bash
uv run cube-dance --live --dj-link-udp                       # listen only
uv run cube-dance --live --dj-link-udp --dj-link-announce    # real CDJs
```

**Autopilot** is on when the app starts. Each new song gets the look made for it (the [songs](songs) folder has over 2,000,
listed in [docs/shows.csv](docs/shows.csv)), or else one for [its genre](docs/programs.md#programs-for-genres). It has channel 1, and
fades channels 2, 3 and 4 down when a song changes. You can bring them back up to play with until the next song, or
switch off **Turn others down** under Autopilot in the menu. `O` turns autopilot off and on, and `--no-autopilot` starts without it. Add
`--match-tolerance 0-1` to set how loosely a song may match ([how it works](docs/programs.md#programs-for-one-song)).
Add `--track-controls looks.json` to save a look per track. Press `B` while a track plays on
air to save the current presets, faders and knobs for it, or `Shift+B` to save them for its
genre. A song's own look wins over its genre's. They come back when that track, or
another edit of it, next plays on air. This needs a mixer that reports which decks are on air.
In a mix the old song keeps the lights until its fader is down. Press MASTER on the other deck, once it's on air, to hand them over sooner.

To pick a song's look by hand, press `F`, type part of its title or artist and press `Enter`. It loads on
the selected deck and works without any decks. After trying another look, `G` or
`BROWSE` twice on the F1 goes back to the one for the song that's playing.

The decks take one line each at the bottom left. Click it, or press `I`, for waveforms and tags. It opens by itself when a
deck needs something from you.

### Profiles: your own looks

Press `L` to choose whose looks play. **+ New** makes a profile, such as `evan`. Then pick a genre, or the song that's
playing, and click looks to add them in the order you prefer. Each new song gets the next look in its list, never the one
that's already showing. **Anything else** covers songs without a genre, which otherwise go by their tempo. Whatever you leave alone keeps the usual looks.

A song with a look of its own gets a **MAPPED** tag as soon as it's on a deck, and a message when its look comes up.

A profile is a folder, `profiles/evan`. Copy it to another computer to have everything there:

- `programs/` is for your own programs. They show up in the pop-up, and one with a [`SONG`](docs/programs.md#programs-for-one-song)
  loads for that song before anyone else's.
- `saved.json` keeps the looks you save with `B`, and `profile.json` your choices from the pop-up.

The last profile used comes back next time. `--profile evan` picks one at the start. For each song Cube Dance goes by your choice for
that song, a look saved with `B`, your own program for it, the program in `songs`, then the order for its genre.

The live sound is always the master. LINK data can arrive late or not at all, so use lookahead
only to get ready, and fire from the sound itself (`f.audio.bass`, `f.audio.events`). If the
input goes silent for 2 seconds, lookahead and saved looks stop until sound returns.

Programs can look ahead in the on-air track with `f.is_quiet()`, `f.is_riser()`, `f.is_drop(4)`
and `f.drop_in(16)`, which gives the seconds until the next drop or `None`. Without a LINK
waveform they return `False` or `None`.

Real CDJs send their play state only to devices that announce themselves, so use
`--dj-link-announce` with them. On a computer with several networks, add
`--dj-link-bind` with this computer's address on the CDJ network.

The bottom-left panel shows each loaded player's title, artist, effective BPM,
playback state, elapsed and remaining time, and full-track waveform when
available. **H** hides the navigation help while leaving the panel visible.
The panel is excluded from MP4 recordings. **SIMULATED** marks the built-in
demo and Beat Link Trigger's offline sample players.

**PLAYING** describes the transport. **ON AIR** means the mixer reports that
the channel is open. Both decks can be on air during a mix. **AIR ?** means
the routing is unknown. Reliable status requires a compatible, configured
mixer and matching player/channel numbers. A cued track can be on an open
channel without producing sound.

The viewer polls the [local overlay server](https://blt-guide.deepsymmetry.org/beat-link-trigger/8.0.0/ObsOverlay.html)
in the background. Check [the player data](http://127.0.0.1:17081/params.json)
if tracks are missing. The display retries automatically after a disconnect.
Lighting still follows the selected audio source and existing visual controls.

## Status: Phase 6 — live audio input

Drive the whole show off **real-time sound** (the DJ's output / a line-in / a mic) instead of
a file — the analysis was streaming from day one, so the live input drops in behind the same
window-at-the-playhead contract.

```bash
uv run cube-dance --list-audio-inputs                 # see your input devices
uv run cube-dance --live                               # default input
uv run cube-dance --live --input-device "Volt"         # pick a device (name or index)
uv run cube-dance --input-test --input-device "Volt 1" --input-mono  # check line input 1
uv run cube-dance --live --input-device "Volt 1" --input-mono --dj-link
uv run cube-dance --live --input-gain 1.5              # boost a quiet line
```

- For a live rig, send a copy of the post-fader mix to the interface and keep the PA
  independent of Cube. `--input-mono` feeds input 1 to both analysis channels. The
  input test reports peak and overflow count. Live onset timing follows captured
  sample counts. PRO DJ LINK supplies the optional deck display independently.
- If a device disappears, the HUD shows **RETRYING INPUT** or **RETRYING OUTPUT**.
  Reconnect it without restarting Cube. A named input waits for that selection.
  A numbered input is matched by name and audio backend if its index changes.
  Live analysis clears old samples and beat confidence on disconnect. File and
  demo playback keep time silently until the default output starts again. If
  the system switches to another working default, it stays there until that
  stream stops or you restart Cube.
- Captures into a rolling ring buffer on a background thread (non-blocking; degrades to
  silence if no device). Presented as **stereo** (mono inputs are duplicated) so the L/R
  features work. The HUD shows a **LIVE** indicator and elapsed time — no transport (you
  can't seek a live feed), and it never "ends".
- On macOS the first run may ask for **microphone permission**; a virtual loopback (e.g.
  *Background Music*) or an interface input (e.g. *Volt*) captures the music without a mic.
- Recording (`V`) in live mode now **captures the live input audio** and muxes it into
  the clip (the recorder taps the input stream while recording).

## Status: Phase 5 — the F1 as a performance instrument

The F1 becomes the live instrument. The default visual is a **4-deck mixer**: a preset
"plays" on each channel and **the fader is that channel's volume** — blend presets live like
a VJ mixer, then perform on top with per-channel pad triggers and per-preset knobs.

- **Faders = channel volumes.** Desktop channels 1–4 default to `atlas`, `punchy`, `minimal`,
  `strobe` (only channel 1 up at launch). Push a fader to fade its preset in.
- **58 presets to load on any channel.** A second batch (`docs/effect-ideas-2.md`) adds 10
  grounded in famous visualisations — **`scope`** (oscilloscope/Lissajous, the waveform draws
  the shape), **`waterfall`** (falling spectrogram), **`feedback`** (MilkDrop spirals),
  **`radial`** (Monstercat EQ), **`magneto`** (iTunes particle bloom), **`cymatics`** (Chladni
  nodes), **`tunnel`**, **`larson`** (Knight Rider sweep), **`blinder`** (festival strobe),
  **`panels`** (pyramid chevrons) — and 10 truss-aware: **`beambars`**, **`lacingwave`**,
  **`impulse`**, **`facespin`**, **`barberpole`**, **`build`**, **`rings`**, **`drip`**,
  **`diagonal`**, **`modal`**. Earlier batch:
- The four mixer-friendly ones above, plus six
  wilder, stylistically distinct ones (**`inferno`** fire, **`matrix`** digital rain,
  **`plasma`** colour field, **`siren`** alarm strobe, **`spiral`** growing double-helix,
  **`vortex`** black hole), **plus 20 more 3-D effects** (all of `docs/effect-ideas.md`, now
  implemented): cellular automata (**`life`**), reaction-diffusion (**`reaction`**), boids
  (**`flock`**), DLA (**`crystal`**), fractals (**`clouds`**, **`menger`**, **`bulb`**),
  geometric (**`slice`**, **`sphere`**, **`knot`**, **`icosa`**), structure-aware
  (**`snake`** edge-walk, **`lacing`** corner triangles, **`arc`** edge-lightning,
  **`current`**, **`sun`** normal-shading), and physical (**`ripple`**, **`aurora`**,
  **`accretion`**, **`dipole`**).
- **Programmable pads.** Fire an effect, hold a wash, toggle a second snake or
  choose a cymatics mode. Programs can show progress and timing on the pads.

See [`docs/effect-ideas.md`](docs/effect-ideas.md) for the design brainstorm + self-critique
behind those 20 effects (now all implemented in `visuals/engine/effects.py`).
- **Knob soft-takeover.** Each channel keeps its own knob values; switching channels never
  jumps a param. A knob re-takes control only once you turn it *through* the channel's stored
  value (the panel's needle shows the setting in use, and a blue dot where the knob is) — so it
  behaves correctly on a real F1 whose knobs can't move.
- **Colour mode.** Change one named colour at a time on the selected deck.
  Older presets expose their trigger colours for feedback.
- **Knobs = the selected channel's preset params** (e.g. `deep`'s *bright / colour / evolve /
  width*), with the preset's labels + defaults.
- **Channel select + preset.** Click a **bottom-row** button to select that channel, then
  **drag (or scroll) the browse encoder** to cycle its preset (shown on the 7-seg display);
  `N` cycles it too.
- **`QUANT`** snaps pad triggers to the beat; **`SYNC`** pulses the whole rig on the beat;
  **`TYPE`** mono/stark, **`SHIFT`** freeze, **`REVERSE`** reverse drift, **`SIZE`** fatten,
  **`CAPTURE`** blackout, **`BROWSE`** reset the channel's knobs.

```bash
uv run cube-dance --audio track.wav     # C for the F1; faders mix, pads trigger, knobs shape
```

<details>
<summary><b>Full F1 control map</b> (click to expand)</summary>

| Control | Role |
| --- | --- |
| **Fader 1–4** | Channel/deck **volume** — fade each preset in/out of the blend. |
| **Pads (4×4)** | **Column = channel**, four actions per deck with live colour feedback. See the [F1 mapping](docs/programs.md#operating-the-f1). |
| **Knob 1–4** | The **selected** channel's preset **params**: `intensity`, `hue/colour`, `evolve` (drift speed), `space`/size. Labels + defaults come from the preset. |
| **Bottom row 1–4** | **Channel select** — pick which channel the knobs + encoder act on (lit = selected). |
| **Browse encoder + display** | Cycle the **selected channel's preset**; the 7-seg shows its index. (`N` on the keyboard does the same.) |
| **QUANT** | Quantise pad triggers to the detected beat (fires on the next beat, ≤0.6 s fallback). |
| **SYNC** | Pulse the whole rig brighter on each detected kick. |
| **TYPE** | Tap for mono. Hold on hardware to assign colours. |
| **SHIFT** | Freeze the evolving palette. |
| **REVERSE** | Reverse the colour-drift direction. |
| **SIZE** | Fatten moving / sparkle elements. |
| **CAPTURE** | Blackout (kill output). |
| **BROWSE** | Reset the selected channel's knobs to the preset defaults. Twice quickly: back to the look for the song that's playing. |

A real F1 plugged in over USB works by itself, with no Native Instruments software. See
[Operating the F1](docs/programs.md#operating-the-f1).

**Legacy preset controls** — a preset module declares its knobs and pad triggers
(arbitrary factories that return a transient `Element`):

```python
from ..visuals.engine.element import Knob, Trigger
from ..visuals.engine.elements import ColorStab, RiserSweep

KNOBS = [Knob("bright", "intensity", 0.6), Knob("colour", "hue", 0.5),
         Knob("evolve", "speed", 0.35), Knob("width", "space", 0.5)]

TRIGGERS = [
    Trigger("stab",  (255, 170, 60), lambda m, s, c: ColorStab(m, c, gain=s, release=0.35)),
    Trigger("build", (255, 90, 40),  lambda m, s, c: RiserSweep(m, c, dur=1.6, gain=0.9 * s)),
]
```

</details>

## Status: Phase 4 — evolving visual engine (event-driven, preset-authored)

The default `spectrum` visual is now a **layered element engine** fed by **classified
musical events**, not just raw bands:

- **Event detection** (streaming, heuristic): per-band spectral-flux onsets → classify
  **kick / hat / snare / perc**; sustained bass stays the continuous stream (kick-vs-bass by
  attack). The beat comes from the deck when
  PRO DJ LINK is connected, checked against the sound, and from the sound otherwise.
- **Elements** subscribe to events + features and composite: `BassCorners`, `SpectrumBeams`,
  `KickPulse`, `HatSparkle`, `Sweep`, `Chase`, `AmbientWash`, with LFO/envelope/evolver
  modulators.
- **Evolution + composition awareness**: energy/onset-density tracking + an **accelerating**
  hue drift so a set keeps changing.
- **Python presets** author the look: `presets/<name>.py` with `build(engine)`. Pick with
  `--preset deep|punchy`; press **`N`** to cycle live.

```bash
uv run cube-dance --audio track.wav --preset punchy   # then N to cycle presets
```

## Status: Phase 3 — F1 control

Press **`C`** for an on-screen **Traktor Kontrol F1** in the right quarter (mouse is freed
and camera movement freezes while it's up). Its **knobs and faders are click-drag** (VST
style), **buttons are grey and light when clicked**, a **7-segment display** shows the
focused deck's preset, and the **browse encoder** (scroll over it) changes it. The control
roles are defined in **Phase 5** above (faders = deck volumes, knobs = global modulators).
A real F1 plugged in over USB does the same, with its lights following.

## Status: Phase 2 — cube-aware, dynamic & stereo

Load an audio file (or the built-in demo beat) and the cube reacts **spatially and
musically**:

- **Corners ← bass**, split **left/right** by stereo channel.
- **Beams ← the spectrum**: frequency runs *along* each beam (low→high), and beams
  **lateralise by stereo** — content panned left lights the left beams, right the right.
- **Dynamic auto-levelling**: each band adapts to the track (so any mix looks good) while
  **quiet passages exponentially hide** and loud ones pop. Analysis is **streaming** (a
  short window at the playhead — no precompute, instant load, and ready for live input).
- **Colours evolve and accelerate** over a set, per frequency.

Audio plays out loud, synced to the visuals; the device opens in the background so the
window appears instantly. With no audio it falls back to the Phase 0 placeholder.

```bash
uv run cube-dance --demo                       # synthetic beat, no file needed
uv run cube-dance --audio track.wav            # your own file (WAV/FLAC/AIFF/OGG)
uv run cube-dance --audio track.wav --visual vu    # the simple Phase-1 VU meter instead
uv run cube-dance --audio track.wav --mute     # visuals only, no sound
```

`--visual`: `auto` (default — cube-aware "spectrum" with audio), `spectrum`, or `vu`.
Transport: **`K`** play/pause · **`J`** restart (shown in the on-screen help).

### Record a clip to share

Press **`V`** to start/stop recording (or pass `--record` to start at launch and stop on
quit). It captures the live window — your camera moves and all — to a **Facebook-ready
MP4** (H.264 + AAC, `+faststart`) and muxes the audio that played. The on-screen help/REC
overlay is **not** in the clip. Files land in `recordings/cube-<timestamp>.mp4`.

```bash
uv run cube-dance --demo --record           # auto-record from launch
uv run cube-dance --audio track.wav         # then press V to start/stop
uv run cube-dance --demo --record-fps 60 --record-dir ~/Desktop
```

The audio is muxed even with `--mute` (so the clip has sound); with no audio source the
clip is video-only. Needs `ffmpeg` (uses your system one, or the bundled `imageio-ffmpeg`).

### The cube (Phase 0 foundation)

An explorable native 3D simulation of the cube with a dense, abstract LED representation:

- **12 edge beams**, each lit with **2 rows per visible face** (the truss chords) — so
  top/vertical edges show ~3 parallel rows; the **base edges** light only their outward
  vertical face (ground-/up-facing rows are skipped, as they'd be invisible or stepped on).
- **8 corner cubes** lit on their **edges** (the glowing ⊠ outline) plus **X-panels** —
  denser, and a deliberate visual feature.
- A **dull-aluminium F34 truss** beneath the LEDs — the 4 chords per beam (the LED rows
  sit on them), diagonal lacing (the triangles) on the visible faces, and corner-cube
  frames. Shaded as metal that reacts to light. Toggle with `--no-truss`.
- The desktop viewer opens at crowd height. Panel colours spill into the low mist
  and onto the ground. This shading leaves the LED output unchanged. Hide the
  hillside with `--no-floor`, the gum trees and scrub with `--no-bushes`, or the
  speaker rig with `--no-speakers`.
- A single `(N, 3)` RGB **color buffer** is the hand-off contract every later phase writes.
- A placeholder, non-audio test pattern (edge sweep + corner pulse) animates the buffer
  so you can see the pixels light up. (Phase 1 replaces it with audio.)

The viewer now shows the real cube by default (11,236 LEDs, clad panels, stage and
speakers; see "The real cube" below). The density flags bring back this older model.

## Requirements

- **Python 3.12+** and [**uv**](https://docs.astral.sh/uv/).
- A desktop GPU. On macOS it uses OpenGL 4.1 (via Metal) through the **glfw** backend.

## Run

```bash
uv run cube-dance              # launch the interactive viewer
uv run cube-dance --selftest   # headless data-path check (no window)
```

Options:

```bash
uv run cube-dance --edge-density 144 --corner-density 200   # older idealised model
uv run cube-dance --no-floor --no-speakers --no-bushes      # hide scenery
```

### Navigating the scene

There are **two navigation modes** — press **`Tab`** to switch. The active mode and its
controls are always shown in the on-screen help (toggle with **`H`**).

**Menu.** Click **Menu** at the top left for everything below, with each one's key beside it. `H` hides the
button and shows it again.

**Fly mode** (like an FPS) — **default** (the mouse is captured for look; press `Tab` for
orbit):

| Input            | Action            |
| ---------------- | ----------------- |
| Mouse            | look              |
| `W` `A` `S` `D`  | move              |
| `Space` / `E`    | up                |
| `Ctrl` / `Q`     | down              |
| `Shift` (hold)   | move faster       |
| Scroll           | adjust move speed |

**Orbit mode** (like a 3D editor / Blender) — press `Tab` to enter:

| Input                           | Action |
| ------------------------------- | ------ |
| Left-drag                       | orbit around the cube |
| Shift-drag / right- or mid-drag | pan    |
| Scroll                          | zoom   |

**Always available:** `R` reset view · `V` record clip · `C` F1 controls · `N` cycle the
focused deck's preset · `O` autopilot · `F` find a song's look · `G` back to the playing song's look · `U` hide everything but the cube · `H` hide or show the menu · `0` blackout · `Esc` leave full screen, or twice to quit.
With audio: `K` play/pause · `J` restart. With no audio: `P` pause/resume the placeholder
pattern.

moderngl-window flags pass through, e.g. `uv run cube-dance --window glfw --vsync True`.

## The real cube: LEDs, wiring and stage

Both previews show two KW153 mains hung from arms on either side of the cube, turned in
a little, with two KS118 subs side by side on the stage under the DJ table. Two more KW153s face the DJ from telescoping tripods with shot bags
on the ground beside the cube. Two players and a mixer sit on a level table on the
stage. The table dimensions, tripod positions and heights are visual estimates in
`[booth]`. This scenery has no effect on audio routing or LED output.

| front | back |
|---|---|
| ![Front view of the cube in the desktop app](docs/cube-front.png) | ![Back view of the cube in the desktop app](docs/cube-back.png) |

Two config files describe the physical rig. The hardware model, the DMX output and
the web preview read them at startup, so changes need no code.

| file | what it holds |
|---|---|
| `cube_dance/hardware/fixture_map.toml` | LED strips, clad faces, colour order, universes, controller outputs |
| `cube_dance/stage.toml` | stage, DJ booth, KW153 mains and foldbacks, KS118 pair |

The cube has **11,236 LEDs**: 80 long strips x 113 on the beams and columns, plus 18
corner faces x 122 (four sides of 18 and two diagonals of 25). Check any edit with:

```bash
uv run python -m cube_dance.hardware.mapping
```

It prints LED counts per section and lists address clashes, strips on no output, and
other mistakes. It exits non-zero on errors.

### Changing the wiring

All of this is in `fixture_map.toml`:

| to change | edit |
|---|---|
| Colour order (`GRB`, `BGR`...) | `[output] color_order` |
| RGBW strips | `color_order = "GRBW"`, `white = "min"` or `"off"`, and `addressing = "chain"` |
| Universes, start addresses, controller outputs | `addressing = "chain"`, then one `[[output.chain]]` per output |
| LEDs per long strip | `led_count` on the long-strip `[[rule]]`s |
| A clad or bare face | `clad` in `[vertices]` (corners), `[cladding]` (beams and columns) |
| Which corner is which | `corner` in `[vertices]` |
| Strip positions on a corner face | `[corner_layout]` |
| One odd strip | a `[[fixture]]` with any of `enabled`, `reverse`, `universe`, `start_channel`, `led_count`, `color_order` |

`addressing = "file"` (the default) uses the start addresses in Luke's MadMapper file.
That file leaves room for 119 LEDs per long strip, so 113-LED strips leave 6 slots
unused at the end of each. `addressing = "chain"` ignores those addresses and packs
strips back-to-back. Name patterns expand in the MadMapper file's order:

```toml
[output]
color_order = "GRB"
addressing = "chain"

[[output.chain]]
name = "PixLite output 1"
universe = 0
channel = 1
fixtures = ["*-1"]          # everything numbered 1: corner, bottom beam, column

[[output.chain]]
name = "PixLite output 2"
universe = 10
fixtures = ["*-2"]
```

A pixel never spans two universes unless `split_pixels = true`. That matches
MadMapper: 170 RGB pixels per universe, last two channels unused.

### Mapping the real strips

Mapping mode finds out where each strip really is, and which way round it runs:

```bash
uv run --no-sync cube-dance --sacn --led-brightness 0.3 --map-strips
```

`Y`, or **Map the strips** in the menu, opens it while Cube Dance is running. It only lights the cube if you started with
`--sacn` or `--artnet`.

1. One strip lights up on the real cube, red at its start and green at its finish. A white dot runs from start to finish.
2. Click that strip on the 3D cube. Drag to turn it and scroll to zoom. FRONT is the crowd's side.
3. The same colours show there, with **Next**, **Flip** and **Cancel** beside it. If the dot runs the other way on the real
   cube, click **Flip**. If it's the wrong strip, click **Cancel**. Then **Next** lights the next one.

`Enter` is next (or skip), `F` flip, `Backspace` cancel and `Left` goes back. Strips that are done turn blue: click one to look at it
again. If red and green are swapped, trust the dot and correct `color_order`.

Every click is saved in `strip_map.json`, beside `fixture_map.toml`, so you can stop with `Esc` and carry on later. The
show uses it straight away. Strips you haven't mapped stay where `fixture_map.toml` has them. Delete the file to start over.

A strip can only go where the number of lights is the same. If what lights up runs across two strips, or only part of one,
the start addresses are wrong: skip it and correct them in `fixture_map.toml` first.

### The LED boards

Luke's two extra boards (15 strips of 60 WS2812Bs each) lean on the far side of the fallen log behind the cube, each shining up into its own clump of trees. `T` moves them to the
ends of the speaker arms, the crowd side of the DJ's foldbacks, the ground in front of the cube, then off. `--boards truss` starts with them there. Positions and size
are in `cube_dance/stage.toml`. The size is an estimate from a photo.

They're for atmosphere and strobes, and will be on WiFi, so they keep to what a slow link can carry: a soft wash in the
cube's colours, 20 pictures a second, and a flash when the whole cube flashes, at most four a second. Every look works
with them. Nothing is sent to the real boards yet.

### The night

**Before leaving home, with internet:** run `uv sync` after any update, then start the show once.

**Decks.** CDJ-3000s on firmware 3.64 work, but each one has to accept this computer first. Start Cube Dance with
`--dj-link-announce`, press SOURCE on the deck, and allow the unencrypted (insecure) connection for cube-dance. The app reminds you on
screen and in the Terminal for each deck that still needs it. Do it on
every deck, and check again after restarting Cube Dance. Until then the panel shows only the tempo, song programs don't
load, and the lights follow the sound. 3.64 can't be downgraded, and AlphaTheta
[withdrew it](https://alphatheta.com/en/information/important-notice-second-update-on-our-response-to-the-pro-dj-link-vulnerability/)
because tracks didn't load in some setups, so leave decks on older versions as they are. Set the decks to players 1-4,
matching their mixer channels.

**Network with no router.** Turn Wi-Fi off. Give the laptop's Ethernet port the fixed address `169.254.10.1`, mask
`255.255.0.0`, and the LED controller `169.254.10.2` with the same mask. Leave the decks and mixer on automatic, and
check with `ping 169.254.10.2`. Try this at home with the real controller first.

**First light.** Cube Dance finds a PixLite controller by itself. A dim rainbow for five seconds:

```bash
uv run --no-sync cube-dance --sacn-test --led-brightness 0.2
```

With several controllers, `--list-leds` lists them, and `--sacn-test "Cube Core"` picks one by name. An address or the
hardware id works too, and `--sacn` takes the same. Without a choice it uses the only one whose outputs fit the cube, and
if it can't tell it lists them and waits. Any other make needs its address.

If the lights are one universe out, add `--sacn-universe-offset 0` or `2`. sACN has no universe 0, so the map's universes
0-70 go out as 1-71 unless you say otherwise. In the controller's settings, turn "hold last frame" off, so a dead laptop
leaves the cube dark.

**Power.** There is no limit on the light by default. `--led-max-amps` can cap it if a rig ever needs that.

**The show.** Find the sound input with `--list-audio-inputs` and check it with `--input-test --input-device "NAME"`. Then:

```bash
uv run --no-sync cube-dance --live --input-device "NAME" --dj-link-udp --dj-link-announce --dj-link-bind 169.254.10.1 --sacn
```

On a Mac, `start-the-night.command` does the same with the settings at the top of the file. It keeps the display
awake and starts the show again if it stops by itself. Keep the laptop plugged in with the lid open. On Windows, set
Screen and Sleep to Never.

While it runs:

- `0` turns the cube dark, and `0` again brings it back.
- `Esc` twice quits and turns the lights off.
- The screen says so if there is no sound, or if the LEDs aren't being sent.
- The controller can be switched on later, or change address: the show finds it again. If it stops answering, the
  Terminal and the screen say so within about 15 seconds.

Without `--sacn` or `--artnet` the show only plays on screen. Frames go out 40 times a second from their own thread, so a
stalled window or an unplugged cable doesn't stop them. `--led-brightness 0.5` dims the LEDs, and `--led-interface en7`
(Mac) keeps them off Wi-Fi.

**Checked against the real controller's settings:** all 188 strips fall inside its outputs, on universes 1-71.

**Not confirmed on the rig yet:** colour order, whether each strip starts where the map says, which vertex
number is which corner, strip directions, and the order of strips on a corner face. [Mapping mode](#mapping-the-real-strips)
settles the last three.

### Stumpy

![Stumpy, the painted stump, in the desktop app](docs/stumpy.png)

The painted stump on the dancefloor stands 5 m out from the speakers and 10 m
stage left. Move, turn or resize it under `[stump]` in `cube_dance/stage.toml`.
The clearing uses a provisional 8–13% downhill grade with uneven banks
around a level stage pad. Adjust `grade` and `bank` under `[ground]`. The tree
positions are approximate. The sand and leaf litter texture comes from the site photo.
The old mossy log behind the right speaker, the smaller snag opposite it and their
surrounding vegetation are modelled from visual references. Hide them along with the
trees using `--no-bushes`.

Stumpy was traced from one front-on photo. The sides and back are estimates.
The editable scene is `models/stumpy/stumpy.blend`; the measurements are in the
[checklist](docs/stump-guy-blender-checklist.md). To rebuild it (the photo has people in
it, so it is not in the repo):

```bash
uv run python tools/stumpy/textures.py PHOTO build/stumpy
blender -b --factory-startup --python tools/stumpy/build.py -- build/stumpy build/stumpy/out
cp build/stumpy/out/stumpy.glb build/stumpy/ground.jpg cube_dance/assets/
```

## Develop

```bash
uv run pytest        # unit tests + offscreen GPU render test (skips if no GL)
```

### Layout

```
cube_dance/
  config.py         CubeConfig — dimensions (from the SCAD), densities, scenery toggles
  geometry.py       12 edges (beam chords) + 8 corner cubes, deterministic ordering
  led_topology.py   dense LED pixels, addressing, regions -> CubeModel + color buffer
  patterns.py       placeholder test pattern (no-audio fallback)
  scenery.py        sloping ground and stage rig
  woodland.py       procedural gum trees and scrub
  deadwood.py       fallen gum, moss, snag and grass
  stage.toml/.py    stage, DJ booth, speaker arms, tripods, mains and subs
  hardware/         the real cube: fixture_map.toml, placement, ArtNet + sACN output
  truss.py          F34 truss tubes (chords + lacing + corner frames) for the metal pass
  led_mesh.py       emissive LED-strip tubes (one per run), coloured per-pixel from a texture
  audio/            file decode + live input (ring buffer), streaming analyzer + AGC,
                    event detection, transport — all behind one window_at(t, win) contract
  visuals/          VU + placeholder + params; engine/ (elements, evolution, deck mixer)
  visuals/engine/effects.py  the 20 new 3-D effect elements (sims, fractals, geometric,
                    structure-aware, physical) from docs/effect-ideas.md
  presets/          API 1 programs and legacy presets
  control/          F1 control state, control->param mapping, basic MIDI input
  render/virtual_f1.py   interactive on-screen F1 panel (knobs/faders/buttons/display/pads)
  recording.py      live-session capture -> shareable MP4 (ffmpeg)
  render/camera.py  orbit + fly cameras (numpy matrices)
  render/scene.py   ModernGL panels, bare strips and scenery
  render/*.glsl     shared LED, terrain and woodland shaders
  render/hud.py     on-screen help overlay (Pillow text -> texture)
  app.py            moderngl-window viewer (render loop, dual nav modes, input, recording)
  selftest.py       headless data-path validation
  cli.py            entrypoint (cube-dance / python -m cube_dance)
reference/whole_cube.scad   the source-of-truth OpenSCAD model
openspec/                   specs, project context, and per-phase change proposals
```

### OpenSpec workflow

Each phase is one change under `openspec/changes/`. Capabilities live in
`openspec/specs/` and accrete as changes are archived. The OpenSpec CLI needs Node ≥ 18:

```bash
openspec list                          # active changes
openspec validate <change> --strict    # validate a change
openspec show <change>                 # view proposal/specs/tasks
```
