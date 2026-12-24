# PRO DJ LINK on this Mac

## Connect a real player

Connect the Mac and a compatible player to the same PRO DJ LINK Ethernet network. Load a rekordbox-analyzed track on the deck. Double-click **Start Cube Live.command**. The launcher starts the headless Beat Link receiver and Cube, then waits for players. No VM, web browser, music library or separate Beat Link Trigger window is required. Close any other receiver using the LINK ports first.

Cube takes mono audio from the default Mac input. Select a specific interface with

```sh
.venv/bin/python tools/prolink_lab/run.py --live --input-device "Volt 1"
```

Use `--live --silent` for the deck panel alone without audio capture. Close the viewer to stop the receiver. Logs go to `~/Library/Application Support/Cube Dance/ProLink/receiver.log`.

The receiver joins with an automatically selected player number. Beat Link's MetadataFinder, CrateDigger, BeatGridFinder, WaveformFinder and TimeFinder load data from connected equipment. Click a waveform to switch just that player to scrolling detail and click again to return. The detailed view uses the player's analysis and interpolated playback time. The deck, source slot and loaded track ID must match. If the player or its source cannot provide analyzed data, Cube keeps the transport display and reports the missing data. There is no fallback to local music or sample artwork. A mixer that reports channel routing is needed for reliable on-air flags.

## Two-player Lumi simulator

Double-click **Start Cube Link.command** in Finder or run the following from the repository root.

```sh
.venv/bin/python tools/prolink_lab/run.py --check
```

The optional check exercises playback, beat and position updates, a seek, pitch changes, separate channel on-air flags and a tempo master handover. It resets to the first player before opening the Lumi controls and the desktop viewer. Close the viewer to stop the VM and receiver. Use `--no-viewer` for a terminal session and stop it with Ctrl+C.

The Mac plays the linked FLACs through the default stereo output. A player needs both **Play** and **On Air** enabled to be audible. Both channels can be audible at once. **Master** selects the tempo master and has no effect on volume. The output follows playhead jumps and pitch changes, with no key lock. For a display-only session use `--silent`.

### Reading the deck panel

The optional analysis subscription reads rekordbox song structure (PSSI) through Beat Link. **MOOD** is the track's rekordbox classification. **PHRASE** and **NEXT** use the matching beat grid. The @ time is the next original track position in minutes and seconds. It stays fixed if the DJ changes pitch. A dash means a field is unavailable. With no tags or analysis on any deck, the panel stays compact. The display works offline.

### Hear the test tracks with their rekordbox waveforms

Double-click **Start Rekordbox Rehearsal.command** or run

```sh
.venv/bin/python tools/prolink_lab/run.py --rekordbox --check
```

This explicit simulator mode uses Lumi for playback state, channel status and position. Beat Link reads the matching local rekordbox analysis files for the grid, cues, overview and scrolling detail. Deck 1 starts zoomed. Click either waveform to switch views. The audio process plays the matched tracks on the default output and sends those samples to Cube. Closing Cube also stops the VM.

Only this rehearsal mode reads embedded genre, album and date tags from the configured audio files at launch. The phrase entries and mood come from the paired rekordbox analysis. Plain Lumi has no metadata server.

The private `rehearsal.json` in the installation directory maps Lumi IDs to absolute paths of existing rekordbox `.DAT` files with matching `.EXT` files. Choose the same version of each song as in `audio.json`. Startup checks duration and tempo. Artist and title come from the simulator track profiles. This mode never edits the library and cannot be combined with `--live`. It exercises local analysis playback and the LINK transport, leaving player media retrieval for the real hardware test.

### Rehearse with a separate audio input

By default Cube receives a digital copy of the outgoing mix. To exercise the real capture path while the simulated decks play through the speakers, double-click **Start Cube Link with Yeti.command** or run

```sh
.venv/bin/python tools/prolink_lab/run.py --input-device "Yeti Stereo Microphone"
```

The deck panel still tracks the simulated players. All music analysis, beat detection and any recording you start now use the first channel of the selected device. Cube does not play the microphone back. Substitute `"Volt 1"` when you have a line feed. The app never falls back to the digital copy if that input is silent.

## Timing and audio

The playback process converts the FLACs to the device rate at load time. At normal pitch it streams consecutive samples with fixed gain and a short fade-in when a channel opens. The audio clock runs between PRO DJ LINK reports. A seek needs two distinct, consistent position reports. If LINK drops out, the local tracks keep playing at the last known speed and mix until the connection returns or the tracks finish. Stale network status disappears from the deck panel. A received pause or closed channel silences that simulated channel.

Each 512-frame stereo output block also goes to the live analyzer and recording input, timed to the device's estimated playback time. The viewer uses the deck's reported beat within the bar. Audio analysis and quantised effects follow the incoming samples in both modes. The three counters printed on close report audio underflows, missed analysis blocks and confirmed seeks.

These test tracks use estimated grids. This setup does not calibrate acoustic travel time, lighting fixtures or video display latency. A physical rig still needs a timing check at the listening position.

For a live event, skip the simulator. Take a separate post-fader mix from the sound desk into the interface. Keep the PA on its own direct feed. With the Volt 1, send a mono mix to its line input and leave direct monitoring off. Check the signal first, then run the viewer with the optional Beat Link Trigger overlay.

```sh
.venv/bin/python -m cube_dance --input-test --input-device "Volt 1" --input-mono
.venv/bin/python tools/prolink_lab/run.py --live --input-device "Volt 1"
```

This path only listens. The audio drives the effects even if all network data disappears. The deck beat marks describe each player's reported grid, which can differ from the audible mix. To check the room with a Yeti, substitute its device name and play music through the room speakers. A room mic also hears crowd noise, echoes and speaker delay.

Use `--show-vm` to see guest macOS prompts if detection stalls. If prompted for local network access, the guest sender needs permission to send deck status to the host. Keep the VM on the private host network.

## Data flow

1. Tart boots the local `cube-dance-link` macOS guest on a host-only network. The guest gets read-only access to the sender files and Java runtime. It has no library share.
2. `CubeDecks.java` loads two local track profiles using Lumi's test library method and starts Lumi's own transport, player clocks, packet sender and remote control. The simulator is silent. Its browser controls change the decks.
3. The host runs `receiver.clj` inside the Beat Link Trigger 8.0.0 JAR. It listens for device announcements, selects an available virtual player number, and reads CDJ status, beat and precise-position packets over PRO DJ LINK. The test checks the Mac's observations independently of the control API. Keep other DJ Link clients and live gear disconnected during the test.
4. The receiver uses Beat Link Trigger's status formatter and exposes the viewer's overlay endpoints on loopback port 17081. The simulator sends transport packets but lacks a player metadata server. Expect **Unknown track** and **Waveform unavailable** with Lumi. This test covers network timing and channel changes. Use the live launcher and a physical deck to verify title and waveform retrieval.

The installation lives in `~/Library/Application Support/Cube Dance/ProLink`. Logs are `vm.log`, `sender.log` and `receiver.log`. Each session gets a new private control URL. The two audio files remain on the host, outside this repository.

## Local dependencies

The live launcher uses the staged Beat Link Trigger JAR and JDK on this Mac. The remaining dependencies are for the simulator only.

- [Tart](https://github.com/openai/tart) 2.43.0 with the Sequoia base image, 2 CPUs and 4096 MiB of guest RAM.
- The original `lumi-prolink-simulator.jar` from [Lumi Simulator 0.4.1-dev-5](https://github.com/victorblanco-tech/lumi/releases/tag/prolink-simulator-v0.4.1-dev-5), staged in `guest/`. Its package-level test helpers can change between versions.
- [Beat Link Trigger 8.0.0](https://github.com/Deep-Symmetry/beat-link-trigger/releases/tag/v8.0.0) for macOS and a private Temurin 21 JDK in `jdk/`.
- `guest/tracks.json` contains ID, title, artist, BPM, duration and first downbeat in milliseconds for each test track. The simulator sender and explicit rehearsal mode read these profiles.
- `audio.json` maps those track IDs to local stereo FLAC paths. Keep the music volume mounted for playback. This file stays outside the directory shared with the guest.

The launcher loads the receiver directly from this repository. After editing the Java sender, refresh the staged classes from the repository root with

```sh
base="$HOME/Library/Application Support/Cube Dance/ProLink"
"$base/jdk/bin/javac" -cp "$base/guest/lumi-prolink-simulator.jar" -d "$base/guest" tools/prolink_lab/CubeDecks.java
```
