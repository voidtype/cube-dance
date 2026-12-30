"""Command-line entrypoint for the Cube Dance simulator (Phase 0)."""

from __future__ import annotations

import argparse
import signal
import socket
import sys

from .dj_link import DEFAULT_PORT


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cube-dance",
        description="Interactive 3D LED simulation of the truss cube (Phase 0).",
    )
    p.add_argument(
        "--selftest",
        action="store_true",
        help="Run the headless data-path self-test and exit (no window).",
    )
    p.add_argument(
        "--frames", type=int, default=120, help="Frames to advance during --selftest."
    )
    p.add_argument(
        "--edge-density",
        type=float,
        default=None,
        dest="edge_leds_per_m",
        help="Edge LEDs per metre (default 60).",
    )
    p.add_argument(
        "--corner-density",
        type=float,
        default=None,
        dest="corner_leds_per_m",
        help="Corner LEDs per metre (default 120; must exceed edge density).",
    )
    p.add_argument("--no-floor", action="store_true", help="Hide the sloping ground.")
    p.add_argument("--no-speakers", action="store_true", help="Hide the speaker scenery.")
    p.add_argument("--no-bushes", action="store_true", help="Hide the gum trees and scrub.")
    p.add_argument("--no-truss", action="store_true", help="Hide the aluminium truss structure.")
    p.add_argument(
        "--audio", type=str, default=None,
        help="Path to an audio file (WAV/FLAC/AIFF/OGG) to play as a VU meter.",
    )
    p.add_argument("--unlock-times", action="store_true", help="Prompt for the Set Times passphrase.")
    p.add_argument("--mix", nargs="*", metavar="FILE",
                   help="Open two DJ players. Supply two audio files or omit both for a demo.")
    p.add_argument("--cdj", nargs="?", const="127.0.0.1", default=None, metavar="ADDRESS",
                   help="Follow the Simple CDJ app, as if it were real players. Songs bring their own looks. "
                        "It's on this computer, or at this address if it was started with --network.")
    p.add_argument("--demo", action="store_true", help="Use a synthetic demo beat (no file needed).")
    p.add_argument("--live", action="store_true", help="Drive the visuals from a live audio input (line/mic).")
    link = p.add_mutually_exclusive_group()
    link.add_argument("--dj-link", type=_port, nargs="?", const=DEFAULT_PORT, metavar="PORT",
                      help=f"Display Pioneer decks from the local Beat Link Trigger overlay (default port {DEFAULT_PORT}).")
    link.add_argument("--dj-link-udp", action="store_true",
                      help="Display Pioneer decks directly over Pro DJ Link UDP 50000-50002 (no Beat Link Trigger).")
    link.add_argument("--dj-link-demo", action="store_true",
                      help="Preview the deck display with simulated tracks and waveforms.")
    p.add_argument("--dj-link-announce", action="store_true",
                   help="With --dj-link-udp, broadcast a passive virtual-CDJ keep-alive (needed for real CDJs).")
    p.add_argument("--dj-link-bind", default="", metavar="IP",
                   help="With --dj-link-udp, restrict reception to the /24 subnet of this local adapter IP.")
    p.add_argument("--track-controls", default=None, metavar="PATH",
                   help="JSON file storing per-track lighting controls (auto-recalled on LINK track change; press B to bind).")
    p.add_argument("--no-autopilot", action="store_true",
                   help="Don't pick a look for each song. Autopilot does that by itself; O or the menu switches it while running.")
    p.add_argument("--genre-looks", action="store_true", help="No longer needed: autopilot does this.")
    p.add_argument("--song-programs", default=None, metavar="FOLDER",
                   help="Folder of programs made for one song each (they have a SONG), if not songs in this project.")
    p.add_argument("--profile", default=None, metavar="NAME",
                   help="Whose looks to play, made if it's new. Otherwise the last one used. L changes it while running.")
    p.add_argument("--profiles", default=None, metavar="FOLDER", help="Where the profiles are (default: profiles in this project).")
    p.add_argument("--match-tolerance", type=float, default=0.5, metavar="0-1",
                   help="How loosely a song may match its program: 0 = that version only, 0.5 = remixes too, 1 = anything similar.")
    p.add_argument("--input-device", default=None, help="Live input device (name substring or index).")
    p.add_argument("--input-mono", action="store_true", help="Capture input 1 only and use it for both channels.")
    p.add_argument("--input-channels", default=None, metavar="N-N",
                   help="Which inputs of the interface to hear, e.g. 7-8. Otherwise the first two. --input-test shows them all.")
    p.add_argument("--input-gain", type=float, default=1.0, help="Live input gain multiplier (default 1.0).")
    p.add_argument("--list-audio-inputs", action="store_true", help="List available audio input devices and exit.")
    p.add_argument("--input-test", action="store_true", help="Open the live input and print the captured level for a few seconds, then exit.")
    p.add_argument("--mute", action="store_true", help="Do not play sound; drive the visuals silently.")
    p.add_argument(
        "--visual", choices=["auto", "spectrum", "vu"], default="auto",
        help="Visual: spectrum (preset-driven element engine), vu (Phase-1 meter), or auto.",
    )
    p.add_argument("--program", help="Load a trusted local Python program on deck 1. Defaults to demo audio.")
    p.add_argument("--preset", default="atlas", help="Visual preset for the element engine (e.g. atlas, deep, punchy).")
    p.add_argument(
        "--set", dest="show", default=None, metavar="NAME",
        help="Run an autonomous SHOW that performs a whole night on its own (e.g. 'dustlight', the "
             "DUSTLIGHT rave arc: dusk Arrival → Peak → Deep Trip → Sunrise). Open the F1 panel to take over.",
    )
    p.add_argument(
        "--set-minutes", dest="show_minutes", type=float, default=2.5,
        help="Compress the show's whole night into this many minutes, then loop (default 2.5).",
    )
    p.add_argument("--record", action="store_true", help="Start recording an MP4 at launch (V toggles; stops on quit).")
    p.add_argument("--record-fps", type=int, default=30, help="Recording framerate (default 30).")
    p.add_argument("--record-dir", type=str, default="recordings", help="Output folder for recordings.")
    p.add_argument(
        "--map-validate", action="store_true",
        help="Load the real-hardware fixture map + association config, print a validation report, and exit.",
    )
    p.add_argument(
        "--map-config", default=None, metavar="PATH",
        help="Override the fixture_map.toml used by --map-validate / --artnet-test (default: packaged config).",
    )
    p.add_argument(
        "--artnet-test", default=None, metavar="HOST",
        help="Send a moving rainbow over ArtNet to HOST (controller IP or broadcast) for a few seconds, then exit.",
    )
    p.add_argument(
        "--sacn-test", nargs="?", const="", default=None, metavar="WHICH",
        help="Send a moving rainbow to the controller over sACN for a few seconds, then exit. WHICH is as for --sacn.",
    )
    p.add_argument("--boards", choices=["truss", "foldbacks", "subs", "trees", "off"], default="",
                   help="Where to draw the extra LED boards (default: up at the trees, where they really are).")
    p.add_argument("--list-leds", action="store_true", help="List the PixLite LED controllers on the network, then exit.")
    out = p.add_mutually_exclusive_group()
    out.add_argument(
        "--sacn", nargs="?", const="", default=None, metavar="WHICH",
        help="Drive the real cube over sACN. Finds a PixLite by itself, or WHICH picks one by address, name or hardware id.",
    )
    out.add_argument("--artnet", default=None, metavar="HOST", help="The same over ArtNet.")
    p.add_argument("--map-strips", action="store_true",
                   help="Start in mapping mode: one real strip lights up at a time, and you click where it is. "
                        "Use it with --sacn or --artnet. Y does the same while running.")
    p.add_argument("--led-brightness", type=float, default=1.0, metavar="0-1",
                   help="Dim the real LEDs, in the show and the tests (default 1).")
    p.add_argument("--led-interface", default="", metavar="NAME",
                   help="macOS: send LED data only through this network port, e.g. en7, never over Wi-Fi.")
    p.add_argument("--led-max-amps", type=float, default=0.0, metavar="AMPS",
                   help="Dim any frame that would draw more than this, at 20 mA per colour (default 0: no limit).")
    p.add_argument(
        "--sacn-universe-offset", type=int, default=None,
        help="Add this to every sACN universe number. Default: 1 if the LED map uses universe 0, which sACN reserves; otherwise 0.",
    )
    p.add_argument("--artnet-seconds", dest="out_seconds", type=float, default=5.0,
                   help="Duration of --artnet-test / --sacn-test (default 5).")
    return p


def _input_levels(device) -> None:
    """Print how loud every input of the interface is, to find the one the mixer is plugged into."""
    import numpy as np
    import sounddevice as sd

    try:
        info = sd.query_devices(device, "input")
        rate, count = int(info["default_samplerate"]), info["max_input_channels"]
        if count <= 2:
            return
        heard = sd.rec(rate * 2, samplerate=rate, channels=count, device=device, dtype="float32", blocking=True)
    except Exception as exc:  # noqa: BLE001 - only a help
        print(f"  can't look at every input: {exc}")
        return
    peaks = np.abs(heard).max(axis=0)
    print(f"  {info['name']} has {count} inputs at {rate} Hz. With sound now:")
    loud = [i for i, peak in enumerate(peaks) if peak > .001]
    for i in loud:
        print(f"    input {i + 1}: peak {peaks[i]:.3f}")
    if not loud:
        print("    none")


def _input_test(device, gain: float, channels: int = 2, pick=None) -> int:
    """Open the live input, print the captured level for a few seconds, then exit."""
    import os
    import sys
    import threading
    import time

    import numpy as np

    from .audio import LiveAudioInput

    live = LiveAudioInput(device=device, gain=gain, request_channels=channels, pick=pick)
    print(f"Live input {device!r} @ {live.sr} Hz — capturing ~4s, play some audio…")
    guard = threading.Timer(20.0, lambda: (print("\n[timeout] exiting"), sys.stdout.flush(), os._exit(1)))
    guard.daemon = True  # only for a hung driver; never delay a normal exit
    guard.start()
    _input_levels(device)
    live.start()
    end = time.monotonic() + 6  # several audio systems may be tried in turn
    while not live.active and time.monotonic() < end:
        time.sleep(0.05)
    if not live.active and live.error:
        print(f"  could not open input: {live.error}")
    peak = 0.0
    for _ in range(40):
        time.sleep(0.1)
        w = live.window_at(0.0, 4096)
        rms = float(np.sqrt(np.mean(w ** 2)))
        peak = max(peak, float(np.max(np.abs(w))) if w.size else 0.0)
        bar = "#" * int(min(1.0, rms * 4.0) * 40)
        print(f"  |{bar:<40}| rms={rms:.3f} peak={peak:.3f}   ", end="\r", flush=True)
    print()
    print(f"  active={live.active} peak={peak:.3f} overflows={live.overflows}")
    if peak < 1e-4:
        print("  -> NO SIGNAL. Check the mixer send, input gain, permissions and --input-device.")
    elif peak >= .999:
        print("  -> Possible clipping. Reduce the interface gain or mixer send level.")
    ok = live.active and peak >= 1e-4 and not live.overflows
    live.close()
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    # Windows consoles and pipes often use cp1252, which lacks symbols such as
    # "●" and "→". Print "?" there rather than crash.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    # Unknown args (e.g. moderngl-window's --window/--vsync) pass through.
    ns, extra = parser.parse_known_args(argv)

    overrides = {
        "edge_leds_per_m": ns.edge_leds_per_m,
        "corner_leds_per_m": ns.corner_leds_per_m,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if ns.unlock_times:
        from getpass import getpass
        from .set_times import unlock

        try:
            overrides["lineup"] = unlock(getpass("Set Times passphrase: "))
        except ImportError:
            parser.error("Use uv run --extra lineup cube-dance --unlock-times")
        except ValueError as exc:
            parser.error(str(exc))
    if ns.no_floor:
        overrides["show_floor"] = False
    if ns.no_speakers:
        overrides["show_speakers"] = False
    if ns.no_bushes:
        overrides["show_bushes"] = False
    if ns.no_truss:
        overrides["show_truss"] = False

    if ns.map_strips and {"edge_leds_per_m", "corner_leds_per_m"} & set(overrides):
        parser.error("--map-strips needs the real cube, so leave out --edge-density and --corner-density")

    if ns.map_validate:
        from .hardware.mapping import build_mapping, format_report, validate

        mapping = build_mapping(config_path=ns.map_config)
        issues = validate(mapping)
        print(format_report(mapping, issues))
        return 1 if any(i.severity == "error" for i in issues) else 0

    if not 0 <= ns.led_brightness <= 1:
        parser.error("--led-brightness goes from 0 to 1")
    if not ns.led_max_amps >= 0:
        parser.error("--led-max-amps can't be negative")
    if ns.led_interface and sys.platform != "darwin":
        parser.error("--led-interface only works on macOS")
    led = dict(interface=ns.led_interface, config_path=ns.map_config, brightness=ns.led_brightness, max_amps=ns.led_max_amps)

    def find_leds(which):
        """A sink for the PixLite called ``which`` ("" for any), and the watch that keeps it pointed there."""
        from .hardware.pixlite import Watch

        fixed = which.count(".") == 3 and which.replace(".", "").isdigit()
        sink = make_leds(which, True) if fixed else make_leds("", True)
        watch = Watch(sink, "" if fixed else which, fixed=fixed, interface=ns.led_interface)
        for _ in range(3):
            if not watch.box:
                watch.step()
        if not fixed and not watch.box:
            if "." in which:  # a network name like leds.local. Plain names are a PixLite that's still off
                try:
                    sink.host, watch.fixed, watch.want = socket.gethostbyname(which), True, ""
                except (OSError, UnicodeError):
                    pass
        return sink, watch

    if ns.list_leds:
        from .hardware.pixlite import Finder

        try:
            finder = Finder(ns.led_interface)
        except OSError as exc:
            print(f"Can't look for controllers ({exc}). Close Advatek Assistant and try again.")
            return 1
        boxes = {b.mac: b for _ in range(2) for b in finder.look()}
        finder.close()
        for box in boxes.values():
            print(f"  {box}, {sum(n for n, _, _ in box.outputs)} lights, {'sACN' if box.sacn else 'ArtNet'}")
        print("Pick one with --sacn and its name, address or hardware id." if boxes else "No PixLite answered.")
        return 0

    def make_leds(host, sacn):
        from .hardware.artnet import make_sink
        from .hardware.sacn import make_sacn_sink

        try:
            sink = (make_sacn_sink(host, universe_offset=ns.sacn_universe_offset, **led) if sacn
                    else make_sink(host, **led))
        except socket.gaierror:
            parser.error(f"can't find the LED controller {host!r}")
        used = [u + getattr(sink, "universe_offset", 0) for u in sink.layout.universes]
        if not host:
            return sink
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:  # connect() picks the network, sends nothing
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            try:
                if ns.led_interface:
                    s.setsockopt(socket.IPPROTO_IP, 25, socket.if_nametoindex(ns.led_interface))
                s.connect((sink.host, sink.port))
                via = f"leaving from {s.getsockname()[0]}"
            except OSError as exc:
                via = f"no way to reach it yet ({exc})"
        print(f"[leds] {sink.host}, universes {used[0]}-{used[-1]}, {via}")
        return sink

    if ns.artnet_test or ns.sacn_test is not None:
        if ns.sacn_test is not None:
            host, proto, port = ns.sacn_test, "sACN", 5568
        else:
            host, proto, port = ns.artnet_test, "ArtNet", 6454
        if proto == "sACN":
            sink, watch = find_leds(host)
            watch.close()
            host = sink.host
            if not host:
                print("No LED controller to test.")
                return 1
        else:
            sink = make_leds(host, False)
        print(f"{proto} → {host}:{port} — {sink.n_leds} LEDs across "
              f"{len(sink.layout.universes)} universes; rainbow for {ns.out_seconds:g}s…")
        if sink.layout.straddling:
            print(f"  note: {len(sink.layout.straddling)} pixel(s) straddle a universe "
                  f"boundary (e.g. {sink.layout.straddling[0].fixture}); verify against the controller.")
        frames = sink.run_test_pattern(duration=ns.out_seconds)
        sink.close()
        print(f"sent {frames} frames, then blackout.")
        return 0

    if ns.list_audio_inputs:
        from .audio import list_input_devices

        print("Audio input devices:")
        for line in list_input_devices():
            print("  " + line)
        return 0

    dev = ns.input_device
    if dev is not None and dev.lstrip("-").isdigit():
        dev = int(dev)

    channels, pick = 1 if ns.input_mono else 2, None
    if ns.input_channels:
        from .audio.live import parse_channels

        try:
            pick = parse_channels(ns.input_channels)
        except ValueError as exc:
            parser.error(f"--input-channels: {exc}")
    if ns.input_test:
        return _input_test(dev, ns.input_gain, channels, pick)

    audio_file = None
    loop = False
    if ns.cdj:
        if ns.mix is not None or ns.live or ns.audio or ns.demo or ns.dj_link_udp or ns.dj_link or ns.dj_link_demo:
            parser.error("--cdj listens to the Simple CDJ app, so it can't be combined with another input or DJ Link")
        from pathlib import Path

        from .cdj_link import HOST, CdjSound, way_to

        try:
            source, ours = (HOST, HOST) if ns.cdj == HOST else way_to(ns.cdj)
        except ValueError as exc:
            parser.error(f"--cdj: {exc}")
        audio_file = CdjSound(source=source)
        ns.dj_link_udp, ns.dj_link_bind = True, ours
        ns.dj_link_announce = source != HOST  # on a network, players only tell those who say they're there
        print(f"[cdj] following the Simple CDJ app {'on this computer' if source == HOST else 'at ' + source}")
    elif ns.mix is not None:
        if len(ns.mix) not in (0, 2) or ns.live or ns.audio or ns.demo:
            parser.error("--mix takes two files or no files and selects its own audio input")
        from .audio.mix import DeckMix

        try:
            audio_file = DeckMix.load(ns.mix)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    elif ns.live:
        from .audio import LiveAudioInput

        audio_file = LiveAudioInput(device=dev, gain=ns.input_gain, request_channels=channels, pick=pick)
    elif ns.demo or (ns.program and not ns.audio):
        from .audio.demo import make_demo

        audio_file = make_demo()
        loop = True  # keep the demo beat going
    elif ns.audio:
        from .audio import AudioFile

        audio_file = AudioFile.load(ns.audio)

    if ns.program:
        from pathlib import Path
        if not Path(ns.program).is_file() or ns.visual == "vu" or ns.show:
            parser.error("--program needs an existing file and cannot be combined with --visual vu or --set")
        ns.preset = str(Path(ns.program).resolve())

    from .app import SONGS

    ns.song_programs = ns.song_programs or (str(SONGS) if SONGS.is_dir() else None)

    if ns.profile:
        from .profiles import Profiles

        try:
            Profiles(ns.profiles, ns.profile)
        except (OSError, ValueError) as exc:
            parser.error(f"--profile {ns.profile}: {exc}")

    if ns.selftest:
        from .config import CubeConfig
        from .selftest import run_selftest

        return run_selftest(
            frames=ns.frames, cfg=CubeConfig(**overrides), audio_file=audio_file, visual_choice=ns.visual
        )

    sink = watch = None
    if ns.sacn is not None or ns.artnet:
        if ns.artnet:
            sink = make_leds(ns.artnet, False)
        else:
            sink, watch = find_leds(ns.sacn)
        print(f"[leds] sending {sink.n_leds} lights to {sink.host or 'the controller once it answers'} over {'ArtNet' if ns.artnet else 'sACN'}, "
              f"{len(sink.layout.universes)} universes")
    elif ns.live:
        print("[leds] this only plays on screen. Add --sacn to drive the real cube.")

    if sink is not None:
        for name in ("SIGTERM", "SIGHUP"):  # end through sys.exit so the cube goes dark
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), lambda *_: sys.exit(0))

    from .app import run

    run(
        config_overrides=overrides, extra_args=extra, audio_file=audio_file, mute=ns.mute, loop=loop,
        visual_choice=ns.visual, preset=ns.preset, show=ns.show, show_minutes=ns.show_minutes,
        record_auto=ns.record, record_fps=ns.record_fps, record_dir=ns.record_dir,
        dj_link_port=ns.dj_link, dj_link_demo=ns.dj_link_demo,
        dj_link_udp=ns.dj_link_udp, dj_link_announce=ns.dj_link_announce, dj_link_bind=ns.dj_link_bind,
        track_controls_path=ns.track_controls, genre_looks=True,
        # A program or a night picked on the command line is what they came for
        autopilot=not (ns.no_autopilot or ns.program or ns.show),
        song_programs=ns.song_programs, match_tolerance=ns.match_tolerance,
        profile=ns.profile, profiles_folder=ns.profiles,
        boards=ns.boards, led_sink=sink, led_watch=watch, map_config=ns.map_config, map_strips=ns.map_strips,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
