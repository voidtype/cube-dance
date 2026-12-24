"""Launch Cube with real PRO DJ LINK players or the private two-deck simulator."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ipaddress
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[2]
BASE = Path.home() / "Library/Application Support/Cube Dance/ProLink"
TART = BASE / "tart.app/Contents/MacOS/tart"
VM = "cube-dance-link"
JAR = BASE / "Beat Link Trigger.app/Contents/app/beat-link-trigger.jar"
HTTP = build_opener(ProxyHandler({}))  # The two endpoints are on this Mac and its private VM.
OVERLAY = "http://127.0.0.1:17081/params.json"


def wait_for(read, timeout, label):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        try:
            result = read()
            if result:
                return result
        except (URLError, TimeoutError, ConnectionError, subprocess.TimeoutExpired):
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for {label}. See {BASE} for logs.")


def params():
    with HTTP.open(OVERLAY, timeout=2) as response:
        return json.load(response)["players"]


def check(controls, token):
    """Drive Lumi via its controls. All assertions use the Mac's Beat Link results."""
    def send(action, number, **fields):
        data = json.dumps(dict(playerNumber=number, **fields)).encode()
        request = Request(f"{controls}/api/v1/control/{action}", data, {
            "Content-Type": "application/json", "Authorization": "Bearer " + token,
        })
        with HTTP.open(request, timeout=3) as response:
            response.read()

    def expect(label, condition):
        def sample():
            p = params()
            if "1" in p and "2" in p and condition(p["1"], p["2"]):
                return p
        result = wait_for(sample, 6, label)
        print("PASS", label, flush=True)
        return result

    def position(deck):
        return deck.get("time-played", {}).get("raw-milliseconds", -1)

    initial = expect("Both players, correct IDs and BPM", lambda a, b:
        a["track"]["id"] == 101 and b["track"]["id"] == 102
        and abs(a["tempo"] - 174) < 0.1 and abs(b["tempo"] - 172) < 0.1
        and a["is-playing"] and a["is-tempo-master"] and a["is-on-air"]
        and not b["is-on-air"] and position(a) >= 0 and a.get("beat-packets"))
    first = initial["1"]
    expect("Continuous position, beat and bar updates", lambda a, b:
        position(a) > position(first) + 800 and a["position-packets"] > first["position-packets"] + 20
        and a["beat-packets"] > first["beat-packets"] and a["beat-number"] > first["beat-number"]
        and a["beat-within-bar"] in range(1, 5))
    send("pause", 1)
    expect("Pause", lambda a, b: not a["is-playing"])
    send("seek", 1, positionMillis=64000)
    expect("Seek to 64 seconds", lambda a, b: position(a) == 64000)
    send("play", 2)
    expect("Playing off air", lambda a, b: b["is-playing"] and not b["is-on-air"])
    send("pitch", 2, pitchPercent=2.0)
    expect("Pitch-adjusted BPM", lambda a, b: abs(b["tempo"] - 175.44) < 0.1)
    send("on-air", 2, enabled=True)
    expect("Both channels on air", lambda a, b: a["is-on-air"] and b["is-on-air"])
    send("master", 2, enabled=True)
    send("on-air", 1, enabled=False)
    expect("Master and on-air handover", lambda a, b: b["is-tempo-master"] and
           not a["is-tempo-master"] and not a["is-on-air"] and b["is-on-air"])
    send("pitch", 2, pitchPercent=0)
    send("pause", 2)
    send("seek", 2, positionMillis=0)
    send("on-air", 2, enabled=False)
    send("master", 1, enabled=True)
    send("on-air", 1, enabled=True)
    send("seek", 1, positionMillis=0)
    send("play", 1)
    expect("Reset to deck 1", lambda a, b: a["is-playing"] and a["is-on-air"] and
           a["is-tempo-master"] and not b["is-playing"] and not b["is-on-air"])


def launch(stack, args, log, *, secret=None):
    output = stack.enter_context((BASE / log).open("w"))
    process = subprocess.Popen(args, cwd=BASE, stdout=output, stderr=subprocess.STDOUT,
                               stdin=subprocess.PIPE if secret else subprocess.DEVNULL)
    def stop():
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=15)
    stack.callback(stop)
    if secret:
        process.stdin.write((secret + "\n").encode())
        process.stdin.close()
    return process


def rehearsal_tags():
    """Read existing file tags once, only for the explicit local rehearsal."""
    import soundfile as sf

    try:
        paths = json.loads((BASE / "audio.json").read_text())
    except (OSError, ValueError):
        return {}
    tags = {}
    for key, path in paths.items():
        try:
            with sf.SoundFile(path) as audio:
                metadata = audio.copy_metadata()
            tags[key] = {k: metadata[k] for k in ("genre", "album", "date") if metadata.get(k)}
        except (OSError, ValueError, sf.SoundFileError):
            continue
    return tags


def start_receiver(stack, guest=None, *, rekordbox=False):
    command = [BASE / "jdk/bin/java", "-Xmx512m", "-Djava.awt.headless=true",
               "-cp", JAR, "clojure.main", ROOT / "tools/prolink_lab/receiver.clj"]
    if guest:
        command.append(guest)
        if rekordbox:
            command.extend(["--rekordbox", json.dumps(rehearsal_tags())])
    return launch(stack, command, "receiver.log")


def live(stack, ns):
    """No simulator, track catalog or playback process in the hardware path."""
    print("Starting Beat Link. Waiting for players on the DJ network…", flush=True)
    receiver = start_receiver(stack)

    def ready():
        if receiver.poll() is not None:
            raise RuntimeError(f"Beat Link stopped. Check {BASE}/receiver.log")
        return params() is not None

    wait_for(ready, 60, "Beat Link receiver")
    if ns.no_viewer:
        receiver.wait()
        return
    viewer = [sys.executable, "-m", "cube_dance", "--dj-link"]
    if not ns.silent:
        viewer.extend(["--live", "--input-mono"])
        if ns.input_device:
            viewer.extend(["--input-device", ns.input_device])
    subprocess.run(viewer, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Discover real players. Never start Lumi or play files.")
    parser.add_argument("--rekordbox", action="store_true", help="Rehearse with Lumi and matching local rekordbox analysis")
    parser.add_argument("--check", action="store_true", help="Test deck controls before opening the viewer")
    parser.add_argument("--no-viewer", action="store_true", help="Run until interrupted without opening windows")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--silent", action="store_true", help="Show deck data without local playback")
    mode.add_argument("--input-device", help="Drive Cube from mono input 1 of this device")
    parser.add_argument("--show-vm", action="store_true", help="Show the guest for macOS permission prompts")
    ns = parser.parse_args()
    if ns.no_viewer and ns.input_device:
        parser.error("--input-device requires the viewer")
    if ns.live and (ns.check or ns.show_vm or ns.rekordbox):
        parser.error("--check, --show-vm and --rekordbox are simulator options")
    if ns.rekordbox and not (BASE / "rehearsal.json").is_file():
        sys.exit(f"Missing rehearsal analysis map at {BASE}/rehearsal.json")
    if not JAR.is_file() or not (BASE / "jdk/bin/java").is_file():
        sys.exit(f"Missing Beat Link Trigger or Java installation at {BASE}")
    try:
        params()
    except (URLError, TimeoutError, ConnectionError):
        pass
    else:
        sys.exit("Port 17081 is already in use. Close the other receiver or use cube-dance --live --dj-link.")
    if ns.live:
        with ExitStack() as stack:
            return live(stack, ns)
    if not TART.is_file() or not (BASE / "guest/tracks.json").is_file():
        sys.exit(f"Missing lab installation at {BASE}")
    with ExitStack() as stack:
        print("Booting private macOS VM…", flush=True)
        display = [] if ns.show_vm else ["--no-graphics"]
        vm = launch(stack, [TART, "run", VM, "--net-host", *display, "--no-audio",
                            "--no-clipboard", "--no-usb-accessories",
                            f"--dir=CubeLink:{BASE}/guest:ro", f"--dir=Java:{BASE}/jdk:ro"], "vm.log")
        def address():
            if vm.poll() is not None:
                raise RuntimeError(f"VM exited. See {BASE}/vm.log")
            result = subprocess.run([TART, "exec", VM, "/usr/sbin/ipconfig", "getifaddr", "en0"],
                                    capture_output=True, text=True, timeout=8)
            if not result.returncode and result.stdout.strip():
                return str(ipaddress.IPv4Address(result.stdout.strip()))
        ip = wait_for(address, 120, "VM networking")
        stack.callback(subprocess.run, [TART, "stop", VM])
        token = secrets.token_urlsafe(24)
        # tart exec uses the guest agent. Only the library fixtures and JDK are shared.
        command = """set -eu
        cd "/Volumes/My Shared Files/CubeLink"
        read -r LUMI_SIM_TOKEN
        export LUMI_SIM_TOKEN
        exec "/Volumes/My Shared Files/Java/bin/java" -Xmx256m -Djava.awt.headless=true \
            -cp ".:lumi-prolink-simulator.jar" co.victorblan.tech.lumi.prolink.simulator.CubeDecks "$1"
        """
        sender = launch(stack, [TART, "exec", "-i", VM, "/bin/sh", "-c", command, "lumi", ip],
                        "sender.log", secret=token)
        controls = "http://" + ip + ":17840"
        def ready():
            if sender.poll() is not None:
                raise RuntimeError(f"Sender stopped. See {BASE}/sender.log")
            with HTTP.open(controls + "/api/v1/health", timeout=2) as response:
                return response.status == 200
        wait_for(ready, 45, "Lumi")
        print("Lumi running in the guest. Starting Beat Link Trigger on the Mac…", flush=True)
        receiver = start_receiver(stack, ip, rekordbox=ns.rekordbox)
        def connected():
            if receiver.poll() is not None:
                raise RuntimeError(f"Receiver stopped. See {BASE}/receiver.log")
            decks = params()
            return all(decks.get(n, {}).get("address") == ip for n in ("1", "2"))
        wait_for(connected, 300 if ns.show_vm else 60, "two PRO DJ LINK players")
        if ns.check:
            check(controls, token)
        print("Receiving both players. Close the viewer or press Ctrl+C to stop.", flush=True)
        if ns.no_viewer:
            while all(p.poll() is None for p in (vm, sender, receiver)):
                time.sleep(1)
        else:
            subprocess.run(["open", controls + "/?token=" + token], check=True)
            if ns.silent:
                viewer = ["cube_dance", "--dj-link"]
            else:
                viewer = ["tools.prolink_lab.monitor", "--viewer"]
                if ns.rekordbox:
                    viewer.append("--zoom-first")
                if ns.input_device:
                    viewer.extend(["--input-device", ns.input_device])
            subprocess.run([sys.executable, "-m", *viewer], cwd=ROOT, check=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
