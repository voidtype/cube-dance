"""A pulsar: a dead star the size of a city, spinning in the dark and ticking like a clock.

The star is at the top front corner on the left. On every other kick it sends out one pulse: a thin, sharp shell of
pale light that leaves the corner and crosses the whole cube, edge by edge, to the far corner. Down on the floor a
radio telescope is writing it all down: each pulse that goes by leaves an amber mark on the front edge, and the
marks slide slowly along as the paper moves. Each stab of the lead is a glitch, a second pulse close behind the
first.

It is a long, patient song, and the sky changes slowly. Every sixteen bars something is added: a second star in
the far bottom corner, pulsing in violet in between; then the two colours crossing; then the chart running
round the whole floor. In the breakdown the first star ticks alone. In the build it spins up, pulse after pulse,
closer and closer together, each one dying nearer the star. The drop is a star turning hundreds of times a second: ripples pouring through the
cube from both corners at once. Every eight bars the view changes: the two beams sweeping round like a
lighthouse, and then teal ripples running back the other way.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pulse Mineur (Original Mix)", "artist": "Calabasa", "bpm": 128.0, "seconds": 533}
SWATCHES = {"pulse": "#cfe2ff", "violet": "#8c46ff", "chart": "#ffa82a", "teal": "#20e0c0"}
KNOBS = {"shell": Knob(1.0, 0.5, 2.5), "chart": Knob(1.0, 0.0, 1.6)}
PADS = {"glitch": Pad("fire", "pulse"), "listen": Pad("hold", "chart")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.47  # seconds to the first beat
PLAN = ((0, "intro"), (112, "groove"), (496, "break"), (624, "build"), (641, "drop"))  # in beats
KINDS = [kind for _, kind in PLAN]
TAU = 2 * np.pi


def parts(cube):
    """The cube in half-sides, its posts, floor and top, how well each light faces the crowd, and its angle round."""
    x, y, z = (np.asarray(cube.xyz, np.float32) / 1.3).T
    post = (np.abs(x) > 0.72) & (np.abs(z) > 0.72)
    turn = np.arctan2(z, x).astype(np.float32)
    global WAVE  # where each light sits along this song's wave: round the cube, up it, through it, or out from its heart
    WAVE = (turn / np.pi, y * 0.7, z * 0.7, (np.abs(x) + np.abs(y) + np.abs(z)) * 0.5)[SWELL].astype(np.float32)
    return x, y, z, post, y < -0.8, y > 0.8, np.where(z > 0, 1.0, 0.6).astype(np.float32), turn


def begin(hero, **mine):
    """What every show remembers from frame to frame."""
    return {"hero": hero, "score": Score(), "act": 0, "into": 0.0, "wait": 0.0, "new": False, "n": 0, "kick": 9.0,
            "bass": 0.0, "voice": 0.0, "thump": 0.0, "alive": 1.0, "rise": 0.0, "roll": 0.0, "tick": False, "beats": 0.0, "deck": False, "drift": 0.0, "tint": np.zeros(3, np.float32), **mine}


def listen(f):
    """Follow the song: (score, part, beats into it, beats to go, which drop this is, beats in this frame)."""
    st = f.state
    s = st["score"].follow(f, st["hero"])
    beats, song, at, togo = f.dt / s.span, f.track, None, 99.0
    st["into"], st["new"], st["beats"] = st["into"] + beats, False, beats
    if song is not None and song.elapsed is not None and abs((song.duration or 0) - SONG["seconds"]) < 6:
        at = max(0.0, (song.elapsed - FIRST) * SONG["bpm"] / 60)  # the deck says where we are
        now = max(i for i, (b, kind) in enumerate(PLAN) if b <= at + (0.0 if kind == "drop" else 0.2))  # a drop never comes early
        togo = PLAN[now + 1][0] - at if now + 1 < len(PLAN) else 99.0
    else:  # nobody to ask, so go by ear
        if s.calm > (2 if KINDS[st["act"]] in ("break", "build") else 6):
            want = "build" if s.calm > 24 else "break"
        else:
            want = "drop" if s.drops else "groove"
        found = [i for i, kind in enumerate(KINDS) if kind == want]
        now = found[min(max(s.drops, 1), len(found)) - 1] if found else st["act"]
    if now != st["act"]:  # it only turns over on a beat that's heard
        st["wait"] += beats
        landing = KINDS[now] == "drop" and at is not None  # a drop lands on the kick that's heard, or half a beat late at most
        if (s.ear.kick or s.drop or st["wait"] > 0.5) if landing else (s.ear.beat or s.ear.kick or s.drop or st["wait"] > 1):
            st["act"], st["into"], st["wait"], st["new"] = now, 0.0, 0.0, True
    st["deck"] = at is not None
    if at is not None and now == st["act"]:
        st["into"] = max(0.0, at - PLAN[now][0])  # so a loop or a jump lands in the right place
    st["kick"] += beats
    if s.ear.beat and s.drive > 0.3:
        st["kick"], st["n"] = 0.0, st["n"] + 1
    st["thump"] = float(np.exp(-st["kick"] / 0.35)) if s.drive > 0.3 else 0.0
    st["alive"] = float(0.12 + 0.88 * min(1.0, 3 * f.energy))
    st["bass"] += float(s.ear.rumble * s.drive - st["bass"]) * (1 - np.exp(-beats / 0.12))
    st["voice"] += float(st["hero"].level - st["voice"]) * (1 - np.exp(-beats / 0.3))
    build = KINDS[st["act"]] == "build"  # in a build: how far through it is, and a tick that comes faster and faster
    st["rise"] = (st["into"] / max(st["into"] + togo, 1.0) if togo < 99 else min(1.0, st["into"] / 16)) if build else 0.0
    if build and at is not None:  # a quiet build still has to be seen
        st["alive"] = max(st["alive"], 0.45 + 0.55 * st["rise"])
    was = int(st["roll"])
    st["roll"] = st["roll"] + beats * (1 if st["rise"] < 0.5 else 2 if st["rise"] < 0.75 else 4) if build else 0.0
    st["tick"] = build and int(st["roll"]) != was
    return s, KINDS[st["act"]], st["into"], togo, KINDS[:st["act"] + 1].count("drop"), beats


def phrase(f, rgb):
    """What every part of the song does to the picture. In the quiet parts a wave of shade moves across it, quicker
    and darker as a build climbs. A drop comes in hard: brighter, beating with the kick from its first beat, and with
    the picture's own colour glowing in the gaps."""
    st = f.state
    act, rise = KINDS[st["act"]], st["rise"]
    mean = rgb.mean(0)
    if mean.max() > 0.01:
        st["tint"] += (mean / mean.max() - st["tint"]) * np.float32(min(1.0, st["beats"] / 2))
    if act == "drop":
        beat = (1 - (st["into"] - 0.12) % 1.0) ** 2 if st["deck"] else 0.0  # the kick, from the very first beat
        beat = max(st["thump"], beat)
        rgb *= np.float32(LIFT + PUNCH * beat + 0.15 * max(0.0, 1 - st["into"] / 4))
        wave = 0.5 + 0.5 * np.cos(np.float32(TAU) * (WAVE - np.float32(st["into"] * 0.5)))
        np.maximum(rgb, (wave * wave * np.float32(GLOW * (0.25 + 0.75 * beat)))[:, None] * st["tint"], out=rgb)
        np.minimum(rgb, 1.0, out=rgb)
    elif act != "groove":
        st["drift"] += st["beats"] * (0.35 + 0.3 * rise ** 2)
        wave = 0.5 + 0.5 * np.cos(np.float32(TAU) * (WAVE - np.float32(st["drift"])))
        rgb *= ((0.3 + 0.7 * wave * wave) * np.float32(1 - DIP * rise))[:, None]


def near(angle, at, wide):
    """1 where an angle is at ``at``, falling to 0 ``wide`` away, the short way round."""
    return np.clip(1 - np.abs((angle - at + np.pi) % TAU - np.pi) / wide, 0, 1)


def blob(v, at, wide):
    """1 at ``at``, falling to 0 ``wide`` away."""
    return np.clip(1 - np.abs(v - at) / wide, 0, 1)


def setup(cube):
    x, y, z, post, low, top, face, turn = parts(cube)
    far = [((np.abs(x - a) + np.abs(y - b) + np.abs(z - d)) / 6).astype(np.float32) for a, b, d in ((-1, 1, 1), (1, -1, -1))]
    floor = np.flatnonzero(low)
    return begin(Hero("stab", 350, 2400), far=far, face=face, turn=(turn / TAU).astype(np.float32), tall=y,
                 floor=(floor, np.floor((((0.75 * np.pi - turn[floor]) % TAU) / TAU) * 64).astype(int) % 64, z[floor] > 0.72, face[floor]),
                 marks=np.zeros(64), paper=0.0, sent=[[], []], glitch=9.0, ripple=0.0, fast=9.0, since=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    only = f.pad["listen"].held or act == "break"
    loud = act in ("groove", "drop") and not only
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not only else -1
    stage = min(3, int(into // 64)) if act == "groove" else 0
    st["glitch"] += beats
    st["fast"] += beats
    st["since"] += beats
    if act == "drop" and st["new"]:
        st["fast"] = 0.0
    a, b = st["sent"]
    if (act != "build" and s.ear.beat and kind < 0 and st["since"] > 1.6) or (act == "build" and st["tick"] and not hush):
        a.append(0.0)
        st["since"] = 0.0
        st["marks"][int(st["paper"]) % 64] = 1.0
    if st["hero"].note and st["glitch"] > 1.9 and kind < 0 or f.pad["glitch"].pressed:
        st["glitch"] = 0.0
        a.append(-0.9)
    if stage >= 1 and loud and st["since"] >= 1.0 and st["since"] - beats < 1.0:
        b.append(0.0)
    st["sent"] = [[t + beats for t in sent if t < 2.2][-6:] for sent in (a, b)]
    st["paper"] += beats * 2.0
    st["marks"] *= float(np.exp(-beats / 12.0))
    st["ripple"] += beats * (0.25 + 0.12 * thump)
    gain = alive * (0.15 if hush else 1.0)
    face = st["face"]
    wide = 0.035 * f.knob["shell"]

    if kind < 0:  # --- the pulses
        level = np.zeros(len(face), np.float32)
        other = np.zeros(len(face), np.float32)
        near_ = 9.0 if act != "build" else (0.5 if st["rise"] < 0.5 else 0.3 if st["rise"] < 0.75 else 0.18)  # quicker pulses die sooner
        for which_, into_ in ((0, level), (1, other)):
            for t in st["sent"][which_]:  # a sharp front, and a glow fading behind it
                d = t * 0.45 - st["far"][which_]
                shell = np.maximum(np.clip(1 - np.abs(d) / wide, 0, 1), (d > 0) * np.clip(1 - d / 0.22, 0, 1) ** 2 * (0.3 if act == "build" else 0.5))
                np.maximum(into_, shell * (st["far"][which_] < near_) * (1 - 0.3 * max(t, 0.0)), out=into_)
        rgb[:] = (level * face * (alive if act == "build" else gain))[:, None] * c["pulse"]
        tone = c["violet"] if stage < 2 else c["violet"] * (1 - level[:, None]) + c["teal"] * level[:, None]
        rgb += (tone - rgb) * (other * face * gain)[:, None]
        star = st["far"][0] < 0.025 + 0.03 * thump
        rgb[star] = c["pulse"] * (alive if not hush else 0.5)
        if stage >= 1:
            rgb[st["far"][1] < 0.025 + 0.03 * (1 - thump)] = c["violet"] * gain
    elif kind == 1:  # --- the beams sweeping round
        beam = np.clip(1 - np.abs((st["turn"] * 2 - st["ripple"] * 0.8 + 0.5) % 1.0 - 0.5) / 0.11, 0, 1)
        rgb[:] = (beam * 0.9 * face * gain)[:, None] * np.where((st["tall"] > 0)[:, None], c["pulse"], c["violet"])
    else:  # --- ripples
        way = -1 if kind == 2 else 1
        one = ((st["far"][0] * 5 - st["ripple"] * way) % 1.0 < 0.2)
        two = ((st["far"][1] * 5 - st["ripple"] * way + 0.5) % 1.0 < 0.12)
        rgb[:] = (one * (0.9 + 0.1 * thump) * face * gain)[:, None] * (c["teal"] if kind == 2 else c["pulse"])
        rgb += (c["violet"] - rgb) * (two * ~one * face * gain * 0.9)[:, None]
    # --- the chart
    i, slot, front, face_ = st["floor"]
    here = (slot - int(st["paper"])) % 64
    mark = st["marks"][here % 64] * (front | (stage >= 3) | (act == "drop"))
    line = ((slot % 2) == 0) * 0.16
    level = np.maximum(mark, line) * f.knob["chart"] * (1.0 if kind < 0 else 0.85)
    rgb[i] = np.maximum(rgb[i], (level * face_ * gain)[:, None] * c["chart"])
    if kind >= 0:  # both stars, flaring on the kick
        for k, tone in ((0, "pulse"), (1, "violet")):
            rgb[st["far"][k] < 0.03 + 0.03 * thump] = c[tone] * gain
    t = st["fast"]
    if t < 1.0:
        rgb += (c["pulse"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("glitch", c["pulse"], 0.3 + 0.7 * thump)
    f.light("listen", c["chart"], 1.0 if only else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
