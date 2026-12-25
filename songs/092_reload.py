"""A pirate radio tape, wound back by hand and slammed into play.

The cube is a four-track tape machine. Two opposite faces are the reels, the four rails between
them are the tape, and the heads sit in the middle of the rails. The bass is the hero: every
note is really printed on a tape as a hard block, as long as the note was, runs out from the
heads and winds itself round the reels. Nothing is redrawn: the tape remembers. So when the
music goes away the reels are rocked by hand, and before a drop the whole tape is hauled
backwards, pull by pull, and the notes you just heard come back and vanish into the heads.

Intro: one track, then two across from each other. Breakdown: a tuning needle drifts over the dial looking
for the station while the tape sways. Drop: ka, chunk, one reel slams on, then the other, then
the tape bolts. Every eight bars the machine changes: spoked reels, a reel that has come off and
tumbles through the frame, a tape scratched to and fro, four tracks in canon, and the last two
beats of the eight are always a quick pull back. The second drop is side B: the tape has been
turned over, so the reels are now the floor and the roof, the posts are tape, and the colours swap.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Synergy - Reload", "artist": "", "bpm": 174, "seconds": 234}
SWATCHES = {"rec": "#ff1424", "dial": "#b4ff1e", "oxide": "#a83200", "dead": "#1c2cc8", "chalk": "#fff2dc"}
KNOBS = {"tape": Knob(1.0, 0.0, 1.5), "reels": Knob(1.0, 0.0, 1.5), "speed": Knob(1.0, 0.4, 2.0)}
PADS = {"rewind": Pad("hold", "chalk"), "reload": Pad("fire", "rec"), "side": Pad("toggle", "dial")}
FINE, LONG = 48, 3072  # tape cells to half a rail, and cells in all


def _thread(a, b, c):
    """Lay the tape: out along a from the heads, then a quarter of the way round each reel."""
    q = np.arctan2(c, b) / (np.pi / 2) - 0.5
    rail = np.abs(a) < np.minimum(np.abs(b), np.abs(c))
    across = (np.tan((q % 1.0 - 0.5) * np.pi / 2) + 1) / 2
    track = np.where(rail, np.floor(q + 0.5) % 4, np.floor(q) % 4).astype(int)
    far = np.where(rail, np.abs(a), 1 + 2 * across)
    return {"rail": rail, "track": track, "cell": (far * FINE).astype(int), "far": far.astype(np.float32),
            "turn": (q / 4 % 1.0).astype(np.float32), "end": (a > 0), "a": a.astype(np.float32),
            "reel": np.abs(a) > 0.86}


def setup(cube):
    at = Place(cube)
    return {
        "hero": Hero("bass", 60, 260), "score": Score(), "at": at,
        "sides": (_thread(at.x, at.y, at.z), _thread(at.y, at.z, at.x)),
        "tape": np.zeros((4, LONG, 2), np.float32),  # note, and how open it sounded
        "pos": 0.0, "speed": 0.0, "notes": 0, "angle": 0.0, "goal": 0.0, "head": 0.0, "live": 0.0,
        "clock": 0.0, "slam": 999.0, "tumble": 0.0, "loads": 0,
    }


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    hero = st["hero"]
    s = st["score"].follow(f, hero)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["tape"][:] = 0
        st["slam"], st["loads"] = 999.0, 0
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["slam"] += beats
    # Weight coming back halfway through a drop isn't a new reload
    if s.drop and st["slam"] > 100 or f.pad["reload"].pressed:
        st["loads"] += s.drop
        st["slam"] = 0.0
    slam = st["slam"]
    side_b = (st["loads"] >= 2) != f.pad["side"].active
    way = st["sides"][int(side_b)]
    hot, cool = (c["dial"], c["rec"]) if side_b else (c["rec"], c["dial"])
    # In a drop the bass may duck out for a bar. That isn't a breakdown.
    chorus = f.track and f.track.phrase and f.track.phrase.kind == "chorus" and s.drops
    drive = max(s.drive, 0.8) if chorus and s.calm < 12 else s.drive
    storm = max(s.storm, 0.7) if chorus and s.calm < 12 else s.storm
    scene = int(slam // 32 + (1 if st["loads"] >= 2 else 0)) % 4 if storm > 0.5 else -1
    in_eight = slam % 32

    # --- the motor ---------------------------------------------------------------------
    pull = 0.25 + 1.5 * np.sin(np.pi * (st["clock"] % 1.0)) ** 2  # hand over hand, one pull a beat
    lift = np.clip((20 - s.togo) / 16, 0, 1) if s.calm > 6 else 0.0
    if f.pad["rewind"].held:
        want = -4.0 * pull
    elif lift > 0:
        want = -(0.5 + 3.0 * lift**1.5) * pull
    elif drive < 0.5:
        want = 0.45 * np.sin(2 * np.pi * st["clock"] / 16) + 0.12  # rocked by hand
    elif storm > 0.5 and slam > 8 and in_eight >= 30:
        want = -2.6  # a little reload to close the eight
    elif scene == 2:
        want = 1.7 * np.sin(np.pi * st["clock"]) + 0.35  # scratched
    else:
        want = 0.75 + 0.25 * storm + 2.0 * np.exp(-slam)
    if f.reverse:
        want = -want
    want = 0.0 if f.freeze else want * k["speed"]
    st["speed"] += (want - st["speed"]) * (1 - np.exp(-beats / 0.12))

    # --- printing ----------------------------------------------------------------------
    if hero.note:
        st["notes"] += 1
        st["head"] = 1.0
    st["head"] *= np.exp(-beats / 0.35)
    n = st["notes"]
    act = min(2, s.opened // 32)
    if scene in (0, 3):
        tracks = [(n % 2), (n % 2) + 2]  # diagonal pairs, taking turns
    elif scene >= 0:
        tracks = [n % 4, (n + 1) % 4]
    elif drive < 0.5:
        tracks = [n % 4]
    else:
        tracks = [0] if act == 0 else [0, 2] if act == 1 else [n % 4]
    was = st["pos"]
    st["pos"] = now = was + st["speed"] * beats * FINE
    if now > was:
        new = np.arange(int(np.floor(was)) + 1, int(np.floor(now)) + 1)[-LONG:] % LONG
        if len(new):
            st["tape"][:, new] = 0
            for t in tracks:
                # a breath between notes keeps the blocks apart
                st["tape"][t, new, 0] = float(hero.on and hero.since < 1.5 * s.span)
                st["tape"][t, new, 1] = hero.pitch
    back = way["cell"]
    if scene == 3:  # four tracks in canon
        back = back + way["track"] * FINE // 2
    played = st["tape"][way["track"], (int(np.floor(now)) - back) % LONG]
    block, tone = played[:, 0], played[:, 1:]

    # --- the reels: three fat spokes, moved a notch by every beat ------------------------
    if ear.beat:
        st["goal"] += (1 if st["speed"] >= 0 else -1) / 12
    step = (st["goal"] - st["angle"]) * (1 - np.exp(-beats / 0.10))
    st["angle"] += step + st["speed"] * beats * (0.03 if drive > 0.5 else 0.07)
    st["goal"] += st["speed"] * beats * (0.03 if drive > 0.5 else 0.07)
    spin = np.where(way["end"], way["turn"], -way["turn"] if side_b else way["turn"] + 1 / 6)
    spoke = ((spin * 3 - 3 * st["angle"]) % 1.0 < 0.26) & way["reel"]
    if drive > 0.5:
        much = (0.28 + 0.4 * ear.thump) if storm < 0.5 else (0.55 if scene == 0 else 0.0) * (0.6 + 0.4 * ear.thump)
        if storm < 0.5 and act == 0 and not s.drops:
            spoke = spoke & way["end"]
        rgb += c["oxide"] * (spoke * much * k["reels"] * alive)[:, None]
    else:
        rgb += c["dead"] * (spoke * (0.35 + 0.4 * lift) * k["reels"] * alive)[:, None]

    # --- looking for the station -----------------------------------------------------------
    if drive < 0.5 and s.calm > 2:
        u = st["clock"] / 16
        needle = 0.75 * np.sin(2 * np.pi * u) + 0.22 * np.sin(2 * np.pi * 2.7 * u)
        gap = np.abs(way["a"] - needle)
        ticks = (np.abs(way["a"] * 6 % 1.0 - 0.5) > 0.36) & way["rail"] & (gap < 0.42)
        show = min(1.0, (s.calm - 2) / 6) * alive * (1 - lift)
        rgb += cool * ((gap < 0.05) * way["rail"] * show)[:, None]
        rgb += c["dead"] * (ticks * 0.7 * show)[:, None]

    # --- a reel that has come off -----------------------------------------------------------
    st["tumble"] += beats * (1 if st["speed"] >= 0 else -2)
    off = drive < 0.5 and s.calm > 32 and int(s.calm // 32) % 2 == 1 and lift == 0  # long wait: it works loose
    if scene == 1 or scene == 3 or off:
        v = st["tumble"]
        p = turned(f.cube.xyz, yaw=v * np.pi / 16, pitch=0.5 + v * np.pi / 12, at=(0, 0.35 * np.sin(v * np.pi / 8), 0))
        sheet = inside(slab(p, 0.17))
        wedge = (np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) * 3 - 3 * st["angle"]) % 1.0 < 0.62
        rgb += (c["dead"] + 0.3 * c["chalk"] if off else cool) * (sheet * wedge * (alive if off else storm) * (0.45 + 0.35 * ear.thump) * (1.0 if scene == 1 else 0.6))[:, None]

    # --- ka-chunk ----------------------------------------------------------------------------
    if slam < 4:
        # A reel lands with its flange: thick at first, down over a third of the tape, then only the reel
        deep = np.abs(way["a"])
        first = (deep > 0.86 - 0.75 * np.exp(-max(0, slam - 0.5) / 0.4)) & way["end"]
        second = (deep > 0.86 - 0.75 * np.exp(-max(0, slam - 1.5) / 0.4)) & ~way["end"]
        rgb *= min(1.0, slam / 3)
        # Each reel lands whole, then is cut back to its spokes
        for part, late in ((first, 0.0), (second, 1.0)):
            age = slam - late
            if age >= 0:
                kept = (spin * 3 - 3 * st["angle"]) % 1.0 < 1.02 - 0.28 * age
                rgb += (hot if late == 0 else cool) * (part * kept * np.exp(-max(0, age - 0.7) / 0.9) * 1.1)[:, None]
        if slam >= 2:  # and the tape bolts from the heads
            run = (slam - 2) * 1.6
            bolt = (way["far"] < run) & (way["far"] > run - 0.55)
            rgb += c["chalk"] * (bolt * 1.0)[:, None]

    rgb *= (1 - 0.45 * hero.shine) * s.light

    # --- the tape, on top ----------------------------------------------------------------------
    worn = np.where(way["rail"], 1.0, 0.75 - 0.16 * (way["far"] - 1))
    if drive < 0.5:
        ink = c["chalk"] * lift + (c["dead"] * 0.6 + cool * 0.25) * (1 - lift)
        amount = 0.75 + 0.3 * lift
    else:
        ink = np.where((way["track"] % 2 == 1)[:, None], cool, hot) if storm > 0.5 else hot  # tracks in two inks
        ink = ink + (c["chalk"] - ink) * (np.clip(tone * 1.6 - 0.75, 0, 1) * 0.4)
        amount = 1.15 if storm > 0.5 else 1.0
    gain = k["tape"] * alive * s.hero_light * (min(1.0, max(0.0, slam - 1.5)) if slam < 3 else 1.0)
    rgb += ink * (block * worn * amount * gain)[:, None]
    # the heads: a hard chalk block on the tracks being printed
    if drive > 0.5:
        near = way["rail"] & (way["far"] < 0.16) & np.isin(way["track"], tracks)
        rgb += c["chalk"] * (near * st["head"] * gain * 1.2)[:, None]
    f.light("rewind", c["chalk"], 0.2 + 0.8 * lift)
    f.light("reload", hot, 0.2 + 0.8 * storm)
