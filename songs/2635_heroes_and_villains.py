"""A tiny theatre with one actor for both parts. The left half of the frame is a clean sky of blue bars, the
right half is a dirty purple zigzag, and a black line divides them. The hero is a tall white stroke with a gold
sash who walks top and bottom rails; over the line he turns into the villain, hunched, black, with green teeth
that chew the bass, and he only creeps along the floor. On the drop he fights himself: every snare whips him
across the line and swings a sword from that side's bottom corner, white then green. In the second fight both
are there at once and the stage itself tips over. In the quiet they stand on their two posts and bow.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Heroes & Villains", "artist": "Calyx/TeeBee", "bpm": 172, "seconds": 335}
SWATCHES = {"sky": "#0a8cff", "dirt": "#7a08c8", "white": "#f4f8ff", "gold": "#ffb000", "sneer": "#38ff10"}


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    return {
        "hero": Hero("bass", 60, 280), "score": Score(), "x": x, "y": y, "z": z,
        "front": np.where(z > 0.7, 1.0, 0.45).astype(np.float32), "stage": (z > 0.7).astype(np.float32),
        "clean": y * 0.8 + 0.5 * z + 0.6 * x,
        "dirty": y * 0.75 + 1.1 * np.abs((z * 1.5 + x * 1.5) % 1.0 - 0.5),
        "swing_l": np.arctan2(y + 1.12, x + 1.12), "swing_r": np.arctan2(y + 1.12, 1.12 - x),
        "at": -1.0, "side": -1, "count": 0, "wait": 9.0, "drift": 0.0, "cut": [9.0, 9.0], "tip": 0.0, "clock": 0.0,
    }


def add(rgb, colour, much):
    rgb += np.multiply.outer(much, colour)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, front, stage = st["x"], st["y"], st["front"], st["stage"]
    if f.discontinuity:
        st.update(cut=[9.0, 9.0], wait=9.0, tip=0.0)
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    fight = storm > 0.5
    both = fight and s.drops >= 2
    st["clock"] += beats
    st["wait"] += beats

    # Who's on: a speech is eight beats, then four, and in the fight every snare is a turn
    turn = False
    if ear.beat:
        st["count"] += 1
        turn = not fight and st["count"] % (8 if s.opened < 64 else 4) == 0
    if s.drop or fight and ear.snap and st["wait"] > 1.4 or fight and st["wait"] > 2.6:
        turn = True
    if turn:
        st["side"] *= -1
        st["wait"] = 0.0
        if drive > 0.5:
            st["cut"][int(st["side"] > 0)] = 0.0
    st["at"] += (st["side"] - st["at"]) * (1 - np.exp(-beats / (0.16 if fight else 0.45)))
    st["cut"] = [v + beats for v in st["cut"]]
    st["drift"] += beats * (0.05 + 0.13 * drive + 0.10 * storm)
    at = st["at"]

    # The stage tips over in the second fight, and every other scene of the first
    lean = 0.55 * np.sin(st["clock"] * np.pi / 16) if both or fight and s.scene % 2 else 0.0
    st["tip"] += (lean - st["tip"]) * (1 - np.exp(-beats / 2))
    line = x + st["tip"] * y

    # The two halves. The one he's standing in is lit, and the build shuts both down to a spotlight.
    hold = np.clip((s.togo - 1) / 15, 0, 1) * 0.8 if s.togo < 16 else 1.0
    body = alive * (0.25 + 0.75 * drive) * hold
    pump = 0.75 + 0.45 * ear.thump
    good = np.clip((0.35 - at) / 0.7, 0, 1)
    low = 0.09 + 0.06 * storm
    wide = 0.42 + 0.06 * storm
    bars = ((st["clean"] - st["drift"]) % 1.0 < wide) & (line < -0.05)
    mess = ((st["dirty"] + 1.4 * st["drift"]) % 1.0 < wide) & (line > 0.05)
    add(rgb, c["sky"], bars * front * (body * pump * (low + (0.75 - low) * good)))
    add(rgb, c["dirt"], mess * front * (body * pump * (low + (0.95 - low) * (1 - good))))

    # Swords: a blade swung from a bottom corner, with the air it cut still glowing
    for k, (ang, col) in enumerate((("swing_l", "white"), ("swing_r", "sneer"))):
        gone = st["cut"][k]
        if gone < 1.8 and drive > 0.3:
            tip = 1.62 - 1.75 * min(1.0, gone / 0.65) ** 0.7
            behind = st[ang] - tip
            blade = np.clip(1.6 - np.abs(behind) / 0.07, 0, 1)
            air = ((behind > 0) & (behind < 0.55)) * (1 - behind / 0.55) * 0.55
            power = min(1.0, (1.8 - gone) / 1.0) * (0.45 + 0.75 * storm)
            add(rgb, c[col], np.maximum(blade, air) * front * power)

    # The kick stamps on the boards at the line
    if drive > 0.3:
        add(rgb, c["gold"], (np.abs(np.abs(line) - 0.16) < 0.09) * front * (max(0.0, ear.thump - 0.25) * drive * 1.2))
    rgb *= (np.abs(line) > 0.05)[:, None] * s.light

    # The actor. In a quiet part, or the second fight, both of them are there.
    hl = s.hero_light * alive
    calm = drive < 0.4
    bow = 0.5 - 0.5 * np.cos(2 * np.pi * (st["clock"] % 16) / 16) if calm else 0.0
    parts = [(at, None)] if not (calm or both) else [(-abs(at), 0), (abs(at), 1)]
    voice = 0.65 + 0.5 * h.level
    for place, who in parts:
        bad = place > 0 if who is None else who == 1
        gap = np.abs(x - place)
        smear = 0.13 + 0.17 * min(1.0, abs(st["side"] - at))
        if not bad:
            tall = 1.05 - 1.1 * bow
            him = (gap < smear) & (y < tall)
            rgb *= (1 - him * stage)[:, None]
            sash = np.abs(y - 0.12) < 0.16
            add(rgb, c["white"], (him & ~sash) * stage * (hl * voice))
            add(rgb, c["gold"], (him & sash) * stage * hl * 1.1)
        else:
            tall = 0.35 + 0.25 * h.level - 0.7 * bow
            cloak = (gap < smear + 0.16) * stage
            rgb *= (1 - 0.95 * cloak)[:, None]
            teeth = (y * 4.5 - 0.5 * h.pitch) % 1.0 < 0.22 + 0.45 * h.level
            brow = np.abs(y - tall) < 0.09
            floor = (y < -0.85) & (np.abs(gap - smear) < 0.12)
            add(rgb, c["sneer"], ((teeth & (y < tall)) | brow | floor) * cloak * (hl * voice))
