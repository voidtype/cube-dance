"""An eagle riding a thermal. Two broad bronze wings, far wider than the cube, turn in one lazy
banked circle and climb a level each phrase, while the patchwork of ochre fields on the floor
shrinks into smaller and smaller squares. Each sung note spreads the pale fingers at the wingtips.

The drop folds the wings: a dead straight stoop down one post, roof to floor, and a gold flare
as it pulls out. Between stoops it rows hard on the bass, or flies low over a running hare.
From the second drop on there are two eagles, which lock talons and cartwheel through the frame.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Take Me High", "artist": "Ed Solo/Durazz", "bpm": 174, "seconds": 244}
SWATCHES = {"bronze": "#8a3206", "gold": "#ffb020", "pale": "#fff2cc", "ochre": "#b86a08",
            "stubble": "#6e5a12", "olive": "#2e4a10", "sky": "#1c5cff"}


def setup(cube):
    at = Place(cube)
    xyz = np.array(cube.xyz, np.float32)
    feet = cube.corner_xyz[cube.corner_xyz[:, 1] < 0][[0, 1, 3, 2]]
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "xyz": xyz, "feet": feet,
            "post": [np.hypot(xyz[:, 0] - c[0], xyz[:, 2] - c[2]) for c in feet],
            "foot": [np.linalg.norm(xyz - c, axis=1) for c in feet],
            "clock": 0.0, "turn": 0.6, "high": -0.55, "stoop": 99.0, "which": 0, "last": -1,
            "row": 0.0, "roll": 0.0, "fingers": 0.0, "hare": 0.0, "bump": 0.0}


def eagle(xyz, yaw, bank, at, lift, pitch=0.0, broad=1.35, deep=0.24):
    """How much each light is wing, leading edge and fingertip."""
    p = turned(xyz, yaw, pitch, bank, at)
    out = np.abs(p[:, 0])
    chord = broad - 0.12 * out
    sweep = p[:, 2] + 0.10 * out * out  # the wings curve back towards the tips
    thick = np.abs(p[:, 1] - lift * out + 0.05) - deep
    wing = np.clip(0.5 - np.maximum(thick, np.maximum(np.abs(sweep) - chord, out - 2.5)) / 0.04, 0, 1)
    lead = wing * np.clip((sweep - chord + 0.45) / 0.04, 0, 1)
    tip = wing * np.clip((out - 1.35) / 0.05, 0, 1) * (np.sin(sweep * 17) > 0)
    return wing, lead, tip


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    db = 0.0 if f.freeze else dt / s.span
    if f.discontinuity:
        st.update(stoop=99.0, clock=0.0, high=-0.55, last=-1)
    alive = min(1.0, 3 * f.energy)
    xyz = st["xyz"]
    st["clock"] += db
    st["bump"] = 1.0 if ear.beat else st["bump"] * np.exp(-db / 0.4)
    st["fingers"] = 1.0 if h.note else st["fingers"] * np.exp(-db / 1.1)
    storm = s.storm

    # Stoops: on the drop, then one every eight beats while it hunts
    scene = s.scene % 4 if s.drops else 0
    pair = storm > 0.5 and s.drops >= 2 and scene in (1, 3)
    hunting = storm > 0.5 and scene in (0, 2) and s.since < 900
    turnno = int(s.since // 8)
    if s.drop or hunting and ear.beat and turnno != st["last"] and s.since > 4:
        st["which"] = (st["which"] + (1 if s.drops < 2 else 2 if turnno % 2 else 1)) % 4
        st["stoop"], st["last"] = 0.0, turnno
    st["stoop"] += db
    dive = st["stoop"]

    # The climb: one level a phrase, and right down low again after a drop
    level = -0.75 + 0.34 * (int(st["clock"]) // 32 % 5)
    goal = level if storm < 0.5 else -0.15 + 0.35 * np.sin(st["clock"] * np.pi / 16)
    if storm > 0.5 and scene == 2:
        goal = -0.75
    st["high"] += (goal - st["high"]) * (1 - np.exp(-db / 5))
    high = st["high"]
    st["turn"] += (-1 if f.reverse else 1) * db * np.pi * 2 / (16 if storm < 0.5 else 8)
    a = st["turn"]

    # --- the fields: hard squares along the floor, smaller the higher it flies -------------
    if storm < 0.5 or scene == 2:
        size = [1.3, 0.87, 0.65, 0.43, 0.32][int(np.clip((high + 0.9) / 0.34, 0, 4))]
        ix = np.floor((xyz[:, 0] + 0.11) / size).astype(int)
        iz = np.floor((xyz[:, 2] + 0.23) / size).astype(int)
        kind = (ix * 7 + iz * 13 + ix * iz * 3) % 5
        floor = xyz[:, 1] < -1.18
        glow = alive * (0.45 + 0.35 * st["bump"] * s.drive)
        for k, name in ((0, "ochre"), (2, "stubble"), (3, "olive")):
            rgb += c[name] * (floor * (kind == k) * glow)[:, None]
    if storm > 0.5 and scene == 2:  # a hare running for it along the hedges
        st["hare"] = (st["hare"] + db / 3) % 4
        n = int(st["hare"])
        way = st["feet"][n] + (st["feet"][(n + 1) % 4] - st["feet"][n]) * (st["hare"] - n)
        near = np.linalg.norm(xyz - way, axis=1)
        rgb += c["pale"] * (near < 0.13 + 0.06 * st["bump"])[:, None] * 1.2

    # Warm air: a few sparks lifting up the posts with the hats
    rise = (g.up * 1.4 - st["clock"] * 0.10 * (0.7 + 0.6 * g.lane) + g.lane * 7) % 1.0
    rgb += c["ochre"] * (g.post * (rise < 0.035) * alive * (0.35 + 0.5 * ear.air) * (1 - storm))[:, None]
    rgb *= s.light

    # --- the eagle -------------------------------------------------------------------------
    folded = float(np.clip(1.4 - np.abs(dive - 0.5), 0, 1)) if dive < 2 else 0.0
    st["row"] += (ear.rumble - st["row"]) * (1 - np.exp(-db / 0.15))
    show = alive * (1 - folded)
    seen = s.hero_light if storm < 0.5 else 1.0
    if show > 0.01 and seen > 0.01:
        rowing = storm * (0.55 * st["bump"] - 0.15)
        birds = [(a, 0.50 + 0.15 * storm, (0.45 * np.sin(a), high, 0.45 * np.cos(a)), 0.13 + rowing, 0.0)]
        if pair:
            st["roll"] += db * np.pi / 4  # locked talons: round and round, one against the other
            r = st["roll"]
            birds = [(a / 4, r, (0, 0.5 * np.cos(r), 0), 0.25, 0.0),
                     (a / 4 + np.pi / 2, r + np.pi / 2, (0, -0.5 * np.cos(r), 0), 0.25, 0.0)]
        for n, (yaw, bank, place, lift, pitch) in enumerate(birds):
            wing, lead, tip = eagle(xyz, yaw, bank, place, lift, pitch,
                                    1.35 + 0.25 * storm, 0.24 + 0.16 * storm)
            body = 0.55 + 0.40 * storm + 0.30 * st["row"] * storm
            power = show * seen
            back = c["bronze"] if n == 0 else c["sky"] * 0.6
            rgb *= (1 - 0.8 * wing * power)[:, None]
            rgb += back * (wing * body * power)[:, None]
            rgb += c["gold"] * (lead * (0.55 + 0.5 * storm + 0.3 * st["bump"] * s.drive) * power)[:, None]
            rgb += c["pale"] * (tip * (0.3 + 1.0 * max(st["fingers"], 0.7 * h.level * h.shine)) * power)[:, None]

    # --- the stoop --------------------------------------------------------------------------
    if dive < 5:
        w = st["which"]
        big = 1.0 if s.since < 6 else 0.75
        beak = 1.45 - 2.8 * min(1.0, dive / 0.9) ** 1.7
        fade = np.exp(-max(0.0, dive - 0.9) / 0.5)
        above = xyz[:, 1] - beak
        streak = (st["post"][w] < 0.42) * (above > 0) * (0.35 + 0.65 * np.exp(-above / 0.5))
        rgb += c["pale"] * (streak * fade * 1.3 * big)[:, None]
        for side in (1, 3):  # the folded wings, trailing behind down both neighbours
            v = xyz[:, 1] - beak - 0.55
            rgb += c["gold"] * ((st["post"][(w + side) % 4] < 0.42) * (v > 0) * (v < 1.3) * fade * 0.9 * big)[:, None]
        if dive > 0.85:  # pulling out
            t = dive - 0.85
            gone = st["foot"][w] - 1.35 * t
            flare = (gone < 0) * (gone > -0.55 - 0.25 * t) * np.exp(-t / 3.0)
            rgb += c["gold"] * (flare * 1.25 * big)[:, None]
            rgb += c["pale"] * ((np.abs(gone + 0.05) < 0.07) * np.exp(-t / 1.6) * big)[:, None]
