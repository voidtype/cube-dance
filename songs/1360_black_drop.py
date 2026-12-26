"""The transit of Venus, June 2012. The front of the frame is cut by one huge, dull tangerine sun: its corners stay dark, so it
reads as round. A perfectly black dot with a thin pale halo creeps across its top in a straight line and takes the whole build.
Kicks send the sun's heat back down the four side rails. At the drop the dot touches the rim, stretches into a black tear and
snaps, and the edge flares from that point all the way round. Then the sun burns: tongues of fire leap back from the front rim
with the bass, black dots jump round it on the snare, rings blow out of its middle, and it shrinks to a turning crescent."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "2012", "artist": "Enei/Eastcolors", "bpm": 175.0, "seconds": 307}
SWATCHES = {"sun": "#f05a08", "blood": "#a80f00", "limb": "#ffd27a", "halo": "#9fe8e0"}
RIM = 1.64  # the sun's radius in metres, seen from the front


def setup(cube):
    x, y, z = (cube.xyz[:, i].astype(np.float32) for i in range(3))
    turn = (np.arctan2(y, x) / TAU % 1.0).astype(np.float32)
    return {"hero": Hero("lead", 300, 1000), "score": Score(), "at": Place(cube), "x": x, "y": y,
            "deep": np.clip((1.3 - z) / 2.6, 0, 1), "turn": turn, "r": np.hypot(x, y), "front": z > 0.98,
            "grit": 0.72 + 0.28 * np.sin(9 * x + 2 * np.sin(7 * y)) * np.sin(8 * y + 1.7),
            "path": 0.0, "win": 0.0, "roll": 0.0, "dots": 0.0, "goal": 0.0, "halo": 0.0, "kick": 0.0, "snare": 0.0,
            "rings": [], "crescent": 0.0, "leap": 0.0}


def apart(a, b):
    """Distance round a circle, in turns."""
    return 0.5 - np.abs((a - b) % 1.0 - 0.5)


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    ear, h, beats = s.ear, st["hero"], f.dt / s.span
    x, y, deep, turn, r, front = (st[k] for k in ("x", "y", "deep", "turn", "r", "front"))
    if f.discontinuity:
        st["rings"], st["path"] = [], 0.0
    alive = min(1.0, 3 * f.energy)
    win = s.storm > 0.5 or s.drops > 0 and s.drive > 0.8 and s.togo > 32
    if st["win"] and not win:
        st["path"] = 0.0  # the next transit
    st["win"] = win
    st["kick"] = 1.0 if ear.beat and s.drive > 0.3 or ear.kick else st["kick"] * np.exp(-beats / 0.45)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.4)
    st["halo"] = 1.0 if h.note else st["halo"] * np.exp(-beats / 0.8)
    if ear.kick or ear.beat and s.drive > 0.5:
        st["rings"] = st["rings"][-3:] + [0.0]
    st["rings"] = [a + beats for a in st["rings"] if a < 2.2]
    boil = np.sin(TAU * (5 * turn + st["roll"])) + np.sin(TAU * (8 * turn - 1.6 * st["roll"]) + 1.0)
    st["roll"] += beats * (0.05 + 0.10 * ear.rumble)

    if not win:
        # --- the transit -------------------------------------------------------
        if s.togo < 90:
            st["path"] += (1 - st["path"]) * min(1.0, beats / max(s.togo, 0.5))
        else:
            st["path"] = min(0.7, st["path"] + beats / 170)
        dusk = float(np.clip((s.togo - 1) / 7, 0.12, 1)) if s.togo < 90 else 1.0
        face = front * np.clip((RIM - r) / 0.03, 0, 1)
        edge = np.clip((r - RIM + 0.17) / 0.05, 0, 1) * face
        warm = (0.20 + 0.16 * ear.rumble + 0.05 * boil * s.drive) * st["grit"]
        rgb += c["sun"] * (face * warm * alive * dusk)[:, None]
        rgb += c["limb"] * (edge * (0.22 + 0.5 * st["kick"] * s.drive + 0.4 * st["snare"] * s.drive) * alive * dusk)[:, None]
        # Heat leaving: a hard block down the side rails for each kick
        for age in st["rings"]:
            on = (np.abs(deep - 0.12 - 0.62 * age) < 0.085) & ~front & (r > 1.2)
            rgb[on] += c["sun"] * (0.75 * alive * dusk * max(0.0, 1 - age / 1.7))
        # The planet, last and blackest
        gap = np.hypot(x - (2 * st["path"] - 1) * 1.02, y - 1.3)
        gap = np.where(front, gap, 9.0)
        rgb[gap < 0.40] = 0
        rgb *= s.light
        ring = (gap >= 0.31) & (gap < 0.42)
        rgb[ring] = c["halo"] * ((0.45 + 0.75 * st["halo"]) * alive * s.hero_light)
        return

    # --- the sun let go ------------------------------------------------------------
    second = s.drops > 0 and s.drops % 2 == 0
    way = -1.0 if second else 1.0
    scene = (s.scene + second) % 3
    if ear.snap or s.drop:
        st["goal"] += way / 8
    st["dots"] += (st["goal"] - st["dots"]) * (1 - np.exp(-beats / 0.10))
    st["crescent"] += beats * way / 16
    st["leap"] += (ear.rumble - st["leap"]) * min(1.0, beats / 0.15)
    tongue = np.clip(0.5 + 0.32 * boil, 0, 1)
    tall = 0.09 + (0.20 + 0.65 * st["leap"]) * tongue**1.6 + 0.22 * st["kick"]
    glow = np.ones(f.cube.n, np.float32)
    if scene == 1:  # rings blown out from the middle, over the rim and away
        far = np.where(front, (r - 1.28) / 0.56 * 0.45, 0.45 + deep)
        glow = front * (0.15 + 0.4 * tongue)
        for age in st["rings"]:
            glow = np.maximum(glow, (np.abs(far - 0.02 - 0.42 * age) < 0.12) * max(0.0, 1.3 - 0.4 * age))
        tall = np.maximum(tall, 1.1)
    elif scene == 2:  # nearly covered: a crescent, turning
        glow = np.clip((0.27 + 0.05 * st["kick"] - apart(turn, st["crescent"])) / 0.02, 0, 1)
        glow = np.maximum(glow, 0.9 * st["snare"] * (apart(turn, st["crescent"] + 0.5) < 0.05))
    lit = np.clip((tall - deep) / 0.02, 0, 1) * glow
    heat = np.clip(deep / np.maximum(tall, 0.1), 0, 1)
    core = np.clip(1 - 2.6 * heat, 0, 1) * np.clip(1.7 * tongue - 0.75, 0, 1) * (0.45 + 0.4 * st["kick"])
    tone = c["blood"] + (c["sun"] - c["blood"]) * np.clip(1.5 - 1.4 * heat, 0, 1)[:, None]
    tone = tone + (c["limb"] - tone) * core[:, None]
    rgb += tone * (lit * (0.16 + 0.75 * tongue**1.5 + 0.30 * st["kick"]) * alive)[:, None]
    # The black dots, cut out of the fire, with a pale halo for every note
    if scene != 1:
        count = 4 if second else 3
        gap = apart(turn * count, (st["dots"] + 0.125) * count) / count
        hole = gap < 0.036
        rgb[hole & (deep < 0.5)] = 0
        rim = (gap >= 0.030) & (gap < 0.043) & front
        rgb[rim] = c["halo"] * ((0.35 + 0.65 * st["halo"]) * alive)
    # The drop: the tear at the rim snaps, and the edge flares from there right round
    if s.since < 3:
        off = apart(turn, 0.125)
        open_to = 0.10 + 0.42 * s.since
        rgb[off > open_to] = 0
        rgb[(np.abs(off - open_to) < 0.03) & (deep < 0.6)] = c["limb"]
        tear = front & (off < 0.07 * max(0.0, 1 - s.since / 1.5))
        rgb[tear] = 0
    rgb *= s.light
