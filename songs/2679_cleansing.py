"""A squeegee on the fortieth floor. The front of the cube is a window blind with grey city grime, and one hard rubber
blade with a wet white edge draws down it, half the glass at a time and its twin half a stroke behind, leaving it clean and black. Each clear note sends
a dirty bead running down from the blade. At the drop the blade turns on its side and carves the big S without lifting,
side to side to the floor, and raw tangerine sunrise breaks in slabs through everything it has cleaned. The bass opens
the slabs, the kick shoves them along and the snare flings water off the blade. Then suds slide down the glass and he
does it again the other way round. Every second drop the sun burns just as hard through the other three sides.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cleansing (Mat Zo remix)", "artist": "Noisia & Former", "bpm": 126.0, "seconds": 320}
SWATCHES = {"grime": "#7d8794", "wet": "#eaf6ff", "red": "#ff1c08", "tangerine": "#ff5a00", "gold": "#ffb428"}
TAU = 2 * np.pi
BEADS = 8


def setup(cube):
    x, y, z = (cube.xyz[:, i].astype(np.float32) for i in range(3))
    at = Place(cube)
    front = z > 0.85
    # grime: thick on the front, thinner round the sides: grains in uneven smears
    smear = 0.6 + 0.4 * np.sin(2.3 * x + 1.7 * y) * np.sin(3.1 * y - 1.3 * x + 0.7)
    streak = np.sin(9.0 * y + 3.0 * np.sin(2.1 * x + z)) + np.sin(7.0 * (x + z) + 1.3) > -0.5
    dirt = np.where(streak & (at.grain > 0.15), 0.45 + 0.6 * at.grain * smear, 0.0) * np.where(front, 1.0, 0.55 * (z > -0.6))
    return {"hero": Hero("lead", 380, 900), "score": Score(), "at": at, "x": x, "y": y, "z": z, "front": front,
            "dirt": dirt.astype(np.float32), "clean": np.zeros(cube.n, np.float32),
            "slant": (0.62 * y + 0.30 * x + 0.42 * z).astype(np.float32), "height": np.clip(0.5 + y / 2.6, 0, 1),
            "stroke": 0.0, "side": -1.0, "phase": 0.0, "mirror": 1.0, "first": True, "raging": False, "push": 0.0,
            "wide": 0.4, "kick": 0.0, "shaft": 0.0, "level": 0.0, "splash": 9.0, "from": (0.0, 0.0),
            "bead": np.full((BEADS, 3), 9.0), "next": 0, "gap": 9.0}


def blade_at(p, mirror):
    """Where the blade is on its S: ``p`` counts the four strokes. It crosses, then turns down the post."""
    row = min(3, int(p))
    q = min(1.0, p - row)
    go = np.clip(q / 0.72, 0, 1)
    go = go * go * (3 - 2 * go)
    down = np.clip((q - 0.72) / 0.28, 0, 1) if row < 3 else 0.0
    way = mirror if row % 2 == 0 else -mirror
    return way * (2.3 * go - 1.15), 1.15 - (row + down) * 0.767


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    x, y, front, clean = st["x"], st["y"], st["front"], st["clean"]
    if f.discontinuity:
        clean[:] = 0
        st["bead"][:] = 9.0
        st.update(stroke=0.0, phase=0.0, splash=9.0)
    alive = min(1.0, 4 * f.energy)
    st["gap"] += beats
    st["splash"] += beats
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.35)
    st["raging"] = s.togo > 8 and (s.drops > 0 and s.drive > (0.4 if st["raging"] else 0.7) or s.storm > 0.8)
    note = h.note and st["gap"] > 0.45
    if note:
        st["gap"] = 0.0

    if not (st["raging"] or s.since < 16):
        # --- blind glass ------------------------------------------------------------------------
        clean *= np.exp(-beats / 9)
        near = np.clip(s.togo / 8, 0.12, 1.0)
        st["stroke"] += beats / 7
        if st["stroke"] >= 1:
            st["stroke"] = 0.0
        t = st["stroke"]
        blades = []
        for side, t in ((st["side"], t), (-st["side"], (t + 0.5) % 1.0)):
            by = 1.45 - 2.95 * (t + 0.02 * np.sin(TAU * 7 * t))  # it judders once a beat
            mine = front & (x * side > 0)
            clean[mine & (np.abs(y - by - 0.14) < 0.17)] = 1.0
            blades.append((side, by, mine))
        rgb += c["grime"] * (st["dirt"] * (1 - clean) * alive * near * (0.62 + 0.38 * ear.thump))[:, None]
        rgb *= s.light
        for bead in st["bead"]:  # dirty water running down
            if bead[1] > -1.5:
                bead[2] += 1.1 * beats
                bead[1] -= bead[2] * beats
                r = front & (np.abs(x - bead[0]) < 0.24) & (y > bead[1]) & (y < bead[1] + 0.42)
                rgb[r] = c["tangerine"] * (0.9 * alive)
        if note:
            i = st["next"] % BEADS
            st["next"] += 1
            side, by, _ = blades[i % 2]
            st["bead"][i] = side * (1.18 if i % 4 < 2 else 0.35), by, 0.25
        for _, by, mine in blades:
            rgb[mine & (y > by + 0.13) & (y < by + 0.30)] = 0
            rgb[mine & (np.abs(y - by) < 0.13)] = c["wet"] * (alive * s.hero_light * (0.75 + 0.25 * h.level))
        st["phase"], st["first"] = 0.0, True
        return

    # --- the S, and the sun -----------------------------------------------------------------------
    if s.drop:
        st.update(phase=0.0, first=True, mirror=1.0)
        clean[:] = 0
    big = s.drops % 2 == 0
    clean[~front] = 1.0  # the sun is already up behind the other three sides
    st["phase"] += beats
    length = 4.0 if st["first"] else 8.0  # the first S is the fastest
    p = st["phase"]
    if p >= length + 7:
        st["phase"], st["first"], p = 0.0, False, 0.0
        st["mirror"] = -st["mirror"]
        clean[:] = 0
    suds = p - length - 5  # 0 to 2 while they slide down the glass
    if p < length:
        bx, by = blade_at(4 * p / length, st["mirror"])
    else:  # polishing: quick strokes straight across, high and low by turns
        turn = p - length
        bx = 1.15 * np.sin(TAU * turn / 2)
        by = 1.15 if int(turn / 2) % 2 else -1.15
    box = (np.abs(x - bx) < 0.30) & (np.abs(y - by) < 0.46) & front
    clean[box] = 1.0
    st["push"] += beats * (0.10 + 0.55 * st["kick"])
    st["wide"] += (0.36 + 0.32 * ear.rumble - st["wide"]) * (1 - np.exp(-beats / 0.12))
    across = (st["slant"] * 1.15 - st["push"]) % 1.0
    sun = clean * (across < st["wide"]) * np.where(front, 1.0, 0.95 if big else 0.6)
    if suds > 0:
        line = 1.4 - 1.5 * suds
        sun = sun * (y < line)
    # red low, tangerine, gold at the top, in hard steps
    tone = st["height"] + 0.12 * st["kick"]
    band = np.where(tone < 0.30, 0, np.where(tone < 0.80, 1, 2))
    colours = np.stack((c["red"], c["tangerine"], c["gold"]))
    rgb += colours[band] * (sun * (0.72 + 0.35 * st["kick"]))[:, None]
    rgb += c["grime"] * (st["dirt"] * (1 - clean) * 0.45)[:, None]
    if note:  # a clear note is a shaft of plain gold light at its own height
        st["shaft"], st["level"] = 1.0, -1.1 + 2.2 * float(np.clip(h.pitch, 0, 1))
    st["shaft"] *= np.exp(-beats / 0.5)
    if st["shaft"] > 0.05:
        rgb += c["gold"] * ((np.abs(y - st["level"]) < 0.17) * clean * front * st["shaft"])[:, None]
    if suds > 0:
        foam = front & (y > line) & (st["at"].grain > 0.45) & (y < line + 0.9)
        rgb[foam] = c["wet"] * 0.75
    if ear.snap and st["splash"] > 0.6:
        st["splash"], st["from"] = 0.0, (bx, by)
    if st["splash"] < 1.2:  # water off the blade
        r = np.hypot(x - st["from"][0], y - st["from"][1])
        ring = (np.abs(r - 0.35 - 1.7 * st["splash"]) < 0.24) & (st["at"].grain > 0.4)
        rgb += c["wet"] * (ring * front * (1 - st["splash"] / 1.2))[:, None]
    rgb[box] = 0
    rgb[box & ((np.abs(x - bx) < 0.12) | (np.abs(y - by) > 0.38))] = c["wet"]
    rgb *= s.light
