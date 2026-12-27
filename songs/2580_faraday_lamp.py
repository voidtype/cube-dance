"""Safe inside a Faraday cage. A lamp of warm milk-white sits in the middle, and its round light falls on the
front of the cage, with a small glow on the bars at the back. Outside, two fat steel domes on the top front corners swell with
the bass and spit: violet arcs leave them, crawl in along the rail, meet the edge of the lamplight, feel for a
gap, give up and slide down a post to earth.

The mesh itself is dark, and nobody sees it until the drop. Then the machine throws everything: solid plates of
electric white slam the left half of the front on the kick and the right half on the snare, and the half that
isn't hit is black. It never gets past the lamp, which only breathes. In the last bar before a drop everything
else holds its breath, so the lamp is alone. Later scenes send the plates streaming down to earth, or close them up
bigger. The second drop's plates are pure violet, and arcs come from all four domes.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Protection", "artist": "Culture Shock", "bpm": 174, "seconds": 339}
SWATCHES = {"milk": "#ffcf8a", "violet": "#6a18ff", "white": "#cfe6ff", "steel": "#2f62a8", "earth": "#3a0a8c"}
FRONT = (3, 7)  # the two top front corners, where the domes stand


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = ((p[np.arange(cube.n), axis] + 1) / 2).astype(np.float32)
    # The lamp's light is round: metres from the middle of the front, or a small glow on the bars behind
    heart = np.where(at.z > 0.7, np.hypot(cube.xyz[:, 0], cube.xyz[:, 1]), np.where(at.z < -0.7, 0.92, 9.0) + 4.0 * np.abs(along - 0.5)).astype(np.float32)
    legs = {}
    for c in (3, 7, 2, 6):
        for d in (4, 2, 1):
            legs[c, d] = cube.route(c, c ^ d)
    gaps = (at.gaps * 2.6).astype(np.float32)
    domes = [(ids, gaps[ids, c]) for c in (3, 7, 2, 6) for ids in [np.flatnonzero(gaps[:, c] < 1.05)]]
    feet = [(ids, gaps[ids, c]) for c in (1, 5, 0, 4) for ids in [np.flatnonzero((gaps[:, c] < 0.95) & (at.up < 0.15))]]
    f32 = lambda v: np.asarray(v, np.float32)
    return {
        "hero": Hero("bass", 45, 240), "score": Score(), "at": at, "along": along, "heart": heart, "legs": legs,
        "domes": domes, "feet": feet, "front": f32(at.z > 0.7), "rest": f32(at.z <= 0.7), "left": f32((at.z > 0.7) & (at.x < 0)),
        "right": f32((at.z > 0.7) & (at.x >= 0)), "down": (1 - at.up).astype(np.float32),
        "shade": np.where(at.z > 0.8, 1.0, 0.45).astype(np.float32),
        "arcs": [], "earth": np.zeros(4), "spit": np.zeros(4), "clock": 0.0, "roll": 0.0, "kick": 0.0, "snare": 0.0,
        "wait": 0.0, "turn": 0,
    }


def spit(s, which, fast):
    """An arc leaves dome number ``which``."""
    s["arcs"] = s["arcs"][-7:] + [[0.0, which, fast, 0.24 + 0.05 * (s["turn"] % 3)]]
    s["spit"][which] = 1.0
    s["turn"] += 1


def render(f, rgb):
    s, c = f.state, f.colour
    h, at = s["hero"], s["at"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["arcs"].clear()
        s["earth"][:] = s["spit"][:] = 0
    alive = min(1.0, 4 * f.energy)
    s["clock"] += beats
    drive, storm = sc.drive, sc.storm
    hold = float(np.clip((sc.togo - 0.5) / 6, 0.0, 1.0)) if sc.togo < 6.5 else 1.0
    second = sc.drops >= 2

    # What the drums do: kicks and snares each own one dome and one pair of sides
    s["kick"] *= np.exp(-beats / 0.55)
    s["snare"] *= np.exp(-beats / 0.6)
    s["spit"] *= np.exp(-beats / 0.5)
    s["earth"] *= np.exp(-beats / 0.8)
    if ear.beat and drive > 0.4:
        odd = ear.beats % 2
        s["kick"], s["snare"] = 1.0 - odd, float(odd)           # one half at a time, never both
        s["spit"][odd] = 1.0
        if storm > 0.4 or not s["arcs"]:                        # before the drop, one arc at a time
            spit(s, odd, 1.0)
        if storm > 0.4 and second:
            spit(s, 3 - odd, 1.0)
    s["wait"] -= beats
    if drive <= 0.4 and s["wait"] < 0 and (h.note or ear.snap or s["wait"] < -4):
        spit(s, s["turn"] % 2, 0.45)
        s["wait"] = 2.0

    # --- the mesh ---------------------------------------------------------------------
    scene = sc.scene % 3
    s["roll"] += beats * (0.5 if scene == 1 else 0.0)
    cells = 4 if scene == 2 and storm > 0.4 else 8
    place = s["along"] * cells
    if scene == 1 and storm > 0.4:
        place = np.where(at.post, s["down"] * cells - s["roll"] * 2, np.abs(s["along"] - 0.5) * cells - s["roll"] * 2)
    wire = np.abs(place % 1.0 - 0.5)
    plate = ((wire < (0.30 if scene == 1 else 0.42)) & ~at.corner).astype(np.float32)
    slam = float(np.exp(-sc.since / 0.5)) if sc.since < 2 else 0.0
    a, b = s["kick"], s["snare"]
    shown = float(np.clip((storm - 0.35) * 4, 0, 1)) if sc.drops else 0.0
    glare = s["left"] * np.float32(a) + s["right"] * np.float32(b)
    if slam:                                                    # the hit itself goes right through the cage
        glare = glare + s["rest"] * (wire < 0.23) * np.float32(slam)
    tint = c["violet"] * 1.1 if second else c["white"]
    rgb += (plate * glare * np.float32(shown))[:, None].astype(np.float32) * tint

    # --- the domes, fat with bass -------------------------------------------------------
    swell = 0.40 + 0.38 * h.level + 0.10 * np.sin(s["clock"] * 0.8) * (1 - drive)
    for i in range(4):
        ids, gap = s["domes"][i]
        far = gap - np.float32(swell)
        body = np.clip(0.5 - far / 0.05, 0, 1)
        rim = np.clip(1.4 - np.abs(far + 0.05) / 0.06, 0, 1)
        on = 0.45 + 0.55 * s["spit"][i] if i < 2 else 0.7 * s["spit"][i]
        if on < 0.05:
            continue
        flash = c["steel"] * np.float32(on) + c["white"] * np.float32(0.8 * s["spit"][i] ** 2)
        rgb[ids] += body[:, None] * flash + rim[:, None] * (c["violet"] * np.float32(on * (0.4 + 0.9 * h.level)))

    # --- arcs: in along the rail, back again, then down the post to earth ----------------------
    for arc in s["arcs"]:
        arc[0] += beats * arc[2]
        age, c0 = arc[0], FRONT[arc[1]] if arc[1] < 2 else (2, 6)[arc[1] - 2]
        if age < 1.0:                                           # crawling, and feeling at the lamp's edge
            idx, along = s["legs"][c0, 4]
            idx2, along2 = s["legs"][c0, 1]
            head = arc[3] * min(1.0, age * 2.2) + 0.03 * np.sin(age * 40)
            for ids, way in ((idx, along), (idx2, along2)):
                jag = 0.05 * np.sin(at.lane[ids] * 40 + np.floor(age * 8) * 2.1)
                lit = np.clip((head + jag - way) * 25, 0, 1)
                hot = np.clip(1 - np.abs(head + jag - way) / 0.05, 0, 1)
                rgb[ids] += lit[:, None] * c["violet"] * 1.1 + hot[:, None] * c["white"] * 1.2
        if 0.6 < age < 2.4:                                     # sliding off
            idx, along = s["legs"][c0, 2]
            head = (age - 0.6) * 1.0
            jag = 0.06 * np.sin(at.lane[idx] * 50 + np.floor(age * 8) * 1.7)
            behind = head + jag - along
            lit = np.clip(behind * 25, 0, 1) * np.clip((0.38 - behind) * 8, 0, 1)
            hot = np.clip(1 - np.abs(behind - 0.03) / 0.06, 0, 1)
            rgb[idx] += lit[:, None] * c["violet"] * 1.2 + hot[:, None] * c["white"] * 1.2
            if head > 0.92:
                s["earth"][arc[1]] = max(s["earth"][arc[1]], 0.8)
    s["arcs"] = [arc for arc in s["arcs"] if arc[0] < 2.4]
    for i in range(4):                                          # the ground takes it
        if s["earth"][i] > 0.03:
            ids, gap = s["feet"][i]
            rgb[ids] += (np.clip((0.9 - gap) * 6, 0, 1) * np.float32(s["earth"][i]))[:, None] * c["violet"]

    rgb *= np.float32(alive * sc.light * hold)

    # --- the lamp: nothing gets in, and nothing makes it flicker -----------------------------------
    reach = 1.02 + 0.02 * np.sin(s["clock"] * np.pi / 8)
    safe = np.clip((reach - s["heart"]) / 0.012, 0, 1)
    rgb *= (1 - safe)[:, None]
    core = np.clip((reach - s["heart"]) / 0.12, 0.5, 1)
    rgb += (safe * core * s["shade"] * np.float32(alive * 0.9))[:, None] * c["milk"]
