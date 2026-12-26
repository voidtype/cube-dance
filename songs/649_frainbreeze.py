"""A slush headache. Ice-blue syrup is sucked up a striped straw (two once it gets loud), a gulp for every low note, and where it
lands in the top corner frost ferns grow out along the ceiling, one spiky crystal for every note of the tune.

The drop is the brain freeze: long glassy needles are driven down from the ceiling on the beat, some down a post,
others in through a top rail and out through the floor. From there each eight bars has a colour of its own. Blue: straws
gulping, needles stabbing in between. White: needles slam down opposite corners and crack the ice along the rails.
Berry: it all melts, raspberry runs down both front posts, floods the floor and creeps away down the sides. Before every
change it cuts to one straw, sucking at the bottom of the cup.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "FrainBreeze", "artist": "Pegboard Nerds", "bpm": 108, "seconds": 233}
SWATCHES = {"slush": "#0a7dff", "glass": "#7fe6ff", "frost": "#eefcff", "berry": "#ff0f58", "night": "#041a4a"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    ends = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)], np.float32)  # the straw is the first
    column = [np.flatnonzero((x * a > 0.84) & (z * b > 0.84) | (x * a > 0.72) & (z * b > 0.72) & (np.abs(y) < 0.84))
              for a, b in ends]  # every strip of the post, the inner ones too
    walk = (np.abs(x - 1) + 1.7 * np.abs(y - 1) + np.abs(z - 1)) / 2  # edges from the straw's top corner, down is slow
    side = np.minimum(np.minimum(np.abs(np.abs(x) - 0.93), np.abs(np.abs(z) - 0.93)), 0.2)
    # Fern: solid by the corner, thinning to loose barbs, and each strip of lights ends somewhere else
    barb = (walk * 7 + 7 * side + 0.3 * at.lane) % 1.0
    fern = barb < np.clip(1.05 - 0.75 * walk, 0.3, 1)
    rag = walk * (1 + 0.9 * at.lane) + 0.03 * at.grain
    # In the freeze a second fern grows from the other front corner to meet it
    walk2 = (np.abs(x + 1) + 1.7 * np.abs(y - 1) + np.abs(z - 1)) / 2
    fern2 = (walk2 * 7 + 7 * side + 0.3 * at.lane) % 1.0 < np.clip(1.05 - 0.75 * walk2, 0.3, 1)
    rag2 = walk2 * (1 + 0.9 * at.lane) + 0.03 * at.grain
    # Needles through the top and the floor, leaning a little
    rails = []
    for a, b in ((0.35, 1), (-0.45, 1), (1, 0.3), (1, -0.4), (-0.3, -1), (0.5, -1), (-1, -0.35), (-1, 0.45)):
        lean = 0.22 * (1 if abs(b) == 1 else -1)
        a2, b2 = (a + lean, b) if abs(b) == 1 else (a, b + lean)
        rails.append((np.flatnonzero((y > 0.8) & (np.abs(x - a) < 0.22) & (np.abs(z - b) < 0.22)),
                      np.flatnonzero((y < -0.8) & (np.abs(x - a2) < 0.15) & (np.abs(z - b2) < 0.22))))
    foot = [np.abs(x - a) + np.abs(z - b) + 4 * (y > -0.84) for a, b in ends]
    return {"hero": Hero("lead", 320, 1000), "score": Score(), "x": x, "y": y, "z": z, "column": column,
            "rag": rag.astype(np.float32), "fern": fern, "fern2": fern2,
            "rag2": rag2.astype(np.float32), "rails": rails, "foot": foot, "lane": at.lane.astype(np.float32),
            "grain": at.grain, "syrup": np.full(4, 0.05), "gulp": 0.0, "grow": 0.0, "goal": 0.0, "tip": 0.0,
            "post": np.full(4, 99.0), "rail": np.full(8, 99.0), "drips": [], "pool": np.zeros(4), "n": 0, "last": 0, "rise": 0.0, "full": False,
            "mark": 0, "part": 0, "run": 0.0, "flood": 0.0, "corner": [np.abs(x - a) + np.abs(z - b) for a, b in ends],
            "ends": np.abs(y) > 0.7, "floor": y < -0.7, "front": z > 0.7}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["drips"].clear()
        st["post"][:], st["rail"][:], st["pool"][:], st["goal"], st["grow"] = 99, 99, 0, 0, 0
        st["mark"], st["run"], st["flood"] = 0, 0.0, 0.0
    y = st["y"]
    # Half-time beats leave long gaps, so go by loudness as well as the kick
    if s.drop or s.drive > 0.55 or f.energy > 0.6:
        st["full"] = True
    elif s.drive < 0.4 and f.energy < 0.4 and s.since > 16:
        st["full"] = False
    cold = st["full"] and (s.drops > 0 or s.opened >= 24)
    # 0 needles and straws, 1 straws alone: blue. 2 crossing needles: white. 3 the melt: berry.
    scene = (0, 2, 3, 1, 2, 3)[s.scene % 6] if cold else -1
    if s.scene != st["last"]:  # every eight bars the fern melts off and starts again
        st["last"], st["goal"] = s.scene, 0.12
        st["mark"], st["run"], st["flood"] = ear.beats, 0.0, 0.0
        if cold:  # the change hits: every needle at once
            st["post"][:], st["rail"][:] = 0.0, 0.0
    if s.drop:
        st["mark"], st["run"], st["flood"] = ear.beats, 0.0, 0.0
    cut = cold and ear.beats - st["mark"] >= 28  # four beats of one lonely straw before each change
    st["post"] += beats
    st["rail"] += beats

    # --- the straws ----------------------------------------------------------------
    straws = 1 if cut else 4 if scene == 1 else 0 if scene in (2, 3) else 1
    second = 3 if st["full"] and (not cold or scene == 0) and not cut else -1  # the other front post, once the drums are in
    if (ear.kick or ear.beat) and alive > 0.1:
        st["gulp"] = 1.0
    st["gulp"] *= np.exp(-beats / 0.45)
    st["rise"] += beats * (0.25 + 1.6 * st["gulp"])
    for k in range(4):
        to = (0.25 + 0.95 * max(ear.rumble, st["gulp"])) * alive if k < straws or k == second else 0.0
        if scene == 1 and not cut:  # gulping in turn
            to = 1.1 * alive if ear.beats % 4 in (k, (k + 1) % 4) else 0.12
        st["syrup"][k] += (to - st["syrup"][k]) * (1 - np.exp(-beats / (0.22 if to > st["syrup"][k] else 0.8)))
        if k >= straws and k != second and cold:  # the blue is gone at once when the colour changes
            st["syrup"][k] = 0.0
        if st["syrup"][k] < 0.02 or scene == 0 and not cut and st["post"][k] < 4:
            continue
        idx = st["column"][k]
        up = (y[idx] + 1) / 2
        twist = (up * 3.2 + 0.25 * (st["x"][idx] - st["z"][idx]) * 6) % 1.0 < 0.3
        level = st["syrup"][k]
        wet = up < level
        bubble = (up * 5 - st["rise"] + st["lane"][idx]) % 1.0 < 0.16
        rgb[idx] += c["frost"] * (twist & ~wet)[:, None] * (0.10 * alive)
        rgb[idx] += (c["slush"] * 0.85)[None] * (wet * (0.55 + 0.45 * st["gulp"]))[:, None]
        rgb[idx] += c["glass"] * (wet & bubble)[:, None] * 0.6
        rgb[idx] += c["frost"] * (np.abs(up - level) < 0.035)[:, None] * 0.9

    # --- brain freeze ----------------------------------------------------------------
    if cold and ear.beat and not cut:
        n = st["n"] = st["n"] + 1
        if scene == 0:
            st["post"][(0, 2, 1, 3)[n % 4]] = 0.0
        elif scene == 2 and n % 2 == 0:  # opposite corners, then the other two
            st["post"][[0, 2] if n % 4 == 0 else [1, 3]] = 0.0
        elif scene == 3:  # the front posts belong to the melt
            st["post"][1 + n % 2] = 0.0
        if scene != 2 or n % 2:
            st["rail"][[(3 * n) % 8, (3 * n + 4) % 8]] = 0.0
    if s.drop:
        st["post"][:], st["rail"][:] = 0.0, 0.0
        st["goal"] = 1.0
    ice, drip = (c["berry"], c["glass"]) if scene == 3 else (c["frost"] if scene == 2 else c["glass"], c["berry"])
    stay = 3.2 if scene == 2 else 4  # beats until a needle has melted
    if scene == 2 and not cut:
        # Where a pair goes in, cracks run out from its corners along the ceiling and the floor
        for k in range(4):
            age = st["post"][k]
            if age < 3:
                gap, far = st["corner"][k], 1.05 * min(1.0, age / 0.7)
                crack = st["ends"] & (gap < far) & (gap > far - 0.75 + 0.3 * st["lane"])
                rgb += c["frost"] * (crack * (0.95 * np.exp(-age / 1.8)))[:, None]
    if scene == 3 and not cut:
        # The melt: berry down both front posts in lurches, then over the floor. At half time it runs again.
        into = ear.beats - st["mark"]
        to = min(1.15, 0.20 * (into % 16 + 1))
        st["run"] = 0.0 if to < st["run"] - 0.5 else st["run"] + (to - st["run"]) * (1 - np.exp(-beats / 0.2))
        st["flood"] += (np.clip(0.18 * (into - 2), 0, 2.15) - st["flood"]) * (1 - np.exp(-beats / 0.25))
        beat = st["gulp"]
        for k in (0, 3):
            idx = st["column"][k]
            down = (1 - y[idx]) / 2
            reach = st["run"] * (1.1 - 0.35 * st["lane"][idx]) + 0.1
            wet = (down < reach) | (down > 1.02 - 0.12 * st["flood"])
            fold = (down * 2.2 - 0.9 * st["rise"] + 0.5 * st["lane"][idx]) % 1.0 < 0.3  # darker folds sliding down
            rgb[idx] += c["berry"] * (wet * (0.70 + 0.45 * beat) * (1 - 0.6 * fold))[:, None]
            rgb[idx] += c["frost"] * ((np.abs(down - reach) < 0.04) * 0.8)[:, None]
        gap = np.minimum(st["corner"][0], st["corner"][3])
        wave = (gap * 1.6 - 0.6 * st["rise"] + 0.3 * st["lane"]) % 1.0 < 0.35  # slow swells going out
        pool, lip = st["floor"] & (gap < st["flood"]), st["floor"] & (np.abs(gap - st["flood"]) < 0.05)
        rgb += c["berry"] * (pool * (0.55 + 0.45 * beat) * (1 - 0.55 * wave))[:, None]
        rgb += c["frost"] * (lip * (st["flood"] < 2.1) * 0.7)[:, None]
        # and it's still coming over the edge of the ceiling, thickest at the corners
        rim = st["front"] & (y > 0.7) & (np.abs(st["x"]) > 0.75 - 0.35 * beat)
        rgb += c["berry"] * (rim * 0.8)[:, None]
    for k in range(4):
        age = st["post"][k]
        if age - beats < 0.9 <= age:
            st["drips"].append([-0.9, k])
            st["drips"].append([0.0, k])
            st["drips"].append([-0.45, k])
        if age < stay and not cut and not (scene == 3 and k in (0, 3)):
            idx = st["column"][k]
            down = (1 - y[idx]) / 2
            long = 1.15 - 0.45 * st["lane"][idx]  # some strips reach further: a point
            reach = long * np.clip(age / 0.22, 0, 1) * np.clip((stay - age) / (0.72 * stay), 0, 1)
            on = down < reach
            edge = on & (down > reach - 0.05)
            glint = np.abs(down - (age * 0.55) % 1.3) < 0.05
            note = 0.35 * st["tip"] if scene == 2 else 0  # the tune shivers in the white ones
            rgb[idx] = rgb[idx] * ~on[:, None] + ice * (on * (0.75 + note + 0.9 * np.exp(-age / 0.35)))[:, None]
            rgb[idx] += c["frost"] * ((edge | glint & on) * np.exp(-age / 1.5) * 0.9)[:, None]
    for k in range(8):
        age = st["rail"][k]
        if age < 3 and not cut:
            top, low = st["rails"][k]
            rgb[top] += (ice * 1.0 + c["frost"] * 0.6 * np.exp(-age / 0.3)) * np.exp(-age / 1.8)
            if age > 0.2:
                # it comes out through the floor as ice, and what's left is raspberry
                rgb[low] += ((ice if age < 0.9 else drip) * 0.8 + c["frost"] * 0.9 * np.exp(-(age - 0.2) / 0.25)) * np.exp(-age / 1.8)

    # --- raspberry: drips fall faster and faster, then pool -------------------------------
    for one in st["drips"]:
        one[0] += beats
        if one[0] > 0 and not cut:
            idx = st["column"][one[1]]
            place = 1.0 - 1.1 * one[0] ** 2
            over = y[idx] - place
            tail = 0.08 if scene == 2 else 0.14 + 0.45 * one[0]  # only beads among the white needles
            rgb[idx] = np.where(((over > -0.08) & (over < tail))[:, None], drip * 1.1, rgb[idx])
            if place < -1:
                st["pool"][one[1]] = min(1.0, st["pool"][one[1]] + 0.4)
                one[0] = -99
    st["drips"] = [one for one in st["drips"] if one[0] > -50][-14:]
    st["pool"] *= np.exp(-beats / (9 if scene == 3 else 4))
    for k in range(4):
        if st["pool"][k] > 0.05 and scene != 3 and not cut:
            wide = st["pool"][k] * 0.7
            gap = st["foot"][k]
            rgb += drip * ((gap < wide) * (0.60 + 0.5 * (gap > wide - 0.07)))[:, None]
    rgb *= s.light

    # --- the tune grows the fern -----------------------------------------------------------
    if h.note:
        st["goal"] = min(1.3 if cold else 1.9, st["goal"] + 0.13)
        st["tip"] = 1.0
        if scene == 3 and len(st["drips"]) < 10:  # in the melt each note is a drop of ice water down a front post
            st["way"] = 3 - st.get("way", 0)
            st["drips"].append([0.0, st["way"]])
    st["tip"] *= np.exp(-beats / 0.5)
    st["goal"] *= np.exp(-beats / 60)
    st["grow"] += (st["goal"] - st["grow"]) * (1 - np.exp(-beats / 0.25))
    behind = st["grow"] - st["rag"]
    grown = st["fern"] & (behind > 0)
    fresh = grown & (behind < 0.28)
    if cold:
        behind2 = st["grow"] - st["rag2"]
        more = st["fern2"] & (behind2 > 0)
        fresh = fresh | more & (behind2 < 0.28)
        grown = grown | more
    if cut or scene in (2, 3):  # the fern is only for the blue
        return
    dim = 0.36 if cold else 0.50
    rgb += (c["glass"] * 0.6 + c["frost"] * 0.4) * (grown * dim * alive * (0.7 + 0.3 * st["grain"]) * s.hero_light)[:, None]
    rgb += c["frost"] * (fresh * (0.25 + 0.95 * max(st["tip"], 0.7 * h.level * h.on)) * alive * s.hero_light)[:, None]
