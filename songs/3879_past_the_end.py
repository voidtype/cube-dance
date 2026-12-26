"""One trombone slide on a wet Friday night. Slate drizzle ticks down three posts, and along a single top edge a
gold slide runs out and back to nine marks, stopping dead on each note of the guitar. A few dim boots by the
floor don't look up. As the verses go by a puddle picks up the gold, a door opens on the right and lets some warm
light out on the wet floor, and one boot starts to tap. When the band lifts, the slide goes past the end of
its edge and round the corner. The second time it goes right round the roof and back, and every place it stops
keeps a gold nick burning over the rain.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sultans Of Swing", "artist": "", "bpm": 148.24, "seconds": 350}
SWATCHES = {"rain": "#5f8fc4", "gold": "#ffa514", "bell": "#fff0c0", "boot": "#7a2410", "door": "#ff6a1a"}
MARKS = 9
BOOTS = ((0, -0.62), (0, -0.36), (0, 0.55), (1, 0.30), (1, -0.55))  # which floor edge, and where


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    # Once round the roof from the front corner, 0 to 4. The slide's own edge is the first.
    lap = np.select([z > 0.95, x < -0.95, z < -0.95], [(1.3 - x) / 2.6, 1 + (1.3 - z) / 2.6, 2 + (x + 1.3) / 2.6],
                    3 + (z + 1.3) / 2.6).clip(0, 4).astype(np.float32)
    corner = (np.abs(x) > 0.95) & (np.abs(z) > 0.95)
    wet = corner & ~((x < 0) & (z < 0)) & (y < 0.95)
    boots = np.full(cube.n, -1)
    for i, (edge, where) in enumerate(BOOTS):
        along, on = (x, z > 0.95) if edge == 0 else (z, x > 0.95)
        boots[(y < -0.95) & on & (np.abs(along - where) < 0.085)] = i
    return {
        "guitar": Hero("lead", 330, 1250), "score": Score(fade=False), "y": y, "lap": lap, "roof": np.flatnonzero(y > 0.95),
        "wet": np.flatnonzero(wet), "lane": at.lane.astype(np.float32), "right": (x > 0) & (z < 0),
        "puddle": np.flatnonzero((y < -0.95) & (z > 0.95)), "floor_right": (y < -0.95) & (x > 0.95) & (z < 0.95),
        "z": z, "boots": boots, "nick": np.zeros(cube.n, np.float32),
        "pos": 0.0, "to": 0.3, "slide": 0.3, "mark": 2, "ring": 0.0, "far": 1.0, "back": 1, "solo": 0.0,
        "tap": 0.0, "door": 0.0, "low": 0.3, "high": 0.6, "held": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["guitar"]
    s = st["score"].follow(f, h)
    ear, y, lap = s.ear, st["y"], st["lap"]
    if f.discontinuity:
        st["nick"][:] = 0
        st.update(solo=0.0, far=1.0, back=1, slide=0.3, to=0.3)
    step = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 5 * f.energy)
    st["pos"] += step
    if ear.beat:
        st["pos"] += 0.5 * (np.round(st["pos"]) - st["pos"])

    # --- where in the night we are -----------------------------------------------------
    last = s.drops >= 2
    soloing = s.drops > 0 and (last or s.since < 64)
    if s.drop:
        st["far"], st["back"], st["ring"] = 0.55, 1, 1.0
    burst = np.exp(-s.since / 5) if soloing else 0.0
    st["solo"] += (soloing - st["solo"]) * (1 - np.exp(-step / (0.3 if soloing else 3)))
    solo = st["solo"]
    verse = s.opened // 32
    act = verse % 4

    # --- the slide: a new mark on every note, there in no time, and dead still ----------------
    st["held"] += step
    # In a solo the guitar is buried in the band, so a beat with no clear note moves it on as well
    if h.note or soloing and (ear.beat or ear.snap) and st["held"] > 0.8:
        st["held"] = 0.0
        # The whole edge is for the notes it has been playing lately, low ones near the corner
        st["low"] = min(h.pitch, st["low"] + 0.03 * (h.pitch - st["low"]))
        st["high"] = max(h.pitch, st["high"] + 0.03 * (h.pitch - st["high"]))
        reach = (h.pitch - st["low"]) / max(st["high"] - st["low"], 0.15)
        mark = int(np.clip(reach * MARKS, 0, MARKS - 1))
        if mark == st["mark"]:  # the same note again still has to be played
            mark += 1 if mark < 4 else -1
        st["mark"], st["ring"] = mark, 1.0
        if soloing:
            st["far"] += st["back"] * (0.16 if last else 0.11)
            end = 3.75 if last else 2.0
            if st["far"] > end:
                st["back"] = -1
            elif st["far"] < 0.7:
                st["back"] = 1
            st["to"] = float(np.clip(st["far"] + (mark - 4) * 0.055, 0.12, 3.97))
        else:
            st["to"] = (mark + 0.9) / (MARKS + 0.4)
    st["ring"] *= np.exp(-step / (2.5 if h.on else 0.7))
    was = st["slide"]
    gap, most = st["to"] - was, 7.0 * step
    st["slide"] = now = was + float(np.clip(gap, -most, most))
    roof = st["roof"]
    g = lap[roof]
    if soloing and abs(gap) > 1e-4 and abs(st["to"] - now) < 1e-4:
        st["nick"][roof] = np.maximum(st["nick"][roof], np.abs(g - now) < 0.04)
    st["nick"] *= np.exp(-step / (90 if last else 24))

    # --- drizzle, one notch down on every half beat -----------------------------------------
    half = st["pos"] * (4 if act == 3 and not soloing else 2)
    tick, fresh = np.floor(half), half % 1
    wet = st["wet"]
    lane, h01 = st["lane"][wet], (y[wet] + 1.3) / 2.6
    fall = (h01 * 1.6 + tick * 0.105 + lane * 5.3) % 1.0
    drop = (fall < 0.13) * (1.0 - 0.45 * fresh) + ((fall >= 0.13) & (fall < 0.21)) * 0.22 * (1 - fresh)
    some = (lane * 13.7) % 1 < (0.85 if act else 0.60)
    open_ = st["door"]
    under = st["right"][wet] * open_  # nobody gets rained on in the doorway
    rain = drop * some * (0.62 + 0.55 * ear.crack) * (1 - 0.55 * solo) * (1 - 0.85 * under)
    rgb[wet] += c["rain"] * (rain * alive)[:, None]
    splash = (y[wet] < -1.2) * (1 - fresh) * (0.10 + 0.25 * ear.thump) * (1 - 0.5 * solo)
    rgb[wet] += c["rain"] * (splash * alive)[:, None]

    # --- the door, the boots, and the puddle ----------------------------------------------
    st["door"] += ((act == 2 and not soloing) - st["door"]) * (1 - np.exp(-step / 1.6))
    if st["door"] > 0.02:
        wedge = st["floor_right"] * (st["z"] < -1.3 + 2.1 * st["door"])
        frame = st["right"] * (np.abs(y) < 0.95)
        rgb += c["door"] * ((wedge * 0.38 + frame * 0.30) * st["door"] * alive)[:, None]
    if ear.snap:
        st["tap"] = 1.0
    st["tap"] *= np.exp(-step / 0.3)
    who = st["boots"]
    glow = (who >= 0) * 0.55 + (who == 2) * (act == 3) * 0.8 * st["tap"]
    rgb += c["boot"] * (glow * alive)[:, None]
    if verse >= 1 or soloing:
        pool = st["puddle"]
        p = lap[pool]
        wobble = 0.05 * np.sin(17 * p + 2.4 * st["pos"]) * (0.3 + ear.thump)
        seen = np.clip(1.5 - np.abs(p + wobble - now) / 0.05, 0, 1)
        trail = (p < now) * ((p * 22 + 0.7 * st["pos"]) % 1 < 0.35) * 0.25
        rgb[pool] += c["gold"] * ((0.45 * seen + trail) * (0.25 + 0.75 * h.shine) * alive)[:, None]

    # --- the gold ----------------------------------------------------------------------
    rgb *= 1 - 0.30 * h.shine
    lit = max(0.30, h.level * h.shine)
    tube = (g < now) * (0.22 + 0.40 * lit + 0.12 * solo)
    end = np.clip((0.085 - np.abs(g - now + 0.05)) * 60, 0, 1) * (0.45 + 0.9 * st["ring"])
    marks = (g < 1) * (np.abs((g * (MARKS + 0.4) - 0.4) % 1 - 0.5) < 0.07) * 0.10 * (1 - solo)
    nick = st["nick"][roof]
    ember = nick * (0.75 + 0.25 * np.sin(9 * g + 0.8 * st["pos"]))
    rgb[roof] += c["gold"] * ((tube * (1 - 0.8 * (nick > 0.1)) + marks + 1.1 * ember + 0.5 * burst * (g < 1.05)) * alive)[:, None]
    rgb[roof] += c["bell"] * ((end + 0.75 * nick * (0.3 + 0.7 * solo)) * alive)[:, None]
    if solo > 0.05:  # the lamplight of it all, caught by the rain just under the roof
        near = np.clip((h01 - 0.55) * 2.2, 0, 1) * drop * some
        rgb[wet] += c["gold"] * (near * 0.9 * solo * alive)[:, None]
