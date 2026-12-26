"""Chocolate for an emperor. Cocoa is poured from a jug at the roof to a jug at the floor down a front post, and
every note of the riff is a gold gob that swells on the jug's lip, falls with the stream and splashes along the
floor. The jugs trade sides every two bars, and whichever is being filled whips up a taller stack of golden foam.
Later two jugs pour at once, then the stream is thrown right over the roof. The drop is his first sip: a crest of
quetzal-green plumes snaps open round the front arch, rocks on the beat, and the foam stands in stepped gold blocks.
The foam spills over the floor with it.
Each note then lights a matching pair of plumes. In a breakdown one thin stream falls very slowly in the dark.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Montezuma (Original Mix)", "artist": "Wolfgang Gartner", "bpm": 128.0, "seconds": 450}
SWATCHES = {"cocoa": "#b32a0a", "gold": "#ffab1a", "cream": "#fff0c4", "quetzal": "#00d168", "teal": "#00a6b8"}
STEPS = 8  # foam blocks up a post


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    top, floor = (y > 0) & ~at.post, (y < 0) & ~at.post
    # Along the arch: up the left post, over the top, down the right one. 0 to 3.
    arch = np.where(top, 1.5 + x / 2, np.where(x < 0, at.up, 3 - at.up))
    row = np.minimum((at.up * STEPS).astype(int), STEPS - 1)
    seam = (at.up * STEPS % 1.0) > 0.16
    return {"hero": Hero("lead", 330, 900), "score": Score(), "at": at, "top": top, "floor": floor,
            "side": (x > 0).astype(int), "front": z > 0.7, "arch": arch, "row": row, "seam": seam,
            "upright": at.post | cube.corners, "sill": floor & ~cube.corners, "level": np.array([1.0, 1.0]), "flow": 0.0, "beats": 0,
            "gobs": [], "lip": 0.0, "pitch": 0.5, "open": 0.0, "rock": 0.0, "plume": np.zeros(5), "hit": 0.0,
            "back": 0.0, "began": 0}


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["gobs"].clear()
        st.update(beats=0, open=0.0, began=0)
        st["level"][:] = 1
    if s.drop:
        st["beats"] = st["began"] = 0
        st["open"] = 0.8
    if ear.beat:
        st["beats"] += 1
        st["hit"] = 1.0
    if ear.snap:
        st["back"] = 1.0
    st["hit"] *= np.exp(-step / 0.45)
    st["back"] *= np.exp(-step / 0.4)
    drive, alive = s.drive, min(1.0, 3 * f.energy)
    busy = float(np.clip((drive - 0.25) / 0.4, 0, 1))
    n = st["beats"]
    act = n // 32 % 4
    crest = s.since < 64 or s.drops > 0 and act in (0, 3)
    crest = crest and busy > 0.3
    pour = n // 8 % 2                         # which side is being poured on
    hush = float(np.clip((s.togo - 0.5) / 7, 0, 1))   # the pour thins to a thread before the sip
    both = busy > 0.5 and act in (1, 3) and hush == 1
    over = busy > 0.5 and act == 2 and hush == 1
    sip = float(np.exp(-max(0.0, s.since - 12) / 6))  # the first sip, wide open for three bars
    st["flow"] += step * (0.35 + 1.1 * busy)

    # The foam: gold blocks stacking up under the jug that's being filled
    tall = 1.0 + busy * (1.5 + 0.55 * (n % 8))
    goal = np.array([tall if both or pour == 0 else 1 + busy, tall if both or pour == 1 else 1 + busy])
    if crest:
        goal[:] = 2.4 + 1.6 * (n % 2 == 0) + 1.5 * sip
    goal = goal * (0.35 + 0.65 * hush) + 1.3 * st["hit"] * busy * hush
    st["level"] += (goal - st["level"]) * (1 - np.exp(-step / 0.16))
    high = np.floor(st["level"])[st["side"]]
    foam = (st["row"] < high) & st["seam"] & (st["front"] | g.post)
    crown = foam & (st["row"] == high - 1)
    froth = 0.30 + 0.25 * np.sin(6.283 * (g.grain + 0.5 * st["flow"]))
    face = np.where(st["front"], 1.0, 0.65)
    rgb += c["gold"] * (foam * froth * face * (0.45 + 0.4 * busy) + crown * (0.35 + 0.65 * st["hit"] * busy) * face)[:, None]

    if sip > 0.02:  # and spills over the floor
        spill = st["sill"] & (g.z > -0.7) & ((g.grain + 0.5 * st["flow"]) % 1 < 0.8)
        rgb += c["gold"] * (spill * sip * (0.45 + 0.4 * st["hit"]))[:, None]

    # The stream: ropes of cocoa sliding down
    st["open"] += (float(crest) - st["open"]) * (1 - np.exp(-step / (0.35 if crest else 0.5)))
    rope = 0.55 + 0.45 * np.sin(6.283 * (2.2 * g.up + st["flow"] + 0.12 * np.sin(9 * g.up)))
    down = st["upright"] & ((st["side"] == pour) if not both else True)
    down = down & (st["front"] | (both and not crest))
    dark = 1 - 0.8 * st["open"]
    rgb += c["cocoa"] * (down * (0.35 + 0.75 * rope) * dark * (0.45 + 0.55 * hush))[:, None]
    if over:   # thrown right across the roof to the other jug
        run = g.x if pour else -g.x
        sheet = 0.4 + 0.6 * np.sin(6.283 * (0.9 * run - st["flow"])) ** 2
        rgb += c["cocoa"] * (st["top"] * sheet * 1.1 * dark * hush)[:, None]
    # The backbeat skims cream along the roof, and the jugs ring on the kick
    skim = np.abs(g.x) > 1 - 1.05 * st["back"]
    rgb += c["cream"] * (st["top"] * ~g.corner * st["front"] * skim * st["back"] * busy * 0.5 * dark * hush)[:, None]
    jug = g.corner & st["front"] & (g.up > 0.5) & ((st["side"] == pour) | both)
    rgb += c["gold"] * (jug * face * (0.25 + 0.6 * st["hit"] * busy) * dark)[:, None]

    # The crest: plumes opening outward from the middle of the roof
    if st["open"] > 0.02:
        st["rock"] += ((0.17 if n % 2 else -0.17) - st["rock"]) * (1 - np.exp(-step / 0.14))
        lean = st["arch"] - 1.5 + st["rock"] * (1 - 0.6 * (act == 3))
        far = np.abs(lean) / 0.32
        which = np.minimum(np.round(far).astype(int), 4)
        off = np.abs(far - np.round(far)) * 2     # 0 on the quill, 1 between plumes
        blade = (g.z > -0.7) & (off < 0.74 + 0.14 * sip) & (st["front"] | ~g.corner) & (np.abs(lean) < 1.62 * st["open"]) & ~st["sill"]
        barbs = 0.6 + 0.4 * np.sin(6.283 * (3 * g.z - 1.2 * st["flow"] + 0.5 * off))
        eye = (off < 0.26) & (g.z > 0.55)
        rgb += (c["quetzal"] + (c["teal"] - c["quetzal"]) * (which % 2)[:, None]) * (
            blade * barbs * face * (1.0 + 0.5 * ear.rumble + 0.5 * sip))[:, None]
        rgb += c["gold"] * (blade * eye * (0.3 + 0.7 * st["back"]))[:, None]
        if h.note:
            st["plume"][int(np.clip(h.pitch * 5, 0, 4))] = 1.0
        st["plume"] *= np.exp(-step / 0.3)
        rgb *= (1 - 0.25 * h.shine)
        rgb += c["cream"] * (blade * (off < 0.45) * st["front"] * st["plume"][which] * st["open"] * s.hero_light)[:, None]

    rgb *= (0.35 + 0.65 * hush) * s.light * (0.25 + 0.75 * alive)

    # The riff: a gob swells on the lip, falls, and splashes along the floor
    if h.note:
        st["pitch"] = h.pitch
        st["gobs"] = st["gobs"][-6:] + [[0.0, pour]]
    st["lip"] += ((h.level if h.on else 0.0) - st["lip"]) * (1 - np.exp(-step / (0.05 if h.on else 0.3)))
    show = alive * s.hero_light * (1 - 0.9 * st["open"])
    reach = (0.35 + 0.95 * st["pitch"]) * min(1.0, st["lip"] * 1.3) * (0.3 + 0.7 * hush)
    from_jug = np.where(pour, 1 - g.x, 1 + g.x) / 2
    lip = st["top"] & (from_jug < reach) & (st["front"] | both)
    rgb += c["cream"] * (lip * st["lip"] * 1.15 * show)[:, None]
    for gob in st["gobs"]:
        gob[0] += step * (0.55 + 0.45 * busy)
        age = gob[0]
        mine = st["side"] == gob[1]
        if age < 1:
            fall = 1 - age ** 1.7
            blob = st["upright"] & (mine | both) & st["front"] & (np.abs(g.up - fall) < 0.085)
            rgb += c["cream"] * (blob * 1.3 * show)[:, None]
        elif age < 2.2:
            wide = (age - 1) * 0.95
            way = np.where(gob[1], 1 - g.x, 1 + g.x) / 2
            ring = st["sill"] & (np.abs(way - wide) < 0.11) & st["front"]
            rgb += c["cream"] * (ring * (2.2 - age) * 1.1 * show)[:, None]
    st["gobs"] = [q for q in st["gobs"] if q[0] < 2.2]
