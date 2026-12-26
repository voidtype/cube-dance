"""The two evenings a year when the sun lines up with the street. The posts are slate towers with a few windows
lit, and a bead of orange slides along behind their rooftops, nearer to the gap each verse while the kick gilds the
wall tops and the snare flashes a crossing on the road. Every sung note sets one storey of glass on fire. At the
drop the sun sits dead centre on the crowd's side, cut into bars by the haze, and molten light comes down the avenue
kerb by kerb. Later it opens into turning rays, then sinks into the road and leaves the glass burning.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sun Is Shining (Funkstar Deluxe Mix) - Bob Marley & The Wailers ", "artist": "Various",
        "bpm": 130.03, "seconds": 358}
SWATCHES = {"slate": "#2c4a86", "sun": "#ff5a08", "molten": "#ff9a1c", "gilt": "#ffc552", "dusk": "#8a1040"}
FLOORS = 10


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    at = Place(cube)
    floor = np.clip(((y + 1) / 2 * FLOORS).astype(int), 0, FLOORS - 1)
    tower = (x > 0) * 2 + (z > 0)
    wall = np.abs(x) > 0.8  # the towers and the kerbs and rooftops that run away from the crowd
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "x": x, "y": y, "z": z, "floor": floor,
            "room": floor * 4 + tower, "wall": wall.astype(np.float32), "road": (wall & (np.abs(y) > 0.8)).astype(np.float32),
            "tall": (wall & (np.abs(y) < 0.99)).astype(np.float32), "sill": (np.abs((y + 1) / 2 * FLOORS % 1 - 0.5) < 0.36).astype(np.float32),
            "front": np.where(z > 0.75, 1.0, np.where(z > -0.75, 0.6, 0.4)).astype(np.float32),
            "face": (z > 0.75).astype(np.float32), "stripes": ((np.sin(15 * x) > 0) & (np.abs(x) < 0.85)).astype(np.float32),
            "windows": cube.rng.random((16, 4 * FLOORS)).astype(np.float32), "turn": np.arctan2(y, x).astype(np.float32),
            "far": np.hypot(x, y).astype(np.float32), "slide": -0.9, "gild": 0.0, "cross": 0.0, "pulse": 0.0, "spin": 0.0, "down": 0.0,
            "fire": np.zeros(FLOORS, np.float32), "lit": 0, "haze": 0.0, "beam": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, z, front = st["hero"], st["x"], st["y"], st["z"], st["front"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = float(f.dt / s.span)
    alive, drive = min(1.0, 3 * float(f.energy)), float(s.drive)
    noon = float(np.clip((s.storm - 0.58) / 0.22, 0, 1))  # 1 while the sun is in line with the street
    ease = lambda now, to, slow: now + (to - now) * (1 - float(np.exp(-beats / slow)))

    st["pulse"] = 1.0 if ear.beat and drive > 0.3 else st["pulse"] * float(np.exp(-beats / 0.45))
    st["cross"] = 1.0 if ear.snap and drive > 0.3 else st["cross"] * float(np.exp(-beats / 0.5))
    st["haze"] += beats * 0.25
    st["beam"] += beats * 0.5

    # --- slate towers, a third of the rooms lit; people come home every two beats ---------------
    show = st["windows"][(ear.beats // 2) % 16][st["room"]] < 0.17 + 0.22 * ear.rumble * drive
    rgb += c["slate"] * (st["tall"] * st["sill"] * show * front * alive * (0.75 - 0.35 * noon))[:, None]

    # --- wall tops: gold runs down from the roof on each kick, further as the verses go by -------
    verse = (ear.beats // 32) % 5
    depth = 0.04 + drive * (0.10 + 0.08 * verse) * (0.35 + 0.65 * st["pulse"])
    gilt = np.clip((y - 1 + 2 * depth) * 14, 0, 1) * st["wall"] * front
    rgb += c["gilt"] * (gilt * alive * (1 - noon) * (0.10 + 0.75 * drive * st["pulse"]))[:, None]
    # the crossing at the front
    walk = st["stripes"] * (np.abs(y) > 0.8) * front * st["cross"] * drive * alive
    rgb += c["gilt"] * (walk * (0.8 - 0.3 * noon) * (y < 0))[:, None]
    rgb += c["dusk"] * (walk * (y > 0) * (1 - noon))[:, None]

    # --- the bead of sun behind the rooftops --------------------------------------------------
    # Each eight bars it crosses to the gap, but not quite, then tries from behind the other block
    across = -1.05 + 0.95 * (ear.beats % 32) / 32
    st["slide"] = ease(st["slide"], across * (1 if verse % 2 == 0 else -1), 0.8)
    if noon < 0.99:
        size = 0.28 + 0.07 * drive + 0.12 * st["pulse"] * drive
        for level, dim in ((0.95, 1.0), (-0.95, 0.75 * drive)):  # and its reflection on the wet road
            gap = np.hypot(x - st["slide"], (y - level) * 0.8)
            bead = np.clip((size - gap) * 14, 0, 1) * front
            rgb += c["sun"] * (bead * dim * alive * (1 - noon))[:, None]
            rgb += c["molten"] * (np.clip((0.5 * size - gap) * 14, 0, 1) * front * dim * alive * (1 - noon) * 0.5)[:, None]

        # from the third verse some of it already leaks down the kerbs on that side
        leak = np.clip((0.22 - (z * 0.5 - st["beam"]) % 1.0) * 12, 0, 1) * st["road"] * (x * st["slide"] > 0)
        rgb += c["sun"] * (leak * (verse >= 2) * drive * alive * (1 - noon) * 0.8)[:, None]

    # --- in line with the street ------------------------------------------------------------------
    if noon > 0.01:
        scene = (s.scene + (s.drops > 1)) % 3 if s.drops else (ear.beats // 32) % 3
        burst = float(np.exp(-s.since / 1.5)) if s.drops else 0.0
        strength = noon * alive
        st["spin"] += beats * (0.05 + 0.05 * drive)
        if scene == 2:  # sinking into the road, and up again
            st["down"] = ease(st["down"], 0.95, 10.0)
        else:
            st["down"] = ease(st["down"], 0.0, 2.0)
        size = 1.17 + 0.13 * st["pulse"] + 0.35 * burst + 0.25 * st["down"]
        far = np.hypot(x, y + st["down"]) if st["down"] > 0.02 else st["far"]
        disc = np.clip((size - far) * 12, 0, 1) * st["face"]
        bars = (y * 3.2 + st["haze"]) % 1.0 > np.clip(0.22 - 0.35 * y, 0.05, 0.5)
        if scene == 1:  # rays that open out of the gap and turn
            ray = np.abs(((st["turn"] / (2 * np.pi)) * 8 + st["spin"] * 2) % 1.0 - 0.5) < 0.13 + 0.07 * st["pulse"]
            rgb += c["molten"] * (ray * front * strength * 0.95)[:, None]
            rgb += c["dusk"] * (disc * ~ray * strength * 0.7)[:, None]
        else:
            hot = np.clip((size - 0.12 - far) * 5, 0, 1)[:, None]
            rgb += (c["sun"] + (c["molten"] - c["sun"]) * hot) * (disc * bars * strength * 1.25)[:, None]
        # molten light down the avenue: blocks of it run from the back to the crowd on kerbs and roofs
        flow = (z * 0.5 - st["beam"]) % 1.0
        rgb += c["gilt"] * (st["road"] * np.clip((0.30 + 0.12 * ear.rumble - (1 - flow)) * 12, 0, 1) * strength * 0.9)[:, None]
        # and every inner edge catches it, a pair of glints from the middle of each tower outwards, on the kick
        rgb += c["sun"] * (st["tall"] * (np.abs(np.abs(y) - 0.9 * (1 - st["pulse"])) < 0.16) * front * strength * st["pulse"] ** 0.5 * 0.9)[:, None]
    # the build and the breakdown are dusk: hold them down so the sun has somewhere to come from
    rgb *= float(s.light * (1 - 0.35 * h.shine) * (0.45 + 0.55 * max(drive, noon))
                 * (1.0 if noon > 0.9 else np.clip(0.2 + s.togo / 10, 0.2, 1)))

    # --- the voice: a storey of glass catches the sun for as long as the note is held ----------------
    if h.note:
        up = int(np.clip(1 + h.pitch * (FLOORS - 2), 1, FLOORS - 2))
        st["lit"] = up if up != st["lit"] else up + (1 if up < 5 else -1)
        st["fire"][st["lit"]] = 1.0
    keep = float(np.exp(-beats / 0.6))
    held = st["fire"][st["lit"]]
    st["fire"] *= keep
    if h.on:
        st["fire"][st["lit"]] = max(0.75 * float(held), float(st["fire"][st["lit"]]), 0.6)
    glass = st["fire"][st["floor"]]
    glass = np.maximum(glass, 0.55 * st["fire"][np.maximum(st["floor"] - 1, 0)]) * st["tall"] * front
    rgb += c["gilt"] * (glass * alive * float(s.hero_light) * 1.3)[:, None]
