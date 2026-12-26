"""The railway that was. A cutting at dusk: moss green and bramble purple leaves have grown over the frame, and along the
floor is a row of faint dents where the timbers lay. Each kick presses one and it glows rust, and a stretch of rail comes
back behind it. On the snare a signal arm that isn't there swings round a front corner with a clank, red across, white
when it's down. The drop runs the old express through the brambles: butter windows along the top, steam-white coaches
flashing down the front posts, turning wheels below. It's whole while the bass holds, then the leaves close over it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "It Was - John Clayton Remix", "artist": "Opiuo", "bpm": 128.0, "seconds": 392}
SWATCHES = {"moss": "#3f9a12", "bramble": "#7a1fa0", "rust": "#ff4a08", "steam": "#dcecff", "butter": "#ffc23a", "red": "#ff0a10"}
LINE = 10.4          # metres round the cube
COACH = LINE / 2     # one coach and the gap behind it
BODY = 3.5
TIMBER = LINE / 32   # eight timbers to a side
ORDER = (0, 4, 2, 6, 1, 5, 3, 7)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    # metres along the line: left to right across the front, then on round the cube
    face = np.where(z > 0.95, 0, np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 1, 3), 2))
    along = np.choose(face, [x + 1.3, 3.9 - z, 6.5 - x, 9.1 + z]).astype(np.float32) % LINE
    rng = cube.rng
    leaf = np.zeros(cube.n, np.float32)
    for _ in range(9):  # clumps of leaves about 30 cm across
        k = rng.normal(0, 7.5, 3)
        leaf += np.sin(x * k[0] + y * k[1] + z * k[2] + rng.random() * 6.3).astype(np.float32)
    leaf = np.argsort(np.argsort(leaf)).astype(np.float32) / cube.n  # 0-1, every level equally common
    kind = np.sin(3.1 * x + 1.0) + np.sin(3.7 * y + 2 * z) + np.sin(2.9 * z - 2.0 * x) > 0.3
    front = z > 0.95
    base = y < -0.95
    floor, top = base & ~at.post, (y > 0.95) & ~at.post
    # the path of a signal arm round each front top corner: along the rail below zero, down the post above
    arms = []
    for side in (-1, 1):
        near = front & (x * side > 0) & (y > -0.3)
        path = np.where(at.post | at.corner, 1.3 - y, -(1.3 - np.abs(x)))
        arms.append((near, path.astype(np.float32), front & at.corner & (y > 0.9) & (x * side > 0)))
    timber = (along / TIMBER).astype(int) % 32
    return {"hero": Hero("bass"), "score": Score(), "at": at, "y": y, "along": along, "leaf": leaf, "kind": kind,
            "front": front, "floor": floor, "top": top, "arms": arms, "dent": timber % 8,
            "sleeper": floor & (np.abs(along / TIMBER % 1 - 0.5) < 0.33),
            "dim": np.where(front, 1.0, 0.55).astype(np.float32),
            "grown": np.where(front, 1.0, 0.45).astype(np.float32),  # thickest where the crowd is
            "dents": np.zeros(8), "n": 0, "swing": [0.0, 0.0], "goal": [0.0, 0.0], "clank": [0.0, 0.0], "turn": 0,
            "train": 0.0, "whole": 0.0, "shake": 0.0, "wind": 0.0, "puffs": [], "laid": 0.0}


def add(rgb, tone, amount):
    rgb += tone * amount[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, y, along, front, dim = s.ear, st["y"], st["along"], st["front"], st["dim"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["puffs"].clear()
        st["dents"][:] = 0
        st["laid"] = 0.0
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm if s.drops else 0.0
    scene = s.scene % 4
    running = storm > 0.3

    # Whole for as long as the bass holds
    goal = (0.45 + 0.55 * h.level) * drive if running else 0.0
    goal = 1.0 if s.since < 4 else goal
    st["whole"] += (goal - st["whole"]) * (1 - np.exp(-beats / (0.10 if goal > st["whole"] else 0.45)))
    whole = st["whole"]
    pace = (1.3, 2.0, 0.65, 1.6)[scene]
    st["train"] = (st["train"] + beats * pace) % (LINE * 58)
    back = s.drops % 2 == 0 and s.drops > 0  # the second time it comes home the other way

    # --- the brambles
    st["wind"] += beats * 0.12
    st["shake"] = max(st["shake"] * np.exp(-beats / 0.5), ear.air * drive * 0.6, 1 - whole if running and h.since < 0.15 else 0)
    rustle = 0.05 * np.sin(6.283 * (3 * g.lane + 2 * st["wind"])) + 0.06 * st["shake"] * np.sin(f.t * 21 + 40 * st["leaf"])
    cover = 0.33 - 0.06 * drive + 0.05 * ear.voice
    cover = cover * st["grown"]
    if running:
        gone = ((LINE - along if s.drops % 2 == 0 else along) - st["train"]) % COACH < BODY + 0.15
        cover = cover * np.where(gone, 1 - whole, 1.0)
    leaves = np.clip((st["leaf"] + rustle - 1 + cover) * 14, 0, 1) * ~st["floor"]
    dusk = (0.55 + 0.30 * ear.air + 0.15 * storm) * alive
    add(rgb, c["moss"], leaves * st["kind"] * (dusk * dim))
    add(rgb, c["bramble"], leaves * ~st["kind"] * (1.25 * dusk * dim))

    # --- the dents, and the rail that comes back
    st["dents"] *= np.exp(-beats / (0.9 if drive > 0.4 else 2.5))
    if ear.beat and (drive > 0.3 or h.level > 0.3):
        k = ORDER[st["n"] % 8]
        st["n"] += 1
        st["dents"][k] = 1.0
        if drive > 0.4:
            st["dents"][7 - k] = 1.0
        st["laid"] = min(1.0, st["laid"] + 1 / 32) if drive > 0.4 else st["laid"]
    st["laid"] *= np.exp(-beats / 40) if drive < 0.4 else 1.0
    add(rgb, c["rust"], st["sleeper"] * (0.05 + 1.0 * st["dents"][st["dent"]]) * (alive * np.where(front, 1.0, 0.3)))
    if st["laid"] > 0.02:
        steel = st["floor"] & front & (g.lane < 0.35) & (np.abs(g.x) < st["laid"] * 1.05)
        add(rgb, c["rust"], steel * ((0.28 + 0.25 * ear.rumble) * alive * dim))
    # the weight of the kick climbs the front posts out of the ground
    if drive > 0.3:
        climb = front & (g.post | g.corner) & (y < -1.3 + (1.35 - 0.5 * storm) * ear.thump)
        add(rgb, c["rust"], climb * ((0.85 - 0.35 * storm) * drive * alive * min(1.0, 2 * ear.thump)))

    # --- the express
    if running or whole > 0.05:
        shown = (along < s.since * 2.6) if s.since < 4 else np.ones(1, bool)
        way = LINE - along if back else along
        spot = way - st["train"]
        part = spot % COACH
        coach = (part < BODY) & shown
        full = whole * alive * min(1.0, 3 * storm)
        pane = coach & (spot % (COACH / 9) < COACH / 9 * 0.62)
        level = full * (0.85 + 0.35 * np.exp(-s.since / 8))
        add(rgb, c["butter"], (pane & st["top"]) * (level * dim))
        posts = g.post | g.corner
        glass = posts & (y > 0.05) & (y < 0.62)
        add(rgb, c["butter"], (coach & glass) * (level * dim))
        side = posts & (np.abs(y + 0.45) < 0.30)
        add(rgb, c["steam"], (coach & side) * (0.62 * level * dim))
        if scene != 1:
            wheel = st["floor"] & coach & (np.abs(spot % (COACH / 6) - COACH / 12) < 0.13 + 0.14 * ear.thump)
            add(rgb, c["steam"], wheel * (0.9 * level * dim))
        else:  # another one passes it, the other way, down where the wheels were
            other = -way - st["train"]
            add(rgb, c["butter"], (st["floor"] & shown & (other % COACH < BODY) & (other % (COACH / 9) < COACH / 9 * 0.62)) * (level * dim))
        if s.since < 4:  # its lamp comes first
            lamp = np.clip(1.4 - np.abs(along - s.since * 2.6) / 0.28, 0, 1)
            add(rgb, c["steam"], lamp * alive)

    # --- steam: a puff off the roof for each kick, thrown back along the line
    if ear.beat and running:
        st["puffs"] = st["puffs"][-3:] + [[(0.5 + 0.8 * (ear.beats % 3)), 0.0]]
    for puff in st["puffs"]:
        puff[1] += beats
        where = np.abs(along - puff[0] - (0.5 if back else -0.5) * puff[1])
        cloud = np.clip((0.16 + 0.30 * puff[1] - where) * 8, 0, 1) * (st["top"] & front) * (g.grain > 0.25 * puff[1])
        add(rgb, c["steam"], cloud * (0.75 * np.exp(-puff[1] / 0.7) * alive * storm))
    st["puffs"] = [q for q in st["puffs"] if q[1] < 2.5]

    if s.togo < 8:
        rgb *= 0.3 + 0.7 * s.togo / 8
    rgb *= s.light

    # --- the signal: it swings round the corner of the frame and stops with a clank
    hit = ear.snap and drive > 0.35 or drive <= 0.35 and ear.beat and ear.beats % 8 == 0
    if hit and max(st["clank"]) < 0.45:
        k = st["turn"] % 2
        for j in ((0, 1) if scene == 2 and running else (k,)):
            st["goal"][j] = 1.0 - st["goal"][j]
            st["clank"][j] = 1.0
        st["turn"] += 1
    show = alive * s.hero_light * (1 - 0.35 * storm * (scene != 2))
    for j, (near, path, lamp) in enumerate(st["arms"]):
        st["swing"][j] += (st["goal"][j] - st["swing"][j]) * (1 - np.exp(-beats / 0.12))
        st["clank"][j] *= np.exp(-beats / 0.5)
        a, clank = st["swing"][j], st["clank"][j]
        arm = near & (path > -1.05 * (1 - a) - 0.02) & (path < 1.15 * a + 0.02) & (g.lane < 0.25 + 1.6 * clank) | lamp
        if running and scene != 2:
            arm = lamp  # only the lamps while the train is on the line
        rgb[arm] *= 0.15
        tone = c["red"] * (1 - a) + c["steam"] * a
        add(rgb, tone, arm * ((0.25 + 0.85 * clank) * show))
