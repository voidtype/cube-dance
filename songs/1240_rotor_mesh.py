"""The inside of a supercharger, looked at end on. Two fat three-lobed steel rotors turn towards each other, one
in each half of the front, and never touch: the frame shows their lobes as hard steel blocks with bright edges that slide out
along the roof, down the posts and in along the floor. Lumps of cold blue air ride in the pockets between the lobes.

The whine is the hero. It lights the gap in the middle of the roof and floor, and the higher it climbs the further the glow
is pushed out towards the front posts. Before a drop the lobes thin down to slivers. At the drop the air comes out white-hot:
slugs shoot down the posts into the bottom corners in firing order, one, three, four, two, and burst along the floor. Every
eight bars the rotors change gear, from a smooth spin to a ratchet that jams and slips a lobe on each beat. By the second
drop the steel itself has gone orange and the slugs are fired two at a time.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Supercharged", "artist": "Blanke", "bpm": 100, "seconds": 187}
SWATCHES = {"steel": "#8fa6bd", "edge": "#e4f1ff", "air": "#0838ff", "whine": "#20e0ff", "hot": "#fff0c8", "burn": "#ff4a08"}
KNOBS = {"boost": Knob(1.0, 0.3, 2.0)}
TAU = 2 * np.pi
ORDER = (1, 0, 4, 5)  # bottom corners: front left, back left, back right, front right
ACROSS = {1: 5, 5: 1, 0: 4, 4: 0}


def setup(cube):
    at = Place(cube)
    # How far along the front frame from the middle of the roof, or of the floor: 1 is a corner, 2 half way up a post
    reach = np.minimum(np.where(at.y > 0.86, np.abs(at.x), 9), np.where(at.y < -0.86, np.abs(at.x), 9))
    reach = np.where(at.post, 2 - np.abs(at.y), reach)
    post = {c: at.post & (np.hypot(cube.xyz[:, 0] - cube.corner_xyz[c][0], cube.xyz[:, 2] - cube.corner_xyz[c][2]) < 0.5)
            for c in ORDER}
    # Every strip of a post or rail counts as the same place, so a lobe is one solid block across all of it
    x, y, z = (np.where(np.abs(v) > 0.8, np.sign(v), v).astype(np.float32) for v in (at.x, at.y, at.z))
    left = x < 0
    return {"x": np.abs(x), "y": y, "lag": (np.where(left, np.pi, 0) + 1.7 * (z - 1)).astype(np.float32),
            "gaps": at.gaps.astype(np.float32), "hero": Hero("lead", 420, 1500), "score": Score(), "at": at, "reach": reach.astype(np.float32),
            "front": z > 0.7, "post": post, "side": np.abs(at.x).astype(np.float32),
            "turn": 0.0, "slip": 0.0, "shots": [], "shot": 0, "last": 9.0, "gap": 0.0, "tone": 0.3, "apart": 0.55, "heat": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["shots"].clear()
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    second = s.drops >= 2
    ratchet = s.scene % 2 == 1 and drive > 0.5

    def ease(name, to, time):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / time))

    # --- the two rotors, each the mirror of the other ---------------------------------
    if ear.beat and ratchet:
        st["slip"] += 1.0
    step = st["slip"] * (1 - np.exp(-beats / 0.16))
    st["slip"] -= step
    speed = (0.14 + 0.36 * drive + 0.25 * storm) * (0.25 if ratchet else 1.0) * (1 + 0.8 * ear.thump * drive)
    st["turn"] = (st["turn"] + way * f.knob["boost"] * (speed * beats + step)) % 1.0
    ease("apart", 0.95 if ratchet else 0.55, 1.0)
    ease("heat", float(second) * (0.35 + 0.65 * storm), 2.0)
    angle = np.arctan2(st["y"], st["x"] - np.float32(st["apart"]))  # out along the roof and down the posts, on both sides
    wave = np.cos(3 * angle + np.float32(TAU * st["turn"]) + st["lag"])
    squeeze = float(np.clip((16 - s.togo) / 14, 0, 1)) if s.since > 4 else 0.0
    fat = 0.42 + 0.48 * squeeze - 0.12 * storm  # a lobe is where the wave is above this
    clear = np.clip((st["side"] - 0.10) * 25, 0, 1)  # the rotors never touch
    lobe = np.clip((wave - fat) * 12, 0, 1) * clear
    edge = np.clip(1.6 - np.abs(wave - fat - 0.10) / 0.11, 0, 1) * clear
    depth = np.where(st["front"], np.float32(1), np.float32(0.22 + 0.10 * drive))
    steel = c["steel"] + (c["burn"] - c["steel"]) * st["heat"]
    rgb += steel * (lobe * depth * alive * (0.08 + 0.14 * drive + 0.16 * storm + 0.35 * ear.thump * drive))[:, None]
    rgb += c["edge"] * (edge * depth * alive * (0.40 + 0.25 * drive + 0.35 * ear.crack * drive))[:, None]
    # Cold air, carried round in the pockets. The bass packs it tighter and brighter.
    size = -0.95 + 0.27 * ear.rumble + 0.08 * drive
    lump = np.clip((size - wave) * 9, 0, 1) * clear * (1 - 0.7 * squeeze)
    lump = lump * depth * (alive * (0.45 + 0.75 * ear.rumble))
    hotter = (storm if storm > 0.45 else 0.0) * np.clip(0.35 - 1.3 * st["y"], 0, 1)  # squeezed until it glows, on the way to the floor
    rgb += c["air"] * (lump * (1 - hotter))[:, None] + c["burn"] * (lump * hotter * 1.2)[:, None]

    # --- white-hot slugs in firing order -----------------------------------------------
    st["last"] += beats
    hit = ear.beat or ear.kick or ear.snap
    if drive > 0.5 and storm > (0.45 if s.drops else 0.7) and (s.drop or hit and st["last"] > 0.42):
        if s.drop:
            st["shot"] = 0
        corner = ORDER[st["shot"] % 4]
        st["shot"] += 1
        st["last"] = 0.0
        st["shots"] = st["shots"][-3:] + [[0.0, corner]]
        if second or s.drop:
            st["shots"].append([0.0, ACROSS[corner]])
    for shot in st["shots"]:
        shot[0] += beats
    st["shots"] = [shot for shot in st["shots"] if shot[0] < 1.7]
    hot, burn = np.zeros((2, f.cube.n), np.float32)
    for age, corner in st["shots"]:
        head = 1.0 - 2.0 * age / 0.22  # top to bottom in under a quarter of a beat
        if age < 0.45:
            behind = g.y - head
            slug = np.clip(behind * 20, 0, 1) * np.clip((1.0 - behind) * 1.6, 0, 1) * st["post"][corner]
            hot += slug * 1.3
        if age > 0.18:
            since = age - 0.18
            wide = 0.62 * (1 - np.exp(-since / 0.18))  # in edges
            away = st["gaps"][:, corner]
            burst = np.clip((wide - away) * 22, 0, 1) * np.exp(-since / 0.55)
            if corner in (0, 4):  # a shot at the back blows through to the front corner beside it
                burst = np.maximum(burst, np.clip((0.7 * wide - st["gaps"][:, corner ^ 1]) * 22, 0, 1) * np.exp(-since / 0.4))
            core = np.clip((wide * 0.55 - away) * 22, 0, 1) * np.exp(-since / 0.25)
            burn += burst * 1.2
            hot += core
    if st["shots"]:  # the slugs push the steel and the cold air aside
        rgb *= (1 - 0.85 * np.minimum(1, burn + hot))[:, None]
        rgb += c["burn"] * burn[:, None] + c["hot"] * hot[:, None]
    # Outside the chorus the beat still packs a lump into both front corners of the floor
    knock = ear.thump * drive * (1 - storm)
    if knock > 0.03:
        near = np.minimum(g.gaps[:, 1], g.gaps[:, 5])
        rgb += c["air"] * (np.clip((0.12 + 0.32 * knock - near) * 20, 0, 1) * knock * 1.1)[:, None]
    snare = ear.crack * drive
    if snare > 0.03:  # and the snare blows back through the inlet in the roof
        rgb += c["edge"] * ((g.y > 0.86) * np.clip((0.15 + 0.55 * snare - st["side"]) * 14, 0, 1) * snare * 0.8 * depth)[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the whine in the gap ------------------------------------------------------------
    ease("gap", h.level * (0.35 + 0.65 * h.shine), 0.06 if h.on else 0.35)
    ease("tone", h.pitch, 0.15)
    push = 0.10 + st["gap"] * (0.25 + 1.25 * st["tone"]) + 0.25 * squeeze
    glow = np.clip((push - st["reach"]) * 16, 0, 1)
    tip = np.clip(1.5 - np.abs(st["reach"] - push) / 0.06, 0, 1)
    shown = np.where(st["front"], 1.0, 0.35) * alive * s.hero_light
    whine = c["whine"] + (c["hot"] - c["whine"]) * st["heat"] * 0.6
    rgb += whine * (glow * shown * (0.12 + 0.85 * st["gap"]))[:, None]
    rgb += c["edge"] * (tip * shown * st["gap"] * 1.1)[:, None]
