"""A miner's tea break. One small lamp set down on a ledge at the front of the cube throws a warm triangle of ochre
light up the rock, hard edged, with dust turning slowly in it. Everything outside the triangle is black.

The drop kicks the lamp over. It rolls along the ledge and its triangle tumbles round the walls, a lurch on every
kick, showing seams of copper and gold in rock you couldn't see before. The snare is a pick: a cold blue spark
that splits a corner. Melody notes find gold in whatever the lamp happens to be lighting. Later drops knock a
second lamp the other way, and the two triangles cross. Then somebody rights it, and tea goes on.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Time for Myself (Original Mix)", "artist": "Feed Me", "bpm": 128, "seconds": 217}
SWATCHES = {"ochre": "#ff8a1c", "rust": "#b83200", "gold": "#ffd98a", "flame": "#fff3d6", "spark": "#5fc4ff"}


def setup(cube):
    at = Place(cube)
    rng = cube.rng
    # Rock: slanting beds of different stone, some of them nearly black
    bed = np.floor((at.y * 1.0 + 0.45 * at.x + 0.35 * at.z + 3) * 5.5).astype(int)
    stone = np.array([1.0, 0.55, 0.85, 0.42, 1.0, 0.7])[bed % 6]
    # Seams of ore: chunks about a hand wide
    lump = np.floor((cube.xyz + 3) / 0.17).astype(int)
    code = (lump[:, 0] * 73 + lump[:, 1] * 179 + lump[:, 2] * 283) % 97
    return {"hero": Hero("lead", 330, 1300), "score": Score(), "at": at, "stone": stone.astype(np.float32),
            "rusty": (bed % 3 == 1), "ore": code % 12, "deep": ((1 - at.z) / 2).astype(np.float32),
            "angle": 0.0, "speed": 0.0, "second": 0.0, "lamp": -0.45, "rolling": False, "way": 1.0,
            "kick": 0.0, "pick": 0.0, "struck": 7, "vein": 0, "gleam": 0.0, "lands": 0, "began": 0, "burst": 0.0,
            "quiet": 0.0, "loud": 0.0, "busy": False, "wide": 0.36,
            "dust": rng.random((14, 3)), "corner_xyz": np.asarray(cube.corner_xyz)}


def triangle(x, y, at_x, at_y, angle, half):
    """How far inside a lamp's beam each light is, as an angle. The beam starts at the lamp."""
    dx, dy = x - at_x, y - at_y
    off = np.abs((np.arctan2(dx, dy) - angle + np.pi) % (2 * np.pi) - np.pi)
    return half - off, np.hypot(dx, dy)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        st.update(angle=0.0, speed=0.0, second=0.0, rolling=False, quiet=0.0, loud=0.0, busy=False, burst=0.0)
    alive = min(1.0, 3 * f.energy)
    st["busy"] = busy = ear.drive > (0.40 if st["busy"] else 0.55)
    st["quiet"] += beats * (not busy)
    st["loud"] = st["loud"] + beats if busy else 0.0
    drop = s.drop or st["quiet"] > 12 and busy and (ear.kick or ear.beat) and s.togo > 4
    if drop or st["loud"] > 6:
        st["quiet"] = 0.0
    if drop:
        st["lands"] += 1
        st["began"], st["burst"], st["rolling"] = ear.beats, 1.0, True
        st["way"] = -st["way"]
    elif busy and st["loud"] > 8 and s.since > 900 and s.opened > 64:
        st["rolling"] = True
    if st["quiet"] > 4:
        st["rolling"] = False
    for name, hit, slow in (("kick", ear.kick, 0.40), ("pick", ear.snap, 0.30), ("gleam", h.note, 0.55), ("burst", False, 2.2)):
        st[name] = 1.0 if hit else st[name] * np.exp(-beats / slow)
    if ear.snap:
        st["struck"] = int(rng.choice([1, 3, 5, 7]))  # the pick lands on the front face
    if h.note:
        st["vein"] = (st["vein"] + 5) % 12
    scene = (ear.beats - st["began"]) // 32
    two = st["rolling"] and (st["lands"] >= 2 or scene % 2 == 1)
    st["second"] += (float(two) - st["second"]) * (1 - np.exp(-beats / 0.3))

    # --- the lamp: standing, knocked or rolling
    if st["rolling"]:
        if ear.kick or drop:
            st["speed"] = 1.0
        st["speed"] *= np.exp(-beats / 0.55)
        st["angle"] += st["way"] * beats * (0.35 + 1.9 * st["speed"]) * (1.25 if scene % 4 == 3 else 1.0)
        go = 0.72 * np.sin(st["angle"] / 2)  # it rolls along the ledge as it turns
        half = 0.62 + 0.16 * st["kick"] + 0.25 * st["burst"]
    else:
        st["angle"] = (st["angle"] + np.pi) % (2 * np.pi) - np.pi
        rock = 0.22 * np.sin(f.t / s.span * np.pi / 8)
        if busy:  # set down on a shaking ledge: it hops from side to side
            rock = 0.42 * (1 if ear.beats % 2 else -1) * (0.6 + 0.4 * st["kick"])
        st["angle"] += (rock - st["angle"]) * (1 - np.exp(-beats / (0.18 if busy else 1.2)))
        go = -0.30 if not busy else -0.30 * (1 if ear.beats // 4 % 2 else -1)
        half = 0.46 + 0.20 * st["kick"] if busy else 0.40 - 0.16 * min(1.0, st["quiet"] / 24) + 0.05 * h.level
    st["lamp"] += (go - st["lamp"]) * (1 - np.exp(-beats / 0.3))
    st["wide"] += (half - st["wide"]) * (1 - np.exp(-beats / 0.10))
    x, y, deep = at.x, at.y, st["deep"]
    # While it rolls it's kicked up off the ledge, so the triangle can point any way
    high = -0.93 if not st["rolling"] else -0.55 + 0.35 * st["burst"]

    inside, far = triangle(x, y, st["lamp"], high, st["angle"], st["wide"])
    beam = inside > 0
    rim = beam & (inside < 0.07)
    if st["second"] > 0.02:
        in2, far2 = triangle(x, y, -st["lamp"], -high, np.pi - st["angle"] * 1.0 + 0.5, st["wide"] * 0.85)
        beam2 = in2 > 0
    # The light runs back along the walls, further when the lamp is knocked
    reach = 0.30 + (0.75 * max(st["kick"], st["burst"]) + 0.25 * ear.rumble if busy else 0.12 * h.level)
    lit = np.where(deep < 0.14, 1.0, np.clip((reach - deep) * 6, 0, 0.7))
    flicker = 1 + 0.06 * np.sin(f.t * 9) * np.sin(f.t * 5.3)
    power = (0.55 + 0.40 * st["kick"] if busy else 0.50 + 0.12 * h.level) * flicker * alive
    rock = st["stone"] * power * lit / (0.80 + 0.16 * far)
    tone = np.where(st["rusty"][:, None], c["rust"], c["ochre"])
    rgb += tone * (rock * beam)[:, None]
    rgb += c["gold"] * (rim * lit * (0.35 + 0.4 * st["kick"] * busy) * alive)[:, None]
    if st["second"] > 0.02:
        rgb += c["rust"] * (beam2 * st["second"] * rock * 1.1)[:, None]
        rgb += c["flame"] * (beam2 & beam)[:, None] * (0.40 * st["second"] * alive * lit)[:, None]

    # Dust turning in the light, only where the lamp shows it
    st["dust"][:, 1] = (st["dust"][:, 1] + beats * (0.05 + 0.16 * ear.air)) % 1.0
    spots = st["dust"][:, 1] * 2.3 - 1.15
    if not busy:
        drift = np.abs(y[:, None] - spots[None, :7]) < 0.035
        side = (at.x[:, None] > 0) == (st["dust"][None, :7, 0] > 0.5)
        dust = (drift & side).any(axis=1) & beam & (deep < 0.2)
        rgb += c["flame"] * (dust * 0.75 * alive)[:, None]

    # The melody finds gold in the rock
    if st["gleam"] > 0.03:
        shown = beam | (st["second"] > 0.5) & beam2 if st["second"] > 0.02 else beam
        ore = ((st["ore"] == st["vein"]) | (st["ore"] == (st["vein"] + 6) % 12)) & shown & (lit > 0.1)
        rgb += c["flame"] * (ore * st["gleam"] * (0.6 + 0.5 * h.level) * alive)[:, None]

    # Bass shakes the ledge it stands on
    ledge = (y < -0.86) & (at.z > 0.7)
    rgb += c["rust"] * (ledge * ((0.18 + 0.45 * ear.rumble) if busy else 0.10) * alive)[:, None]
    rgb *= s.light
    # The lamp itself, last to go out
    flame = np.hypot(x - st["lamp"], y + 0.93) + 2 * np.maximum(deep - 0.15, 0) < 0.13
    rgb += c["flame"] * (flame * (0.75 + 0.25 * h.level) * alive * max(s.hero_light, 0.1))[:, None]
    # A pick strikes: cold sparks fly out of one corner along its three edges
    if st["pick"] > 0.04 and busy:
        gap = at.gaps[:, st["struck"]]
        ring = np.abs(gap - 0.52 * (1 - st["pick"])) < 0.05 + 0.05 * st["pick"]
        rgb += c["spark"] * (ring * st["pick"] ** 0.7 * 0.95 * alive * s.light)[:, None]
