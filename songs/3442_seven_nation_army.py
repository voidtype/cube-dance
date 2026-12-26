"""Dried peas on a drum, the way a besieged town listens for diggers. A parchment skin is stretched over the floor and
seven mustard peas sit along its front edge, each thrown up the front posts by one note of the seven-note riff, higher
every time round, while an iron-red glow creeps in from the bottom corners with each thud. The drop is the mine going
off: a black block heaves up through the floor, the red brick wall splits from the middle of the roof and its courses
are knocked sideways by the snare, with the seven peas still bouncing on top.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Seven Nation Army (The Glitch Mob Remix)", "artist": "", "bpm": 120.0, "seconds": 257}
SWATCHES = {"skin": "#d9b98a", "mustard": "#ffc400", "iron": "#d01406", "ember": "#ff4a08", "bone": "#fff0d2"}
PEAS = np.linspace(-0.84, 0.84, 7).astype(np.float32)


def setup(cube):
    g = Place(cube)
    front = g.z > 0.6
    ax, az = np.abs(g.x), np.abs(g.z)
    across = np.where((np.abs(g.x) < az) | front & ~g.post, g.x, g.z)  # along whichever wall the light is in
    course = np.floor((g.y + 1.1) * 4.6).astype(int)
    floor, roof = (g.y < -0.80), (g.y > 0.80)
    sill, lintel = front & floor, front & roof
    dots = np.clip(1.6 - np.abs(g.x[:, None] - PEAS) / 0.062, 0, 1).astype(np.float32)
    post = np.stack([g.post & front & (g.x * p > -0.02 if abs(p) > 0.05 else True) for p in PEAS], 1).astype(np.float32)
    return {"hero": Hero("bass", 70, 340), "score": Score(), "at": g, "front": front, "across": across, "course": course,
            "floor": floor, "roof": roof, "sill": sill, "lintel": lintel, "dots_low": dots * sill[:, None],
            "dots_high": dots * lintel[:, None], "post": post, "corner": np.maximum(1 - ax, 1 - az), "ax": ax,
            "middle": np.hypot(g.x, g.z - 1.0), "face": np.where(front, 1.0, 0.7),
            "age": np.full(7, 9.0), "high": np.full(7, 0.5), "next": 0, "rounds": 0, "shift": 0.0, "slide": 0.0,
            "thud": 9.0, "heave": 0.0, "blast": 0.0, "creep": 0.0, "hold": 0.0, "crack": 0.0, "knock": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(rounds=0, thud=9.0, creep=0.0)
        st["age"][:] = 9.0

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    told = f.track.progress * 4.5 if f.track and f.track.progress is not None else 0.0
    chorus = s.storm > 0.6
    scene = s.scene % 4 if chorus else 0
    ease("blast", float(chorus), 0.12, 1.5)
    ease("creep", 0.0 if chorus else min(1.0, max(s.opened / 80, told)), 4.0)
    ease("hold", 0.0 if chorus else float(np.clip((8 - s.togo) / 6, 0, 1)), 0.4)
    blast, hold = st["blast"], 1 - 0.75 * st["hold"]
    st["thud"] += beats
    if ear.kick:
        st["thud"] = 0.0
    if ear.snap:
        st["shift"] += 0.5
        st["knock"] = 1.0
    st["knock"] *= np.exp(-beats / 0.30)
    st["slide"] += (st["shift"] - st["slide"]) * (1 - np.exp(-beats / 0.10))
    kick = np.exp(-st["thud"] / 0.45)
    drive = 0.3 + 0.7 * max(s.drive, min(1.0, 1.8 * f.energy))

    # --- before: the skin, and something digging underneath ---
    calm = (1 - blast) * alive
    if calm > 0.02:
        weave = ((st["across"] * 7.0 + 3.0 * g.lane) % 1.0) < 0.55
        dent = np.clip(1.4 - np.abs(st["middle"] - 1.9 * st["thud"]) / 0.24, 0, 1) * np.exp(-st["thud"] / 1.0)
        rgb += c["skin"] * (st["floor"] * st["face"] * (weave * (0.34 + 0.2 * h.level) + 0.7 * dent * drive) * calm * hold)[:, None]
        # Red comes in at the foot of the wall and up it, further with every thud
        top = -1.0 + (0.40 + 0.85 * st["creep"]) * (0.62 + 0.65 * kick * drive)
        wall = g.post * np.clip((top - g.y) * 8, 0, 1)
        foot = st["floor"] * (st["corner"] < 0.10 + 0.25 * st["creep"] + 0.35 * kick * drive)
        rgb += c["iron"] * (np.maximum(wall, foot * 0.8) * st["face"] * (0.45 + 0.55 * kick) * drive * calm * hold)[:, None]
        # The snare opens a hairline in the lintel, over the crowd's heads
        jag = 0.10 + 0.75 * st["knock"] * drive
        split = st["roof"] * (st["corner"] > 1 - jag) * (((st["across"] * 9 + 2 * g.lane) % 1.0) < 0.6)
        rgb += c["ember"] * (split * st["knock"] * st["face"] * 0.8 * calm * hold)[:, None]

    # --- after: the mine ---
    if blast > 0.02:
        since = min(s.since, 99.0)
        rise = 1 - np.exp(-since / 0.55)
        jump = kick * drive * (0.42 if scene != 1 else 0.20)
        ease("heave", -1.15 + 0.85 * rise + jump, 0.10, 0.35)
        brim = st["heave"]
        split = 0.10 + 0.16 * rise + (0.40 if scene == 1 else 0.16) * kick * drive
        # Courses of brick, every other one knocked the other way
        way = np.where(st["course"] % 2 == 0, 1.0, -1.0)
        brick = (st["across"] * 2.4 + 0.5 * (st["course"] % 2) + way * st["slide"] + 0.17 * g.lane) % 1.0 < 0.50
        gap = (st["course"] * 0.37 + st["slide"] * 0.5 + 0.25 * g.quarter) % 1.0 < 0.62
        up = g.y > brim
        laid = np.where(g.post, gap, brick) * up * (st["corner"] < 1 - split) * st["face"]
        rgb += c["iron"] * (laid * (0.50 + 0.45 * kick + 0.25 * ear.rumble) * blast * alive)[:, None]
        # Its torn edges are hot, and so is the rim of the block
        torn = st["roof"] * np.clip(1.4 - np.abs(st["corner"] - (1 - split)) / 0.05, 0, 1)
        rim = g.post * np.clip(1.5 - np.abs(g.y - brim) / 0.07, 0, 1)
        rgb += c["ember"] * (np.maximum(torn, rim) * (0.7 + 0.4 * kick) * blast * alive)[:, None]
        # Fissures in the block, opened by the bass
        if scene in (1, 3):
            vein = np.abs((st["across"] * 1.5 + 0.6 * g.y + 0.25 * st["slide"]) % 1.0 - 0.5) < 0.09 + 0.15 * h.level
        else:
            vein = np.abs((st["middle"] * 1.6 - 0.5 * st["thud"]) % 1.0 - 0.5) < 0.09 + 0.14 * h.level
        rgb += c["ember"] * (vein * st["floor"] * (0.35 + 0.65 * h.level) * blast * alive)[:, None]
        # Snare: masonry dust, a white knock along the roof from the split
        dust = st["roof"] * (g.grain > 0.4) * np.clip(1.3 - np.abs(st["corner"] - st["knock"]) / 0.22, 0, 1)
        rgb += c["bone"] * (dust * st["knock"] * 0.9 * blast * alive)[:, None]
        if since < 2.5:  # the blast itself, straight up the posts and out from the middle
            shock = np.clip(1.4 - np.abs(st["middle"] + g.y + 1 - 2.2 * since) / 0.30, 0, 1)
            rgb += c["bone"] * (shock * np.exp(-since / 1.6) * alive)[:, None]
    rgb *= s.light

    # --- seven peas, one a note ---
    age, high = st["age"], st["high"]
    age += beats
    if h.note:
        k = st["next"] % 7
        st["next"] += 1
        st["rounds"] += k == 6
        age[k] = 0.0
        high[k] = 2.0 if chorus else min(1.9, 0.55 + 0.22 * st["rounds"]) * (0.7 + 0.3 * h.level)
    if ear.snap and scene == 2:  # in the third scene the snare throws the lot
        late = age > 0.7
        age[late], high[late] = 0.0, 1.3
    air = np.clip(age / 1.25, 0, 1)
    tall = high * 4 * air * (1 - air)
    flying = (air < 1) & (tall > 0.12)
    base = -0.92 + blast * max(0.0, st["heave"] + 1.0)
    at = np.minimum(base + tall, 0.97)
    hot = np.exp(-age / 0.8)
    low = (1 - 0.95 * blast) * st["dots_low"] @ np.where(flying, 0.0, 0.55 + 0.45 * hot).astype(np.float32)
    ball = np.clip(1.6 - np.abs(g.y[:, None] - at) / 0.115, 0, 1) * st["post"]
    thrown = (ball * np.where(flying, 1.0, 0.0)).max(axis=1)
    # Those that reach the roof strike it, and after the blast they live up there
    hit = np.maximum(np.clip((at - 0.55) * 4, 0, 1) * flying, blast * (0.45 + 0.55 * hot))
    struck = st["dots_high"] @ hit.astype(np.float32)
    pea = np.maximum(np.maximum(low, thrown), struck)
    rgb *= (1 - 0.92 * np.minimum(pea * 2, 1))[:, None]
    rgb += c["mustard"] * (np.minimum(pea, 1) * alive * s.hero_light)[:, None]
