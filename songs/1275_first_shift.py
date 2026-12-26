"""First shift under a saw-toothed factory roof. Four slanted panes sit along the top of the cube. Each
piano chord lets the sun into the next one, and a long slanted shaft of apricot slides down from it over
machines that are still cold and blue-green, going pink where it lands on the floor.

Before the drop the shafts are drawn back up until only the panes glow. Then the line shaft starts: all four
shafts stand open, chopped by belts that run down one side of the cube and up the other, while presses
stamp along the floor on the kick and clamp the posts on the snare. The sun moves on with every scene, so
the shafts lean the other way, then cross.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Morning Light", "artist": "Nu:Logic", "bpm": 174.0, "seconds": 395}
SWATCHES = {"apricot": "#ffa040", "rose": "#ff3f6e", "sun": "#ffe9a8", "steel": "#1f8fa0"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = (z > 0.72).astype(np.float32)
    tooth = (x + 0.30 * (1 - y)) * 2 + 2  # panes on the roof, 0 to 4 from left to right
    return {"hero": Hero("stab", 300, 1400), "score": Score(), "at": at, "front": front, "down": (1 - y) / 2,
            "roof": (y > 0.72) * (0.3 + 0.7 * front), "pane": np.clip(tooth, 0, 3.99).astype(int),
            "glass": np.abs(np.clip(tooth, 0, 3.99) % 1.0 - 0.5) < 0.36,
            "deep": 0.08 + 0.92 * np.clip((z + 1) / 1.6, 0, 1),
            "tint": np.clip((1 - y) / 2, 0, 1)[:, None].astype(np.float32),
            "bay": np.floor((x + 1) * 2.999).astype(int) + np.floor((z + 1) * 1.499).astype(int),
            "lit": np.zeros(4), "head": np.full(4, 9.0), "next": 0, "wait": 9.0, "belt": 0.0, "sun": 0.0,
            "stamp": 0.0, "clamp": 0.0, "odd": 0, "open": 0.0, "lean": 1.0, "burst": 0.0}


def _shafts(x, y, z, lean, sun, wide):
    """Which of the four shafts a light is in, and whether it's in one."""
    q = (x + lean * 0.42 * (y - 1) + 0.16 * z + sun) * 2 + 2
    return np.floor(q).astype(int) % 4, np.abs(q % 1.0 - 0.5) < wide


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, front, down = s.ear, dt / s.span, st["front"], st["down"]
    if f.discontinuity:
        st["lit"][:], st["head"][:] = 0.0, 9.0
        st.update(stamp=0.0, clamp=0.0, open=0.0, burst=0.0)
    alive, drive = min(1.0, 3 * f.energy), s.drive
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))
    near = float(np.clip(s.togo / 12, 0, 1))  # the shafts are drawn up before a drop

    # --- the chords let the sun in, one pane after another ---
    st["wait"] += beats
    if h.note and st["wait"] > 0.9 or st["wait"] > 8 and ear.beat:
        k = st["next"] = (st["next"] + 1) % 4
        st["lit"][k], st["head"][k], st["wait"] = 1.0, 0.0, 0.0
    st["head"] += beats / (0.9 if s.since < 4 else 2.5)  # the drop throws all four down at once
    st["lit"] *= np.exp(-beats / 7)
    if s.drop:
        st["burst"] = 1.0
        st["head"][:] = 0.0
        st["lit"][:] = 1.0
    st["burst"] *= np.exp(-beats / 24)
    st["open"] += (storm - st["open"]) * (1 - np.exp(-beats / (0.3 if storm > st["open"] else 3)))
    if ear.beat:
        st["odd"] ^= 1
        st["stamp"] = 1.0
    if ear.snap and st["clamp"] < 0.25:
        st["clamp"] = 1.0
    st["stamp"] *= np.exp(-beats / 0.5)
    st["clamp"] *= np.exp(-beats / 0.45)
    scene = (s.scene + max(0, s.drops - 1)) % 3 if s.drops else 0
    st["lean"] += ((-1.0 if scene == 1 else 1.0) - st["lean"]) * (1 - np.exp(-beats / 2.5))
    st["sun"] = (st["sun"] + beats / 64) % 2.0
    st["belt"] = (st["belt"] + beats * (0.05 + 0.95 * drive) * 0.75) % 64

    # --- the machines: cold, and stamping when there's a beat ---
    floor = g.y < -0.72
    press = st["bay"] % 2 == st["odd"]
    rgb += c["steel"] * (floor * front * (0.09 + press * 0.9 * st["stamp"] * drive))[:, None]
    rgb += c["steel"] * (floor * (1 - front) * press * 0.45 * st["stamp"] * drive)[:, None]
    jaw = np.abs(np.abs(g.y) - (0.16 + 0.42 * (1 - st["clamp"]))) < 0.13
    rgb += c["steel"] * (jaw * g.post * (0.35 + 0.65 * front) * 1.0 * st["clamp"] * drive)[:, None]

    # --- the shafts of light ---
    wide = 0.27 + 0.07 * st["burst"] + 0.03 * ear.rumble
    which, inside = _shafts(g.x, g.y, g.z, st["lean"], st["sun"], wide if scene != 2 else wide * 0.62)
    head, lit = st["head"][which], st["lit"][which]
    slid = np.clip((head - down) * 9, 0, 1) * np.clip((near * 1.3 - down) * 9, 0, 1)
    beam = inside * slid * (lit * (0.62 + 0.25 * h.level) * (1 - 0.4 * st["open"]) + st["open"] * (0.42 + 0.30 * st["burst"]))
    if scene == 2 and st["open"] > 0.05:
        other, cross = _shafts(g.x, g.y, g.z, -st["lean"], -st["sun"], wide * 0.62)
        beam = np.maximum(beam, cross * slid * st["open"] * (0.36 + 0.3 * st["lit"][other]))
    # Belts chop them: down the left of the cube, up the right, round on the shaft
    run = np.where(g.x < 0, g.y, -g.y) * 1.25 + g.z * 0.3
    slot = (run + st["belt"]) % 1.0
    beam = beam * (1 - 0.92 * (slot < 0.27) * min(1.0, 1.2 * drive))
    edge = np.clip(1 - np.abs(head - down - 0.05) * 9, 0, 1) * inside * lit  # the leading edge is hottest
    warm = c["apricot"] + (c["rose"] - c["apricot"]) * st["tint"] ** 1.5
    rgb += warm * (beam * st["deep"] * 1.15)[:, None]
    rgb += c["sun"] * (edge * (head < 1.1) * 0.7 * near * (0.3 + 0.7 * front))[:, None]
    rgb *= alive * s.light

    # --- the panes, last: each chord is the sun hitting glass ---
    fresh = np.exp(-st["head"] * 2.5 / 1.2)
    glow = 0.10 + 0.45 * st["lit"] + 0.65 * fresh
    if s.togo < 12:
        glow = np.maximum(glow, 0.5 * np.clip(4 * (1 - near) - np.arange(4) * 0.6, 0, 1))
    rgb += c["sun"] * (st["roof"] * st["glass"] * glow[st["pane"]] * alive * s.hero_light)[:, None]
