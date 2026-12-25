"""One long climb up a granite wall, and the valley you see from the top.

The hero is the climber. Every note is a hand landing: a hard chalk-white hold, left post, right post,
a reach higher each time, chimneying up between two posts with an orange rope running down behind it.
Old holds stay as chalk marks. At the top the lintel lights, and the climb moves on to the next wall.

Before dawn there's only that, a headlamp cone swinging over the rock and a hammer tapping in pitons.
In a breakdown first light does what it does on El Capitan: it comes DOWN the wall from the top, a
slanted hard line of pink going gold. On the drop the rock splits along the floor and leans open into
a V, a notch a beat, with the sun in the gap. Later come the King Swing (a rope swung from the rim)
and rockfall (a boulder tumbling through the frame). The second drop is the Firefall: molten orange
pours off one top corner and splashes along the floor. After it all, the climber abseils back down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, cone, inside, skin, turned

API = 1
SONG = {"title": "Yosemite - Wilkinson Remix", "artist": "KETTAMA/Interplanetary Criminal/Wilkinson",
        "bpm": 174, "seconds": 244}
SWATCHES = {"chalk": "#fff2de", "rope": "#ff4a0a", "granite": "#3d5cb8", "dawn": "#ff3f6c",
            "gold": "#ffa81c", "dusk": "#4a18c8"}
KNOBS = {"climber": Knob(1.0, 0, 1.5), "rock": Knob(1.0, 0.2, 1.5)}
PADS = {"firefall": Pad("hold", "rope"), "rockfall": Pad("fire", "granite")}
STEPS = 7  # holds from the floor to the rim
VALLEY, SWING, ROCKS, FIRE = range(4)
FIRST, SECOND = (VALLEY, SWING, ROCKS, VALLEY), (FIRE, ROCKS, FIRE, SWING)


def setup(cube):
    at = Place(cube)
    feet = cube.corner_xyz[[0, 1, 5, 4]]  # the posts, going round
    reach = np.stack([np.hypot(cube.xyz[:, 0] - p[0], cube.xyz[:, 2] - p[2]) for p in feet])
    floor = np.stack([np.abs(cube.xyz - p).sum(axis=1) for p in feet])  # metres along the frame
    lintel = []
    for i in range(4):
        a, b = feet[i], feet[(i + 1) % 4]
        k = 0 if abs(a[2] - b[2]) < 0.1 else 2  # the way this wall runs
        lintel.append((cube.xyz[:, 1] > 1.12) & (np.abs(cube.xyz[:, 2 - k] - a[2 - k]) < 0.2))
    tongues = np.convolve(np.tile(cube.rng.random(256), 3), np.ones(5) / 5, "same")[256:512]
    tongues = np.argsort(np.argsort(tongues)) / 256
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": at, "feet": feet, "reach": reach,
            "column": reach < 0.30, "floor": floor, "lintel": lintel, "tongues": tongues.astype(np.float32),
            "holds": [], "count": 0, "wall": 0, "summit": 0.0, "topped": 0, "slack": 0.0, "lamp": 0.0,
            "aim": np.zeros(3), "peg": 0.0, "pegs": 0, "open": 0.0, "clock": 0.0, "boulder": 9.0,
            "rocks": 0, "sun": 0.0, "hit": 0.0, "fire": 0.0, "pour": 9.0}


def paint(rgb, tone, much):
    """Add a colour where there's any light at all. Most of the cube is dark, so it's quick."""
    on = np.flatnonzero(much)
    rgb[on] += (tone if tone.ndim == 1 else tone[on]) * much[on, None].astype(np.float32)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    g, h, s = st["at"], st["hero"], st["score"].follow(f, st["hero"])
    ear, xyz = s.ear, f.cube.xyz
    beats, y = f.dt / s.span, xyz[:, 1]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["holds"].clear()
        st.update(sun=0.0, summit=0.0, boulder=9.0, pour=9.0, fire=0.0)
    ease = lambda name, to, n: st.__setitem__(name, st[name] + (to - st[name]) * (1 - np.exp(-beats / n)))
    st["clock"] += beats * (-1 if f.reverse else 1)
    storm, calm = s.storm, 1 - s.drive
    # The deck knows which half of the climb this is, even if we were mixed in late
    far = f.track.progress if f.track else None
    late = s.drops >= 2 if far is None else far > 0.6
    kinds = SECOND if late else FIRST
    kind = kinds[s.scene % 4] if storm > 0.4 else -1
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-beats / 0.45)

    # --- the climber finds the next hold ----------------------------------------------
    if h.note:
        down = s.drops >= 1 and late and s.togo > 90 and storm < 0.4  # the way home
        st["count"] += 1
        step = st["count"] % STEPS
        if step == 0:
            st["summit"], st["topped"] = 1.0, st["wall"]
            st["wall"] = (st["wall"] + (1 if storm < 0.4 else 2)) % 4
        high = (STEPS - 1 - step if down else step) / (STEPS - 1)
        post = (st["wall"] + step % 2) % 4
        st["holds"] = st["holds"][-6:] + [[post, -1.16 + 2.32 * high, 0.0]]
        st["slack"] = 1.0
    st["slack"] *= np.exp(-beats / 0.8)
    st["summit"] *= np.exp(-beats / 1.6)
    for one in st["holds"]:
        one[2] += beats
    last = st["holds"][-1] if st["holds"] else [st["wall"], -1.16, 9.0]

    # --- before dawn: a headlamp, and pitons going in ------------------------------------
    quiet = (1 - storm) * alive
    if quiet > 0.02:
        ease("lamp", 1.0 if h.on else 0.6, 1.0)
        head = np.array([st["feet"][last[0]][0], last[1], st["feet"][last[0]][2]]) * 0.95
        st["aim"] += (head - st["aim"]) * (1 - np.exp(-beats / 0.5))
        yaw = np.arctan2(-head[0], -head[2]) + 0.75 * np.sin(st["clock"] * np.pi / 8)
        beam = cone(turned(xyz, yaw=-yaw, at=st["aim"]) @ np.array(
            [[1, 0, 0], [0, 0, 1], [0, 1, 0]], np.float32), 0.24)
        far = np.linalg.norm(xyz - st["aim"], axis=1)
        paint(rgb, c["granite"], inside(beam) * (far > 0.5) * quiet * st["lamp"] * 1.2 * k["rock"])
        if ear.beat and s.drive > 0.3:
            st["pegs"], st["peg"] = st["pegs"] + 1, 1.0
        st["peg"] *= np.exp(-beats / 0.4)
        # Each piton goes in on the far wall, a notch higher than the one before
        n = st["pegs"]
        peg = st["column"][(st["wall"] + 2 + n // 8 % 2) % 4]
        made = (np.floor((y + 1.3) / 2.6 * 8) <= n % 8) & (np.abs(((y + 1.3) / 2.6 * 8) % 1 - 0.5) < 0.17)
        new = np.floor((y + 1.3) / 2.6 * 8) == n % 8
        paint(rgb, c["dawn"], peg * made * (0.28 + 1.1 * new * st["peg"]) * quiet * s.drive)

    # --- first light comes down the wall --------------------------------------------------
    near = np.clip(1 - s.togo / 56, 0, 1) if s.togo < 90 else np.clip((s.calm - 8) / 72, 0, 0.8)
    ease("sun", near if storm < 0.5 else 0.0, 3.0 if storm < 0.5 else 0.3)
    if st["sun"] > 0.01:
        lit = st["sun"]
        line = 1.55 - 2.7 * lit + 0.42 * g.x  # slanted: a ridge is in the way
        wall = (g.z > 0.86) | (g.x > 0.86) * (lit > 0.5)
        day = np.clip((y - line) / 0.03, 0, 1) * wall * np.clip((s.togo - 1) * 4, 0, 1)  # dark for the last beat
        glow = c["dawn"] + (c["gold"] - c["dawn"]) * np.clip((y - line) / 1.6, 0, 1)[:, None]
        paint(rgb, glow, day * quiet * (0.40 + 0.45 * lit))
        paint(rgb, c["chalk"], skin(y - line, 0.07) * wall * quiet * (lit > 0.03) * (s.togo > 1))

    # --- the drop ---------------------------------------------------------------------------
    if s.drop:
        st["open"], st["pour"] = 0.0, 0.0
    st["pour"] += beats
    if storm > 0.02:
        rock = k["rock"] * storm * alive
        if kind == VALLEY:
            # The rock hinges open from the middle of the floor, a notch on every beat, two bars a go
            turn = int(s.since) // 8 if s.since < 900 else ear.beats // 8
            beat = int(s.since) % 8 if s.since < 900 else ear.beats % 8
            goal = (0.22, 0.42, 0.60, 0.78, 0.98, 1.16, 1.32, 0.05)[beat]
            ease("open", goal, 0.16)
            u, w = (g.x, g.z) if turn % 2 == 0 else (g.z, -g.x)
            lean = np.arctan2(np.abs(u) * 1.3, y + 1.42) - st["open"]
            deep = np.hypot(u * 1.3, y + 1.42) * np.sin(np.clip(lean, -1.5, 1.5))
            face = np.clip(deep / 0.02, 0, 1) * (deep < 0.42)
            strata = (deep > 0.56) & (deep < 0.72)
            paint(rgb, c["granite"], (face * (0.6 + 0.6 * st["hit"]) + strata * 0.6) * rock)
            paint(rgb, c["dawn"], skin(deep - 0.07, 0.15) * rock * 1.5)
            where = np.zeros(3)
            where[0 if turn % 2 else 2] = 1.3 * (-1 if turn % 2 else 1)
            where[1] = 0.3 + 0.9 * min(1, st["open"])
            sun = inside(ball(xyz - where, 0.25 + 0.55 * st["open"])) * (deep < 0)
            paint(rgb, c["gold"], sun * (w > 0.8) * rock * 1.3)
        elif kind == SWING:
            # The King Swing: a rope hung from the rim, thrown right across the wall
            for i in range(2 if late else 1):
                way = (int(st["clock"]) // 16 + i) % 2
                u = xyz[:, 0] if way else xyz[:, 2]
                for ghost in range(3):
                    a = 1.02 * np.sin((st["clock"] - 0.22 * ghost) * np.pi / 4 + i * np.pi / 2)
                    off = np.abs(u * np.cos(a) + (y - 1.3) * np.sin(a))
                    along = (1.3 - y) * np.cos(a) + u * np.sin(a)
                    rope = np.clip((0.10 - 0.012 * ghost - off) / 0.02, 0, 1) * (along > 0)
                    tone = c["gold"] if ghost == 0 else c["rope"] if i == 0 else c["dusk"]
                    paint(rgb, tone, rope * rock * (1.3, 0.65, 0.3)[ghost])
            rim = (y > 1.2) * (np.abs(u) < 0.16 + 0.35 * st["hit"])
            paint(rgb, c["dawn"], rim * rock * (0.4 + 0.6 * st["hit"]))
        elif kind == ROCKS and ear.beat and st["boulder"] > 3.4:
            st["boulder"], st["rocks"] = 0.0, st["rocks"] + 1
    ease("fire", 1.0 if kind == FIRE or f.pad["firefall"].held else 0.0, 0.4)

    if f.pad["rockfall"].pressed:
        st["boulder"], st["rocks"] = 0.0, st["rocks"] + 1
    if st["boulder"] < 4:
        st["boulder"] += beats
        q, n = st["boulder"] / 3.6, st["rocks"]
        side = st["feet"][n * 3 % 4] * 0.62
        spot = (side[0], 2.1 - 4.0 * q**1.5, side[2])
        p = turned(xyz, yaw=n + 1.5 * q, pitch=3.2 * q, roll=0.6 * n, at=spot)
        d = box(p, 0.85, 0.62, 0.72)
        paint(rgb, c["granite"], inside(d) * (0.55 + 0.5 * st["hit"]) * k["rock"] * alive)
        paint(rgb, c["rope" if late else "gold"], skin(d, 0.09) * 1.2 * alive)
        # and the dust runs out along the floor where it lands
        out = st["floor"][n * 3 % 4]
        paint(rgb, c["dawn"], (np.abs(out - 3.2 * (q - 0.72) * 3) < 0.16) * (q > 0.72) * (y < -1.1) * alive)

    # --- the Firefall ------------------------------------------------------------------------
    if st["fire"] > 0.02:
        lip = 2 + s.scene % 4 // 2  # it comes off another corner the second time
        for i, (post, much) in enumerate(((lip, 1.0), ((lip + 2) % 4, 0.85))):
            splash = 1.1 + 1.0 * st["hit"]
            wet = np.flatnonzero(st["column"][post] | (y < -1.12) & (st["floor"][post] < splash))
            path = np.where(st["column"][post][wet], 1.3 - y[wet], 2.6 + st["floor"][post][wet])
            row = ((path - 2.6 * st["clock"] / 1.6) * 34 + 90 * i + 40 * g.lane[wet]).astype(int) % 256
            flame = st["tongues"][row]
            # down the post, then over the floor
            run = np.clip((3.0 * st["pour"] - path) / 0.05, 0, 1) * st["fire"] * much * alive
            rgb[wet] += c["rope"] * (run * (0.45 + 1.2 * flame))[:, None]
            rgb[wet] += c["gold"] * (run * (flame > 0.68) * 1.0)[:, None]
            river = st["lintel"][post] * (np.abs((st["floor"][post] - 2.6 + 1.3 * st["clock"]) % 0.65 - 0.3) < 0.13)
            paint(rgb, c["dusk"], river * st["fire"] * alive * 1.1)
        # Evening goes on overhead, one dark violet edge across from the water
        paint(rgb, c["dusk"], st["lintel"][(lip + 1) % 4] * st["fire"] * alive * (0.35 + 0.65 * st["hit"]))

    # --- the hero, on top ---------------------------------------------------------------------
    rgb *= s.light * (1 - 0.45 * h.shine)
    glow = k["climber"] * s.hero_light * alive
    post, high, _ = last
    # The rope pays out under the climber, and jerks as each hand lands
    if st["holds"]:
        weave = np.abs((y * 3.2 + st["clock"] * 0.25 + 0.5 * st["slack"]) % 1 - 0.5) < 0.30
        rope = (st["reach"][post] < 0.30) & (y < high) & weave
        paint(rgb, c["rope"], rope * glow * (0.30 + 0.7 * st["slack"]) * (1 - 0.6 * storm))
    for i, (post, high, age) in enumerate(st["holds"]):
        newest = i == len(st["holds"]) - 1
        size = (0.19 + 0.10 * np.exp(-age / 0.25)) * f.size if newest else 0.11
        spot = st["column"][post] & (np.abs(y - high) < size)
        bright = 0.55 + 0.9 * h.level if newest else 0.45 * np.exp(-age / 7)
        rgb[spot] *= 0.15  # a hold has a dark, hard outline whatever is behind
        rgb[spot] += c["chalk"] * (bright * glow)
    if st["summit"] > 0.02:
        top = st["lintel"][st["topped"]]
        rgb[top] += c["chalk"] * (1.1 * st["summit"] * glow)
    f.light("firefall", c["rope"], 0.2 + 0.8 * st["fire"])
