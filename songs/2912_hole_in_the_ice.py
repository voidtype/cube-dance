"""A square hole sawn in the ice behind the sauna hut. The top of the cube is a sheet of milky blue
ice with one black gap in the middle of its front edge, and two birch ladders go down the front posts.
A single rosy bather tiptoes along the ice towards the gap, dithers, and dips a toe in: every kick is
that toe, and a cold ring runs out from the hole through the water below.

The drop is the jump. Pink vanishes into the black, a wide white ring races out under the ice to all
four walls, and the bather bursts up both ladders twice as pink. From then on the ladders pump with
the bass, the bather swims laps of the front, the snare cracks the ice, and later the sheet breaks
into floes. After the second jump there are two bathers, swimming opposite ways.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "1250921_Scandinavian Sunday_(Original Mix)", "artist": "", "bpm": 174.0, "seconds": 397}
SWATCHES = {"ice": "#86bfe0", "deep": "#06305c", "cold": "#e4fbff", "rosy": "#ff5a78", "hot": "#ff1457", "birch": "#f3dfb8"}


def setup(cube):
    g = Place(cube)
    front = g.z > 0.72
    top = g.y > 0.72
    hole = front & top & (np.abs(g.x) < 0.40)
    ladder = front & (np.abs(g.x) > 0.72)
    rung = np.mod((g.y + 1) * 3.5, 1.0)
    birch = (rung < 0.56) * np.where(np.mod(g.y * 23 + 3 * g.lane, 1.0) < 0.22, 0.25, 1.0)
    return {
        "hero": Hero("stab", 300, 1900), "score": Score(), "at": g, "front": front, "top": top, "hole": hole,
        "sheet": (top & ~hole).astype(np.float32), "ladder": ladder.astype(np.float32),
        "back": (g.post & ~front).astype(np.float32), "birch": birch.astype(np.float32),
        "rim": (front & top & (np.abs(np.abs(g.x) - 0.45) < 0.07)).astype(np.float32),
        "far": np.sqrt(g.x**2 + (g.y - 1) ** 2 + (g.z - 1) ** 2).astype(np.float32),
        "lap": np.arctan2(g.x, g.y) / (2 * np.pi) % 1.0,
        "floe": np.floor(g.around * 14).astype(int) % 14,
        "rings": [], "step": 0, "x": -0.95, "swim": 0.0, "climb": 0.0, "toe": 0.0, "crack": 0.0, "side": 0,
        "drift": 0.0, "pulse": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["rings"].clear()
    alive = float(min(1.0, 3 * f.energy))
    ink = {k: np.zeros(g.n, np.float32) for k in ("ice", "cold", "deep", "birch", "hot")}  # one plane of light each
    on, storm = s.drive, max(s.storm, 0.0)
    calm = 1 - on
    scene = s.scene % 4
    st["drift"] += beats
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-beats / 0.45)
    st["toe"] *= np.exp(-beats / 0.4)
    st["crack"] *= np.exp(-beats / 0.35)

    # The bather: three steps towards the hole, a toe in, and straight back out to the corner
    if ear.beat or (on < 0.4 and h.note and h.since < 0.02):
        st["step"] += 1
        if on > 0.4:
            st["toe"] = 1.0
            st["rings"] = st["rings"][-3:] + [[0.0, 0.75]]
        if st["step"] % 8 == 0:
            st["side"] ^= 1
    if ear.snap:
        st["crack"] = 1.0
    if s.drop:
        st["rings"] = [[0.0, 1.8]]
        st["climb"] = 0.0
    way = -1 if st["side"] == 0 else 1
    walk = (0.95, 0.80, 0.66, 0.54, 0.46, 0.54, 0.32, 0.72)[st["step"] % 8]
    st["x"] += (way * walk - st["x"]) * (1 - np.exp(-beats / 0.10))

    # The ice, breathing. It narrows to its front edge in the last bars before a jump.
    near = np.clip(1 - s.togo / 8, 0, 1) if s.togo < 90 else 0.0
    sheet = st["sheet"] * (0.17 + 0.14 * ear.voice + 0.16 * st["pulse"] * on)
    sheet = sheet * np.where(st["front"], 1.0, 0.45 * (1 - near))
    if storm > 0.3 and scene in (1, 3):  # floes: slabs of ice that rock apart
        rock = np.sin(st["drift"] * np.pi / 4 + st["floe"] * 2.4) > -0.1
        sheet = sheet * np.where(rock, 2.0, 0.12)
    ink["ice"] += sheet * alive
    ink["cold"] += st["rim"] * (0.35 + 0.5 * st["toe"]) * alive
    if st["crack"] > 0.02:  # the snare splits it along the lanes of the lacing
        split = st["sheet"] * (np.mod(g.lane * 7 + st["step"] * 0.37, 1.0) < 0.36)
        ink["cold"] += split * st["crack"] * 0.75 * (0.25 + 0.75 * on) * alive

    # Cold water below, only as deep as the bass
    water = np.clip((-0.78 + 0.75 * ear.rumble * on - g.y) * 5, 0, 1) * (~st["top"])
    wave = 0.65 + 0.35 * np.sin(5 * g.x + 4 * g.z + 1.2 * st["drift"])
    ink["deep"] += water * wave * (0.30 + 0.75 * on) * alive

    # Rings from the hole
    for ring in st["rings"]:
        ring[0] += beats * (1.45 if ring[1] > 1 else 1.15)
        wide = 0.42 if ring[1] > 1 else 0.20
        band = np.clip(1.6 - 1.6 * np.abs(st["far"] - ring[0] - 0.12) / wide, 0, 1)
        ink["cold"] += (band * ring[1] * float(np.exp(-ring[0] / 1.5)) * (~st["hole"]) * alive).astype(np.float32)
    st["rings"] = [r for r in st["rings"] if r[0] < 3.8]

    # Birch ladders. In the quiet they wait, dim. After the jump they pump pink with the bass.
    rungs = st["ladder"] * st["birch"]
    ink["birch"] += rungs * (0.30 + 0.25 * st["pulse"] * on) * (1 - 0.8 * storm) * (1 - 0.6 * near) * alive
    if storm > 0.02:
        after = s.since
        burst = np.clip((after - 0.7) / 1.1, 0, 1) if after < 4 else 1.0
        reach = -1.05 + 2.1 * burst * (1.0 if after < 4 else 0.35 + 0.65 * max(st["pulse"], 0.7 * ear.rumble))
        up = np.clip((reach - g.y) * 7, 0, 1)
        lip = np.clip(1.5 - np.abs(reach - g.y) / 0.09, 0, 1)
        posts = st["ladder"] + st["back"] * (0.55 if scene >= 2 and s.drops > 1 else 0.0)
        solid = 0.08 + 0.92 * st["birch"]
        ink["hot"] += posts * up * solid * storm * 0.95 * alive
        ink["birch"] += posts * lip * storm * 0.8 * alive

    world = (1 - 0.30 * h.shine * (0.4 + 0.6 * calm)) * s.light
    planes = np.stack([ink[k] for k in ink], 1) * np.float32(world)
    # The bather. On the ice in the quiet, under it once they've jumped.
    glow = np.zeros(g.n, np.float32)
    if storm < 0.6 or s.since < 0.7:
        fall = np.clip(s.since / 0.7, 0, 1) if s.since < 0.7 else 0.0
        x0 = st["x"] * (1 - fall)
        body = np.clip(1.7 - np.abs(g.x - x0) / (0.12 + 0.05 * h.level), 0, 1) * (st["front"] & st["top"])
        steam = np.exp(-np.square((g.x - x0) / 0.42)) * (st["front"] & st["top"]) * (g.grain < 0.25 + 0.5 * h.level)
        glow += (body + 0.35 * steam) * (1 - fall) * (0.75 + 0.45 * h.level)
        # its reflection, down on the floor in front
        glow += 0.40 * np.clip(1.6 - np.abs(g.x - x0) / 0.20, 0, 1) * (st["front"] & (g.y < -0.72))
    if storm > 0.3 and s.since > 1.8:
        st["swim"] += beats / 8 * (1 + 0.5 * h.level)
        for k in range(2 if s.drops > 1 or scene == 3 else 1):
            sign = 1 - 2 * k
            tail = np.mod(sign * (st["swim"] - sign * 0.5 * k - st["lap"] * 1.0) if k == 0 else st["swim"] + 0.5 + st["lap"], 1.0)
            swim = np.clip((0.20 - tail) / 0.20, 0, 1) * st["front"]
            head = (tail < 0.055) * st["front"]
            glow += (0.75 * swim + 0.6 * head) * storm * (0.65 + 0.5 * h.level)
    hue = c["rosy"] + (c["hot"] - c["rosy"]) * (0.6 * storm)
    planes *= np.clip(1 - 0.85 * glow, 0, 1).astype(np.float32)[:, None]
    planes[:, 3] += np.clip(glow - 0.9, 0, 1) * 0.5 * s.hero_light * alive
    bather = (glow * (1.15 * s.hero_light * alive)).astype(np.float32)
    rgb += np.column_stack((planes, bather)) @ np.stack([c[k] for k in ink] + [hue]).astype(np.float32)
