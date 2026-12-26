"""A square hole sawn in the ice behind the sauna hut. The top of the cube is a sheet of milky blue
ice with one black gap in the middle of its front edge, and two birch ladders go down the front posts.
A single rosy bather tiptoes along the ice towards the gap, dithers, and dips a toe in: every kick is
that toe, and a cold ring runs out from the hole through the water below. When the music holds its
breath everything goes out but the bather, at the very edge.

The drop is the jump. Pink vanishes into the black, a wide white ring races out under the ice to all
four walls, and the bather bursts up both ladders twice as pink. After that every eight bars is one
thing alone on black: a single ladder pumping with the bass, swapping sides each bar; the sheet broken
into floes that rock; rings leaving the hole on every kick; the pink swimmer doing laps of the front.
After the second jump there are two of them, swimming opposite ways.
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
        "drift": 0.0, "pulse": 0.0, "low": 0.0, "all": 0.0, "still": 0.0, "alone": 0.0,
        "face": front + 0.6 * (g.z < -0.72), "floor": (g.y < -0.76).astype(np.float32),
    }


def undertow(f):
    """The sub on its own, and everything, neither of them levelled, so a held breath reads as one."""
    w = f.audio.wave
    if w is None or len(w) < 32:
        return 0.1 * f.audio.bass, 0.2 * f.audio.level
    mono = np.mean(w, axis=1, dtype=np.float64)
    total = np.cumsum(mono)
    n = len(total) // 16
    return float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n)))), float(np.sqrt(np.mean(np.square(mono))))


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st["low"] = st["still"] = st["alone"] = st["all"] = 0.0
    alive = float(min(1.0, 3 * f.energy))
    ink = {k: np.zeros(g.n, np.float32) for k in ("ice", "cold", "deep", "birch", "hot")}  # one plane of light each
    low, loud = undertow(f)
    st["all"] += (loud - st["all"]) * (1 - np.exp(-dt / 0.35))
    st["low"] += (low - st["low"]) * (1 - np.exp(-dt / (0.10 if low > st["low"] else 0.45)))
    storm = max(s.storm, 0.0) if s.since < 20 or s.drive > 0.4 else 0.0
    on = float(max(s.drive, 0.85 * np.clip((st["low"] - 0.030) / 0.015, 0, 1)))
    calm = 1 - on
    st["drift"] += beats
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-beats / 0.45)
    st["toe"] *= np.exp(-beats / 0.4)
    st["crack"] *= np.exp(-beats / 0.35)

    # A held breath: the song thins to nearly nothing, and all the lights but one go out
    st["still"] = 0.0 if s.drop or on > 0.5 else st["still"] + beats
    alone = float(st["still"] > 1 and st["all"] < (0.062 if st["alone"] > 0.5 else 0.052))
    st["alone"] += (alone - st["alone"]) * (1 - np.exp(-beats / 0.3))
    awake = 1 - float(st["alone"])

    # What the storm shows, one thing at a time: 0 a ladder, 1 floes, 2 rings, 3 the swimmer
    jump = s.since < 16
    act = -1 if storm < 0.35 else 4 if jump else (s.scene + 2 * max(0, s.drops - 1)) % 4

    # The bather: three steps towards the hole, a toe in, and straight back out to the corner
    if ear.beat or (on < 0.4 and h.note and h.since < 0.02):
        st["step"] += 1
        if on > 0.4:
            st["toe"] = 1.0
            if act in (-1, 2):
                st["rings"] = st["rings"][-3:] + [[0.0, 1.3 if act == 2 else 0.75]]
        if st["step"] % 8 == 0:
            st["side"] ^= 1
    if ear.snap:
        st["crack"] = 1.0
    if s.drop:
        st["rings"] = [[0.0, 2.2]]
        st["climb"] = 0.0
    way = -1 if st["side"] == 0 else 1
    walk = (0.95, 0.80, 0.66, 0.54, 0.46, 0.54, 0.32, 0.72)[st["step"] % 8]
    if awake < 0.5:  # toes over the edge, rocking
        walk = 0.50 + 0.05 * (st["step"] % 2)
    st["x"] += (way * walk - st["x"]) * (1 - np.exp(-beats / 0.10))

    near = np.clip(1 - s.togo / 8, 0, 1) if s.togo < 90 else 0.0
    front_top = st["sheet"] * st["front"]
    if act == -1:  # the ice, breathing, and the ladders waiting
        sheet = st["sheet"] * (0.20 + 0.16 * ear.voice + 0.20 * st["pulse"] * on)
        ink["ice"] += sheet * np.where(st["front"], 1.0, 0.22 * (1 - near)) * alive * awake
        rungs = st["ladder"] * st["birch"]
        ink["birch"] += rungs * (0.30 + 0.35 * st["pulse"] * on) * (1 - 0.6 * near) * alive * awake
        if on > 0.4:  # the toe's wet print, straight down the ladder on its side
            wet = np.clip((-1 + 2.0 * st["toe"] - g.y) * 6, 0, 1) * (g.x * way > 0)
            ink["hot"] += st["ladder"] * wet * 0.55 * st["toe"] * alive
    elif act == 1:  # floes: slabs that rock apart, tipping over on each kick
        tip = np.sin(st["drift"] * np.pi / 4 + st["floe"] * 2.4 + 0.5 * np.pi * (st["step"] % 2))
        rock = np.clip(tip * 6 + 3.2, 0, 1)
        ink["ice"] += st["sheet"] * rock * (0.55 + 0.45 * st["pulse"]) * alive
        ink["cold"] += st["sheet"] * rock * 0.45 * st["pulse"] * st["front"] * alive
    elif act == 4:  # the sheet flashes white from below and settles
        ink["cold"] += st["sheet"] * float(0.95 * np.clip(s.since / 0.8 - 0.3, 0, 1) * np.exp(-s.since / 9)) * alive
    ink["cold"] += st["rim"] * (0.35 + 0.5 * st["toe"]) * alive * (0.6 if act == 3 else 1.0)
    if st["crack"] > 0.02 and act != 3:  # the snare splits the front edge along the lanes of the lacing
        split = front_top * (np.mod(g.lane * 7 + st["step"] * 0.37, 1.0) < 0.45)
        ink["cold"] += split * st["crack"] * 0.8 * (0.25 + 0.75 * on) * alive * awake

    # Cold water, only on the floor, in patches that drift
    if act in (-1, 0, 4):
        wave = np.sin(4 * g.x + 3 * g.z + 1.2 * st["drift"]) > (0.1 if act == -1 else -0.4)
        ink["deep"] += st["floor"] * wave * (0.25 + 0.9 * on * (0.4 + 0.6 * ear.rumble)) * alive * awake

    # Rings from the hole
    for ring in st["rings"]:
        big = ring[1] > 2
        ring[0] += beats * (1.0 if big else 1.15)
        wide = 0.75 if big else 0.55 if ring[1] > 1 else 0.20
        band = np.clip(1.6 - 1.6 * np.abs(st["far"] - ring[0] - 0.12) / wide, 0, 1)
        ink["cold"] += (band * ring[1] * float(np.exp(-ring[0] / 1.8)) * (~st["hole"]) * alive).astype(np.float32)
    st["rings"] = [r for r in st["rings"] if r[0] < 3.8]

    # Birch ladders, pumping pink. Both for the jump, then one at a time, swapping each bar.
    if act in (0, 4):
        burst = float(np.clip((s.since - 0.7) / 1.1, 0, 1)) if s.since < 4 else 1.0
        reach = -1.05 + 2.1 * burst * (1.0 if jump else 0.45 + 0.55 * max(st["pulse"], 0.7 * ear.rumble))
        up = np.clip((reach - g.y) * 7, 0, 1)
        lip = np.clip(1.5 - np.abs(reach - g.y) / 0.09, 0, 1)
        posts = st["ladder"] if jump else st["ladder"] * (g.x * (1 if ear.beats // 4 % 2 else -1) > 0)
        solid = 0.25 + 0.75 * st["birch"] if not jump else 1.0
        ink["hot"] += posts * up * solid * storm * 1.05 * alive
        ink["birch"] += posts * lip * storm * 0.8 * alive

    world = (1 - 0.30 * h.shine * (0.4 + 0.6 * calm)) * s.light
    planes = np.stack([ink[k] for k in ink], 1) * np.float32(world)
    # The bather. On the ice in the quiet, under it once they've jumped.
    glow = np.zeros(g.n, np.float32)
    if act == -1 or s.since < 0.7:
        fall = np.clip(s.since / 0.7, 0, 1) if s.since < 0.7 else 0.0
        x0 = st["x"] * (1 - fall)
        body = np.clip(1.7 - np.abs(g.x - x0) / (0.12 + 0.05 * h.level), 0, 1) * (st["front"] & st["top"])
        steam = np.exp(-np.square((g.x - x0) / 0.42)) * (st["front"] & st["top"]) * (g.grain < 0.25 + 0.5 * h.level)
        glow += (body + 0.35 * steam) * (1 - fall) * (0.75 + 0.45 * h.level)
        # its reflection, down on the floor in front
        glow += 0.40 * np.clip(1.6 - np.abs(g.x - x0) / 0.20, 0, 1) * (st["front"] & (g.y < -0.72))
    if act == 3:
        st["swim"] += beats / 10 * (0.5 + 1.4 * st["pulse"])  # a stroke on every kick
        for k in range(2 if s.drops > 1 else 1):
            sign = 1 - 2 * k
            tail = np.mod(sign * (st["swim"] - sign * 0.5 * k - st["lap"] * 1.0) if k == 0 else st["swim"] + 0.5 + st["lap"], 1.0)
            swim = np.clip((0.46 - tail) / 0.25, 0, 1) * st["face"]
            head = (tail < 0.09) * st["face"]
            glow += (0.85 * swim + 0.6 * head) * storm * (0.65 + 0.5 * h.level)
    hue = c["rosy"] + (c["hot"] - c["rosy"]) * (0.6 * storm)
    planes *= np.clip(1 - 0.85 * glow, 0, 1).astype(np.float32)[:, None]
    planes[:, 3] += np.clip(glow - 0.9, 0, 1) * 0.5 * s.hero_light * alive
    bather = (glow * (1.15 * s.hero_light * alive)).astype(np.float32)
    rgb += np.column_stack((planes, bather)) @ np.stack([c[k] for k in ink] + [hue]).astype(np.float32)
