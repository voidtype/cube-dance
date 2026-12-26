"""A barometer. Mercury creeps up the front left post of the cube through the weather, slate violet at the foot, green
in the middle, fair-weather gold at the top. Kicks pump it and send isobars, hard curved lines of equal pressure,
swelling out from the bulb across the frame. Each snare is a tap on the glass: the column slips back and the scale on the
other front post jumps. The tune is the mercury itself, a bright silver cap that throws a bead over the roof on every note.

At the drop it hits the top and spills. Gold runs both ways along the ceiling, and on every kick heavy drops of it
fall down the posts. After eight bars the front becomes the dial, a gold wedge behind a needle that swings to a new
reading on each snare. From the second drop the front is a U-tube as well: two columns joined along the floor, one
shoved down as the other shoots up, spilling over in turn."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. HDSN - Alright", "artist": "", "bpm": 160.0, "seconds": 228}
SWATCHES = {"slate": "#4a30c0", "change": "#10a868", "fair": "#ffb000", "sun": "#ff6a00", "silver": "#eef4ff"}
READINGS = (-1.05, -0.35, 0.95, 0.25, -0.75, 0.65)   # where the needle goes, radians either side of straight up


def setup(cube):
    g = Place(cube)
    front = g.z > 0.72
    mix = np.clip(np.stack((1 - (g.y + 1) * 1.1, 1 - np.abs(g.y) * 1.6, (g.y - 0.05) * 1.8), 1), 0, 1)
    mix /= np.maximum(mix.sum(axis=1, keepdims=True), 1e-3)
    bulb = np.sqrt((g.x + 1) ** 2 + (g.y + 1) ** 2 + 0.35 * (g.z - 1) ** 2)    # 0 in the bulb
    # Along the roof from the top of the glass both ways, 0 to 2, then down whichever post is there
    roof = (np.abs(g.x + 1) + np.abs(g.z - 1)) / 2
    return {"hero": Hero("lead", 330, 1000), "score": Score(), "at": g, "mix": mix.astype(np.float32),
            "bulb": bulb.astype(np.float32), "roof": roof.astype(np.float32), "ceiling": g.y > 0.74,
            "left": front & (g.x < -0.72), "right": front & (g.x > 0.72), "front": front,
            "floor": front & (g.y < -0.74), "scale": (g.y + 1) * 4.5 % 1.0 < 0.45,
            "turn": np.arctan2(g.x, g.y + 0.95).astype(np.float32), "arc": (np.hypot(g.x, g.y) * 6 % 1.0),
            "clock": 0.0, "level": -0.9, "slip": 0.0, "pump": 0.0, "lines": [], "falls": [], "beads": [], "tap": 0.0,
            "needle": -1.0, "to": 0, "tilt": 0.0, "flow": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, y = s.ear, f.dt / s.span, g.y
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["lines"], st["falls"], st["beads"], st["clock"] = [], [], [], 0.0
    storm = s.storm > 0.6
    weather = st["mix"] @ np.stack((c["slate"], c["change"], c["fair"]))
    if s.drop:
        st["lines"], st["falls"], st["to"], st["pump"] = [], [0.0], 0, 1.0
    for name, life, speed in (("lines", 2.6, 0.62), ("falls", 3.2, 1.0), ("beads", 2.6, 1.0)):
        st[name] = [v + beats * speed for v in st[name] if v < life]
    if ear.kick:
        st["pump"] = 1.0
        if not st["lines"] or st["lines"][-1] > 0.35:
            st["lines"].append(0.0)
        if not st["falls"] or st["falls"][-1] > 0.6:
            st["falls"].append(0.0)
    if ear.snap:
        st["slip"], st["tap"] = 1.0, 1.0
        st["to"] += 1
    st["pump"] *= np.exp(-beats / 0.5)
    st["slip"] *= np.exp(-beats / 0.9)
    st["tap"] *= np.exp(-beats / 0.5)
    st["clock"] += beats * (0.4 + 0.6 * s.drive)
    st["flow"] += beats * (0.35 + 0.5 * ear.rumble)

    # --- how high the mercury stands: 32 beats to climb, on top of what's heard
    climb = st["clock"] / 32 % 1.0
    goal = 1.05 if storm else -0.72 + 1.35 * climb + 0.35 * st["pump"] * s.drive - 0.5 * st["slip"] * s.drive
    st["level"] += (goal - st["level"]) * (1 - np.exp(-beats / (0.05 if s.drop else 0.10)))
    level, scene = st["level"], s.scene % 4
    tubes = s.drops >= 2 and s.drops % 2 == 0
    look = ("spill", "dial", "tube", "dial")[scene] if not tubes else ("tube", "spill", "dial", "tube")[scene]
    if s.drops < 2 and look == "tube":
        look = "spill"

    # --- isobars, from the bulb
    if s.drive > 0.15 and not (storm and look == "spill"):
        for v in st["lines"]:
            gap = np.abs(st["bulb"] - 0.30 - 0.85 * v)
            on = gap < 0.12
            rgb[on] = weather[on] * (0.75 * s.drive * alive * min(1.0, 2.6 - v))

    if not storm:
        # --- the scale on the other post, and the weather gathering on the roof
        near = np.abs(y - level) < 0.28 + 0.75 * st["tap"] * s.drive
        marks = st["right"] & st["scale"]
        rgb[marks] = weather[marks] * ((0.07 + 0.85 * near[marks]) * alive)[:, None]
        if s.drive > 0.3:                                   # the bass leans on the ceiling from the glass outwards
            reach = 1.7 * ear.rumble * s.drive
            press = st["ceiling"] & (st["roof"] < reach) & ((st["roof"] * 5 - st["flow"] * 2) % 1.0 < 0.55)
            rgb[press] = c["slate"] * 0.8 * alive
    elif look == "spill":
        # --- over the top: along the ceiling both ways, and off the edge in heavy drops
        run = min(2.4, 0.5 + 3.2 * s.since)
        ripple = (st["roof"] * 3 - st["flow"] * 2) % 1.0
        wet = st["ceiling"] & (st["roof"] < run) & (ripple < 0.40 + 0.35 * ear.rumble + 0.6 * np.exp(-s.since / 1.5))
        rgb[wet] = c["fair"] * (0.75 + 0.25 * st["pump"]) * alive
        for v in st["falls"]:
            head = 1.0 - 0.45 * v - 0.55 * v * v             # it hangs, then goes
            tail = head + 0.32 + 0.22 * v
            drop = g.post & (st["roof"] < run) & (y > head) & (y < tail)
            rgb[drop] = c["fair"] * alive
            lip = drop & (y < head + 0.16)
            rgb[lip] = c["sun"] * alive
            splash = v - 1.0                                  # and lands
            if 0 < splash < 1.2:
                away = 1 - np.minimum(np.abs(g.x), np.abs(g.z))
                ring = (y < -0.74) & (np.abs(away - 0.9 * splash) < 0.15)
                rgb[ring] = c["sun"] * (alive * (1 - splash / 1.2))
    elif look == "dial":
        # --- the needle swings over, a wedge of gold behind it
        want = READINGS[st["to"] % len(READINGS)] * (1.0 if s.drops % 2 else -1.0)
        st["needle"] += (want - st["needle"]) * (1 - np.exp(-beats / 0.22))
        lean = st["needle"] + 0.10 * st["pump"]
        turn = st["turn"]
        wedge = (turn < lean) & (turn > lean - 0.62 - 0.35 * ear.rumble) & (st["arc"] < 0.72)
        rgb[wedge] = c["fair"] * (0.65 + 0.25 * st["pump"]) * alive
        needle = np.abs(turn - lean) < 0.11
        rgb[needle] = c["sun"] * alive
    else:
        # --- the U-tube: each kick shoves the mercury over to the other side
        st["tilt"] += ((0.85 if ear.beats % 2 else -0.85) - st["tilt"]) * (1 - np.exp(-beats / 0.16))
        lean = st["tilt"] * (0.55 + 0.45 * ear.rumble)
        for side, high in ((g.x < -0.72, lean), (g.x > 0.72, -lean)):
            full = side & g.post & (y < high) & ((y * 4 - st["flow"] * 2) % 1.0 < 0.72)
            rgb[full] = weather[full] * (0.9 * alive)
            cap = side & g.post & (np.abs(y - high) < 0.12)
            rgb[cap] = c["silver"] * alive
            if high > 0.5:
                over = side & st["ceiling"] & (np.abs(g.x) > 1.4 - high)
                rgb[over] = c["fair"] * alive
        pipe = (y < -0.74) & (np.abs(g.z) > 0.72) & ((g.x * 3 - 3 * st["tilt"]) % 1.0 < 0.5)
        rgb[pipe] = c["slate"] * alive
    # a tap on the glass rings the scale in the drop too
    if storm and st["tap"] > 0.15:
        ticks = st["right"] & g.post & st["scale"] & (np.abs(y) < 1.1 * st["tap"])
        rgb[ticks] = c["silver"] * (st["tap"] * alive)
    rgb *= s.light

    # --- the mercury, and the bead each note throws over the top
    show = alive * s.hero_light
    if not (storm and look == "tube"):
        glass = st["left"] & (y < level)
        if storm:                                            # under pressure: it comes up in slugs
            glass &= (y * 1.7 - 2.2 * st["flow"]) % 1.0 < 0.66
        rgb[glass] = weather[glass] * (0.95 * show)
        bulb = st["bulb"] < 0.36 + 0.14 * st["pump"]
        rgb[bulb] = c["slate"] * show
        size = 0.09 + 0.24 * h.shine * h.level
        cap = st["left"] & g.post & (np.abs(y - min(level, 0.95)) < size)
        rgb[cap] = c["silver"] * show
    if h.note:
        st["beads"] = st["beads"][-4:] + [0.0]
    for v in st["beads"]:
        if v < 1.2:                                          # over the front of the roof
            on = st["ceiling"] & st["front"] & (np.abs(g.x + 1 - v / 1.2 * 2) < 0.17)
        else:                                                # and down the other front post
            on = st["right"] & (np.abs(y - 1 + (v - 1.2) / 1.4 * 2) < 0.17)
        rgb[on] = c["silver"] * show
