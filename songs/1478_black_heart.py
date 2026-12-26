"""A town with a coal seam burning under it. Round the top a neat row of lamp-white street lights
stays polite. Along the bottom the seam is black, but for a dull red vein that crawls from corner
to corner and surges on every growl of the bass, and thin sulphur wisps slip up the posts.

Just before the drop the street lights go out one after another. Then a front corner caves in. The
hole itself is black with a white-hot rim, and the fire stares out of it along the edges, reaching
as far as the bass pushes it, with a shock on every kick. The lamps slide down the streets towards
it and jolt closer on each snare. Every eight bars the ground goes somewhere else: the other
corner, then both at once, then the whole front street.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Black Heart", "artist": "Frankee", "bpm": 174.0, "seconds": 294}
SWATCHES = {"lamp": "#eef1ff", "vein": "#b80a08", "fire": "#ff3a08", "rim": "#ffd48a", "sulphur": "#c8e01e"}
RIGHT, LEFT, BOTH, STREET = range(4)


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T.astype(np.float32)
    right = (1 - x) + y + (1 - z)  # edges to walk from the hole, 0 to 3
    left = x + y + (1 - z)
    street = 1.15 * y + (1 - z) + 0.25 * np.abs(2 * x - 1)
    ring = np.where(g.edge == 1, x, np.where(g.edge == 9, 2 - z, np.where(g.edge == 8, 3 - x, 3 + z)))
    crack = np.sin(23 * x + 5 * z) + np.sin(19 * y - 7 * x) + np.sin(29 * z + 11 * y) + 2.2 * (g.lane - 0.5)
    street_lamp = (np.where(np.abs(g.x) < np.abs(g.z), x, z) * 6) % 1
    return {
        "hero": Hero("bass"), "score": Score(),
        "up": y, "z": z, "x": x, "post": g.post, "low": (y < 0.12), "high": (y > 0.88) & ~g.post,
        "walk": [right, left, np.minimum(right, left), street],
        "ring": (ring % 4).astype(np.float32), "crack": crack.astype(np.float32), "lane": g.lane.astype(np.float32),
        "lamp": np.abs(street_lamp - 0.5) < 0.17, "order": ((ring * 6).astype(int) * 7 % 24 / 24).astype(np.float32),
        "crawl": 0.35, "surge": 0.0, "wisp": 0.0, "slide": 0.0, "jolt": 0.0, "reach": 0.0, "roar": 0.0,
        "shocks": [], "hole": 0.0, "where": RIGHT,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["shocks"].clear()
        st.update(roar=0.0, reach=0.0, hole=0.0)

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    up, post = st["up"], st["post"]
    fallen = s.drops > 0
    if s.drop:
        st["hole"], st["roar"] = 0.0, 1.0
        st["shocks"] = [0.0]
    # Once the ground has gone the fire roars whenever the drums do, chorus or not
    ease("roar", max(s.storm, 0.8 * (s.drive > 0.6)) if fallen else 0.0, 0.5, 3.0)
    roar, town = st["roar"], 1 - st["roar"]
    if fallen:
        st["where"] = (s.scene + s.drops - 1) % 4 if s.drops % 2 else (LEFT, RIGHT, STREET, BOTH)[s.scene % 4]
    closing = np.clip(s.togo / 8, 0, 1)  # everything draws in before a drop

    # --- the seam and its vein ------------------------------------------------------------
    st["surge"] = 1.0 if h.note else st["surge"] * np.exp(-beats / 0.6)
    st["crawl"] = (st["crawl"] + way * beats * (0.05 + 0.22 * st["surge"] + 0.06 * ear.rumble)) % 4
    if town > 0.03:
        behind = (st["crawl"] - st["ring"]) % 2  # two heads, on opposite sides
        long_ = 0.75 + 0.55 * h.level
        vein = st["low"] & (behind < long_) & (st["crack"] < 1.5)
        head = st["low"] & (behind < 0.13)
        burn = (0.40 + 0.60 * h.level) * (1 - 0.55 * behind / long_)
        rgb += c["vein"] * (vein * burn * town * 1.2)[:, None]
        rgb[head] = c["fire"] * (0.6 + 0.4 * st["surge"]) * town
        seam = st["low"] & (np.abs(st["crack"]) < 0.35)  # the rest only smoulders
        rgb += c["vein"] * (seam * town * (0.35 + 0.3 * ear.rumble))[:, None]
        # The heat climbs the feet of the posts on the kick
        feet = post & (up < 0.10 + 0.38 * ear.thump * s.drive)
        rgb += c["vein"] * (feet * 0.75 * town)[:, None]

    # --- sulphur ------------------------------------------------------------------------------
    st["wisp"] += way * beats * (0.16 + 0.10 * ear.air)
    p = (st["wisp"] * (0.8 + 0.4 * st["lane"]) + st["lane"] - up * 0.8) % 1
    wisp = post & (p < 0.17) & (up > 0.12)
    rgb += c["sulphur"] * (wisp * (1 - p / 0.24) * (0.45 + 0.4 * ear.air) * (town + 0.25 * roar))[:, None]

    # --- the streets ---------------------------------------------------------------------------
    polite = st["high"] & st["lamp"] & (st["order"] < closing + 0.001)
    rgb += c["lamp"] * (polite * (0.55 + 0.4 * ear.crack * s.drive) * town)[:, None]

    # --- the hole ----------------------------------------------------------------------------------
    if roar > 0.03:
        walk = st["walk"][st["where"]]
        st["hole"] += beats
        ease("reach", (0.50 + 0.75 * h.level**2 + 0.30 * ear.thump) * (0.35 + 0.65 * closing), 0.12, 0.45)
        reach = st["reach"] * min(1.0, 0.35 + st["hole"] / 1.2)
        pit = 0.13 + 0.05 * min(3, s.scene) + 0.05 * ear.thump
        out = walk / max(reach, 0.05)
        fire = (out < 1) & (st["crack"] < 1.9 - 1.3 * out)
        hot = np.clip(1.1 - out, 0, 1) * (0.5 + 0.5 * h.pitch)
        rgb += (c["vein"] + (c["fire"] - c["vein"]) * hot[:, None]) * (fire * (0.55 + 0.45 * h.level) * roar)[:, None]
        # Lamps slide in from the rest of the town, and jolt on the snare
        if ear.snap:
            st["jolt"] += 0.30
        step = st["jolt"] * (1 - np.exp(-beats / 0.12))
        st["jolt"] -= step
        st["slide"] = (st["slide"] + step + way * beats * 0.06) % 0.30
        lamps = ((walk + st["slide"]) % 0.30 < 0.08) & (out > 1) & (up > 0.12)
        rgb += c["lamp"] * (lamps * (0.40 + 0.6 * ear.crack) * roar)[:, None]
        # A shock on every kick
        if ear.kick and not s.drop:
            st["shocks"] = st["shocks"][-2:] + [0.0]
        for i, age in enumerate(st["shocks"]):
            st["shocks"][i] = age = age + beats
            if age < 1.5:
                wave = np.abs(walk - 0.1 - 2.1 * age) < 0.17
                rgb[wave] = rgb[wave] * 0.2 + c["fire"] * (roar * (1.05 - 0.55 * age))
        rgb[walk < pit] = 0
        rim = np.abs(walk - pit - 0.05) < 0.055
        rgb[rim] = c["rim"] * roar * (0.75 + 0.25 * ear.thump)

    rgb *= (s.light + (s.hero_light - s.light) * 0.5 * st["low"])[:, None] * alive
