"""The boat in the yard that never gets launched.

A cream hull sits across the front of the frame, its keel on the bottom rail and its bow and stern
curving up the posts, on tarry-brown props under a sagging grey cover. The kick rattles the props,
each snare is a hammer that rings one plank, further along every time, and each phrase one prop is
nudged and put back. The drop knocks them all out. The hull slides down the slipway, throws a sheet of
cold blue up the far posts and is afloat: the whole sea tips one way and then the other with the boat
riding on it. It goes in from the other side each time. Then the music rests, the water drains off,
and it's back on its props under the cover.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "One Of These Days", "artist": "Fred V & Grafix", "bpm": 173.94, "seconds": 358}
SWATCHES = {"cream": "#ffe2ae", "tar": "#a84a12", "cover": "#7d8894", "sea": "#0050d8", "deep": "#04207a",
            "foam": "#b8f4ff", "spark": "#ffb14a"}
PROPS = np.array([-0.90, -0.66, 0.66, 0.90])


def setup(cube):
    at = Place(cube)
    upright = at.post | at.corner
    # A rail is a truss of several strips. They all count as being at the height of the rail.
    tall = np.where(upright, at.y, np.where(np.abs(at.y) > 0.7, np.sign(at.y), at.y)).astype(np.float32)
    f = np.flatnonzero(at.z > 0.7)                        # the crowd's side: the boat and the yard live here
    x, z = at.x.astype(np.float32), at.z.astype(np.float32)
    return {
        "hero": Hero("lead", 420, 1300), "score": Score(), "x": x, "y": tall, "z": z, "upright": upright,
        "front": np.where(at.z > 0.7, 1.0, np.where(at.z > -0.7, 0.55, 0.3)).astype(np.float32),
        "slip": ((tall < -0.72) & ~upright & (np.abs(at.x) > 0.7) & ((at.z * 3.0) % 1.0 < 0.4)).astype(np.float32),
        "tear": (at.lane * 5 + tall * 2.5).astype(np.float32), "swell": 5 * (x + z),
        "f": f, "fx": x[f], "fy": tall[f], "fu": upright[f],
        "m": {"wet": 0.0, "way": 1, "go": 99.0, "hammer": 0, "rang": 0.0, "hit": 0.0, "wave": 0.0,
              "level": -0.3, "nudge": 9.0, "which": 0, "phrase": 0, "cover": 1.0, "spout": [0.0, 0.0], "side": 0,
              "fore": 0.0, "clock": 0.0},
    }


def render(f, rgb):
    st = f.state
    h, m, c = st["hero"], st["m"], f.colour
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(wet=0.0, go=99.0, nudge=9.0, cover=1.0, spout=[0.0, 0.0], fore=0.0)

    def ease(name, to, up, down=None):
        m[name] += (to - m[name]) * (1 - np.exp(-step / (up if to > m[name] else down or up)))

    alive = min(1.0, 3 * f.energy)
    pinch = float(np.clip((12 - s.togo) / 9, 0, 1))
    afloat = s.storm > 0.6 or s.since < 8
    if s.drop:
        m["go"], m["way"], m["wave"] = 0.0, -m["way"], 0.0
        m["wet"] = max(m["wet"], 0.5)
    m["go"] = min(99.0, m["go"] + step)
    tide = 0.38 * (s.drops > 0) * (s.drive > 0.6) * (1 - pinch)   # once it's been out, the sea comes back for it
    ease("wet", 1.0 if afloat else tide, 0.35, 2.5)
    wet, way, go = m["wet"], m["way"], m["go"]
    scene = s.scene % 4
    m["clock"] += step
    m["wave"] += step / 8                                # one rock of the sea in two bars
    m["hit"] = 1.0 if ear.beat and s.drive > 0.3 else m["hit"] * np.exp(-step / 0.4)
    m["rang"] = 1.0 if ear.snap and m["rang"] < 0.4 else m["rang"] * np.exp(-step / 0.6)
    if ear.snap and m["rang"] == 1.0:
        m["hammer"] = (m["hammer"] + 1) % 9
        m["side"] ^= 1
        m["spout"][m["side"]] = wet
    m["spout"] = [v * np.exp(-step / 1.1) for v in m["spout"]]
    if ear.beats // 32 != m["phrase"]:
        m["phrase"], m["nudge"], m["which"] = ear.beats // 32, 0.0, (m["which"] + 1) % 4
    m["nudge"] += step
    ease("cover", 0.0 if afloat else 1.0, 6.0, 0.3)
    ease("fore", 1.0 if afloat and scene == 3 else 0.0, 1.5)
    ease("level", (-0.32 + 0.42 * (scene == 2) + 0.10 * ear.rumble) if afloat else -0.62 if tide else -1.25, 1.5, 3.0)

    # --- where the boat and the sea are -----------------------------------------------------------
    rock = np.sin(2 * np.pi * m["wave"] + 0.9) * 0.36 * way
    down = float(np.exp(-go / 1.3)) if go < 12 else 0.0   # still on the slipway
    slope = rock * (1 - down) + 0.75 * -way * down
    slide = way * (0.55 * np.sin(np.pi * min(1.0, go / 3.0)) if go < 3 else 0.0)
    x, y, z = st["x"], st["y"], st["z"]
    sea = m["level"] + slope * (x * (1 - m["fore"]) + z * m["fore"])
    sea = sea + 0.07 * np.sin(st["swell"] - 2 * np.pi * m["clock"] / 2) * wet
    light = np.zeros((f.cube.n, 3), np.float32)
    front, upright = st["front"], st["upright"]
    fx, fy, fu = st["fx"], st["fy"], st["fu"]            # the same, for the front only
    show = np.zeros((len(fx), 3), np.float32)

    def add(mask, colour, gain=1.0):
        light[:] += (mask * np.float32(gain)).astype(np.float32)[:, None] * colour

    def draw(mask, colour, gain=1.0):
        show[:] += (mask * np.float32(gain)).astype(np.float32)[:, None] * colour

    # --- the yard: cover, props and slip ---------------------------------------------------------------
    yard = (1 - wet) * alive
    if yard > 0.01:
        sag = 0.70 + 0.08 * np.sin(0.25 * m["clock"]) + 0.05 * m["hit"] * s.drive
        folds = np.where((fx * 3.0 + 0.12 * np.sin(0.4 * m["clock"])) % 1.0 < 0.62, 1.0, 0.12)
        cloth = (fy > sag + 0.12 * fx * fx - 0.1) * folds
        draw(cloth, c["cover"], m["cover"] * yard * (0.45 + 0.25 * ear.voice) * (1 - 0.85 * pinch))
        push = 0.13 * np.sin(np.pi * min(1.0, m["nudge"] / 4.0))
        for i, spot in enumerate(PROPS):
            moved = i == m["which"] and push > 0.01
            draw((np.abs(fx - spot - (push if moved else 0.0)) < 0.075) & (fy < -0.72), c["spark"] if moved else c["tar"],
                 yard * (0.55 + 0.45 * m["hit"] * s.drive) * (1 - 0.6 * pinch))
        add(st["slip"], c["tar"], yard * (0.35 + 0.4 * m["hit"] * s.drive) * (1 - pinch))
    if go < 2.5:                                          # the props, knocked out
        draw((np.abs(np.abs(fx) - 0.45 - 0.5 * go) < 0.10) & (fy < -0.72), c["spark"], 1 - go / 2.5)
        draw(fu & (np.abs(fy + 0.9 - 0.8 * go) < 0.10), c["spark"], 1 - go / 2.5)

    # --- the sea -----------------------------------------------------------------------------------------
    depth = sea - y
    if wet > 0.01:
        water = np.clip(depth * 22, 0, 1) * wet
        bands = np.where((depth * 3.2 - m["clock"] * 0.25 + 0.25 * x) % 1.0 < 0.62, 1.0, 0.22)
        top = np.clip(1 - depth / 0.55, 0, 1)[:, None]
        add_tone = c["deep"] * 1.6 + (c["sea"] - c["deep"] * 1.6) * top
        light += (add_tone * (water * bands * front * (0.85 + 0.40 * m["hit"]))[:, None]).astype(np.float32)
        crest = np.clip(1.4 - np.abs(depth - 0.05) * 13, 0, 1)
        add(crest * front * wet, c["foam"], 0.55 + 0.35 * m["hit"])
        # each snare throws a spout up one of the front posts, and its partner behind
        for k, power in enumerate(m["spout"]):
            if power > 0.03:
                post = upright & ((x > 0) == bool(k))
                high = -0.3 + 1.35 * power
                add(post * (y < high) * (y > high - 0.55) * front, c["foam"], 0.75 * power)
        if scene == 1:                                    # a big sea: rollers over the top as well
            roller = ((x * 0.5 * way - m["clock"] / 4) % 1.0) < 0.30
            add(roller * (y > 0.72) * front, c["sea"], 0.9 * wet)
    if go < 6:                                            # the sheet thrown up the far posts
        high = -1 + 2.6 * np.sin(np.pi * min(1.0, (go + 0.8) / 6.0))
        far = np.clip((x * way - 0.55) * 8, 0, 1)
        sheet = far * (y < high)
        tear = np.where((st["tear"] - go) % 1.0 < 0.72, 1.0, 0.25)
        add(sheet * tear * front, c["sea"], 1.0 - go / 6)
        add(far * (np.abs(y - high) < 0.16) * front, c["foam"], 1.0 - go / 6)

    # --- the hull ------------------------------------------------------------------------------------------
    lift = (m["level"] + 0.62) * wet + 0.09 * m["hit"] * s.drive * (1 - wet)
    a = np.arctan(slope) * wet + (0.17 if m["side"] else -0.17) * m["rang"] * s.drive * (1 - wet)   # rattled on its props
    px, py = fx - np.float32(slide), fy - np.float32(lift)
    ca, sa = np.float32(np.cos(a)), np.float32(np.sin(a))
    hx, hy = px * ca + py * sa, py * ca - px * sa
    under = hy + 1.16 - 0.66 * hx * hx                    # above the keel
    over = -0.14 + 0.36 * hx * hx + 0.14 * hx * (way if wet > 0.3 else 1) - hy   # below the gunwale
    hull = np.clip(under * 25, 0, 1) * np.clip(over * 25, 0, 1)
    line = np.clip(1.5 - np.minimum(np.abs(under), np.abs(over)) * 12, 0, 1)
    strake = np.where((over * 4.0) % 1.0 < 0.62, 1.0, 0.12)
    plank = np.abs((hx + 1.0) * 4.5 - m["hammer"]) < 1.4
    body = 0.36 + 0.36 * h.level + 0.22 * m["hit"] * s.drive + 0.22 * wet
    dim = (1 - 0.55 * pinch) * max(alive, 0.12) * s.hero_light
    show = ((light[st["f"]] + show) * (1 - 0.95 * hull)[:, None] * s.light).astype(np.float32)
    light *= s.light
    solid = np.maximum(hull * strake * body, line * np.clip(hull + 0.3, 0, 1) * (0.62 + 0.38 * h.shine))
    show += (solid * dim).astype(np.float32)[:, None] * c["cream"]
    show += (hull * plank * m["rang"] * (0.4 + 0.8 * s.drive) * dim).astype(np.float32)[:, None] * c["spark"]
    light[st["f"]] = show
    rgb += light
