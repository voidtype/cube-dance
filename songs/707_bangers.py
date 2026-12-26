"""Bangers in a pan. Fat brown sausages lie along the bottom edges over a low blue gas flame.

The bass is the hero: each note rolls every sausage over a step together, so the shine and the
char marks creep round the skin, and they swell with the build until they strain at the corners.
The drop splits them lengthways in a blazing yellow-white seam and spits fat dots up the posts to
the roof, where they splat and drip. Later the cook tosses the lot: the sausages fly from the pan
to the roof, turn over and land with a sizzle. In the breakdown there's one sausage, the pilot
flame and two threads of smoke.
"""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Is It A Banger? (Original Mix)", "artist": "Odd Mob", "bpm": 128.0, "seconds": 223}
SWATCHES = {"skin": "#a83408", "shine": "#ff9a4a", "seam": "#ffe45c", "fat": "#ffc21a", "gas": "#1238ff",
            "smoke": "#7a7f96"}
PADS = {"split": Pad("fire", "seam"), "toss": Pad("fire", "shine")}
SPITS = 14


def setup(cube):
    xyz = np.asarray(cube.xyz)
    x, y, z = xyz.T
    # which side of the square a light belongs to, seen from above: 0 front, 1 right, 2 back, 3 left
    side = np.where(np.abs(z) > np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    along = np.where(side % 2 == 0, x, z)
    out = np.where(side % 2 == 0, np.abs(z), np.abs(x)) - 1.15
    rng = cube.rng
    around = np.arctan2(z, x) / TAU % 1.0
    post = np.minimum(np.abs(x), np.abs(z)) > 0.95
    which = (x > 0) * 2 + (z > 0)
    lane = np.zeros(cube.n)
    for part in cube.runs:
        lane[part] = rng.random()
    return {
        "hero": Hero("bass", 45, 220), "score": Score(), "rng": rng,
        "y": y.astype(np.float32), "side": side.astype(np.int8), "along": along.astype(np.float32), "out": out.astype(np.float32),
        "which": which, "floor": y < -0.95, "lane": lane, "around": around,
        "all": np.arange(cube.n), "pan": np.flatnonzero(y < -0.55), "top": np.flatnonzero(y > 0.95),
        "smoky": np.flatnonzero(post & np.isin(which, (1, 2))),
        "posts": [np.flatnonzero(post & (which == k)) for k in range(4)],
        "roll": 0.0, "goal": 0.0, "swell": 0.0, "split": 9.0, "height": np.zeros(4), "air": np.full(4, 9.0),
        "seam": 0.0, "flame": 0.0, "clock": 0.0, "smoke": 0.0, "toss": 0, "sizzle": np.zeros(4),
        "spit": np.zeros((SPITS, 5)), "next": 0, "splat": [], "beat": 0,
    }


def spit(st, count, power):
    """Fat jumps off the pan and up the posts. Each dot is post, height, speed, size, lane."""
    rng = st["rng"]
    for _ in range(count):
        st["spit"][st["next"] % SPITS] = (st["next"] % 4, -0.95, power * rng.uniform(0.8, 1.15), rng.uniform(0.08, 0.15), rng.random())
        st["next"] += 1


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["spit"][:] = 0
        st["splat"], st["split"] = [], 9.0
        st["air"][:] = 9.0
        st["sizzle"][:] = 0
    st["clock"] = (st["clock"] + beats) % 4096
    storm = s.storm > 0.5
    second = s.drops > 0 and s.drops % 2 == 0

    # --- what the bass does: everybody rolls over a step ---
    if h.note:
        st["goal"] += 1 / 6
        st["seam"] = 1.0
        if storm:
            spit(st, 2, 3.9)
    st["roll"] += (st["goal"] - st["roll"]) * (1 - np.exp(-beats / 0.12))
    st["seam"] *= np.exp(-beats / 0.45)
    if s.drop or f.pad["split"].pressed:
        st["split"] = 0.0
        spit(st, 12, 4.0)
    st["split"] += beats
    build = 1.0 if storm else 0.35 + 0.35 * s.drive + 0.3 * s.ear.lift
    st["swell"] += (build - st["swell"]) * (1 - np.exp(-beats / 3))

    # --- the toss: in the second scene of a drop, one after the other in the second drop ---
    if s.ear.beat:
        st["beat"] += 1
        if storm and st["split"] > 8 and (s.scene % 2 == 1 or second) and st["beat"] % 4 == 0:
            st["toss"] += 1
            if second:
                st["air"][st["toss"] % 4] = st["air"][(st["toss"] + 2) % 4] = 0.0
            else:
                st["air"][:] = 0.0
    if f.pad["toss"].pressed:
        st["air"][:] = 0.0
    was = st["air"].copy()
    st["air"] += beats
    landed = (was < 3) & (st["air"] >= 3)
    st["sizzle"] = np.where(landed, 1.0, st["sizzle"] * np.exp(-beats / 0.5))
    fly = np.clip(st["air"] / 3, 0, 1)
    height = -1.15 + 2.3 * np.clip(1.12 * 4 * fly * (1 - fly), 0, 1)
    spun = st["roll"] + fly * 2  # twice over in the air

    # --- the sausages ---
    alone = np.ones(4)
    if s.drive < 0.4 and not storm:
        alone[:] = 0.0
        alone[int(st["goal"] * 6) // 8 % 4] = 1.0
    long = 0.55 + 0.42 * st["swell"] + 0.05 * s.ear.rumble * s.drive
    thick = 0.19 + 0.09 * st["swell"]
    # everything happens in the pan unless they're flying
    on = st["all"] if st["air"].min() < 3 else st["pan"]
    y, side, along, out = st["y"][on], st["side"][on], st["along"][on], st["out"][on]
    pan = np.zeros((len(on), 3), np.float32)
    dy = y - height[side].astype(np.float32)
    end = np.maximum(np.abs(along) - (long - 0.2), 0)
    skin = np.sqrt(end * end * 0.8 + dy * dy + out * out) - thick - 0.05
    body = np.clip(0.5 - skin / 0.04, 0, 1) * alone.astype(np.float32)[side]
    angle = (np.arctan2(dy, out) / TAU - spun.astype(np.float32)[side]) % 1.0
    shine = np.clip(2.2 - np.abs(angle - 0.5) * 14, 0, 1)
    char = (np.abs((along * 2.2 + angle * 1.1) % 1.0 - 0.5) < 0.13) & (angle < 0.42)
    cooked = body * (1 - 0.85 * char)
    pan += (cooked * (0.34 + 0.16 * st["swell"]))[:, None] * c["skin"]
    pan += (cooked * shine * (0.25 + 0.55 * st["seam"] + 0.1 * s.ear.rumble))[:, None] * c["shine"]

    # --- the pan: gas tongues under it, a sizzle where one lands ---
    st["flame"] += (0.35 + 0.4 * s.ear.lift + 0.25 * s.ear.thump - st["flame"]) * (1 - np.exp(-beats / 0.2))
    if not storm:
        around = st["around"][on]
        tongues = 0.5 + 0.5 * np.sin(around * TAU * 12 + 1.6 * np.sin(st["clock"] * TAU / 4 + around * TAU * 3))
        gas = np.clip((-1.33 + 0.55 * st["flame"] * tongues - y) / 0.05 + 0.5, 0, 1) * (1 - 0.9 * body)
        pan += (gas * 0.85)[:, None] * c["gas"]
    if st["sizzle"].max() > 0.03:
        hiss = st["sizzle"].astype(np.float32)[side]
        ring = np.clip(1.5 - np.abs(np.abs(along) - 1.3 * (1 - hiss)) / 0.10, 0, 1)
        pan += (ring * st["floor"][on] * hiss)[:, None] * c["fat"]

    # --- smoke up two posts when it's quiet ---
    st["smoke"] += ((s.drive < 0.4 and not storm) - st["smoke"]) * (1 - np.exp(-beats / 4))
    if st["smoke"] > 0.03:
        up = st["y"][st["smoky"]]
        wave = np.sin(up * 4 - st["clock"] * TAU / 8 + 2.1 * st["which"][st["smoky"]]) * 0.5 + 0.5
        thread = np.clip(1.3 - np.abs(st["lane"][st["smoky"]] - wave) * 5, 0, 1)
        rgb[st["smoky"]] += (thread * 0.4 * st["smoke"] * np.clip(1.1 - 0.4 * up, 0, 1))[:, None] * c["smoke"]
    rgb *= s.light
    pan *= s.light

    # --- the split: a seam bursts open from the middle to the ends ---
    if storm:
        open_ = np.clip(st["split"] / 0.4, 0, 1)
        wide = 0.06 + 0.20 * np.exp(-st["split"] / 3) + 0.08 * st["seam"]
        gape = np.clip((wide - np.abs(angle - 0.5)) / 0.03, 0, 1) * (np.abs(along) < 1.2 * open_)
        power = (0.35 + 0.65 * max(st["seam"], np.exp(-st["split"] / 2))) * s.hero_light
        pan *= (1 - 0.8 * gape * body)[:, None]
        pan += (gape * body * power)[:, None] * (c["seam"] + 0.35 * st["seam"])
    rgb[on] += pan

    # --- fat dots: up the posts, splat on the roof, drip ---
    drops = st["spit"]
    live = np.flatnonzero(drops[:, 3] > 0)
    for i in live:
        d = drops[i]
        d[1] += d[2] * beats * 0.55
        d[2] -= 1.9 * beats
        if d[1] > 1.12 and d[2] > 0:
            st["splat"] = st["splat"][-7:] + [[0.0, int(d[0]), d[4]]]
            d[3] = 0.0
            continue
        if d[1] < -1.2 and d[2] < 0:
            d[3] = 0.0
            continue
        near = st["posts"][int(d[0])]
        blob = np.clip((d[3] - np.abs(st["y"][near] - d[1])) / 0.03 + 0.5, 0, 1)
        rgb[near] += (blob * s.hero_light)[:, None] * c["fat"]
    top = st["top"]
    side, along = st["side"][top], st["along"][top]
    for one in st["splat"]:
        one[0] += beats
        fade = np.exp(-one[0] / 0.6) * s.hero_light
        if fade > 0.03:
            px, pz = (1.15 if one[1] & 2 else -1.15), (1.15 if one[1] & 1 else -1.15)
            # it runs out along the two roof edges from that corner
            gone = np.where(side % 2 == 0, np.abs(along - px) + 9 * ((side == 0) != (pz > 0)),
                            np.abs(along - pz) + 9 * ((side == 1) != (px > 0)))
            reach = 0.25 + 0.9 * (1 - np.exp(-one[0] / 0.5))
            blob = np.clip(1.5 - np.abs(gone - reach) / 0.09, 0, 1)
            rgb[top] += (blob * fade)[:, None] * c["fat"]
