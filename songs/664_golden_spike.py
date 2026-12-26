"""A railway laid from both coasts at once. Sleepers thud down one by one, sea green up the left front post and
desert orange up the right, then in along the top rail towards each other, with surf breaking on the left of
the floor and sand blowing on the right. When the two halves meet, a gold spike goes in at the top centre and a
headlamp crosses. The drop is that moment: the lamp tears straight across and leaves both countries lit behind
it, then a train of green and orange carriages runs coast to coast, up one post, over the top and down the
other, pushed along by the bass, while every snare hammers the spike and throws gold out along the rail. After
the second drop two trains leave at once and pass each other in the middle. In a breakdown it's only the
telegraph: single gold blips running along the wire."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 KOAN Sound - Coast to Coast", "artist": "", "bpm": 140.0, "seconds": 263}
SWATCHES = {"sea": "#00c98d", "desert": "#ff5a14", "gold": "#ffc21a", "lamp": "#fff3d6"}
SLEEPERS = 12       # on each side, from the floor to the middle of the top rail
CAR = 0.34          # one carriage and its gap, where a post is 1 long


def setup(cube):
    at = Place(cube)
    x, up, z = (v.astype(np.float32) for v in (at.x, at.up, at.z))
    front, back = z > 0.75, z < -0.75
    left = x < 0
    top = (up > 0.88) & (np.abs(x) < 0.78)
    line = (front | back) & (at.post | top | (at.corner & (up > 0.2)))
    u = np.where(top, 1 + (1 - np.abs(x)) / 2, np.minimum(up, 1.0))   # 0 on the floor, 1.5 where they meet
    v = np.where(left, u, 3 - u)                                      # the whole way, coast to coast, 0 to 3
    place = np.clip(u / 1.5 * SLEEPERS, 0, SLEEPERS - 0.01)
    wood = line & (np.abs(place % 1 - 0.5) < 0.30)
    side = np.abs(z) <= 0.75
    return {"hero": Hero("bass", 45, 260), "wire": Hero("lead", 300, 1300), "score": Score(),
            "x": x, "up": up, "v": v.astype(np.float32), "left": left.astype(np.float32),
            "near": np.where(front, 1.0, 0.45).astype(np.float32), "front": front.astype(np.float32),
            "back": back, "line": line.astype(np.float32),
            "sleeper": place.astype(int) + SLEEPERS * ~left, "wood": wood.astype(np.float32),
            "odd": (place.astype(int) % 2).astype(int), "u": u.astype(np.float32),
            "floor": ((up < 0.42) & (front | side & (up < 0.1))).astype(np.float32),
            "wire_at": (front & top).astype(np.float32), "grain": at.grain.astype(np.float32),
            "laid": np.full(2 * SLEEPERS, 99.0), "count": 0, "lamp": 9.0, "way": 1, "tear": 99.0, "spike": 9.0,
            "train": 0.0, "blips": [], "tide": 0.0, "roll": 0.0, "step": 0, "thud": 0.0}


def carriages(v, head, cars):
    """One train with its nose at head: the body, which carriage each light is in, and the beam ahead."""
    behind = head - v
    n = behind / CAR
    body = (behind > 0) & (n < cars) & (n % 1 < 0.80)
    beam = np.clip(1 + behind / 0.42, 0, 1) * (behind <= 0)
    nose = (behind > 0) & (behind < 0.13)
    return body, (n.astype(int) % 2).astype(np.float32), beam * beam + nose


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    wire = st["wire"].hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        st["laid"][:] = 99.0
        st.update(count=0, lamp=9.0, tear=99.0, spike=9.0, blips=[], train=0.0)
    alive = min(1.0, 3 * f.energy)
    busy = s.drive * alive
    # Trains run once the line is open, and short ones try it out late in a long first build
    is_open = s.drops > 0 or s.storm > 0.5
    full = busy * (1.0 if is_open else 0.7 * (s.opened >= 128)) if s.drive > 0.4 else 0.0
    waiting = s.togo < 4 and s.since > 8
    hold = 0.3 + 0.7 * s.togo / 4 if waiting else 1.0
    x, up, v, left, near = st["x"], st["up"], st["v"], st["left"], st["near"]
    sea, desert, gold, lamp = (np.zeros_like(x) for _ in range(4))

    # --- laying the line: left, right, left, right ---
    st["laid"] += beats
    st["lamp"] += beats
    st["spike"] += beats
    st["tear"] += beats
    if s.drop:
        st.update(tear=0.0, spike=0.0, train=0.0, count=0, step=0)
        st["laid"][:] = 0.5
    lay = 0
    if ear.beat and full < 0.3:
        lay = 2 if busy > 0.4 else 1
    for _ in range(lay):
        n = st["count"] % (2 * SLEEPERS + (8 if busy > 0.4 else 4))
        st["count"] += 1
        if n < 2 * SLEEPERS:
            st["laid"][n // 2 + SLEEPERS * (n % 2)] = 0.0
        if n == 2 * SLEEPERS and not waiting:          # they meet
            st["spike"] = st["lamp"] = 0.0
            st["way"] = -st["way"]
    if ear.kick:
        st["step"] += 1
        st["thud"] = 1.0
    st["thud"] *= np.exp(-dt / (0.45 * s.span))
    ages = st["laid"]
    fresh = np.exp(-ages / 0.35).astype(np.float32)[st["sleeper"]]
    old = (np.exp(-ages / 30) * (ages < 60)).astype(np.float32)[st["sleeper"]]
    wood = st["wood"] * near
    shown = wood * old * (1 - 0.75 * full) * alive * hold
    lamp += wood * fresh * (0.9 * alive * (1 - full))
    sea += shown * left * 0.55
    desert += shown * (1 - left) * 0.65
    if full > 0.05:                                    # with the line open, each kick jolts every other sleeper
        jolt = wood * (st["odd"] == st["step"] % 2) * (0.75 * st["thud"] * full * hold)
        sea += jolt * left
        desert += jolt * (1 - left)

    # --- surf on the left of the floor, sand on the right, as high as the bass ---
    st["tide"] += (h.level - st["tide"]) * (1 - np.exp(-dt / (0.04 if h.level > st["tide"] else 0.18)))
    st["roll"] += beats * (0.15 + 0.35 * st["tide"])
    high = 0.03 + (0.14 + 0.20 * busy) * st["tide"]
    turn = st["roll"] * 2 * np.pi
    swell = high * (1 + 0.45 * np.sin(5 * x - turn)) - up
    water = np.clip(swell * 30, 0, 1) * st["floor"] * (0.35 + 0.60 * busy) * alive * hold
    dune = water * ((4 * x - 2 * st["roll"]) % 1.0 < 0.62)       # the sand has hard ridges
    sea += water * left * (0.55 + 0.45 * np.clip(1 - swell * 12, 0, 1))
    desert += dune * (1 - left)

    # --- a lone lamp crosses when the halves meet, before there are any trains ---
    if st["lamp"] < 5:
        head = 3.4 * st["lamp"] / 3.5 - 0.2
        body, odd, beam = carriages(v if st["way"] > 0 else 3 - v, head, 1)
        lamp += (beam + body) * st["line"] * near * (alive * hold)

    # --- the trains ---
    if full > 0.05:
        st["train"] += beats * (0.50 + 0.65 * h.level)           # the bass is the steam
        both = s.drops >= 2 or s.scene % 4 == 3
        turned = s.scene % 2 == 1
        cars = 5 + s.scene % 3 if is_open else 3
        length = 3 + cars * CAR
        heads = [(st["train"] % length, turned)]
        if both:
            heads.append((st["train"] % length, not turned))
        for i, (head, flip) in enumerate(heads):
            way = 3 - v if flip else v
            way = np.where(st["back"], (way + 1.5) % 3, way)     # another section of the line at the back
            body, odd, beam = carriages(way, head, cars)
            on = body * st["line"] * near * (full * hold * (0.85 + 0.30 * st["thud"]))
            first = odd if not flip else 1 - odd
            sea += on * first
            desert += on * (1 - first)
            lamp += beam * st["line"] * near * (1.1 * full * hold)

    # --- the spike ---
    if ear.snap and busy > 0.4 and st["spike"] > 0.8 and not waiting:
        st["spike"] = 0.0
    if st["spike"] < 4:
        reach = 0.16 + 1.0 * (1 - np.exp(-st["spike"] / 0.25)) * (0.6 + 0.4 * full)
        ring = np.clip(2 - np.abs(np.abs(x) - reach) * 11, 0, 1) + 1.0 * (np.abs(x) < 0.17)
        beside = ((up > 0.86) + (up < 0.12) * full) * st["front"]
        gold += ring * beside * (np.exp(-st["spike"] / 0.55) * alive * (0.6 + 0.6 * busy) * hold)

    # --- the telegraph: a note is a blip along the wire ---
    if wire.note and full < 0.3 and alive > 0.1:
        st["blips"] = st["blips"][-3:] + [[0.0, 1 if len(st["blips"]) % 2 else -1]]
    for one in st["blips"]:
        one[0] += beats
        spot = one[1] * (1.1 - one[0] * 0.9)
        gold += np.clip(2 - np.abs(x - spot) * 16, 0, 1) * st["wire_at"] * (alive * (1 - full))
    st["blips"] = [b for b in st["blips"] if b[0] < 2.5]

    # --- the drop: the headlamp tears straight across ---
    if st["tear"] < 14:
        edge = -1.2 + 2.6 * st["tear"] / 1.2
        passed = np.clip((edge - x) * 12, 0, 1)
        land = passed * near * (0.75 * np.exp(-st["tear"] / 4.5))
        rib = 0.30 + 0.70 * st["wood"]
        fade = min(1.0, st["tear"] / 1.2)
        for layer in (gold, lamp):
            layer *= (0.2 + 0.8 * fade)
        sea += land * left * rib
        desert += land * (1 - left) * rib
        if st["tear"] < 1.6:
            lamp += np.clip(1.6 - np.abs(x - edge) * 5, 0, 1) * 1.2
    layers = np.stack((sea, desert, gold, lamp), 1)
    rgb += layers @ np.stack((c["sea"], c["desert"], c["gold"], c["lamp"])) * s.light

    # The spike hangs over the gap while everything waits
    if waiting or s.hero_light < 0.98 and s.since > 8:
        rgb += c["gold"] * ((np.abs(x) < 0.12) * st["wire_at"] * (0.7 * alive))[:, None]
