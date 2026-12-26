"""The little red glass bulb that holds back a sprinkler. It sits in a brass claw in the middle of the
front roof edge, a bubble shivering inside it, while orange heat creeps outward along the roof and
licks down the posts, further on every kick. The singers make the bulb blaze and light the corners
red; a clank of brass runs down the pipes on the claps.

Before the drop the heat holds its breath and only the bulb is left. The drop pops it: red splinters
fly along the frame, and one after another the roof corners open into spinning skirts of ice-white
water that wind down the posts and squash the fire into the middle of the floor. Between drops fire
and water fight, a post each, and swap. After the second drop the floor floods as well.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Red Alert (Jaxx Club Mix)", "artist": "Basement Jaxx", "bpm": 126.85, "seconds": 383}
SWATCHES = {"ruby": "#ff0a24", "brass": "#ffb84a", "heat": "#ff4a00", "coal": "#8a1200", "ice": "#dcf3ff",
            "deep": "#1a78ff"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    flat = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    post, wide, deep, roof = flat == 1, flat == 0, flat == 2, y > 0
    front = z > 0
    down, in_ = (1 - y) / 2, (1 - np.abs(x)) / 2
    # how far heat has to creep from the bulb, in edges
    creep = np.select([wide & roof & front, post & front, deep & roof, wide & front, post],
                      [np.abs(x) / 2, 0.5 + down, 0.5 + (1 - z) / 2, 1.5 + in_, 1.5 + down], 2.4)
    around = np.arctan2(np.abs(z) - 0.87, (np.abs(x) - 0.87) * np.sign(x) * np.sign(z)) / TAU
    order = np.where(front, np.where(x < 0, 0, 1), np.where(x < 0, 3, 2))
    rail = np.where(deep, (1 - np.abs(z)) / 2, in_)
    # the water's path: round and down a post, out along the roof, in along the floor
    water = np.where(post, around + 2.0 * down, np.where(roof, 2.6 * rail, 2.0 + 2.6 * rail))
    return {
        "hero": Hero("voice", 330, 1300), "score": Score(), "x": x, "y": y, "creep": creep.astype(np.float32),
        "water": water.astype(np.float32), "share": np.where(post, 0.52, 0.42), "order": order,
        "near": np.where(front, 1.0, 0.42).astype(np.float32), "lane": at.lane.astype(np.float32),
        "bulb": np.flatnonzero(wide & roof & front & (np.abs(x) < 0.32)), "floor": wide & ~roof & front,
        "heads": np.flatnonzero(at.corner & roof & front),
        "warmth": 0.0, "reach": 0.5, "surge": 0.0, "flick": 0.0, "spin": 0.0, "clank": 9.0, "pop": 9.0,
        "side": 1.0, "wet": 0.0, "whole": 1.0, "shiver": 0.0, "flood": 0.0, "crack": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, creep, near = s.ear, st["x"], st["y"], st["creep"], st["near"]
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(clank=9.0, pop=9.0, warmth=0.0, flood=0.0)
    alive = min(1.0, 4 * f.energy)
    loud = max(s.drive, s.storm)

    def ease(name, to, beats_up, beats_down=None):
        slow = beats_up if to > st[name] else beats_down or beats_up
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- where the fight stands
    hold = s.togo < 4 and s.since > 8  # holding its breath
    raining = s.storm > 0.75 and s.drops > 0 or s.since < 16
    if s.drop:
        st["pop"], st["warmth"] = 0.0, 0.3
    if ear.beat and loud > 0.4:
        st["surge"] = 1.0
        st["warmth"] = min(1.0, st["warmth"] + 1 / 160)
    st["surge"] *= np.exp(-beats / 0.5)
    st["crack"] *= np.exp(-beats / 0.4)
    if ear.snap and loud > 0.4:
        st["clank"], st["crack"] = 0.0, 1.0
    st["clank"] += beats * 1.6
    st["pop"] += beats
    if raining and h.note and st["pop"] > 3:
        st["pop"] = 0.6  # a loud word still shakes splinters loose
    st["flick"] += beats * (0.7 + 1.2 * loud)
    st["spin"] += beats * (0.75 + 0.8 * st["surge"]) * (1.0 if raining else 0.7)
    ease("wet", 1.0 if raining else 0.5 if s.drops and loud > 0.5 else 0.0, 0.08, 2.0)
    ease("side", 1.0 if s.scene % 2 else -1.0, 0.8)
    ease("whole", 0.0 if raining else 1.0, 0.05, 0.05)
    ease("flood", 0.30 + 0.06 * st["surge"] if raining and s.drops >= 2 else 0.0, 3.0, 4.0)
    wet = np.clip(2 * st["wet"] - 1 + (1 - abs(2 * st["wet"] - 1)) * (0.5 + 3 * x * st["side"]), 0, 1)

    # --- heat: ragged tongues creeping away from the bulb
    calm = 0.45 + 0.5 * min(1.0, s.calm / 48)
    ease("reach", 0.28 if hold else 0.95 + 0.75 * st["warmth"] if loud > 0.4 else calm, 0.8, 0.5)
    lick = 0.5 + 0.5 * np.sin(TAU * (st["lane"] * 7 + st["flick"] * (0.35 + 0.5 * st["lane"])))
    edge = st["reach"] * (0.72 + 0.35 * lick) + 0.40 * st["surge"] * loud - creep
    fire = np.clip(edge * 7, 0, 1) * near * (1 - wet)
    tip = np.clip(1.3 - np.abs(edge - 0.06) / 0.07, 0, 1) * near * (1 - wet)
    ripple = 0.6 + 0.4 * np.sin(TAU * (creep * 3.2 - st["flick"] * 1.1 + st["lane"] * 0.4))
    glow = (0.30 + 0.35 * loud * st["surge"]) * ripple * alive
    rgb += c["heat"] * (fire * glow + tip * (0.35 + 0.5 * loud) * alive)[:, None]
    # embers on the floor: more as it gets hotter, and all that's left once the water comes
    left = st["floor"] * np.clip((0.26 + 0.14 * lick + 0.14 * st["surge"] - np.abs(x)) * 9, 0, 1)
    rgb += c["heat"] * (left * max(st["wet"], 0.0 if hold else 0.8 * st["warmth"]) * loud * (0.45 + 0.5 * st["surge"]) * alive)[:, None]
    # the pipes clank
    ring = np.clip(1.4 - np.abs(creep - st["clank"]) / 0.07, 0, 1) * (1 - 0.7 * wet) * near
    rgb += c["brass"] * (ring * 0.8 * loud)[:, None]

    # --- water: each head opens in turn
    if st["wet"] > 0.02:
        opened = np.clip((s.since - 0.25 * st["order"]) * 5, 0, 1) * wet * near * alive
        way = -1.0 if s.drops >= 2 and s.scene % 2 else 1.0
        turn = (st["water"] * way - st["spin"] * way) % 1.0
        share = st["share"]
        stream = np.where(turn < share, turn / share, 0.0)
        power = opened * (0.60 + 0.40 * st["surge"])
        rgb += c["deep"] * (np.sqrt(stream) * power * 0.7)[:, None]
        rgb += c["ice"] * (stream ** 3 * power)[:, None]
        rgb[st["heads"]] += c["ice"] * (st["crack"] * st["wet"] * loud * 0.6)
        if st["flood"] > 0.01:
            level = 2 * st["flood"] - 1 + 0.07 * np.sin(4 * x + TAU * st["spin"] * 0.5)
            under = np.clip((level - y) * 14, 0, 1)
            top = np.clip(1.4 - np.abs(level - y) / 0.05, 0, 1)
            rgb *= 1 - 0.5 * under[:, None]
            rgb += c["deep"] * (under * 0.28 * near * alive)[:, None] + c["ice"] * (top * 0.6 * near)[:, None]
    rgb *= s.light

    # --- splinters
    if st["pop"] < 5:
        at = st["pop"] * (0.35 + 0.75 * st["lane"])
        shard = np.clip(1.5 - np.abs(creep - at) / 0.075, 0, 1) * np.exp(-st["pop"] / 3) * near
        rgb *= 1 - 0.8 * shard[:, None]
        rgb += c["ruby"] * (shard * 1.2)[:, None]

    # --- the bulb, last of all
    say = h.level * s.hero_light
    rgb[st["heads"]] += c["ruby"] * (0.75 * say * (1 - st["wet"]) * alive)
    if st["whole"] > 0.02:
        mine = st["bulb"]
        bx = x[mine]
        st["shiver"] += beats * (1.5 + 5 * loud)
        nerves = 0.075 * np.sin(TAU * st["shiver"]) * (0.4 + 0.6 * ear.rumble)
        size = 0.012 + 0.035 * float(np.clip(s.togo / 32, 0, 1))  # the bubble shrinks as the drop comes
        glass = np.clip((0.18 - np.abs(bx)) * 40, 0, 1)
        bubble = np.clip(1.5 - np.abs(bx - nerves) / size, 0, 1) * glass
        claw = np.clip(1.5 - np.abs(np.abs(bx) - 0.245) / 0.03, 0, 1)
        light = c["ruby"] * (glass * (0.75 + 0.25 * max(say, st["surge"])))[:, None]
        light = light * (1 - bubble[:, None]) + c["ice"] * bubble[:, None] * 0.9 + c["brass"] * (claw * 0.75)[:, None]
        cover = np.clip((0.30 - np.abs(bx)) * 40, 0, 1)[:, None] * st["whole"]
        rgb[mine] = rgb[mine] * (1 - cover) + light * cover * alive * max(s.hero_light, 0.25)
    np.minimum(rgb, 1.0, out=rgb)
