"""A hotel key slid along a bar. Only the bottom front edge is lit, dark mahogany, and one small brass glint is
pushed along it: it stops halfway, is drawn back a little, and is offered again a bit further on. Every breath of
the voice makes it shine. Now and then a wet ring from a glass shows on the wood.

At the drop a hand covers it. The bar goes black and a crack of rose light opens up the far post, and the door
swings with the bass: a wedge of rose across floor and ceiling with a hard bright side. Then two people cross
the light as shadows, circling closer each bar, and then the key itself swings on its ring. The second time there
is silk: one thin tilted sheet, rolling slowly. The third has two doors, and champagne where their light meets.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "Seduction", "artist": "Disclosure", "bpm": 126.0, "seconds": 342}
SWATCHES = {"wood": "#4a1206", "brass": "#ffb02e", "rose": "#ff2258", "wine": "#7a0626", "champagne": "#ffe0b0"}
KNOBS = {"door": Knob(1.0, 0.3, 1.6), "brass": Knob(1.0, 0.2, 1.5)}
PADS = {"open": Pad("hold", "rose")}
# Where the key is at each beat of a 32-beat offer: pushed, stopped, drawn back, offered again
OFFER = np.interp(np.arange(33), [0, 2, 7, 11, 13, 17, 20, 25, 28, 32],
                  [0, 0, .52, .52, .38, .38, .72, .72, .60, .60])


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    hinge = [np.arctan2(z + 1.3, 1.3 - x), np.arctan2(1.3 - z, x + 1.3)]  # round the far post, and the one across from it
    reach = [np.hypot(x - 1.3, z + 1.3), np.hypot(x + 1.3, z - 1.3)]
    return {
        "hero": Hero("voice", 300, 950), "score": Score(), "at": Place(cube),
        "bar": np.flatnonzero((y < -1.2) & (z > 1.2)), "x": x, "y": y, "z": z,
        "angle": [np.clip(a, -0.2, np.pi / 2 + 0.2) for a in hinge], "reach": reach,
        "post": [r < 0.40 for r in reach], "flat": np.abs(y) > 1.2,
        "beats": 0.0, "key": 0.0, "shine": 0.0, "open": 0.0, "rings": [], "roll": 0.0, "swing": 0.0, "went": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity or s.drop:
        st["beats"], st["open"] = 0.0, 0.0
        st["rings"].clear()
    st["beats"] += step
    if ear.beat:
        st["beats"] += (round(st["beats"]) - st["beats"]) * 0.4
    t = max(0.0, st["beats"])
    way = -1 if f.reverse else 0 if f.freeze else 1
    alive = min(1.0, 0.25 + 3 * f.energy)
    st["shine"] = 1.0 if h.note else st["shine"] * np.exp(-step / 0.6)
    x, y, z = st["x"], st["y"], st["z"]
    upstairs = s.drops > 0 and s.calm < 5 or f.pad["open"].held

    if not upstairs:
        # --- at the bar. After a drop the key comes back from the other end
        side = 1 if s.drops % 2 == 0 else -1
        lap = t % 32
        i = int(lap)
        goal = OFFER[i] + (OFFER[i + 1] - OFFER[i]) * (lap - i)
        st["key"] += (goal - st["key"]) * (1 - np.exp(-step / 0.35))
        at = side * (-1.1 + 2.3 * st["key"])
        b, bx = st["bar"], x[st["bar"]]
        far = np.abs(bx - at)
        ends = np.abs(bx) < 1.34
        grain = 0.75 + 0.25 * np.sin(31 * bx + 3 * np.sin(5 * bx))
        rgb[b] += c["wood"] * (ends * grain * (0.85 + 0.4 * ear.thump * s.drive + 0.8 * np.clip(1 - far / 0.7, 0, 1) ** 2) * alive)[:, None]
        # Its reflection on the wood, stretched out behind it while it slides
        slide = abs(goal - st["key"]) * 6
        rgb[b] += c["brass"] * (np.clip(1 - far / (0.18 + slide), 0, 1) ** 2 * 0.35 * alive)[:, None]
        # A glass put down on the beat every two bars, further along
        if ear.beat and int(round(t)) % 8 == 4 and s.drive > 0.3:
            st["rings"] = st["rings"][-1:] + [[side * (0.95 - 0.35 * (len(st["rings"]) % 2)), 0.0]]
        for ring in st["rings"]:
            ring[1] += step
            edge = np.abs(np.abs(bx - ring[0]) - 0.13) < 0.035
            rgb[b] += c["champagne"] * (edge * 0.55 * np.exp(-ring[1] / 2.5))[:, None]
        # Busier rooms show their stools: the beat glows in the feet of the two front posts, no higher
        if s.opened > 32 or s.drops:
            foot = (np.abs(z - 1.3) < 0.2) * (np.abs(x) > 1.2) * (y < -1.3 + 0.55 * ear.thump)
            rgb += c["wine"] * (foot * 0.8 * s.drive * ear.thump)[:, None]
            # And someone looks over, once a bar: a glance along the back of the room
            look = -1.3 + 2.6 * np.clip((t % 8 - 4) / 1.2, 0, 1)
            eye = (np.abs(z + 1.3) < 0.2) * (y > 1.2) * (np.abs(x - look) < 0.10) * (4 <= t % 8 < 5.6)
            rgb += c["rose"] * (eye * 0.9)[:, None]
        rgb *= s.light
        key = np.maximum(far < 0.11, (np.abs(bx - at + side * 0.24) < 0.04))
        level = (0.55 + 0.65 * st["shine"]) * alive * f.knob["brass"] * s.hero_light
        rgb[b] = rgb[b] * (1 - key)[:, None] + c["brass"] * (key * level)[:, None] + c["champagne"] * (key * 0.45 * st["shine"] ** 2 * s.hero_light)[:, None]
        return

    # --- upstairs
    scene, late = s.scene % 3, (s.drops - 1) % 3
    st["open"] += (1 - st["open"]) * (1 - np.exp(-step / 1.6))
    crack = np.clip(s.since / 0.5, 0, 1)
    breath = 0.5 - 0.5 * np.cos(np.pi * t / 4)          # out and in over eight beats
    rose, wide = c["rose"], f.knob["door"]
    flat = st["flat"]
    punch = ear.thump

    def door(k, open_):
        """Light through a door hinged on post k: where it falls, and its hard side."""
        a, r = st["angle"][k], st["reach"][k]
        middle = np.pi / 4 + 0.35 * np.sin(np.pi * t / 16 + 2 * k)
        off = np.abs(a - middle) - open_
        fall = (off < 0) * (r > 0.3)
        line = np.abs(off) * np.maximum(r, 0.4) < 0.075
        return fall, line * (r > 0.3)

    def crackle(k, bright):
        tall = np.abs(y) < 1.4 * crack
        return st["post"][k] * tall * bright

    if scene == 0 or late == 2:
        room = (0.13 + 0.34 * breath + 0.07 * punch) * st["open"] * wide
        fall, line = door(0, room)
        rgb += rose * (fall * (0.26 + 0.30 * punch) + crackle(0, 0.75 + 0.4 * punch))[:, None]
        rgb += c["champagne"] * (line * (0.35 + 0.4 * punch) * st["open"])[:, None]
        if late == 2:  # a second door, opposite, and champagne where they cross
            fall2, line2 = door(1, (0.13 + 0.34 * (1 - breath) + 0.07 * punch) * st["open"] * wide)
            rgb += c["wine"] * (fall2 * (0.45 + 0.4 * punch) + crackle(1, 1.3))[:, None]
            both = fall & fall2
            rgb[both] = c["champagne"] * (0.55 + 0.5 * punch)
            rgb += rose * (line2 * 0.6)[:, None]
    elif scene == 1:
        # Two people. Dark on a lit floor, circling, closer every bar until they touch
        lap = t % 16
        close = 1.0 - 0.93 * np.clip(lap / 13, 0, 1)
        turn = 2 * np.pi * t / 8 * (way or 1)
        a = st["at"].around * 2 * np.pi
        low = (y < -1.15)
        d1 = np.abs((a - turn + np.pi) % (2 * np.pi) - np.pi)
        d2 = np.abs((a - turn - np.pi * close + np.pi) % (2 * np.pi) - np.pi)
        shade = np.minimum(d1, d2)
        rgb += rose * (low * (shade > 0.36) * (0.20 + 0.16 * punch))[:, None]
        tall = -1.3 + 2.0 + 0.35 * punch
        # Each has a rim of light, and stands tall when passing a post
        rim = (np.abs(shade - 0.36) < 0.09) * (y < tall)
        rgb += rose * (rim * (0.8 + 0.3 * punch))[:, None]
        rgb += c["wine"] * ((shade < 0.27) * (y < tall) * 0.7)[:, None]
        if lap > 13:  # touching
            rgb += c["champagne"] * ((shade < 0.36) * (y < tall) * np.exp(-(lap - 13) / 1.2))[:, None]
        rgb += rose * (crackle(0, 0.35))[:, None]
    else:
        # The key, swinging on a finger: a small bright tag out at the end of its arc, across the ceiling
        swing = np.sin(np.pi * t / 2) * (way or 1)
        lean = 1.05 * swing
        # A pendulum hung from the middle of the top, front and back
        ang = np.arctan2(x, 1.55 - y)
        width = np.where(np.abs(z) > 1.15, np.abs(ang - lean) * np.hypot(x, 1.55 - y), 9.0)
        faster = abs(np.cos(np.pi * t / 2))
        trail = (np.abs(z) > 1.15) * np.clip(1 - np.abs(ang - lean) / 0.55, 0, 1) * ((ang - lean) * np.cos(np.pi * t / 2) < 0)
        rgb += rose * (trail * 0.5 * faster)[:, None]
        rgb += c["brass"] * ((width < 0.13) * (0.85 + 0.3 * punch) * f.knob["brass"])[:, None]
        rgb += rose * crackle(0, 0.45 + 0.35 * punch)[:, None]
        rgb += c["wine"] * (st["post"][1] * (np.abs(y) < 0.5 + 0.8 * punch) * 0.7)[:, None]
    if late == 1:
        # Silk, over whatever the door shows: a thin tilted sheet that rolls
        st["roll"] += step * way / 16
        p = turned(f.cube.xyz, yaw=2 * np.pi * st["roll"], pitch=0.55 + 0.25 * np.sin(np.pi * t / 8))
        wave = 0.16 * np.sin(3.0 * p[:, 0] + np.pi * t / 2)
        p[:, 1] -= wave
        sheet = np.clip(0.5 - slab(p, 0.09) * 30, 0, 1)
        rgb *= (1 - 0.6 * sheet)[:, None]
        rgb += rose * (sheet * (0.65 + 0.35 * punch))[:, None]
        rgb += c["champagne"] * (sheet * (np.sin(4 * p[:, 0] - np.pi * t / 2) > 0.75) * 0.6)[:, None]
    # The voice is the brass keyhole, half way up the crack
    hole = st["post"][0] * (np.abs(y - 0.05) < 0.14)
    rgb *= (1 - hole * 0.9)[:, None]
    rgb *= s.light
    rgb += c["brass"] * (hole * (0.35 + 0.95 * st["shine"]) * f.knob["brass"] * s.hero_light)[:, None]
    if s.since < 1:  # the hand comes down
        rgb[st["bar"]] *= 0.0
