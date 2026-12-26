"""An inkcap that eats itself. A shaggy white bell hangs over one corner on one thin stalk, with a pool of
pale light on the floor. Its rim curls and drips ink: every sung note lets a violet drop slide down the
stalk, the white gets shorter, and the ink eats the floor light outwards from the foot. At the drop the last
scrap of cap lets go and falls, the stalk stands bald for a beat, then that is gone too. After that it all
happens at one a beat: a bell stands up on another post and is eaten from the rim before the next. Every
eight bars two stand across from each other, and after the second drop the whole frame is one bell, dissolving."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Vanished", "artist": "Crystal Castles", "bpm": 120.56, "seconds": 241}
SWATCHES = {"cap": "#fff2e6", "gill": "#d89aa8", "ink": "#4a08c8", "sheen": "#c832ff", "pool": "#8a90b8"}
AROUND = (0, 2, 1, 3)  # which post is next


def setup(cube):
    p = cube.xyz.astype(np.float32)
    at = Place(cube)
    half = float(cube.corner_xyz[:, 0].max())
    feet = ((half, half), (half, -half), (-half, -half), (-half, half))   # going round, the near one first
    lane, g = at.lane.astype(np.float32), at.grain.astype(np.float32)
    up = p[:, 1] - p[:, 1].min()
    scales = np.clip(1.35 + np.sin(up * 23 + lane * 30) + .5 * np.sin((p[:, 0] - p[:, 2]) * 19), .35, 1.6) / 1.6
    far = [np.hypot(p[:, 0] - x, p[:, 2] - z) for x, z in feet]
    return {"hero": Hero("voice", 350, 1300), "score": Score(), "up": up, "tall": float(up.max()), "far": far,
            "all": np.minimum.reduce(far), "ragged": .55 * lane + .10 * g, "scales": scales.astype(np.float32),
            "stalk": [(d < .30) & (lane < .62) for d in far], "floor": (up < .2).astype(np.float32), "grain": g,
            "post": 0, "ink": 0.0, "size": 1.0, "eaten": 0.0, "drips": [], "fall": 99.0, "bells": [], "n": 0,
            "since": 9.0, "glow": 0.0, "clock": 0.0}


def _bell(s, far, ink, size=1.0, wide=1.3):
    """White above a ragged rim that climbs as the ink does. Also how far each light is above the rim."""
    top = s["tall"] * size
    rim = top * (.36 + .72 * ink) + s["ragged"] * (.8 - .5 * ink) - .22 * far
    above = s["up"] - rim
    reach = wide * (1 - .75 * ink ** 1.5) - .55 * np.clip((s["up"] - top + .5) * 2, 0, 1) * (1 - size)
    in_ = np.clip((reach - far) * 14, 0, 1) * (s["up"] < top + .05)
    return in_, above


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, beats, up = q.ear, dt / q.span, s["up"]
    if f.discontinuity:
        s["drips"].clear(), s["bells"].clear()
        s.update(ink=0.0, eaten=0.0, size=1.0, fall=99.0)
    alive = min(1.0, 4 * f.energy)
    s["glow"] += (h.level * h.shine - s["glow"]) * (1 - np.exp(-dt / .09))
    s["since"] += beats
    s["clock"] += beats
    s["fall"] = min(99.0, s["fall"] + beats)
    if q.drop:
        s["fall"], s["n"] = 0.0, 0
        s["bells"].clear()
    chorus = q.drops > 0 and q.storm > .6 and q.drive > .4 or s["fall"] < 8
    fast = chorus and s["fall"] >= 2
    k = s["post"] % 4
    far = s["far"][k]

    # --- the slow one
    if not chorus:
        s["size"] = min(1.0, s["size"] + beats / 6)
        if s["size"] >= 1 and s["since"] > .9 and (h.note or ear.kick) and alive > .3:
            s["since"] = 0.0
            s["drips"] = s["drips"][-5:] + [[0.0, k]]
            s["ink"] += 1 / 44
        if s["ink"] >= 1:      # nothing left: another comes up out of the floor on the next post
            s["post"] += 1
            s.update(ink=0.0, size=.05, eaten=0.0)
            k = s["post"] % 4
            far = s["far"][k]
        in_, above = _bell(s, far, s["ink"], s["size"])
        # the pool of light on the floor, and what the ink has left of it
        left = np.clip((far - s["eaten"] - .35 * s["grain"]) * 8, 0, 1) * s["floor"]
        edge = np.clip(1 - np.abs(far - s["eaten"] - .1) * 7, 0, 1) * s["floor"]
        rgb += c["pool"] * (left * (.17 + .13 * ear.rumble) * alive)[:, None]
        rgb += c["ink"] * (edge * .8 * alive * (s["eaten"] > .1))[:, None]
        rgb += c["gill"] * (s["stalk"][k] * (above < -.05) * (up < s["tall"] * s["size"]) * .34 * alive)[:, None]
        rgb *= q.light
        # the cap is the voice: it swells white, and the curl of the rim catches the light
        white = in_ * np.clip(above * 14, 0, 1) * s["scales"]
        curl = in_ * np.clip(1 - np.abs(above + .04) * 9, 0, 1)
        lit = max(q.hero_light, .0) * alive
        rgb += c["cap"] * (white * (.34 + .80 * s["glow"]) * lit)[:, None]
        rgb += c["ink"] * (curl * 1.1 * lit)[:, None] + c["sheen"] * (curl * s["glow"] * .8 * lit)[:, None]
    keep = []
    for d in s["drips"]:     # each drop hangs, then goes
        d[0] += beats
        y = s["tall"] * (.36 + .6 * s["ink"]) - 1.5 * max(0, d[0] - .5) ** 2 * 1.6
        if y < 0:
            s["eaten"] = min(3.9, s["eaten"] + .15)
            continue
        keep.append(d)
        dy = up - y
        drop = np.clip(1.4 - np.abs(np.where(dy > 0, dy * .28, dy)) / .13, 0, 1) * (s["far"][d[1]] < .34)
        rgb *= (1 - .85 * drop)[:, None]
        rgb += (c["ink"] * 1.1 + c["sheen"] * .45) * (drop * q.hero_light)[:, None]
    s["drips"] = keep

    # --- the drop: the last scrap falls, the stalk stands bald, and then it doesn't
    t = s["fall"]
    if t < 2.2:          # on this post and the one across, so nobody is behind it
        far = np.minimum(far, s["far"][(k + 2) % 4])
        if t < .6:
            y = s["tall"] * (.92 - 2.6 * t * t)
            scrap = np.clip((.36 - np.abs(up - y)) * 12, 0, 1) * (far < .9)
            rgb += c["cap"] * (scrap * 1.2)[:, None]
        else:                # it bursts on the floor as a ring of ink
            ring = np.clip(1 - np.abs(far - (t - .6) * 2.6) * 3.5, 0, 1) * (up < .55 - .25 * t)
            rgb += (c["ink"] + c["sheen"] * .5) * (ring * max(0, 1.7 - .7 * t))[:, None]
        bald = (s["stalk"][k] | s["stalk"][(k + 2) % 4]) * (t < 1.75)
        rgb += c["cap"] * (bald * (.75 + .3 * (t < 1)))[:, None]

    # --- the chorus: one a beat, each gone before the next
    if fast:
        whole = q.drops >= 2 and q.scene % 2 == 0
        pair = q.scene % 2 == 1
        if ear.beat:
            s["n"] += 1
            if whole:
                if s["n"] % 2:
                    s["bells"] = [[0.0, -1, 2.2]]
            elif pair:
                j = s["n"] % 2
                s["bells"] = s["bells"][-2:] + [[0.0, j, 1.15], [0.0, j + 2, 1.15]]
            else:
                s["bells"] = s["bells"][-2:] + [[0.0, AROUND[s["n"] % 4], 1.7]]
    sung = .72 + .5 * s["glow"]
    for b in s["bells"]:
        b[0] += beats
        ink = b[0] / b[2]
        if ink >= 1:
            continue
        d = s["all"] if b[1] < 0 else s["far"][b[1]]
        in_, above = _bell(s, d, ink ** .8, 1.0, 1.4)
        fade = float(np.clip((1 - ink) * 5, 0, 1)) * min(1.0, max(q.storm, .4))
        white = in_ * np.clip(above * 14, 0, 1) * s["scales"]
        curl = in_ * np.clip(1 - np.abs(above + .05) * 5, 0, 1)
        rgb += c["cap"] * (white * sung * fade * (.8 if b[1] < 0 else 1))[:, None]
        rgb += (c["ink"] * 1.2 + c["sheen"] * .5) * (curl * fade)[:, None]
        # the ink it has become runs out along the floor
        run = np.clip((3.0 * ink - d) * 6, 0, 1) * s["floor"] * (.35 + .65 * s["grain"])
        rgb += c["ink"] * (run * (1 - ink) * 1.1 * fade)[:, None]
        stalk = (d < .28) * (above < 0)
        rgb += c["gill"] * (stalk * .22 * fade * (ink < .75))[:, None]
    s["bells"] = [b for b in s["bells"] if b[0] < b[2]] if chorus else []
    if chorus and s["fall"] > 6:
        s.update(ink=0.0, size=.05, eaten=0.0)
