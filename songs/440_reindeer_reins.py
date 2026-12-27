"""Two teams of reindeer pull the northern lights. Their hooves are hard white dots that really gallop
round the floor of the cube: planted, then leaping up and over. Long reins rise behind them into a
curtain, green at the hem and magenta at the top, that hangs down the posts and folds along the roof.
Each kick stamps a green wave out from the middle of the floor and up the posts, each snare flicks the
reins along the roof, and each note of the lead strikes a tall ray across the front. In the breakdown
the teams graze while the curtain drifts loose. Before a drop the reins are gathered in.

The drop snaps them: the curtain whips over the roof from the front and the back at once, the two cross,
and they crack white where they land. After that it cracks again and again, the teams run on the ceiling,
two great sheets swing across each other, and in the second drop a rival team charges the other way.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Aurora - Justin Hawkes Remix", "artist": "Camo & Krooked/Metrik/Justin Hawkes", "bpm": 175, "seconds": 231}
SWATCHES = {"hoof": "#f4fbff", "hem": "#12ff7a", "veil": "#ff1fb0", "deep": "#3a12c8"}
KNOBS = {"curtain": Knob(1.0, 0.2, 1.5), "gallop": Knob(1.0, 0.4, 1.8)}
PADS = {"crack": Pad("fire", "veil")}


def setup(cube):
    at = Place(cube)
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    cx, cz = np.clip(x, -1, 1), np.clip(z, -1, 1)
    u = np.where(np.abs(x) >= np.abs(z), np.where(x > 0, (cz + 1) / 2, 2 + (1 - cz) / 2),
                 np.where(z > 0, 1 + (1 - cx) / 2, 3 + (cx + 1) / 2)).astype(np.float32) % 4
    over = [(np.arctan2(y + 1, a) / np.pi).astype(np.float32) for a in (x, z, -x, -z)]
    over = [np.where(o < -0.5, o + 2, o) for o in over]  # a hair under the floor on the far side
    return {"hero": Hero("lead", 300, 1400), "score": Score(), "at": at, "x": x, "y": y, "z": z, "u": u,
            "over": over, "side": (z, x, z, x), "floor": np.flatnonzero(y < -0.7), "roof": y > 0.7,
            "post": (np.abs(x) > 0.7) & (np.abs(z) > 0.7), "legs": 0.0, "blow": 0.0, "whips": [], "rays": [],
            "rail": np.where(y < -0.7, np.abs(cx), 2 + y).astype(np.float32), "ends": np.abs(z) > 0.7,
            "stamp": 9.0, "flick": 9.0, "turn": 0}


def hooves(u, y, legs, head, count, way=1):
    """The brightness of a galloping team on the lights given. y goes from 0 on the ground to 1 in the air."""
    out = np.zeros(len(u), np.float32)
    for deer in range(count):
        for foot, back in ((0.0, 0.0), (0.18, 0.055), (0.52, 0.15), (0.68, 0.205)):
            beat = legs + foot + deer * 0.13
            step = beat % 1.0
            leap = np.clip((step - 0.5) / 0.5, 0, 1)
            place = float(head + way * (0.5 * (np.floor(beat) + leap * leap * (3 - 2 * leap)) - deer * 0.33 - back))
            gap = np.abs((u - place + 1) % 2 - 1)      # a team on each half of the lap
            lift = float(np.sin(np.pi * leap))
            out = np.maximum(out, np.clip(3.2 - gap / 0.016, 0, 1) * np.clip(2.6 - np.abs(y - lift) / 0.14, 0, 1))
    return out


def paint(rgb, amount, low, high=None, tint=None):
    """Add light only where there is some. tint, 0-1, goes from the first colour to the second."""
    i = np.flatnonzero(amount > 0.01)
    if len(i):
        shade = low if high is None else low + (high - low) * tint[i, None]
        rgb[i] += shade * amount[i, None].astype(np.float32)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, a = s.ear, f.dt, f.audio
    if f.discontinuity:
        st["whips"].clear(), st["rays"].clear()
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    u, y, roof, post, floor = st["u"], st["y"], st["roof"], st["post"], st["floor"]
    run, storm = s.drive, s.storm
    going = run > 0.5
    # The gallop keeps to the beat
    st["legs"] += way * beats * k["gallop"] * (1.0 if going else 0.18)
    if going and a.bpm and way > 0:
        st["legs"] += ((a.beat - st["legs"] % 1 + 0.5) % 1 - 0.5) * min(1.0, 4 * dt)
    st["blow"] += way * beats * (0.10 + 0.12 * ear.rumble)
    legs, blow = float(st["legs"]), float(st["blow"])  # plain floats keep the sums in float32
    scene = s.scene % 4 if storm > 0.5 else 0
    if s.drops % 2 == 0 and storm > 0.5:
        scene = (0, 2, 1, 3)[scene]
    head = 0.5 * legs

    # --- the curtain, pulled along behind the team ---------------------------------
    tight = float(np.clip((s.togo - 0.5) / 7, 0, 1))             # the reins are gathered in before a drop
    behind = (head - 0.95 - u) % 2
    loose = 1 - run
    ripple = np.sin(5.1 * u - 9 * blow) + 0.6 * np.sin(8.3 * u + 6 * blow)
    if storm < 0.5 or scene in (0, 3):
        long = float(min(1.5, 0.7 + 0.3 * min(1.0, s.opened / 64) + 0.5 * loose + 0.25 * storm) * (0.3 + 0.7 * tight))
        rise = np.clip(behind / 0.45, 0, 1)                       # the reins climb, then the cloth hangs
        top = -0.9 + 2.5 * rise
        hem = top - (0.35 + (0.85 + 0.3 * storm + 0.3 * float(ear.rumble) * run) * rise) + 0.22 * ripple
        cloth = ((y < top) & (y > hem) & (behind < long)).astype(np.float32)
        folds = np.sin(2 * np.pi * (1.6 * y - 1.4 * u + 2.2 * blow))
        cloth *= np.where(roof, np.clip(3 * np.sin(13 * u - 14 * blow + ripple), 0, 1), np.clip(0.45 + 1.8 * folds, 0, 1))
        cloth *= np.clip((long - behind) * 2.5, 0, 1) * (y > -0.93)
        tint = np.clip(0.5 + 0.62 * y + 0.12 * ripple, 0, 1)
        glow = (0.75 + 0.35 * ear.thump * run) * (1 + 0.35 * storm) * alive * k["curtain"]
        paint(rgb, cloth * float(glow), c["hem"], c["veil"], tint)
    elif scene == 1:                                             # the cloth hangs down from a team on the ceiling
        drop = 0.9 - 1.75 * np.clip(behind / 0.8, 0, 1) - 0.18 * ripple
        cloth = (y > drop) & (behind < 1.3) & ~roof
        rays = np.clip(0.45 + 1.8 * np.sin(2 * np.pi * (1.5 * y + 2.4 * blow - u)), 0, 1)
        tint = np.clip(0.5 - 0.55 * y, 0, 1)
        paint(rgb, cloth * rays * float((0.7 + 0.35 * ear.thump) * alive), c["hem"], c["veil"], tint)
    else:                                                        # two great sheets hung through the air
        for side, swatch in ((1, "hem"), (-1, "veil")):
            sheet = st["x"] - side * (0.85 * float(np.sin(5 * blow)) + 0.22 * np.sin(2.2 * st["z"] + 3 * y - 9 * blow))
            cut = np.clip(3 - np.abs(sheet) / 0.13, 0, 1)
            pleat = np.clip(0.5 + 1.6 * np.sin(2 * np.pi * (1.3 * y + 2.2 * blow * side)), 0, 1)
            paint(rgb, cut * np.where(st["post"], pleat, 1) * float((0.7 + 0.4 * ear.thump) * alive), c[swatch])

    # --- the team ----------------------------------------------------------------
    team = (1 if s.opened < 16 and not s.drops else 3) if going else 2
    ground = np.clip((y[floor] + 1.02) / 0.26, 0, 1)
    if scene == 1 and storm > 0.5:
        up = np.flatnonzero(roof)
        rgb[up] += c["hoof"] * (hooves(u[up], np.clip((1.02 - y[up]) / 0.26, 0, 1), legs, 0, 3) * alive)[:, None]
    else:
        rgb[floor] += c["hoof"] * (hooves(u[floor], ground, legs, 0, team) * alive * (0.55 + 0.45 * run))[:, None]
    if scene == 3 and storm > 0.5:                               # a second team comes the other way
        rgb[floor] += c["veil"] * (hooves(u[floor], ground, legs, 0.5, 3, -1) * alive)[:, None]

    # --- the drums: a stamp runs out along the floor and up the posts, a flick runs along the roof ---
    st["stamp"] = 0.0 if ear.kick and run > 0.4 else st["stamp"] + beats
    st["flick"] = 0.0 if ear.snap and run > 0.4 else st["flick"] + beats
    hard = (0.55 + 0.45 * storm) * (0.3 + 0.7 * tight) * alive
    if st["stamp"] < 1.1:
        gone = float(st["stamp"])
        wave = 2.9 * (1 - (1 - gone / 1.1) ** 2) + 0.25 - st["rail"]
        body = (wave > 0) & (wave < 0.5) & st["ends"] & ~roof
        paint(rgb, body * np.clip(1.2 - 1.6 * wave, 0, 1) * float(hard * (1 - gone / 1.3)), c["hem"])
    if st["flick"] < 0.9:
        gone = float(st["flick"])
        near = np.abs(np.abs(st["x"]) - min(1.0, 2.2 * gone)) < 0.3
        white = max(0.0, 1 - 4 * gone)
        paint(rgb, (near & roof & st["ends"]) * float(hard * (1 - gone)), c["veil"] * (1 - 0.6 * white) + c["hoof"] * 0.6 * white)

    # --- the crack of the whip -----------------------------------------------------
    crack = s.drop or f.pad["crack"].pressed
    often = 4 if s.since < 17 else 8 if scene in (0, 3) else 16
    since = ear.beats - s._began
    if crack or storm > 0.6 and ear.beat and s.since > 3 and since % often == 0:
        st["turn"] += 1
        pair = crack or s.drops >= 2 and scene in (0, 3)
        st["whips"] = st["whips"][-2:] + [[0.0, 3 if pair else (3, 0, 3, 2)[st["turn"] % 4], 1.0 if crack else 0.75, pair]]
        if pair:
            st["whips"].append([0.0, 1, 1.0 if crack else 0.75, pair])
    fresh = max([w[2] * np.clip(1.7 - w[0], 0, 1) for w in st["whips"]], default=0.0)
    rgb *= 1 - 0.4 * float(fresh)
    rgb *= s.light
    for whip in st["whips"]:
        whip[0] += beats
        age, side, force, crossed = whip
        age = float(age)
        q, wide = st["over"][side], st["side"][side]
        front = float(1.25 * min(1.0, age / 1.15) ** 1.7 - 0.02)
        late = front - q - 0.10 * np.sin(2.6 * wide + 3.5 * age) * float(np.sin(np.pi * min(1.0, front)))
        tail = float((0.26 if crossed else 0.36) * np.clip(1.9 - 0.7 * age, 0, 1))
        if tail > 0.01:
            body = (late > 0) & (late < tail)
            tint = np.clip(late / 0.3, 0, 1)
            paint(rgb, body * np.clip(1.15 - late / 0.6, 0, 1) * force, c["hem"], c["veil"], tint)
            paint(rgb, (np.abs(late) < 0.035) * force, c["hoof"])
        hit = age - 1.0
        if hit > 0:                                              # it cracks along the edge where it lands
            snap = np.exp(-hit / 0.45)
            gap = np.abs(q - 1.0)
            paint(rgb, (gap < 0.02 + 0.10 * min(1.0, 3 * hit)) * (np.abs(wide) < 1.1) * float(snap * force), c["hoof"])
    st["whips"] = [w for w in st["whips"] if w[0] < 3.2]

    # --- the lead: one tall ray for each note -----------------------------------------
    if h.note:
        spot = 2 - int(np.clip(h.pitch, 0, 1) * 4.99) / 4            # low on the left, high on the right
        st["rays"] = st["rays"][-1:] + [[0.0, spot]]
    rgb *= 1 - 0.3 * h.shine
    for ray in st["rays"]:
        ray[0] += 0.0 if h.on and ray is st["rays"][-1] else beats
        glow = float(np.exp(-ray[0] / 0.3))
        if glow < 0.03:
            continue
        gap = np.abs((u - ray[1] + 1) % 2 - 1)
        lit = (gap < 0.13) & (y > -0.72)
        tint = np.clip(0.55 + 0.6 * y, 0, 1)
        flare = float(0.7 * np.exp(-ray[0] / 0.08) * np.clip(1 - h.held, 0, 1))   # white as it's struck, then its colour
        beam = lit * float(glow * alive * s.hero_light * (0.75 + 0.35 * h.level))
        paint(rgb, beam * (1.05 - 0.5 * flare), c["hem"], c["veil"], tint)
        paint(rgb, beam * flare, c["hoof"])
    st["rays"] = [r for r in st["rays"] if r[0] < 2]
    f.light("crack", c["veil"], 0.3 + 0.7 * s.storm)
