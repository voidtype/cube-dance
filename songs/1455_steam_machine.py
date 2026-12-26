"""A steam fairground organ on wheels. Until the drop it's only idling: a green pressure gauge creeps along the
front of the floor, one brass piston slides slowly up and down the nearest post, and each chord pops the next of
eight whistles along the top edge and lets go a white puff that drifts to the back and breaks into drops.

At the drop the governor lets go. All four posts are pistons and they slam down together, while red steam bursts
out of their tops along the beams; the gauge goes red and the pistons fire again every other beat. Eight bars
later the brass flywheel takes over the right side, a notch a beat, with two red-hot balls swinging round the
posts and the whistles blowing in stacked chords. In the second drop the pistons fire in a chase round the four
posts instead, each with its own spit of steam, and a second wheel turns against the first."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Steam Machine", "artist": "Culture Shock", "bpm": 174, "seconds": 291}
SWATCHES = {"brass": "#ffa01e", "steam": "#fff4e0", "copper": "#ff2c06", "paint": "#0fbf5c"}
CHORDS = np.array([[1, 0, 1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1, 1, 0], [1, 1, 0, 0, 0, 0, 1, 1], [0, 1, 0, 1, 0, 1, 0, 1]], bool)


def wheel(cube, a, sign):
    """The lights on one side, and their angle round its axle."""
    p = cube.xyz
    on = np.flatnonzero(p[:, a] * sign > 0.95)
    u, v = p[on, (a + 1) % 3], p[on, (a + 2) % 3]
    outer = np.maximum(np.abs(u), np.abs(v)) > 1.15
    return on, (np.arctan2(v, u) / TAU % 1.0).astype(np.float32), outer


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    x, y, z = p.T
    top = np.flatnonzero((y > 0.95) & (np.abs(z) > 0.95))
    floor = np.flatnonzero((y < -0.95) & (z > 0.95))
    high = np.flatnonzero(y > -0.2)
    at = Place(cube)
    post = np.flatnonzero(at.post | at.corner)
    beam = np.flatnonzero(at.up > 0.87)
    return {"hero": Hero("stab", 330, 1900), "score": Score(), "at": at, "p": p, "post": post, "beam": beam, "fired": np.full(4, 99.0), "beat": 0, "slow": 0.0,
            "side": wheel(cube, 0, 1), "front": wheel(cube, 2, 1),
            "top": top, "floor": floor, "high": high,
            "pipe": np.zeros(8, np.float32), "puffs": [], "next": 0, "chord": 0,
            "angle": 0.0, "goal": 0.0, "speed": 0.0, "jolt": 0.0, "gov": 0.0, "out": 0.0, "thump": 0.0}


def pistons(f, rgb, s, alive, raging, firing, second, way):
    """The four posts. A rod hangs from the top of each, with a hot white head on the end of it."""
    s_, c, g = f.state, f.colour, f.state["at"]
    post, beam, fired = s_["post"], s_["beam"], s_["fired"]
    beats = f.dt / s.span
    fired += beats
    up, q = g.up[post], g.quarter[post]
    if not raging:                               # idling: one of them, eight beats a stroke. Later its opposite too
        fired[:] = 99.0
        s_["slow"] += way * beats / 8
        for k in ((0, 2) if s.drops else (0,)):
            head = 0.52 + 0.36 * float(np.cos(TAU * (s_["slow"] + k / 4)))
            mine = post[q == k]
            here = g.up[mine]
            rgb[mine] += c["brass"] * ((here > head) * np.float32(0.55 * alive))[:, None]
            rgb[mine] += c["steam"] * ((np.abs(here - head) < 0.05) * np.float32(0.8 * alive))[:, None]
        return
    if not firing:
        return
    if s.drop:
        s_["beat"] = 0
        fired[:] = 0.0 if not second else [0.0, 99.0, 99.0, 99.0]
    elif s.ear.beat and s.since > 0.5:
        s_["beat"] += 1
        n = s_["beat"]
        if second:                               # a chase round the posts, turning back every four bars
            fired[n % 4 if n // 16 % 2 == 0 else -n % 4] = 0.0
        elif n % 2 == 0:
            fired[:] = 0.0
    # down in a tenth of a beat, held, then drawn slowly back up
    down = np.clip(0.55 + fired / 0.10, 0, 1) * (1 - 0.80 * np.clip((fired - 0.8) / (2.4 if second else 1.1), 0, 1))
    glow = (0.55 + 0.60 * np.exp(-fired / 0.8)).astype(np.float32)
    head = (1 - 0.97 * down).astype(np.float32)[q]
    rgb[post] += c["brass"] * ((up > head) * glow[q] * alive).astype(np.float32)[:, None]
    rgb[post] += c["steam"] * ((np.abs(up - head) < 0.06) * glow[q] * alive).astype(np.float32)[:, None]
    # red steam out of the tops, along the beams: solid at first, then it falls to bits
    first = s.since < 4
    b = g.quarter[beam]
    age = fired.astype(np.float32)[b]
    reach = ((1.05 if first else 0.62) * (1 - 0.45 * np.exp(-age / 0.15)))
    here = (g.arm[beam] < reach) & (g.grain[beam] > np.clip((age - 0.7) / (2.6 if first or second else 1.2), 0, 1.01))
    heat = here * (0.45 + 0.75 * np.exp(-age / 0.9)) * alive
    rgb[beam] = np.maximum(rgb[beam] * (1 - here * 0.9)[:, None], c["copper"] * heat[:, None]).astype(np.float32)


def render(f, rgb):
    s_, c = f.state, f.colour
    h, g, p = s_["hero"], s_["at"], s_["p"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s_["puffs"].clear()
        s_["pipe"][:] = 0
        s_["out"] = 0.0
    storm = s.storm if s.drops else 0.4 * s.storm
    song = f.track
    second = s.drops >= 2 or bool(song and song.duration and song.elapsed > 0.45 * song.duration)
    raging = storm > 0.3 and s.drops > 0
    firing = raging and s.scene % 2 == 0         # eight bars of pistons, then eight of the wheel

    # --- the flywheel. A kick is a shove; in the storm it's a jolt to the next notch.
    if ear.beat and alive > 0.1:
        s_["goal"] += way / 12 * (0.45 + 0.55 * s.drive)
        s_["thump"], s_["jolt"] = 1.0, 1.0
    s_["thump"] *= np.exp(-beats / 0.45)
    s_["jolt"] *= np.exp(-beats / 0.22)
    s_["goal"] += way * beats / 96 * alive
    stiff = 1 - np.exp(-beats / (0.11 if storm > 0.3 else 0.45))
    s_["angle"] += (s_["goal"] - s_["angle"]) * stiff
    if s_["goal"] > 60:
        s_["goal"] -= 60
        s_["angle"] -= 60
    angle = float(s_["angle"])
    shove = 0.10 * float(s_["jolt"]) * s.drive   # the whole machine rocks sideways on a jolt

    def spokes(part, turn, much):
        on, a, outer = part
        k = (a - turn) * 3 % 1.0
        fat = (k < 0.36).astype(np.float32)
        lead = (k > 0.29) & (k < 0.36)           # the bright front edge of each spoke
        rgb[on] += c["brass"] * (fat * (0.45 + 0.55 * outer) * much * float(0.42 + 0.5 * s_["thump"] * s.drive))[:, None]
        rgb[on] += c["steam"] * (lead * np.float32(much * 0.75))[:, None]

    fire = alive * (0.55 + 0.45 * s.drive)
    if raging and not firing:
        spokes(s_["side"], angle, fire * 1.25)
    if second and raging and not firing:
        spokes(s_["front"], -angle, fire * storm * 0.8)

    # the gauge on the floor: green while it idles, red once it blows
    floor = s_["floor"]
    fx = p[floor, 0]
    needle = -0.35 + 0.85 * float(np.sin(TAU * angle * 1.5)) + 0.15 * float(s_["thump"])
    block = np.abs(fx - needle) < 0.17
    rgb[floor] += (c["copper"] if raging else c["paint"]) * ((block * 0.95 + (fx < needle) * 0.42)
                                                            * np.float32(fire * (0.65 + 0.35 * s_["thump"])))[:, None]

    pistons(f, rgb, s, alive, raging, firing, second, way)

    # --- the governor: two hot balls, held in until the drop, then flung out by their own speed
    s_["out"] += ((1.0 if raging and not firing else 0.0) - s_["out"]) * (1 - np.exp(-beats / (0.7 if raging else 5)))
    out = float(s_["out"])
    s_["gov"] += way * beats * TAU / 8 * (0.5 + 0.7 * ear.rumble) * (1 if s.scene % 2 == 0 else -1)
    if out > 0.03 and raging:
        heat = np.zeros(len(p), np.float32)
        for storey in range(2 if second else 1):
            lift = (-0.9 + 1.55 * out) * (1 - 2 * storey)
            for half in range(2):
                a = s_["gov"] * (1 - 2 * storey) + np.pi * half + storey * np.pi / 2
                reach = 1.70 * out
                bx, bz = float(reach * np.cos(a)) + shove, float(reach * np.sin(a))
                gap = np.square(p[:, 0] - bx) + np.square(p[:, 1] - float(lift)) + np.square(p[:, 2] - bz)
                r = 0.74 - 0.12 * storey
                np.maximum(heat, (gap < r * r) * (0.55 + 0.45 * (gap > (r - 0.12) ** 2)), out=heat)
        rgb += c["copper"] * (heat * np.float32(out * alive * (0.75 + 0.45 * s_["thump"])))[:, None]

    rgb *= max(s.light, float(raging and s.since < 1)) * (1 - (0.12 if firing else 0.30) * h.shine)

    # --- the whistles: the hero
    pipe = s_["pipe"]
    pipe *= np.exp(-beats / (0.42 if storm > 0.3 else 0.9))
    if h.note and alive > 0.1 and not (raging and s.since < 3):   # the red steam has the beams to itself first
        if storm > 0.3:                          # stacked chords
            blow = CHORDS[s_["chord"] % 4]
            s_["chord"] += 1
        else:                                    # one at a time, in turn
            blow = np.arange(8) == s_["next"] % 8
            s_["next"] += 3 if s.scene % 2 else 1
        pipe[blow] = 1.0
        for i in (np.flatnonzero(blow)[::3] if storm > 0.3 else np.flatnonzero(blow)):
            s_["puffs"] = s_["puffs"][-3:] + [[0.0, -1.14 + 2.28 * (i + 0.5) / 8, 1.0 if i % 2 == 0 or not second else -1.0]]
    top = s_["top"]
    tx = p[top, 0] - shove
    slot = (tx + 1.33) / 2.66 * 8
    which = np.clip(slot.astype(int), 0, 7)
    metal = np.abs(slot % 1.0 - 0.5) < 0.33      # hard gaps between them
    back = p[top, 2] < 0
    seen = np.where(back, storm if storm > 0.3 else 0.0, 1.0)
    level = pipe[which]
    loud = alive * s.hero_light
    rgb[top] += c["brass"] * (metal * ~back * np.float32((0.0 if firing and s.since < 3 else 0.12) * loud * s.light))[:, None]
    rgb[top] += (c["brass"] * 0.55 + c["steam"] * 0.65) * (metal * seen * level * loud).astype(np.float32)[:, None]

    # --- the steam: hard-edged puffs that swell, drift back and fall apart into drops
    hi = s_["high"]
    q, grain = p[hi], g.grain[hi]
    for puff in s_["puffs"]:
        puff[0] += beats
        age = puff[0] / 5
        if age >= 1:
            continue
        r = 0.16 + 0.75 * age**0.6
        z = puff[2] * (1.25 - 2.2 * age)
        gap = np.square(q[:, 0] - puff[1]) + np.square(q[:, 1] - 1.3 + 0.35 * age) + np.square(q[:, 2] - z)
        rgb[hi] += c["steam"] * ((gap < r * r) & (grain > age**0.5 * 1.02)).astype(np.float32)[:, None] * np.float32(0.62 * (1 - age) * loud)
    s_["puffs"] = [v for v in s_["puffs"] if v[0] < 5]
