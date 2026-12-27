"""Two strangers climb above the Love Parade. A lime whistle from the left, three
orange pips in reply from the far right, reflected in the pole facing us. Every
drop slides them into the silver crowd. Two holes shove past each other, then
the pair come up on shoulders, first on opposite sides and finally together."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "MHATLP(HI-LO Radio Edit)", "artist": "Oliver Heldens, Da Hool, HI-LO", "bpm": 128.0, "seconds": 240}
SWATCHES = {"lime": "#ff9a1c", "orange": "#ff4605", "silver": "#bbd6f3", "tin": "#4a6396", "pip": "#fffdd4"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    floor = (y < 0) & ~g.post
    roof = (y > 0) & ~g.post
    # Unroll the dance floor. Zero is at the centre of the crowd rail.
    row = (np.arctan2(x, z) * (2 / np.pi)).astype(np.float32)
    poles = []
    for sign in (-1, 1):
        ix = np.flatnonzero(g.post & (x*sign > 0))
        face = np.where(z[ix] > .72, 1., .59 if sign == 1 else .32).astype(np.float32)
        poles.append((ix, g.up[ix].astype(np.float32), face, g.lane[ix] > .56))
    lo, hi = np.flatnonzero(floor), np.flatnonzero(roof)
    return dict(score=Score(), lead=Hero("lead", 315, 940), bass=Hero("bass", 50, 210),
                poles=poles, lo=lo, hi=hi, row=row[lo], sky=row[hi], x=x[hi], front=z[hi] > .72,
                head=(np.floor(row[lo] * 35) * 1.74 + g.lane[lo] * 5).astype(np.float32),
                near=z[lo] > .72, rail=(g.lane[lo] > .69) | (g.grain[lo] > .81),
                studs=np.cos(row[hi]*51), run=0., count=0, kick=5., clap=5., calls=[],
                foot=0., spring=0., side=1, origin=0)


def paint(rgb, ix, a, b, d, tone_a, tone_b, tone_d):
    for j in range(3):
        rgb[ix,j] = a*tone_a[j] + b*tone_b[j] + d*tone_d[j]


def render(f, rgb):
    st, c = f.state, f.colour
    h, bass = st["lead"], st["bass"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    bass.hear(f.audio, e, f.dt, s.span)
    if f.discontinuity:
        st.update(run=0., count=0, kick=5., clap=5., calls=[], foot=0., spring=0., origin=0)
    if s.drop:
        st.update(origin=e.beats, count=0, calls=[])
    st["run"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"] + dt
    st["clap"] = 0. if e.snap else st["clap"] + dt
    if bass.note:
        st["foot"] = 1.
        st["side"] *= -1
    st["foot"] *= np.exp(-dt * 2.5)
    st["spring"] += (e.rumble - st["spring"]) * (1 - np.exp(-dt * 7))
    beat = e.beats - st["origin"]
    block = (beat // 8) % 4
    scene = (s.scene + max(0, s.drops - 1)) % 4
    playing = max(s.drive, min(1., max(0., (12 - s.since) / 3)))
    rise = min(1., max(0., s.togo / 8))
    drive = playing * (.35 + .65 * rise)
    hot = min(1., max(0., (10 - s.since) / 2))
    alive = min(1., 3.5 * f.energy)
    x, sky, front, row = st["x"], st["sky"], st["front"], st["row"]
    t, k, snap = st["run"], st["kick"], st["clap"]
    if h.note:
        who = (st["count"] // 3 + scene) % 2
        st["calls"] = st["calls"][-4:] + [[who, st["count"] % 3, h.pitch, 0.]]
        st["count"] += 1

    # The crowd jumps in clumps. The bass pushes a second row up the poles.
    sway = np.sin(row * 7 - t * 1.57 * (1 if block < 2 else -1))
    heads = np.sin(st["head"] + 2.4 * t + 1.7 * sway)
    sea = (.38 + .40 * drive + .12 * hot + .15 * sway + .18 * e.thump) > (.5 + .5 * heads)
    lit = sea & (st["near"] | st["rail"])
    crowd = lit.astype(np.float32) * (.23 + .18 * drive + .22 * e.thump + .17 * hot)
    crowd[~st["near"]] *= .56
    high = .05 + drive * (.11 * st["spring"] + .12 * st["foot"])
    floor_colour = []
    base = alive * s.light * (.36 + .64 * rise) * (1 - .18 * h.shine)
    voice = alive * s.hero_light
    flying = []
    # They miss on successive eights, then squeeze together at the middle.
    slide = min(1., s.since / (1.8 if s.drops == 1 else 1.2))
    down = s.since < 32 and s.drops > 0
    together = down and (block == 3 or (s.drops > 1 and block == 1))
    travel = max(0., s.since - 1.2)
    dist = .50 * np.cos(travel * np.pi / 4) if down else .49
    if block == 2 and down:
        dist = .76 * np.cos(travel * np.pi / 2)
    if together:
        dist = .105 + .05 * e.thump
    for j, ink in enumerate(("lime", "orange")):
        sign = 2 * j - 1
        accent = st["side"] == sign
        rim = np.zeros_like(row)
        if down:
            gap = np.abs(row - dist * sign - (.08 if block == 1 and not together else 0))
            hole = .105 + .055 * e.thump + .045 * hot
            crowd[gap < hole] = 0
            rim[(gap < hole + .065) & (gap > hole - .026)] = .86 + .31 * st["foot"]
            if together:
                rim[gap < .085] = 1. + h.level
        floor_colour.append(rim)
        ix, u, face, rail = st["poles"][j]
        top = .84 - .07 * j + .06 * np.sin(.8 * t + j)
        if down:
            top *= (1 - slide)**1.65
            if slide >= 1:
                top = .08 + (.19 if together else .08) + .27 * st["spring"] + .09 * accent
        else:
            top *= .24 + .76 * min(1., t / (9 + j * 4))
        width = .060 + .031 * drive + .023 * hot
        gap = np.abs(u - top)
        sleeve = (gap < width).astype(np.float32) * (.79 + .22 * accent + .32 * hot)
        white = (gap < .024).astype(np.float32) * (.54 + .45 * h.level)
        # On the slide the kick parts the floor instead, leaving the pole free.
        if k < .86 and not (down and slide < 1):
            lift = 1 - (1 - k)**2
            centre = (.88 if scene in (1, 3) or accent else .61) * lift
            if scene == 2 and j:
                centre = 1 - centre
            sleeve[np.abs(u - centre) < .089 + .035 * hot] += (1 - k) * drive * 1.18
        sleeve[rail & (u < top) & (u > top - .26)] += .26 * drive + .31 * hot
        tin = (u < high).astype(np.float32) * (.52 + .46 * bass.level)
        white[(u < high) & (u > high - .053)] += .35 + .65 * st["foot"]
        sleeve *= face * base
        white *= face * base
        tin *= face * base
        # Three whistle positions per caller. Each pip flies across the roof.
        flight = np.zeros_like(sky)
        for who, number, pitch, age in st["calls"]:
            if who != j:
                continue
            at = .9 - .19 * number - .12 * (1 - pitch)
            level = 1 - age / 1.65
            sleeve[(face == 1) & (np.abs(u - at) < .062)] += level * 1.47 * voice
            flight[front & (np.abs(sign*x - (.93 - age * (1.6 + pitch))) < .15)] += level * voice
        flying.append(flight)
        paint(rgb, ix, white, sleeve, tin, c["pip"], c[ink], c["tin"])
    paint(rgb, st["lo"], crowd, *floor_colour, c["silver"]*base, c["lime"]*base, c["orange"]*base)

    # Clap splits an arch from centre to the two lamps. Hats pick out its studs.
    roof_d = np.abs(sky) if block % 2 == 0 else np.abs(np.abs(sky) - .5)
    arch = np.abs(roof_d - 1.85 * snap) < .15 + .048 * hot
    light = arch.astype(np.float32) * drive * max(0., 1. - .87 * snap)
    hat = e.air * max(0., 1 - 5 * abs(f.audio.beat - .5))
    light[(st["studs"] * (1 - 2*(beat % 2))) > .21] += hat * (.36 + .64 * drive)
    if hot:
        light[(np.abs(sky) < .82) & (np.abs(sky) > .31)] += hot * .39
    paint(rgb, st["hi"], light, *flying, c["silver"]*base, c["lime"]*1.42, c["orange"]*1.42)
    st["calls"] = [[a, b, p, age + dt] for a, b, p, age in st["calls"] if age + dt < 1.65]
