"""A cauldron that gets out of hand. Three things live in it. The growling bass is the BUBBLES: every
growl blows a purple bubble on a corner of the frame, which bloats while the note lasts and bursts into
pink spit when the next one comes. The kick feeds the SLIME: acid green globs that climb the posts the
wrong way, against gravity, and creep in along the rim until they meet. And every eight bars there's a
CACKLE: two slanted orange eyes and a gappy grin that jump round a corner with each ha, ha, ha.

The intro is a black pot with one creeping strand and a few beads. In the verses the slime sinks back to
one post while one huge thin bubble rises and another sinks, glowing green where they pass through each other.
On the first drop one monster bubble swells out of the pot in four jerks and tears apart. On the second
the pot is tipped: a hard-edged flood slops from side to side with holes in it, then thins to a sheet
that swings round. On the third two bubbles grow from opposite corners and the frame burns only where
they overlap, and after that the brew has turned: pink slime pours down from the rim, the bubbles green.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Hella Wicked", "artist": "Smigonaut", "bpm": 184, "seconds": 153}
SWATCHES = {"slime": "#6cff00", "moss": "#0b6a12", "purple": "#7a10ff", "spit": "#ff5fe0", "bile": "#e6ff50",
            "eye": "#ff6a00"}
# Each growl takes the next corner: low, across, high, back, so it never just runs round
SPOTS = (0, 7, 5, 2, 3, 4, 6, 1)


def setup(cube):
    at, xyz = Place(cube), np.asarray(cube.xyz, np.float32)
    # How far slime has to crawl to get here: up a post is 0 to 1, then in along the rim to 1.5
    x, z, y = xyz[:, 0], xyz[:, 2], at.up
    side_in = (1.3 - np.minimum(np.abs(x), np.abs(z))) / 2.6
    crawl = np.where(side_in < 0.07, y, np.where(y > 0.5, 1 + side_in, 9.0)).astype(np.float32)
    # The other way, once it boils over: down a post, then out across the floor
    pour = np.where(side_in < 0.07, 1 - y, np.where(y < 0.5, 1 + side_in, 9.0)).astype(np.float32)
    # Spit: hard little cells about a hand wide, each with its own luck
    cell = np.floor(xyz / 0.13).astype(int)
    luck = np.modf(np.abs(np.sin(cell @ np.array([12.99, 78.23, 37.72])) * 43758.5))[0].astype(np.float32)
    # Four faces that can grin: how far across and out of the face each light is
    faces = []
    for wide, out in ((x, z), (z, x), (x, -z), (z, -x)):
        on, a = out > 1.12, np.abs(wide) / 1.3
        curve = y - (0.02 + 0.46 * a**3)
        mouth = on * (np.abs(curve) < 0.13) * (y < 0.55)
        teeth = np.where(a > 0.88, np.modf(y * 9)[0], np.modf(a * 5.0 + 0.25)[0]) < 0.62
        eye = on * (a > 0.42) * (np.abs(y - (0.80 + 0.17 * a)) < 0.085)
        faces.append(((mouth & teeth).astype(np.float32), eye.astype(np.float32)))
    # The lights a bubble on each corner can touch, and how far off they are
    near = [(i, (at.gaps[i, k] * 2.6).astype(np.float32), (8 * xyz[i, 1] + 6 * xyz[i, 0]).astype(np.float32))
            for k in range(8) for i in [np.flatnonzero(at.gaps[:, k] < 0.75)]]
    return {"near": near, "hero": Hero("bass", 60, 260), "score": Score(), "at": at, "xyz": xyz, "crawl": crawl, "pour": pour,
            "luck": luck, "faces": faces, "bubbles": [], "spit": [], "spot": 0, "wait": 0.0,
            "tongue": np.array([0.25, 0.0, 0.1, 0.0]), "ooze": 0.0, "stir": 0.0, "ha": 0.0, "side": 0,
            "float": 0.0, "surge": np.zeros(4), "swell": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    nth = s.drops
    ear, beats = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["bubbles"].clear(), st["spit"].clear()
        st["ha"], st["tongue"][:] = 0.0, (0.25, 0, 0.1, 0)
    wild = s.storm
    scene = int(s.scene + max(0, nth - 1) + (nth % 3 == 0)) % 4 if nth else 0
    spoilt = nth > 0 and nth % 3 == 0  # the last act: colours and gravity swap over
    slime, dark, skin_ink, belly = c["slime"], c["moss"], c["spit"] * 0.7 + c["purple"] * 0.6, c["purple"]
    crawl = st["crawl"]
    if spoilt:
        slime, dark, skin_ink, belly = c["spit"], c["purple"], c["bile"], c["slime"] * 0.7
        crawl = st["pour"]
    intro = nth == 0 and wild < 0.45
    calm = (1 - s.drive) * min(1.0, s.calm / 4)
    beat16 = (ear.beats - s._began) % 32
    # Between choruses the storm sits near half: the slime sinks and the ghosts come out
    verse = float(np.clip((0.75 - wild) / 0.12, 0, 1)) * (nth > 0 and s.since > 20)
    laughing = s.since > 16 and beat16 >= 28 and s.drive > 0.5 and nth > 0
    st["ha"] += ((1.0 if laughing else 0.0) - st["ha"]) * (1 - np.exp(-beats / 0.12))
    ha = st["ha"]
    opening = s.since < 8

    # --- slime: a kick shoves one strand up, and it sags when nobody feeds it ---------------
    st["surge"] *= np.exp(-beats / 0.5)
    if ear.beat and s.drive > 0.3 or ear.beat and intro:
        n = (ear.beats * 3) % 4
        n = 0 if intro and s.opened < 16 else n
        st["tongue"][n] += (0.10 if intro else 0.75) * (1 if not f.reverse else -1)
        st["surge"][n] = 1.0
    top = 0.75 if intro else 0.35 + 1.2 * s.drive
    st["tongue"] += (np.minimum(st["tongue"], top) - st["tongue"]) * (1 - np.exp(-beats / 1.5))
    st["tongue"] = np.clip(st["tongue"] - beats * (0.035 if s.drive > 0.5 else 0.03), 0.06, 1.55)
    st["ooze"] += beats * (0.05 + 0.16 * s.drive)
    # One post always starves and its neighbour stays short, so it never lines the whole rim
    starved = scene % 4
    cap = np.full(4, 1.55)
    if not intro:
        cap[starved], cap[(starved + 1) % 4] = 0.10, 0.80
        cap[(starved + 2) % 4] -= 1.45 * verse
        cap[(starved + 1) % 4] -= 0.70 * verse
    reach = np.minimum(st["tongue"], cap)[g.quarter]
    under = reach - crawl
    body = (under > 0) * (under < 1.0)
    # Globs, not a bar: fat drops with black between them, crawling upward and stretching at the top
    phase = np.modf(np.abs(crawl * 3.2 - st["ooze"] * 2 + g.quarter * 0.37 + 40))[0]
    glob = (phase < 0.30 + 0.24 * np.clip(1 - under, 0, 1)) * body
    head = (np.abs(under - 0.05) < 0.08 + 0.06 * st["surge"][g.quarter]).astype(np.float32)
    much = alive * (0.55 if intro else 0.5 + 0.3 * s.drive) * (1 - 0.8 * ha)
    if scene == 2 and not opening:
        much *= 0.35  # the stirring has the floor
    rgb += (dark * 0.35 + slime * 0.75)[None] * (glob * much)[:, None]
    rgb += slime * (head * much * (0.75 + 0.9 * st["surge"][g.quarter]))[:, None]
    # The pot itself: slime lapping round the floor square, higher where the next bubble is coming
    if not intro:
        lap = 0.035 + (0.05 + 0.07 * ear.thump) * (0.5 + 0.5 * np.sin(2 * np.pi * (3 * g.around - st["ooze"])))
        brew = (g.up < lap) * (np.modf(g.around * 9 + st["ooze"] * 2 + 40)[0] < 0.62)
        rgb += (slime * 0.75 + dark * 0.2) * (brew * much * (1 - 0.8 * verse) * (0.6 + 0.7 * ear.rumble))[:, None]
    # Beads spit off the hats and race up the last stretch
    if not opening:
        bead = np.abs(np.modf(g.up - st["ooze"] * 3 + g.lane * 7 + 40)[0] - 0.5) < 0.022
        rgb += c["bile"] * (bead * g.post * (g.lane < 0.35) * alive * (0.25 + 0.6 * ear.air) * (1 - ha))[:, None]

    # --- the stirring: a tilted ring of slime turning in the pot --------------------------------
    st["stir"] += beats * (np.pi / 8) * (-1 if f.reverse else 1) * (1.0 + 0.5 * ear.rumble)
    tipping = nth % 3 == 2 and s.since < 16
    if tipping and s.since < 8:
        flood(rgb, st, g, c, s.since, ear.thump)
    elif (scene == 2 and wild > 0.3 or tipping) and nth:
        if tipping:
            rgb *= 0.2
        tilt = 0.8 if tipping else 0.55 + 0.15 * ear.thump
        p = turned(xyz, st["stir"], tilt, 0, (0, -0.15 + 0.12 * ear.thump, 0))
        sheet, fade = p[:, 1], alive * (1 - ha) * max(wild, tipping)
        rgb += c["slime"] * (inside(np.abs(sheet) - (0.26 if tipping else 0.15)) * 1.4 * fade)[:, None]
        drips = (sheet < -0.15) * (sheet > -0.12 - 0.95 * np.square(g.lane)) * (g.lane > 0.35)
        rgb += c["moss"] * (drips * 0.9 * fade)[:, None]

    # --- the breakdown: two huge thin bubbles float up through the dark --------------------------
    st["float"] += beats / 24
    hush = np.clip((s.togo - 14) / 8, 0, 1)  # they're gone well before the chorus, so it lands out of the dark
    ghost = max(calm, verse * hush) * (0.0 if opening else 1.0)
    if ghost > 0.02:
        meet, skins = verse > calm, []
        for i, (a, b) in enumerate(((-0.8, 0.9), (0.9, -0.8))):
            rise = (st["float"] + 0.5 * i) % 1.0
            if meet:  # one up, one down, through each other
                rise, a, b = (st["float"] % 1.0 if i == 0 else 1 - st["float"] % 1.0), a * 0.5, b * 0.5
            wob = 0.07 * np.sin(2.6 * f.t + 5 * xyz[:, 1] + 2 * i)
            d = ball(xyz - np.array([a, -2.6 + 5.2 * rise, b], np.float32), 1.88 if meet else 0.75 + 0.55 * rise) + wob
            ink = c["purple"] if i else c["spit"] * 0.6 + c["purple"] * 0.4
            rgb += ink * (skin(d, 0.13) * (0.8 if meet else 1.2) * ghost * alive * (1 - ha))[:, None]
            skins.append(d)
        if meet:
            rgb += c["slime"] * (inside(np.maximum(*skins)) * 0.5 * ghost * alive * (1 - ha))[:, None]

    # --- drops -----------------------------------------------------------------------------------
    if s.since < 8 and nth % 3 == 1:
        # One monster out of the pot, in four jerks, and then it tears
        step, part = int(min(s.since, 3.99)), min(s.since, 3.99) % 1
        r = 1.35 + 0.48 * (step + min(1.0, part * 4)) if s.since < 4 else 3.3
        d = ball(xyz - np.array([0, -1.3, 0], np.float32), r) + 0.08 * np.sin(9 * g.around * 6.283 + step)
        if s.since < 4:
            rgb *= 0.35
            rgb += c["purple"] * (inside(np.abs(d + 0.28) - 0.28) * 1.1)[:, None]
            rgb += c["spit"] * (skin(d, 0.16) * (1.5 - 0.5 * part))[:, None]
            rgb += c["slime"] * ((d < -0.56) * (st["luck"] > 0.65) * 1.0)[:, None]
        else:
            rags(rgb, st, g, c, s.since - 4)
    elif s.since < 8 and nth % 3 == 0 and nth:
        # Two bubbles from opposite corners. Dark skins, and a fire where they share the frame
        # They slam together on the drop and every other beat after, on the other diagonal each time
        blow = s.since % 2
        r = 2.96 + 0.44 * np.exp(-max(0.0, blow - 0.5) / 0.45)
        a, b = (ball(xyz - f.cube.corner_xyz[i], r) for i in (((0, 7), (5, 2), (3, 4), (6, 1))[int(s.since / 2) % 4]))
        rgb *= 0.08
        rgb += c["bile"] * (inside(np.maximum(a, b)) * 1.25)[:, None]
        edge = np.maximum(skin(a, 0.17), skin(b, 0.17))[:, None]
        rgb *= 1 - edge
        rgb += (c["purple"] * 0.8 + c["spit"] * 0.5) * edge

    rgb *= 1 - 0.45 * h.shine * wild * (not opening)  # a drop doesn't step aside for anyone
    rgb *= s.light

    # --- the cackle: it jumps round the corner with every ha ------------------------------------
    if ear.beat:
        st["side"] += 1
    if ha > 0.02:
        # The face behind grins too, so there's always one looking at you
        mouth, eye = (np.maximum(p, q) for p, q in zip(st["faces"][st["side"] % 2], st["faces"][st["side"] % 2 + 2]))
        shake = 0.55 + 0.45 * np.cos(np.pi * f.audio.beat)
        rgb *= 1 - 0.75 * ha
        rgb += c["bile"] * (mouth * ha * (0.6 + 0.5 * shake))[:, None]
        rgb += c["eye"] * (eye * ha * 1.3)[:, None]

    # --- the hero: bubbles ------------------------------------------------------------------------
    st["wait"] -= beats
    quiet = opening or ha > 0.5
    if h.note and st["wait"] <= 0 and alive > 0.2 and not quiet:
        st["wait"] = 0.9 if wild > 0.4 else 1.8
        pair = 2 if wild > 0.5 and verse < 0.5 and scene in (1, 3) else 1
        burst(st, pair if wild > 0.4 and verse < 0.5 else 0)
        st["spot"] = (st["spot"] + 1) % 8
        corner = SPOTS[st["spot"]]
        st["bubbles"].append([corner, 0.12, 0.0, 0.55 + 0.45 * h.pitch])
        if pair == 2:  # double, double: its twin on the far corner
            st["bubbles"].append([7 - corner, 0.12, 0.0, 0.55 + 0.45 * h.pitch])
    if quiet and st["bubbles"]:
        burst(st)
    size = (0.55 if intro else 0.82 + 0.2 * (scene == 3) - 0.25 * verse) * f.size
    for one in st["bubbles"]:
        one[2] += beats
        one[1] += (size * one[3] * (0.75 + 0.45 * h.level) - one[1]) * (1 - np.exp(-beats / 0.22))
        idx, gap, ripple = st["near"][one[0]]
        d = gap - float(one[1]) + 0.035 * np.sin(ripple + 9 * f.t)
        glow = alive * s.hero_light * max(0.0, 1 - max(0.0, one[2] - 3) / 2) * (0.55 + 0.45 * h.level)
        inner = inside(d)
        spot = rgb[idx] * (1 - inner * min(1.0, glow))[:, None]  # it pushes the slime out of the way
        spot += belly * (inner * 0.8 * glow)[:, None]
        spot += skin_ink * (skin(d, 0.13) * 1.6 * glow)[:, None]
        rgb[idx] = spot
    st["bubbles"] = [one for one in st["bubbles"] if one[2] < 5]
    for one in st["spit"]:
        one[2] += beats
        idx, gap, _ = st["near"][one[0]]
        d = gap - one[1] - 0.75 * (1 - np.exp(-one[2] / 0.35))
        drops = (np.abs(d + 0.05) < 0.14) * (st["luck"][idx] > 0.55)
        rgb[idx] += (c["bile"] if spoilt else c["spit"]) * (drops * 1.2 * np.exp(-one[2] / 0.45) * alive * s.hero_light)[:, None]
    st["spit"] = [one for one in st["spit"] if one[2] < 1.4]


def burst(st, keep=0):
    """Pop all but the newest few."""
    cut = max(0, len(st["bubbles"]) - keep)
    st["spit"] = st["spit"][-3:] + [[one[0], one[1], 0.0] for one in st["bubbles"][:cut]]
    st["bubbles"] = st["bubbles"][cut:]


def rags(rgb, st, g, c, gone):
    """What's left of the monster: strips of skin that slide down the frame, each at its own pace."""
    lane = np.modf(g.lane * 7.31)[0]
    low = 1.05 - gone * (0.18 + 0.30 * lane)
    strip = (np.abs(g.up - low) < 0.15) * (lane > 0.25) * max(0.0, 1 - gone / 4)
    rgb += (c["spit"] * 0.8 + c["purple"] * 0.4) * (strip * 1.3)[:, None]


def flood(rgb, st, g, c, since, thump):
    """The pot goes over: a body of slime with a hard surface slops across the cube every two beats."""
    xyz = st["xyz"]
    turn = int(since / 2)
    ease = min(1.0, (since % 2) / 0.6) if turn else 1.0  # the first is there at once, on the beat
    ease = ease * ease * (3 - 2 * ease)

    def lean(k):
        way = k * np.pi + (k // 2) * np.pi / 2 + 0.5
        return np.array([np.cos(way), np.sin(way)]) * 0.95

    slope = lean(turn) * ease + lean(max(0, turn - 1)) * (1 - ease)
    high = xyz[:, 1] - xyz[:, 0] * slope[0] - xyz[:, 2] * slope[1] + 0.08 - 0.06 * thump
    d = (high / np.sqrt(1 + slope @ slope)).astype(np.float32)
    # Air trapped in it: round black holes with pink rims, climbing to the surface
    holes = np.full(len(d), 9.0, np.float32)
    for k in (0, 3, 5):
        at = np.array([1.3 if k & 1 else -1.3, -1.5 + 0.28 * since + 0.35 * k, 1.3 if k & 2 or k == 5 else -1.3], np.float32)
        holes = np.minimum(holes, ball(xyz - at, 0.42))
    wet = inside(d) * (1 - inside(holes))
    thick = 0.10 + 0.16 * np.exp(-max(0.0, since - 0.5) / 0.6)  # a great slab of it first, then a rim
    crest = inside(np.abs(d + thick) - thick)
    rgb *= 0.12
    rgb += c["slime"] * (wet * (1 - crest) * 0.9)[:, None]
    rgb += c["bile"] * (crest * 1.3)[:, None]
    rgb += c["spit"] * (skin(holes, 0.10) * inside(d) * (1 - crest))[:, None]
