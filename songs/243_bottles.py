"""A bottle bank at night. The four posts are bottles of green, amber and clear glass, and each note
of the tune blows across one: it fills with light up to the note's pitch, capped by a white surface.

Four ideas. GLASS: hard-edged colour, darkness between. LIQUID: one level line that sloshes and tips
when the drums go, as if the whole cube were a bottle being tilted until it's empty; amber dregs before
the first drop, then green glass with contour lines deep under the surface. BANK: bottles fall through the
slots and pile up, two huge bottles clink and light where they cross, and one spins until it points at a
post, which fills. DROPS: each one breaks a bottle its own way. A smash from one corner; a cork that flies
round the roof ahead of a burst of foam; a slam of two huge bottles; shards thrown up off the floor; and
two smashes at once, green and amber from opposite corners, that meet in clear glass.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, tube, turned

API = 1
SONG = {"title": "Bottles", "artist": "FD", "bpm": 172.0, "seconds": 344}
SWATCHES = {"green": "#00c02c", "amber": "#ff6a00", "clear": "#a8f4ff", "glint": "#ffffff"}
KNOBS = {"notes": Knob(1.0, 0.3, 1.4), "slosh": Knob(1.0, 0, 2)}
PADS = {"smash": Pad("fire", "green"), "clink": Pad("hold", "clear")}
SHARDS = 26
SMASH, FALL, CLINK, SPIN, CORK = range(5)
# How each chorus goes, eight bars at a time. The first of each is its drop
SHOWS = ((SMASH, FALL, CLINK, SPIN), (CORK, SPIN, SMASH), (CLINK, FALL, CORK, SPIN),
         (SMASH, SPIN, CORK, FALL), (SMASH, CLINK, CORK, FALL))
TALL = 0.2  # a bottle in the bank, as a share of a post


def setup(cube):
    at = Place(cube)
    homes = cube.corner_xyz[cube.rng.integers(0, 8, (5, SHARDS))].copy()
    slide = cube.rng.integers(0, 3, (5, SHARDS))
    a, b = np.ogrid[:5, :SHARDS]
    homes[a, b, slide] = cube.rng.uniform(-1.3, 1.3, (5, SHARDS))  # each one starts on an edge
    roof = [int(np.argmax([(q == int(np.arctan2(z, x) / (np.pi / 2) % 4)) * (y > 0) for x, y, z in cube.corner_xyz]))
            for q in range(4)]
    return {"hero": Hero("lead", 330, 850), "score": Score(), "at": at,
            "homes": homes.astype(np.float32), "home": homes[0].astype(np.float32), "roof": roof, "wild": cube.rng.normal(0, 1, (SHARDS, 3)).astype(np.float32),
            "tint": cube.rng.integers(0, 3, SHARDS), "xyz": cube.xyz.astype(np.float32),
            "sq": np.square(cube.xyz).sum(axis=1).astype(np.float32),
            "pillar": at.post | at.corner, "burst": 99.0, "from": 0, "rise": False, "pair": False, "bursts": 0, "guard": 99.0,
            "notes": [], "place": 0, "tip": 0.0, "lean": 0.0, "gulp": 0.0, "clock": 0.0,
            "beat": 0, "drop_for": 9.0, "night": 0.0, "big": 0.0, "verse": True, "smashes": 0, "hit": 0.0}


def shatter(s, cube, age):
    """Which shard each light is in, and whether it's glass or the gap between."""
    hit = cube.corner_xyz[s["from"]]
    away = s["home"] - hit
    far = np.linalg.norm(away, axis=1)
    tint = s["tint"]
    if s["pair"]:  # two at once: green from here, amber from the far corner, clear where they meet
        back = s["home"] + hit
        other = np.linalg.norm(back, axis=1)
        tint = np.where(np.abs(far - other) < 0.55, 2, (other < far).astype(int))
        away = np.where((other < far)[:, None], back, away)
        far = np.minimum(far, other)
    elif s["rise"]:  # off the floor: clear glass, with amber among it
        far = (s["home"][:, 1] + 1.3) * 0.9
        tint = np.where(s["wild"][:, 0] > 0, 1, 2)
    loose = np.maximum(0, age - far * 0.06)  # the crack takes an instant to cross
    fly = away / (np.linalg.norm(away, axis=1)[:, None] + 0.3) * 0.09 + 0.06 * s["wild"]
    seeds = s["home"] + fly * loose[:, None]
    seeds[:, 1] += (0.018 if s["rise"] else -0.018) * loose**2
    seeds = seeds.astype(np.float32)
    gap = s["sq"][:, None] - 2 * (s["xyz"] @ seeds.T) + np.square(seeds).sum(axis=1)
    which = gap.argmin(axis=1)
    size = 0.44 * np.exp(-loose / 16) + 0.08
    near = np.sqrt(np.maximum(gap[np.arange(cube.n), which], 0))
    edge = size[which] - near
    lit = np.clip(edge * 40, 0, 1) * (age > far[which] * 0.06)
    rim = lit * np.clip(1 - edge / 0.07, 0, 1)
    return which, lit, rim, loose[which], tint[which]


def render(f, rgb):
    st, k, c, cube = f.state, f.knob, f.colour, f.cube
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["notes"].clear()
        st.update(burst=99.0, tip=0.0, night=0.0, drop_for=9.0, guard=99.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    glass = np.stack((c["green"], c["amber"], c["clear"]))
    st["clock"] += beats * way
    st["drop_for"] += beats
    st["burst"] += beats
    st["gulp"] = 1.0 if ear.beat else st["gulp"] * np.exp(-beats / 0.4)
    if ear.beat:
        st["beat"] += 1
        st["drop_for"] = 0.0
    # The drums here are sparse, so a chorus the deck knows about counts even when they thin out
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus" and f.energy > 0.15)
    late = chorus and st["verse"] and f.audio.beat < 0.4
    st["guard"] += beats
    st["hit"] += beats
    if ear.beat:
        st["hit"] += 0.3 * (round(st["hit"]) - st["hit"])  # stay on the beat that's heard
    land = bool(s.drop or late) and st["guard"] > 16
    if land:
        st["verse"], st["big"], st["hit"], st["guard"] = False, 1.0, 0.0, 0.0
        st["smashes"] += 1
    elif song and not chorus:
        st["verse"] = True
    want = max(s.storm, float(chorus and s.calm < 16))
    st["big"] += (want - st["big"]) * (1 - np.exp(-beats / 2))
    storm = st["big"]
    act = max(0, st["smashes"] - 1) % 5
    now = max(0.0, st["hit"])
    show = SHOWS[act]
    scene = show[int(now // 32) % len(show)]
    if f.pad["smash"].pressed or scene == SMASH and (land or storm > .6 and ear.beat and st["burst"] > 7.5):
        st["bursts"] += 1
        st["burst"], st["rise"], st["pair"] = 0.1, act == 3, act == 4
        st["home"] = st["homes"][st["bursts"] % 5]
        st["from"] = int(cube.rng.choice([2, 3, 6, 7]))
    elif land:
        st["burst"] = 99.0

    # --- liquid: one level, cutting the whole frame. It tips further the longer the drums are gone
    st["night"] += ((s.drive < 0.5) - st["night"]) * (1 - np.exp(-beats / 2))
    goal = min(1.0, s.calm / 48) if s.drive < 0.5 else 0.0
    st["tip"] += (goal - st["tip"]) * (1 - np.exp(-beats / 4))
    calm = st["night"] * (1 - storm) * alive
    if calm > 0.02:
        t = st["clock"]
        roll = k["slosh"] * (0.16 * np.sin(t * np.pi / 8) + 0.95 * st["tip"] * np.sin(t * np.pi / 32))
        turn = t * np.pi / 64
        side = np.cos(turn) * g.x + np.sin(turn) * g.z
        depth = side * roll + 0.05 * np.sin(5 * side + t * np.pi / 2) - 0.1 - 0.35 * st["tip"] - g.y
        if st["smashes"]:  # the breakdown: green glass, and lines that go down and down
            for i, deep in enumerate((0.34, 0.66, 0.98)):
                deep += 0.06 * np.sin(t * np.pi / 8 - i)
                rgb += c["green"] * ((np.abs(depth - deep) < 0.055 - 0.012 * i) * (0.75 - 0.2 * i) * calm)[:, None]
            face = c["clear"]
        else:
            body = np.clip(depth * 30, 0, 1) * np.clip(1 - depth / 0.3, 0, 1)
            rgb += c["amber"] * (0.4 * body**2 * calm)[:, None]
            face = c["amber"]
        rgb += face * (np.clip(2 * skin(depth, 0.12), 0, 1) * calm)[:, None]
        # bubbles let go of the bottom and burst at the surface
        up = (t * 0.10 * (0.6 + 0.8 * g.lane) + g.lane * 7) % 1.0
        bubble = (np.abs(g.up - up) < 0.028) & g.post & (depth > 0) & (g.lane < 0.6)
        rgb += c["clear"] * (bubble * 0.9 * calm)[:, None]

    # --- the intro: a row of bottles by the wall. Each kick knocks one, more of them as it goes on
    bare = s.drive * (1 - storm) * alive
    if bare > 0.02:
        row = 1 + min(3, s.opened // 32)
        one = [0, 2, 1, 3][st["beat"] % row]
        mine = st["pillar"] & (g.quarter == one)
        level = 0.16 + 0.10 * ((st["beat"] * 3) % 5)
        base = mine & (g.up < level)
        rgb += glass[one % 3] * (base * bare * (0.15 + 0.85 * st["gulp"]))[:, None]
        rgb += c["glint"] * (mine * (np.abs(g.up - level - 0.02 * st["gulp"]) < 0.014) * bare)[:, None]
        if ear.snap:
            st["lean"] = 1.0
        # the snare is a cap flicked off along the top
        cap = np.abs(g.x * (1 if one % 2 else -1) - (1 - 2 * (1 - st["lean"]))) < 0.10
        rgb += c["clear"] * (cap * (g.up > 0.95) * ~g.post * st["lean"] ** 0.5 * bare)[:, None]
    st["lean"] = max(0.0, st["lean"] - beats)

    # --- the bank
    big = storm * alive
    if big > 0.02:
        if scene == FALL:  # bottles fall down the slots and pile up. Later on they fall upwards
            count = int(now) % 16
            high = 1 - g.up if act >= 2 else g.up
            for post in range(4):
                mine = st["pillar"] & (g.quarter == post)
                moving = count % 4 == post
                pile = min(5, 2 + count // 4 + (count % 4 >= post))
                ring = count >= 12 and moving  # the slots are full: each stack rings white in turn
                moving = moving and not ring
                slot = (high / TALL) % 1.0
                shape = (slot > 0.12) & (slot < 0.90)
                here = mine & shape & (high < TALL * (pile - moving) - 0.001)
                rgb += glass[(post + act) % 3] * (here * big * (0.55 + 0.45 * st["gulp"]))[:, None]
                if ring:
                    rgb += c["glint"] * (here * big * (1 - now % 1) ** 0.7)[:, None]
                if moving:
                    floor = TALL * (pile - 1)
                    y = floor + max(0.0, 1 - ((now % 1) / 0.7) ** 2) * (1 - floor)
                    fall = mine & (high > y + 0.02) & (high < y + TALL * 0.90)
                    rgb += (0.3 * glass[(post + act) % 3] + 0.7 * c["glint"]) * (fall * big)[:, None]
        elif scene == SPIN:  # spin the bottle: a fat end, a thin neck, slowing down to point at a post
            lap = (now % 8) / 8
            aim = (int(now // 8) * 3 + act) % 4
            angle = (aim * 0.25 + 0.125 - (1 - lap) ** 3 * 2.5) % 1.0
            off = (g.around - angle + 0.5) % 1.0 - 0.5
            neck = np.abs(off) < 0.035
            base = np.abs(np.abs(off) - 0.5) < 0.10
            tint = glass[aim % 3]
            rgb += tint * (base * big * (0.65 + 0.35 * st["gulp"]))[:, None]
            rgb += (0.5 * tint + 0.5 * c["glint"]) * (neck * big)[:, None]
            if lap > 0.6:  # it's chosen. That one fills to the brim
                brim = (lap - 0.6) / 0.35
                mine = st["pillar"] & (g.quarter == aim)
                rgb[mine] *= 0.2
                rgb += tint * (mine * (g.up < brim) * big)[:, None]
                rgb += c["glint"] * (mine * (np.abs(g.up - brim) < 0.025) * big)[:, None]
        elif scene == CORK:  # one bottle pops. The cork goes round the roof and drops, foam bursts out after it
            age, turn = now % 8, int(now // 8)
            who, way_round = (turn * 3 + act) % 4, 1 if turn % 2 else -1
            mine = st["pillar"] & (g.quarter == who)
            rgb += c["green"] * (mine * (g.up < 0.85 - 0.075 * age) * big)[:, None]
            far = 2.6 * g.gaps[:, st["roof"][who]]
            reach = 0.5 + 2.4 * min(1.0, age / 0.8) ** 0.6
            x, y, z = cube.xyz.T
            y = y + 0.10 * age
            froth = (np.sin(7 * x + 2 * y) + np.sin(8 * y + 3 * z + turn) + np.sin(9 * z - 4 * x)) * 0.5
            foam = np.clip((froth + 0.75 - 0.20 * age) * 9, 0, 1) * (far < reach)
            white = far < 1.55
            rgb += c["clear"] * (foam * white * big)[:, None]
            rgb += c["amber"] * (foam * ~white * big)[:, None]
            if age < 1.2:
                there = (who + 0.5) / 4 + way_round * 0.5 * age / 1.2
                cork = (np.abs((g.around - there + 0.5) % 1.0 - 0.5) < 0.035) & (g.up > 0.93)
            else:
                drop = age - 1.2
                y = 1 - 0.6 * drop**2 if drop < 1.29 else 0.35 * abs(np.sin((drop - 1.29) * np.pi / 1.5)) * np.exp(1.29 - drop)
                cork = st["pillar"] & (g.quarter == (who + 2) % 4) & (np.abs(g.up - max(y, 0.05)) < 0.05)
            rgb[cork] = (0.6 * c["amber"] + 0.4 * c["glint"]) * big
    if big > 0.02 and scene == CLINK or f.pad["clink"].held:  # two huge bottles swing together
        amount = max(big, float(f.pad["clink"].held))
        slam = float(np.exp(-max(0.0, now % 8 - 1.5) / 2)) if act == 2 else 0.0  # the third drop is these two hitting, again every two bars
        swing = np.abs(np.sin(now * np.pi / 4)) ** 0.7 * (1 - slam)
        yaw = now * np.pi / 32
        wide = max(0.95 * swing, 0.45 * slam)
        d = []
        for i in (-1, 1):
            p = turned(cube.xyz, yaw, 0.0, i * (0.5 + 0.25 * swing - 0.4 * slam),
                       (i * wide * np.cos(yaw), 0, i * wide * np.sin(yaw)))
            d.append(tube(p, 0.78 + 0.54 * slam))
        both = inside(np.maximum(d[0], d[1]))
        meet = np.abs(g.x * np.cos(yaw) + g.z * np.sin(yaw)) * 1.3
        both = np.maximum(both, (slam > 0.1) * (meet < 0.22 * slam))  # one hard line of clear glass where they hit
        clear_of = (slam < 0.1) | (meet > 0.42 * slam)
        for i, one, tint in zip((-1, 1), d, (c["green"], c["amber"])):
            # each is half full, and the drink rocks as they swing
            deep = 0.52 + 0.10 * i * np.sin(now * np.pi / 4) - g.up
            drink = inside(one) * (1 - both) * clear_of * (1 - slam) * amount
            rgb += tint * (drink * (deep > 0) * (0.6 + 0.3 * st["gulp"]))[:, None]
            rgb += c["clear"] * (drink * (np.abs(deep) < 0.02))[:, None]
            rgb += tint * ((0.95 * (1 - slam) * np.clip(2 * skin(one, 0.19), 0, 1) + (0.06 + 0.9 * slam) * inside(one)) * (1 - both) * clear_of * amount)[:, None]
        rgb += c["clear"] * (both * (0.15 + 0.85 * max((1 - swing) ** 2, slam)) * amount)[:, None]

    # --- the smash
    if st["burst"] < 9:
        which, lit, rim, loose, tint = shatter(st, cube, st["burst"])
        fade = np.clip((9 - st["burst"]) / 2, 0, 1) * (1.0 if scene == SMASH or st["burst"] < 4 else 0.6)
        glitter = np.sin(loose * 1.1 + st["wild"][which, 0] * 3) > -0.2  # a shard faces you or it doesn't
        twinkle = np.maximum(0.35 + 0.65 * glitter, np.clip(2.5 - loose, 0, 1))
        if st["burst"] < 4:
            rgb *= 0.1  # nothing else survives the hit
        rgb += glass[tint] * (lit * twinkle * fade * 1.25)[:, None]
        rgb += c["glint"] * (rim * np.exp(-loose / 1.2) * fade * 0.9)[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the tune: blow across a bottle. Pitch is how full it is
    if h.note:
        st["place"] = (st["place"] + (1 if h.pitch < 0.5 else 3)) % 4
        st["notes"] = st["notes"][-3:] + [[0.0, st["place"], 0.3 + 0.62 * float(np.clip(h.pitch, 0, 1))]]
    for one in st["notes"]:
        one[0] += 0.0 if h.on and one is st["notes"][-1] else beats
        glow = float(np.exp(-one[0] / 0.5))
        if glow < 0.03:
            continue
        mine = st["pillar"] & (g.quarter == one[1])
        full = mine & (g.up < one[2])
        top = mine & (np.abs(g.up - one[2]) < 0.03)
        power = glow * k["notes"] * alive * s.hero_light
        rgb[mine] *= 1 - glow  # its bottle is cut out of whatever else is going on
        # and the breath goes off along the roof to the next one
        puff = np.abs((g.around - (one[1] + 0.5) / 4 - 0.25 * one[0] + 0.5) % 1.0 - 0.5) < 0.022
        rgb[puff & (g.up > 0.93) & ~mine] += c["clear"] * min(1.0, 1.6 * power)
        rgb[full] += glass[one[1] % 3] * power
        rgb[top] += c["glint"] * power
