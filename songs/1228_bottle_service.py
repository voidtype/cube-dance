"""Taking the top off a bottle with a sabre. One post is the bottle, seen only by the light of the blade: a
long steel gleam slides up the dark green glass to the gold collar, taps it, and slides back. Each go is
slower, while candles creep in along the table towards it. The bass pushes bubbles up the two nearest glasses, with a spray of foil on the clap.

The drop is one clean stroke. The gold top flies off across the roof, tumbles down the far post, and a
stiff white jet follows it out. Then the night moves on every eight bars: the jet pumping round the roof
and dripping foam, a tower of glasses filled with pink one row a beat, bottles with sparklers carried from
post to post, and the sabre itself, a thin sheet of steel slicing through the whole frame. In a breakdown
the next bottle is brought to another post, and from the second drop the jet goes both ways.
"""
import numpy as np

from cube_dance.songkit import Hero, Score, skin, slab, turned

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "06 - Bottle Service", "artist": "", "bpm": 128.0, "seconds": 283}
SWATCHES = {"steel": "#b8dcff", "glass": "#00802e", "foil": "#ffab1a", "foam": "#fff6e4", "rose": "#ff2468",
            "candle": "#ff7a18", "label": "#ffe2a8"}
RING = [5, 4, 0, 1]  # posts in order round the cube
COLLAR = 0.70


def setup(cube):
    around = np.zeros(cube.n, np.float32)
    roof, floor = np.zeros(cube.n, bool), np.zeros(cube.n, bool)
    for i in range(4):
        for up, mask in ((0, floor), (2, roof)):
            idx, u = cube.route(RING[i] + up, RING[(i + 1) % 4] + up)
            around[idx] = i + u
            mask[idx] = True
    return {
        "hero": Hero("stab", 300, 1800), "score": Score(), "xyz": cube.xyz.astype(np.float32),
        "post": [cube.route(a, a + 2) for a in RING], "roof": np.flatnonzero(roof), "floor": np.flatnonzero(floor),
        "around": around, "grain": cube.rng.random(cube.n).astype(np.float32), "go": 0.0, "goes": 0, "bottle": 0,
        "tap": 0.0, "lean": 0.0, "pump": 0.0, "flow": 0.0, "clock": 0.0, "party": 0.0, "glint": 0.0, "cut": 9.0,
        "sheet": 0.0,
    }


def away(around, home):
    """Sides of the cube between here and a post, going round, from -2 to 2."""
    return (around - home + 2) % 4 - 2


def bottle(st, c, rgb, i, seen, much=1.0, whole=True):
    """Dark glass, a pale label and a gold top, as bright as ``seen`` says at each height."""
    idx, u = st["post"][i]
    glass = (u < COLLAR) & ~((u > 0.27) & (u < 0.42))
    paint = np.outer(glass * seen * 0.75, c["glass"]) + np.outer(((u > 0.27) & (u < 0.42)) * seen * 0.55, c["label"])
    if whole:
        paint += np.outer((u > COLLAR + 0.02) * seen, c["foil"])
    rgb[idx] += paint * much


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = min(f.dt / s.span, 0.5)
    alive = min(1.0, 0.35 + 3 * f.energy)
    if f.discontinuity:
        st.update(go=0.0, goes=0, lean=0.0, party=0.0, cut=9.0)
    if s.drop:
        st.update(cut=0.0, party=1.0, clock=0.0, goes=0, lean=0.0)
    st["cut"] = min(99.0, st["cut"] + beats)
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.6 * (round(st["clock"]) - st["clock"])
    going = s.storm > 0.5 and (s.drops > 0 or s.opened > 96)
    was = st["party"]
    st["party"] += (going - was) * (1 - np.exp(-beats / (0.1 if going else 0.8)))
    if was > 0.5 >= st["party"]:  # the next bottle comes out, to another post
        st["bottle"] = (st["bottle"] + 1) % 4
        st.update(go=0.0, goes=0, lean=0.0)
    party, home = st["party"], st["bottle"]
    st["pump"] = max(ear.thump, 1.0 if ear.kick else 0.0, st["pump"] * np.exp(-beats / 0.27))
    st["glint"] = 1.0 if h.note else st["glint"] * np.exp(-beats / 0.3)
    st["tap"] *= np.exp(-beats / 0.5)
    st["flow"] += beats * (0.35 + 0.5 * st["pump"])
    scene = s.scene % 4
    idx, u = st["post"][home]

    # --- the ritual ---
    if party < 0.95:
        quiet = 1 - party
        length = 4.0 * (1 + min(3, st["goes"]) * 0.5)
        before = st["go"]
        st["go"] += beats / length
        if before < 0.38 <= st["go"]:
            st["tap"] = 1.0
        if st["go"] >= 1:
            st["go"] -= 1
            st["goes"] += 1
            st["lean"] = min(1.0, st["lean"] + 0.17)
        k = st["go"]
        blade = COLLAR * (np.clip(k / 0.38, 0, 1) ** 1.6 if k < 0.52 else 0.5 + 0.5 * np.cos(np.pi * (k - 0.52) / 0.48))
        gap = blade - u
        steel = np.clip((0.055 - np.abs(gap)) / 0.008, 0, 1)
        shine = np.clip(1 - np.abs(gap) / 0.42, 0, 1) ** 1.5
        bottle(st, c, rgb, home, (0.10 + 0.75 * shine + 0.5 * st["tap"] * (u > COLLAR)) * quiet * alive)
        rgb[idx] += np.outer(steel * (0.85 + 0.5 * st["glint"]) * quiet * alive, c["steel"])
        # candles on the table lean in, and the kick lights the cloth between them and the bottle
        floor = st["floor"]
        d = np.abs(away(st["around"][floor], home))
        for j in range(3):
            there = (1.75 - 0.5 * j) * (1 - 0.72 * st["lean"]) + 0.12
            lit = np.clip((0.045 - np.abs(d - there)) / 0.008, 0, 1) * (s.opened >= 16 * j or st["goes"] > 2 * j)
            flick = 0.55 + 0.25 * np.sin(st["clock"] * (2.1 + j) + 2 * j)
            rgb[floor] += np.outer(lit * flick * quiet * alive, c["candle"])
        cloth = (d < 0.16 + 0.5 * st["lean"]) * st["pump"] * s.drive
        rgb[floor] += np.outer(cloth * 0.55 * quiet * alive, c["candle"])

    # --- the party ---
    if party > 0.05:
        much = party * alive
        roof = st["roof"]
        side = away(st["around"][roof], home)
        both = s.drops >= 2
        d = np.abs(side) if both else side % 4
        cut = st["cut"]
        if scene == 0:  # the jet: stiff at first, then it pumps
            reach = np.clip((cut - 0.2) * 1.6, 0, 2.0 if both else 3.0)
            packets = np.where((d * 1.5 - st["flow"] * 1.6) % 1.0 < 0.30 + 0.40 * st["pump"], 1.0, 0.10)
            stiff = np.clip((6 - cut) / 2, 0, 1)
            jet = (d < reach) * (stiff + (1 - stiff) * packets)
            rgb[roof] += np.outer(jet * much * (0.85 + 0.30 * st["pump"]), c["foam"])
            for i in range(4):  # foam drips off the roof
                p, v = st["post"][i]
                if i != home and cut > 3:
                    drop = (v + st["clock"] / 4 + 0.37 * i) % 1.0
                    rgb[p] += np.outer((drop < 0.10) * much * 0.55 * np.clip(cut - 3, 0, 1), c["foam"])
            seen = np.full(len(u), 0.22 + 0.45 * st["pump"], np.float32)
            bottle(st, c, rgb, home, seen, much, whole=False)
            bright = np.clip(1.6 - cut, 0, 1)  # the stroke, right up the glass and through the collar
            if bright > 0:
                rgb[idx] += np.outer((u < cut * 5) * bright, c["steel"])
        elif scene == 1:  # a tower of glasses, a row a beat, then drunk
            k = (st["clock"] + 4) % 16
            level = np.floor(k) / 11 if k < 12 else 1 - (k - 12) / 4
            for i in range(4):
                p, v = st["post"][i]
                row = v * 11
                cup = (row % 1.0) > 0.22
                top = np.abs(row - np.floor(level * 11) + 0.5) < 0.5
                rgb[p] += np.outer((v < level) * cup * much * (0.34 + 0.75 * top * st["pump"]), c["rose"])
                pour = (v > level) * (k < 12) * (((v * 3 + st["flow"] * 3) % 1.0) < 0.35) * (i == int(k) % 4)
                rgb[p] += np.outer(pour * much * 0.8, c["foam"])
            brim = np.clip((k - 10.5), 0, 1) * (k < 13)
            rgb[roof] += np.outer(brim * much * 0.55 * ((st["around"][roof] * 7 % 1) < 0.6), c["rose"])
        elif scene == 2:  # bottles with sparklers, carried round
            carried = int(st["clock"] // 4)
            for j in range(2 if both else 1):
                i = (home + carried + 2 * j) % 4
                p, v = st["post"][i]
                bottle(st, c, rgb, i, np.full(len(v), 0.45 + 0.4 * st["pump"], np.float32), much)
                a = np.abs(away(st["around"][roof], i))
                size = 0.42 + 0.5 * st["pump"]
                g = st["grain"][roof]
                spit = (a < size * (0.35 + 0.9 * g)) * ((g * 7 + st["clock"] * 1.5) % 1.0 < 0.55)
                rgb[roof] += np.outer(spit * much * 0.95, c["foil"]) + np.outer((a < 0.13) * much * 0.7, c["foam"])
                last = (i - 1) % 4  # and a wake of gold on the floor behind it
                fade = 1 - (st["clock"] % 4) / 4
                wake = away(st["around"][st["floor"]], last)
                rgb[st["floor"]] += np.outer((wake > 1 - fade) * (wake < 1) * much * 0.6, c["foil"])
        else:  # the sabre itself
            st["sheet"] += beats / 4
            k = st["sheet"] % 2
            ease = np.clip((k % 1) * 1.9, 0, 1)
            ease = ease * ease * (3 - 2 * ease)
            tilt = 0.62 if k < 1 else -0.62
            p = turned(st["xyz"], yaw=0.9 * np.floor(st["sheet"]), roll=tilt)
            p[:, 1] -= (1 - 2 * ease) * 2.0
            rgb += np.outer(skin(slab(p, 0.03), 0.07) * much, c["steel"])
            wake = np.clip(1 - p[:, 1] / 0.65, 0, 1) * (p[:, 1] > 0.05)
            rgb += np.outer(wake * wake * much * 0.30, c["rose"])
            bottle(st, c, rgb, home, np.full(len(u), 0.25 + 0.6 * st["pump"], np.float32), much, whole=False)
        # the gold top, over the roof and down the far post
        if 0.15 < cut < 6:
            at = (cut - 0.15) * 1.0
            tumble = 0.10 + 0.10 * abs(np.sin(np.pi * 1.5 * cut))
            if at < 2:
                rgb[roof] *= (np.abs(d - at) > tumble + 0.08)[:, None]
                rgb[roof] += np.outer(np.abs(d - at) < tumble, c["foil"]) * 1.2
            else:
                p, v = st["post"][(home + 2) % 4]
                fall = at - 2
                high = 1 - fall**2 / 2 if fall < 1.41 else 0.16 * abs(np.sin(np.pi * (fall - 1.41)))
                rgb[p] += np.outer(np.abs(v - high) < tumble * 0.7, c["foil"]) * np.clip(6 - cut, 0, 1)
    # Two flutes. A fresh kick forces gas through the stem, the bass sets
    # the height of the head and the fine bubbles pick out the high hats.
    if s.drive > 0.04:
        side = int(ear.beats // 8) % 2
        strength = s.drive * (1 - 0.48 * party)
        for i in (0, 1):
            p, v = st["post"][i]
            top = 0.28 + 0.33 * ear.rumble + 0.20 * st["pump"] + 0.14 * (i == side)
            gas = (v * (5 + i) - st["flow"] * (2 + (i == side))) % 1
            rising = (gas < 0.33 + 0.26 * ear.air) & (v < top)
            rgb[p] += np.outer(rising * strength * (0.25 + 0.58 * ear.air), c["foil"])
            rgb[p] += np.outer((abs(v - top) < 0.065) * strength * (0.32 + 0.6 * st["pump"]), c["foam"])
        roof = st["roof"]
        along = st["around"][roof]
        out = along if side else 1 - along
        spray = (along <= 1) & (out < ear.crack) & ((out * 8 % 1) < 0.7)
        rgb[roof] += np.outer(spray * strength * 0.9, c["rose"])
        table = st["floor"]
        ring = abs(away(st["around"][table], side))
        rgb[table] += np.outer((ring < 0.28 + 0.65 * ear.rumble) * strength * (0.2 + 0.64 * st["pump"]), c["glass"])
    rgb *= max(s.light, 0.0)
