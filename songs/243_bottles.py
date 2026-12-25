"""A bottle bank at night. The four posts are bottles of green, amber and clear glass, and each note
of the tune blows across one: it fills with light up to the note's pitch, capped by a white surface.

Four ideas. GLASS: hard-edged colour, darkness between. LIQUID: one level line that sloshes and tips
when the drums go, as if the whole cube were a bottle being tilted until it's empty. SMASH: the drop
cracks the frame into shards from one corner, and they fly apart and fall. BANK: bottles fall through
the slots a beat at a time and pile up, two huge bottles clink and light where they cross, and one
lies down and spins until it points at a post. The second drop goes straight on to the clink, and its
shards fly up from the floor.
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
TALL = 0.2  # a bottle in the bank, as a share of a post


def setup(cube):
    at = Place(cube)
    home = cube.corner_xyz[cube.rng.integers(0, 8, SHARDS)].copy()
    slide = cube.rng.integers(0, 3, SHARDS)
    home[np.arange(SHARDS), slide] = cube.rng.uniform(-1.3, 1.3, SHARDS)  # each one starts on an edge
    return {"hero": Hero("lead", 330, 850), "score": Score(), "at": at,
            "home": home.astype(np.float32), "wild": cube.rng.normal(0, 1, (SHARDS, 3)).astype(np.float32),
            "tint": cube.rng.integers(0, 3, SHARDS), "sq": np.square(cube.xyz).sum(axis=1),
            "pillar": at.post | at.corner, "burst": 99.0, "from": 0, "rise": False,
            "notes": [], "place": 0, "tip": 0.0, "lean": 0.0, "gulp": 0.0, "clock": 0.0,
            "beat": 0, "drop_for": 9.0, "night": 0.0, "big": 0.0, "verse": True, "smashes": 0, "hit": 99.0, "began": 0}


def shatter(s, cube, age):
    """Which shard each light is in, and whether it's glass or the gap between."""
    hit = cube.corner_xyz[s["from"]]
    away = s["home"] - hit
    far = np.linalg.norm(away, axis=1)
    loose = np.maximum(0, age - far * 0.10)  # the crack takes half a beat to cross
    fly = away / (far[:, None] + 0.3) * 0.09 + 0.06 * s["wild"]
    seeds = s["home"] + fly * loose[:, None]
    seeds[:, 1] += (0.018 if s["rise"] else -0.018) * loose**2
    gap = s["sq"][:, None] - 2 * cube.xyz @ seeds.T.astype(cube.xyz.dtype) + np.square(seeds).sum(axis=1)
    which = gap.argmin(axis=1)
    size = 0.44 * np.exp(-loose / 9) + 0.08
    near = np.sqrt(np.maximum(gap[np.arange(cube.n), which], 0))
    edge = size[which] - near
    lit = np.clip(edge * 40, 0, 1) * (age > far[which] * 0.10)
    rim = lit * np.clip(1 - edge / 0.07, 0, 1)
    return which, lit, rim, loose[which]


def render(f, rgb):
    st, k, c, cube = f.state, f.knob, f.colour, f.cube
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["notes"].clear()
        st.update(burst=99.0, tip=0.0, night=0.0, drop_for=9.0)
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
    land = chorus and st["verse"] and (s.drop or f.audio.beat < 0.4) if song else s.drop
    if land:
        st["verse"], st["began"], st["big"] = False, st["beat"], 1.0
        st["smashes"] += 1
    elif song and not chorus:
        st["verse"] = True
    want = max(s.storm, float(chorus and s.calm < 16))
    st["big"] += (want - st["big"]) * (1 - np.exp(-beats / 2))
    storm = st["big"]
    second = st["smashes"] % 2 == 0 and st["smashes"] > 0
    scene = ((st["beat"] - st["began"]) // 32 + (2 if second else 0)) % 4
    if land:
        st["hit"] = 0.0
    st["hit"] += beats
    if land or f.pad["smash"].pressed or (storm > .6 and scene == 0 and ear.beat and st["burst"] > 7.5):
        st["burst"], st["rise"] = 0.0, second
        st["from"] = int(cube.rng.choice([1, 0, 4, 5] if second else [2, 3, 6, 7]))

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
        body = np.clip(depth * 30, 0, 1) * np.clip(1 - depth / 0.55, 0, 1)
        rgb += c["amber"] * (0.45 * body**2 * calm)[:, None]
        rgb += c["amber"] * (1.3 * skin(depth, 0.16) * calm)[:, None]
        # bubbles let go of the bottom and burst at the surface
        up = (t * 0.10 * (0.6 + 0.8 * g.lane) + g.lane * 7) % 1.0
        bubble = (np.abs(g.up - up) < 0.022) & g.post & (depth > 0) & (g.lane < 0.6)
        rgb += c["clear"] * (bubble * 0.8 * calm)[:, None]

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
        if scene == 1:  # bottles fall down the slots and pile up, four to a post, then get emptied
            count = st["beat"] % 16
            for post in range(4):
                mine = st["pillar"] & (g.quarter == post)
                pile = count // 4 + (count % 4 >= post)
                slot = (g.up / TALL) % 1.0
                shape = (slot > 0.10) & (slot < 0.92)
                here = mine & shape & (g.up < TALL * (pile - (count % 4 == post)))
                rgb += glass[post % 3] * (here * big * (0.6 + 0.35 * st["gulp"]))[:, None]
                if count % 4 == post:
                    floor = TALL * (pile - 1)
                    y = floor + max(0.0, 1 - (st["drop_for"] / 0.7) ** 2) * (1 - floor)
                    fall = mine & (g.up > y + 0.02) & (g.up < y + TALL * 0.92)
                    rgb += (0.6 * glass[post % 3] + 0.4 * c["glint"]) * (fall * big)[:, None]
        elif scene == 3:  # spin the bottle: a fat end, a thin neck, slowing down to point at a post
            lap = (st["clock"] % 8) / 8
            aim = (int(st["clock"] // 8) * 3) % 4
            angle = (aim * 0.25 + 0.125 - (1 - lap) ** 3 * 2.5) % 1.0
            off = (g.around - angle + 0.5) % 1.0 - 0.5
            neck = (np.abs(off) < 0.035) & (np.abs(g.y) < 1.1)
            base = np.abs(np.abs(off) - 0.5) < 0.085
            tint = glass[aim % 3]
            rgb += tint * (base * big * (0.65 + 0.35 * st["gulp"]))[:, None]
            rgb += (0.5 * tint + 0.5 * c["glint"]) * (neck * big)[:, None]
    if big > 0.02 and scene == 2 or f.pad["clink"].held:  # two huge bottles swing together
        amount = max(big, float(f.pad["clink"].held))
        swing = np.abs(np.sin(st["clock"] * np.pi / 4)) ** 0.7
        yaw = st["clock"] * np.pi / 32
        d = []
        for i in (-1, 1):
            p = turned(cube.xyz, yaw, 0.0, i * (0.5 + 0.25 * swing),
                       (i * 0.95 * swing * np.cos(yaw), 0, i * 0.95 * swing * np.sin(yaw)))
            d.append(tube(p, 0.78))
        both = inside(np.maximum(d[0], d[1]))
        for one, tint in zip(d, (c["green"], c["amber"])):
            rgb += tint * ((0.85 * skin(one, 0.13) + 0.10 * inside(one)) * (1 - both) * amount)[:, None]
        rgb += c["clear"] * (both * (0.15 + 0.85 * (1 - swing) ** 2) * amount)[:, None]

    # --- the smash
    if st["burst"] < 9:
        which, lit, rim, loose = shatter(st, cube, st["burst"])
        fade = np.clip((9 - st["burst"]) / 2, 0, 1) * (1.0 if scene == 0 or st["burst"] < 4 else 0.6)
        twinkle = 0.45 + 0.55 * np.abs(np.sin(loose * 1.1 + st["wild"][which, 0] * 3))
        if st["hit"] < 4:
            rgb *= 0.1  # nothing else survives the hit
        rgb += glass[st["tint"][which]] * (lit * twinkle * fade * 1.25)[:, None]
        rgb += c["glint"] * (rim * np.exp(-loose / 1.2) * fade * 0.9)[:, None]

    rgb *= (1 - 0.45 * h.shine) * s.light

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
        rgb[full] = rgb[full] * (1 - glow) + glass[one[1] % 3] * power
        rgb[top] += c["glint"] * power
