"""A doo-wop corner, 1967 on one side of the street and 1998 on the other, like the split-screen video.

Four singers stand at the four posts: a pair of shoes on the floor rail, a suit up the post, a hat on the
top rail. They step in time, together, and snap their fingers. Whoever has the lead stands in the street
lamp, taller and gold, and every syllable leaves their mouth as a bead running along the top rail to the
next singer. When they stop for breath, somebody else takes the lead.
  Intro      one lamp and one singer. The others walk up one at a time.
  Verse      the lamp follows the lead, then one post becomes a barber pole, then the two sides of the
             street take turns.
  Chorus 1   the whole corner is a barber pole: a red, a cream and a blue ribbon unroll down round the
             dark cube and keep turning, while the singers walk round to each other's posts.
  Chorus 2   split screen: warm against cool either side of a black seam, poles turning opposite ways.
  Quiet      four-part harmony: four thin tilted lines, one each, spreading with the voice.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, cone, skin, turned

API = 1
SONG = {"title": "Doo Wop (That Thing)", "artist": "Ms. Lauryn Hill", "bpm": 99.9, "seconds": 320}
SWATCHES = {"lamp": "#ff8a1c", "gold": "#ffd070", "cream": "#fff0dc", "red": "#ff1024", "blue": "#1238ff",
            "rose": "#ff3a5c", "mint": "#00d8a8", "suit": "#3a20b0"}
KNOBS = {"voice": Knob(1.0, 0, 1.4), "pole": Knob(1.0, 0.2, 2.5), "step": Knob(1.0, 0, 1.6)}
PADS = {"pole": Pad("hold", "red"), "split": Pad("hold", "mint"), "pass": Pad("fire", "gold")}
STEPS = (0.0, 0.30, 0.0, -0.30)  # together, right, together, left


def setup(cube):
    x, y, z = (cube.xyz / np.abs(cube.xyz).max(axis=0)).T
    # Round the square, 0 to 4, with a post at each whole number
    sides = np.stack((z, -x, -z, x))
    side = sides.argmax(axis=0)
    ring = (side + 0.5 + np.stack((-x, -z, x, z))[side, np.arange(cube.n)] / 2) % 4
    posts = np.array([cube.xyz[np.abs((ring - q + 2) % 4 - 2) < 0.03][:, [0, 2]].mean(axis=0) for q in range(4)])
    flat = np.linalg.norm(cube.xyz[:, None, [0, 2]] - posts[None], axis=2)
    which = flat.argmin(axis=1)
    local = cube.xyz[:, [0, 2]] - posts[which]
    ring, up = ring.astype(np.float32), np.asarray(cube.xyz01[:, 1], np.float32)
    floor, roof = np.flatnonzero(up < 0.12), np.flatnonzero(up > 0.905)
    poles = [np.flatnonzero((flat.min(axis=1) < 0.24) & (which == q)) for q in range(4)]
    return {"hero": Hero("voice", 260, 1300), "score": Score(fade=False), 
            "ring": ring, "posts": posts, "down": (cube.xyz * np.array([1, -1, 1])).astype(np.float32), "warm": cube.xyz[:, 0] < 0,
            "seam": np.clip((np.abs(cube.xyz[:, 0]) - 0.16) / 0.04, 0, 1).astype(np.float32), "post": flat.min(axis=1) < 0.24, "up": up, "poles": poles,
            "wide_post": np.union1d(np.flatnonzero(flat.min(axis=1) < 0.24), np.flatnonzero(cube.posts)),
            "floor": floor, "roof": roof, "rails": (up < 0.12) | (up > 0.905),
            "twist": (np.arctan2(local[:, 1], local[:, 0]) / (2 * np.pi)).astype(np.float32),
            "lead": 0, "quiet": 0.0, "had": 0.0, "words": [], "turn": 0.0, "walk": np.arange(4.0), "home": 0,
            "step": 0.0, "dip": 0.0, "snap": 0.0, "aim": posts[0].copy(), "beats": 0, "tall": np.full(4, 0.4),
            "storm": 0.0, "calm": 0.0, "here": np.array([1.0, 0, 0, 0]), "spread": 0.2, "drift": 0.0}


def stripes(phase, colours, wide=0.2):
    """Three hard ribbons with dark between them."""
    p = (phase % 1.0) * 3
    n = p.astype(np.int32)
    lit = np.clip((wide * 1.5 - np.abs(p - n - 0.5)) / 0.05, 0, 1)
    return lit[:, None] * np.take(colours, n, axis=0, mode="clip")


def render(f, rgb):
    st, c, k, h = f.state, f.colour, f.knob, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, up, ring, post = s.ear, st["up"], st["ring"], st["post"]
    floor, roof, on_floor, on_roof = st["floor"], st["roof"], ring[st["floor"]], ring[st["roof"]]
    beats = f.dt / s.span * (0 if f.freeze else -1 if f.reverse else 1)
    n = abs(beats)
    if f.discontinuity:
        st["words"].clear()
        st.update(home=0, walk=np.arange(4.0), quiet=0.0, had=0.0)

    def ease(name, to, slow):  # slow in beats
        st[name] = st[name] + (to - st[name]) * (1 - np.exp(-n / slow))
        return st[name]

    alive = min(1.0, 4 * f.energy)
    if s.drop:
        st["storm"], st["calm"] = 1.0, 0.0  # it opens on the beat, not after it
    land = np.exp(-s.since / 3) if s.drops else 0.0
    storm = ease("storm", 1.0 if s.storm > 0.6 and s.drops or f.pad["pole"].held or f.pad["split"].held else 0.0, 0.5)
    calm = ease("calm", 1.0 if s.calm > 5 and storm < 0.5 else 0.0, 1.5)
    split = f.pad["split"].held or s.drops % 2 == 0 and not f.pad["pole"].held
    part = s.scene % 3
    warm, seam = st["warm"], st["seam"]

    # --- who's leading: pass it on after a breath, or when they've had it long enough
    st["rest"] = st["quiet"]  # how long the gap before this sound was
    st["quiet"] = 0.0 if h.on else st["quiet"] + n
    st["had"] += n
    if h.note and (st["rest"] > 0.6 or st["had"] > 12) and st["had"] > 4 or f.pad["pass"].pressed:
        there = 4 if s.opened >= 24 or s.drops else 1 + s.opened // 8
        st["lead"], st["had"] = (st["lead"] + 1) % there, 0.0
    lead = st["lead"]

    # --- the steps
    if ear.beat:
        st["beats"] += 1
        st["dip"] = 1.0
        if storm > 0.5 and st["beats"] % 8 == 4:
            st["home"] += 1
    if ear.snap:
        st["snap"] = 1.0
    st["dip"] *= np.exp(-n / 0.35)
    st["snap"] *= np.exp(-n / 0.3)
    ease("step", STEPS[st["beats"] % 4] * k["step"] * (1 - calm), 0.13)
    gap = np.arange(4) + st["home"] - st["walk"]
    st["walk"] = st["walk"] + np.clip(gap, -n / 2.5, n / 2.5)  # an edge in two and a half beats
    joined = 4 if s.drops or s.opened >= 24 else 1 + s.opened // 8
    st["here"] += ((np.arange(4) < joined) - st["here"]) * (1 - np.exp(-n / 1.0))
    where = st["walk"] + st["step"]
    suits = np.stack((c["rose"], c["suit"], c["suit"], c["mint"])) if not split else np.stack([c["suit"]] * 4)

    # --- the street lamp hangs over the middle and finds the lead
    spot = np.floor(st["walk"][lead] + 0.5).astype(int) % 4
    ease("aim", st["posts"][spot], 0.6)
    ax, az = st["aim"] * 0.72
    lampy = (1 - 0.92 * storm) * (1.0 if part != 2 or not s.drops else 0.35) * (1 - 0.6 * calm)
    if lampy > 0.03:
        # A cone looks up +y, so stand it on its head above the lead singer
        p = st["down"] - np.array([ax, -1.9, az], np.float32)
        d = cone(p, 0.21)
        light = 0.85 * skin(d, 0.06)
        rgb += (light * lampy * (0.35 + 0.65 * alive))[:, None] * c["lamp"]

    # --- the barber pole
    st["turn"] += beats * 0.125 * k["pole"]
    three = np.stack((c["red"], c["cream"] * 0.75, c["blue"]))
    if storm > 0.02:
        if split:  # two sides of the street, the poles turning against each other
            way = np.where(warm, 1.0, -1.0)
            old = np.stack((c["red"], c["gold"] * 0.8, c["lamp"]))
            new = np.stack((c["blue"], c["mint"] * 0.8, c["cream"] * 0.6))
            phase = up * 1.3 + way * (2 * st["turn"] + st["twist"] * 0.5)
            # The side that's answering also draws its own doorway
            mine = warm == (st["beats"] // 4 % 2 == 0)
            door = (~post) & (mine | (s.since < 2)) & st["rails"]  # both doors fly open on the drop
            on = st["wide_post"]
            wide = 0.2 + 0.11 * land  # fat ribbons at first, then the dark opens between them
            both = np.where(warm[on, None], stripes(phase[on], old, wide), stripes(phase[on], new, wide))
            rgb[on] += both * ((seam * storm * (0.7 + 0.3 * np.maximum(mine, land)))[on])[:, None]
            rgb += (door * seam * storm * (0.8 + 0.2 * land))[:, None] * np.where(warm[:, None], c["lamp"], c["mint"])
        else:  # one ribbon of each colour round the whole corner, unrolling from the lamp
            phase = ring / 4 + up * 0.85 + st["turn"]
            down = np.clip((up - 0.42 + s.since / 2) / 0.03, 0, 1) if s.since < 4 else 1.0
            wide = 0.11 + 0.05 * st["dip"] * (1 - land) + 0.17 * land  # fat at first, then the dark opens up
            rgb += stripes(phase, three, wide) * np.reshape(down * storm * (0.85 + 0.15 * land), (-1, 1))
    elif s.drops and part == 1 and calm < 0.5:  # in a verse, just the shop's own pole, across from the lead
        pole = st["poles"][(spot + 2) % 4]
        rgb[pole] += 0.7 * stripes(up[pole] * 1.6 + 2 * st["turn"] + st["twist"][pole] * 0.5, three, 0.24)
    elif s.drops and part == 2 and calm < 0.5:  # the two sides of the street take turns
        mine = warm == (st["beats"] // 8 % 2 == 0)
        rgb[roof] += (0.4 * (mine * seam)[roof])[:, None] * np.where(warm[roof, None], c["lamp"], c["mint"])

    # --- the quiet: harmony in four parts
    if calm > 0.02:
        st["drift"] += beats / 32
        ease("spread", 0.16 + 0.55 * h.pitch * h.shine, 1.5)
        parts = (c["rose"], c["gold"], c["mint"], c["blue"])
        for i in range(4):
            p = turned(f.cube.xyz, yaw=2 * np.pi * (st["drift"] + i / 4), pitch=0.62,
                       at=(0, (i - 1.5) * st["spread"] * 1.25, 0))
            rgb += (skin(p[:, 1], 0.09) * calm * alive * (0.45 + 0.5 * h.level))[:, None] * parts[i]

    # --- the quartet
    body = np.zeros(f.cube.n, np.float32)
    for i in range(4):
        here = st["here"][i] * (1 - 0.8 * calm) * (0.25 + 0.75 * alive)
        if here < 0.02:
            continue
        led = i == lead
        far = np.abs((on_floor - where[i] + 2) % 4 - 2)
        # Shoes: a pair, a foot apart. The hat sits on the top rail and tips the other way.
        shoes = np.clip((0.045 - np.abs(far - 0.065)) / 0.012, 0, 1)
        lean = np.abs((on_roof - st["walk"][i] + st["step"] * 0.6 + 2) % 4 - 2)
        hat = np.clip((0.10 - lean) / 0.015, 0, 1)
        rgb[floor] += (shoes * here)[:, None] * c["cream"]
        rgb[roof] += (hat * here * (0.9 if led else 0.4))[:, None] * (c["gold"] if led else suits[i])
        # The suit, on whichever post they're standing at, and off while they walk
        q = int(np.floor(st["walk"][i] + 0.5))
        stand = np.clip(1 - 3 * abs(st["walk"][i] - q), 0, 1) * here
        goal = (0.55 + 0.33 * h.level * h.shine if led else 0.46) - 0.09 * st["dip"]
        st["tall"][i] += (goal - st["tall"][i]) * (1 - np.exp(-n / 0.12))
        mine = st["poles"][q % 4]
        high, top = up[mine], st["tall"][i]
        if stand > 0.02:
            suit = np.clip((top - high) / 0.012, 0, 1) * (high > 0.17)
            if led:
                body[mine] += suit * stand
            else:
                quiet = 1 - 0.75 * storm
                rgb[mine] += (suit * stand * 0.5 * quiet)[:, None] * suits[i]
                # Gloves: a finger snap at the shoulder
                glove = np.clip((0.035 - np.abs(high - top - 0.05)) / 0.01, 0, 1)
                rgb[mine] += (glove * stand * (0.12 + 0.88 * st["snap"]))[:, None] * c["cream"]

    rgb *= s.light
    # --- the lead, on top of everything: a gold suit as tall as the note, and their words
    loud = k["voice"] * s.hero_light
    suit = np.flatnonzero(body)
    sing = body[suit, None]
    rgb[suit] = rgb[suit] * (1 - 0.8 * sing) + sing * (0.30 + 0.70 * h.level * h.shine) * loud * c["gold"]
    if h.note and (not st["words"] or st["words"][-1][0] > 0.12):
        st["words"] = st["words"][-9:] + [[0.0, st["walk"][lead], 0.045 + 0.05 * h.level, 1 if lead % 2 == 0 else -1]]
    if st["words"]:
        words = np.zeros(len(roof), np.float32)
        for w in st["words"]:
            w[0] += n * 0.5  # two beats to the next singer
            far = np.abs((on_roof - w[1] - w[3] * w[0] + 2) % 4 - 2)
            words = np.maximum(words, np.clip((w[2] - far) / 0.012, 0, 1) * min(1.0, 4 * (1.25 - w[0])))
        words *= loud
        rgb[roof] *= (1 - 0.8 * np.minimum(words, 1))[:, None]
        rgb[roof] += words[:, None] * c["cream"]
        st["words"] = [w for w in st["words"] if w[0] < 1.24]
    np.clip(rgb, 0, 1, out=rgb)
