"""The long walk out of the sea, in one unbroken stride. A sea-green blob wobbles up out of the bottom left
corner and round the front of the cube, grows fins, then stubby legs, then gallops on four paws, swings hand over
hand and drops to the ground, while the ages (hard slabs of ochre and fern) slide away behind it. The drop is the moment it stands up:
the ages stop dead, and one plain white figure fills the nearest post with a gap for its neck and a corner for
its head. The second drop is the whole family in line, from the blob to the white one, each post taller than the
last. In the third all four stand and look round, one after another. The strings are the creature itself."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Right Here Right Now (CamelPhat Remix)", "artist": "Fatboy Slim", "bpm": 123.0, "seconds": 502}
SWATCHES = {"sea": "#00D08A", "reef": "#00A8C0", "fern": "#4E9A12", "ochre": "#D07808", "fur": "#FF6A1C",
            "bone": "#FFF4E2"}

# speed in edges a beat for each age: blob, fish, legs, paws, swing
PACE = (0.10, 0.14, 0.125, 0.25, 0.1875)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # u goes round the cube, 0 to 4: front, right, back, left
    wide = np.abs(z) >= np.abs(x)
    u = np.where(wide, np.where(z > 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (1 - z) / 2, 3 + (z + 1) / 2)).astype(np.float32)
    pillar = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    # which post, in the order u meets them: 0 front right, 1 back right, 2 back left, 3 front left
    which = np.where(x > 0, np.where(z > 0, 0, 1), np.where(z > 0, 3, 2))
    # walk goes round the front face: up the left post, along the top, down the right post, back along the floor
    rail = np.abs(y) >= np.abs(x)
    walk = np.where(rail, np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2),
                    np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2)).astype(np.float32)
    inner = np.where(rail, np.abs(y), np.abs(x)) < 0.84
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "at": at, "u": u, "y": y.astype(np.float32),
            "low": y < -0.7, "high": y > 0.7, "walk": walk, "inner": inner, "front": z > 0.7, "pillar": pillar, "which": which,
            "far": ((z < 0.7) & ~(pillar & (x > 0) & (z > 0))),
            "place": 0.1, "beats": 0.0, "slide": 0.0, "run": 0.0, "stage": 0, "stood": False,
            "step": 0.0, "foot": 0, "freeze": 0.0, "thump": 0.0, "look": 0.0}


def block(d, middle, half):
    """A hard-sided piece of the rail."""
    return np.clip((half - np.abs(d - middle)) / 0.02 + 0.5, 0, 1)


def creature(v, stage, place, beats, step):
    """The animal at one age. Two layers: its body and its brighter limbs."""
    d = (v["walk"] - place + 2) % 4 - 2
    low, up = v["front"], v["inner"]
    t = 2 * np.pi * beats
    if stage == 0:    # a blob, breathing long and short
        return low * block(d, 0, 0.27 + 0.08 * np.sin(t / 2)), low * block(d, 0.09 * np.sin(t / 4), 0.08 + 0.05 * step)
    if stage == 1:    # a body, a flicking tail and a fin
        tail = low * block(d, -0.40 - 0.04 * np.sin(t), 0.06 + 0.03 * np.sin(t))
        return low * block(d, 0, 0.26), np.maximum(tail, low * up * block(d, 0.15, 0.05 + 0.04 * step))
    if stage == 2:    # the belly on the upper bars, two stubby legs hauling
        reach = 0.05 * np.sin(t / 2)
        legs = np.maximum(block(d, 0.14 + reach, 0.035), block(d, -0.14 - reach, 0.035))
        return low * up * block(d, 0, 0.22), low * np.maximum(legs, block(d, 0.27, 0.04))
    if stage == 3:    # four paws, gathering and stretching
        s = np.sin(t)
        paws = np.zeros(len(d), np.float32)
        for a in (0.26 + 0.09 * s, 0.17 + 0.09 * s, -0.17 - 0.09 * s, -0.26 - 0.09 * s):
            paws = np.maximum(paws, block(d, a, 0.028))
        return low * up * block(d, 0, 0.24 + 0.04 * s), low * np.maximum(paws, up * block(d, 0.38, 0.045))
    # hand over hand: one hand holds while the other swings past it
    n, part = np.floor(beats / 2), beats / 2 % 1
    part = part * part * (3 - 2 * part)
    still, swing = 0.0, -0.375 + 0.75 * part
    d = (v["walk"] - (place - (part - 0.5) * 0.375) + 2) % 4 - 2
    hands = np.maximum(block(d, still, 0.05), block(d, swing, 0.05))
    arm = block(d, swing / 2, abs(swing) / 2)
    return low * up * arm, low * hands


def upright(v, post, tall, foot, stride):
    """A standing figure on one post: feet, body, a dark neck and a head. ``tall`` 0-1."""
    y, mine = v["y"], v["pillar"] & (v["which"] == post)
    d = (v["u"] - (post + 1) + 2) % 4 - 2
    top = -0.95 + 1.95 * tall
    body = mine * np.clip((top - 0.52 - y) / 0.03 + 0.5, 0, 1)
    head = mine * np.clip((y - top + 0.30) / 0.03 + 0.5, 0, 1) * np.clip((top + 0.03 - y) / 0.03 + 0.5, 0, 1)
    a, b = (0.44, 0.24) if foot else (0.24, 0.44)
    feet = v["low"] * np.maximum(block(d, a / 2, a / 2 * stride), block(d, -b / 2, b / 2 * stride))
    return np.maximum(body, feet), head


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v.update(run=0.0, freeze=0.0, step=0.0, stood=False)
    v["beats"] += beats
    v["step"] = 1.0 if h.note else v["step"] * np.exp(-beats / 0.6)
    v["thump"] = 1.0 if ear.beat else v["thump"] * np.exp(-beats / 0.35)
    if ear.beat:
        v["foot"] ^= 1
    if s.drop:
        v["freeze"], v["look"] = 1.0, 0.0
    v["look"] += beats
    v["freeze"] *= np.exp(-beats / 24)

    # A song with a deck stands for as long as the chorus does
    stood = s.since < 20 or s.drops > 0 and s.storm > (0.62 if v["stood"] else 0.8)
    if v["stood"] and not stood:
        v["run"] = 0.0
    v["stood"] = stood
    v["run"] += beats

    if stood:
        act = (s.drops - 1) % 3 if s.drops else 0
        slide = 0.0  # the ages stopped dead
    else:
        stage = min(4, s.opened // 56) if not s.drops else int(v["run"] // 16) % 5
        if s.togo < 32:
            stage = 4 if s.togo < 24 else 3
        v["stage"] = stage
        hidden = 3.1 < v["place"] < 3.9                  # it hurries along the floor, where the speakers stand
        v["place"] = float((v["place"] + PACE[stage] * beats * (4 if hidden else 1)) % 4)
        slide = PACE[stage] * 0.8
    v["slide"] = (v["slide"] - slide * beats) % 4

    # --- the ages: slabs of rock on the far edges, sliding backwards
    w = (v["u"] - v["slide"]) % 4 * 2
    n = np.floor(w).astype(int)
    slab = (w % 1 < 0.42) & v["far"]
    climbing = not stood and v["stage"] == 4
    # whole posts light as an ochre age goes by, rails carry both
    where = (v["low"] if climbing else v["high"]) | (np.abs(v["y"]) < 0.7) & (n % 2 == 0)
    deep = (0.22 + 0.36 * v["thump"] * s.drive) if not stood else 0.12 + 0.55 * v["freeze"]
    if not stood and s.drive < 0.4:
        deep = 0.15
    ages = (slab & where)[:, None] * np.where((n % 2 == 0)[:, None], c["ochre"], c["fern"])
    rgb += ages * deep

    if not stood:
        # the last beats before the drop: it lets go of the rail and falls down the nearest post
        if s.togo < 6:
            rgb *= s.light
            fall = np.clip(s.togo / 6, 0, 1) ** 0.5
            mine = v["pillar"] & (v["which"] == 0)
            lump = mine * np.clip((0.22 - np.abs(v["y"] + 0.85 - 1.7 * fall)) / 0.03 + 0.5, 0, 1)
            rgb += lump[:, None] * c["fur"] * max(0.35, s.hero_light)
            return
        rgb *= s.light
        body, limbs = creature(v, v["stage"], v["place"], v["beats"], v["step"])
        skin = (c["sea"], c["reef"], c["fern"], c["fur"], c["fur"])[v["stage"]]
        rgb += body[:, None] * skin * (0.55 + 0.45 * max(h.level, v["step"])) * s.hero_light
        rgb += limbs[:, None] * (0.45 * skin + 0.55 * c["bone"]) * (0.7 + 0.3 * v["step"]) * s.hero_light
        np.clip(rgb, 0, 1, out=rgb)
        return

    rgb *= s.light
    glow = 0.72 + 0.28 * max(h.level, v["step"])
    if act == 0:
        # one figure. After eight bars it starts to walk, from one front post to the other every two bars
        post = 0 if s.since < 32 else (3, 0)[int((s.since - 32) // 8) % 2]
        body, head = upright(v, post, 1.0, v["foot"] if s.since > 8 else 0, 1.0)
        rgb += body[:, None] * c["bone"] * glow + head[:, None] * c["bone"] * (0.6 + 0.4 * v["step"])
    elif act == 1:
        # the family in line, front left round to front right, passing the beat up to the last one
        turn = int(v["look"]) % 4
        for k, (post, tall) in enumerate(((3, 0.30), (2, 0.55), (1, 0.78), (0, 1.0))):
            body, head = upright(v, post, tall, v["foot"], 0.35 + 0.2 * k)
            on = (0.9 if k == 3 else 0.38) + 0.5 * v["thump"] * (turn == k)
            tone = (c["sea"], c["fern"], c["fur"], c["bone"])[k]
            rgb += (body + head)[:, None] * tone * min(1.0, on) * glow
    else:
        # everyone is up. They look round one after another: the head and body of one at a time burns white
        turn = (0, 2, 3, 1)[int(v["look"] // 2) % 4]
        for k in range(4):
            body, head = upright(v, k, 1.0, v["foot"] ^ (k & 1), 0.7)
            if k == turn:
                rgb += (body + head)[:, None] * c["bone"] * glow
            else:
                rgb += (0.22 * body + 0.8 * head)[:, None] * c["fur"]
    np.clip(rgb, 0, 1, out=rgb)
