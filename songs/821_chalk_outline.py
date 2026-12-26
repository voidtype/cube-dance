"""A chalk outline that won't stay dead. White tape lies round the floor of the cube; it twitches,
a knee climbs a front post, and it slumps again. On the drop the outline peels off the ground, runs up both
front posts, snaps shut across the top and dances: left leg, right leg, hands on the snare, a head that nods to
the vocal, over the evidence-yellow gap where it lay. Later it strides through the cube, gets a yellow twin
that copies it half a beat late, and is roped in by barricade tape. In a breakdown the floor glows luminol blue
and two hands feel their way up the posts with the voice."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Get Up (Original Mix)", "artist": "Stanton Warriors, Ruby Goe, Hollywood Holt", "bpm": 130, "seconds": 265}
SWATCHES = {"chalk": "#fff4e2", "evidence": "#ffc400", "luminol": "#1450ff"}
KNOBS = {"dance": Knob(1.0, 0.3, 1.6), "evidence": Knob(1.0, 0, 1.4)}
PADS = {"get up": Pad("fire", "chalk"), "luminol": Pad("hold", "luminol")}

# Edge numbers: posts 0 front right, 2 front left, 4 back right, 6 back left.
# Top rails 10 front, 5 back, 3 right, 11 left. Floor rails 1 front, 8 back, 9 right, 7 left.
POSTS, TOPS, FLOOR = (0, 2, 4, 6), (3, 5, 10, 11), (1, 7, 8, 9)
STAND = (0, 2, 10)
STRIDE = ((2, 10, 3, 4), (0, 10, 11, 6))  # one leg at the front, the other thrown to the back
REACH = (0, 2, 3, 11, 10)                 # arms flung out behind


def setup(cube):
    at = Place(cube)
    e = at.edge
    u = np.where(np.isin(e, POSTS), at.y, np.where(np.isin(e, (1, 5, 8, 10)), at.x, at.z)).astype(np.float32)
    h = (at.y + 1) / 2
    # Distance along the figure: up its left leg, across the shoulders, down its right leg
    arc = np.select([np.isin(e, (2, 6)), np.isin(e, (0, 4)), np.isin(e, (5, 10))], [h, 3 - h, 1.5 + at.x / 2], 1.5 - at.z / 2)
    flip = np.array([1, -1, -1, 1])[np.searchsorted(FLOOR, np.where(np.isin(e, FLOOR), e, 1))]
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "e": e, "u": u, "h": h.astype(np.float32),
            "arc": arc.astype(np.float32), "post": np.isin(e, POSTS), "top": np.isin(e, TOPS), "floor": np.isin(e, FLOOR),
            "hatch": (u * flip * 2.2 + 0.35 * at.lane).astype(np.float32), "tear": (0.10 * (at.lane - 0.5)).astype(np.float32),
            "front": (0.55 + 0.45 * np.clip(at.z + 0.6, 0, 1)).astype(np.float32),
            "up": 0.0, "run": 0.0, "hop": 0.0, "clap": 0.0, "knee": np.zeros(2), "late": np.zeros(2), "lift": np.zeros(2),
            "push": np.zeros(2), "n": 0, "wait": 9.0, "who": 0, "head": 0.0, "side": 1, "nod": 0.0, "blue": 0.0,
            "w": np.zeros(12), "tape": 0.0}


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    q = s["score"].follow(f, s["hero"])
    ear, hero, beats = q.ear, s["hero"], f.dt / q.span
    if f.discontinuity:
        s["up"] = s["hop"] = s["clap"] = 0.0
        for name in ("knee", "late", "lift", "push"):
            s[name][:] = 0
    alive = min(1.0, 3 * f.energy)
    fade = lambda n: np.exp(-beats / n)

    def ease(name, to, up, down=None):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / (up if to > s[name] else down or up)))

    # Is it dead or dancing?
    dancing = q.since < 20 or q.storm > 0.45 or (q.drops > 0 and q.drive > 0.5) or f.pad["get up"].active
    if q.drop or f.pad["get up"].pressed:
        s["hop"], s["clap"], s["up"], s["n"], s["blue"] = 1.0, 1.0, 0.25, 0, 0.0
    goal = 1.0 if dancing else 0.0
    s["up"] = float(np.clip(s["up"] + np.sign(goal - s["up"]) * min(abs(goal - s["up"]), beats * (1.6 if goal else 0.7)), 0, 1))
    up = s["up"]
    s["run"] += beats * (0.25 + 0.9 * ear.rumble)
    s["hop"] *= fade(0.45)
    s["clap"] *= fade(0.55)
    s["knee"] *= fade(0.7)
    s["late"] *= fade(0.7)
    s["wait"] += beats
    if s["wait"] > 0.5 and s["wait"] - beats <= 0.5:
        s["late"][s["who"]] = 1.0
    if ear.beat:
        s["n"] += 1
        s["who"], s["wait"] = s["n"] % 2, 0.0
        s["knee"][s["who"]] = 1.0
        s["hop"] = 1.0
        s["run"] += 0.09  # the twitch
        if not dancing and q.drive > 0.4 and s["n"] % 2 == 0:
            s["push"][(s["n"] // 2) % 2] = 1.0
    if ear.snap:
        s["clap"] = 1.0
    # A knee heaves up and falls back faster than it rose
    s["push"] = np.maximum(0, s["push"] - beats * 0.62)
    s["lift"] += (np.sin(np.pi * np.minimum(1, s["push"] * 1.15)) - s["lift"]) * (1 - np.exp(-beats / 0.12))

    calm = 1 - q.drive
    ease("blue", max(float(f.pad["luminol"].held), (calm > 0.5) * (1 - up)), 2.0, 0.6)
    act = min(1.0, q.opened / 48)
    e, h, u, at = s["e"], s["h"], s["u"], s["at"]
    scene = (q.scene + (2 if q.drops >= 2 else 0)) % 4

    # --- the tape: torn white pieces that creep along the line --------------------------------
    piece = (((s["arc"] + s["tear"]) * 3.4 - s["run"]) % 1.0 < 0.84).astype(np.float32)

    # --- lying on the floor -------------------------------------------------------------------
    if up < 0.99:
        lying = (1 - up) * alive
        bits = ((s["hatch"] * 1.5 + 0.5 * s["run"]) % 1.0 < 0.8) * s["floor"]
        rgb += c["chalk"] * (bits * s["front"] * lying * (0.42 + 0.35 * s["hop"] * q.drive))[:, None]
        # what it leans on: its two hands on the front posts, and the same two behind, lower
        reach = s["lift"] * (0.32 + 0.38 * act) * q.drive
        slow = 0.10 + 0.62 * hero.level * calm + 0.55 * ear.lift * calm
        tall = np.zeros(12)
        tall[2], tall[0] = max(reach[0], slow), max(reach[1], slow * 0.85)
        tall[4], tall[6] = 0.7 * tall[2], 0.7 * tall[0]
        limb = s["post"] * (h < tall[e]) * piece
        tip = s["post"] * (np.abs(h - tall[e]) < 0.05) * (tall[e] > 0.07)
        rgb += c["chalk"] * ((0.62 * limb + 0.6 * tip) * s["front"] * lying)[:, None]
        # the luminol comes up where it lay
        rim = np.clip((0.22 + 0.55 * hero.held + 0.35 * ear.voice - h) * 3, 0, 1)
        rgb += c["luminol"] * (s["blue"] * rim * (0.45 + 0.3 * np.sin(9 * at.lane + 0.8 * s["run"])) * alive)[:, None]

    # --- standing: it dances -------------------------------------------------------------------
    if up > 0.01:
        pose = np.zeros(12)
        if scene == 1:
            bar = s["n"] // 2 % 4
            pose[list(REACH if bar == 3 else STAND if bar == 1 else STRIDE[bar // 2 % 2])] = 1
        else:
            pose[list(STAND)] = 1
        s["w"] += (pose - s["w"]) * (1 - np.exp(-beats / 0.08))
        foot = np.zeros(12)
        left, right = 0.10 * s["hop"] + 0.58 * k["dance"] * s["knee"]
        foot[[2, 6]], foot[[0, 4]] = left, right
        climb = min(1.0, up * 2.2)
        close = np.clip(up * 2.2 - 1.0, 0, 1)
        leg = s["post"] * (h > foot[e]) * (h < climb)
        # hands: on the snare the arms fly open from the head to the corners
        arm = s["top"] * (np.abs(u) > 1 - close) * (np.abs(u) > 0.42 * s["clap"] * (e == 10))
        body = (leg + arm) * s["w"][e] * piece
        rgb += c["chalk"] * (body * (0.62 + 0.25 * s["hop"]) * alive)[:, None]
        toe = s["post"] * (np.abs(h - foot[e] - 0.04) < 0.05) * s["w"][e]
        rgb += c["chalk"] * (toe * 0.5 * alive)[:, None]
        hand = (at.y > 0.72) * (np.abs(at.x) > 0.72) * (at.z > 0.5)
        rgb += c["chalk"] * (hand * s["clap"] * close * 0.9 * alive)[:, None]

        # the gap it left: yellow, hatched, stamped by every step
        gap = s["floor"] * ((s["hatch"] + 0.12 * s["n"]) % 1.0 < 0.56)
        yellow = gap * s["front"] * (0.45 + 0.55 * s["hop"])
        if scene >= 2 and scene != 3:  # the gap gets up too, half a beat behind, at the back and down the sides
            foot2 = np.zeros(12)
            foot2[[4, 6]] = 0.08 + 0.5 * s["late"]
            twin = (np.isin(e, (4, 6)) * (h > foot2[e]) + np.isin(e, (5, 3, 11)))
            yellow = np.maximum(yellow, twin * (((s["arc"] + s["tear"]) * 3.4 + s["run"]) % 1.0 < 0.62) * 0.75)
        if scene == 3:  # barricade tape goes up and down round all four posts
            s["tape"] += beats / 8
            mid = 0.5 + 0.27 * np.sin(2 * np.pi * s["tape"])
            band = s["post"] * (np.abs(h - mid) < 0.13)
            stripe = ((h * 7 + (at.x + at.z) * 1.6 - 1.5 * s["run"]) % 1.0 < 0.55)
            rgb *= 1 - 0.95 * band[:, None]
            yellow = np.maximum(yellow, band * stripe * (0.8 + 0.2 * s["hop"]))
            yellow = np.maximum(yellow, np.isin(e, (3, 5, 11)) * (((s["arc"]) * 4 + s["run"]) % 1.0 < 0.5) * 0.45)
        rgb += c["evidence"] * (yellow * k["evidence"] * up * alive)[:, None]

    rgb *= q.light

    # --- the voice: its head, nodding on the front ----------------------------------------------
    if hero.note:
        s["side"] = -s["side"]
        s["nod"] = 1.0
    s["nod"] *= fade(0.6)
    ease("head", 0.30 * s["side"], 0.12)
    wide = 0.13 + 0.15 * hero.level
    show = hero.shine * (0.5 + 0.5 * hero.level) * alive * q.hero_light
    if up > 0.5:  # on its feet it always has a head, dimmer when nobody sings
        show = max(show, (0.45 + 0.35 * s["hop"]) * alive * q.light)
    line = 10 if up > 0.5 else 1
    head = (e == line) * (np.abs(at.x - s["head"]) < wide)
    halo = (e == line) * (np.abs(at.x - s["head"]) < wide + 0.10)
    rgb *= (1 - 0.95 * (halo & ~head) * show)[:, None]
    rgb += c["chalk"] * (head * show * (0.8 + 0.5 * s["nod"]))[:, None]
