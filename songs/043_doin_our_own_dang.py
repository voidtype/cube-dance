"""A block party boombox the size of a room, in red, gold and green.

The rapping is recorded on tape as you hear it. A tape loop is threaded round all eight corners,
and each syllable is stamped on it in cream at the record head, then rolls away in the colour of
whoever has the mic. The mic changes hands every four bars, and the head moves with it.
The two ends of the cube are speaker cones: the kick punches the left one and the snare the
right. A punch starts in the middle of the face's sides, runs out to its corners and on along
the box towards the other speaker.
Two posts, corner to corner, are the mic stands: solid light in the rapper's colour with a cream
grip that rides up with the voice, and they step round when the mic is passed.
Between them the scenes change: a graphic equaliser on the posts made of record spines, two
three-spoked reels, and fingers flicking through a crate. The DJ cuts everything but the voice
for the last two beats of each. The intro is a short piece of tape and one speaker.
The drop is boom, bap: one whole end of the box jumps out in gold with a cream lip while the other
is black, then the far end answers, back and forth for two bars. The chorus goes on to scratch a
record through the cube, sends a red and a green woofer rolling round each other, cream where they
overlap, and ends on two crossed records. When the beat drops out one slow record is left in the dark,
and the equaliser comes back with every other post hanging from the roof.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, turned

API = 1
SONG = {"title": "Doin' Our Own Dang", "artist": "Jungle Brothers", "bpm": 113.09, "seconds": 257}
SWATCHES = {"cream": "#fff0cc", "red": "#ff1c0a", "gold": "#ffa600", "green": "#00c83c", "grape": "#7a1cff",
            "teal": "#00b4c8"}
KNOBS = {"tape": Knob(1.0, 0, 1.5), "bass": Knob(1.0, 0, 1.4), "deck": Knob(0.8, 0, 1.2)}
PADS = {"boom": Pad("fire", "red"), "scratch": Pad("hold", "gold")}
LOOP = (0, 1, 3, 2, 6, 7, 5, 4)  # the corners, in the order the tape is threaded
CELLS = 28  # stamps to an edge


def spines(rng, coord, count):
    """Cut a 0-1 line into records of uneven thickness. Gives each light its record, and the gaps."""
    cuts = np.cumsum(0.5 + rng.random(count))
    cuts = np.concatenate(([0], cuts / cuts[-1]))
    which = np.clip(np.searchsorted(cuts, coord, side="right") - 1, 0, count - 1)
    left, right = cuts[which], cuts[which + 1]
    return which, (coord - left > 0.08 * (right - left)).astype(np.float32), (left + right) / 2


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    where = np.full(cube.n, -1.0)
    for leg, corner in enumerate(LOOP):
        idx, along = cube.route(corner, LOOP[(leg + 1) % 8])
        where[idx] = leg + np.clip(along, 0, 0.999)
    # How far a punch has to go along the frame from the middle of the speaker's sides
    side = np.minimum(np.abs(y), np.abs(z)) + 1 - np.abs(x)
    end = np.minimum(np.abs(y), np.abs(x)) + 1 - np.abs(z)
    post = (np.abs(x) > 0.78) & (np.abs(z) > 0.78)
    rec, gap, mid = spines(cube.rng, at.up, 5)
    crate, crate_gap, crate_mid = spines(cube.rng, at.around, 20)
    return {
        "hero": Hero("voice", 280, 1300), "score": Score(), "at": at,
        "cell": np.where(where >= 0, (where * CELLS).astype(int), -1),
        "far": (side.astype(np.float32), end.astype(np.float32)), "half": (x < 0, z < 0),
        "post_at": np.flatnonzero(post), "rec": rec, "gap": gap * post, "mid": mid, "dye": cube.rng.permutation(5),
        "crate": crate, "crate_at": np.flatnonzero((crate_gap > 0) & (np.abs(y) > 0.8)), "crate_mid": crate_mid,
        "crate_dye": cube.rng.integers(0, 5, 20),
        "stands": [np.flatnonzero(at.post & (at.quarter % 2 == i)) for i in (0, 1)], "grip": 0.5,
        "theta": np.arctan2(y, x), "reel": np.abs(z) > 0.8,
        "tape": np.zeros(8 * CELLS), "who": np.zeros(8 * CELLS, int), "roll": 0.0, "wrote": 0, "head": 0,
        "waves": [], "cone": np.zeros(2), "bars": np.zeros(4), "caps": np.zeros(4), "tops": np.full(4, 0.2),
        "spin": 0.0, "flick": 0.0, "goal": 0.0, "turn": 0.0, "aim": 0.0, "clash": 0.0, "wait": 0.0,
        "pos": 0, "scene": 0, "boom": 9.0, "bang": 0, "side": 0, "orbit": 0.0,
        "depth": (1 - np.abs(x), 1 - np.abs(z)),
    }


def render(f, rgb):
    s, c, k, h, g = f.state, f.colour, f.knob, f.state["hero"], f.state["at"]
    p = s["score"].follow(f, h)
    ear, beats = p.ear, f.dt / p.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        s["waves"].clear()
        s["tape"][:] = 0
        s["clash"] = 0.0
    dyes = np.stack([c["red"], c["gold"], c["green"], c["teal"], c["grape"]])
    chorus = p.storm > 0.6
    fresh = p.since < 16
    scene = p.scene % 4
    late = p.drops > 0
    new_scene = p.scene != s["scene"]
    s["scene"] = p.scene
    if p.drop or new_scene or f.discontinuity:
        s["pos"] = 0
    elif ear.beat:
        s["pos"] += 1
    if chorus:
        show = "cones" if fresh else ("cones", "scratch", "woofers", "crossed")[scene]
    elif p.drive < 0.5:
        show = "night" if late else "reels"
    elif p.opened < 16 and not p.drops:
        show = "bare"
    elif late:  # a different order from the first verses, with the dark one before the end
        show = ("crate", "reels", "bare", "night", "eq")[p.scene % 5]
    else:
        show = ("eq", "crate", "reels", "bare")[scene]
    intro = p.opened < 16 and not late
    held = f.pad["scratch"].held
    if held:
        show = "scratch"
        if f.pad["scratch"].pressed:  # the hand is on the record at once, whatever was playing
            s["boom"], s["aim"] = 9.0, -0.75 if s["turn"] > 0 else 0.75

    # --- speakers -------------------------------------------------------------------
    s["cone"] *= np.exp(-beats / 0.35)
    s["wait"] -= beats
    ax = 1 if late and p.drops % 2 == 0 else 0  # the second chorus turns the box round
    # Boom, bap: a whole end of the box at a time, on the beat, for two bars. Two beats to open a later scene.
    s["boom"] += beats
    if p.drop or f.pad["boom"].pressed:
        s["boom"], s["bang"], s["side"] = 0.0, 0, 1
    elif ear.beat and s["boom"] > 0.5 and chorus and not f.pad["scratch"].held and (p.since < 7.6 or p.since > 16 and s["pos"] < 2):
        s["bang"] = s["bang"] + 1 if s["boom"] < 1.6 else 0
        s["boom"], s["side"] = 0.0, 1 - s["side"]
    blown = s["boom"] < 0.93
    if blown:
        s["waves"] = []
        s["wait"] = 0.1
    elif s["wait"] <= 0 and p.drive > 0.4 and (ear.kick or ear.snap):
        who = 1 if ear.snap and not ear.kick else 0
        s["cone"][who] = 1.0
        s["waves"] = s["waves"][-5:] + [[0.0, who, ax, 0.34 if chorus else 0.2]]
        if fresh:  # both together while the drop is new
            s["cone"][:] = 1.0
            s["waves"].append([0.0, 1 - who, ax, 0.34])
        s["wait"] = 0.45
    for wave in s["waves"]:
        before = wave[0]
        wave[0] += beats
        if chorus and before < 1.0 <= wave[0]:
            s["clash"] = 1.0
    s["waves"] = [w for w in s["waves"] if w[0] < 1.5]
    booming = show in ("bare", "cones")  # otherwise the speakers step back for the deck
    loud = k["bass"] * alive * (1.0 if chorus else 0.65 if booming else 0.45)
    ends = (c["red"], c["green"]) if p.scene % 2 == 0 else (c["green"], c["red"])
    for gone, who, axis, thick in s["waves"] if show not in ("scratch", "crossed", "woofers", "night") else ():
        if intro and who == 0:
            continue
        thick = thick if booming and not intro else 0.1
        far, half = s["far"][axis], s["half"][axis] == (who == 0)
        front = 2.0 * gone + 0.1
        on = half & (far < front) & (far > front - thick)
        rgb[on] += ends[who] * (loud * max(0.0, 1 - 0.55 * gone))
    # The paper of the cone itself, pushed out by the bass
    push = 0.10 + 0.38 * ear.rumble
    for who in (0, 1):
        if booming and not blown and (who == 1 or not intro):
            on = (s["half"][ax] == (who == 0)) & (s["far"][ax] < push)
            rgb[on] += ends[who] * (loud * (0.30 + 0.6 * s["cone"][who]))
    s["clash"] *= np.exp(-beats / 0.4)
    if s["clash"] > 0.03:
        belt = s["far"][ax] > 2 - 0.42 * s["clash"]
        rgb[belt] += c["gold"] * (1.2 * s["clash"])

    # --- the deck ---------------------------------------------------------------------
    deck = k["deck"] * (1.0 if held else alive)
    a = f.audio
    if a.buckets_l is not None and len(a.buckets_l) >= 8:
        b = 0.5 * (np.asarray(a.buckets_l)[:8] + np.asarray(a.buckets_r)[:8])
        now = np.array([b[:2].max(), b[2:4].mean(), b[4:6].mean(), b[6:].mean()])
    else:
        now = np.array([a.bass, a.mid, a.mid, a.treble])
    s["tops"] = np.maximum(np.maximum(now, s["tops"] * np.exp(-beats / 32)), 0.05)
    now = now / s["tops"]
    s["bars"] += (now - s["bars"]) * (1 - np.exp(-beats / np.where(now > s["bars"], 0.05, 0.35)))
    s["caps"] = np.maximum(s["caps"] - 0.35 * beats, s["bars"])
    if show == "eq":
        idx = s["post_at"]
        tall, cap = s["bars"][g.quarter[idx]], s["caps"][g.quarter[idx]]
        up, mid = g.up[idx], s["mid"][idx]
        if late:  # every other post hangs from the roof
            hung = g.quarter[idx] % 2 == 1
            up, mid = np.where(hung, 1 - up, up), np.where(hung, 1 - mid, mid)
        lit = idx[(s["gap"][idx] > 0) & (mid < 0.28 + 0.65 * tall)]
        rgb[lit] += dyes[s["dye"][s["rec"][lit]]] * (deck * 0.75)
        rgb[idx[np.abs(up - 0.04 - 0.92 * cap) < 0.03]] += c["cream"] * deck
    s["spin"] += way * beats * (0.55 if p.drive > 0.5 else 0.2)
    if show == "reels":  # one reel each side, turning together as seen from the front
        spoke = np.cos(3 * s["theta"] - s["spin"] * 2) > 0.35
        rgb[s["reel"] & spoke] += c["gold"] * (deck * (0.62 if p.drive > 0.5 else 0.5))
    if show == "crate":
        if ear.beat:
            s["goal"] += way / 20
        s["flick"] += (s["goal"] - s["flick"]) * (1 - np.exp(-beats / 0.08))
        idx = s["crate_at"]
        off = (s["crate_mid"][idx] - s["flick"] + 0.5) % 1 - 0.5
        off = np.where(np.abs(off) > 0.25, np.abs(off) - 0.5, off)  # a crate on each side
        lit = idx[np.abs(off) < 0.17]
        rgb[lit] += dyes[s["crate_dye"][s["crate"][lit]]] * deck
        rgb[idx[np.abs(off) < 0.02]] += c["cream"] * (deck * 0.7)
    if show == "night":  # one record left turning in the dark, tipping as it goes
        disc = turned(f.cube.xyz, 0.5 * s["spin"], 0.75, 0.0)
        cut = np.abs(disc[:, 1])
        rgb[cut < 0.17] += c["grape"] * deck
        mark = np.cos(np.arctan2(disc[:, 2], disc[:, 0]) - 2 * s["spin"]) > 0.82
        rgb[(cut < 0.17) & mark] += c["cream"] * deck
    if show == "woofers" and not blown:  # two of them rolling round each other, cream where they overlap
        s["orbit"] += way * beats * 0.2
        o = s["orbit"]
        one = (1.15 * np.cos(o), 0.9 * np.sin(1.5 * o), 1.15 * np.sin(o))
        two = (1.15 * np.cos(2 - 0.6 * o), -0.9 * np.sin(1.5 * o), 1.15 * np.sin(2 - 0.6 * o))
        a_in, b_in = (ball(f.cube.xyz - np.array(at, np.float32), 1.0 + 0.35 * s["cone"][i]) < 0.1
                      for i, at in enumerate((one, two)))
        rgb[a_in & ~b_in] += c["red"] * (deck * 1.25)
        rgb[b_in & ~a_in] += c["green"] * (deck * 1.25)
        rgb[a_in & b_in] += c["cream"] * (deck * 1.25)
    if show in ("scratch", "crossed") and not blown:  # a tilted record, gold on top and grape below, shoved back and forth by the beat
        if ear.beat:
            s["aim"] = 0.75 if ear.beats % 2 else -0.45
        elif ear.snap:
            s["aim"] *= -0.6
        s["turn"] += (s["aim"] - s["turn"]) * (1 - np.exp(-beats / 0.16))
        disc = turned(f.cube.xyz, 0.15 * s["spin"], 0.35, s["turn"])[:, 1]
        if show == "scratch":
            wide = 0.21 if held else 0.14  # a hand on the pad makes it a fatter record
            rgb[np.abs(disc - wide - 0.01) < wide] += c["gold"] * (deck * 1.25)
            rgb[np.abs(disc + wide + 0.01) < wide] += c["grape"] * (deck * 1.25)
        else:  # the other hand has a record too
            other = turned(f.cube.xyz, 0.6 - 0.15 * s["spin"], -0.35, 1.1 - 0.7 * s["turn"])[:, 1]
            one, two = np.abs(disc) < 0.19, np.abs(other) < 0.19
            rgb[one & ~two] += c["red"] * (deck * 1.25)
            rgb[two & ~one] += c["gold"] * (deck * 1.25)
            rgb[one & two] += c["cream"] * (deck * 1.25)

    # The DJ cuts the music for the last two beats of a scene, the voice carries on
    cut = s["pos"] >= 30 and not fresh and p.drive > 0.5 or p.togo < 1.1 and p.since > 20
    if cut and not f.pad["scratch"].held:
        rgb[:] = 0
    rgb *= (1 - 0.35 * h.shine) * (1.0 if held else p.light)
    if blown:
        rgb[:] = 0
        out = 0.55 * (1 - np.exp(-s["boom"] / 0.07)) * (1 - 0.45 * min(1.0, s["boom"]))  # jumps out, sinks back
        depth, end = s["depth"][ax], s["half"][ax] == (s["side"] == 0)
        body = end & (depth < 0.2 + out)
        rgb[body] = (c["gold"], c["red"], c["gold"], c["green"])[s["bang"] % 4] * (k["bass"] * (1 - 0.3 * s["boom"]))
        rgb[end & (np.abs(depth - 0.2 - out) < 0.07)] = c["cream"] * k["bass"]
        rgb[~end & (s["far"][ax] < 0.2)] = c["cream"] * (0.8 * k["bass"])

    # --- the tape: the hero --------------------------------------------------------------
    mc = ear.beats // 16
    s["head"] = (mc * 3 % 8) * CELLS
    s["roll"] += beats * CELLS * (0.9 if p.drive > 0.5 else 0.5)
    total = 8 * CELLS
    while s["wrote"] < int(s["roll"]):  # roll it along and stamp what's being said
        s["wrote"] += 1
        i = s["wrote"] % total
        s["tape"][i] = 0.55 + 0.45 * min(1.0, h.level) if h.on and h.since > 0.09 * p.span or h.since < 0.03 else 0.0
        s["who"][i] = mc % 3
    if h.note:
        s["tape"][(s["wrote"] - np.arange(3)) % total] = (1.0, 1.0, 0.0)
    back = (s["cell"] - s["head"]) % total  # cells since the head
    on = np.flatnonzero((s["cell"] >= 0) & (back < (1.0 if p.since < 7.6 else 1.5 if intro or show == "night" else 1.8 if chorus else 2.5) * CELLS))
    age = back[on]
    spot = (s["wrote"] - age) % total
    said = s["tape"][spot]
    new = np.clip(1.15 - age / (1.1 * CELLS), 0, 1)[:, None]
    dye = np.stack([c["gold"], c["teal"], c["grape"]])[s["who"][spot]]
    bright = said * (1 - 0.13 * age / CELLS) * k["tape"] * alive * p.hero_light
    if p.togo < 1.1 and p.since > 20:  # a breath before the drop: only the word being said
        bright = bright * (age < 0.3 * CELLS)
    # Where the tape runs, clear a dark lane for it so that the words read
    rgb[on] *= (1 - 0.8 * (said > 0))[:, None]
    rgb[on] += (c["cream"] * new * 1.2 + dye * (1 - new) * 0.95) * bright[:, None]
    head = on[age < 3]
    rgb[head] += c["cream"] * ((0.25 + 0.9 * h.shine) * alive * p.hero_light)

    # --- the mic stands: one solid pair of posts, corner to corner, for whoever has the mic -------
    s["grip"] += (min(1.0, 0.25 + 0.75 * h.level) - s["grip"]) * (1 - np.exp(-beats / 0.25))
    if not (chorus or blown or held or show == "eq" and not cut or p.togo < 1.1 and p.since > 20):
        idx = s["stands"][(ear.beats // 8 if intro else mc) % 2]
        up = g.up[idx]
        tall = (2 + ear.beats % 4) / 5 if intro else 1.0  # counts the bar in from the floor
        glow = 0.75 * k["tape"] * alive * p.hero_light
        rgb[idx] = np.where((up <= tall)[:, None], (c["gold"], c["teal"], c["grape"])[mc % 3] * glow, 0.0)
        rgb[idx[np.abs(up - tall * (0.1 + 0.8 * s["grip"])) < 0.07]] = c["cream"] * (1.3 * glow)
    f.light("boom", c["red"], 0.2 + 0.8 * ear.thump)
