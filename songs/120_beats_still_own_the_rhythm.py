"""A 16 mm projector showing a reel of breakdancers, and the break itself is the dancer.

Leader: a clock hand wipes round the frame while eight cue lamps, the corners, count down one by one, and
then sprocket holes start to tug down the posts. Every snare throws a body, three joined limbs of
the cube, into a new freeze; every kick stamps a foot. In the breakdown the film sticks in the gate and burns:
holes with glowing rims eat what is left of the last pose. At the drop the film jumps the gate: one hard-edged
sheet of burning orange film flips a notch on every beat, while a teal projector beam whips from corner to
corner out of the back of the cube. Only where beam and film cross does the lamp show silver, and cue dots run
the edges between them. After eight beats the dancer lands in the dark they leave. The first reel is silver and
turns two-strip halfway. The second drop is Technicolor: the film splits into three dyed sheets, tumbling out
of register about different axes, and later each dye dances a beat behind the last.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, Walkers, inside, slab, turned

API = 1
SONG = {"title": "Bachelors Of Science - Beats Still Own The Rhythm", "artist": "", "bpm": 176, "seconds": 397}
SWATCHES = {"silver": "#dfe8ff", "lamp": "#ffc878", "burn": "#ff4a08", "cyan": "#00b4d8",
            "magenta": "#ff0a78", "yellow": "#ffc400"}
KNOBS = {"dancer": Knob(1.0, 0, 1.5), "dirt": Knob(0.7, 0, 1.5)}
PADS = {"freeze": Pad("fire", "silver"), "colour": Pad("hold", "magenta")}

# Each body is a walk along three limbs, from the planted foot or hand to the head
POSES = ((0, 4, 6, 7), (5, 1, 0, 2), (1, 3, 7, 6), (4, 5, 7, 3), (0, 1, 5, 7), (5, 4, 6, 2), (4, 0, 2, 3), (1, 5, 4, 6))

# The corners the projector is thrown at, one a beat
AIMS = (5, 4, 7, 1, 6, 5, 0, 7)


def setup(cube):
    at = Place(cube)
    bodies, order = [], []
    for walk in POSES:
        body, along = np.zeros(cube.n, np.float32), np.full(cube.n, 9.0, np.float32)
        for i in range(3):
            idx, d = cube.route(walk[i], walk[i + 1])
            body[idx] = 1.0
            along[idx] = np.minimum(along[idx], (i + d) / 3)
        body += 0.7 * (at.gaps[:, walk[3]] < 0.2)  # the head
        bodies.append(body), order.append(along)
    holes = np.stack([np.linalg.norm(cube.xyz / 1.3 - p, axis=1) for p in
                      ((1.0, 0.25, 1.0), (-1.0, -0.6, 0.3), (0.1, 1.0, -1.0))])
    wobble = 0.10 * np.sin(5 * at.x + 3 * at.y) + 0.08 * np.sin(7 * at.z - 6 * at.y + 1) + 0.05 * at.grain
    corners = np.asarray(cube.corner_xyz, np.float32)
    return {
        "lens": corners[2], "corners": corners, "cues": Walkers(cube, 5),
        "hero": Hero("drums"), "score": Score(), "at": at, "bodies": bodies, "order": order,
        "holes": holes + wobble,
        "dial": (np.arctan2(at.x, at.y) / TAU) % 1.0,  # the clock face, seen from the front
        "clock": 0.0, "film": 0.0, "pull": 0.0, "stuck": 0.0, "turn": 0.0, "foot": 0, "stamp": 9.0,
        "dances": [[9.0, 0, 0]], "count": 0, "scratches": [], "hush": 0.0, "colour": 0.0, "two": 0.0,
    }


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        st["dances"] = st["dances"][-1:]
        st["scratches"].clear()
        st.update(clock=0.0, stuck=0.0, colour=0.0)
    alive = min(1.0, 3 * f.energy)
    ease = lambda now, to, n: now + (to - now) * (1 - np.exp(-beats / n))
    storm, drive = s.storm, s.drive
    roll = float(np.clip(1 - s.since / 8, 0, 1))  # 1 at the drop, 0 once the film locks
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.3 * (round(st["clock"]) - st["clock"])
    if s.drop:
        st["clock"] = 0.0
    clock = st["clock"]
    dye = st["colour"] = ease(st["colour"], float(s.drops >= 2 or f.pad["colour"].held), 1.0)
    two = st["two"] = ease(st["two"], float(s.drops == 1 and s.scene >= 3 and storm > 0.4), 4.0) * (1 - dye)
    # The three inks: silver stock, then two-strip, then three dyes
    old_ink = (c["silver"], c["lamp"], c["silver"])
    strip = (c["cyan"], c["burn"], c["lamp"])
    inks = [old_ink[i] * (1 - dye) * (1 - two) + strip[i] * two + (c[n] * 1.1 + 0.03) * dye
            for i, n in enumerate(("cyan", "magenta", "yellow"))]
    act = min(4, s.opened // 32) if not s.drops else 4
    scene = s.scene % 4 if storm > 0.6 else 0
    burning = s.calm > 6
    st["stuck"] = st["stuck"] + beats if burning else 0.0
    hush = st["hush"] = ease(st["hush"], float(burning), 2.0 if burning else 0.3)
    run = 1 - hush  # the motor

    # --- the film: a claw tugs it down a notch on each beat, then it stands still ------------
    if ear.beat and drive > 0.4:
        st["pull"] += 0.25
    st["film"] += (st["pull"] - st["film"]) * (1 - np.exp(-beats / 0.10))
    hole = np.abs((g.y * 3.5 + st["film"]) % 1.0 - 0.5) < 0.17
    threaded = (act >= 1) * (g.quarter % 2 == 0) + (act >= 2 and scene == 2) * (g.quarter % 2 == 1)
    perf = g.post * hole * threaded * run * alive * (roll == 0) * (0.30 + 0.12 * ear.thump)
    rgb += (c["lamp"] * perf[:, None])

    # --- the leader: a hand wipes the grey away, and a lamp goes out for every turn ---------
    lead = run * alive * max(1.0 - 1.5 * storm, 0.0) * (1.0 if act < 3 else 0.5)
    if scene == 3:
        lead = 0.8 * storm * run
    if lead > 0.01:
        hand = (clock / 8) % 1.0
        behind = (hand - st["dial"]) % 1.0
        rgb += c["silver"] * (lead * (0.03 * (behind < hand) + 0.95 * np.exp(-behind / 0.045)))[:, None]
        left = 8 - int(clock // 8) % 8
        lamps = (g.near < left) * g.corner
        rgb += c["lamp"] * (lamps * lead * (0.28 + 0.35 * ear.thump))[:, None]

    # --- two reels, spokes turning against each other ---------------------------------------------
    st["turn"] += beats / 16 * run
    if storm > 0.3 and scene in (0, 2):
        way = np.where(g.y > 0, 1, -1)
        spoke = np.clip(4 * (np.abs((3 * (g.around - way * st["turn"])) % 1.0 - 0.5) - 0.40) * 3, 0, 1)
        rim = ~g.post * (np.abs(g.y) > 0.85)
        reel = c["lamp"] * (1 - dye) + (c["cyan"] * 0.8) * dye
        rgb += reel * (spoke * rim * 0.55 * storm * run * (roll == 0))[:, None]

    # --- scratches: thin bright hairs that hang on one strip for a moment --------------------------
    if ear.snap and drive > 0.4 and act >= 2:
        st["scratches"] = st["scratches"][-4:] + [[0.0, int(rng.integers(len(f.cube.runs)))]]
    for hair in st["scratches"]:
        hair[0] += beats
        rgb[f.cube.runs[hair[1]]] += c["silver"] * (0.5 * k["dirt"] * run * np.exp(-hair[0] / 1.2))

    # --- the break is the dancer -------------------------------------------------------------------
    dances = st["dances"]
    pose_now = f.pad["freeze"].pressed or s.drop or (ear.snap and drive > 0.4 and dances[-1][0] > 0.7)
    for one in dances:
        one[0] += beats * run
    if pose_now:
        st["count"] += 1
        dances.append([0.0, (st["count"] * 3 + st["count"] // 8) % 8, st["count"] % 3])
        del dances[:-4]
    if ear.kick:
        st["foot"], st["stamp"] = (st["foot"] + 1) % 4, 0.0
    st["stamp"] += beats

    # --- the drop: the film jumps the gate and the projector hunts for it -------------------------
    if roll > 0:
        xyz, now = f.cube.xyz, s.since
        notch = np.floor(now) + min(1.0, now % 1.0 * 3.5)  # flips fast, then stands dead still
        # the beam: a cone out of one back corner, thrown at another corner on every beat
        step, swing = int(now), min(1.0, now % 1.0 * 5)
        aim = st["corners"][AIMS[(step - 1) % 8]] * (1 - swing) + st["corners"][AIMS[step % 8]] * swing - st["lens"]
        ray = xyz - st["lens"]
        deep = ray @ (aim / np.linalg.norm(aim))
        wide = np.sqrt(np.maximum(np.square(ray).sum(axis=1) - deep * deep, 0))
        beam = inside(wide - 0.08 - 0.23 * np.maximum(deep, 0))
        hit = 0.75 + 0.25 * np.exp(-(now % 1.0) / 0.3)
        many = s.drops >= 2
        sheets = []
        for i in range(3 if many else 1):
            lean = notch * TAU / 16 * (1, -1, 1)[i]
            yaw, pitch, tip = ((0.5, lean + 0.4, 0.25), (1.9, 0.5, lean), (2.7, lean + 1.5, 0.9))[i]
            seen = turned(xyz, yaw, pitch, tip, at=(0, 0.25 * np.sin(notch * TAU / 8 + i), 0))
            sheets.append(inside(slab(seen, 0.22 if many else 0.45)))
        film = np.max(sheets, axis=0)
        both = beam * film
        inkset = ("cyan", "magenta", "yellow") if many else ("burn",)
        for sheet, name in zip(sheets, inkset):
            rgb += c[name] * (sheet * (1 - both) * 0.95 * hit)[:, None]
        rgb += (c["lamp"] if many else c["cyan"]) * (beam * (1 - both) * 0.8 * hit)[:, None]
        rgb += c["silver"] * (both * hit)[:, None]
        st["cues"].move(beats)
        rgb += c["lamp"] * st["cues"].light(0.2).max(axis=1)[:, None]
    # --- the film sticks and burns ----------------------------------------------------------------------
    if hush > 0.02:
        old = st["bodies"][dances[-1][1]]
        size = np.array([1.0, 0.75, 0.6]) * 0.22 * np.sqrt(st["stuck"]) - np.array([0.0, 0.35, 0.6])
        edge = (st["holes"] - (size + 0.05 * np.sin(TAU * clock / 16 + np.arange(3)))[:, None]).min(axis=0)
        burnt = np.clip(-edge * 5, 0, 1)
        rim = np.exp(-np.square(edge / 0.065))
        char = np.clip(edge * 2.5, 0, 1)
        breath = 0.6 + 0.6 * ear.voice
        rgb += c["silver"] * (old * char * 0.35 * hush * alive)[:, None]
        rgb += c["burn"] * (rim * 1.1 * breath * hush * alive)[:, None]
        rgb += c["lamp"] * ((0.5 * np.exp(-np.square(edge / 0.035)) + 0.07 * burnt * breath
                             * (0.6 + 0.4 * np.sin(TAU * (g.grain + clock / 8)))) * hush * alive)[:, None]

    rgb *= (1 - 0.35 * h.shine * storm * (roll == 0)) * s.light

    # The body last, on top. It snaps out along its limbs and holds the freeze.
    show = run * alive * k["dancer"] * s.hero_light * (0.0 if act < 2 else 0.42 + 0.58 * storm) * (roll == 0)
    if show > 0.01:
        picture = np.zeros_like(rgb)
        if scene == 1:  # the windmill: two legs whirl round a tipped axis, a notch at a time
            turn = (np.floor(clock * 2) + min(1.0, clock * 2 % 1.0 * 4)) / 16
            wide = 0.035 + 0.03 * ear.crack
            for i in range(3):
                late = turn - 0.055 * i
                leg = np.abs(((st["dial"] + 0.09 * g.z - late) * 2) % 1.0 - 0.5) / 2
                leg = np.clip((leg - 0.25 + wide) * 30, 0, 1)
                fade = max(dye, two)
                tone = inks[i] * (fade * 0.9 + (1 - fade) * (1.0, 0.22, 0.06)[i])
                picture += tone * leg[:, None]
        else:
            keep = 1.8 if scene == 2 else 0.15  # scene 2 leaves every pose hanging, like Muybridge
            for j, (age, pose, ink) in enumerate(dances):
                newest = j == len(dances) - 1
                along = st["order"][pose]
                left = 0.60 + 0.55 * np.exp(-age / 0.5) if newest else 0.75 * np.exp(-dances[j + 1][0] / keep)
                if left < 0.02:
                    continue
                out = np.clip((age / 0.3 - along) * 8, 0, 1)
                # held for a beat, then the weight leaves the feet and only the reaching limb is left
                out = out * np.clip((along - 0.42 * np.clip(age - 0.4, 0, 1.6)) * 20 + 1, 0, 1)
                if not newest:  # old poses are only stitches
                    out = out * (np.abs(along * 12 % 1.0 - 0.5) < 0.17)
                picture += inks[ink] * (st["bodies"][pose] * out * left)[:, None]
        foot = (0, 5, 1, 4)[st["foot"]]
        stamp = np.clip((0.27 - g.gaps[:, foot]) * 12, 0, 1) * np.exp(-st["stamp"] / 0.45)
        picture += (c["lamp"] * (1 - dye) + c["yellow"] * dye) * (1.1 * stamp)[:, None]
        if scene == 3:  # the negative: one lit frame turns through the cube and the dancer is a hole in it
            lean = TAU * (np.floor(clock) + min(1.0, clock % 1.0 * 4)) / 32
            frame = np.abs(np.cos(lean) * g.x + np.sin(lean) * g.z + 0.35 * g.y) < 0.21
            shape = np.clip(picture.max(axis=1), 0, 1)[:, None]
            stock = c["lamp"] * (1 - dye) * (1 - two) + c["cyan"] * two + c["magenta"] * dye
            rgb *= 1 - shape * show
            picture = stock * ((0.75 + 0.25 * ear.thump) * frame)[:, None] * (1 - shape)
        rgb += picture * show
