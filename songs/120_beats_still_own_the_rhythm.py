"""A 16 mm projector showing a reel of breakdancers, and the break itself is the dancer.

Leader: a clock hand wipes round the frame while eight cue lamps, the corners, count down one by one, and
then sprocket holes start to tug down the posts. Every snare throws a body, three joined limbs of
the cube, into a new freeze; every kick stamps a foot. In the breakdown the film sticks in the gate and burns:
holes with glowing rims eat what is left of the last pose. At the drop the film jumps the gate: a wide,
tilted strip lands as solid burning orange round a silver picture, then burns inwards and flips a
notch on every beat, while a broad teal projector beam whips from corner to corner. Where beam and film cross, the
lamp shows silver. After eight beats the dancer lands in the dark they leave. The first reel is silver and turns
two-strip halfway. The second drop is Technicolor: three dyed sheets land in register, so they are silver with
coloured fringes, then slip apart, and every overlap mixes a new ink. From here a second dancer answers from the
opposite corner a beat later. The third drop is the projector's shutter: three hard blades, one in each dye, turn
a notch a beat, and afterwards keep slicing the dancers' colours. A splice falls through whenever the scene cuts.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, Walkers, inside, slab, turned

API = 1
SONG = {"title": "Bachelors Of Science - Beats Still Own The Rhythm", "artist": "", "bpm": 176, "seconds": 397}
SWATCHES = {"silver": "#dfe8ff", "lamp": "#ffc878", "burn": "#ff4a08", "cyan": "#00b4d8",
            "magenta": "#ff0a78", "yellow": "#ffc400", "blue": "#3010ff", "green": "#10e040"}
KNOBS = {"dancer": Knob(1.0, 0, 1.5), "dirt": Knob(0.7, 0, 1.5)}
PADS = {"freeze": Pad("fire", "silver"), "colour": Pad("hold", "magenta")}

# Each body is a walk along three limbs, from the planted foot or hand to the head
POSES = ((0, 4, 6, 7), (5, 1, 0, 2), (1, 3, 7, 6), (4, 5, 7, 3), (0, 1, 5, 7), (5, 4, 6, 2), (4, 0, 2, 3), (1, 5, 4, 6))

# The corners the projector is thrown at, one a beat
AIMS = (5, 4, 7, 1, 6, 5, 0, 7)


def setup(cube):
    at = Place(cube)
    bodies, order = [], []
    for walk in POSES + tuple(tuple(p ^ 7 for p in walk) for walk in POSES):  # and the rival, seen through the middle
        body, along = np.zeros(cube.n, np.float32), np.full(cube.n, 9.0, np.float32)
        for i in range(3):
            idx, d = cube.route(walk[i], walk[i + 1])
            body[idx] = 1.0
            along[idx] = np.minimum(along[idx], (i + d) / 3)
        body += 0.7 * (at.gaps[:, walk[3]] < 0.2)  # the head
        bodies.append(body), order.append(along)
    holes = np.stack([np.linalg.norm(cube.xyz / 1.3 - p, axis=1) for p in
                      ((1.0, 0.25, 1.0), (-1.0, -0.6, 0.3), (0.1, 1.0, -1.0))])
    wobble = 0.10 * np.sin(5 * at.x + 3 * at.y) + 0.08 * np.sin(7 * at.z - 6 * at.y + 1) + 0.015 * at.grain
    corners = np.asarray(cube.corner_xyz, np.float32)
    return {
        "lens": corners[2], "corners": corners, "cues": Walkers(cube, 5),
        "hero": Hero("drums"), "score": Score(), "at": at, "bodies": bodies, "order": order,
        "holes": holes + wobble,
        "dial": (np.arctan2(at.x, at.y) / TAU) % 1.0,  # the clock face, seen from the front
        "clock": 0.0, "film": 0.0, "pull": 0.0, "stuck": 0.0, "turn": 0.0, "foot": 0, "stamp": 9.0,
        "dances": [[9.0, 0, 0]], "count": 0, "scratches": [], "hush": 0.0, "colour": 0.0, "two": 0.0, "cut": 9.0, "scene": 0,
        "frozen": 9.0, "held": 0.0,
    }


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        st["dances"] = st["dances"][-1:]
        st["scratches"].clear()
        st.update(clock=0.0, stuck=0.0, colour=0.0, cut=9.0, scene=s.scene, frozen=9.0)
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

    # With no breakdown before the next chorus, the gate closes on the dancers over the last sixteen beats, and the rival leaves first
    gate = float(np.clip(s.togo / 16, 0, 1)) if s.drops and s.since > 20 else 1.0

    # Three wedges of a shutter seen from the front, a notch further on each beat
    tick = np.floor(clock) + min(1.0, clock % 1.0 * 4)
    blade = (st["dial"] + 0.03 * g.z - tick / 9) % 1.0 * 3
    dyes = np.stack([c["cyan"], c["magenta"], c["yellow"]])

    # --- the film: a claw tugs it down a notch on each beat, then it stands still ------------
    if ear.beat and drive > 0.4:
        st["pull"] += 0.25
    st["film"] += (st["pull"] - st["film"]) * (1 - np.exp(-beats / 0.10))
    hole = np.abs((g.y * 3.5 + st["film"]) % 1.0 - 0.5) < 0.17
    if storm > 0.6:  # one far post, then none, then all four, then the near pair
        threaded = (g.quarter == 1, np.zeros(f.cube.n, bool), np.ones(f.cube.n, bool), g.quarter % 2 == 0)[scene]
    else:
        threaded = (act >= 1) * (g.quarter % 2 == (act == 3))
    perf = g.post * hole * threaded * run * alive * (roll == 0) * (0.30 + 0.12 * ear.thump)
    rgb += (c["lamp"] * perf[:, None])

    # --- the leader: a hand wipes the grey away, and a lamp goes out for every turn ---------
    lead = run * alive * max(1.0 - 1.5 * storm, 0.0) * (1.0 if act < 3 else 0.5)
    if scene == 3:
        lead = 0.6 * storm * run * gate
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
        land = float(np.clip(1 - (now - 1) * 3, 0, 1))  # 1 through the first beat, then it snaps narrow
        # the beam: a cone out of one back corner, thrown at another corner on every beat
        step, swing = int(now), min(1.0, now % 1.0 * 5)
        aim = st["corners"][AIMS[(step - 1) % 8]] * (1 - swing) + st["corners"][AIMS[step % 8]] * swing - st["lens"]
        ray = xyz - st["lens"]
        deep = ray @ (aim / np.linalg.norm(aim))
        wide = np.sqrt(np.maximum(np.square(ray).sum(axis=1) - deep * deep, 0))
        first = s.drops <= 1  # the first drop throws a broader beam, there from the very hit
        beam = inside(wide - 0.08 - (0.34 if first else 0.23) * np.maximum(deep, 0)) * (1.0 if first else 1 - land)
        hit = 0.78 + 0.22 * np.exp(-(now % 1.0) / 0.3)
        lean, lift = notch * TAU / 16, 0.25 * np.sin(notch * TAU / 8)
        if s.drops <= 1:  # one strip of film: a silver picture between burning borders
            half = 0.58 + 0.32 * land
            seen = turned(xyz, 0.5, lean + 0.75, 0.45, at=(0, lift, 0))
            deepin = half - np.abs(seen[:, 1])
            film = inside(-deepin)  # unbroken, so it reads as one block from ten metres
            core = inside(0.40 + 0.20 * land + 0.05 * np.maximum(now - 1, 0) - deepin)  # burns inwards, beat by beat
            paint = c["burn"] * (film * (1 - core))[:, None] + c["silver"] * (film * core)[:, None]
            ray_ink = c["cyan"]
        elif s.drops % 2 == 0:  # three dyes that land in register and slip
            half, slip = 0.34 + 0.34 * land, 0.42 * min(max(notch - 1, 0), 5)
            a, b, d = (inside(slab(turned(xyz, 2.3 + 0.5 * slip * i, 0.8 - lean + slip * i, 0.5,
                                          at=(0, lift + 0.24 * land * i, 0)), half)) for i in (-1, 0, 1))
            paint = sum(c[n] * v[:, None] for n, v in (
                ("cyan", a * (1 - b) * (1 - d)), ("magenta", b * (1 - a) * (1 - d)), ("yellow", d * (1 - a) * (1 - b)),
                ("blue", a * b * (1 - d)), ("burn", b * d * (1 - a)), ("green", a * d * (1 - b)),
                ("silver", a * b * d)))
            film = np.maximum(np.maximum(a, b), d)
            ray_ink = c["lamp"]
        else:  # the shutter
            off = blade % 1.0
            film = np.clip((0.46 + 0.14 * land - off) * 40, 0, 1)
            lip = film * (off < 0.07 + 0.23 * land)  # a silver leading edge
            paint = dyes[blade.astype(int) % 3] * (film * (1 - lip))[:, None] + c["silver"] * lip[:, None]
            ray_ink = c["lamp"]
        both = beam * film
        rgb += paint * ((1 - both) * hit)[:, None]
        rgb += ray_ink * (beam * (1 - both) * 0.8 * hit)[:, None]
        rgb += c["silver"] * (both * hit)[:, None]
        st["cues"].move(beats)
        rgb += c["lamp"] * st["cues"].light(0.2).max(axis=1)[:, None] * (1 - land)

    # --- the splice: a tilted strip drops through in four jerks as the scene cuts ------------------
    if s.scene != st["scene"]:
        st["cut"] = 0.0 if s.scene > 0 and storm > 0.6 and roll == 0 else 9.0
        st["scene"] = s.scene
    st["cut"] += beats
    if st["cut"] < 4:
        fall = 1.2 - 0.75 * (np.floor(st["cut"]) + min(1.0, st["cut"] % 1.0 * 4))
        seen = turned(f.cube.xyz, 0.7 + s.scene, 0.0, 0.45, at=(0, fall, 0))
        strip_of = inside(slab(seen, 0.24)) * (np.abs(seen[:, 0] * 2.2 % 1.0 - 0.5) < 0.33)
        splice = c["burn"] * (1 - dye) + dyes[s.scene % 3] * dye
        rgb *= (1 - 0.8 * strip_of)[:, None]
        rgb += splice * (strip_of * 0.95 * storm * run)[:, None]
    # --- the film sticks and burns ----------------------------------------------------------------------
    if hush > 0.02:
        old = st["bodies"][dances[-1][1]]
        size = np.array([1.0, 0.75, 0.6]) * 0.22 * np.sqrt(st["stuck"]) - np.array([0.0, 0.35, 0.6])
        edge = (st["holes"] - (size + 0.05 * np.sin(TAU * clock / 16 + np.arange(3)))[:, None]).min(axis=0)
        burnt = np.clip(-edge * 5, 0, 1)
        rim = np.clip(2.2 - np.abs(edge) / 0.045, 0, 1)
        char = np.clip(edge * 2.5, 0, 1)
        breath = 0.6 + 0.6 * ear.voice
        rgb += c["silver"] * (old * char * 0.35 * hush * alive)[:, None]
        rgb += c["burn"] * (rim * 1.1 * breath * hush * alive)[:, None]
        rgb += c["lamp"] * ((0.5 * np.exp(-np.square(edge / 0.035)) + 0.07 * burnt * breath
                             * (0.6 + 0.4 * np.sin(TAU * (g.grain + clock / 8)))) * hush * alive)[:, None]

    rgb *= (1 - 0.35 * h.shine * storm * (roll == 0)) * s.light * (s.light if s.togo < 1.5 else 1.0)

    # The body last, on top. It snaps out along its limbs and holds the freeze.
    show = (0.45 + 0.55 * gate) * run * alive * k["dancer"] * s.hero_light * (s.hero_light if s.togo < 1.5 else 1.0) * (0.0 if act < 2 else 0.42 + 0.58 * storm) * (roll == 0)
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
                # (in the plain scene two limbs stay, until the gate starts to close)
                shed = 1.6 - 0.75 * gate * (scene == 0)
                out = out * np.clip((along - 0.42 * np.clip(age - 0.4, 0, shed)) * 20 + 1, 0, 1)
                if not newest:  # old poses are only stitches
                    out = out * (np.abs(along * 12 % 1.0 - 0.5) < 0.17)
                picture += inks[ink] * (st["bodies"][pose] * out * left)[:, None]
            if s.drops >= 2 and scene == 0:  # the rival answers a beat later. Where they touch, silver
                age, pose, ink = dances[-1]
                if age < 1 and len(dances) > 1:
                    age, pose, ink = dances[-2][0], dances[-2][1], dances[-2][2]
                late = age - 1
                reach = np.clip((late / 0.3 - st["order"][pose + 8]) * 8, 0, 1) * st["bodies"][pose + 8]
                reach = reach * 0.9 * gate * np.exp(-max(late - 1.5, 0) / 0.5)
                meet = np.minimum(reach, picture.max(axis=1))[:, None]
                picture += inks[(ink + 1) % 3] * reach[:, None]
                picture += (c["silver"] - picture) * np.clip(meet * 1.5, 0, 1)
            if s.drops >= 3 and s.drops % 2 == 1:  # the shutter goes on slicing them into the three dyes
                picture = dyes[blade.astype(int) % 3] * picture.max(axis=1)[:, None]
        foot = (0, 5, 1, 4)[st["foot"]]
        stamp = np.clip((0.27 - g.gaps[:, foot]) * 12, 0, 1) * np.exp(-st["stamp"] / 0.45)
        picture += (c["lamp"] * (1 - dye) + c["yellow"] * dye) * (1.1 * stamp)[:, None]
        if scene == 3:  # the negative: one lit frame turns through the cube and the dancer is a hole in it
            lean = TAU * (np.floor(clock) + min(1.0, clock % 1.0 * 4)) / 32
            frame = np.abs(np.cos(lean) * g.x + np.sin(lean) * g.z + 0.35 * g.y) < 0.20 * (0.3 + 0.7 * gate)
            if gate == 1:  # and the two opposite posts it swings past stand solid, changing sides every eight beats
                frame = frame | (g.post & (g.quarter % 2 == int(np.sin(2 * lean + 0.01) > 0)))
            shape = np.clip(picture.max(axis=1), 0, 1)[:, None]
            stock = c["lamp"] * (1 - dye) * (1 - two) + c["cyan"] * two + c["magenta"] * dye
            rgb *= 1 - shape * show
            picture = stock * ((0.75 + 0.25 * ear.thump) * frame)[:, None] * (1 - shape)
        rgb += picture * show

    # --- the pads, on top of everything, so they answer in any scene ------------------------------
    held = st["held"] = ease(st["held"], float(f.pad["colour"].held), 0.12)
    if held > 0.01:  # the shutter slices whatever is lit into the three dyes, and two far posts take ink
        level = np.clip(rgb.max(axis=1), 0, 1)
        level = np.maximum(level, 0.85 * g.post * (g.quarter % 2 == 0))
        tone = dyes[blade.astype(int) % 3]
        tone = np.where((g.post * (g.quarter % 2 == 0) > 0)[:, None],
                        np.where((g.quarter == 0)[:, None], c["magenta"], c["cyan"]), tone)
        rgb += (tone * level[:, None] - rgb) * held
    if f.pad["freeze"].pressed:
        st["frozen"] = 0.0
    if st["frozen"] < 3:  # one whole body, held still in silver while the rest of the picture dips
        frozen = st["frozen"]
        hold = min(1.0, (3 - frozen) * 2)
        body = np.clip(st["bodies"][dances[-1][1] if frozen == 0 else st["pose"]], 0, 1)
        if frozen == 0:
            st["pose"] = dances[-1][1]
        rgb *= 1 - 0.75 * hold
        rgb += (c["silver"] - rgb) * (body * hold)[:, None]
    st["frozen"] += beats
