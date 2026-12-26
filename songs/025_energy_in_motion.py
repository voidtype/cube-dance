"""A dam, a turbine and a valley with no power. Energy is only ever in one of three places here.

THE TURBINE is one square face of the cube: hard blades of cold water light turning on it, and the
other three quarters of the cube is black. Each bass note (the hero) shoves the rotor and throws a
white-headed charge down one of the four WIRES to the far side. In the intro the charges are too weak
and die on the way, a bit further along every four bars. THE VALLEY is the opposite face: a street of
amber windows, and each charge that arrives switches the next house on.

Before a drop the blades choke down to white slivers, then one dark breath. The drop opens
the gate: a solid hard-sided block of water stands on the turbine from its first instant, crosses the
cube, and the houses come on where it lands. Between drops the gates shut and it floats: a still
reservoir surface tilts and rises, and the drowned town's lamp drifts under it, cut off dead level.
Drop one runs left to right. Drop two has a turbine at both ends, cold water against hot current, and
the charges collide mid-wire in an arc. Drop three stands the dam up: the turbine is the roof, water
falls down the posts one after another, the valley is the floor.
Through the choruses the sluice lets tilted sheets of water go, and later the valley sends amber ones
back: where the two cross, the frame burns white. Every eight bars the grid does another job: charges, a long screw turning through all
the wires, three-phase current, or night traffic in the lit valley.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, skin, slab, turned

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "01 - Energy In Motion (A.M.C Remix)", "artist": "", "bpm": 174, "seconds": 183}
SWATCHES = {"deep": "#003cff", "water": "#00c8e6", "foam": "#dcfaff", "lamp": "#ff8a14", "tail": "#ff2a08"}
KNOBS = {"flow": Knob(1.0, 0.3, 2.0), "valley": Knob(1.0, 0.0, 1.4)}
PADS = {"gate": Pad("fire", "foam"), "blackout": Pad("hold", "tail")}
HOUSES = 24  # round the valley's square
WAYS = ((0, 1, 2), (2, 1, 0), (1, 0, 2))  # which way the power runs in each drop, then across


def _dam(p, kind):
    """The cube as seen from the turbine: u runs from -1 (turbine) to 1 (valley)."""
    along, a, b = (p[:, i] for i in WAYS[kind])
    u = (along, 1 - 2 * np.abs(along), -along)[kind]
    big = np.maximum(np.abs(a), np.abs(b))
    ang = np.arctan2(b, a) / (2 * np.pi) % 1.0
    # Blades at the two ends of the second dam turn against each other
    ang = np.where((kind == 1) & (along > 0), 1 - ang, ang)
    wire = (a > 0) * 2 + ((b > 0) != (a > 0))  # in order round the shaft
    corner = np.minimum(np.abs(a), np.abs(b)) > 0.80  # on the wire itself, not its lacing
    if kind == 1:  # the towns hang in the middle of the wires, where the currents meet
        far = (u > 0.12) & corner
        house = np.where(far, wire * 6 + np.clip((along + 0.44) / 0.88 * 6, 0, 5.99).astype(int), 0)
        place = (along + 0.44) / 0.88 * 6 % 1
    else:
        far = (u > 0.82) & (big > 0.80)
        side = np.where(np.abs(a) > np.abs(b), np.where(a > 0, b, -b), np.where(b > 0, -a, a))
        quarter = np.where(np.abs(a) > np.abs(b), np.where(a > 0, 0, 2), np.where(b > 0, 1, 3))
        spot = (quarter + np.clip(side + 1, 0, 1.999) / 2) * HOUSES / 4
        house, place = np.where(far, spot.astype(int), 0), spot % 1
    window = far & (np.abs(place - 0.5) < 0.33)
    post = (np.minimum(np.abs(p[:, 0]), np.abs(p[:, 2])) > 0.80) & (p[:, 0] * p[:, 2] > 0)
    return {"post": post, "line": (p[:, WAYS[kind][0]] * (-1 if kind == 2 else 1)).astype(np.float32),
            "a": a.astype(np.float32), "b": b.astype(np.float32), "u": u.astype(np.float32), "ang": ang.astype(np.float32), "wire": wire, "on": corner & (np.abs(u) <= 1.1),
            "rotor": (u < -0.70) & (big > 0.70), "house": house, "window": window}


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    return {"hero": Hero("bass"), "score": Score(fade=False), "at": at, "xyz": cube.xyz.astype(np.float32),
            "dams": [_dam(p, i) for i in range(3)], "cars": Walkers(cube, 7), "order": cube.rng.permutation(HOUSES),
            "spin": 0.0, "push": 0.0, "phase": 0.0, "charges": [], "lit": np.zeros(HOUSES), "next": 0, "sent": 0,
            "gap": 9.0, "gate": 99.0, "arc": np.zeros(4), "rest": 0.0, "level": 0.2, "sway": 0.0, "wide": 0.0, "age": 0.0,
            "sheet": 99.0, "lean": 1.0}


def render(f, rgb):
    st, c, h, ear = f.state, f.colour, f.state["hero"], f.state["score"].ear
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st["charges"].clear()
        st["lit"][:], st["arc"][:], st["gate"], st["sheet"] = 0, 0, 99.0, 99.0
    beats = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    dam = st["dams"][max(0, s.drops - 1) % 3]
    u, wire, on = dam["u"], dam["wire"], dam["on"]
    if s.drop or f.pad["gate"].pressed:
        st["gate"], st["lit"][:] = 0.0, 0
        st["charges"].clear()
    st["gate"] = gate = min(99.0, st["gate"] + beats)
    first = not s.drops
    # Between drops the gates are shut
    calm = 0.0 if first or gate < 16 else float(np.clip((0.88 - s.storm) / 0.2, 0, 1))
    st["rest"] += (calm - st["rest"]) * (1 - np.exp(-beats / (3 if calm > st["rest"] else 0.3)))
    rest, run = st["rest"], 1 - st["rest"]
    st["age"] = 0.0 if f.discontinuity else st["age"] + beats * (alive > 0.3)
    act = min(3, int(st["age"] // 16))
    scene = -1 if first else ((0, 1, 2, 3), (0, 3, 1, 2), (0, 2, 3, 1))[(s.drops - 1) % 3][s.scene % 4]
    hush = 1.0 if s.togo > 1.6 else 0.0  # a held breath before the gate goes up
    choke = float(np.clip((s.togo - 2) / 14, 0, 1))  # the gates close down on the blades before a drop
    st["wide"] += ((scene == 1) - st["wide"]) * (1 - np.exp(-beats / 0.4))

    # --- the bass throws a charge ---------------------------------------------------
    st["gap"] += beats
    struck = h.note or first and (ear.kick or ear.snap)  # an intro may have no bass yet
    if struck and st["gap"] > 0.22 and alive > 0.2:
        st["gap"], st["push"] = 0.0, 1.0
        st["sent"] += 1
        if gate > 1.5 and rest < 0.6:
            st["charges"] = st["charges"][-9:] + [[st["sent"] * way % 4, -1.0]]
    st["push"] *= np.exp(-beats / 0.45)
    st["spin"] = (st["spin"] + way * beats * f.knob["flow"] * alive
                  * (0.045 + 0.17 * st["push"] * (0.6 + 0.4 * run)) * (1 - 0.6 * rest) * (1.5 - 0.5 * choke)) % 1.0
    st["phase"] = (st["phase"] + way * beats * f.knob["flow"] * (0.25 + 0.3 * st["push"])) % 12.0

    # --- the turbine: hard blades, with a white leading edge -------------------------------
    count = (1, 2, 3, 3)[act] if first else 4 if s.drops >= 3 else 3
    twist = 0.42 * (u + 1) * st["wide"]
    turn = ((st["spin"] - dam["ang"] - twist) * count) % 1.0
    duty = (0.13 * count if first else 0.44) * choke
    blade = turn < duty
    tip = turn < 0.07 * count / 3
    where = dam["rotor"] * (1.0 if scene != 3 else 0.25)
    if st["wide"] > 0.03:  # the shaft: the same blades screwed through the length of the cube
        where = np.maximum(where, on * (u < -1 + 2.1 * st["wide"]))
    power = where * alive * (0.55 + 0.45 * st["push"]) * (1 - 0.75 * rest)
    rgb += c["deep"] * (power * blade * 0.75)[:, None]
    rgb += c["water"] * (power * (turn < duty * 0.55) * 0.55)[:, None]
    rgb += c["foam"] * (power * tip * 1.1)[:, None]

    # --- three-phase: dashes sliding down the wires, each a third behind the last ----------------
    if scene == 2:
        wave = (u * 1.5 - st["phase"] * 2 + wire / 3) % 1.0
        dash = on * (np.abs(u) < 0.93) * (wave < 0.34) * run
        rgb += c["water"] * (dash * (0.25 + 0.5 * ear.rumble))[:, None]
        rgb += c["foam"] * (on * (np.abs(u) < 0.93) * (wave > 0.27) * (wave < 0.34) * run * 0.9)[:, None]

    # --- the wires under load: one opposite pair solid from end to end, the other pair next --------
    if not first and scene != 1 and run > 0.1 and gate > 2:
        turn4 = s.since / 4 % 2  # not the gate, which stops counting at 99
        drawn = u < -1.1 + 2.3 * min(1.0, 2.5 * (turn4 % 1))  # it draws itself out from the turbine
        live = on * (wire % 2 == int(turn4)) * drawn * run * (0.6 + 0.25 * st["push"])
        warm = dam["line"] > 0 if s.drops % 3 == 2 else np.zeros(len(u), bool)
        rgb += (c["deep"] * 0.55 + c["water"] * 0.35) * (live * ~warm)[:, None]
        rgb += c["lamp"] * (live * warm)[:, None]

    # --- night traffic: white one way, red behind ------------------------------------------
    if scene == 3 and run > 0.1:
        st["cars"].move(beats * (0.16 + 0.35 * st["push"]))
        cars = st["cars"].light(0.17)
        rgb += c["foam"] * (cars[:, :4].max(axis=1) * run)[:, None]
        rgb += c["tail"] * (cars[:, 4:].max(axis=1) * run * 1.2)[:, None]

    # --- sheets of water let go down the valley, and amber ones sent back --------------------
    every = 4 if s.drops >= 3 else 8
    if not first and rest < 0.3 and s.since > 6 and s.since // every != (s.since - beats) // every:
        st["sheet"], st["lean"] = 0.0, -st["lean"]
    st["sheet"] = min(99.0, st["sheet"] + beats)
    if st["sheet"] < 3.8 and rest < 0.5:
        there = -1.7 + 0.92 * st["sheet"]
        cold = there - dam["line"] - 0.5 * st["lean"] * dam["a"]
        sheet = np.abs(cold) < 0.24
        rgb[sheet] = c["deep"] * 0.5 + c["water"] * 0.55
        rgb[sheet & (cold < -0.13)] = c["foam"]
        if s.drops >= 2 or s.scene >= 2:
            hot = np.abs(there + dam["line"] - 0.5 * st["lean"] * dam["b"]) < 0.24
            rgb[hot] = c["lamp"]
            rgb[hot & sheet] = c["foam"]

    # --- the charges, the brightest thing ------------------------------------------------
    reach = (-0.45, 0.0, 0.45, 0.8)[act] if first else 1.0
    st["arc"] *= np.exp(-beats / 0.5)
    keep = []
    for one in st["charges"]:
        one[1] += beats * (1.5 if first else 2.4)
        lane, head = one
        if head > reach:
            if not first:
                st["arc"][lane] = 1.0
                for _ in range(2 if s.drops >= 2 else 1):
                    st["lit"][st["order"][st["next"] % HOUSES]] = 1.0
                    st["next"] += 1
            continue
        keep.append(one)
        behind = head - u
        mine = on * (wire == lane) * (behind > 0)
        fade = np.clip((reach - head) * 2.5, 0.1, 1) if first else 1.0
        soft = 0.35 if scene == 3 else 1.0
        rgb += c["water"] * (mine * (behind < 0.55) * 0.55 * fade * soft)[:, None]
        rgb += c["foam"] * (mine * (behind < 0.22) * 1.2 * fade * soft)[:, None]
    st["charges"] = keep
    if st["arc"].max() > 0.05 and scene in (0, 2):  # landing: a hot stub at the end of that wire
        rgb += c["foam"] * (on * (u > 0.74) * st["arc"][wire] ** 2 * 0.9)[:, None]

    # --- the valley ----------------------------------------------------------------------
    st["lit"] *= np.exp(-beats / (22 if rest > 0.5 else 13))
    glow = np.where(st["lit"] > 0.12, 0.3 + 0.7 * st["lit"], 0) * (1 - 0.35 * h.shine * (scene == 1))
    rgb += c["lamp"] * (dam["window"] * glow[dam["house"]] * f.knob["valley"])[:, None]

    # --- the reservoir: one still surface, tilting, that fills as the next drop comes ------------
    if rest > 0.02:
        st["sway"] += beats / 32
        near = np.clip(1 - s.togo / 64, 0, 1) if s.togo < 90 else 0.3
        st["level"] += (0.12 + 0.75 * near - st["level"]) * (1 - np.exp(-beats / 4))
        a = 2 * np.pi * st["sway"]
        water = turned(st["xyz"], yaw=a, pitch=0.30 * np.cos(a * 0.7), at=(0, -1.2 + 2.4 * st["level"], 0))
        rgb += c["water"] * (skin(slab(water, 0.0), 0.16) * rest * (0.55 + 0.45 * h.level))[:, None]
        # Two opposite posts stand solid in the water, up to the line, and brighten as it fills
        under = (dam["post"] * (water[:, 1] < -0.08)) * rest * (0.4 + 0.45 * near)
        rgb += (c["deep"] * 0.8 + c["water"] * 0.3) * under[:, None]
        # The drowned town: a lamp drifting round below, lit only as far up as the water
        deep_at = (1.25 * np.cos(a * 1.5), -1.5 + 2.0 * st["level"], 1.25 * np.sin(a * 1.5))
        town = ball(st["xyz"] - np.asarray(deep_at, np.float32), 0.85)
        drowned = (town < 0) & (water[:, 1] < -0.16)
        rgb += c["lamp"] * (drowned * rest * (0.3 + 0.4 * h.level))[:, None]
        rgb += c["foam"] * ((town < 0) * (np.abs(water[:, 1]) < 0.12) * rest * 0.8)[:, None]
    elif first:
        st["level"] = 0.12

    # --- the gate opens -------------------------------------------------------------------
    if gate < 5:
        kind = max(0, s.drops - 1) % 3
        # Already standing on the turbine when the beat lands. The third falls a post at a time.
        front = (-0.35, -0.6, -0.55)[kind] + 1.15 * gate
        if kind == 1:  # two solid blocks, amber and cold, face off across a dark gap for a beat, then close it
            front = min(front, -0.2 + 1.3 * max(0.0, gate - 0.9))
        edge = front - (0.28 * wire if kind == 2 else 0.0)
        back = -1.1 + 1.3 * max(0.0, gate - 0.9)
        wet = (u < edge) & (u > back)
        rgb *= np.where(u < edge, 0.25 + 0.15 * gate, 0.0)[:, None] if gate < 1.6 else min(1.0, 0.45 + 0.12 * gate)
        if gate > 1.0 and kind != 1:  # solid for a beat, then it breaks up
            wet &= (u * 3 - gate * 4 + wire * 0.25) % 1.0 < 0.62
        hot = wet & (dam["line"] > 0) if kind == 1 else np.zeros(len(u), bool)
        rgb[wet] = c["deep"] * 0.35 + c["water"] * 0.85
        rgb[hot] = c["lamp"] * 0.9 + c["tail"] * 0.1
        if kind != 1 and gate < 1.0:  # the blades, cut white through the block
            rgb[wet & blade] = c["foam"]
        rgb[np.abs(u - edge) < 0.11] = c["foam"]
        if front > 0.9:  # the streets come on outwards from the middle
            order = np.argsort(np.argsort(st["order"]))
            come = order < (front - 0.9) * 16
            st["lit"][come] = np.maximum(st["lit"][come], 1.0)
    rgb *= s.light * (0.06 + 0.94 * hush) * (0.05 if f.pad["blackout"].held else 1.0)
    if not hush:  # just the gate, a hard line waiting
        rgb += c["foam"] * (dam["rotor"] * (st["at"].arm < 0.35) * 0.35 * alive)[:, None]
    f.light("gate", c["foam"], 0.2 + 0.8 * st["push"])
