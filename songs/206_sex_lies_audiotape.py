"""A motel room at 3 a.m. with a cassette recorder running, and the whole cube is the cassette.

Two opposite sides are the reels: three hard spokes turn round each square, one reel emptying as
the other fills, with tape running along the four edges between them. The hero is the strip light:
every synth stab strikes one cold fluorescent tube, high stabs on the ceiling and low ones on the
floor, and as it dies only its two ends still glow green. A red bulb swings on its wire along the ceiling with the kick.
The intro is the bulb and the tube alone, then the tape, then the reels. The breakdown presses
stop: the reels run down, and the headlights of a passing car slide through the blinds.
Drop one presses play: both reels slam on solid, one cold white and one orange, trade colours every
two beats and break into spokes. Drop two snaps the tape: it tears apart from the middle, the reels
turn backwards and loose tape wriggles over the frame. After that two flat ribbons of tape tumble
through the room, white where they cross, and at last a magnet drifts by and wipes the recording.
Every scene of the choruses ends on a splice: the picture cuts out and for two beats plain leader
tape runs through, one solid line on the floor and one on the ceiling across from it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, slab, turned

API = 1
SONG = {"title": "Sex Lies Audiotape (Redux Mix)", "artist": "Deadmau5", "bpm": 128, "seconds": 396}
SWATCHES = {"bulb": "#ff0c04", "tube": "#d2fff0", "gas": "#00a878", "tape": "#ff6410",
            "neon": "#ff1478", "sodium": "#ffb040"}
KNOBS = {"tubes": Knob(1.0, 0, 1.4), "tape speed": Knob(1.0, 0.2, 2.5)}
PADS = {"tube": Pad("fire", "tube"), "blinds": Pad("hold", "sodium"), "chew": Pad("hold", "neon")}
TUBES = ((1, 8, 9, 7), (0, 6, 2, 4), (10, 5, 3, 11))  # floor, posts, ceiling: each strike crosses the room
FIRST = (10, 7, 3, 9)  # the few that work before the tape is rolling
LOOSE = ("tape", "bulb", "ribbons", "reels", "blinds", "magnet", "ribbons", "tape", "magnet", "bulb", "ribbons")


def setup(cube):
    g = Place(cube)
    flat = np.abs(np.stack((g.x, g.y, g.z), 1))
    way = flat.argmin(axis=1)  # which way each light's edge runs
    along = np.take_along_axis(flat, way[:, None], 1)[:, 0]
    reels = []
    for u, v, side in ((g.z, g.y, g.x), (g.x, g.y, g.z)):  # the cassette can lie either way round
        reels.append((np.arctan2(v, u) / (2 * np.pi) % 1.0, side > 0, np.abs(side) > 0.86, side))
    head = g.edge == g.edge[np.argmin(np.abs(g.x) + np.abs(g.y + 1) + np.abs(g.z - 1))]
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": g, "way": way, "along": along,
            "reels": reels, "loose": Walkers(cube, 5), "trail": np.zeros(cube.n, np.float32),
            "spool": 0.0, "speed": 0.0, "wound": 0.15, "clock": 0.0, "struck": [], "count": 0,
            "xyz": cube.xyz.astype(np.float32), "head": head, "wiped": np.zeros(cube.n, np.float32),
            "middle": 0.5, "turn": -1, "into": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["struck"].clear()
        st["trail"][:] = 0
        st["wiped"][:] = 0
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    clock, calm = st["clock"], s.drive < 0.5
    second, wild = s.drops >= 2, s.storm > 0.5

    # Which part of the room we're looking at
    turn = int(s.scene)
    st["into"] = 0.0 if turn != st["turn"] else st["into"] + beats
    st["turn"] = turn
    if calm:
        look = "blinds"
    elif wild:
        look = LOOSE[turn % len(LOOSE)] if second or turn > 3 else ("reels", "bulb", "tape", "blinds")[turn % 4]
    elif s.drops:
        look = ("reels", "bulb")[turn % 2]
    else:
        look = ("room", "tape line", "reels", "blinds", "bulb", "reels")[min(s.opened // 32, 2 + s.opened // 32 % 4)]
    pulled, chewed = f.pad["blinds"].held, f.pad["chew"].held
    if pulled:
        look = "blinds"
    if chewed:
        look = "tape"
    held = pulled or chewed
    opening = s.since < 8
    lying = (turn // 4) % 2 if wild else 0
    angle, right, face, side = st["reels"][lying]
    tape_edge = st["way"] == (0 if lying == 0 else 2)

    # The motor. It runs down in the breakdown, and backwards once the tape has snapped.
    goal = 0.0 if calm else (1.6 if wild else 1.0) * (-1 if second else 1)
    st["speed"] += (goal - st["speed"]) * (1 - np.exp(-beats / (6.0 if calm else 0.7)))
    step = st["speed"] * beats * f.knob["tape speed"] * (0.55 + 0.9 * ear.thump)
    st["spool"] += 0 if f.freeze else -step if f.reverse else step
    st["wound"] = 0.5 - 0.36 * np.cos(st["spool"] * 0.035)
    spool, wound = st["spool"], st["wound"]
    tape = c["neon"] if second else c["tape"]

    # --- the reels --------------------------------------------------------------
    if look == "reels" or opening:
        full = np.where(right, wound, 1 - wound)  # one empties as the other fills
        broad = 0.10 if wild else 0.0  # heavier blades in the choruses
        pace = np.where(right, 0.052 / (0.5 + wound), 0.052 / (1.5 - wound))
        wide = 0.13 + broad + 0.22 * full
        play = opening and not second
        if play:
            wide = np.maximum(wide, (1.0, 0.70, 0.52, 0.40)[int(s.since / 2)])  # solid, then it breaks into spokes
        elif opening and s.since < 2:
            wide = np.maximum(wide, 0.62)  # the snap: broad blades, thrown backwards
        lit = face & ~tape_edge & ((angle * 3 - spool * pace * 3) % 1.0 < wide)
        if play:
            cold = lit & (right == (int(s.since / 2) % 2 == 0))
            rgb += tape * ((lit & ~cold) * alive * 0.95)[:, None] + c["tube"] * (cold * alive * 0.9)[:, None]
        else:
            rgb += tape * (lit * alive * (0.9 if opening else 0.5 + 0.2 * wild + (0.5 - 0.2 * wild) * ear.thump))[:, None]
    # --- the tape between them ----------------------------------------------------
    if look in ("reels", "tape line") and not (opening and second):
        dash = (side * 1.5 - spool * 0.5) % 1.0 < 0.30
        some = tape_edge & (np.abs(side) < 0.86) & (g.y < 0 if look == "reels" else (g.y < 0) & (g.z + g.x * lying > 0))
        rgb += tape * (some * dash * alive * 0.85)[:, None]
    if opening and second:  # it snaps, and the torn ends fly apart
        torn = 0.10 + s.since * 0.32
        gap = np.abs(side) - torn
        rgb += c["neon"] * (tape_edge * (gap > 0) * alive)[:, None]
        rgb += c["tube"] * ((np.abs(gap) < 0.07) * alive)[:, None]

    # --- chewed tape, loose on the frame -------------------------------------------
    st["trail"] *= np.exp(-beats / 1.5)
    if look == "tape":
        st["loose"].move(beats * (0.32 + 0.7 * ear.thump) * (2.0 if chewed else 1.0) * np.linspace(0.75, 1.25, 5))
        np.maximum(st["trail"], st["loose"].light(0.40 if chewed else 0.26 if wild else 0.17).max(axis=1), out=st["trail"])
    if st["trail"].max() > 0.05:
        curl = (st["along"] * 5 + clock * 0.5) % 1.0 < (1.0 if chewed else 0.72)  # hard-edged creases
        head = np.clip(st["trail"] * 5 - 4, 0, 1)
        body = np.clip((st["trail"] - 0.13) * 6, 0, 1) * curl * 0.95
        rgb += (tape * body[:, None] + c["sodium"] * head[:, None]) * alive

    # --- two ribbons of tape tumbling through the room, white where they cross ---------
    if look == "ribbons" and not opening:
        late = turn >= 6
        thick = 0.13 + 0.15 * ear.thump
        a = slab(turned(st["xyz"], 0.045 * spool, 0.55 + 0.10 * spool, 0.0, (0.0, 0.35, 0.0)), thick) < 0
        b = slab(turned(st["xyz"], 1.9 - 0.06 * spool, 1.2, 0.07 * spool, (0.3, 0.0, -0.3)), thick * (1.5 if late else 1)) < 0
        rgb += c["neon"] * ((a & ~b) * alive)[:, None] + (c["bulb"] if late else c["tape"]) * ((b & ~a) * alive)[:, None]
        rgb += c["tube"] * ((a & b) * alive)[:, None]

    # --- a magnet drifts by and wipes the tape, which slowly records again -----------------
    if look == "magnet" and not opening:
        way = clock * np.pi / 8
        spot = (1.15 * np.cos(way), 0.95 * np.sin(way * 0.75), 1.15 * np.sin(way))
        gap = ball(st["xyz"] - np.array(spot, np.float32), 0.95 + 0.15 * ear.thump)
        st["wiped"] = np.where(gap < 0, 1.0, st["wiped"] - beats / 9)
        code = (st["along"] * 2.5 + 0.35 * g.lane - spool * 0.2) % 1.0 < 0.55
        rgb += tape * (code * (st["wiped"] <= g.grain * 0.25) * alive * (0.55 + 0.3 * ear.thump))[:, None]
        rgb += c["tube"] * ((np.abs(gap) < 0.09) * alive)[:, None]

    # --- blinds, and a car going by outside -------------------------------------------
    if look == "blinds":
        across = g.z if turn % 2 else g.x
        tilt = 0.40 * np.sin(clock * 2 * np.pi / 32)
        slat = (g.y * 3.0 + tilt * 3 * across + 0.12 * clock * calm) % 1.0 < (0.42 if calm else 0.52)
        lap = clock / (16 if calm else 8)
        beams = np.zeros(g.n, np.float32)
        for k, lamp in enumerate((0.0, 0.17) if calm else (0.0, 0.5)):
            off = np.abs((g.around - lap * (1 if k == 0 or calm else -1) - lamp + 0.5) % 1.0 - 0.5)
            beams = np.maximum(beams, off < (0.065 if calm else 0.10))
        if pulled:  # someone yanks the cord: a car outside every wall at once
            beams = np.maximum(beams, (g.around * 4 - lap * 4) % 1.0 < 0.55)
        rgb += c["sodium"] * (beams * slat * alive * (1.4 if calm or pulled else 0.75 + 0.25 * ear.thump))[:, None]
        # the neon sign stays on across the road, on one side only
        sign = (across < -0.86) * slat * (1 - beams)
        rgb += c["neon"] * (sign * alive * (0.30 if calm else 0.25 + 0.5 * ear.crack))[:, None]

    # --- the red bulb on its wire ------------------------------------------------------
    swing = np.sin(clock * np.pi / 4)
    bx, by, bz = 1.05 * swing, 0.95 - 0.30 * (1 - swing**2), 0.95
    far = np.sqrt((g.x - bx) ** 2 + (g.y - by) ** 2 + (g.z - bz) ** 2)
    glow = 0.30 + 0.9 * ear.thump * s.drive
    if look == "bulb":  # near enough to throw the shadows of the blinds right across the room
        fan = np.arctan2(g.y - by, g.x - bx) / (2 * np.pi)
        ray = (fan * 9 + 0.3 * swing) % 1.0 < 0.42
        reach = 1.2 + 1.3 * ear.thump
        rgb += c["bulb"] * (ray * (far < reach) * alive * (0.45 + 0.6 * ear.thump))[:, None]
    shown = 1.0 if look in ("room", "tape line", "bulb") or calm else 0.0
    rgb += c["bulb"] * ((far < 0.34 + 0.22 * ear.thump) * glow * shown * alive)[:, None]

    # Hiss: the hats crackle on the bottom front edge, where the tape head is
    rgb += c["gas"] * (st["head"] * ((g.grain * 7 + clock * 3.7) % 1.0 < 0.22) * ear.air * alive * 0.8)[:, None]

    # The room is dim until play is pressed
    hush = 0.35 + 0.65 * np.clip(s.togo / 12, 0, 1)  # someone turns it down before the drop
    cut = wild and not opening and not held and st["into"] > 30
    splice = 0.0 if cut else 1.0
    light = s.light
    if held:  # a hand on a pad beats the volume knob
        hush, light = max(hush, 0.8), max(light, 0.8)
    duck = 0.0 if opening else (0.15 if calm else 0.5) * h.shine * min(1.0, f.knob["tubes"])
    rgb *= (1.4 if opening else 0.66 + 0.64 * s.storm) * light * hush * splice * (1 - duck)
    if cut:  # leader tape runs in from one end, floor on one side, ceiling on the other
        over = g.x if lying else g.z
        run = side * (1 if turn % 2 else -1) < -1.4 + 5.6 * (st["into"] - 30)
        leader = tape_edge & ((g.y > 0) == (over > 0)) & run
        rgb += tape * (leader * alive * s.light * hush * 1.1)[:, None]

    # --- the strip lights ----------------------------------------------------------------
    if h.note or f.pad["tube"].pressed:
        st["count"] += 1
        n = st["count"]
        if s.opened < 64 and not s.drops:
            lamp = FIRST[n % (2 if s.opened < 32 else 4)]
        else:  # the brighter the stab, the higher the tube
            off = h.pitch - st["middle"]
            lamp = TUBES[1 + (off > 0.05) - (off < -0.05)][n % 4]
        st["middle"] += (h.pitch - st["middle"]) * 0.12
        pair = TUBES[n % 3][(n + 2) % 4] if second and wild and turn >= 5 else -1  # late on they strike in twos
        st["struck"] = st["struck"][-2:] + [[0.0, 0.0, lamp, pair]]
    for one in st["struck"]:
        one[0] += beats
        one[1] += 0.0 if h.on and one is st["struck"][-1] and one[0] < 1.0 else beats
        fade, gas = np.exp(-one[1] / 0.16), np.exp(-one[1] / 0.6)
        if gas < 0.04:
            continue
        lamp = ((g.edge == one[2]) | (g.edge == one[3])) & (st["along"] < 0.93)
        lit = lamp & (st["along"] > 0.75 - 9 * one[0])
        ends = lamp & (st["along"] > 0.66)  # a dying tube glows at its two ends
        power = f.knob["tubes"] * alive * s.hero_light
        rgb += c["tube"] * (lit * (1.25 * fade * power))[:, None]
        rgb += c["gas"] * (ends * (0.8 * gas * (1 - fade) * power))[:, None]
    st["struck"] = [one for one in st["struck"] if one[1] < 2]
