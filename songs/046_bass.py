"""The cube is one subwoofer and the bass is its voice coil. Every bass note throws a paper cone along
the box: the frame is lit only where the cone cuts it, and the distance it has travelled fills in deep blue.

1. Standby: a red amp light in one corner, the only thing never switched off. It flares when the cone
   over-travels, and it's what is left in the blackout before a drop.
2. The driver is built rail by rail: the intro gives the cone one rail, then two, then all four.
3. The grille: a perforated square in front of the cone. Each snare rattles two of its sides, then the next two.
4. Dust: with the power down, copper grains settle on the frame into the still points of a slow
   standing wave, as sand does on a plate, and hop to a new pattern as the bass changes. After the first
   drop most of the frame stays dark: a pressure wave swells out of the lamp, later one out of the far corner
   too, white where they meet or cross a grain, and the grains behind them shine: a few at first, the whole frame in the end.
5. The surround: in the chorus two sides of the box's mouth stand solid blue, an L that turns a corner every second snare.
In the chorus every bass note also blows a puff of air: a dot leaves the cone on each rail, turns the corner
onto the grille and meets its neighbour halfway.
The first drop slams the paper flat against its grille, a solid white square, then the grille flies off down
the box as a ring of holes. The second fires up, with the slice already missing and burning copper down the box, and the grille falls in four
pieces. The third has two cones, and they punch one after the other. Every eight bars the box is stood another way: facing you, firing up, then two cones back to back. From the second
drop the cone is blown: a slice is torn out of it, its lips glow hot copper, and the tear goes round.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Bass", "artist": "A.M.C", "bpm": 174, "seconds": 275}
SWATCHES = {"box": "#0018d8", "paper": "#9fdcff", "coil": "#ff6a1c", "standby": "#ff0818"}
HALF = 1.3
# Which way the box stands, eight bars at a time: 0 facing you, 1 firing up, 2 back to back
STANDS = ((0, 1, 2), (1, 0, 2), (2, 1, 0))


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    ways = []
    # depth runs from the magnet (-1.3) to the grille (1.3), whichever way the box is stood
    for depth, a, b in ((z, x, y), (y, z, x), (2 * np.abs(x) - HALF, y, z)):
        flat = np.maximum(np.abs(a), np.abs(b))
        rim, hole = (depth > 1.12) & (flat > 1.0), np.where(np.abs(a) > np.abs(b), b, a)
        side = np.where(np.abs(a) > np.abs(b), np.where(a > 0, 0, 2), np.where(b > 0, 1, 3))
        # A puff's road: up the rail to the grille at 1.3, then along its side to the middle at 2.6
        ends = (np.abs(depth) > 1.12) | (np.abs(depth) > 0.9) & (np.minimum(np.abs(a), np.abs(b)) < 0.95)
        road = np.where(ends, np.where(depth > 0, 2 * HALF - np.abs(hole), -9.0), depth)
        ways.append({"side": side, "road": road.astype(np.float32), "depth": depth, "bow": 0.95 * (np.hypot(a, b) - HALF),
                     "turn": np.arctan2(b, a) / (2 * np.pi) % 1.0,
                     "rail": (a > 0) * 1 + (b > 0) * 2,
                     "hole": hole, "rim": rim})
    lamp = np.linalg.norm(cube.xyz - cube.corner_xyz[5], axis=1)
    far = np.linalg.norm(cube.xyz + cube.corner_xyz[5], axis=1)
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "ways": ways, "lamp": lamp, "far": far,
            "puffs": np.full(5, 9.0), "next": 0, "snares": 0, "right": x > 0,
            "sum": x + y + z, "u": -0.8, "v": 0.0, "mean": 0.4, "rattle": 0.0, "shake": 0.0,
            "tear": 0.0, "mode": 2.0, "want": 2.0, "over": 0.0, "note": 0.0, "phase": 0.0, "way": 0, "dust": 0.0, "laid": 0.0}


def render(f, rgb):
    S, c = f.state, f.colour
    h, g = S["hero"], S["at"]
    s = S["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        S.update(u=-0.8, v=0.0, rattle=0.0, over=0.0, note=0.0, dust=0.0, laid=0.0)
        S["puffs"][:] = 9.0
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    torn = s.drops >= 2 and storm > 0.4

    # --- the voice coil: a weight on a spring, thrown by what the bass does -----------------
    S["mean"] += (h.pitch - S["mean"]) * (1 - np.exp(-beats / 12))
    if h.note:
        S["note"] = 1.0
        S["v"] += 3.0
    if ear.beat:
        S["v"] += 10.0 if storm > 0.4 else 5.5
    if s.drop:
        S["u"], S["v"] = -1.3, 16.0
    S["note"] *= np.exp(-beats / 0.5)
    goal = -0.85 + 0.3 * storm + (0.75 * h.level + 2.6 * (h.pitch - S["mean"])) * alive * (0.35 + 0.65 * max(drive, storm))
    step = min(beats, 0.25) / 4
    for _ in range(4):
        S["v"] += (22 * (goal - S["u"]) - 5.5 * S["v"]) * step
        S["u"] += S["v"] * step
    if S["u"] > 1.25:
        S["u"], S["v"] = 1.25, -0.3 * S["v"]
        S["rattle"] = 1.0
    S["u"] = max(S["u"], -1.25)
    u = S["u"]
    S["over"] = max(S["over"] * np.exp(-beats / 0.4), float(u > 0.5))

    # --- which way the box stands -----------------------------------------------------------
    S["way"] = STANDS[(s.drops - 1) % 3][s.scene % 3] if s.drops and storm > 0.3 else S["way"] if s.drops else 0
    w = S["ways"][S["way"]]
    if s.drop:  # the missing slice starts opposite the amp light
        S["tear"] = float(w["turn"][S["lamp"].argmin()] + 0.5) % 1.0
    depth = w["depth"]
    act = 3 if s.drops else min(2, s.opened // 16)
    rails = np.array([(1, 0, 0, 0), (1, 0, 0, 1), (1, 1, 1, 1), (1, 1, 1, 1)][act], np.float32)[w["rail"]]
    floats = float(np.clip((s.calm - 3) / 5, 0, 1)) * (1 - storm)
    # Dust settles as the power goes, and a stray beat in the build doesn't sweep it all away
    S["dust"] = 0.0 if s.drop else max(floats, S["dust"] * np.exp(-beats / 24) * (s.drops > 0)) * (storm < 0.75)
    S["laid"] = S["laid"] + beats if S["dust"] > 0.05 else 0.0
    dust, laid = S["dust"], S["laid"]

    # --- the travel: the cone's own path, from the magnet up to the paper --------------------
    cone = depth - (u + w["bow"])
    behind = np.clip(-cone / 0.03, 0, 1) * np.clip((depth + 1.12) / 0.03, 0, 1)
    wake = np.exp(np.minimum(cone, 0) / (0.42 + 0.3 * storm))
    paper = skin(cone, 0.13 + 0.07 * storm)
    hot = np.zeros_like(cone)
    if torn:  # a slice is gone and the lips of the tear glow
        S["tear"] = (S["tear"] + beats / 16) % 1.0
        gap = np.abs((w["turn"] - S["tear"] + 0.5) % 1.0 - 0.5)
        whole = gap > 0.2
        hot = np.clip(1 - np.abs(gap - 0.17) / 0.045, 0, 1) * (cone < 0.05)
        hot = (hot > 0.35) * 1.0
        behind, paper = behind * whole, paper * whole
    power = alive * rails * (1 - 0.9 * floats)
    rgb += c["box"] * (behind * wake * power * (0.35 + 0.65 * h.level))[:, None]
    rgb += c["coil"] * (hot * alive * storm * (0.5 + 0.5 * S["note"]))[:, None]

    # --- air: each bass note blows a dot up every rail, round the corner and along the grille ---
    puffs = S["puffs"]
    puffs += beats * 1.9
    if h.note and storm > 0.4 and s.since > 4:
        puffs[S["next"]] = max(u, -1.0) + 0.3
        S["next"] = (S["next"] + 1) % len(puffs)
    late = 0.45 * w["rail"] if s.drops >= 2 else 0.0  # once blown, the four rails fire one by one
    for p in puffs[puffs < 2 * HALF + 1.35]:
        dot = inside(np.abs(w["road"] - (p - late)) - 0.10) * (cone > 0)
        rgb += c["coil" if s.drops >= 3 else "paper"] * (dot * alive * storm * 0.9)[:, None]

    # --- the surround: two sides of the box's mouth, solid, turning a corner every second snare ---
    if s.drops and s.since > 5:
        lit = w["rim"] & ((w["side"] - S["snares"] // 2) % 4 < 2)
        firm = float(np.clip((storm - 0.6) / 0.25, 0, 1) * np.clip(s.since - 5, 0, 1)) * alive
        surround = lit * (whole if torn else 1.0) * firm * (0.7 + 0.3 * S["note"])
        rgb += (0.85 * c["box"] + 0.22 * c["paper"]) * surround[:, None]

    # --- the grille, and its holes shaking ---------------------------------------------------
    if ear.snap:
        S["rattle"] = 1.0
        S["snares"] += 1
    S["rattle"] *= np.exp(-beats / 0.45)
    S["shake"] += beats * 3
    slip = 0.11 * S["rattle"] * np.sin(2 * np.pi * S["shake"])
    holes = ((w["hole"] + slip) / 0.26 % 1.0) < 0.42
    holes &= (w["side"] - 2 * S["snares"]) % 4 < 2
    shown = S["rattle"] * (S["rattle"] > 0.3) * (0.25 + 0.65 * storm) * alive * (1 - floats) * (act >= 1)
    rgb += c["paper"] * (w["rim"] * holes * shown)[:, None]
    # On the drop the paper is slammed flat against it, then it's knocked off and flies back down the box
    slam = np.zeros_like(cone)
    if s.since < 8:
        now, plate = s.since, depth > 1.0
        if s.drops % 3 == 0:  # two cones: one side, then the other
            half = np.where(S["right"], now < 1, 1 <= now < 2)
            slam = plate * half * 1.0
            rgb += c["box"] * (half & ~plate & (now < 2))[:, None]  # with the whole half of the box behind it
        else:
            slam = plate * (now < 1.25) * 1.0
        if s.drops >= 2:
            slam = slam * (whole if torn else 1.0)
            if torn and s.drops % 3:  # the missing slice burns copper the whole length of the box
                rgb[:] = np.where((~whole & (now < 1.25))[:, None], c["coil"] * 1.15, rgb)
        fall = now - 1.25 - (0.7 * w["rail"] if s.drops >= 2 else 0.0)
        off = 1.3 - 2.6 * np.clip(fall / 3.5, 0, 1)
        slots = (w["hole"] / 0.26 % 1.0) < 0.42
        ring = (np.abs(depth - off) < 0.16) * (slots | ~w["rim"]) * (fall > 0) * (fall < 3.7)
        rgb *= (1 - ring)[:, None]
        rgb += c["coil"] * (ring * 1.1)[:, None]

    # --- dust on a still plate ----------------------------------------------------------------
    if dust > 0.01:
        S["want"] = 1.6 + 2.2 * float(np.clip(0.5 + 2 * (h.pitch - S["mean"]), 0, 1)) + (laid // 16 % 3) * 0.8
        S["mode"] += (S["want"] - S["mode"]) * (1 - np.exp(-beats / 2.5))
        S["phase"] += beats / 24
        plate = S["lamp"] - S["far"] if s.drops else S["sum"]
        wave = np.sin(S["mode"] * plate + 2 * np.pi * S["phase"])
        still = np.clip(1.6 - np.abs(wave) / 0.2, 0, 1) * (g.grain > 0.1 + 0.4 * h.level)
        glow = 0.6 + 0.4 * h.level
        if s.drops:  # pressure waves swell out of the lamp, later out of the far corner too: blue, white on
            near = np.zeros_like(cone)  # the grains they cross, and the grains behind them still shine
            fronts = near.copy()
            trail = 1.5 + 0.12 * max(laid - 16, 0)  # by the end they leave the whole frame shining
            for away, begin in ((S["lamp"], 0), (S["far"], 24))[:1 + (laid > 24)]:
                gone = 5.6 * ((laid - begin) / 16 % 1.0) - away
                near = np.maximum(near, (gone > 0) & (gone < trail) | (gone + 5.6 < trail))
                fronts += inside(np.abs(gone) - 0.13)
            rgb += c["coil"] * (still * dust * alive * (glow + 0.2) * near)[:, None]
            fronts *= dust * alive
            both = np.clip(np.maximum(still > 0.3, fronts > 1.2), 0, 1)
            fronts = np.minimum(fronts, 1)
            rgb *= (1 - fronts)[:, None]
            rgb += (c["box"] + (c["paper"] - c["box"]) * both[:, None]) * fronts[:, None]
        else:
            rgb += c["coil"] * (still * dust * alive * glow)[:, None]
    rgb *= s.light

    # --- the hero: the paper itself, cutting the frame ------------------------------------------
    bright = (0.5 + 0.35 * h.level + 0.5 * S["note"]) * s.hero_light
    rgb *= (1 - 0.8 * np.clip(paper * power, 0, 1))[:, None]
    rgb += c["paper"] * (paper * power * bright)[:, None]
    np.maximum(rgb, c["paper"] * (1.15 * slam * s.hero_light)[:, None], out=rgb)
    # Standby never goes out
    lamp = np.clip((0.30 + 0.16 * S["over"] - S["lamp"]) / 0.03, 0, 1)
    rgb *= (1 - lamp)[:, None]
    rgb += c["standby"] * (lamp * (0.55 + 0.45 * S["over"]))[:, None]
