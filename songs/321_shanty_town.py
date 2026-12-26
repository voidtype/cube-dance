"""Rude boys in a tin-roofed yard. Round the top of the frame runs a corrugated zinc roof, cold steel ripples
that rattle over by half a ridge on every off-beat. One white dot strolls round the ground, a hop for each
syllable, and a gun-barrel ring rolls sideways after it: a big circle, seen only where it cuts the frame.

At the drop the dot stops dead and turns, fires both ways round the frame, and the inside of the ring fills with
ginger red, running down from the top. Then the red aperture rolls on through the yard with black all round it,
two dots shoot it out on the snares, and the barrel itself swings round. Each time the weight has gone and comes
back, the dot turns and fires again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "32 - Desmond Dekker & The Aces - 007 (Shanty Town) (Ed Solo remix)", "artist": "", "bpm": 175.0, "seconds": 236}
SWATCHES = {"zinc": "#6fa8c8", "white": "#fff4e4", "ginger": "#ff3208", "flash": "#ffb060"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    axis = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    side = np.maximum(np.abs(x), np.abs(z)) > 0.86
    # The four walls in order round the yard. `along` runs the way the dot walks.
    walls = []
    for normal, along in ((x, -z), (-z, -x), (-x, z), (z, x)):
        idx = np.flatnonzero((normal > 0.86) & side)
        u, v = along[idx], y[idx]
        # distance both ways round the wall from the middle of the ground to the middle of the roof, 0 to 1
        flat = np.abs(v) < 0.86
        path = np.where(flat, 1 + (v + 1), np.where(v < 0, np.abs(u), 3 + (1 - np.abs(u)))) / 4
        walls.append((idx, u.astype(np.float32), v.astype(np.float32), path.astype(np.float32)))
    roof = np.flatnonzero((axis != 1) & (y > 0))
    ridge = np.where(axis == 0, x, z)[roof]
    return {"at": at, "x": x.astype(np.float32), "y": y.astype(np.float32), "z": z.astype(np.float32),
            "walls": walls, "roof": roof, "ridge": ridge.astype(np.float32), "hero": Hero("voice", 320, 1100),
            "score": Score(), "walk": 0.35, "goal": 0.35, "hop": 0.0, "ring": 0.35, "roll": 0.0, "rattle": 0.0,
            "slip": 0.0, "slot": 0, "phase": 0.0, "shots": [], "fired": 0, "since": 999.0, "pour": 0.0, "loud": 0.0, "peak": 0.0,
            "low": 0.0, "yaw": 0.0, "kick": 0.0, "duel": 0, "storm": False, "full": 0.0, "gone": 0.0}


def tube_gap(S, wall, u, yaw=0.0):
    """How far every light is from the middle line of the gun barrel, and how far in front of the yard's middle."""
    a = wall * np.pi / 2 + yaw
    # walls in order look along +x, -z, -x, +z and the dot's way along them is -z, -x, +z, +x
    sin, cos, u = np.float32(np.sin(a)), np.float32(np.cos(a)), np.float32(u)
    lateral = -sin * S["x"] - cos * S["z"]
    return np.sqrt(np.square(lateral - u) + np.square(S["y"])), cos * S["x"] - sin * S["z"]


def render(f, rgb):
    S, c, at = f.state, f.colour, f.state["at"]
    h = S["hero"]
    s = S["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        S["shots"], S["fired"], S["since"], S["peak"], S["loud"], S["low"], S["storm"] = [], 0, 999.0, 0.0, 0.0, 0.0, False

    # Has the weight gone away and come back? Then the dot fires again.
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else f.energy * 0.3
    S["loud"] += (now - S["loud"]) * (1 - np.exp(-beats / 1.0))
    S["peak"] = max(S["peak"] * np.exp(-beats / 500), S["peak"] + (S["loud"] - S["peak"]) * (1 - np.exp(-beats / 12)))
    S["low"] = S["low"] + beats if S["loud"] < 0.75 * S["peak"] else S["low"] if S["low"] > 2.5 else 0.0
    S["since"] = min(999.0, S["since"] + beats)
    back = S["low"] > 2.5 and S["loud"] > 0.93 * S["peak"]
    again = S["storm"] and back and S["since"] > 8 and (ear.kick or ear.beat)
    if s.drop or again:
        S["fired"] += 1
        S["since"] = S["low"] = S["yaw"] = 0.0
        S["storm"] = True
        wall = int(S["walk"]) % 4
        S["goal"] = np.floor(S["walk"]) + 0.5  # it stops in the middle of this wall and turns
        S["shots"] = [[0.0, wall, 1.0], [0.0, (wall + 2) % 4, 1.0]]
    since = S["since"]
    S["gone"] = S["gone"] + beats if S["loud"] < 0.75 * S["peak"] else 0.0
    if S["gone"] > 20:  # a real rest, not the short gap before he fires again
        S["storm"] = False
    # Joined in the middle of the loud part: the red is already there
    S["full"] = S["full"] + beats if S["loud"] > 0.38 and not S["storm"] else 0.0
    if S["full"] > 8:
        S["storm"], S["since"] = True, 32.0
        since = 32.0
    storm = S["storm"]
    scene = (int(since // 32) + max(0, S["fired"] - 1)) % 3 if storm else 0
    if again or s.drop:
        S["duel"] = 0

    # --- the stroll -------------------------------------------------------------------------
    S["hop"] *= np.exp(-beats / 0.5)
    if h.note:
        S["hop"] = 1.0
        S["goal"] += 0.035 if since > 6 else 0.0
    if since > 6:
        S["goal"] += beats * (0.10 if storm else 0.045) * alive
    S["walk"] += (S["goal"] - S["walk"]) * (1 - np.exp(-beats / 0.45))
    S["ring"] += (S["walk"] - S["ring"]) * (1 - np.exp(-beats / (1.6 if since > 6 else 0.3)))
    wall, u = int(S["walk"]) % 4, 2 * (S["walk"] % 1.0) - 1
    ring_wall, ring_u = int(S["ring"]) % 4, 2 * (S["ring"] % 1.0) - 1

    # --- the zinc roof ----------------------------------------------------------------------
    phase = f.audio.beat
    off = S["phase"] < 0.5 <= phase and max(ear.voice, ear.air) > 0.15
    S["phase"] = phase
    if off:
        S["rattle"], S["slot"] = 1.0, S["slot"] + 1
    S["rattle"] *= np.exp(-beats / 0.35)
    S["slip"] += (0.5 * S["slot"] - S["slip"]) * (1 - np.exp(-beats / 0.06))
    shake = 0.10 * S["rattle"] * np.sin(9 * since + 40 * S["rattle"])
    ripple = (S["ridge"] * 5 + S["slip"] + shake) % 1.0 < 0.42
    rgb[S["roof"]] += c["zinc"] * (ripple * alive * (0.26 + 0.55 * S["rattle"]) * (0.6 if storm else 1.0))[:, None]

    # --- the barrel -------------------------------------------------------------------------
    if storm and scene == 2:
        S["yaw"] += beats * np.pi / 16  # it swings round, a quarter turn in eight beats
    else:
        S["yaw"] *= np.exp(-beats / 0.6)
    S["kick"] = 1.0 if ear.kick else S["kick"] * np.exp(-beats / 0.4)
    size = 1.19 + (0.09 * S["kick"] if storm else 0.0)
    gap, ahead = tube_gap(S, ring_wall, 0.0 if scene == 2 else ring_u, S["yaw"])
    seen = np.abs(ahead) > (0.5 if storm and scene == 2 else 0.86)  # both ends of it, not the whole pipe
    if storm:
        # red inside, running down from the roof in uneven drips
        S["pour"] = 1.35 - 2.7 * min(1.0, max(0.0, since - 0.6) / 3.4)
        drip = S["pour"] + 0.55 * (at.lane - 0.5) * (since < 6)
        fill = seen & (gap < size - 0.07) & (at.y > drip)
        body = (0.62 + 0.38 * S["kick"]) * (0.4 if since > 8 and S["loud"] < 0.7 * S["peak"] else 1.0)
        rgb += c["ginger"] * (fill * body)[:, None]
        edge = (at.y - drip < 0.10) & fill & (since < 4.2)
        rgb += c["flash"] * (edge * 0.8)[:, None]
    rim = np.clip((0.085 - np.abs(gap - size)) / 0.02, 0, 1)
    # the rifling turns as it rolls
    rgb += c["white"] * (rim * seen * alive * (0.42 + (0.25 * S["kick"] if storm else 0.12 * ear.rumble)))[:, None]

    # --- shots ------------------------------------------------------------------------------
    if storm and scene == 1 and ear.snap and since > 4 and (not S["shots"] or S["shots"][-1][0] > 0.7):
        S["duel"] += 1  # two of them, on opposite sides, taking turns
        S["shots"].append([0.0, (wall + 2 * (S["duel"] % 2)) % 4, 0.75])
    rgb *= s.light
    for shot in S["shots"]:
        shot[0] += beats
        idx, _, _, path = S["walls"][shot[1]]
        front = shot[0] / 0.75
        tail = front - path
        streak = (tail > 0) * np.exp(-np.maximum(tail, 0) / 0.22)
        fade = shot[2] * np.exp(-max(0.0, shot[0] - 0.7) / 0.4)
        rgb[idx] += c["flash"] * (streak * fade * 1.1)[:, None]
        rgb[idx] += c["white"] * ((tail > 0) & (tail < 0.12))[:, None] * fade
    S["shots"] = [x for x in S["shots"] if x[0] < 3]

    # --- the dot, last and brightest ----------------------------------------------------------
    turned = np.exp(-since / 2.0)
    men = [(wall, u)] + ([((wall + 2) % 4, -u)] if storm else [])
    for k, where in men:
        idx, along, height, _ = S["walls"][k]
        wide = 0.10 + 0.05 * S["hop"] + 0.10 * turned
        man = (np.abs(along - where) < wide) & (height < -0.86)
        rgb[idx] *= (1 - (np.abs(along - where) < wide + 0.12) * (height < -0.86) * 0.9)[:, None]  # room round him
        rgb[idx] += c["white"] * (man * alive * (0.62 + 0.5 * max(S["hop"], h.level * h.shine)) * s.hero_light)[:, None]
