"""An atom in the front face, and what happens when it's cut. A tight white nucleus sits in the middle
of the front, so big that it only shows where the frame cuts it: a hard white bite in each rail. Three
thin blue orbits whip round it, each tilted another way, each with one bright electron. When the weight
lands a blade goes clean through on the diagonal. Two glaring halves, one rimmed red and one cobalt,
recoil to opposite corners, and the orbits, with nothing to hold them, fly off the cube. The bass swells
the halves, kicks throw neutrons from one to the other, snares show the cut again in violet.

Every 64 beats the pieces are pulled back together, go quiet for a moment and are cut the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Split The Atom", "artist": "Noisia", "bpm": 125.12, "seconds": 340}
SWATCHES = {"hot": "#ffffff", "cobalt": "#0a35ff", "ice": "#58c8ff", "red": "#ff0a24", "blade": "#8a14ff"}
AXES = np.array([[0.30, 0.90, 0.32], [0.92, 0.25, 0.30], [-0.62, 0.66, 0.42]], np.float32)


def setup(cube):
    at = Place(cube)
    v = np.stack((at.x, at.y, at.z - 0.95), 1).astype(np.float32)  # from the nucleus
    front = at.z > 0.6
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "v": v,
            "r": np.sqrt((v * v).sum(1)), "front": front.astype(np.float32),
            "lap": (np.arctan2(at.y, at.x) / (2 * np.pi)) % 1.0, "flat": np.maximum(np.abs(at.x), np.abs(at.y)) > 0.7,
            "clock": 0.0, "cut": 999.0, "cuts": 0, "whole": 0.0, "rest": 0.0, "spin": np.zeros(3),
            "swell": 0.0, "shot": [], "slash": 0.0}


def over(rgb, mask, colour, bright=1.0):
    at = np.flatnonzero(mask > 0.004)
    if len(at):
        m = np.minimum(mask[at], 1).astype(np.float32)[:, None]
        rgb[at] = rgb[at] * (1 - m) + m * (colour * np.float32(bright))


def corner(turn):
    """A point on the front square, turn 0-1 going round. 0.125 is the top right corner."""
    a = 2 * np.pi * turn
    x, y = np.cos(a), np.sin(a)
    k = 1 / max(abs(x), abs(y))
    return k * x, k * y


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, v, r, front = st["hero"], st["at"], st["v"], st["r"], st["front"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(cut=999.0, rest=0.0, slash=0.0)
        st["shot"].clear()
    clock = st["clock"] + beats * (1.0 if s.drive > 0.4 else 0.5)
    if ear.beat and s.drive > 0.4:
        clock += 0.6 * (round(clock) - clock)
    st["clock"] = clock
    alive, drive, thump = min(1.0, 3 * f.energy), s.drive, ear.thump
    st["swell"] += (h.level - st["swell"]) * (1 - np.exp(-f.dt / 0.04))
    swell = st["swell"]

    # --- when is it cut? On a drop, when the beat comes back, and every 64 beats while it's on ------
    st["rest"] = st["rest"] + beats if drive < 0.4 else max(0.0, st["rest"] - 0.5 * beats)
    st["cut"] = cut = min(999.0, st["cut"] + beats)
    again = drive > 0.7 and ear.beat and (st["rest"] > 7 or cut > 63.5) and s.togo > 9 and (st["cuts"] > 0 or s.opened > 72)
    if s.drop or again:
        st.update(cut=0.0, rest=0.0, cuts=st["cuts"] + 1)
        st["shot"].clear()
        cut = 0.0
    apart = 1 - (1 - np.clip(cut / 0.8, 0, 1)) ** 3
    if drive < 0.4 and cut > 24:
        st["whole"] = min(1.0, st["whole"] + beats / 6)
    elif 56 < cut < 900:
        st["whole"] = float(np.clip((cut - 56) / 4, 0, 1))
    elif cut < 56:
        st["whole"] = 0.0
    else:
        st["whole"] = 1.0
    whole = st["whole"]
    apart *= 1 - whole * whole * (3 - 2 * whole)
    hush = float(np.clip((10 - s.togo) / 9, 0, 1)) if s.togo < 10 else float(np.clip((cut - 60) / 3, 0, 1)) * (cut < 70)

    # --- the orbits ----------------------------------------------------------------------------------
    st["spin"] += beats * np.array([0.42, -0.33, 0.27]) * (0.35 + 0.65 * drive) * (1 - 0.7 * hush)
    bound = 1 - np.clip(apart * 1.5, 0, 1)
    flown = cut % 8 if cut < 56 else 9.0  # a new set is thrown off every other bar
    for i in range(3):
        a = st["spin"][i]
        n = AXES[i]
        n = np.array([n[0] * np.cos(a) + n[2] * np.sin(a), n[1], n[2] * np.cos(a) - n[0] * np.sin(a)], np.float32)
        n = n / np.sqrt((n * n).sum())
        d = v @ n
        if bound > 0.02:
            ring = np.clip((0.115 - np.abs(d)) * 22, 0, 1) * bound
            over(rgb, ring * alive * (0.30 + 0.70 * front), c["cobalt"], (0.6 + 0.4 * drive) * (1 - 0.75 * hush))
            turn = 2 * np.pi * (clock / (4 + i) + i / 3)
            u = np.array([-n[1], n[0], 0], np.float32)
            u /= np.sqrt((u * u).sum()) + 1e-6
            w = np.cross(n, u)
            facing = (v @ (u * np.cos(turn) + w * np.sin(turn)).astype(np.float32)) / (r + 1e-3)
            over(rgb, ring * (facing > 0.72) * alive, c["ice"], 1.0 - 0.6 * hush)
        if apart > 0.02 and flown < 4:
            push = 0.95 * flown * (1 if i != 1 else -1)
            ring = np.clip((0.15 - np.abs(d - push)) * 22, 0, 1) * np.clip(3 - 0.8 * flown, 0, 1)
            over(rgb, ring * apart * alive * (0.45 + 0.55 * front), c["cobalt"], 0.9)

    # --- the nucleus -----------------------------------------------------------------------------------
    if apart < 0.98:
        size = 1.07 + (0.10 + 0.13 * drive) * thump + 0.07 * swell - 0.055 * hush
        core = np.clip((size - r) * 18, 0, 1) * front * (1 - apart)
        rim = np.clip((size + 0.13 - r) * 18, 0, 1) * front * (1 - apart)
        over(rgb, rim, c["ice"] * 0.0, 1.0)  # a black edge keeps it tight
        over(rgb, core * alive, c["hot"], (0.65 + 0.35 * max(thump, swell)) * (1 - 0.5 * hush))

    # --- the pieces ---------------------------------------------------------------------------------------
    tilt = 0.125 if st["cuts"] % 2 else 0.375  # which diagonal
    act = (int(min(cut, 55) // 16) + (st["cuts"] // 2)) % 3 if cut > 8 else 0
    if ear.beat and drive > 0.4:
        st["shot"] = st["shot"][-2:] + [[0.0, ear.beats % 2]]
    if ear.snap:
        st["slash"] = 1.0
    st["slash"] *= np.exp(-beats / 0.35)
    if apart > 0.02:
        n = int(np.floor(clock))
        if act == 2:  # the halves are flung round the front, a corner every two beats
            go = (n // 2 + min(1.0, 2.2 * (clock % 2)) ** 2) * 0.25
            places = [(tilt + go, 0, 1.0), (tilt + go + 0.5, 1, 1.0)]
        elif act == 1:  # halves of halves: four corners, in pairs
            on = n % 2
            places = [(tilt, 0, 1.0 if on else 0.62), (tilt + 0.5, 1, 1.0 if on else 0.62),
                      (tilt + 0.25, 1, 0.62 if on else 1.0), (tilt + 0.75, 0, 0.62 if on else 1.0)]
        else:
            places = [(tilt, 0, 1.0), (tilt + 0.5, 1, 1.0)]
        # neutrons, both ways round, an edge and a bit each beat
        for one in st["shot"]:
            one[0] += beats
            if one[0] > 1.3:
                continue
            start = tilt + 0.5 * one[1]
            for way in (1, -1):
                gone = ((st["lap"] - start) * way) % 1.0
                tail = 0.5 * one[0] - gone
                over(rgb, np.clip(1 - tail / 0.15, 0, 1) * (tail > 0) * front * apart * alive * min(1, 3 * (1.3 - one[0])), c["ice"], 0.9)
        base = 0.74 if len(places) == 4 else 0.92
        for turn, side, much in places:
            x, y = corner(turn)
            gap = np.sqrt(np.square(v - np.array([x * apart, y * apart, 0], np.float32)).sum(1))
            size = (base + 0.22 * thump * drive + 0.18 * swell) * much * (0.55 + 0.45 * alive)
            shell = np.clip((size - gap) * 16, 0, 1) * apart * alive
            over(rgb, shell, c["red" if side == 0 else "cobalt"], 0.55 + 0.45 * max(thump, swell))
            over(rgb, np.clip((size * 0.56 - gap) * 16, 0, 1) * apart * alive, c["hot"], 0.55 + 0.45 * thump)

    # --- the blade -------------------------------------------------------------------------------------------
    m = np.array([np.cos(2 * np.pi * tilt), np.sin(2 * np.pi * tilt)], np.float32)
    off, along = g.x * m[0] + g.y * m[1], (g.x * m[1] - g.y * m[0]) / 1.42
    if cut < 1.5:
        tip = -1.1 + 4.4 * cut
        black = np.clip((0.34 - np.abs(off)) * 20, 0, 1) * (along < tip)
        over(rgb, black, c["blade"] * 0.0)
        over(rgb, np.clip((0.17 - np.abs(off)) * 20, 0, 1) * (along < tip) * min(1.0, 2 * (1.5 - cut)), c["blade"], 1.0)
    elif st["slash"] > 0.05 and drive > 0.4:
        deep = apart * st["slash"]
        over(rgb, np.clip((0.20 - np.abs(off)) * 20, 0, 1) * deep * alive, c["blade"], 1.0)
    rgb *= s.light if s.togo < 3 or s.since < 4 else max(s.light, 0.25)
