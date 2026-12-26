"""A Busby Berkeley number shot from the ceiling. The dancers are rings of legs, champagne and cherry
red by turns, sitting round one flower whose stem comes up through the floor. Each string stab snaps the
fans wide and throws the rings to a new pose, opening from a bud on the top square down the posts to the
floor. Every chorus the flower wins another ring, and the drop tips the whole thing on its side so it faces
the crowd and the petals kick out of all four walls. In a breakdown one thin ring breathes, half shut.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "Lola's Theme", "artist": "The Shapeshifters", "bpm": 123.99, "seconds": 336}
SWATCHES = {"champagne": "#ffd88a", "cherry": "#e6001f", "pearl": "#fff4dc", "velvet": "#5a0016"}
LEGS = 8
# How far open each ring is: 0.34 is the bud on the near square, 1 lies flat on the far one
POSES = (0.34, 0.66, 1.0, 0.52, 0.34, 0.84)


def setup(cube):
    return {"hero": Hero("stab", 450, 2000), "score": Score(), "p": (cube.xyz / 1.3).astype(np.float32),
            "bloom": np.full(4, 0.34), "size": np.array([1.0, 0, 0, 0]), "turn": np.zeros(4), "clock": 0.0,
            "lean": 0.0, "pose": 0, "fan": 0.2, "snap": 0.0, "kick": 0.0, "foot": 0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st["lean"], st["size"] = 0.0, np.array([1.0, 0, 0, 0])
    b = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)

    def near(beats):
        return 1 - np.exp(-b / beats)

    show = s.storm > 0.4 and s.drops > 0          # the number is on
    floating = s.drive < 0.4 and not show
    if h.note:
        st["pose"] += 1
        st["snap"] = 1.0
    st["snap"] *= np.exp(-b / 0.55)
    if s.ear.beat and s.drive > 0.4:
        st["foot"] += 1
        st["kick"] = 1.0
    st["kick"] *= np.exp(-b / 0.38)
    st["clock"] += b * way
    st["lean"] += ((1.0 if show else 0.0) - st["lean"]) * near(0.10 if show else 1.5)

    # The flower's own view of the frame: up its stem, round it, and how far open a petal must be to touch
    tip = st["lean"] * np.pi / 2
    cos, sin = np.float32(np.cos(tip)), np.float32(np.sin(tip))
    x, y, z = st["p"].T
    stem, over = y * cos + z * sin + 1.0, z * cos - y * sin
    opened = np.arctan2(np.hypot(x, over), stem) * np.float32(2 / np.pi)
    around = np.arctan2(over, x) * np.float32(LEGS / TAU)

    # How many rings are dancing: one alone, a second once the beat's settled, one more every chorus
    many = 1 if floating else min(4, 1 + (s.opened >= 32) + s.drops)
    st["size"] += ((np.arange(4) < many) - st["size"]) * near(0.3 if show else 1.0)
    scene = int(s.scene) % 4
    if s.drops % 2 == 0:
        scene = (2, 3, 1, 0)[scene]
    fan = 0.16 + 0.10 * h.level + 0.50 * st["snap"]
    if show:
        fan = 0.30 + 0.40 * max(st["snap"], 0.6 * st["kick"])
        fan = max(fan, 0.95 - 0.25 * s.since)      # the drop throws every fan wide open
    st["fan"] += (fan - st["fan"]) * near(0.08)

    band = np.float32(0.080 + (0.022 + 0.05 * np.exp(-s.since / 1.5)) * show)
    bright = 1.25 + 0.45 * show + 0.6 * np.exp(-s.since / 1.5) * show
    for r in range(4):
        size = float(st["size"][r])
        if size < 0.03:
            continue
        flip, there, quick, fade = (-1) ** r, 0.34, 0.12, 1.0
        lift = 0.0
        if floating:
            there, quick = 0.37 + 0.05 * np.sin(st["clock"] * TAU / 16), 0.8
            st["turn"][r] += b * way * 0.06
        elif not show:
            there = POSES[(st["pose"] + 2 * r) % len(POSES)]
            st["turn"][r] += b * way * 0.10 * flip
        elif s.since < 2:                            # the kick: every ring leaves the far wall for the crowd
            there, quick = 1.0 - 0.68 * np.clip(s.since * 0.8 + 0.30 - 0.20 * r, 0, 1), 0.02
        elif scene == 0:                             # a line of rings, every other leg kicking
            there = 0.34 + 0.70 * r / max(1, many - 1)
            lift = 0.17 * st["kick"]
            st["turn"][r] += b * way * 0.25 * flip
        elif scene == 1:                             # the camera falls into the flower
            run = (st["clock"] / 8 + r / many) % 1.0
            there, quick, fade = 1.08 - 0.82 * run, 0.0, min(1.0, 8 * run, 8 * (1 - run))
            st["turn"][r] += b * way * 0.12
        elif scene == 2:                             # all shut to one ring, then burst apart, every two bars
            burst = np.clip(1.0 - abs((st["clock"] % 8) - 4) / 2.5, 0, 1)
            there = 0.34 + 0.70 * burst * r / max(1, many - 1)
            st["turn"][r] += b * way * (0.1 + 0.5 * burst) * flip
        else:                                        # poses again, thrown by the strings, on its side
            there = POSES[(st["pose"] + r) % len(POSES)]
            st["turn"][r] += b * way * 0.3 * flip
        st["bloom"][r] += (there - st["bloom"][r]) * (near(quick) if quick else 1.0)
        spot = around + np.float32(st["turn"][r])
        leg = np.floor(spot)
        red = (leg % 2 == 0)
        middle = np.float32(st["bloom"][r])
        gap = np.abs(opened - middle + lift * (red == (st["foot"] % 2 == 0)))
        off = np.abs(spot - leg - 0.5)
        width = np.float32(0.5 * st["fan"] * (1.15 if r % 2 else 1.0))
        shape = np.clip((width - off) * 14 + 0.5, 0, 1) * np.clip((band - gap) * 40 + 0.5, 0, 1)
        power = size * fade * alive * (0.42 + 0.35 * st["snap"] + 0.33 * h.level)
        power *= s.hero_light if r == 0 else s.light
        if floating:
            power *= 0.75
        if r % 2:
            red = ~red
        hot = np.clip(1 - off / max(0.07, 0.4 * float(width)), 0, 1) * st["snap"]    # the seam down a stocking
        light = shape * np.float32(power)
        on = np.flatnonzero(light > 0.004)
        tone = np.where(red[on, None], c["cherry"], c["champagne"] * np.float32(0.85))
        tone = tone + (c["pearl"] - tone) * (0.7 * hot[on])[:, None]
        rgb[on] += tone * light[on, None] * np.float32(bright)

    # A velvet curtain line on the far square, so the stage is there before the dancers are
    if not show:
        rgb += c["velvet"] * ((opened > 0.985) * np.float32(0.28 * alive * s.light * (0.5 + 0.5 * s.drive)))[:, None]
