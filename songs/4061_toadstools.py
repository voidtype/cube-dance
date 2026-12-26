"""Toadstools under a car park. A dead-black slab lies on the floor of the cube. Every hit of the break
shoves a pale dome up beneath it, so one corner lifts and sags, and damp cream light shows through the crack.

On the drop the slab goes up on fat white stalks, hits the roof and tips off behind, and red caps with chalk
spots pop open one by one. In the drop each hit swells one toadstool. Then the ring takes turns to stand and
duck, one giant cap sits over the whole roof, and the front and back rows seesaw. In a breakdown the slab is
down again and a few spores drift about. In a later drop the caps are already open as they
come up, the scenes run in another order and the hits throw spores.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Push Up", "artist": "Freestylers", "bpm": 135, "seconds": 279}
SWATCHES = {"cream": "#ffd68a", "stalk": "#fff3dc", "cap": "#f01408", "chalk": "#ffffff", "slab": "#5d6b78",
            "damp": "#7d5a1c"}

THIRD = 0.36
# Four at the corners, then two along each side
SPOTS = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1),
                  (-THIRD, -1), (THIRD, -1), (1, -THIRD), (1, THIRD),
                  (THIRD, 1), (-THIRD, 1), (-1, THIRD), (-1, -THIRD)], np.float32)
ORDER = (2, 9, 0, 6, 3, 5, 1, 10, 8, 4, 7, 11)  # where the next one shoves: never next door


def setup(cube):
    at = Place(cube)
    away = np.hypot(at.x[:, None] - SPOTS[:, 0], at.z[:, None] - SPOTS[:, 1]).astype(np.float32)
    own = away.argmin(axis=1)
    # Chalk spots: scattered, but never touching
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    chosen = []
    for i in cube.rng.permutation(cube.n)[:1500]:
        if all(np.linalg.norm(p[i] - p[j]) > 0.27 for j in chosen):
            chosen.append(i)
    chalk = np.zeros(cube.n, bool)
    for i in chosen:
        chalk |= np.linalg.norm(p - p[i], axis=1) < 0.075
    return {"hero": Hero("drums"), "score": Score(), "at": at, "own": own, "near": away.min(axis=1),
            "chalk": chalk, "high": at.y + 1, "spores": Walkers(cube, 6),
            "dome": np.zeros(12), "pop": np.zeros(12), "tall": np.zeros(12), "cap": np.zeros(12),
            "plane": np.zeros(3), "speed": np.zeros(3), "turn": 0, "wait": 0.0, "grown": 0.0, "puff": 9.0,
            "giant": 0.0}


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    beats = min(f.dt / s.span, 0.25)
    high, own, near = st["high"], st["own"], st["near"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        for name in ("dome", "pop", "tall", "cap", "plane", "speed"):
            st[name][:] = 0
        st["grown"] = st["giant"] = 0.0
        st["puff"] = 9.0

    out = s.storm > 0.7  # the toadstools are out
    st["grown"] += (out - st["grown"]) * (1 - np.exp(-beats / (0.12 if out else 1.5)))
    grown = st["grown"]
    scene = (s.scene + (s.drops >= 2) + (s.drops >= 3)) % 4 if out else 0
    if s.since < 14:
        scene = 0  # every drop heaves the slab first

    # --- one shove for each hit of the break
    st["wait"] -= beats
    st["dome"] *= np.exp(-beats / 0.9)
    st["pop"] *= np.exp(-beats / 0.55)
    push = np.zeros(3)
    if h.note and st["wait"] <= 0:
        st["wait"] = 0.4
        st["turn"] += 1
        k = ORDER[st["turn"] % 12]
        st["dome"][k] = st["pop"][k] = 1.0
        hard = 0.55 + 0.15 * min(3, s.opened // 32) if not s.drops else 1.0
        push = hard * np.array([0.9, 1.15 * SPOTS[k, 0], 1.15 * SPOTS[k, 1]]) * (1.0 if s.drive > 0.4 else 0.6)
        if s.drops >= 2 and h.pitch > 0.5 and st["puff"] > 1.8:
            st["puff"] = 0.0
    st["puff"] += beats

    # --- the slab: a stiff, heavy sheet that sags back down
    st["speed"] += push
    st["speed"] += beats * (-5.0 * st["plane"] - 2.6 * st["speed"])
    st["plane"] += beats * st["speed"]
    lift, tx, tz = st["plane"]
    if grown < 0.6:
        gap = np.clip(lift + tx * g.x + tz * g.z, 0, 0.9)
        under = (high < gap) & (gap > 0.05)
        shut = (1 - grown) * alive
        rgb += c["damp"] * (under * shut * (0.55 + 0.5 * np.clip(gap * 2, 0, 1)))[:, None]
        rgb += c["slab"] * ((np.abs(high - gap - 0.05) < 0.035) * (gap > 0.13) * shut * 0.9)[:, None]
        # The dome that's doing the pushing, the brightest thing there is
        size = st["dome"][own]
        round_ = np.square(near / (0.40 * size + 1e-3)) + np.square(high / (0.50 * size + 1e-3)) < 1
        rgb += c["cream"] * (round_ * shut * (0.25 + 0.85 * size) * s.hero_light)[:, None]

    # --- a breakdown: a few spores in the dark
    st["spores"].move(beats * 0.10)
    if s.drive < 0.5 and s.drops:
        drift = st["spores"].light(0.13).max(axis=1)
        rgb += c["cream"] * (drift * 0.7 * alive * (1 - grown))[:, None]

    # --- the toadstools
    if grown > 0.02:
        bar = s.ear.beats // 2 % 2
        tall = np.where(np.arange(12) < 4, 1.92, 2.0)
        if scene == 1:  # they take turns to stand and duck
            tall[:4] = np.where(np.arange(4) % 2 == bar, 1.85, 0.75)
            tall[4:] = np.where(np.arange(8) // 2 % 2 == bar, 2.0, 0.0)
        elif scene == 3:  # front row, back row
            tall = np.where((SPOTS[:, 1] > 0) == bool(bar), 1.92, 0.42)
        goal = tall * (grown if out else 0)
        st["tall"] += (goal - st["tall"]) * (1 - np.exp(-beats / 0.22))
        ready = np.clip((s.since - 1.5 - 0.25 * np.argsort(ORDER)) * 3, 0, 1)
        if s.drops >= 2:  # by now the caps are open before they're through
            ready = np.ones(12)
        st["giant"] += ((scene == 2) - st["giant"]) * (1 - np.exp(-beats / 0.4))
        giant = st["giant"]
        size = ready * (0.34 + 0.18 * st["pop"]) * min(1.0, 1.3 * grown) * (1 - giant)
        top = st["tall"][own]
        pop, wide = st["pop"][own], size[own]
        stalk = (near < 0.15) & (high < top)
        lit = 0.20 + 0.65 * pop + 0.75 * np.exp(-s.since / 2.5)
        rgb += c["stalk"] * (stalk * lit * grown)[:, None]
        tip = high - top
        cap = (np.square(near / (wide + 1e-3)) + np.square(tip / (1.25 * wide + 1e-3)) < 1) & (tip > -0.10)
        cap &= wide > 0.04
        rgb[cap] = 0
        rgb += c["cap"] * (cap * ~st["chalk"] * (0.62 + 0.50 * pop))[:, None]
        rgb += c["chalk"] * (cap * st["chalk"] * (0.55 + 0.45 * pop))[:, None]
        if giant > 0.02:  # one enormous cap that nods on the hits
            brim = 1.55 - 0.55 * giant + 0.22 * (tx * g.x + tz * g.z) + 0.15 * (g.x**2 + g.z**2 < 1.2)
            over = high > brim + 0.5 * (1 - giant)
            rgb += c["cap"] * (over * ~st["chalk"] * giant * (0.42 + 0.30 * s.ear.thump))[:, None]
            rgb += c["chalk"] * (over * st["chalk"] * giant * 0.95)[:, None]
            rgb += c["cream"] * ((np.abs(high - brim) < 0.045) * giant * 0.8)[:, None]

        # The heave: the slab rides up on the stalks, then tips off behind
        if s.since < 5:
            rise = 2.0 * min(1.0, 0.45 + 0.75 * s.since)
            tip_by = np.clip((s.since - 1.3) / 2.2, 0, 1) ** 2
            level = rise + 0.05 + 1.6 * tip_by * (g.z + 0.6) - 2.2 * tip_by**2 * (g.z < 0)
            fade = 1 - tip_by**3
            rgb += c["slab"] * ((np.abs(high - level) < 0.09) * 1.5 * fade)[:, None]
            rgb += c["cream"] * ((high < level) * 0.30 * np.exp(-s.since / 0.8))[:, None]

    if st["puff"] < 1.6:  # chalk dust thrown off the caps
        ring = 1.7 - 1.0 * st["puff"]
        dust = (np.abs(high - ring) < 0.07) & (g.grain > 0.5)
        rgb += c["chalk"] * (dust * 0.7 * (1 - st["puff"] / 1.6) * grown)[:, None]
    rgb *= s.light if s.since > 1 else 1.0
