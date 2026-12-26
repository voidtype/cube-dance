"""Falling forever. Small white clocks tick towards a perfectly black ball that sits on the front of the
frame. The nearer they get the slower they tick, they bunch up, turn red and stop just short of it.
At the drop the ball swells past the walls behind one gold shell and leaves only its lopsided burning disc,
winding round the front in jerks: a spiral, then a tilted sheet, then the ball again, eating gold. The snare
fires two blue jets out of the poles. The second drop has two black balls circling each other. The lead is the
white-hot spot on the rim, and every note throws it further round.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Event Horizon", "artist": "Delta Heavy", "bpm": 174, "seconds": 270}
SWATCHES = {"clock": "#e8f0ff", "amber": "#ff9a1c", "gold": "#ffc34a", "red": "#e01200", "deep": "#5a0400",
            "jet": "#3f9bff"}
TAU = 2 * np.pi
# Where the ball rests on the front, in half cubes. It moves on every eight bars.
REST = np.array([[-1, 0.1], [0.15, 1], [1, -0.1], [-0.15, -1]], np.float32)


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    rr = np.hypot(x, y)
    return {
        "hero": Hero("lead", 330, 900), "score": Score(), "x": x, "y": y, "z": z, "p": cube.xyz.astype(np.float32),
        "a": (np.arctan2(y, x) / TAU).astype(np.float32), "log": np.log(np.maximum(rr, 0.3)).astype(np.float32),
        # The crowd's side in full, the sides less, the back least
        "face": np.clip(0.30 + 0.70 * (z + 0.4) / 1.4, 0.22, 1).astype(np.float32),
        "front": (z > 0.95).astype(np.float32),
        "lane": ((g.edge * 0.382) % 1).astype(np.float32), "jet": np.abs(x + 0.28 * y) - 0.16 - 0.30 * np.abs(y) / 1.3,
        "at": REST[0] * 1.3, "fall": 0.0, "goal": 0.0, "spin": 0.0, "turn": 0.0, "hot": 0.1, "hot_to": 0.1,
        "size": 0.45, "disc": 0.0, "waves": [], "orbit": 0.0, "flare": 0.0, "jets": 0.0, "tilt": 0.0,
    }


def smooth(now, to, dt, slow):
    return now + (to - now) * (1 - np.exp(-dt / max(slow, 1e-4)))


def redshift(c, near):
    """Deep red at the edge of the ball, amber a little way out, then white."""
    a, b = np.clip(near / 0.62 - 0.35, 0, 1)[:, None], np.clip((near - 0.66) / 0.16, 0, 1)[:, None]
    low = c["red"] + (c["amber"] - c["red"]) * a
    return low + (c["clock"] - low) * b


def falling(st, centre, size, slip, share):
    """Clocks round one ball. They crowd together near it, as time does. Gives light and distance."""
    gap = st["p"] - np.array([centre[0], centre[1], 1.2], np.float32)
    r = np.sqrt(np.einsum("ij,ij->i", gap, gap))
    out = np.maximum(r / size - 1, 0.004)
    slow = r + size * np.log(out)
    part = (slow / 0.62 + slip + st["lane"]) % 1.0
    body = np.clip((share - part) * 14, 0, 1) * (0.35 + 0.65 * (part < 0.13))
    return body * (r > size * 1.02), r


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    if f.discontinuity:
        st["waves"].clear()
        st["disc"] = 0.0
    alive = min(1.0, 3 * f.energy)
    opened = s.drops > 0 or s.opened > 170
    st["disc"] = smooth(st["disc"], s.drive if opened else 0.0, dt, 0.1 * span if s.since < 2 else 0.8 * span)
    disc = st["disc"]

    # Everything winds on in jerks, one a beat
    if ear.beat:
        st["goal"] += 0.34 + 0.25 * s.drive
        st["turn"] += 0.17 if (ear.beats // 16) % 2 == 0 else -0.17
        if s.drive > 0.5:
            st["flare"] = 1.0
            st["waves"] = st["waves"][-2:] + [0.0]
    if ear.snap and s.drive > 0.5:
        st["jets"] = 1.0
    st["goal"] += dt / span * 0.10
    st["fall"] = smooth(st["fall"], st["goal"], dt, 0.16 * span)
    st["spin"] = smooth(st["spin"], st["turn"], dt, 0.20 * span)
    st["flare"] *= np.exp(-dt / (0.45 * span))
    st["jets"] *= np.exp(-dt / (0.35 * span))
    st["orbit"] += dt / span / 8
    st["tilt"] += dt / span / 16
    if h.note:
        st["hot_to"] += 0.19
    st["hot"] = smooth(st["hot"], st["hot_to"], dt, 0.10 * span)

    two = s.drops >= 2 or s.drops == 0 and disc > 0.5
    scene = (2, 0, 1, 2)[s.scene % 4] if two else (0, 1, 2)[s.scene % 3]
    eating = 1.0 if scene == 2 else 1.0 - disc  # how much of the ball and its clocks shows
    rest = REST[(ear.beats // 32) % 4] * 1.3
    st["at"] = smooth(st["at"], rest, dt, 2.5 * span)

    # --- the ball and its clocks ---------------------------------------------------
    if eating > 0.02:
        grow = 0.42 + 0.10 * s.drive + 0.55 * ear.lift * (1 - disc) + 0.10 * st["flare"] * disc
        st["size"] = smooth(st["size"], grow, dt, 0.3 * span)
        size = st["size"]
        share = 0.36 + 0.16 * s.drive * (1 - ear.lift) + 0.08 * disc
        if two and disc > 0.3:
            w = TAU * st["orbit"]
            # Two of them, always across from each other on the front square
            way = np.array([np.cos(w), np.sin(w)])
            one = way / np.abs(way).max() * 1.3
            body, r = falling(st, one, size * 0.9, 1.6 * st["fall"], share)
            other, q = falling(st, -one, size * 0.9, 1.6 * st["fall"], share)
            mine = r < q
            body, r = np.where(mine, body, other), np.minimum(r, q)
            near = np.sqrt(np.clip(1 - size * 0.9 / np.maximum(r, 0.01), 0, 1))
            tint = redshift(c, near * 0.86)
            tint[~mine] = tint[~mine] * 0.25 + c["jet"] * 0.85
            size = size * 0.9
        else:
            body, r = falling(st, st["at"], size, st["fall"] * (1 + 0.6 * disc), share)
            near = np.sqrt(np.clip(1 - size / np.maximum(r, 0.01), 0, 1))
            tint = redshift(c, near * (1 - 0.12 * disc))
        far = st["face"] * np.clip(1.25 - 0.18 * r, 0.3, 1)
        rgb += tint * (body * far * (0.55 + 0.35 * st["flare"] * s.drive + 0.15 * disc) * eating * alive)[:, None]
        # Light held just outside the ball
        rim = np.clip(1.4 - np.abs(r - size * 1.10) / 0.055, 0, 1)
        rgb += c["amber"] * (rim * (0.35 + 0.65 * h.shine) * eating * alive)[:, None]
        rgb[r < size * 1.02] = 0.0

    # --- the burning disc ----------------------------------------------------------
    if disc > 0.02 and scene != 2:
        side = 0.5 + 0.5 * np.cos(TAU * (st["a"] - st["hot"]))  # lopsided: one side comes at you
        if scene == 0:
            arm = (2 * st["a"] - 0.95 * st["log"] * (1 + 0.4 * ear.rumble) - 2 * st["spin"] + 0.10 * st["z"]) % 1.0
            wide = 0.47 + 0.15 * ear.rumble
            body = np.clip((wide - arm) * 12, 0, 1) * np.clip(arm * 25, 0, 1)
            heat = np.clip(1 - arm / wide, 0, 1)
        else:
            w = TAU * st["tilt"]
            lean = 0.75 * np.sin(w) + 0.22 * np.sin(TAU * st["spin"])
            off = st["y"] * np.cos(lean) - st["x"] * np.sin(lean) + 0.30 * st["z"] * np.cos(w)
            thick = 0.24 + 0.24 * ear.rumble + 0.14 * st["flare"]
            sheet = np.clip((thick - np.abs(off)) * 14, 0, 1)
            # and the far half of it, bent up over the top and under the bottom
            arch = np.clip((0.17 + 0.07 * st["flare"] - np.abs(np.abs(off) - 1.12)) * 14, 0, 1) * st["front"]
            body = np.maximum(sheet, 0.75 * arch)
            grit = (6 * st["a"] - 3 * st["spin"] + 1.5 * st["log"]) % 1.0
            body *= 0.35 + 0.65 * (grit < 0.62)
            heat = np.clip(1 - np.abs(off) / thick, 0, 1)
        glow = body * st["face"] * disc * alive * (0.42 + 0.58 * side**1.5) * (0.72 + 0.45 * st["flare"])
        mix = np.clip(0.15 + 0.55 * side + 0.45 * heat * side, 0, 1)[:, None]
        rgb += (c["red"] + (c["gold"] - c["red"]) * mix) * glow[:, None]

    # A kick sends a red ripple back along the sides, away from the crowd
    for i, wave in enumerate(st["waves"]):
        st["waves"][i] = wave = wave + dt / span
        if wave < 2.2 and disc > 0.1:
            ring = np.clip(1.4 - np.abs(st["z"] - 1.35 + 1.7 * wave) / 0.13, 0, 1) * (1 - st["front"])
            rgb += c["red"] * (ring * (1 - wave / 2.4) * disc * 0.9)[:, None]
    st["waves"] = [w for w in st["waves"] if w < 2.2]

    # The snare: two jets out of the poles
    if st["jets"] > 0.03:
        jet = np.clip(-st["jet"] * 16, 0, 1) * np.clip(np.abs(st["y"]) - 0.75, 0, 0.2) * 5 * st["face"]
        rgb *= (1 - 0.8 * jet * st["jets"])[:, None]
        rgb += (c["jet"] + 0.25 * c["clock"]) * (jet * st["jets"] * (0.45 + 0.55 * disc))[:, None]

    # --- the drop: the ball goes past the walls behind a gold shell ----------------------
    if s.since < 1.3:
        r = np.sqrt(st["x"] ** 2 + st["y"] ** 2 + (st["z"] - 1.3) ** 2)
        edge = 0.7 + 2.7 * s.since
        rgb *= (0.10 + 0.90 * np.clip((edge - 0.9 - r) * 3, 0, 1))[:, None]
        shell = np.clip(1.3 - np.abs(r - edge) / 0.30, 0, 1)
        rgb += c["gold"] * (shell * (1.4 - s.since) * 1.0)[:, None]
    rgb *= s.light

    # --- the lead: the white-hot spot on the rim --------------------------------------
    lit = h.shine * s.hero_light * alive * (0.35 + 0.65 * max(disc, s.drive))
    if lit > 0.02:
        gap = np.abs((st["a"] - st["hot"] + 0.5) % 1.0 - 0.5)
        spot = np.clip((0.062 - gap) * 60, 0, 1) * st["front"]
        rgb *= (1 - 0.75 * spot * lit)[:, None]
        rgb += (0.75 * c["clock"] + 0.25 * c["gold"]) * (spot * lit * (0.6 + 0.5 * h.level))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
