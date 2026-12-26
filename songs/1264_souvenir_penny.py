"""The souvenir penny machine at the end of a pier. A round copper disc as big as the cube is cranked in from one side,
a notch a beat, and squeezed between two brass rollers at the middle. It comes out as a long thin oval, with a warm glint
sliding along it, and Zara's voice makes the copper glow. One coin follows another, over the green sea.
At the drop the coin bursts into pressed pennies, one spreading along every edge, all stretched differently. Each word she
sings stamps another one afresh, and the rest stay as keepsakes. The kick squashes them all longer, the snare
strikes the front ones in gold, first the two posts and then the two rails. Later they roll along their edges, and the second time
they've aged: verdigris has crept in, and they flip over in the hand.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Souvenirs", "artist": "Etherwood feat. Zara Kershaw", "bpm": 87.5, "seconds": 255}
SWATCHES = {"copper": "#ff5a14", "rust": "#8c1f06", "gold": "#ffd48a", "sea": "#0a7f78", "verdigris": "#1fc79a"}


def setup(cube):
    at, rng = Place(cube), cube.rng
    axis = np.abs(cube.xyz).argmin(axis=1)
    along = (cube.xyz[np.arange(cube.n), axis] / 1.3).astype(np.float32)  # -1 to 1 along its own edge
    return {"hero": Hero("voice", 260, 1200), "score": Score(fade=False), "at": at, "along": along,
            "x": cube.xyz[:, 0].astype(np.float32), "y": cube.xyz[:, 1].astype(np.float32), "z": cube.xyz[:, 2].astype(np.float32),
            "coin": -2.6, "crank": 0.0, "turned": 0.0, "clock": 0.0, "warm": 0.0,
            "long": rng.permutation(np.linspace(0.18, 0.62, 12)), "off": rng.uniform(-0.15, 0.15, 12),
            "age": np.full(12, 99.0), "next": 0, "order": np.array([0, 2, 10, 1, 3, 9, 11, 4, 5, 7, 8, 6]), "hit": np.zeros(12), "side": 0, "raging": False,
            "since": 9.0, "flash": 0.0}


def oval(st, cx, stretch, tilt, size=1.45):
    """How far out each light is in a coin seen from the front, 1 at its rim, and where it is along it."""
    a, b = np.cos(tilt), np.sin(tilt)
    dx, y = st["x"] - cx, st["y"]
    u, v = (a * dx + b * y) / (size * stretch ** 0.8), (a * y - b * dx) / (size / stretch ** 0.8)
    return np.sqrt(u * u + v * v), u


def big_coin(st, c, cx, stretch, tilt, glint, warm):
    r, u = oval(st, cx, stretch, tilt)
    skin = 0.10 / stretch ** 0.3
    face = (r < 1 - skin) & ((u * 3.5) % 1.0 < 0.42)  # the pattern stamped on it, stretching with the metal
    rim = (r >= 1 - skin) & (r < 1)
    shine = np.clip(1 - np.abs(u - glint) / 0.13, 0, 1) * (r < 1)
    out = c["copper"] * (face * (0.16 + 0.55 * warm) + rim * (0.85 + 0.3 * warm))[:, None]
    return out + c["gold"] * (1.1 * shine)[:, None]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = dt / s.span
    if f.discontinuity:
        st.update(coin=-2.6, flash=0.0)
        st["age"][:] = 99.0
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    st["since"] += beats
    st["warm"] += (max(h.shine, 0.6 * h.level) - st["warm"]) * (1 - np.exp(-beats / 0.35))
    st["crank"] = 1.0 if s.ear.beat else st["crank"] * np.exp(-beats / 0.4)
    st["flash"] *= np.exp(-beats / 0.8)
    warm, x, y = st["warm"], st["x"], st["y"]
    # full power counts, whatever the section is called, but the last bars before a drop are the machine's
    st["raging"] = s.togo > 8.5 and (s.drops > 0 and s.drive > (0.4 if st["raging"] else 0.7) or s.storm > 0.8)
    raging = st["raging"] or s.since < 16

    if not raging:
        # --- the machine ----------------------------------------------------------------------
        sea = np.sin(2.2 * st["z"] + 1.1 * x + 0.9 * st["clock"]) * np.sin(3.1 * x - 0.6 * st["clock"])
        rgb += c["sea"] * ((sea > 0.35) * (y < -1.0) * (0.35 + 0.25 * s.ear.air) * alive)[:, None]
        if s.togo < 8.5:  # the last coin stops in the rollers and is pressed longer and longer
            goal = 0.0
            st["coin"] += np.clip(goal - st["coin"], -0.6 * beats, 0.6 * beats)
            stretch, tilt = 1.15 + 1.9 * (1 - s.togo / 8.5) ** 1.5, 0.0
            warm = max(warm, 1 - s.togo / 8.5)
        else:
            st["coin"] += beats * (0.13 + 0.42 * st["crank"])
            if st["coin"] > 3.2:  # the next one is already half way in
                st["coin"] -= 4.6
            through = np.clip((st["coin"] + 0.7) / 1.9, 0, 1)
            stretch = 1 + 1.6 * through * through * (3 - 2 * through)
            tilt = 0.42 * through * np.sin(0.35 * st["clock"])
        glint = 1.3 * np.sin(2 * np.pi * st["clock"] / 8)
        rgb += big_coin(st, c, st["coin"], stretch, tilt, glint, warm) * (alive * s.hero_light)
        if s.togo >= 8.5:  # the coins before and after it
            rgb += big_coin(st, c, st["coin"] - 4.6, 1.0, 0.0, glint, warm) * alive
            rgb += big_coin(st, c, st["coin"] + 4.6, 2.6, 0.42 * np.sin(0.35 * st["clock"]), glint, warm) * alive
        # the rollers, two brass bars of teeth that turn as the crank does
        st["turned"] += beats * (0.13 + 0.42 * st["crank"])
        nip = np.abs(x) < 0.20
        teeth = ((x * np.sign(y) * 5 + 2.2 * st["turned"]) % 1.0) < 0.5
        rgb[nip] *= 0.25
        rgb += c["gold"] * (nip * teeth * (0.45 + 0.5 * st["crank"]) * alive)[:, None]
        return

    # --- keepsakes ------------------------------------------------------------------------------
    second = s.drops >= 2
    scene = s.scene % 3
    age, order = st["age"], st["order"]
    if s.drop:
        age[order] = -np.arange(12) * 0.07  # one to each edge, spreading out in under a beat
        st["flash"], st["since"] = 1.0, 0.0
    if age.min() > 90:
        age[order] = np.arange(12) * 0.5
    age += beats
    st["hit"] *= np.exp(-beats / 0.45)
    if s.ear.snap:  # the press comes down on the front, posts and rails by turns
        st["side"] ^= 1
        st["hit"][[0, 2] if st["side"] else [1, 10]] = 1.0
        if second:
            st["hit"][[4, 6] if st["side"] else [5, 8]] = 0.7
    if h.note and st["since"] > 0.45 or s.ear.beat and st["since"] > 2:
        st["since"] = 0.0
        e = order[st["next"] % 12]
        st["next"] += 1
        age[e] = 0.0
        st["long"][e] = 0.18 + (st["long"][e] + 0.09) % 0.44  # pressed again, to another length
    grown = np.clip(age / 0.5, 0, 1)
    grown = 1 - (1 - grown) ** 3 + 0.35 * np.sin(np.pi * np.clip(age / 0.9, 0, 1)) * np.exp(-np.maximum(age, 0) / 0.5)
    long = np.maximum(st["long"] * grown, 1e-3)
    centre = st["off"].copy()
    w = 2 * np.pi * st["clock"]
    k = np.arange(12)
    if scene == 1:  # they roll along their edges, a wave going round the cube
        centre = 0.55 * np.sin(w / 8 + k * np.pi / 6)
        long = long * 0.75
    if second and scene != 1:  # flipped over in the hand, thin and then wide
        long = long * (0.35 + 0.65 * np.abs(np.cos(w / 16 + k * np.pi / 4)))
    long = np.minimum(long * (1 + 0.30 * s.ear.thump) + 0.18 * st["hit"], 0.85)
    edge = st["at"].edge
    t = (st["along"] - centre[edge]) / long[edge]
    r = np.abs(t)
    on = (r < 1) & (age[edge] >= 0)
    rim = on & ((1 - r) * long[edge] < 0.085)
    fresh = np.exp(-np.maximum(age, 0) / 0.7)[edge]
    shine = on * np.clip(1 - np.abs(t - 1.25 * np.sin(w / 8 + k * 0.9)[edge]) * long[edge] / 0.10, 0, 1)
    front = np.isin(k, (0, 1, 2, 10))
    full = np.where(front, 0.25 + 0.25 * warm + 0.35 * s.ear.rumble, 0.0)[edge]  # the ones behind are only outlines
    face = on * np.sqrt(np.clip(1 - r * r, 0, 1)) * (full + 0.8 * fresh)
    tone = np.tile(c["copper"], (12, 1))
    if second:  # every third one has gone green, and more of them as it goes on
        green = (k * 5 % 12) < 4 + 2 * min(2, s.scene)
        tone[green] = c["verdigris"]
    tone = tone[edge]
    rgb += tone * (face + rim * (0.75 + 0.35 * st["crank"]))[:, None]
    rgb += c["gold"] * (shine * (0.6 + 0.5 * warm) + on * (0.3 * fresh + 0.7 * st["hit"][edge]))[:, None]
    if scene == 2:  # one great coin turns over slowly inside, and the keepsakes light where it covers them
        q, _ = oval(st, 0.0, 1.9, w / 32)
        rgb *= np.where(q < 1, 1.25, 0.35)[:, None]
        rgb += c["gold"] * ((np.abs(q - 1) < 0.05) * (0.5 + 0.5 * warm))[:, None]
    if st["flash"] > 0.05:  # the coin that burst, its outline flying off
        q, _ = oval(st, 0.0, 1.0, 0.0, 0.9 + 1.6 * (1 - st["flash"]))
        rgb += c["gold"] * ((np.abs(q - 1) < 0.07) * st["flash"])[:, None]
    rgb *= s.light
