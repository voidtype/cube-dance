"""The last boss, looking straight at you. The top of the frame is its health bar, and every snare knocks a
chunk off that falls and bursts on the floor. Under it two slanted eyes burn on the posts and the floor rail is
a row of teeth: the growling bass opens the jaw and drives the scales up the posts, and each kick is a claw
swipe. When the music slams back in the empty bar refills in the next colour and the beast has grown: bigger
eyes, then a second pair. In the quiet it dozes, eyes shut to slits, with the bar creeping down.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, skin

API = 1
SONG = {"title": "Boss Mode", "artist": "Knife Party", "bpm": 176.0, "seconds": 229}
SWATCHES = {"blood": "#ff0a1e", "poison": "#8a14ff", "gold": "#ff8a00", "acid": "#7dff00", "swamp": "#0a7a2c",
            "magma": "#ff4a00", "bone": "#fff2cf"}
CHUNKS = 16


def setup(cube):
    g = Place(cube)
    face = np.where(np.abs(g.z) > 0.7, g.x, g.z)  # left to right on whichever side it is
    slot = (face + 1) / 2 * CHUNKS
    post = (np.abs(g.x) > 0.68) & (np.abs(g.z) > 0.68)
    tooth = 1 - np.abs((face * 3.5 + 0.5) % 1 * 2 - 1)
    return {"hero": Hero("bass", 50, 300), "score": Score(fade=False), "at": g, "face": face, "post": post,
            "chunk": np.clip(slot.astype(int), 0, CHUNKS - 1), "solid": (slot % 1 > 0.2) & (g.y > np.where(g.z > 0.68, 0.72, 0.93)),
            "floor": g.y < -0.7, "tooth": tooth,
            "scale": (g.y * 5 + np.abs(g.x) * 5) % 1 < 0.62, "right": g.x > 0,
            "slant": 1.2 * (np.abs(g.x) - 0.85),
            "fast": 0.0, "slow": 0.0, "full": 1e-3, "since": 99.0, "health": float(CHUNKS), "shown": float(CHUNKS),
            "phase": 0, "debris": [], "claws": [], "swipes": 0, "size": 0.0, "breath": 0.0, "wait": 0.0, "hurt": 0.0,
            "open": 0.3, "power": 0.5}


def weigh(f, m, span):
    """How heavy the music is next to the heaviest so far, and whether it just slammed back in."""
    dt, wave = f.dt, f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) > 32 else 0.3 * f.energy
    m["fast"] += (loud - m["fast"]) * (1 - np.exp(-dt / 0.2))
    m["slow"] += (loud - m["slow"]) * (1 - np.exp(-dt / 3.0))
    m["full"] = max(m["full"] * np.exp(-dt / 200), m["slow"], 1e-3)
    m["since"] += dt / span
    now = float(np.clip(m["fast"] / m["full"], 0, 1.1))
    m["power"] += (now - m["power"]) * (1 - np.exp(-dt / (0.08 if now > m["power"] else 0.5)))
    return m["fast"] > 1.28 * m["slow"] and now > 0.8 and m["since"] > 32


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        m["debris"].clear(), m["claws"].clear()
        m.update(since=99.0, slow=m["fast"])
    slam = weigh(f, m, s.span) and (ear.kick or ear.beat) or s.drop
    alive = min(1.0, 4 * f.energy)
    p = float(np.clip((m["power"] - 0.55) / 0.38, 0, 1))
    m["wait"] = max(0.0, m["wait"] - beats)

    # --- the fight ------------------------------------------------------------------
    hit = ear.snap and m["wait"] <= 0 and alive > 0.3
    if hit and m["health"] > 0:
        m["health"] -= 1
        m["wait"], m["hurt"] = 1.7 if p > 0.4 else 6.0, 1.0
        m["debris"] = m["debris"][-4:] + [[0.0, (m["health"] + 0.5) / CHUNKS * 2 - 1]]
    if slam or m["health"] <= 0 and ear.kick and p > 0.3 and m["wait"] <= 0:
        m["phase"] += 1
        m["health"], m["shown"], m["wait"] = float(CHUNKS), 0.0, 4.0
        m["since"] = 0.0
    if m["shown"] < m["health"]:
        m["shown"] = min(m["health"], m["shown"] + beats * CHUNKS / 2.5)
    else:
        m["shown"] = m["health"]
    phase = m["phase"]
    m["size"] += (min(phase, 2) / 2 - m["size"]) * (1 - np.exp(-beats / 1.5))
    size = m["size"]
    bar = c[("blood", "poison", "gold")[phase % 3]]
    hide = c[("acid", "magma", "acid")[phase % 3]]
    m["hurt"] *= np.exp(-beats / 0.6)
    roar = np.exp(-m["since"] / 5)

    # --- its bulk, heaving in the dark ---------------------------------------------------
    m["breath"] += beats * (0.05 + 0.08 * p)
    heave = np.sin(2 * np.pi * m["breath"])
    bulk = ball(f.cube.xyz - np.array([0.35 * np.sin(m["breath"] * 2.3), -0.45 + 0.3 * heave, 0.35], np.float32),
                1.35 + 0.35 * size + 0.12 * h.level)
    rgb += c["swamp"] * (skin(bulk, 0.08) * (g.y < 0.7) * (0.3 + 0.4 * p))[:, None]

    # --- claw swipes, a post at a time ---------------------------------------------------
    if (ear.kick or ear.beat) and p > 0.35 and (not m["claws"] or m["claws"][-1][0] > 0.45):
        m["swipes"] += 1
        m["claws"] = m["claws"][-2:] + [[0.0, m["swipes"] % 2]]
    for claw in m["claws"]:
        claw[0] += beats
        fade = np.exp(-claw[0] / 0.4)
        if fade < 0.05:
            continue
        lean = g.y - 2.2 * (np.abs(g.x) - 0.85) + 0.12
        cut = (np.abs(lean) < 0.42) & ((lean * 3.6 + 0.5) % 1 < 0.34) & (g.y > 0.62 - 4.0 * claw[0])
        mine = m["post"] & (m["right"] == bool(claw[1]))
        rgb += (bar * 0.75 + c["bone"] * 0.35 * np.exp(-claw[0] / 0.2)) * (cut & mine)[:, None] * (fade * (0.5 + 0.5 * p))

    # --- the roar when the music slams in: a ring torn up out of the mouth ----------------------
    if m["since"] < 3:
        ring = np.abs(g.y - (-1 + 1.1 * m["since"])) < 0.13
        rgb += hide * (ring * (1.1 - 0.3 * m["since"]))[:, None]

    # --- the eyes ------------------------------------------------------------------------
    awake = 0.15 + 0.85 * p
    m["open"] += (awake * (1 - 0.6 * m["hurt"]) - m["open"]) * (1 - np.exp(-beats / 0.25))
    tall = (0.03 + 0.09 * m["open"]) * (1 + 0.6 * size)
    off = g.y - (0.38 + 0.04 * heave) - m["slant"]
    look = 0.45 * tall * np.sin(m["breath"] * 5.1)
    eye = m["post"] & (np.abs(off) < tall) & ~((np.abs(off - look) < 0.24 * tall) & (np.abs(g.x) < 0.93))
    if phase >= 2:
        low = g.y - 0.06 - m["slant"]
        eye |= m["post"] & (np.abs(low) < 0.4 * tall)
    socket = m["post"] & (np.abs(off) < tall + 0.2)
    rgb *= (1 - socket)[:, None]
    rgb += (hide * 0.8 + c["bone"] * 0.35 * roar) * (eye * (0.35 + 0.65 * p) * alive)[:, None]

    # --- the health bar, with the chunk that was just lost -----------------------------------
    left = m["solid"] & (m["chunk"] < m["shown"])
    low = 0.6 + 0.4 * np.cos(np.pi * ear.beats) if m["health"] <= 3 and p > 0.3 else 1.0
    rgb += bar * (left * (0.30 + 0.45 * p + 0.25 * m["hurt"]) * (0.5 + 0.5 * low) * alive)[:, None]
    if m["hurt"] > 0.05:
        gone = m["solid"] & (m["chunk"] == int(m["health"]))
        rgb += c["bone"] * (gone * m["hurt"] * 1.1)[:, None]
    for bit in m["debris"]:
        bit[0] += beats
        fall = 0.8 - 0.9 * bit[0] ** 2
        if fall > -0.85:
            rgb += c["bone"] * ((np.abs(m["face"] - bit[1]) < 0.09) & (np.abs(g.y - fall) < 0.13))[:, None]
        else:
            burst = bit[0] - 1.35
            if burst < 2:
                splash = m["floor"] & (np.abs(np.abs(m["face"] - bit[1]) - 0.5 * burst) < 0.09)
                rgb += (bar * 0.6 + c["bone"] * 0.4) * (splash * np.exp(-burst / 0.7))[:, None]

    # --- the hero: a growl opens the jaw --------------------------------------------------------
    growl = float(np.clip((h.level - 0.4) / 0.6, 0, 1)) ** 1.4 * alive * (0.3 + 0.7 * p)
    throat = hide + (c["magma"] - hide) * (0.7 * h.pitch)
    jaw = m["post"] & m["scale"] & (g.y < -0.98 + (0.5 + 0.25 * size) * growl)
    teeth = m["floor"] & (m["tooth"] > 0.84 - 0.36 * growl)
    rgb += throat * (jaw * (0.35 + 0.65 * growl))[:, None]
    rgb += c["bone"] * (teeth * (0.16 + 0.84 * growl))[:, None]
