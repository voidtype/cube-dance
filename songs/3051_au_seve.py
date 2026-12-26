"""Shepherd moons. A ribbon of ice grit, pale oyster and tea rose, is stretched across the front of the cube with a
sharp little moon holding each end, one white and one rust. Each snare they haul it round to a new slant, each kick
splits it into ringlets that close up again, and each stab kinks it and bunches it into knots that comb out smooth.
At the drop the moons let go and cut across the front, and the ribbon frays into three braided strands that whip up
and down the posts, until the moons come back for it and herd it straight."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Au Seve - TC Bootleg", "artist": "Julio Bashmore ", "bpm": 173, "seconds": 273}
SWATCHES = {"oyster": "#d9e6e0", "rose": "#ff5f78", "rust": "#ff3a0a", "white": "#ffffff", "shade": "#3b4a78"}


def setup(cube):
    g = Place(cube)
    front = g.z > 0.6
    return {"hero": Hero("stab", 350, 2000), "score": Score(), "at": g,
            "grit": (0.12 + 0.88 * g.grain ** 1.2).astype(np.float32), "front": front,
            "near": np.where(front, 1.0, 0.5).astype(np.float32),
            "clock": 0.0, "slant": 0.35, "aim": 0.35, "split": 0.0, "kink": 0.0, "phase": 0.0, "whip": 0.0,
            "loud": 0.0, "ref": 0.36, "heat": 0.4, "braid": 0.0,
            "weight": False, "low": 0.0, "held": 0.0, "most": 1e-4, "near_by": 0.0, "away": 0.0,
            "loose": 99.0, "way": 1}


def rim(angle):
    """Where a line at this angle through the middle meets the square front."""
    x, y = np.cos(angle), np.sin(angle)
    m = max(abs(x), abs(y))
    return x / m * 0.93, y / m * 0.93


def weigh(m, f, s, beats):
    """The low end as it comes off the desk. True on the frame it lands after a stretch without."""
    wave, was = f.audio.wave, m["weight"]
    if f.discontinuity:
        m.update(low=0.0, held=0.0, away=0.0, near_by=0.0)
    if wave is None or len(wave) < 64:
        m["weight"] = s.drive > 0.5
    else:
        mono = np.asarray(wave).mean(axis=1, dtype=np.float64)
        total, n = np.cumsum(mono), len(mono) // 16
        low = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
        now = float(np.sqrt(np.square(mono).mean()))
        m["low"] += (low - m["low"]) * (1 - np.exp(-f.dt / 0.12))
        m["held"] = max(m["low"], m["held"] * np.exp(-f.dt / 1.5))
        m["most"] = max(m["held"], m["most"] * np.exp(-f.dt / 600), 1e-4)
        m["near_by"] += (now - m["near_by"]) * (1 - np.exp(-f.dt / (0.1 if now > m["near_by"] else 0.5)))
        big, part = (0.25, 0.3) if was else (0.4, 0.6)
        m["weight"] = m["held"] > big * m["most"] and m["held"] > part * m["near_by"] and f.energy > 0.05
    lands = m["weight"] and not was and m["away"] > 12
    m["away"] = 0.0 if m["weight"] else m["away"] + beats
    return lands


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else f.energy * 0.4
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-f.dt / 0.4))
    st["ref"] = max(st["ref"] * np.exp(-f.dt / 900), st["loud"])
    full = np.clip((st["loud"] / st["ref"] - 0.58) / 0.27, 0, 1) if f.energy > 0.1 else 0.0
    st["heat"] += (full - st["heat"]) * (1 - np.exp(-f.dt / (0.10 if full > st["heat"] else 0.8)))
    heat, alive = st["heat"], min(1.0, 4 * f.energy)
    # The low end lands: the moons let go and the ribbon bursts into the braid, thick and bright
    st["loose"] = min(999.0, st["loose"] + beats)
    if f.discontinuity:
        st["loose"] = 99.0
    if weigh(st, f, s, beats) or s.drop and st["loose"] > 24:
        st["loose"], st["heat"], st["braid"] = 0.0, 1.0, 1.0
        st["way"] = -st["way"]
    burst = float(np.clip(1.4 - st["loose"] / 14, 0, 1))
    # 0 herding, 1 braid, 2 two ribbons crossed, 3 braid with the ribbon through it
    act = (s.scene + (s.drops > 0)) % 4 if heat > 0.3 else 0
    if st["loose"] < 30:
        act = 1
    st["clock"] += beats
    st["whip"] += beats * (0.10 + 0.16 * heat + 0.12 * ear.rumble)
    ease = lambda t: 1 - np.exp(-beats / t)
    if ear.snap and heat > 0.3:
        st["aim"] += TAU / 8 * (2 if act == 2 else 1)
    st["aim"] += beats * 0.012 * (1 + 2 * heat)
    st["slant"] += (st["aim"] - st["slant"]) * ease(0.28)
    st["split"] = 1.0 if ear.kick else st["split"] * np.exp(-beats / 0.9)
    if h.note:
        st["kink"] = 1.0
        st["phase"] += 2.1
    st["kink"] *= np.exp(-beats / 0.8)
    braid = float(act in (1, 3))
    st["braid"] += (braid - st["braid"]) * ease(0.3)
    grit, near = st["grit"], st["near"]
    grit = np.maximum(grit, 0.9 * burst)  # so much ice at once that it shines solid
    pearl, rose, rust, white, shade = (np.zeros(f.cube.n, np.float32) for _ in range(5))

    # --- the ribbon, held at both ends
    held = 1.0 if act != 1 else 1 - st["braid"]
    slants = (st["slant"],) if act != 2 else (st["slant"], -st["slant"] + 0.6)
    if held > 0.03:
        for k, a in enumerate(slants):
            ca, sa = np.cos(a), np.sin(a)
            along = g.x * ca + g.y * sa
            off = g.y * ca - g.x * sa + 0.16 * g.z * np.sin(st["clock"] * 0.1)
            off = off + 0.26 * st["kink"] * np.sin(5.5 * along - 5 * st["clock"] + st["phase"])
            knots = 1 + 0.8 * st["kink"] * np.sin(11 * along + st["phase"])
            gap = 0.30 + (0.16 + 0.22 * st["split"]) * heat
            wide = (0.095 + 0.05 * ear.rumble * heat) * knots
            mid = np.abs(off) < wide * (2.2 - 0.8 * heat)
            sides = np.abs(np.abs(off) - gap) < wide
            outer = np.abs(np.abs(off) - 2 * gap) < wide * 0.8
            pearl += mid * grit * held * (1.0 if k == 0 else 0.7)
            rose += sides * grit * held * (0.25 + 0.75 * heat)
            shade += outer * grit * held * heat

    # --- the braid: three strands round all four walls
    if st["braid"] > 0.03:
        for j, tone in enumerate((pearl, rose, rust)):
            swing = 1.12 * np.sin(TAU * (g.around * 2 + st["whip"] * st["way"]) + j * TAU / 3
                                  + 0.7 * st["kink"] * np.sin(TAU * 3 * g.around + st["phase"]))
            body = np.abs(g.y - swing) < 0.17 + 0.09 * ear.rumble + 0.08 * st["split"] + 0.14 * burst
            tone += body * grit * st["braid"] * (0.95 if act == 1 else 0.7)

    # --- the moons, sharp and clear of the ice
    loose = st["braid"] if act == 1 else 0.0
    cut = st["clock"] * 0.25
    step = np.floor(cut) + 1 - (1 - cut % 1.0) ** 3
    sweep = 0.93 * np.cos(np.pi * step)
    size = 0.25 + 0.05 * heat + 0.10 * st["split"] * heat + 0.05 * h.level
    ex, ey = rim(st["slant"] + 0.55)  # just ahead of the ends of the ribbon
    for sign, tone in ((1, white), (-1, rust)):
        # let go, they fly across the front, one along the top and one along the floor
        mx, my = ex * sign * (1 - loose) + sweep * sign * loose, ey * sign * (1 - loose) + 0.93 * sign * loose
        d = np.sqrt((g.x - mx) ** 2 + (g.y - my) ** 2 + (0.5 * (np.abs(g.z) - 0.93)) ** 2)
        moon = d < size
        clear = (d < size + 0.13) & ~moon
        for v in (pearl, rose, rust, white, shade):
            v[moon | clear] *= 0.08
        tone += moon * (0.8 + 0.2 * st["split"])
        if act == 2 and heat > 0.3:  # the other ribbon has moons of its own
            ox, oy = rim(slants[1] - 0.55)
            tone += (np.hypot(g.x - ox * sign, g.y - oy * sign) < 0.2) * (np.abs(g.z) > 0.6) * 0.8
    dim = near * alive * (0.38 + 0.62 * heat) * s.light
    for v, name in ((pearl, "oyster"), (rose, "rose"), (rust, "rust"), (white, "white"), (shade, "shade")):
        rgb += np.multiply.outer((v * dim).astype(np.float32), c[name])
