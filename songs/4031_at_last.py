"""The gap in a slow dance. Two tall soft shapes, one midnight blue and one warm ivory, sway together on the
crowd's side with a strip of dark between them. Each line she sings makes the strip a finger narrower, and the
two edges that face each other glow with her voice, under a dim gold rail. On her biggest note the dark closes:
where they touch, one honey seam lights, and it stays lit as the pair turns, swinging from the left post to the
right one and standing floor to roof each time it gets there. The next chorus wraps a second seam round them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "At Last", "artist": "Etta James", "bpm": 114.47, "seconds": 180}
SWATCHES = {"midnight": "#1430c8", "deep": "#0a0e58", "ivory": "#ffd9a0", "blush": "#ff9a5c", "gold": "#c87a10",
            "honey": "#ff9200"}


def setup(cube):
    g = Place(cube)
    front = np.clip((g.z - 0.55) / 0.20, 0, 1)      # the couple dance on the crowd's side
    return {
        "her": Hero("voice", 280, 1250), "score": Score(fade=False), "at": g, "front": front,
        "roof": (g.y > 0.78) * (g.z < -0.72),
        "fold": 0.82 + 0.18 * np.sin(9.0 * g.x + 2.0 * g.y),   # the hang of the cloth
        "sway": 0.0, "turn": 0.0, "gap": 0.62, "quiet": 0.0, "lines": 0, "sung": 0, "touch": 0.0,
        "glow": 0.0, "rings": [], "lean": 0.0, "burst": 0.0,
    }


def render(f, rgb):
    m, c = f.state, f.colour
    g, her = m["at"], m["her"]
    s = m["score"].follow(f, her)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["rings"].clear()
        m.update(gap=0.62, quiet=0.0, lines=0, sung=0, touch=0.0, burst=0.0)
    alive = min(1.0, 3.5 * f.energy)

    # A line of singing is a few syllables, then a breath
    m["quiet"] = 0.0 if her.on else m["quiet"] + beats
    if her.note:
        m["sung"] += 1
    if m["quiet"] > 0.9 and m["sung"] >= 4:
        m["lines"] += 1
        m["sung"] = 0
    if s.drop:
        m["burst"], m["turn"] = 1.0, 0.0
    m["burst"] *= np.exp(-beats / 5.0)

    met = s.drops > 0
    m["touch"] += (float(met) - m["touch"]) * (1 - np.exp(-beats / (0.25 if met else 2.0)))
    touch = m["touch"]
    near = np.clip(1 - s.togo / 8, 0, 1) if s.togo < 8 else 0.0   # the breath before her big note
    goal = 0.0 if met else 0.16 + 0.46 * np.exp(-m["lines"] / 7.0) - 0.10 * near
    m["gap"] += (goal - m["gap"]) * (1 - np.exp(-beats / (0.2 if met else 1.5)))
    gap = m["gap"]

    # The sway: a slow side to side with the weight arriving on the beat
    m["sway"] += beats / 12.0
    side = np.sin(2 * np.pi * m["sway"])
    side = side * (1.35 - 0.35 * side * side)
    m["turn"] += beats / 24.0
    swing = np.sin(2 * np.pi * m["turn"])
    angle = touch * 0.80 * np.clip(1.35 * swing, -1, 1)           # rests a while on each post
    centre = 0.20 * side * (1 - touch)
    lean = 0.17 * side * (1 - touch)
    d = g.x * np.cos(angle) + g.z * np.sin(angle) - centre - lean * g.y

    # --- the two of them -------------------------------------------------------
    breathe = 0.05 * side + 0.05 * ear.rumble
    wide = (0.88 - 0.42 * near) * (1 - touch) + touch * (0.86 + 0.10 * ear.rumble + 0.22 * m["burst"])
    off = np.abs(d) - gap / 2
    body = np.clip(off / 0.03, 0, 1) * np.clip((wide + breathe - off) / 0.34, 0, 1)
    body = body * m["fold"] * (m["front"] + touch * 0.13 * (1 - m["front"]))
    hold = (1 - 0.62 * near) * (1 + 0.55 * touch)
    his, hers = body * (d < 0), body * (d >= 0)
    dim = 1 - 0.25 * her.shine * (1 - touch)
    rgb += (c["midnight"] * 0.55 + c["deep"] * 0.25) * (his * hold * dim * alive * (0.75 + 0.45 * ear.rumble))[:, None]
    tone = c["blush"] + (c["ivory"] - c["blush"]) * np.clip(1.1 - off / 0.8, 0, 1)[:, None]
    rgb += tone * (hers * hold * alive * (0.30 + 0.34 * her.level))[:, None]

    # --- the gold rail overhead, brighter with the strings -----------------------
    rail = m["roof"] * (0.20 + 0.30 * ear.voice) * (1 - 0.5 * near) * alive
    rgb += c["gold"] * (rail * (0.75 + 0.25 * np.sin(5 * g.around * 2 * np.pi + 2 * np.pi * m["sway"])))[:, None]

    # --- her voice: the two edges that face each other ---------------------------
    m["glow"] += (her.level * her.shine - m["glow"]) * (1 - np.exp(-beats / 0.15))
    edge = np.clip(1 - np.abs(off - 0.05) / 0.085, 0, 1) * m["front"] * (1 - touch)
    voice = m["glow"] * alive * (1 - 0.35 * near)
    rgb += c["ivory"] * (edge * (d >= 0) * (0.12 + 1.1 * voice))[:, None]
    rgb += c["midnight"] * (edge * (d < 0) * (0.15 + 0.9 * voice))[:, None]

    # --- the seam ----------------------------------------------------------------
    if touch > 0.02:
        thick = 0.15 + 0.06 * m["glow"] + 0.10 * m["burst"]
        seam = np.clip((thick - np.abs(d)) / 0.035, 0, 1)
        rgb *= (1 - 0.9 * seam * touch)[:, None]
        rgb += c["honey"] * (seam * touch * (0.75 + 0.45 * m["glow"] + 0.4 * m["burst"]) * alive)[:, None]
        if s.drops >= 2:   # a second seam winds up round both of them, like an arm
            wind = (g.around + 0.32 * g.up - m["turn"] * 0.5) % 1.0
            arm = np.clip((0.060 - np.abs(wind - 0.5)) / 0.015, 0, 1) * (0.35 + 0.65 * m["front"])
            rgb += c["honey"] * (arm * (0.35 + 0.45 * m["glow"]) * alive)[:, None]
        # each syllable climbs the honey as a pale ring
        if her.note:
            m["rings"] = m["rings"][-3:] + [0.0]
        m["rings"] = [r + beats / 2.2 for r in m["rings"] if r < 1.2]
        for r in m["rings"]:
            ring = np.clip(1 - np.abs(g.up - r) / 0.08, 0, 1) * seam
            rgb += c["ivory"] * (ring * 0.8 * (1.2 - r) * touch * alive)[:, None]
