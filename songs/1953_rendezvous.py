"""Late for a meeting by the fountain. One low amber scooter lamp waits in a bottom corner of the front, blinking
twice; an aqua one blinks its answer from the opposite corner, while dusty rose shutters go out one by one and
every kick sends a ripple from the middle of the floor up the posts. Each note lights a window along the roof.
At the drop the lamps ride off and circle each other round the front, beams ahead and tyre tread behind. Later
they ride at each other and pass, then one follows close behind the other, then they circle at twice the speed.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rendezvous", "artist": "RÜFÜS DU SOL", "bpm": 126.0, "seconds": 260}
SWATCHES = {"amber": "#ff9208", "aqua": "#0fe0cc", "rose": "#e0506e", "pale": "#ffd9c8"}
WINDOWS = 9


def setup(cube):
    g = Place(cube)
    x, y = g.x, g.y
    # the way round the square: 0-1 along the floor, 1-2 up the right, 2-3 back along the roof, 3-4 down the left
    road = np.where(np.abs(y) >= np.abs(x), np.where(y < 0, (x + 1) / 2, 2 + (1 - x) / 2),
                    np.where(x > 0, 1 + (y + 1) / 2, 3 + (1 - y) / 2)).astype(np.float32)
    square = np.abs(g.z) > 0.68
    # how far water has run from the middle of the floor
    run = np.where(y < -0.7, np.abs(x), np.where(np.abs(x) > 0.68, 2 + y, 3 + 1 - np.abs(x))).astype(np.float32)
    shutter = ((y + 1) / 2 * 11).astype(int)
    return {"hero": Hero("lead", 330, 800), "score": Score(), "at": g, "road": road, "square": square,
            "front": g.z > 0.68, "run": run, "shutter": shutter, "slat": ((y + 1) / 2 * 11 % 1 < 0.5) & (np.abs(x) > 0.68) & square,
            "tread": (road * 13 + 0.5 * (np.abs(g.z) > 0.86)) % 1 < 0.45, "face": np.where(square, 1.0, 0.0) * np.where(g.z > 0, 1.0, 0.7),
            "window": np.clip(((x + 1) / 2 * WINDOWS).astype(int), 0, WINDOWS - 1),
            "pane": (y > 0.72) & (g.z > 0.68) & ((x + 1) / 2 * WINDOWS % 1 > 0.18),
            "a": 0.0, "b": 2.0, "va": 0.0, "vb": 0.0, "clock": 0.0, "ripples": [], "glow": np.zeros(WINDOWS), "own": np.zeros(WINDOWS, int),
            "last": 0, "ride": 0.0, "meet": 0.0, "dusk": 1.0}


def wrap(d):
    return (d + 2) % 4 - 2


def blink(beat, at):
    """Two winks, half a beat apart, once every four beats."""
    d = (beat - at) % 4
    return float(d < 0.3 or 0.5 < d < 0.85)


def lamp(m, at, way, beam, tail, bright):
    """One scooter: the lamp itself, its beam ahead and the tread it leaves."""
    ahead = wrap(m["road"] - at) * way
    near = np.abs(ahead)
    shine = np.where(ahead > 0, np.clip(1 - ahead / max(beam, 1e-3), 0, 1) ** 1.3, 0) * 0.8
    if tail > 0.02:
        shine = np.maximum(shine, m["tread"] * (ahead < 0) * np.clip(1 + ahead / tail, 0, 1) ** 0.6 * 0.6)
    return np.maximum(shine * m["face"], np.where(m["square"], 1.0, 0.45) * (near < 0.11)) * bright, near


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        m["ripples"].clear()
        m["clock"] = 0.0
    alive = min(1.0, 4 * f.energy)
    m["clock"] += beats
    if ear.beat:  # stay on the beat that's heard
        m["clock"] += 0.5 * ((m["clock"] + 0.5) % 1 - 0.5) * -1
    if s.drop:
        m.update(a=0.0, b=2.0, va=0.25, vb=0.25, ride=1.0)
    riding = float(np.clip((s.storm - 0.4) / 0.4, 0, 1)) if s.drops else 0.0
    m["ride"] += (riding - m["ride"]) * (1 - np.exp(-beats / (0.3 if riding > m["ride"] else 4)))
    ride = m["ride"]

    # --- where the two of them are -----------------------------------------------------------
    scene = s.scene % 4 if ride > 0.3 else 0
    if ride > 0.02:
        pace = (0.25, 0.25, 0.25, 0.5)[scene] * (0.3 + 0.7 * ride)
        m["va"] += (pace - m["va"]) * (1 - np.exp(-beats / 1.0))
        if scene == 1:
            goal = -pace  # riding at each other
        else:
            gap = 2.0 if scene != 2 else -0.75
            goal = pace + float(np.clip(0.5 * wrap(m["a"] + gap - m["b"]), -0.6, 0.6))
        m["vb"] += (goal - m["vb"]) * (1 - np.exp(-beats / 1.0))
        m["a"] = (m["a"] + m["va"] * beats) % 4
        m["b"] = (m["b"] + m["vb"] * beats) % 4
    else:  # waiting, and rocking on the spot more as time goes by
        sway = 0.10 * min(1.0, s.opened / 64) * np.sin(np.pi * m["clock"] / 4)
        m["a"] += wrap(0.02 + sway - m["a"]) * (1 - np.exp(-beats / 2))
        m["b"] += wrap(2.02 - sway - m["b"]) * (1 - np.exp(-beats / 2))

    # --- dusk: rose shutters going out from the top, a slat at a time ------------------------------
    left = 1 - 0.85 * min(1.0, s.opened / 112) if not s.drops else 0.4 - 0.4 * ride * np.cos(np.pi * m["clock"] / 32) ** 2
    m["dusk"] += (left - m["dusk"]) * (1 - np.exp(-beats / 2))
    level = m["dusk"] * 11
    lit = m["slat"] * np.clip(level - m["shutter"], 0, 1)
    rgb += c["rose"] * (lit * (0.24 + 0.14 * ride + 0.16 * ear.rumble) * alive)[:, None]

    # --- the fountain: a ripple for every kick, out along the floor and up the posts ---------------
    if ear.beat and s.drive > 0.4:
        m["ripples"] = m["ripples"][-3:] + [0.0]
    reach = 2.2 + 1.6 * ride
    water = np.zeros(g.n, np.float32)
    for i, was in enumerate(m["ripples"]):
        now = m["ripples"][i] = was + 1.15 * beats
        if now < reach:
            water = np.maximum(water, (np.abs(m["run"] - now) < 0.13 - 0.02 * now) * (1 - now / reach) ** 0.7)
    rgb += (c["rose"] * 0.7 + c["pale"] * 0.3) * (water * m["face"] * (0.55 + 0.35 * ride) * s.drive * alive)[:, None]

    # --- the lamps -------------------------------------------------------------------------------
    winks = m["clock"] % 8 if s.opened < 32 else m["clock"] % 4
    wink_a, wink_b = blink(winks, 0) * (winks < 4), blink(winks, 2) * (winks < 4)
    note = 0.75 + 0.25 * h.level
    on_a, on_b = 0.34 + 0.66 * max(wink_a, ride), 0.16 + 0.84 * max(wink_b, ride)
    ways = (1, 1) if ride < 0.02 else (1, 1 if m["vb"] >= 0 else -1)
    throw = 0.55 + 0.1 * ride
    one, near_a = lamp(m, m["a"], ways[0], throw * (0.35 + 0.65 * max(wink_a, ride)), 1.0 * ride, on_a * note)
    two, near_b = lamp(m, m["b"], ways[1], throw * (0.35 + 0.65 * max(wink_b, ride)), 1.0 * ride, on_b * note)
    rgb *= (1 - 0.85 * np.minimum(1, one + two))[:, None]
    rgb *= s.light
    glow = (alive * s.hero_light)
    rgb += c["amber"] * (one * glow)[:, None]
    rgb += c["aqua"] * (two * glow)[:, None]
    hot = (near_a < 0.05) * on_a + (near_b < 0.05) * on_b
    rgb += c["pale"] * (hot * m["square"] * 0.45 * glow)[:, None]
    # when they pass, a warm flash of recognition spreads from the spot
    if scene == 1 and ride > 0.3 and abs(wrap(m["a"] - m["b"])) < 0.1:
        m["meet"] = 1.0
        m["spot"] = m["a"]
    m["meet"] *= np.exp(-beats / 0.8)
    if m["meet"] > 0.03:
        ring = np.abs(np.abs(wrap(m["road"] - m["spot"])) - 0.9 * (1 - m["meet"])) < 0.1
        rgb += c["pale"] * (ring * m["face"] * m["meet"] * 0.9 * glow)[:, None]

    # --- the hero: each note lights a window along the roof -----------------------------------------
    m["glow"] *= np.exp(-beats / 1.1)
    if h.note:
        spot = int(np.clip(h.pitch * WINDOWS, 0, WINDOWS - 1))
        if spot == m["last"]:
            spot = (spot + 4) % WINDOWS  # the same note again: someone across the way
        m["last"], m["glow"][spot] = spot, 1.0
        m["own"][spot] = 1 - m["own"].take(spot)
    pane = m["pane"] * m["glow"][m["window"]]
    warm = m["own"][m["window"]] == 1
    rgb *= (1 - pane)[:, None]
    rgb += c["amber"] * (pane * warm * glow)[:, None] + (c["pale"] * 0.85) * (pane * ~warm * glow)[:, None]
