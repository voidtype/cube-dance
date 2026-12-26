"""Getting your head checked by a jumbo jet, seen from the grass at the runway fence.

Quiet parts are tufts of dull green along the floor, crickets, and two white landing lamps on the front
top edge that spread apart as the jet gets nearer. While the beat runs it's a working runway: amber lamps
race out from the middle and up the posts, turbines spin in the top corners on the bass, and the snare
drops the orange wheels. The drop is the belly: slate panels roar over from back to front and stay
overhead, seams streaming at you, with the grass slammed flat. The second drop flies it banked, wing down.
A shout ("woo", then "hoo") throws the two lamps wide apart, then down the posts.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Song 2", "artist": "Tookie Tookie", "bpm": 172, "seconds": 178}
SWATCHES = {"grass": "#3f8f1c", "lamp": "#fff6e0", "slate": "#2c5cc0", "deep": "#0a1a50", "wheel": "#ff5a08",
            "amber": "#ffa010", "fan": "#a8dcff"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    tuft = np.floor((x * 1.0 + z * 1.31) * 8.5).astype(int) + 40
    tall = (0.10 + 0.42 * cube.rng.random(100) ** 1.5)[tuft]
    # From the middle of the top edge (0) to the corner (1) and down the post (2), on each side
    path = np.where(y > 0.72, np.minimum(np.abs(x), 0.9) / 0.9, 1 + (0.9 - y) / 1.8)
    path = np.where((np.abs(x) > 0.7) | (y > 0.72), path, 9.0)
    # The same the other way: along the floor from the middle, then up
    rise = np.where(y < -0.72, np.minimum(np.abs(x), 0.9) / 0.9, 1 + (y + 0.9) / 1.8)
    rise = np.where((np.abs(x) > 0.7) | (y < -0.72), rise, 2.0 + np.abs(1 - np.abs(x)))
    ex, ey = np.abs(x) - 0.885, y - 0.885
    return {
        "hero": Hero("voice", 380, 1300), "score": Score(), "at": g,
        "tall": tall, "tone": (0.55 + 0.45 * cube.rng.random(100))[tuft], "sway": cube.rng.random(100)[tuft] * TAU,
        "path": path, "rise": rise, "front": z > 0.7,
        "fan_r": np.hypot(ex, ey), "fan_a": np.arctan2(ey, ex * np.sign(x)) / TAU, "side": np.sign(x),
        "belly": 0.75 * np.hypot(x, y - 1.15) + 0.9 * z,
        "bug": (g.grain > 0.90) & (y < -0.45),
        "q": 0.0, "spin": 0.0, "stream": 0.0, "flat": 0.0, "gear": 0.0, "kick": 0.0, "lamp": 0.07, "call": 0,
        "hoo": 0.0, "quiet": 0.0, "went": 0.0,
    }


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    g, h = v["at"], v["hero"]
    s = v["score"].follow(f, h)
    ear, x, y, z = s.ear, g.x, g.y, g.z
    beats = dt / s.span
    if f.discontinuity:
        v.update(q=0.0, flat=0.0, gear=0.0, kick=0.0, lamp=0.07, quiet=0.0, hoo=0.0)
    v["q"] += beats
    if s.drop:
        v["q"] = 0.0
    elif ear.beat:
        v["q"] += np.clip(round(v["q"]) - v["q"], -0.3, 0.3)
    q = v["q"]
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive * alive, s.storm * alive
    near = float(np.clip(1 - s.togo / 6, 0, 1))  # the last beats before it arrives
    hush = 1 - 0.9 * near
    v["quiet"] = v["quiet"] + beats if drive < 0.5 else 0.0
    v["kick"] = 1.0 if ear.beat else v["kick"] * np.exp(-beats / 0.45)
    v["gear"] = 1.0 if ear.snap and drive > 0.5 and v["gear"] < 0.35 else v["gear"] * np.exp(-beats / 0.8)
    v["hoo"] *= np.exp(-beats / 1.2)
    kick, gear = v["kick"], v["gear"]

    # --- the jet overhead -----------------------------------------------------------------
    turn = q % 16                                   # one goes over every four bars
    banked = s.drops % 2 == 0 and s.drops > 0 or s.scene % 2 == 1
    nose = np.clip(-1.2 + turn * 2.6, -1.3, 4) if storm > 0.3 else -1.3
    tail = -1.5 + max(0.0, turn - 14.2) * 2.4       # daylight for a beat before the next
    v["stream"] += beats * (0.55 + 0.45 * ear.rumble)
    if storm > 0.03:
        lean = 0.62 * np.sin(q * TAU / 16) if banked else 0.0
        under = y + lean * x * 1.5 - (0.16 - 0.26 * kick)  # it sinks with every kick
        body = np.clip(under * 14, 0, 1) * np.clip((nose - z) * 9, 0, 1) * np.clip((z - tail) * 9, 0, 1)
        seam = (v["belly"] * 1.5 - v["stream"]) % 1.0
        plate = np.where(seam < 0.46, 0.0, 0.45 + 0.55 * seam)
        lip = np.clip(1.6 - np.abs(under) / 0.06, 0, 1) * (z < nose) * (z > tail)
        rgb += c["slate"] * (body * plate * storm * (0.85 + 0.5 * kick))[:, None]
        rgb += c["wheel"] * (lip * storm * 0.8)[:, None]
        rgb += c["lamp"] * (np.clip(1 - np.abs(z - nose) / 0.22, 0, 1) * (under > -0.1) * storm)[:, None]

    # --- a working runway: lamps race out along the floor and up the posts --------------------
    run = drive * max(0.0, 1 - 1.3 * storm) * hush
    if run > 0.02:
        lane = (v["rise"] * 1.5 - q * 0.5) % 1.0
        block = np.clip((lane - 0.68) * 14, 0, 1) * np.clip((1 - lane) * 14, 0, 1)
        rgb += c["amber"] * (block * (0.45 + 0.55 * lane) * run * (0.55 + 0.45 * kick) * v["front"])[:, None]
        # a jet high above: its outline grows on each bar
        far = (q % 4) / 4
        ring = np.abs(np.hypot(x, y - 1.0) - 0.2 - 1.9 * far ** 1.6)
        rgb += c["slate"] * (np.clip(2 - ring / 0.08, 0, 1) * run * (1 - far) * (y > -0.5) * 1.1)[:, None]

    # --- turbines in the top corners, on the bass ------------------------------------------------
    v["spin"] += beats * (0.12 + 0.55 * ear.rumble)
    if drive > 0.05:
        blade = (v["fan_a"] * 5 + v["spin"]) % 1.0 < 0.5
        fan = blade * (z > -0.7) * np.clip((0.34 + 0.10 * kick - v["fan_r"]) * 14, 0, 1)
        rgb += c["fan"] * (fan * drive * hush * ear.rumble * (0.9 - 0.45 * storm))[:, None]

    # --- the wheels come down on the snare -----------------------------------------------------------
    if gear > 0.04 and drive > 0.05:
        hang = 0.25 - 0.95 * np.sqrt(gear)
        post = (np.abs(x) > 0.70) & (z > -0.7)
        for off in (0.0, 0.33):
            wheel = np.clip((0.13 - np.abs(y - hang - off)) * 20, 0, 1) * post
            rgb += c["wheel"] * (wheel * gear * drive * hush * 1.3)[:, None]
        smoke = np.clip(1.5 - np.abs(1 - np.abs(x) - 1.1 * (1 - gear)) / 0.13, 0, 1) * (y < -0.72) * v["front"]
        rgb += c["lamp"] * (smoke * gear * drive * hush * 0.6)[:, None]

    # --- the grass, blown flat when it goes over -------------------------------------------------------
    push = max(storm * (turn > 0.9), 0.75 * run * kick)
    v["flat"] += (push - v["flat"]) * (1 - np.exp(-beats / (0.15 if push > v["flat"] else 1.2)))
    stand = v["tall"] * (1 - 0.72 * v["flat"]) * (1 + 0.14 * np.sin(q * 0.8 + v["sway"]))
    blades = np.clip((stand - 1 - y) * 22, 0, 1) * v["tone"]
    gust = 0.35 + 0.65 * ((x * v["side"] * 1.5 + z - v["stream"] * 1.6) % 1.0) if storm > 0.2 else 1.0
    rgb += c["grass"] * (blades * gust * alive * (0.50 - 0.15 * run + 0.25 * storm) * (1 - 0.75 * near))[:, None]
    calm = (1 - drive) * alive
    if calm > 0.05:                                 # then crickets
        chirp = np.sin(q * (0.5 + 0.9 * g.lane) + 60 * g.grain) > 0.75
        rgb += c["lamp"] * (v["bug"] * chirp * calm * 0.7)[:, None]

    rgb *= (1 - 0.35 * h.shine * drive) * s.light

    # --- two landing lamps, and the shout ----------------------------------------------------------------
    if h.note:
        v["call"] += 1
        v["hoo"] = 1.0
    if s.togo < 40:
        goal = 0.06 + 0.92 / (1 + 0.22 * s.togo)
    elif drive < 0.5 or s.drops == 0:
        goal = 0.08 + 0.55 * (1 - np.exp(-q / 70))
    else:
        goal = 0.5
    if drive > 0.5 and h.shine > 0.2 and s.togo > 6:
        goal = 0.62 if v["call"] % 2 else 1.75      # woo: wide apart. hoo: down the posts
    v["lamp"] += (goal - v["lamp"]) * (1 - np.exp(-beats / 0.35))
    size = 0.09 + 0.05 * near + 0.05 * v["hoo"] + 0.03 * kick * drive
    gap = np.abs(v["path"] - v["lamp"])
    core = np.clip((size - gap) * 30, 0, 1)
    rgb += c["lamp"] * (core * 1.2 * v["front"] * alive * s.hero_light)[:, None]
