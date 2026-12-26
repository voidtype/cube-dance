"""An electrified gherkin. One fat bottle-green pickle fills the front of the cube, its skin cut by the top
and bottom rails, held between two steel forks: the front posts. It sweats brine and twitches with the bass.
One end starts to glow a sick sodium yellow, stutters and dies, then the other end tries. When the full beat
is on the big switch is thrown: the light runs back and forth inside the skin, end to end in fat blinks,
warts showing as black freckles, and blue spit jumps off the forks on the snare. Every eight bars the
current finds another way through: end to end, both ends to the middle, or a slow roll of the whole pickle.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "03 - Chpinklez", "artist": "", "bpm": 110, "seconds": 305}
SWATCHES = {"skin": "#0b5a1e", "brine": "#7dff4a", "sodium": "#ffb000", "core": "#fff0a0",
            "spit": "#2f8dff", "steel": "#8fa6bd"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    turn = np.arctan2(y, z) / (2 * np.pi)  # round the pickle's own long axis
    rng = cube.rng
    wart = np.zeros(cube.n, np.float32)
    for _ in range(46):  # warts: black freckles in the skin, about a hand wide
        k = cube.xyz[rng.integers(cube.n)]
        d = np.linalg.norm(cube.xyz - k, axis=1)
        wart = np.maximum(wart, np.clip(1.6 - d / 0.055, 0, 1))
    fork = at.post | (at.corner & (np.abs(x) > 0.80))
    tines = (np.sin(y * 9.0) > -0.75)
    return {"hero": Hero("bass"), "score": Score(fade=False), "x": x, "y": y, "z": z, "turn": turn.astype(np.float32),
            "flesh": 1 - 0.95 * wart, "fork": fork.astype(np.float32) * tines, "grain": at.grain, "lane": at.lane,
            "front": np.where(z > 0.6, 1.0, 0.45).astype(np.float32), "on": 0.0, "side": 1, "try": 9.0,
            "from": -1.0, "to": 1.0, "run": 1.0, "spit": [], "roll": 0.0, "sweat": 0.0, "twitch": 0.0,
            "count": 0, "part": 0, "tilt": 0.0}


def render(f, rgb):
    q, c, dt = f.state, f.colour, f.dt
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, x, y, z = s.ear, q["x"], q["y"], q["z"]
    beats = dt / s.span
    if f.discontinuity:
        q["spit"].clear()
        q.update(on=0.0, count=0, part=0, run=1.0, twitch=0.0)
    q["try"] += beats
    alive = min(1.0, 3 * f.energy)
    # The switch: thrown as soon as the full weight is there, off again when it goes
    want = 1.0 if s.drive > 0.6 and (q["count"] >= 24 or s.drops) else 0.0
    q["on"] += (want - q["on"]) * (1 - np.exp(-dt / (0.05 if want else 0.5)))
    on = q["on"]

    if ear.beat:
        q["count"] += 1
        if q["count"] % 32 == 0:
            q["part"] = (q["part"] + 1) % 3
        if on < 0.5 and q["count"] % 4 == 0:
            q["side"], q["try"] = -q["side"], 0.0
    if s.drop:
        q["part"] = (s.drops - 1) % 3
    if h.note or ear.kick:
        q["twitch"] = 1.0
    q["twitch"] *= np.exp(-beats / 0.35)
    if on > 0.5 and ear.beat:  # each beat the light bolts for the other end
        q["from"], q["to"], q["run"] = q["to"], -q["to"], 0.0
    q["run"] = min(1.0, q["run"] + beats * 1.9)
    q["roll"] += beats * (0.04 + 0.21 * on)
    q["sweat"] += beats * (0.12 + 0.10 * on)

    # --- the pickle's shape: fat in the middle, round at the ends, squirming when it's hit
    q["tilt"] += (0.10 * np.sin(q["roll"] * 4.0) + 0.16 * q["twitch"] * q["to"] - q["tilt"]) * (1 - np.exp(-dt / 0.05))
    v = y - q["tilt"] * x
    swell = 1.0 + 0.10 * q["twitch"] * (0.4 + 0.6 * on)
    egg = np.square(x / (1.02 * swell)) ** 2 + np.square(v / 1.32) ** 2
    body = np.clip((1.0 - egg) * 7, 0, 1) * (z > 0.6) * (np.abs(x) < 0.80) * alive
    # fat slanting ridges, black between them, that slide along as it rolls
    ridge = np.clip(3 * np.sin(9.0 * x + 2.2 * y + 2 * np.pi * q["roll"]) + 0.6 + 2.2 * on, 0, 1)
    skin = body * q["flesh"]
    rgb += c["skin"] * (skin * ridge * (0.55 + 0.45 * on + 0.45 * q["twitch"] + 0.25 * h.level))[:, None]

    # --- brine sweats out and runs down the posts and rails
    drip = (y * 0.6 + q["sweat"] + q["lane"]) % 1.0
    bead = np.clip(1 - drip * 11, 0, 1) * (q["lane"] < 0.6) * (z > 0.6)
    rgb += c["brine"] * (bead * alive * (0.85 - 0.35 * on))[:, None]

    # --- the forks: dull steel, jolted by the kick
    fork = q["fork"] * (z > 0.6)
    rgb += c["steel"] * (fork * alive * (0.10 + 0.70 * on * ear.thump))[:, None]

    # --- sodium light. Off: one end tries, stutters and dies
    if on < 0.95 and q["try"] < 3.5:
        t = q["try"]
        catch = 0.6 * np.clip(1.2 - 0.38 * t, 0, 1) * (0.35 + 0.65 * (np.sin(t * 7.0 + 2 * np.sin(t * 3.0)) > -0.2))
        reach = np.clip((x * q["side"] - 0.95 + 0.55 * min(1.0, t)) * 5, 0, 1) * (z > 0.6)
        rgb += c["sodium"] * (reach * q["flesh"] * catch * q["front"] * alive * (1 - on))[:, None]
    # On: a fat blink runs end to end
    if on > 0.02:
        ease = q["run"] * q["run"] * (3 - 2 * q["run"])
        place = q["from"] + (q["to"] - q["from"]) * ease
        wide = 0.40 + 0.18 * h.level
        if q["part"] == 0:
            gap = np.abs(x - 0.85 * place)
        elif q["part"] == 1:  # from both ends into the middle and out again
            gap = 1.5 * np.abs(np.abs(x) - 0.5 - 0.45 * place)
        else:  # the whole pickle rolls: a lit side going round
            gap = 2.0 * np.abs((q["turn"] - 0.25 * place + 0.22 * x + 0.5) % 1.0 - 0.5) * 2.0
        blink = np.clip((wide - gap) * 7, 0, 1) * q["flesh"] * q["front"]
        heart = np.clip((0.45 * wide - gap) * 7, 0, 1) * q["flesh"] * q["front"]
        power = on * alive * (0.62 + 0.38 * max(q["twitch"], h.level))
        rgb *= 1 - (0.85 * on * blink)[:, None]
        rgb += c["sodium"] * (blink * power)[:, None]
        rgb += c["core"] * (heart * power * 0.55)[:, None]

    # --- blue spit off the forks: jagged gobs that leap up and down both posts
    if ear.snap and alive > 0.3:
        q["spit"] = q["spit"][-3:] + [[0.0, float(f.cube.rng.uniform(-0.5, 0.5)), 1.0 if on > 0.5 else 0.45]]
    arc = np.zeros(len(x), np.float32)
    for one in q["spit"]:
        one[0] += beats
        age, start, power = one
        out = np.abs(y - start)
        jag = np.sin(37 * y + 11 * start + 9 * np.floor(age * 6)) > -0.35
        arc += (np.abs(out - 1.7 * age) < 0.10 + 0.25 * np.exp(-age / 0.15)) * jag * power * np.exp(-age / 0.45)
    q["spit"] = [b for b in q["spit"] if b[0] < 1.4]
    arc = np.clip(arc, 0, 1) * fork
    rgb *= 1 - 0.9 * arc[:, None]
    rgb += c["spit"] * (1.25 * arc)[:, None] + (0.35 * arc**3)[:, None]
    rgb *= s.light
