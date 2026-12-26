"""A steam engine's governor running away. Two heavy brass balls hang on arms from the top of the frame and swing
round it: the harder the song drives, the faster they go and the higher they ride. Below them the white steam line
along the front is choked shorter as they climb, and every kick blows steam up the posts. In a build the red linkage pin
rattles loose. On the drop the balls lift flat out, the wheel they draw tips out of true, and every snare
scrapes a shower of orange sparks off all four posts. The growling bass is the heat and thickness of the wheel.
Each drop has more balls, and the last ones throw a second wheel turning the other way."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Lose Control (Original Mix)", "artist": "Current Value, Rene Lavice", "bpm": 174.0, "seconds": 273}
SWATCHES = {"brass": "#ff9418", "iron": "#8a3000", "steam": "#dcecff", "spark": "#ff4a00", "pin": "#ff0814"}


def setup(cube):
    at = Place(cube)
    at.x, at.y, at.z, at.around, at.grain = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z, at.around, at.grain))
    square = np.maximum(np.abs(at.x), np.abs(at.z))
    return {"hero": Hero("bass"), "score": Score(), "at": at,
            "wall": square > 0.8, "front": at.z > 0.75,
            "line": (at.z > 0.75) & (at.y < -0.75), "back_line": (at.z < -0.75) & (at.y < -0.75),
            "near": np.minimum(np.abs(at.x), np.abs(at.z)) > 0.42, "wide": np.abs(at.x), "at_front": np.where(at.z > 0.75, 0.95, 0.35).astype(np.float32),
            "phase": 0.0, "spin": 0.25, "ride": -0.9, "steam": 0.0, "jet": 9.0, "sparks": 9.0, "from": 0.0,
            "tilt": 0.0, "lean": 0.0, "slam": 0.0, "seed": 0.0, "heat": 0.0, "pin": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = 0.0 if f.freeze else dt / s.span
    way = -1 if f.reverse else 1
    ink = {k: np.zeros(g.n, np.float32) for k in c}         # light per colour, mixed once at the end
    wide = st["wide"]
    alive = min(1.0, 3 * float(f.energy))
    if f.discontinuity:
        st.update(jet=9.0, sparks=9.0, slam=0.0, tilt=0.0)
    ease = lambda k, to, t: st.__setitem__(k, st[k] + (to - st[k]) * (1 - np.exp(-beats / t)))

    full = max(s.storm, 0.8 * s.drive)                     # full power counts wherever it comes
    build = max(ear.lift * (1 - 0.5 * s.storm), float(np.clip(1 - s.togo / 32, 0, 1)) if s.togo < 90 else 0.0) * (1 - s.storm)
    if s.drop:
        st["slam"], st["jet"], st["sparks"], st["ride"], st["from"] = 1.0, 0.0, 0.0, 0.9, 0.9
    st["slam"] *= np.exp(-beats / 1.2)
    scene = s.scene % 4 if s.storm > 0.5 else 0

    # --- how fast it runs, and how high the balls ride for it
    ease("spin", 0.14 + 0.20 * full + 0.10 * build + 0.05 * s.storm, 2.0)
    ease("ride", -0.9 + 1.0 * full + 0.55 * build + 0.12 * s.storm * full + 0.12 * np.sin(TAU * ear.beats / 16), 3.0)
    ease("lean", (0.8 if scene in (1, 3) else 0.5) * s.storm * (0 if s.since < 2 else 1) + 0.22 * full * (1 - s.storm), 2.0)
    ease("heat", h.level, 0.12)
    st["phase"] = (st["phase"] + way * beats * st["spin"]) % 1.0
    st["tilt"] = (st["tilt"] + way * beats / 16) % 1.0
    turn, ride = st["phase"], min(0.9, st["ride"])

    # --- the wheel the balls draw: a sheet that tips out of true, cut by the frame
    heat = float(st["heat"])
    wheels = 2 if s.storm > 0.5 and (scene >= 2 or s.drops >= 3) else 1
    balls = 4 if s.storm > 0.5 and s.drops >= 2 and wheels == 1 else 2
    for w in range(wheels):
        sign = 1 - 2 * w
        a = TAU * (st["tilt"] * sign + 0.25 * w)
        level = (ride if wheels == 1 else 0.1) + sign * st["lean"] * (g.x * np.cos(a) + g.z * np.sin(a))
        level = np.clip(level, -0.95, 0.95)
        off = g.y - level
        thick = 0.05 + (0.12 + 0.10 * s.storm) * heat
        disc = np.clip(1.5 - np.abs(off) / thick, 0, 1) * st["wall"]
        # balls: bright heads, a long hot tail behind each
        here = turn if w == 0 else 0.37 - turn
        behind = ((here - g.around) * sign * way * balls) % 1.0         # 0 at a ball, 1 just ahead of the next
        ahead = np.minimum(behind, 1 - behind) / balls
        tail = np.exp(-behind / (0.18 + 0.22 * full))
        ink["iron"] += disc * ((0.3 + 0.7 * heat) * full * alive)
        ink["brass"] += disc * tail * ((0.3 + 0.4 * full) * alive)
        size = 0.36 + 0.10 * full + 0.10 * heat
        ball = np.clip((size - np.sqrt(np.square(ahead * 6.8) + np.square(off))) * 9, 0, 1) * st["wall"]
        ink["brass"] += ball * (0.9 * alive)
        ink["steam"] += np.clip(ball * 2 - 1.2, 0, 1) * (0.22 * alive)
        # the arm each one hangs on, up to the spindle's collar on the top square
        arm = np.clip((0.030 + 0.012 * full - ahead) * 90, 0, 1) * (off > 0) * st["wall"]
        ink["brass"] += arm * (0.5 * alive * (1 - 0.6 * s.storm))

    # --- the steam line: wide open at rest, choked as the balls climb. Kicks burst it.
    if ear.kick and s.drive > 0.3 or ear.beat and s.drive > 0.7 and st["jet"] > 0.8:
        st["jet"] = 0.0
    st["jet"] += beats
    puff = np.exp(-st["jet"] / 0.45)
    width = np.clip(0.55 - 0.42 * (ride + 0.9) / 1.8 + 0.9 * puff * full, 0.10, 1.2)
    line = np.clip((width - wide) * 14, 0, 1)
    pulse = 0.55 + 0.45 * np.sin(TAU * (wide * 2 - st["phase"] * 4))
    ink["steam"] += line * (st["line"] + 0.4 * st["back_line"]) * (alive * (0.35 + 0.6 * puff) + 0.35 * alive * pulse)
    if full > 0.15 and puff > 0.03:                         # and it shoots up the posts
        top = -1 + 1.5 * (1 - np.exp(-st["jet"] / 0.16))
        plume = np.clip((top - g.y) * 7, 0, 1) * np.clip((g.y + 1.05 - 1.1 * st["jet"]) * 4, 0, 1) * g.post
        ink["steam"] += plume * st["at_front"] * (puff * full)

    # --- sparks: a snare drags the wheel against all four posts and they rain off it
    if ear.snap and full > 0.35 and st["sparks"] > 0.4:
        st["sparks"], st["from"], st["seed"] = 0.0, ride, (st["seed"] + 0.381) % 1.0
    st["sparks"] += beats
    age = st["sparks"]
    if age < 2.2:
        near = st["near"]
        grain = (g.grain + st["seed"]) % 1.0
        fall = st["from"] + 0.15 - (0.35 + 2.2 * grain) * age
        shower = np.clip(1.4 - np.abs(g.y - fall) / (0.16 + 0.22 * age), 0, 1) * near * (grain < 0.75)
        hot = np.exp(-age / 0.7) * full
        ink["spark"] += shower * (1.3 * hot)
        scrape = np.clip(1.5 - np.abs(g.y - st["from"]) / 0.15, 0, 1) * near * np.exp(-age / 0.25)
        ink["spark"] += scrape * (1.2 * full)
        ink["steam"] += scrape * (0.2 * full)

    # --- the linkage pin: a red block at the top of the front, rattling before it shears
    ease("pin", build, 1.0)
    if st["pin"] > 0.03:
        shake = 0.30 * st["pin"] * np.sin(TAU * ear.beats * 0.5 + 9 * st["phase"])
        size = 0.10 + 0.28 * st["pin"]
        pin = np.clip((size - np.abs(g.x - shake)) * 14, 0, 1) * (g.y > 0.75) * st["front"]
        for k in ink:
            ink[k] *= 1 - 0.85 * pin
        ink["pin"] += pin * (0.4 + 0.8 * st["pin"])
    if s.since < 3:                                         # sheared: its two halves fly down the front posts
        y = 0.95 - 0.75 * s.since
        bits = np.clip((0.22 - np.abs(g.y - y)) * 10, 0, 1) * (wide > 0.75) * st["front"]
        ink["pin"] += bits * 1.3
    if st["slam"] > 0.02:                                   # the wheel hits the stops: the top square rings
        ink["brass"] += (g.y > 0.72) * (st["slam"] * 0.8)
    rgb += np.stack([np.minimum(v, 1.15) for v in ink.values()], 1) @ np.stack([c[k] for k in ink]).astype(np.float32)
    rgb *= max(s.light, 0.55 * s.hero_light)
