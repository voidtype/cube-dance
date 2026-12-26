"""A spirit level. The top front edge is a green glass vial with two black marks and one pale bubble.

While it's quiet that's nearly all there is: the bubble hunts for the middle, nudged by every note.
Then the drop knocks the wall crooked. The liquid turns out to fill the whole cube, its surface a
bright hard line that heaves on each kick and rocks with the bass, and the bubble bolts round all
four top edges and splits as it goes. On the snare pale graduations snap up both front posts. Every
eight bars the wall is hung worse: askew, the other way, on its side, upside down. Later drops
change the green spirit for amber.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Levels ft Taiki & Nulight", "artist": "My Nu Leng", "bpm": 132.01, "seconds": 299}
SWATCHES = {"spirit": "#5cff00", "deep": "#046a22", "amber": "#ff9a00", "rust": "#8a2c00", "bubble": "#f6ffe0"}
HANG = (0.6, -0.62, 1.57, -0.3, 3.14, 0.75)  # how crooked the wall is, in radians, scene by scene


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    n = np.abs(cube.xyz).max(axis=0)
    a, b = x / n[0], z / n[2]
    # Once round the top, 0-4, starting at the front left and going right
    lap = np.where(np.abs(b) >= np.abs(a), np.where(b > 0, (a + 1) / 2, 2 + (1 - a) / 2),
                   np.where(a > 0, 1 + (1 - b) / 2, 3 + (b + 1) / 2)).astype(np.float32)
    top, front = y > 0.95, z > 0.9
    return {"hero": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "top": top, "lap": lap,
            "front": front, "vial": top & front, "post": front & (np.abs(x) > 0.95) & (np.abs(y) < 1.0),
            "far": np.where(front, 1.0, 0.45).astype(np.float32), "tick": ((y + 1.3) * 3.2 % 1) < 0.42,
            "fast": 0.0, "slow": 0.0, "since": 999.0, "knocks": 0, "clock": 0.0, "wet": 0.0,
            "roll": 0.0, "rock": 0.0, "speed": 0.0, "side": 1.0, "heave": 0.0, "flow": 0.0,
            "at": 0.35, "push": 0.0, "run": 0.0, "split": 0.0, "snap": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    x, y = st["x"], st["y"]
    if f.discontinuity:
        st.update(fast=0.0, slow=0.0, since=999.0, clock=0.0, speed=0.0, rock=0.0)

    def ease(name, to, up, down=None):  # in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    # --- the knock: the weight comes back
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.audio.level * 0.3
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 0.12))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 5.0))
    st["clock"] += beats
    st["since"] = min(999.0, st["since"] + beats)
    swell = ear.beat and st["clock"] > 16 and st["fast"] > 1.22 * st["slow"] and st["slow"] > 0.01
    if (s.drop or swell) and st["since"] > 28:
        st["since"], st["flow"] = 0.0, 0.0
        st["knocks"] += 1
        st["speed"] += 5.0 * st["side"]
    alive = min(1.0, 4 * f.energy)
    # How much of the cube the spirit has got into
    ease("wet", 1.0 if s.drive > 0.55 or st["since"] < 6 else 0.0, 0.1 if st["since"] < 2 else 1.0, 1.5)
    wet = st["wet"]
    fresh = np.exp(-st["since"] / 10) if st["since"] < 900 else 0.0
    amber = st["knocks"] % 3 == 0 and st["knocks"] > 0
    light, dark = (c["amber"], c["rust"]) if amber else (c["spirit"], c["deep"])

    # --- the liquid: a surface on a spring, kicked from side to side
    if ear.beat:
        st["side"] = -st["side"]
        st["speed"] += 1.5 * st["side"] * wet
        st["heave"] = 1.0
    st["heave"] *= np.exp(-beats / 0.45)
    step = min(beats, 0.2)
    st["speed"] += (-9.0 * st["rock"] - 1.6 * st["speed"]) * step
    st["rock"] += st["speed"] * step
    hang = HANG[int(min(st["since"], st["clock"])) // 32 % len(HANG)] if st["since"] < 900 else 0.12
    ease("roll", hang * wet, 0.5)
    st["flow"] += beats * (0.5 + 1.0 * h.level)
    if wet > 0.02:
        tilt = st["roll"] + 0.6 * np.clip(st["rock"], -1, 1)
        over = y * np.cos(tilt) - x * np.sin(tilt) - (-0.75 + 0.62 * wet + 0.42 * st["heave"] + 0.2 * h.level)
        body = (over < 0) & (((over * 1.9 + st["flow"]) % 1) < 0.30 + 0.2 * fresh)
        rgb += body[:, None] * dark * (0.75 * wet * st["far"])[:, None]
        skin = np.abs(over) < 0.17 + 0.07 * fresh
        rgb[skin] = light * (wet * st["far"][skin])[:, None]
    # --- graduations snap up the front posts on the snare
    if ear.snap:
        st["snap"] = 1.0
    st["snap"] *= np.exp(-beats / 0.5)
    if st["snap"] * wet > 0.05:
        climb = -1.0 + 2.2 * (1 - st["snap"]) ** 0.5
        ticks = st["post"] & st["tick"] & (np.abs(y - climb) < 0.7)
        rgb[ticks] = c["bubble"] * (0.75 * st["snap"] ** 0.5 * wet)

    # --- the vial, always there on the top edge, with its two black marks
    vial = st["vial"]
    glass = vial & (np.abs(np.abs(x) - 0.42) > 0.06)
    rgb[vial] *= 0.25
    rgb += glass[:, None] * light * (0.42 - 0.2 * wet)
    rgb *= alive * s.light

    # --- the bubble. Quiet: it hunts for the middle. Loud: it bolts round the top and splits
    if h.note or ear.kick:
        st["push"] += 0.5 * st["side"] * (1 if h.note else 0.6)
        if not ear.beat:
            st["side"] = -st["side"]
    st["push"] *= np.exp(-beats / 1.2)
    ease("at", float(np.clip(st["push"], -0.8, 0.8)), 0.5)
    ease("split", 1.0 if wet > 0.5 else 0.0, 0.8, 0.8)
    if wet > 0.5:
        st["run"] = (st["run"] + beats * (0.25 + 0.5 * h.level + 0.6 * fresh)) % 4
    else:  # home to the front by the shortest way
        home = (st["run"] + 2) % 4 - 2
        st["run"] = (home * np.exp(-beats / 0.6)) % 4
    centre = 0.5 + (0.5 * st["at"] / 1.3 if wet <= 0.5 else 0.0) + st["run"]
    size = 0.095 + 0.03 * h.level + 0.05 * fresh
    for k in range(4 if st["split"] > 0.05 else 1):  # one on each edge, so the front always has one
        gap = np.abs((st["lap"] - centre - k * st["split"] + 2) % 4 - 2)
        rgb[(gap < size + 0.045) & st["top"]] = 0
        blob = (gap < size) & st["top"]
        rgb[blob] = c["bubble"] * (max(0.25, alive) * s.hero_light * (1.0 if k == 0 else 0.8 * st["split"]))
