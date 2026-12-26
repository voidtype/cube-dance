"""Two hands put together before the coffee's on.

A hand of warm rose lies at the foot of the crowd's left post, one of apricot at the foot of the right. Every sung
syllable lifts them a little, up the posts, then in along the top and bottom rails, leaving the posts dark behind
them, until only a thread of white gold is left between the fingertips. Then they let go and begin again. The backing
singers tap lilac fingertips along the top, always answering.

In the chorus the hands are flung wide, right round to the back of the cube, and clapped together at the front on the
snare: white gold in the middle, and up both posts, for just that moment. The second time they've changed sides, and
every clap crosses them over.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Say a Little Prayer", "artist": "Aretha Franklin", "bpm": 133.33, "seconds": 215}
SWATCHES = {"rose": "#ff3a66", "apricot": "#ff8a2a", "lilac": "#a877ff", "gold": "#ffe6a8"}


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    front, back = z > 0.93, z < -0.93
    rail = np.abs(y) > 0.93
    # How far a hand has to travel along a rail from the middle of the front: 1 the corner, 3 the back one, 4 the middle
    trip = np.where(front, np.abs(x) / 1.35, np.where(back, 4 - np.abs(x) / 1.35, 2 - z / 1.35))
    return {"hero": Hero("voice", 300, 1150), "score": Score(), "x": x, "y": y, "front": front, "rail": rail,
            "right": x > 0, "trip": np.where(rail, trip, 9.0).astype(np.float32),
            "post": front & (np.abs(x) > 0.93), "see": np.where(front, 1.0, np.where(back, 0.5, 0.8)).astype(np.float32),
            "sleeve": ~front & ~back & (y < -0.93), "roof": front & (y > 0.93), "line": np.where(front, x, z),
            "at": 0.0, "eased": 0.0, "shut": 0.0, "open": 0.0, "phase": 0.0, "claps": 0, "nth": 0, "tap": 0.0, "hand": 0,
            "fast": 0.0, "slow": 0.0, "push": 0.0}


def plate(d, half, soft=0.04):
    return np.clip(0.5 + (half - np.abs(d)) / soft, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(at=0.0, eased=0.0, shut=0.0, open=0.0, tap=0.0, fast=f.energy, slow=f.energy)

    def ease(name, to, up, down=None):  # in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    # Her choruses are simply louder than her verses, so listen for that as well as the deck's word
    ease("fast", f.energy, 3.0)
    ease("slow", f.energy, 50.0)
    louder = float(np.clip((st["fast"] / (st["slow"] + 0.02) - 1.06) / 0.14, 0, 1)) * (s.drive > 0.5) * (s.opened > 40)
    nearly = float(np.clip(1 - s.togo / 8, 0, 1))
    chorus = s.storm if s.drops and s.storm > 0.6 else 0.0
    if s.drop:
        st["open"], st["phase"], st["nth"], st["claps"], st["at"] = 1.0, 0.0, st["nth"] + 1, 0, 0.0
    ease("open", max(louder, chorus) * (nearly == 0), 1.0, 4.0)
    wide = st["open"]
    st["push"] = 1.0 if ear.beat else st["push"] * np.exp(-beats / 0.4)
    second = st["nth"] >= 2 and st["nth"] % 2 == 0
    x, y, right = st["x"], st["y"], st["right"]
    first = np.where((right ^ second)[:, None], c["apricot"], c["rose"])

    # --- the verse: up the posts, then in along the rails, a syllable at a time
    quiet = 1 - wide
    if st["shut"] > 0:  # amen, held for a bar and a half
        st["shut"] += beats
        if st["shut"] > 6:
            st["shut"], st["at"] = 0.0, 0.0
    else:
        st["at"] += 0.055 * h.note + beats * (0.012 + 0.022 * h.level)
        if st["at"] >= 2:
            st["at"], st["shut"] = 2.0, 1e-3
    goal = max(st["at"], 2.0 * min(1.0, 1.6 * nearly))
    st["eased"] += (goal - st["eased"]) * (1 - np.exp(-beats / 0.5))
    at = st["eased"]
    if quiet > 0.02:
        climb, reach = min(1.0, at / 0.95), float(np.clip(at - 0.95, 0, 1.05)) / 1.05
        middle = -0.90 + 1.8 * climb + 0.06 * st["push"] * s.drive
        palm = st["post"] * plate(y - middle, 0.45) * float(np.clip(1 - 6 * reach, 0, 1))
        tip = 1.35 - 1.27 * reach  # where the fingertips are
        out = np.abs(x) - tip
        grown = min(1.0, 6 * reach)
        arm = st["front"] * st["rail"] * plate(out - 0.42, 0.42) * grown
        lit = np.maximum(palm, arm) * (0.72 + 0.28 * max(h.level, st["push"] * s.drive))
        rgb += first * (lit * quiet * alive)[:, None]
        rgb += first * (st["sleeve"] * (0.24 * quiet * alive * (1 - 0.8 * nearly)))[:, None]
        # white gold in the last gap between the fingertips
        near = float(np.clip((reach - 0.55) / 0.45, 0, 1))
        thread = st["front"] * st["rail"] * (np.abs(x) < max(0.07, tip - 0.10)) * near**2
        rgb += c["gold"] * (thread * (0.5 + 0.5 * h.level) * quiet * alive)[:, None]

    # --- the backing singers: fingertips on the top edge, always answering
    if ear.snap:
        st["tap"], st["hand"] = 1.0, st["hand"] + 1
    st["tap"] *= np.exp(-beats / 0.55)
    if st["tap"] > 0.03 and quiet > 0.3:
        tips = plate((st["line"] / 0.72 + 0.31 * st["hand"]) % 1.0 - 0.5, 0.20) * st["roof"]
        level = tips * st["tap"] * quiet * (1 - nearly)
        rgb *= (1 - 0.9 * level)[:, None]
        rgb += c["lilac"] * (level * alive)[:, None]
    rgb *= s.light

    # --- the chorus: flung right round to the back, and clapped together at the front
    if wide > 0.02:
        st["phase"] += beats
        if ear.snap and st["phase"] > 1.4 or st["phase"] > 2.4:
            st["phase"], st["claps"] = 0.0, st["claps"] + 1
        t = st["phase"]
        away = 3.3 * float(np.sin(np.pi * min(t, 2.0) / 2)) ** 0.85
        crossed = second and st["claps"] % 2 == 1
        tint = np.where((right ^ second ^ crossed)[:, None], c["apricot"], c["rose"])
        hand = plate(st["trip"] - max(away, 0.55), 0.55, 0.05) * st["see"]
        streak = (st["trip"] < away - 0.5) * (st["trip"] > away - 1.7) * 0.28 * st["see"]
        rgb += tint * ((hand + streak) * wide * alive)[:, None]
        flash = float(np.exp(-t / 0.45))
        gold = np.maximum(st["front"] * st["rail"] * (np.abs(x) < 0.48), st["post"] * 0.75 * flash) * flash
        still = st["front"] * st["rail"] * (np.abs(x) < 0.10 + 0.08 * h.level) * 0.9  # her thread never goes out
        gold = np.maximum(gold, still) * wide * alive
        rgb *= (1 - 0.9 * np.minimum(gold, 1))[:, None]
        rgb += c["gold"] * (gold * s.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
