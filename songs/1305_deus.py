"""The god from the stage machine. An ivory throne (a seat across both front posts, a high back on the
top rail, two legs on the floor rail) is let down from the roof on ropes, one jerk to a beat, while
pulleys tick round in the top corners. Rays of tarnished gold and verdigris open behind it.

When the weight arrives a rope snaps: its line vanishes, the loose end whips about up in the corner,
and the throne lurches over and swings there, crooked, for the rest of the song. Kicks shove it,
half-time snares throw a ring of ivory out along the rays, and every bass note widens the glory.
Every eight bars the machine fails in another way: crooked, nearly on its side from the other rope,
tumbling a quarter turn a snare, then two thrones crossed like a pair of scissors."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Deus", "artist": "Ivy Lab", "bpm": 176, "seconds": 180}
SWATCHES = {"ivory": "#ffeccb", "gold": "#e08a0c", "tarnish": "#1f8a5c", "rope": "#a8743a"}
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    top = [cube.corner[i] for i in (3, 7, 2, 6)]
    # The angle round the middle of each top corner, for the pulleys
    turn = [np.arctan2(y[i] - 1.18, np.where(z[i] > 0, 1, -1) * (x[i] - np.sign(x[i]) * 1.18)) / TAU for i in top]
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "depth": np.where(z > 0.95, 1.0, np.where(z > -0.95, 0.34, 0.0)).astype(np.float32), "front": z > 0.95,
            "rope": (np.abs(y) < 1.0) & (np.abs(x) > 1.2) & (np.abs(z) > 1.2),
            "end": (np.abs(x) > 0.9) & (y > 0.2), "top": top, "turn": turn,
            "h": 1.15, "hv": 0.0, "low": 1.15, "roll": 0.0, "rv": 0.0, "goal": 0.0, "flat": 0.0,
            "snapped": False, "side": 1, "since": 0.0, "steady": 0.0, "spin": 0.0, "spin_to": 0.0, "tick": 0.0,
            "tick_to": 0.0, "rings": [], "open": 0.0, "clap": 0.0, "jolt": 0.0, "whip": 0.0, "was": -1, "last": 99.0,
            "now": 0.0, "usual": 0.0, "heard": 0.0}


def throne(x, y, h, roll, fat):
    """The part of the frame a flat cut-out throne covers, 0 or 1. Seat, back and two legs."""
    a, b = np.cos(roll), np.sin(roll)
    u, v = a * x + b * (y - h), a * (y - h) - b * x
    seat = np.abs(v) < 0.17 + fat
    back = (np.abs(u) < 0.32) & (v > 0)
    legs = (np.abs(np.abs(u) - 0.62) < 0.10 + 0.5 * fat) & (v < 0)
    return seat | back | legs


def render(f, rgb):
    st, c = f.state, f.colour
    hero = st["hero"]
    s = st["score"].follow(f, hero)
    ear = s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st.update(h=1.15, hv=0.0, low=1.15, roll=0.0, rv=0.0, goal=0.0, snapped=False, since=0.0, steady=0.0, was=-1, open=0.0, last=99.0, now=0.0, usual=0.0, heard=0.0)
    alive = min(1.0, 3 * f.energy)
    drive = s.drive

    # --- does the rope hold? ----------------------------------------------------------
    st["last"] += beats
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else f.energy * 0.3
    st["now"] += (loud - st["now"]) * (1 - np.exp(-beats / 1.2))
    st["usual"] += (loud - st["usual"]) * (1 - np.exp(-beats / 20))
    st["heard"] += beats
    # The beat is so sparse that it can pass for a breakdown, so plain loudness counts as well
    drive = max(drive if st["now"] > 0.12 else 0.5 * drive, float(np.clip((st["now"] - 0.15) / 0.15, 0, 1)))
    st["steady"] = max(0.0, st["steady"] + (beats if drive > 0.5 else -beats))
    usual = st["usual"] / (1 - np.exp(-st["heard"] / 20) + 1e-6)  # a fair average from the first bar on
    jump = st["heard"] > 12 and st["now"] > 1.7 * usual and st["now"] > 0.2
    long = st["steady"] > 16
    heavy = ear.drop or s.drop and s.drops > 1 or (jump or long) and (ear.beat or ear.kick)
    snap_now = heavy and (not st["snapped"] or st["last"] > 60 and (ear.drop or s.drop))
    if s.drop:
        st["clap"], st["open"] = 1.0, 1.0
        st["rings"] = [[0.0, 1.0]]
        st["rv"] += 0.35
    if snap_now:
        st.update(snapped=True, since=0.0, last=0.0, was=-1, clap=1.0, whip=1.0)
        st["rings"] = [[0.0, 1.4]]
    if s.calm > 24 and st["snapped"]:  # the stage hands wind it back up
        st.update(snapped=False, low=0.9, goal=0.0)
    st["since"] += beats
    scene = int(st["since"] // 32) % 4 if st["snapped"] else -1
    if scene != st["was"]:
        st["was"] = scene
        st["side"] = -st["side"] if scene >= 0 else 1
        side = st["side"]
        if scene == 0:
            st["goal"], st["low"] = 0.42 * side, 0.05
        elif scene == 1:
            st["goal"], st["low"] = 1.15 * side, 0.25
        elif scene == 2:
            st["goal"], st["low"] = round(st["roll"] / (np.pi / 2)) * np.pi / 2 + 0.3, 0.0
        elif scene == 3:
            st["goal"], st["low"] = 0.5, 0.0
            st["roll"] = (st["roll"] + np.pi) % TAU - np.pi
        else:
            st["roll"] = (st["roll"] + np.pi) % TAU - np.pi

    # --- the machine ------------------------------------------------------------------
    if ear.beat:
        st["tick_to"] += 0.125
        if scene < 0:
            st["low"] = max(0.12, st["low"] - 0.055)
            st["hv"] -= 0.12
            st["rv"] += 0.05 * (-1) ** ear.beats
    if ear.kick:
        st["jolt"] = 1.0
        if scene >= 0:
            st["rv"] += (0.75 if st["rv"] >= 0 else -0.75) * drive
            st["hv"] -= 0.35 * drive
    if ear.snap:
        st["clap"] = 1.0
        st["rings"] = st["rings"][-2:] + [[0.0, 1.0]]
        if scene == 2:
            st["goal"] += np.pi / 2 * st["side"]
        elif scene >= 0:
            st["rv"] -= 0.9 * np.sign(st["roll"] - st["goal"] + 1e-6) * drive
    if hero.note:
        st["spin_to"] += 0.25 * (1 if scene % 2 == 0 else -1)
    st["jolt"] *= np.exp(-beats / 0.45)
    st["clap"] *= np.exp(-beats / 0.8)
    st["whip"] *= np.exp(-beats / 14)
    step = min(beats, 0.25)
    stiff, drag = (7.0, 2.6) if scene == 2 else (2.4, 0.42)
    st["rv"] += (stiff * (st["goal"] - st["roll"]) - drag * st["rv"]) * step
    st["rv"] = float(np.clip(st["rv"], -4, 4))
    st["roll"] += st["rv"] * step
    st["hv"] += (9 * (st["low"] - st["h"]) - 2.4 * st["hv"]) * step
    st["h"] = float(np.clip(st["h"] + st["hv"] * step, -0.7, 1.25))
    glide = 1 - np.exp(-beats / 0.18)
    st["spin"] += (st["spin_to"] - st["spin"]) * glide
    st["tick"] += (st["tick_to"] - st["tick"]) * (1 - np.exp(-beats / 0.08))
    opened = 0.95 if scene >= 0 else 0.8 if s.drops else min(0.25, s.opened / 200)
    st["open"] += (opened - st["open"]) * (1 - np.exp(-beats / 3))

    x, y, h, roll = st["x"], st["y"], st["h"], st["roll"]
    # --- the glory behind it ------------------------------------------------------------
    dx, dy = x, y - 0.6 * h
    count = (8, 4, 8, 12)[max(scene, 0)]
    ray = np.arctan2(dy, dx) / TAU * count + st["spin"]
    ident = np.floor(ray).astype(int)
    off = np.abs(ray - ident - 0.5)
    wide = (0.10 + 0.10 * hero.level + 0.04 * st["clap"]) * (0.4 + 0.6 * st["open"]) * (1.2 if scene == 1 else 1.0)
    lit = np.clip((wide - off) * 40, 0, 1) * st["depth"] * st["open"]
    old = (ident % count) % 2 == 1  # every other ray has gone green
    power = 0.6 + 0.4 * hero.level * drive + 0.2 * st["jolt"] * drive
    rgb += c["gold"][None] * (lit * ~old * power)[:, None]
    rgb += c["tarnish"][None] * (lit * old * power)[:, None]
    # A snare runs out along the rays from the throne
    away = np.hypot(dx, dy)
    for ring in st["rings"]:
        ring[0] += beats
        edge = np.clip((0.26 * ring[1] - np.abs(away - 0.75 - 1.25 * ring[0])) * 14, 0, 1)
        fan = np.clip((0.27 - off) * 40, 0, 1)
        rgb += c["gold"][None] * (edge * fan * st["depth"] * np.exp(-ring[0] / 1.2) * (0.4 + 0.6 * drive))[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 2.2]

    # --- ropes and pulleys ---------------------------------------------------------------
    broken = 0 if scene < 0 else st["side"]
    twist = (y * 4 + 3 * h) % 1 < 0.62
    line = h + np.where(np.abs(np.cos(roll)) > 0.4, np.tan(np.clip(roll, -1.1, 1.1)), 0) * x
    rope = st["rope"] * twist * (y > line) * ((x * broken <= 0) if broken else True)
    rgb += c["rope"][None] * (rope * np.where(st["front"], 0.9, 0.3))[:, None]
    if broken and st["whip"] > 0.03 or broken and scene in (0, 1):
        flick = 0.75 + 0.35 * np.sin(st["since"] * 2.6) + 0.35 * st["jolt"]
        loose = st["end"] & (x * broken > 0) & st["front"] & (np.abs(y - flick) < 0.09)
        rgb += c["ivory"][None] * (loose * (0.6 + 0.4 * st["whip"]))[:, None]
    for i, (idx, turn) in enumerate(zip(st["top"], st["turn"])):
        way = 1 if i % 2 else -1
        spoke = (turn * 2 + way * st["tick"]) % 1.0 < 0.34
        rgb[idx] = rgb[idx] * 0.25 + c["gold"][None] * (spoke * (0.9 if i < 2 else 0.35) * (0.55 + 0.45 * max(st["jolt"], st["clap"])))[:, None]
    rgb *= alive * s.light

    # --- the throne ----------------------------------------------------------------------
    fat = 0.05 * st["jolt"] * drive
    seat = throne(x, y, h, roll, fat)
    if scene == 3:
        seat = seat | throne(x, y, h, -roll, fat)
    near = seat & st["front"]
    rgb *= np.where(seat, 0.12, 1.0)[:, None]
    glow = (0.72 + 0.28 * max(st["jolt"], st["clap"])) * (0.6 + 0.4 * drive) * (1.0 if s.drops or st["snapped"] else 0.7)
    rgb += c["ivory"][None] * ((near + 0.1 * (seat & ~st["front"])) * glow * alive * s.hero_light)[:, None]
