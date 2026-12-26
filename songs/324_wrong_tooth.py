"""The inside of a clock, seen from the front. A brass wheel of twelve slanted teeth, one of them a ruby, is let go
exactly one tooth a beat by a steel hook that rocks from one top corner to the other. At the drop the hook trips:
the spring runs away, the wheel whirls backwards and the hours pour off it down the sides. Then it catches, but on
the wrong tooth, and limps: two forward, one back, against a second wheel behind it that is going the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Time Tripping", "artist": "DJ Hazard", "bpm": 175, "seconds": 317}
SWATCHES = {"brass": "#ff9a1c", "copper": "#c23a08", "ruby": "#ff0828", "steel": "#8fc4ff"}
TEETH = 12


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    # How deep each light sits in the frame: 0 on the outer edge of the square, 1 on the inner one
    deep = np.clip((1.3 - np.maximum(np.abs(x), np.abs(y))) / 0.30, 0, 1).astype(np.float32)
    front, back = z > 0.98, z < -0.98
    # Clockwise from the top, as the crowd sees it
    hour = (np.arctan2(x, y) / TAU * TEETH).astype(np.float32)
    arm = (y > 0.15) & (np.abs(x) > 0.55) & front  # a top corner, half its post and a bit of the rail
    return {"hero": Hero("bass", 45, 300), "score": Score(), "at": at, "deep": deep, "front": front, "back": back,
            "side": ~front & ~back, "hour": hour, "z": (1 - at.z) / 2, "left": arm & (x < 0), "right": arm & (x > 0),
            "claw": (0.35 + 0.65 * np.clip(1.3 - np.hypot(np.abs(x) - 1.15, y - 1.15), 0, 1)).astype(np.float32),
            "wheel": 0.0, "goal": 0.0, "tick": 0, "rest": 0.0, "away": 9.0, "pull": 0.0, "hours": [],
            "pour": 0.0, "strike": 0.0, "seen": 0, "press": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(away=9.0, hours=[], tick=0, seen=0)
        st["goal"] = st["wheel"] = float(round(st["wheel"]))
    alive = min(1.0, 3 * f.energy)
    run = s.drops > 0 and s.drive > 0.5
    scene = (s.scene + 2 * (s.drops - 1)) % 4 if run else 0

    # --- the tick. A clock doesn't stop for a breakdown, so it counts on through a gap in the drums
    st["rest"] += beats
    tick = alive > 0.15 and (ear.beat and st["rest"] > 0.5 or st["rest"] > 1.12)
    if s.drop or run and s.scene != st["seen"]:
        st["away"] = 0.0  # the hook trips
        st["hours"] = []
        tick = True
    st["seen"] = s.scene
    st["away"] += beats
    loose = run and st["away"] < 4.0
    if tick:
        st["rest"] = 0.0
        st["tick"] += 1
        st["strike"] = 1.0
        if run:  # caught on the wrong tooth: two on, one back
            st["goal"] += (2, 2, -1, 2)[st["tick"] % 4]
        else:
            st["goal"] += 1
    if ear.snap and run and not loose:
        st["goal"] += 0.5  # and the snare jolts it half a tooth
    st["strike"] *= np.exp(-beats / 0.45)
    st["press"] = 1.0 if ear.kick else st["press"] * np.exp(-beats / 0.45)
    if loose:
        speed = 11.0 * (1 - st["away"] / 4.0) ** 0.7
        st["wheel"] -= speed * beats
        st["goal"] = float(np.floor(st["wheel"])) + 0.35  # never quite true again
        st["pull"] = 0.0
    else:  # a spring with a hard stop: over the tooth and back against the hook
        st["pull"] += ((st["goal"] - st["wheel"]) * 90 - st["pull"] * 11) * min(beats, 0.05)
        st["wheel"] += st["pull"] * min(beats, 0.05)
    wheel = st["wheel"]

    # --- the wheel on the front: slanted teeth, steep on the side the hook pushes against
    place = (st["hour"] - wheel).astype(np.float32)
    tooth = place % 1.0
    which = np.floor(place).astype(np.int32) % TEETH
    bite = 0.44 + 0.38 * h.level * s.drive
    shape = (tooth > 0.10) & (tooth < 0.10 + bite * (0.40 + 0.60 * st["deep"]))
    edge = (tooth > 0.10) & (tooth < 0.24)
    ruby = shape & (which == 0)
    if run:
        shown = 1.0
        if scene == 1:  # only every other tooth is left, and they burn
            shown = (which % 2 == 0) * 1.25
        elif scene == 3:
            shown = np.where(which < 6, 1.15, 0.10)  # half a wheel, so you see it swing
        level = 0.42 + 0.30 * h.level + 0.45 * st["press"]
    else:  # wound up a tooth at a time, one more every two bars
        wound = 2 + min(10, st["tick"] // 8) if not s.drops else 5
        wound = max(2, min(wound, int(s.togo))) if s.togo < 13 else wound
        shown = (which < wound) * (1 - 0.6 * which / TEETH)
        level = 0.22 + 0.55 * st["strike"]
    brass = (shape * 0.75 + edge * 0.5) * shown * level * st["front"]
    red = ruby * st["front"] * (0.8 + 0.4 * st["strike"])

    # --- the wheel behind it goes the other way, and the sides are the rack between them
    copper = np.zeros(g.n, np.float32)
    if s.drive > 0.4:
        other = (st["hour"] + wheel * 0.5) % 1.0
        copper += st["back"] * (other < 0.34) * (0.28 + 0.45 * st["press"]) * s.drive
        rack = (st["z"] * 5 + wheel * (1 if scene != 2 else -1)) % 1.0
        copper += st["side"] * (rack < 0.32) * (0.25 + 0.75 * h.level) * s.drive * (1.0 if run else 0.45)

    # --- the hours pour off: ruby blocks sliding down the front posts and away along the sides
    if loose or run and scene == 2:
        st["pour"] += beats * (4 if loose else 2)
        if st["pour"] >= 1:
            st["pour"] %= 1.0
            st["hours"] = st["hours"][-4:] + [[0.0, len(st["hours"]) % 2 == 0]]
    for one in st["hours"]:
        one[0] += beats
        fallen = one[0] * 0.8
        if fallen < 2.2:
            half = g.x < 0 if one[1] ^ (st["tick"] % 2 == 0) else g.x > 0
            post = g.post & st["front"] & (np.abs(1.05 - fallen - g.up) < 0.09)
            slide = st["side"] & (g.up < 0.5) & (np.abs(fallen - 1.05 - st["z"]) < 0.09)
            red = np.maximum(red, (post | slide) * half * 1.1)

    # --- the hook: steel, rocking from one top corner to the other
    hold = 0.45 + 0.75 * st["strike"]
    arm = st["left"] if st["tick"] % 2 else st["right"]
    steel = arm * st["claw"] * hold * (0.0 if loose else 1.0)
    if run and ear.crack > 0.05:  # the snare is the hook slamming down, a spark in the bottom corners
        steel = steel + ear.crack * 0.9 * (g.corner & (g.up < 0.2) & st["front"])
    if loose:  # tripped: both arms thrown up, letting go
        steel = steel + (g.up > 0.90) * st["front"] * (1 - st["away"] / 4) * (0.4 + 0.6 * st["press"])
    keep = 1 - 0.85 * np.clip(steel, 0, 1)
    brass = brass * keep * (1 - np.clip(red, 0, 1)) * s.light
    red = red * keep * s.hero_light
    steel = steel * s.hero_light
    paint = np.stack((brass, copper * s.light, red, steel), 1).astype(np.float32)
    rgb += (paint @ np.stack((c["brass"], c["copper"], c["ruby"], c["steel"]))) * alive
