"""A splinter. One front post is a finger, warm skin pink, with a black sliver lying slantwise under the surface.

Every bass note pushes it a finger's width deeper and the flesh round it goes scarlet. The harder the tune plays the
further the soreness spreads: along the bars of the front, then right round the frame, and each kick throbs outward
from the wound as a hot band. On the snares steel tips slide in along the bars and pinch. Just before a drop it all
draws back into the one sore post. The drop has a grip: a bone-white needle as long as the cube is tall is hauled up
out of the post, a jerk for each bass note, leaving clean pink skin behind. Then it's the other post's turn, and
later both at once, one up and one down.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Splinter In Your Mind [Break remix]", "artist": "Skeptical / Villem", "bpm": 173.0, "seconds": 317}
SWATCHES = {"skin": "#ffa08e", "scarlet": "#ff1206", "steel": "#bfe0ff", "bone": "#fff2dc"}
KNOBS = {"sore": Knob(1.0, 0.5, 1.4), "steel": Knob(1.0, 0, 1.3)}
MID, TALL = 1.17, 1.35  # the middle of a truss and the top of the cube, in metres


def setup(cube):
    x, y, z = cube.xyz.T
    front = z > 0.95
    side = np.where(x > 0, 1.0, -1.0)
    xl, zl = np.abs(x) - MID, z - MID
    finger = front & (np.abs(x) > 0.95)  # both front posts, corners and all
    return {"hero": Hero("bass", 40, 220), "score": Score(), "front": front, "x": x, "y": y, "z": z, "side": side,
            "finger": finger, "slant": (y + 1.2 * xl * side + 0.7 * zl).astype(np.float32),
            "core": finger & (np.abs(xl + zl) < 0.23) & (xl * zl <= 0) | finger & (xl > 0.13) & (zl > 0.09),
            "bar": front & (np.abs(x) < 0.98) & (np.abs(y) > 0.95),
            "loud": 0.0, "full": 0.4, "power": 0.0, "wound": 1.0, "at": 1.17, "deep": 0.95, "push": 0.95,
            "haul": 0.0, "pull": 0.0, "waves": [], "steel": 0.0, "snare": 9.0, "heat": 0.0, "spread": 0.5,
            "hauling": False, "scene": -1}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(waves=[], heat=0.0, steel=0.0, snare=9.0, hauling=False)
    snappy = 1 - np.exp(-dt / 0.05)

    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.3 * f.energy
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / 0.35))
    st["full"] = max(0.4, st["loud"], st["full"] * np.exp(-dt / 300))
    want = np.clip((st["loud"] / st["full"] - 0.35) / 0.4, 0, 1)
    st["power"] += (want - st["power"]) * (1 - np.exp(-dt / (0.15 if want > st["power"] else 0.8)))
    power, alive = st["power"], min(1.0, 3 * f.energy)

    # --- the splinter: in, a push at a time, or out, a jerk at a time ---
    if s.drop:
        st.update(hauling=True, haul=0.0, pull=0.0, scene=0, waves=[0.0], heat=1.0)
    elif st["hauling"] and s.storm < 0.4 and (power < 0.5 or s.since > 64) or not st["hauling"] and s.storm > 0.7:
        st.update(hauling=s.storm > 0.7, haul=0.0, pull=0.0, deep=0.95, push=0.95)
    if h.note:
        st["heat"] = 1.0
        st["pull"] += 0.10
        st["push"] -= 0.09
    st["heat"] *= np.exp(-beats / 0.8)
    st["pull"] += 0.05 * beats * power
    st["haul"] += (st["pull"] - st["haul"]) * snappy
    st["deep"] += (st["push"] - st["deep"]) * snappy
    if st["hauling"] and st["haul"] > 2 * TALL + 0.3:
        st.update(haul=0.0, pull=0.0, scene=st["scene"] + 1, wound=-st["wound"])
    if not st["hauling"] and st["push"] < -1.0:  # it's right in. Now the other finger.
        st.update(push=0.95, deep=0.95, wound=-st["wound"])
    st["at"] += (MID * st["wound"] - st["at"]) * (1 - np.exp(-beats / 0.5))
    both = st["hauling"] and st["scene"] % 3 == 2
    mine = st["side"] == st["wound"]
    finger = st["finger"]

    # --- the flesh, sore as far as the music is loud ---
    hold = np.clip((s.togo - 1) / 8, 0, 1) if s.togo < 9 else 1.0  # it draws in before a drop
    reach = (0.3 + 3.1 * power * hold + 0.5 * (s.since < 4)) * f.knob["sore"]
    st["spread"] += (reach - st["spread"]) * (1 - np.exp(-dt / 0.12))
    wy = 0.0 if st["hauling"] else st["deep"]
    dx, dy = np.abs(st["x"] - st["at"]), np.abs(st["y"] - wy)
    away = np.hypot(np.hypot(dx, 0.7 * dy), 0.8 * (MID - st["z"]))
    sore = np.clip((st["spread"] - away) * 7, 0, 1)
    if ear.kick and power > 0.15:
        st["waves"] = st["waves"][-3:] + [0.0]
    throb = np.zeros(f.cube.n, np.float32)
    for i in range(len(st["waves"])):
        st["waves"][i] += beats * 1.7
        r = st["waves"][i]
        throb += np.clip(1.6 - 1.6 * np.abs(away - r) / 0.24, 0, 1) * np.clip(1.4 - r / 3.4, 0, 1)
    throb = np.minimum(throb, 1) * power * hold
    skin = finger & (mine | both) | st["bar"] & (sore > 0.5)
    near = np.clip(1.15 - away / (0.5 + 0.5 * st["heat"] + 0.7 * power), 0, 1)
    red = np.clip(near + 0.6 * throb, 0, 1)[:, None]
    flesh = c["skin"] * 0.62 + (c["scarlet"] - c["skin"] * 0.62) * red
    rgb += flesh * (skin * alive * (0.42 + 0.25 * near + 0.33 * throb))[:, None]
    # The other finger only aches: it shows when a throb reaches it
    rgb += c["skin"] * (finger * ~skin * throb * alive * 0.8)[:, None]
    # Behind, only the bands of the throb
    rgb += c["scarlet"] * (~st["front"] * throb * alive * 0.75)[:, None]

    # --- steel tips along the bars, closing on the post at every snare ---
    st["snare"] += beats
    if ear.snap and st["snare"] > 1.5:
        st["snare"], st["steel"] = 0.0, 1.0
    st["steel"] += ((0.42 if st["hauling"] else 0.0) - st["steel"]) * (1 - np.exp(-beats / 0.7))
    long = 1.95 * st["steel"] * min(1.0, power * 1.5) * hold
    if long > 0.05:
        come = st["x"] * st["wound"] + 0.98  # from the far end of the bar, towards the wound
        tip = st["bar"] & (come < long)
        rgb *= np.where(tip, 0.0, 1.0)[:, None]
        point = np.clip(1 - (long - come) / 0.35, 0, 1) * tip
        rgb += c["steel"] * (tip * (0.38 + 0.62 * point) * alive * f.knob["steel"])[:, None]
    rgb *= s.light

    # --- the splinter itself, last, so nothing covers it ---
    v = st["slant"]
    if st["hauling"]:
        end = -TALL - 0.15 + st["haul"]
        up = v - end
        if both:
            up = np.where(mine, up, -v - end)
        needle = finger & (mine | both) & (up > 0)
        edge = np.clip(1 - np.abs(up) / 0.13, 0, 1) * finger * (mine | both)
        rgb *= np.where(needle, 0.0, 1.0)[:, None]
        notch = ((up + 0.02) / 0.34 % 1) > 0.12  # so you can see it slide
        rgb += c["bone"] * (needle * st["core"] * notch * alive * s.hero_light * (0.70 + 0.30 * h.level))[:, None]
        rgb += c["scarlet"] * (edge * alive * s.hero_light)[:, None]
    else:
        gap = np.abs(v - st["deep"]) - 0.24
        rgb *= np.where(finger & mine & (gap < 0), 0.0, 1.0)[:, None]
        rim = np.clip(1 - np.abs(gap - 0.07) / 0.09, 0, 1) * finger * mine
        hot = c["scarlet"] + (c["bone"] - c["scarlet"]) * 0.75 * st["heat"]
        rgb += hot * (rim * alive * s.hero_light * (0.45 + 0.55 * st["heat"]))[:, None]
