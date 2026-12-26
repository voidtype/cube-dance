"""One big cream sail over a navy sea. In the intro the sea is flat and the sail is hauled up the front left post
hand over hand, a pull on every beat and a small slip after it, flapping because there's no wind in it yet. The
lead runs signal flags up the halyard, one for each note, red and yellow.

Just before the drop the sail is pinched to a thin line. Then the gybe: it slams from one front post to the
other, the whole horizon tips the other way, and the sea climbs the post it left. Each kick fills the sail and
pushes it out along the rails, and each snare throws spray up from the waterline. First it gybes every two bars,
then every bar, then the boat rolls right over from side to side. For the second drop a coral spinnaker goes up
instead, in broad stripes.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Set Sail", "artist": "Yue", "bpm": 174.0, "seconds": 191}
SWATCHES = {"canvas": "#ffe9bd", "coral": "#ff4b45", "navy": "#0b2fa8", "foam": "#9fe8ff", "red": "#ff1f2d", "yellow": "#ffd400"}


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("lead", 330, 900), "score": Score(), "at": g, "x": g.x.astype(np.float32), "y": g.y.astype(np.float32),
            "z": g.z.astype(np.float32), "tall": np.clip((g.y + 1) / 2, 0, 1).astype(np.float32), "near": np.clip((g.z - .55) * 6, 0, 1).astype(np.float32),
            "front": g.z > .72, "side": -1.0, "goal": -1.0, "speed": 0.0, "tilt": 0.0, "lean": 0.0, "hoist": .12, "raised": .12,
            "fill": 0.0, "kick": 0.0, "spray": 9.0, "flags": [], "count": 0, "clock": 0.0, "beat": 0, "swell": 0.0, "was": False, "crash": 9.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    x, y, z, tall = st["x"], st["y"], st["z"], st["tall"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, warm = s.ear, f.dt / s.span, min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(flags=[], spray=9.0, crash=9.0, kick=0.0, speed=0.0, lean=0.0)
    for name in ("clock", "spray", "crash"):
        st[name] += beats
    clock = st["clock"]
    st["kick"] = 1.0 if ear.kick or ear.beat else st["kick"] * float(np.exp(-beats / .6))
    kick = st["kick"] * s.drive
    sailing = s.drops > 0 and s.storm > .4 and s.togo > 8
    hold = float(np.clip((s.togo - .3) / 7, 0, 1)) if s.togo < 8 else 1.0
    act = s.scene // 2 % 3 if sailing else -1

    # --- hauling it up, hand over hand ------------------------------------------------------------
    if sailing:
        st["hoist"] = 1.0
    elif st["was"]:
        st["hoist"] = .15   # the chorus is over: down it comes, and up again
    elif ear.beat or ear.kick:
        st["hoist"] = min(1.0, st["hoist"] + (.016 if s.drive < .5 else .012))
        st["raised"] += .035
    st["was"] = sailing
    st["raised"] += (st["hoist"] - st["raised"]) * (1 - float(np.exp(-beats / (.12 if sailing else .5))))
    up = float(np.clip(st["raised"], .05, 1.06))

    # --- the gybe: a heavy swing with a little overshoot -------------------------------------------
    gybe = s.drop
    if ear.beat:
        st["beat"] += 1
        gybe = gybe or act == 0 and st["beat"] % 8 == 0 or act == 1 and st["beat"] % 4 == 0 or act == 2 and st["beat"] % 4 == 0
        gybe = gybe or act == -1 and s.drive > .5 and st["beat"] % 32 == 0 and s.togo > 10
    if s.drop:
        st["beat"] = 0
    if gybe:
        st["goal"], st["crash"] = -st["goal"], 0.0
    step = min(beats, .12)
    slack = 1.0 if act != 2 else .35   # rolling is slower than slamming
    st["speed"] += ((st["goal"] - st["side"]) * 34 * slack - st["speed"] * 8.5 * slack ** .5) * step
    st["side"] = float(np.clip(st["side"] + st["speed"] * step, -1.12, 1.12))
    side = st["side"]
    want = -side * (.62 if act == 2 else .46) if sailing else .13 * float(np.sin(clock * np.pi / 8)) - side * .20 * s.drive * hold
    st["lean"] += ((want - st["tilt"]) * 16 - st["lean"] * 5) * step
    st["tilt"] += st["lean"] * step
    st["swell"] += (ear.rumble - st["swell"]) * (1 - float(np.exp(-beats / .3)))

    # --- the sea ----------------------------------------------------------------------------------
    level = np.float32((-.66 if sailing else -.72 + .12 * s.drive) + .16 * st["swell"] * s.drive)
    wave = np.sin(x * 2.4 + z * 1.7 - np.float32(clock * .8)) * np.float32(.05 + .05 * st["swell"])
    deep = level + np.float32(st["tilt"]) * x * 1.25 + wave - y
    sea = np.clip(deep * 16, 0, 1)
    glint = np.clip(np.sin(y * 19 + x * 5 + z * 7 + np.float32(clock * 1.7)) * 1.5 - .3, 0, 1)
    rgb += (sea * (.12 + .62 * glint + np.float32(.40 * kick) * (.25 + .75 * glint)) * np.float32(warm * (.35 + .65 * hold)))[:, None] * c["navy"]
    line = np.clip(1.5 - np.abs(deep - .02) * 20, 0, 1)
    rgb += (line * np.float32(warm * (.45 + .45 * kick) * (.3 + .7 * hold)))[:, None] * c["foam"]

    # Spray, thrown up from the waterline by the snare and by every gybe
    if ear.snap and st["spray"] > .6 and s.drive > .4:
        st["spray"] = 0.0
    for age, high, many in ((st["spray"], 1.3, .45), (st["crash"], 2.4, .30)):
        if age < 1.7:
            above = -deep
            top = np.float32(high * age * (1.9 - age) * 1.1)
            drops = (above > 0) & (above < top) & (above > top - .75) & (np.sin(g.grain * 5 + tall * 58 + g.lane * 6) > many)
            wet = np.clip(-x * np.float32(side) * 3 + .4, 0, 1)   # on the side the sea is climbing
            rgb += (drops * wet * np.float32((1.7 - age) / 1.7 * warm * hold))[:, None] * c["foam"]
    rgb *= s.light

    # --- the sail: a triangle between the mast and the clew ---------------------------------------------
    st["fill"] += ((.45 + .55 * kick if sailing else .25 + .35 * kick + .25 * h.level) * (.12 + .88 * hold) - st["fill"]) * (1 - float(np.exp(-beats / .10)))
    fill = st["fill"]
    high = tall / np.float32(up)
    luff = np.sin(high * 7 - np.float32(clock * 3.1)) * np.float32(.05 if sailing else .10 * hold)
    reach = 1.35 * fill * (1 - np.clip(high, 0, 1) ** np.float32(1.2 + 1.6 * fill)) + np.float32(.60 * fill * (kick if sailing else 0) + .24) + luff
    reach = np.minimum(reach, np.float32(1.62))   # the far post belongs to the sea
    out = (np.float32(side) - x) * np.float32(np.sign(side) or 1)   # how far back from the mast, 0 at the post
    cloth = np.clip((reach * np.float32(min(1, abs(side) * 1.15)) - out) * 14, 0, 1) * (out > -.35) * np.clip((1 - high) * 30, 0, 1) * st["near"]
    ripple = .62 + .30 * np.sin(out * 3.2 + high * 3 - np.float32(clock * np.pi)) + np.float32(.22 * kick)
    seams = 1 - .85 * (np.abs(high * 5 % 1.0 - .5) > .455)
    shade = cloth * np.clip(ripple, 0, 1) * seams * np.float32(warm * s.hero_light * (.30 + .70 * hold) * (.95 if sailing else .75))
    rgb *= (1 - .9 * cloth)[:, None]
    if s.drops > 1 and sailing:   # the spinnaker
        striped = ((out * 1.6 + high * 2.5).astype(int) % 2 == 0)[:, None]
        rgb += shade[:, None] * np.where(striped, c["coral"], c["canvas"])
    else:
        rgb += shade[:, None] * c["canvas"]

    # --- signal flags, one for each note of the lead ----------------------------------------------
    if h.note:
        st["count"] += 1
        st["flags"] = st["flags"][-4:] + [[0.0, st["count"]]]
    for flag in st["flags"]:
        flag[0] += beats
    st["flags"] = [a for a in st["flags"] if a[0] < 3.4]
    mast = st["front"] * (np.abs(x - np.float32(-np.sign(side) or 1)) < .32)   # up the post the sail isn't on
    top_rail = st["front"] & (y > .72) & ~(mast > 0)
    way = np.where(mast > 0, tall, 1 + (np.abs(x + np.float32(np.sign(side) or 1)) - .3) * .5)
    path = (mast > 0) | top_rail
    for age, number in st["flags"]:
        spot = .12 + 1.75 * (1 - np.exp(-age / 1.5))
        block = path * np.clip((.085 - np.abs(way - np.float32(spot))) * 40, 0, 1) * np.float32(min(1, (3.4 - age) / 1.2) * warm * s.hero_light * hold)
        rgb *= (1 - block)[:, None]
        rgb += block[:, None] * (c["red"] if number % 2 else c["yellow"])
    np.clip(rgb, 0, 1, out=rgb)
