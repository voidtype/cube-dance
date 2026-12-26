"""A fire twirler's staff in the dark. All you see are its two burning ends, wheeling round one side of the cube and
pulling long ragged arcs of orange behind them; every note of the lead makes both ends flare white-hot and lurch
forward. Now and then the twirler steps round to the next side. At first only one end is lit.

At the drop the staff is thrown: it goes flat and flies up from the floor to spin under the ceiling, drops, and is
caught turning the other way in blue flame, with a second wheel facing it across the cube. Later it slices back and
forth through the cube, and is thrown again and again. Every other drop there are two staffs, one orange and one
blue, turning against each other. In the breakdowns it hardly moves and the ends burn down to embers."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "On Fire", "artist": "Astrix", "bpm": 147, "seconds": 384}
SWATCHES = {"hot": "#fff0b0", "flame": "#ff6a00", "ember": "#a01000",
            "ice": "#c8f4ff", "gas": "#0070ff", "dusk": "#3000b0"}
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("lead", 290, 1300), "score": Score(), "xyz": np.array(cube.xyz, np.float32),
            "lane": (at.lane * TAU).astype(np.float32), "grain": at.grain, "turn": 0.0, "way": 1.0, "push": 0.0,
            "flare": 0.0, "clock": 0.0, "walk": 0.0, "side": 0, "caught": 0.0, "was": 99.0, "blue": 0.0,
            "both": 0.0, "slow": 1.0}


def smooth(p):
    p = min(1.0, max(0.0, p))
    return p * p * (3 - 2 * p)


def wheel(st, rgb, paint, yaw, tilt, off, turn, way, long, head, power, ends=2):
    """A staff wheeling in a plane: light the frame where that plane cuts it, behind each burning end."""
    a, b, c, d = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    normal = np.array([a * c, d, b * c], np.float32)
    flat = np.array([-b, 0.0, a], np.float32)
    high = np.array([-a * d, c, -b * d], np.float32)
    k = np.flatnonzero(np.abs(st["xyz"] @ normal - np.float32(off)) < 0.25)
    if not len(k):
        return
    p = st["xyz"][k]
    angle = np.arctan2(p @ high, p @ flat)
    span = TAU / ends
    lag = (way * (turn - angle)) % span
    # ragged: each strip burns to its own length, and licks
    lick = 1 + 0.35 * np.sin(st["lane"][k] * 3 + 2.3 * st["clock"]) + 0.2 * np.sin(9 * lag - 5 * st["clock"] + st["lane"][k])
    fire = np.clip((long * lick - lag) / long, 0, 1)
    tip = np.clip((head - lag) * 14, 0, 1)
    hot, flame, ember = paint
    heat = np.clip(fire * 1.6 - 0.6, 0, 1)[:, None]
    glow = ember + (flame - ember) * np.clip(fire * 2, 0, 1)[:, None]
    glow = glow * np.clip(fire * 1.5, 0, 1)[:, None] * (0.75 + 0.35 * heat)
    glow += (hot - glow) * tip[:, None]
    np.maximum(rgb[k], glow * power, out=glow)
    rgb[k] = glow


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    st["clock"] += beats
    raging = s.storm > 0.5 and s.drops > 0
    since = s.since
    thrown = since < 8 and s.drops > 0
    act = s.scene % 3 if raging else -1
    pair = s.drops > 0 and s.drops % 2 == 0
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["push"] = st["flare"] = st["caught"] = 0.0
    if h.note:
        st["flare"] = 1.0
        st["push"] += 0.45
    if ear.snap and not thrown and s.drive > 0.5:
        st["push"] += 0.26
        st["caught"] = max(st["caught"], 0.49)
    st["flare"] *= np.exp(-beats / 0.6)
    st["caught"] *= np.exp(-beats / 1.0)
    if s.drop:
        st["was"] = 0.0
    if st["was"] < 7 <= since < 9:  # the catch
        st["way"], st["caught"] = -st["way"], 1.0
        st["side"] += 1
    st["was"] = since if s.drops else 99.0

    # --- how fast it goes round: a full turn in 8 beats at rest, 4 with the beat, 2 in the air
    pace = 0.35 if s.calm > 8 else 0.8 + 0.8 * s.drive
    if thrown and since < 7:
        pace = np.pi
    st["slow"] += (pace - st["slow"]) * (1 - np.exp(-beats / 0.4))
    lurch = st["push"] * (1 - np.exp(-beats / 0.15))
    st["push"] -= lurch
    st["turn"] = (st["turn"] + st["way"] * (st["slow"] * beats + lurch)) % (2 * TAU)
    # one step round to the next side every four bars
    st["walk"] += beats
    if st["walk"] > (32 if s.calm > 8 else 16):
        st["walk"] = 0.0
        st["side"] += 1
    st["yaw"] = yaw = st.get("yaw", 0.0) + (st["side"] * np.pi / 2 - st.get("yaw", 0.0)) * (1 - np.exp(-beats / 0.6))
    want = 1.0 if raging and since > 7 and act != 2 else 0.0
    st["blue"] += (want - st["blue"]) * (1 - np.exp(-beats / (0.1 if want else 3)))
    fire = [c["hot"], c["flame"], c["ember"]]
    ice = [c["ice"], c["gas"], c["dusk"]]
    paint = [a + (b - a) * st["blue"] for a, b in zip(fire, ice)]
    other = ice if st["blue"] < 0.5 else fire
    turn, way = st["turn"], st["way"]
    head = 0.10 + 0.16 * st["flare"] + 0.06 * ear.thump
    long = 0.55 + 0.35 * st["slow"] + 0.35 * st["flare"] + 0.25 * ear.rumble
    if raging:
        long += 0.35
    power = (0.6 + 0.4 * max(st["flare"], ear.thump * s.drive)) * alive * s.hero_light

    if act == -1:
        ends = 1 if s.drops == 0 and s.opened < 16 else 2
        low = 0.55 if s.calm > 8 else 1.0
        wheel(st, rgb, paint, yaw, 0, 1.15, turn, way, long * (0.7 + 0.3 * low), head, power * max(low, st["flare"]), ends)
    elif thrown and since < 7:
        # --- in the air: flat, up from the floor, spinning under the ceiling, and down again
        rise = 1 - (1 - min(1.0, since / 1.5)) ** 3
        fall = max(0.0, since - 5.8) / 1.2
        off = -1.15 + 2.3 * rise - 2.3 * min(1.0, fall) ** 2
        wheel(st, rgb, paint, 0, np.pi / 2, off, turn, way, 2.1, 0.32, 1.0 * s.hero_light)
        # and it leaves a column of fire up two opposite corners as it goes
        y = st["xyz"][:, 1]
        climb = max(0.0, 1 - since / 5)
        if climb > 0:
            up = np.clip((off - y) * 20, 0, 1) * np.clip(1 - (off - y) / (2.6 * climb + 0.1), 0, 1)
            k = np.flatnonzero((up > 0) & (st["xyz"][:, 0] * st["xyz"][:, 2] > 0.8))
            rgb[k] = np.maximum(rgb[k], (up[k] * climb)[:, None] * c["flame"])
        if pair:
            wheel(st, rgb, other, 0, np.pi / 2, -off, -turn, -way, 2.1, 0.32, 0.9 * s.hero_light)
    elif act == 0:
        # --- caught: two wheels facing each other across the cube
        wheel(st, rgb, paint, yaw, 0, 1.15, turn, way, long, head, power)
        wheel(st, rgb, other if pair else paint, yaw, 0, -1.15, turn + np.pi / 2, way, long, head, power)
    elif act == 1:
        # --- it slices through from side to side, resting a moment at each
        swing = np.clip(1.5 * np.cos(np.pi * since / 8), -1, 1) * 1.15
        wheel(st, rgb, paint, yaw, 0, swing, turn, way, long + 0.3, head + 0.05, power)
        wheel(st, rgb, other if pair else paint, yaw + np.pi / 2, 0, -swing, -turn, -way, long + 0.3, head + 0.05, power)
    else:
        # --- thrown up and caught low, over and over, eight beats a throw
        p = (since % 8) / 8
        off = -1.15 + 2.3 * min(1.0, 5.2 * p * (1 - p))
        wheel(st, rgb, paint, yaw, np.pi / 2, off, turn, way, long + 0.3, head + 0.05, power)
        if pair:
            wheel(st, rgb, other, yaw, np.pi / 2, -off, -turn, -way, long + 0.3, head + 0.05, power)
    if st["caught"] > 0.02:
        # --- the hands: a ring of blue runs off the caught wheel along the frame
        n = np.array([np.cos(yaw), 0, np.sin(yaw)], np.float32)
        far = np.abs(1.25 - np.abs(st["xyz"] @ n))
        wave = np.clip(1.5 - np.abs(far - 1.3 * (1 - st["caught"])) * 9, 0, 1) * st["caught"]
        rgb += wave[:, None] * c["gas"]
    # sparks off the hats, near the ceiling and floor only
    # At the lowest pass the burning end skims the floor. The bass sets
    # the ember trail length, and the kick splits it into two fans.
    if s.drive > .08:
        x, y, z = st["xyz"].T
        skid = x - 1.14 * np.cos(turn)
        tip = (y < -1.0) & (z > 0.98) & (abs(abs(skid) - .48 * ear.thump) < .14 + .36 * ear.rumble)
        rgb[tip] += paint[1] * alive * s.drive * (.35 + .51 * ear.thump)
    sparks = np.flatnonzero((st["grain"] + 0.37 * int(st["clock"] * 2)) % 1 < 0.006 * ear.air * s.drive)
    rgb[sparks] = np.maximum(rgb[sparks], paint[0] * 0.8 * alive)
    rgb *= max(s.light, 0.999 * s.hero_light)
