"""The Mothership comes down for the party. A deep purple saucer, a third as tall as the cube and rimmed with running
bulbs, hangs at the roof, tipping, while one fat orange beam struts beneath her a step a beat. When the low end goes
missing only her rim is left in the dark, and a silver shaft feels about for the floor.

When the weight lands, so does she: one black beat, then she slams down both front posts as a solid purple-white slab,
and the ramp falls open. Gold treads march out across the whole bottom front and fat orange beams climb both posts.
Every eight bars she moves: up at the roof with the ramp ablaze, bouncing half way down between the beams, or
standing on two long orange legs that stride. Kicks squash her, stabs whiten the bulbs, snares throw silver hoops.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Parliament Funk", "artist": "Knife Party", "bpm": 128.0, "seconds": 260}
SWATCHES = {"bulb": "#b428ff", "hull": "#5a10e0", "silver": "#e4ecff", "beam": "#ff6a00", "gold": "#ffb400"}
DEEP = 0.36  # half her height, where the cube is 2 tall


def setup(cube):
    g = Place(cube)
    ahead = np.abs(g.z) >= np.abs(g.x)
    u = np.where(ahead, g.x * np.sign(g.z), -g.z * np.sign(g.x)).astype(np.float32)
    front = g.z > 0.68
    back = g.z < -0.68
    return {"hero": Hero("stab", 300, 1800), "score": Score(fade=False),
            "u": u, "x": g.x.astype(np.float32), "y": g.y.astype(np.float32), "z": g.z.astype(np.float32),
            "lap": (g.around * 40).astype(np.float32), "front": front, "side": ~front & ~back,
            "see": np.where(front, 1.0, np.where(back, 0.12, 0.45)).astype(np.float32),
            "floor": g.y < -0.75, "post": front & (np.abs(g.x) > 0.75),
            "low": 0.0, "slow": 0.0, "full": 1e-4, "loud": 0.0, "heard": 0.0, "since": 999.0, "past": [], "wait": 0.0, "gone": 0.0,
            "thin": 0.0, "party": False, "lands": 0, "alt": 1.0, "speed": 0.0, "squash": 0.0, "run": 0.0, "sway": 0.0,
            "step": 0, "legs": np.array([0.4, -0.4]), "hoops": []}


def wedge(angle, at, half):
    """A beam: every light within this angle of it, with hard sides."""
    return np.clip((half - np.abs(angle - at)) * 14, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(low=0.0, slow=0.0, full=1e-4, loud=0.0, heard=0.0, since=999.0, gone=0.0, thin=0.0, party=False, alt=1.0,
                  speed=0.0, squash=0.0, past=[], wait=0.0)
        st["hoops"].clear()
    alive = min(1.0, 3 * f.energy)
    x, y = st["x"], st["y"]

    # --- how much low end there is, and how loud it all is, against the most this song has had
    wave = f.audio.wave
    if wave is not None and len(wave) >= 64:
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) / len(mono)
        low, loud = float(np.sqrt(np.square(spec[1:6]).sum())), float(np.sqrt(np.square(mono).mean()))
    else:
        low, loud = 0.2 * ear.rumble, 0.3 * f.energy
    st["low"] += (low - st["low"]) * (1 - np.exp(-beats / 0.9))
    st["loud"] += (loud - st["loud"]) * (1 - np.exp(-beats / 0.5))
    st["slow"] += (st["low"] - st["slow"]) * (1 - np.exp(-beats / 14))
    st["full"] = max(st["slow"], st["full"] * np.exp(-dt / 200))
    st["since"] += beats
    st["heard"] = st["heard"] + beats if f.energy > 0.05 else 0.0
    # A landing is a beat and a half that never dips near what the last few bars were like
    st["wait"] += beats
    lands = False
    if st["wait"] >= 0.5:
        st["wait"] = 0.0
        past = st["past"] = st["past"][-43:] + [st["loud"]]
        if st["heard"] > 40 and len(past) > 40 and st["since"] > 40:
            lands = min(past[-3:]) > 1.38 * float(np.mean(past[:-5])) and f.energy > 0.15 and st["low"] > 0.45 * st["full"]
    weight = float(np.clip((st["low"] / st["full"] - 0.30) / 0.3, 0, 1))
    st["gone"] = 0.0 if weight > 0.3 else st["gone"] + beats
    if lands:
        st["since"], st["party"], st["thin"] = 0.0, True, 0.0
        st["lands"] += 1
    elif st["gone"] > 6 and st["since"] > 40:
        st["party"] = False
    party, since = st["party"], st["since"]
    act = alive * (1.0 if party else max(0.8 * weight, 0.8 * s.drive))
    # With the low end gone she goes dark but for her rim, so the landing has the night to itself
    away = 1.0 if st["gone"] > 5 and not party else 0.0
    st["thin"] += (away - st["thin"]) * (1 - np.exp(-beats / (2.0 if away else 0.3)))
    thin = st["thin"]
    scene = 0 if since < 40 else 1 + int((since - 40) // 32) % 3
    if st["lands"] % 2 == 0 and scene:
        scene = 4 - scene

    # --- flying her
    if ear.kick:
        st["squash"] = 1.0
    st["squash"] *= np.exp(-beats / 0.35)
    st["sway"] += beats
    if party and since < 2.6:  # down in one beat, a moment on the floor, then the roof is hers again
        st["alt"], st["speed"] = 1.25 - 1.95 * float(np.clip(since - 1, 0, 1)) ** 2, 0.0
    else:
        if party:
            goal = (0.95, -0.05, 0.80, 0.95)[scene]
        else:  # sinking a little at a time, as if she can't see the ground
            goal = 0.80 - 0.45 * (s.scene % 2) * (act > 0.35) - 0.5 * min(1.0, st["gone"] / 32) + 0.08 * np.sin(st["sway"] * np.pi / 8)
        step = min(beats, 0.25)
        st["speed"] += (goal - st["alt"]) * 0.9 * step - st["speed"] * 1.3 * step
        st["alt"] += st["speed"] * step
    alt = float(st["alt"] - 0.13 * st["squash"] * act * (since > 3))
    tip = 0.14 * (since > 3)
    d = y - alt - tip * np.sin(st["sway"] * np.pi / 4) * x - tip * np.cos(st["sway"] * np.pi / 4) * st["z"]

    if party and since < 1:  # one black beat
        return

    if ear.beat:
        st["step"] += 1
    way = 1.0 if st["step"] % 2 else -1.0
    pump = 0.95 + 0.20 * st["squash"]
    if party:
        # --- the ramp: solid gold across the whole bottom front, treads marching out from the middle
        tread = (np.abs(st["u"]) * 2.5 - 0.5 * st["sway"]) % 1.0 < 0.72
        wide = 1.6 * (since - 1.8)
        ramp = st["floor"] * (np.abs(x) < wide) * (0.30 + 0.75 * tread) * np.where(st["front"], 1.0, 0.75 * tread * st["side"])
        rgb += np.outer(ramp * alive * pump, c["gold"])
        # --- the beams climb both posts
        high = -1.0 + 1.3 * max(0.0, since - 1.8)
        up = st["post"] & ~st["floor"] & (y < high)
        if scene == 0:
            power = up * 1.0
        elif scene == 1:  # one side then the other, a beat each
            power = up * np.where(x * way > 0, 1.0, 0.45)
        elif scene == 2:  # legs that stride
            st["legs"] += (np.array([0.42 * way + 0.2, -0.42 * way - 0.2]) - st["legs"]) * (1 - np.exp(-beats / 0.13))
            down = np.arctan2(st["u"], np.maximum(-d, 1e-3))
            power = np.maximum(wedge(down, st["legs"][0], 0.24), wedge(down, st["legs"][1], 0.24)) * st["see"]
            power = np.maximum(power, up * 0.6)
        else:  # fat orange pulses going up
            power = up * np.where((y * 0.9 - 0.5 * st["sway"]) % 1 < 0.68, 1.0, 0.0)
        rgb += np.outer(power * alive * pump, c["beam"])
        echo = st["side"] * (y > 0.8) * ((np.abs(st["u"]) * 2 - 0.5 * st["sway"]) % 1 < 0.5)
        rgb += np.outer(echo * alive * 0.4 * pump, c["beam"])
    elif act > 0.35:
        # --- one fat beam struts below her
        st["legs"][0] += (0.45 * way - st["legs"][0]) * (1 - np.exp(-beats / 0.13))
        down = np.arctan2(st["u"], np.maximum(-d, 1e-3))
        beam = wedge(down, st["legs"][0], 0.24) * (d < -DEEP - 0.05) * st["see"]
        rgb += np.outer(beam * (0.95 * act * pump * (1 - thin)), c["beam"])
    if thin > 0.05:  # the silver shaft, looking for the floor
        at = 0.8 * np.sin(st["sway"] * 0.4 * (1 + min(1.5, st["gone"] / 24)))
        shaft = st["front"] & (y < -0.8) & (np.abs(x - at) < 0.10)
        rgb += np.outer(shaft * (0.7 * alive * thin), c["silver"])

    # --- hoops off the hull on every snare
    if ear.snap and act > 0.3 and thin < 0.3:
        st["hoops"] = st["hoops"][-1:] + [[0.0, alt]]
    for hoop in st["hoops"]:
        hoop[0] += beats
        age, start = hoop
        if age < 1.1:
            off = np.abs(np.abs(y - start) - DEEP - 1.7 * age)
            rgb += np.outer((off < 0.08) * st["see"] * ((1.1 - age) * 0.8 * act), c["silver"])

    # --- the ship, on top of it all: a solid body with bulbs running round top and bottom
    st["run"] += beats * (4.0 if act > 0.4 else 1.5)
    deep = DEEP + (0.12 if party and since < 2.6 else 0.0)
    hull = np.clip((deep - np.abs(d)) * 20, 0, 1)
    rim = hull * (np.abs(d) > deep - 0.11)
    on = (st["lap"] - np.floor(st["run"])) % 4 < 2.2
    white = float(min(1.0, h.level * h.on * 1.1)) * act * (1 - thin) * 0.6
    if party and since < 3:
        white = max(white, 0.75)
    body = (0.50 + 0.25 * st["squash"]) * (0.4 + 0.6 * act) * (1 - thin)
    if party:
        body = 1.0 if since < 3 else 0.85 + 0.15 * st["squash"]
    rgb *= (1 - hull * (1 if scene != 1 else 0.9))[:, None]
    slam = 0.55 if party and since < 3 else 0.0
    shade = c["hull"] * (1 - slam) + c["silver"] * slam
    solid = np.where(st["front"], 1.0, 0.08)  # the crowd sees her nose, the sides only her lights
    rgb += np.outer(hull * solid * body * alive, shade)
    bulbs = c["bulb"] * (1 - white) + c["silver"] * white
    rgb += np.outer(rim * on * st["see"] * ((0.55 + 0.45 * act) * alive * (1 - 0.45 * thin)), bulbs)
