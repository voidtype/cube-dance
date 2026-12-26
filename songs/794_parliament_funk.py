"""The Mothership comes down for the party. A flat saucer, rimmed with running purple bulbs, slices through the
cube, tipping and wobbling, while one silver shaft feels about underneath it for the floor.

While the song only grooves, a single fat orange beam struts below the ship, a step a beat.
When the low end lands, so does she: the saucer slams onto the floor, the ramp falls open across the front with its
treads marching out, and fat orange beams strut up the posts and along the roof. Every eight bars she moves:
parked on the floor with beams up, bouncing at half height with beams both ways, or up at the roof on two long
striding legs of light. Kicks squash her on her springs, snares throw silver hoops off the hull, stabs whiten the bulbs.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Parliament Funk", "artist": "Knife Party", "bpm": 128.0, "seconds": 260}
SWATCHES = {"bulb": "#b428ff", "hull": "#4a08d8", "silver": "#e4ecff", "beam": "#ff6a00", "gold": "#ffb400"}


def setup(cube):
    g = Place(cube)
    # Across and up on whichever side of the cube a light belongs to
    ahead = np.abs(g.z) >= np.abs(g.x)
    u = np.where(ahead, g.x * np.sign(g.z), -g.z * np.sign(g.x)).astype(np.float32)
    ramp = np.flatnonzero((g.y < -0.8) & (g.z > 0.8))
    return {"hero": Hero("stab", 300, 1800), "score": Score(fade=False),
            "u": u, "x": g.x.astype(np.float32), "y": g.y.astype(np.float32), "z": g.z.astype(np.float32),
            "lap": (g.around * 40).astype(np.float32), "front": np.where(ahead & (g.z > 0), 1.0, 0.7).astype(np.float32),
            "ramp": ramp, "ramp_u": g.x[ramp].astype(np.float32),
            "low": 0.0, "slow": 0.0, "full": 1e-4, "heard": 0.0, "since": 999.0, "past": [], "wait": 0.0, "gone": 0.0, "party": False,
            "lands": 0, "kick": 9.0, "alt": 1.2, "speed": 0.0, "squash": 0.0, "run": 0.0, "sway": 0.0,
            "step": 0, "legs": np.array([0.3, -0.3]), "hoops": []}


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
        st.update(low=0.0, slow=0.0, full=1e-4, heard=0.0, since=999.0, gone=0.0, party=False, kick=9.0, alt=1.2,
                  speed=0.0, squash=0.0, past=[], wait=0.0)
        st["hoops"].clear()
    alive = min(1.0, 3 * f.energy)

    # --- how much low end there is, against the most this song has had
    wave = f.audio.wave
    if wave is not None and len(wave) >= 64:
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) / len(mono)
        low = float(np.sqrt(np.square(spec[1:6]).sum()))
    else:
        low = 0.2 * ear.rumble
    st["low"] += (low - st["low"]) * (1 - np.exp(-beats / 0.9))
    st["heard"] = st["heard"] + beats if f.energy > 0.05 else 0.0
    st["since"] += beats
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    # The heaviest moment of the last seven bars, leaving out the last three beats. A bass line that comes
    # and goes never beats its own record by much. A drop does.
    st["wait"] += beats
    if st["wait"] >= 0.5:
        st["wait"] = 0.0
        st["past"] = st["past"][-55:] + [st["low"]]
    record = max(st["past"][:-6], default=1e9)
    lands = (st["heard"] > 24 and st["since"] > 32 and st["kick"] < 0.8 and len(st["past"]) > 40
             and (st["low"] > 1.4 * record and st["low"] > 0.6 * st["full"]
                  or st["low"] > 1.2 * record and st["low"] > 0.85 * st["full"]))
    st["slow"] += (st["low"] - st["slow"]) * (1 - np.exp(-beats / 14))
    st["full"] = max(st["slow"], st["full"] * np.exp(-dt / 200))
    weight = float(np.clip((st["low"] / st["full"] - 0.35) / 0.3, 0, 1))
    st["gone"] = 0.0 if weight > 0.3 else st["gone"] + beats
    if lands:
        st["since"], st["party"] = 0.0, True
        st["lands"] += 1
    elif st["gone"] > 7:
        st["party"] = False
    party, since = st["party"], st["since"]
    act = alive * (1.0 if party else max(0.8 * weight, 0.85 * s.drive))
    # She dims as she feels for the ground, so the landing has the dark to itself
    hush = 1 - 0.5 * float(np.clip((st["gone"] - 12) / 16, 0, 1)) * (1 - s.drive) * (not party)
    scene = int(since // 32) % 3
    if st["lands"] % 2 == 0 and scene:
        scene = 3 - scene

    # --- flying her
    if ear.kick:
        st["squash"] = 1.0
    st["squash"] *= np.exp(-beats / 0.35)
    st["sway"] += beats
    if party:
        goal = (-0.90, 0.0, 0.93)[scene]
    else:  # sinking a little at a time, as if she can't see the ground
        goal = 0.80 - 0.60 * (s.scene % 2) * (act > 0.35) - 0.75 * min(1.0, st["gone"] / 32) * (act <= 0.35) + 0.08 * np.sin(st["sway"] * np.pi / 8)
    if since < 0.6 and party:
        st["alt"], st["speed"] = max(-0.90, st["alt"] - 5.0 * beats), 0.0
    else:
        step = min(beats, 0.25)
        st["speed"] += (goal - st["alt"]) * 0.9 * step - st["speed"] * 1.3 * step
        st["alt"] += st["speed"] * step
    parked = party and scene == 0
    alt = float(st["alt"] - (0.03 if parked else 0.15) * st["squash"] * act)
    tip = (0.03 if parked else 0.16) * (1.0 + 0.5 * act)
    tilt_x, tilt_z = float(tip * np.sin(st["sway"] * np.pi / 4)), float(tip * np.cos(st["sway"] * np.pi / 4))
    d = st["y"] - alt - tilt_x * st["x"] - tilt_z * st["z"]

    # --- the beams: she stands on them, or they stand on her
    if ear.beat:
        st["step"] += 1
    way = 1.0 if st["step"] % 2 else -1.0
    wide = 0.25 if party and scene == 2 else 0.62
    to = np.array([wide * way + 0.16, wide * way * -1 - 0.16]) if party else np.array([0.38 * way, 0.38 * way])
    st["legs"] += (to - st["legs"]) * (1 - np.exp(-beats / 0.13))
    under = -d
    pump = 0.70 + 0.45 * st["squash"]
    down = np.arctan2(st["u"], np.maximum(under, 1e-3))
    if party or act > 0.35:
        half = 0.18 if party else 0.17
        # A party beam reaches out as the ramp opens
        beam = np.zeros(len(d), np.float32)
        spots = [float(v) for v in st["legs"]] if party else [float(st["legs"][0])]
        if not party or scene:
            for at in spots:
                beam = np.maximum(beam, wedge(down, at, half))
            beam *= under > 0.16
        if party and scene < 2:
            up = np.arctan2(st["u"], np.maximum(d, 1e-3))
            above = np.zeros(len(d), np.float32)
            for at in spots:
                above = np.maximum(above, wedge(up, at, half * 0.9))
            reach = d < 0.3 + 1.6 * since if since < 2 else 1.0
            beam = np.maximum(beam, above * (d > 0.16) * reach)
        power = float(pump * (act if party else 0.75 * act))
        rgb += np.outer(beam * st["front"] * power, c["beam"])
    if act < 0.6 and not party:  # the silver shaft, looking for the floor
        hurry = 1.0 + min(2.0, st["gone"] / 16)
        at = float(0.55 * np.sin(st["sway"] * 0.45 * hurry) + 0.15 * np.sin(st["sway"] * 1.7))
        shaft = wedge(down, at, 0.09) * (under > 0.14)
        rgb += np.outer(shaft * st["front"] * (0.9 * alive * (1 - act)), c["silver"])

    # --- the ramp falls open on the crowd's side, and its treads march out
    if parked:
        i, u = st["ramp"], np.abs(st["ramp_u"])
        wide = float(min(1.1, 0.15 + 1.1 * since))
        tread = (u * 4 - 1.0 * st["sway"]) % 1.0 < 0.62
        rgb[i] *= 0.15
        rgb[i] += np.outer((u < wide) * (0.15 + 0.85 * tread) * act * (0.75 + 0.35 * st["squash"]), c["gold"])

    # --- hoops off the hull on every snare
    if ear.snap and act > 0.3:
        st["hoops"] = st["hoops"][-1:] + [[0.0, alt]]
    for hoop in st["hoops"]:
        hoop[0] += beats
        age, start = hoop
        if age < 1.1:
            off = np.abs(np.abs(st["y"] - start) - 0.16 - 1.7 * age)
            rgb += np.outer((off < 0.07) * ((1.1 - age) * 0.8 * act), c["silver"])

    # --- the ship, on top of it all
    st["run"] += beats * (4.0 if act > 0.4 else 1.5)
    hull = np.clip((0.15 - np.abs(d)) * 16, 0, 1)
    if parked:
        hull[st["ramp"]] *= 0.0
    i = np.flatnonzero(hull)
    on = ((st["lap"][i] - np.floor(st["run"])) % 4 < 1.6).astype(np.float32)
    white = float(min(1.0, h.level * h.on * 1.1)) * act
    glow = alive * (0.55 + 0.45 * act) * hush
    bulbs = np.outer(on, c["bulb"] * (1 - white) + c["silver"] * white) + np.outer(0.45 * (1 - on), c["hull"])
    rgb[i] = rgb[i] * (1 - hull[i])[:, None] + bulbs * (hull[i] * glow * 1.15)[:, None]
    dome = np.clip(1 - (d - 0.15) / 0.30, 0, 1) * (d > 0.15) * (0.42 * glow)
    if not party or scene:
        rgb += np.outer(dome, c["hull"])
    if since < 1.5 and party:  # dust and light thrown up as she touches down
        blast = np.clip(1 - np.abs(st["y"] + 1 - 1.5 * since) / 0.35, 0, 1) * (1 - since / 1.5)
        rgb += np.outer(blast, c["gold"])
