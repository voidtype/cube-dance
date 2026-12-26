"""Setting a stone. Four rose-gold claws stand open, one up each post, round an empty gap. A lump as
dull as gravel lowers in, and turn by turn the wheel cuts it: every half bar one more hard-edged
window flashes sea-green. The singer calls it and the claws bend in, tick by tick. When the weight
lands the claws bite, the stone catches the lamp and rocks in its seat: its facets swap on each kick,
and champagne slivers are thrown down the edges out of the corners.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Set The Vibe (feat. flowanastatia)", "artist": "Waeys", "bpm": 172.0, "seconds": 214}
SWATCHES = {"rose": "#ff6a4a", "gravel": "#5a6660", "sea": "#10e89a", "deep": "#00705c",
            "champagne": "#ffe2a6"}


def windows(count, twist):
    """Directions spread evenly round a stone: one flat face is cut across each."""
    i = np.arange(count) + 0.5
    y = 1 - 2 * i / count
    a = i * 2.39996 + twist
    r = np.sqrt(1 - y * y)
    return np.stack((r * np.cos(a), y, r * np.sin(a)), 1).astype(np.float32)


def setup(cube):
    at = Place(cube)
    ray = cube.xyz / np.linalg.norm(cube.xyz, axis=1, keepdims=True)
    # Along a claw: up its post, then in along the roof toward the middle
    post = (np.abs(at.x) > 0.8) & (np.abs(at.z) > 0.8)
    roof = (at.y > 0.8) & (np.abs(at.z) > 0.8)
    along = np.where(post, (at.y + 1) / 2, np.where(roof, 1 + (1 - np.abs(at.x)) / 2, 9.0))
    return {
        "hero": Hero("voice", 330, 1100), "score": Score(), "at": at,
        "ray": ray.astype(np.float32), "fine": windows(26, 0.4), "bold": windows(12, 1.1),
        "along": along.astype(np.float32), "claw": (at.x > 0) * 1 + (at.z < 0) * 2,
        "face": np.where(at.z > 0.55, 1.0, 0.6).astype(np.float32),
        "bent": np.zeros(4), "want": np.zeros(4), "next": 0, "cut": 0, "fresh": np.zeros(26), "tick": 0.0,
        "sunk": 0.0, "power": 0.0, "hit": 9.0, "yaw": 0.0, "rock": 0.0, "step": 0, "snares": 0,
        "slivers": [], "wide": 0.0,
        "set": False, "wait": 16, "now": 0.0, "usual": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["slivers"].clear(), st["bent"].fill(0), st["want"].fill(0), st["fresh"].fill(0)
        st.update(cut=0, sunk=0.0, power=0.0, hit=9.0, next=0, wide=0.0, set=False, wait=16, now=0.0, usual=0.0, step=0)

    def ease(name, to, over):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / over))

    alive = min(1.0, 3 * f.energy)
    # The stone isn't set until the track first leans in: a clear step up in loudness. Joined
    # partway through a song, a few bars of drums will do.
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else f.audio.level
    here = getattr(f.track, "elapsed", None) if f.track else None
    if here is not None and here < 8 * s.span:
        st["wait"] = 144
    ease("now", loud, 1.5)
    if st["usual"] == 0.0 or st["step"] < 6:
        st["usual"] = st["now"]
    leap = ear.beat and st["step"] > 12 and st["now"] > 1.28 * st["usual"] and s.drive > 0.5
    ease("usual", st["now"], 24.0)
    first = not st["set"] and (leap or s.drop)
    st["set"] = st["set"] or first or st["step"] >= st["wait"] and s.drive > 0.6
    ease("power", st["set"] * float(np.clip((max(s.drive, s.storm) - 0.45) / 0.35, 0, 1)), 0.6)
    st["hit"] += beats
    land = s.drop or first or st["set"] and ear.drop and st["hit"] > 24
    if land:
        st["hit"], st["power"] = 0.0, 1.0
        st["want"][:] = 1.0
    power = st["power"]
    calm = 1 - power
    # The lamp is hooded for the last three bars before the chorus
    hold = float(np.clip((s.togo - 0.5) / 12, 0.08, 1)) if s.togo < 13 and s.since > 20 else 1.0

    # --- cutting and turning ------------------------------------------------------------------
    st["fresh"] *= np.exp(-beats / 1.1)
    if ear.beat:
        st["step"] += 1
        if st["step"] % 2 == 0:                             # the wheel kisses the next face
            st["cut"] += 1
            st["fresh"][st["cut"] * 7 % 26] = 1.0
        st["rock"] = 1.0
    st["rock"] *= np.exp(-beats / 0.5)
    scene = st["step"] // 32 % 4
    wheel = {0: 0.0, 1: 0.55, 2: -0.18, 3: 0.12}[scene]
    st["yaw"] += beats * (0.03 + wheel * power * 0.6)
    sway = 0.30 * power * np.sin(np.pi * st["step"] / 2 + 1.6 * (1 - st["rock"]))
    turned_ray = turned(st["ray"], yaw=st["yaw"], roll=sway, pitch=0.12 * ear.rumble)
    faces = st["bold"] if scene == 2 else st["fine"]
    which = (turned_ray @ faces.T).argmax(axis=1)

    if calm > 0.01:                                         # rough, with a few clean windows in it
        ease("sunk", 1.0 if st["cut"] > 2 else 0.0, 5.0)
        level = 1.1 - 2.1 * st["sunk"]
        lump = (g.y > level) & (g.grain > 0.72)
        rgb += c["gravel"] * (lump * (0.34 + 0.25 * ear.thump) * calm * alive * hold)[:, None]
        new = st["fresh"][which % 26]
        done = (which * 11 + 3) % 26 < min(8, st["cut"] // 3)   # those already cut keep a glint
        rgb += c["sea"] * ((new > 0.10) * (0.25 + 0.75 * new) * st["face"] * calm * alive * hold)[:, None]
        rgb += c["deep"] * (done * (0.55 + 0.4 * h.level) * st["face"] * calm * alive * hold)[:, None]
    elif st["sunk"] < 1:
        st["sunk"] = 1.0

    if power > 0.01:                                        # it catches the lamp
        ease("wide", 0.10 if s.storm > 0.6 else 0.0, 1.0)
        count = len(faces)
        if scene == 3:                                      # row by row, from the point to the table
            order = np.floor((faces[:, 1] + 1) * 2.0)
            on = (order + st["step"]) % 4 < 1.5
        else:                                               # another handful on every kick
            on = (np.arange(count) * 5 + st["step"] * 7) % count < (0.25 + st["wide"]) * count
        flash = (np.arange(count) * 3 + st["snares"] * 5) % count < 0.09 * count
        lit, warm = on[which], flash[which]
        glow = (0.50 + 0.50 * ear.thump) * power * alive * hold
        rgb += c["sea"] * (lit * st["face"] * glow)[:, None]
        rgb += c["deep"] * (lit * (0.30 * power * alive * hold))[:, None]
        shine = ear.crack * power * alive * hold
        if shine > 0.05:
            rgb[warm] = rgb[warm] * (1 - shine) + c["champagne"] * shine
    if ear.snap:
        st["snares"] += 1

    # --- slivers ---------------------------------------------------------------------------------
    if land:
        st["slivers"] = [[0.0, k, 1.6] for k in range(8)]
    elif power > 0.4 and (ear.beat or ear.snap):
        pair = ((1, 7), (3, 5))[st["step"] % 2]             # front corners, one up and one down
        st["slivers"] = st["slivers"][-6:] + [[0.0, k, 1.0] for k in pair]
    for one in st["slivers"]:
        one[0] += beats * 1.15
        thin = (np.abs(g.gaps[:, one[1]] - one[0]) < 0.042 * one[2])
        rgb[thin] = c["champagne"] * (max(0.0, 1.05 - 0.75 * one[0]) * alive * hold)
    st["slivers"] = [one for one in st["slivers"] if one[0] < 1.35]
    rgb *= s.light

    # --- the claws, and the voice that closes them ---------------------------------------------
    if h.note and st["hit"] > 4:
        st["tick"] = 1.0
        k = st["next"] % 4
        if st["want"][k] > 0.95:                            # all shut: she eases one and it bites again
            st["bent"][k] = 0.55
        st["want"][k] = min(1.0, st["want"][k] + 0.5)
        st["next"] += 1
    if ear.beat and power < 0.3 and st["step"] % 32 == 0:
        st["want"][:] = 0.0                                 # opened for another look
    st["tick"] *= np.exp(-beats / 0.4)
    st["bent"] += (st["want"] - st["bent"]) * (1 - np.exp(-beats / 0.12))
    long = (0.38 + 0.97 * st["bent"])[st["claw"]]
    behind = long - st["along"]
    metal = alive * max(s.hero_light, 0.0) * (0.4 + 0.6 * hold)
    stem = (behind > 0) & (st["along"] < 5)
    # The stem steps back once the stone is lit, but the tip that holds it never does
    rgb[stem] = rgb[stem] * (0.10 + 0.90 * power) + c["rose"] * ((0.30 + 0.35 * h.level) * calm * metal)
    tip = stem & (behind < 0.15)
    rgb[tip] = c["rose"] * ((0.62 + 0.38 * max(h.level, st["tick"])) * metal)
    if st["hit"] < 1.5:                                     # the bite
        rgb[tip] = c["champagne"] * (metal * (1 - 0.4 * st["hit"]))
