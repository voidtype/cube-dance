"""One stone stair worn hollow by the same feet. A cold granite step lies ruler straight across the
top of the frame, and every kick is a footfall in the same spot: an amber press that thuds outwards
from the middle of the front. Each one wears the stone a little, so the line opens in the middle, hangs
like a smile and slides down the front posts, and the voice polishes it to honey. At the drop eight
hundred years go by in a breath: a saffron stream of feet runs over it, the hollow falls right through
the floor, and sea-green light wells up out of the dent, finds its level and slops with the bass.
In the second drop the level tips from side to side, brimming over one front post and then the other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "7.-Mantra", "artist": "", "bpm": 172.0, "seconds": 228}
SWATCHES = {"granite": "#8fa9d8", "honey": "#ffb428", "foot": "#ff5a00", "well": "#10e8a8", "lip": "#d8fff0"}


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("voice", 250, 1200), "score": Score(), "at": at,
            "face": np.where(at.z > 0.7, 1.0, np.where(at.z < -0.7, 0.10, 0.16)).astype(np.float32),
            "chip": (0.55 + 0.45 * (np.sin(23 * at.x + 5 * at.lane) * np.sin(19 * at.z) > -0.2)).astype(np.float32),
            "side": np.where(at.z >= 0, 0.0, 0.5) + np.where(at.y >= 0, 0.0, 0.25),
            "rail": (np.abs(at.x) < 0.84) & (np.abs(at.z) > 0.7),
            "falls": [], "gleams": [], "worn": 0.0, "sunk": 0.0, "level": -1.3, "walk": 0.0, "tip": 0.0,
            "press": 0.0, "loud": 0.0, "usual": 0.0, "most": 1e-3, "flood": 99.0, "floods": 0, "power": 0.5, "lean": 1.0, "snare": 0.0}


def render(f, rgb):
    s_, c, dt = f.state, f.colour, f.dt
    h, g = s_["hero"], s_["at"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        s_["falls"].clear(), s_["gleams"].clear()
        s_.update(worn=0.0, sunk=0.0, level=-1.3, loud=0.0, usual=0.0, flood=99.0, floods=0)
    alive = min(1.0, 3 * f.energy)
    drive = s.drive

    def ease(name, to, up, down=None):  # times in beats
        s_[name] += (to - s_[name]) * (1 - np.exp(-beats / (up if to > s_[name] else down or up)))

    # This song grows by steps instead of stopping first, so hear when it suddenly gets heavier
    wave = f.audio.wave
    now = f.energy * 0.2 if wave is None or len(wave) < 32 else float(np.sqrt(np.square(wave).mean()))
    if s_["usual"] == 0.0:
        s_["loud"] = s_["usual"] = now
    s_["loud"] += (now - s_["loud"]) * (1 - np.exp(-beats / 1.5))
    s_["usual"] += (now - s_["usual"]) * (1 - np.exp(-beats / 20))
    s_["most"] = max(s_["loud"], s_["most"] * np.exp(-dt / 300))
    ease("power", float(np.clip(1.25 * s_["loud"] / s_["most"] - 0.15, 0, 1)), 1.0, 4.0)
    s_["flood"] += beats
    if s.drop or (ear.beat and s_["flood"] > 48 and s_["loud"] > 1.25 * s_["usual"] and s_["power"] > 0.55 and drive > 0.4):
        s_["flood"], s_["floods"], s_["level"] = 0.0, s_["floods"] + 1, -1.3
    rush = float(np.exp(-s_["flood"] / 8))

    # Every footfall takes a little stone away
    if ear.beat and drive > 0.4:
        s_["worn"] = min(2.3, s_["worn"] + 0.0085)
    if ear.kick:
        s_["falls"] = s_["falls"][-1:] + [[0.0, 0.5 + 0.5 * drive]]
        s_["press"] = 1.0
    s_["press"] *= np.exp(-beats / 0.5)
    if ear.snap:
        s_["snare"], s_["lean"] = 1.0, -s_["lean"]
    s_["snare"] *= np.exp(-beats / 0.6)
    ease("sunk", float(s_["flood"] < 24 or s_["power"] > 0.78) * (drive > 0.4), 1.0, 6.0)
    depth = max(s_["worn"], 2.45 * s_["sunk"]) + 0.10 * s_["press"] * drive
    x, y, z = g.x, g.y, g.z
    top = 0.97 - depth * (1 - 0.42 * x * x)  # the surface of the step

    # --- the stone: a thick line, its dent hanging lower and lower
    under = top - y
    thick = 0.24 + 0.22 * drive
    line = np.clip(under * 14 + 1, 0, 1) * np.clip((thick - under) * 9, 0, 1)
    floor = 0.10 * (y < -0.74) * s_["face"]  # the step below, always there
    stone = line * s_["face"] * s_["chip"] * (0.50 + 0.25 * s_["press"] * drive)
    rgb += c["granite"] * ((stone + floor * s_["chip"]) * alive)[:, None]

    # --- the light that wells up out of the dent
    deep = float(np.clip((depth - 1.25) / 0.8, 0, 1)) * drive
    ease("level", -1.3 + deep * (1.2 + 0.8 * ear.rumble + 0.5 * rush), 1.6, 3.0)
    ease("tip", s_["lean"] * (0.55 if s_["floods"] >= 2 or s.scene % 2 else 0.14), 0.8)
    water = s_["level"] + s_["tip"] * x + 0.05 * np.sin(4 * z + 3 * f.t)
    below = water - y
    if deep > 0.02:
        wet = np.clip(below * 9, 0, 1) * np.clip((y - top) * 6 + 1, 0, 1)
        rip = 0.55 + 0.45 * np.sin(9 * below - 2.0 * f.t)
        rgb *= (1 - 0.8 * wet * deep)[:, None]
        rgb += c["well"] * (wet * deep * s_["face"] * (0.30 + 0.35 * rip + 0.25 * ear.rumble))[:, None]
        rgb += c["lip"] * (np.clip(1.4 - np.abs(below) / 0.07, 0, 1) * deep * s_["face"] * 0.9)[:, None]

    # --- the feet that pour over it, faster as the song leans in
    s_["walk"] += beats * (0.5 + 0.5 * s_["sunk"])
    pour = max(0.0, drive - 0.25) * (0.35 + 0.65 * max(s_["power"] ** 2, rush))
    if pour > 0.02:
        tread = ((1.7 * x - s_["walk"] + s_["side"]) % 1.0) < 0.36 + 0.25 * rush
        rgb += c["foot"] * (tread * s_["rail"] * s_["face"] * pour * (0.55 + 0.45 * s_["press"]))[:, None]

    # --- the footfall itself, always in the same spot, thudding outwards over the front
    far = np.hypot(x, 0.75 * (y - 0.9)) + 0.8 * (1 - z)
    for one in s_["falls"]:
        one[0] += beats
        age = one[0]
        if age < 1.5:
            ring = np.clip(1.5 - np.abs(far - 0.1 - 1.5 * age) / 0.20, 0, 1)
            heel = np.clip((0.42 - far) * 8, 0, 1) * np.exp(-age / 0.45)
            rgb += c["foot"] * ((ring * np.exp(-age / 0.55) * 1.2 + heel * 1.4) * one[1] * alive)[:, None]
    # The snare is the other foot, coming down on one front post and then the other
    if s_["snare"] > 0.03:
        post = (x * s_["lean"] > 0.72) & (z > 0.7) & (y < 0.75)
        rgb += c["honey"] * (post * s_["snare"] * drive * 0.95 * np.clip((y + 1.1) * 1.5, 0.35, 1))[:, None]

    rgb *= (0.5 + 0.5 * s_["power"] + 0.35 * rush) * s.light  # as bright as the song is heavy
    # --- the voice polishes the hollow, from its middle outwards
    if h.note:
        s_["gleams"] = s_["gleams"][-1:] + [0.0]
    shine = np.clip((0.35 + 1.1 * h.level - np.abs(x)) * 4, 0, 1)
    glow = (np.clip(1.3 - np.abs(under - 0.08) / 0.16, 0, 1) * shine * h.shine
            + 0.8 * (y < -0.74) * (np.abs(x) < 0.1 + 0.6 * h.level) * h.shine * (depth < 1.7))
    for i, age in enumerate(s_["gleams"]):
        s_["gleams"][i] = age = age + beats
        if age < 2:
            glow = glow + np.clip(1.4 - np.abs(np.abs(x) - 0.8 * age) / 0.12, 0, 1) * (np.abs(under) < 0.35) * np.exp(-age)
    rgb += c["honey"] * (glow * s_["face"] * alive * s.hero_light * 1.1)[:, None]
