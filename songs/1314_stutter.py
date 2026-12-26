"""An outboard motor that won't start. A cord of light is yanked out of the front corner and snaps back, and
behind it a toothed flywheel coughs a quarter turn in dirty orange, shudders and dies in grey smoke. Each
pull catches a few more teeth. The drop fires it: hard white propeller blades with a burning edge spin across
the front, twisted through the depth of the cube, shaking sideways and freezing whenever the bass cuts out.
The second drop is twin motors turning against each other in green spray, and in the third the shaft tears
loose, runs red hot and keeps throwing itself into reverse.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Stutter - Original Mix", "artist": "Mefjus/Misanthrop", "bpm": 172, "seconds": 312}
SWATCHES = {"blade": "#fff6e6", "oil": "#ff5a08", "smoke": "#5d6670", "cord": "#ffd9a0", "spray": "#00d49a",
            "hot": "#ff1206"}
TURN = 2 * np.pi


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    # Along the front from the bottom right corner: 1 is the top right, 2 the top left, 3 the bottom left
    ax, ay = np.abs(x), np.abs(y)
    along = np.where((x > 0) & (ax >= ay), (y + 1.3) / 2.6,
                     np.where((y > 0) & (ay > ax), 1 + (1.3 - x) / 2.6,
                              np.where((x <= 0) & (ax >= ay), 2 + (1.3 - y) / 2.6, 3 + (x + 1.3) / 2.6)))
    return {"hero": Hero("bass"), "score": Score(), "x": x, "y": y, "z": z,
            "front": (z > 0.9).astype(np.float32), "depth": (1.3 - z) * 0.07,
            "along": np.clip(along, 0, 4).astype(np.float32), "corner": at.corner.astype(np.float32),
            "lane": at.lane.astype(np.float32), "half": np.where(x > 0, 1.0, -1.0).astype(np.float32),
            "clock": 0.0, "pull": 9.0, "tries": 0, "wheel": 0.0, "goal": 0.0, "heat": 0.0, "rot": 0.0,
            "throttle": 0.0, "fired": 0.0, "kick": 0.0, "snare": 0.0, "count": 0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(pull=9.0, tries=0, heat=0.0, fired=0.0, throttle=0.0, kick=0.0, snare=0.0, count=0)
    st["clock"] += beats
    clock, drive, front = st["clock"], s.drive, st["front"]
    alive = min(1.0, 4 * f.energy)
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.45)
    st["snare"] = 1.0 if ear.snap and not ear.kick else st["snare"] * np.exp(-beats / 0.4)
    kick, snare = st["kick"], st["snare"]
    if s.drop:
        st["fired"], st["throttle"] = 1.0, 1.0
    running = s.storm > 0.5 and (s.drops or drive > 0.8)
    st["fired"] += (float(running) - st["fired"]) * (1 - np.exp(-beats / (0.5 if running else 3.0)))
    fired = st["fired"]
    act = int(s.scene) % 4
    hold = np.clip(s.togo / 8, 0.12, 1.0) if s.togo < 8 else 1.0  # it chokes before it catches

    # --- pulling the cord: every eight beats when it's quiet, on the snare when the drums are in
    st["pull"] += beats
    st["count"] += ear.beat
    if st["pull"] > 1.4 and (ear.snap and drive > 0.5 or st["pull"] >= 8):
        st["pull"], st["heat"] = 0.0, 1.0
        st["tries"] += 1
        st["goal"] += 0.25
    if ear.kick and drive > 0.4:
        st["goal"] += 0.125
        st["heat"] = max(st["heat"], 0.85)
    st["wheel"] += (st["goal"] - st["wheel"]) * (1 - np.exp(-beats / 0.22))
    st["heat"] *= np.exp(-beats / (1.6 + 2.5 * drive))
    pull = st["pull"]
    cold = 1 - fired
    if cold > 0.02:
        shudder = 0.03 * np.sin(TURN * 3 * pull) * np.exp(-pull / 1.2)
        teeth = 2 + min(3, st["tries"] // 4)
        bite = (0.2 + 0.03 * min(3, st["tries"] // 4)) * (0.6 + 0.4 * hold) + 0.1 * kick * drive
        angle = np.arctan2(st["y"], st["x"]) / TURN
        gear = ((angle - st["wheel"] - shudder + st["depth"]) * teeth) % 1.0 < bite
        level = (0.13 + 0.87 * st["heat"]) * (0.35 + 0.65 * np.maximum(front, 0.75 * drive)) * hold * cold
        rgb += (gear * level)[:, None] * c["oil"]
        # Smoke climbs off it as it dies
        puff = np.sin(5 * st["y"] - 1.6 * clock + 9 * st["lane"]) + np.sin(3.1 * st["x"] + 2.3 * st["z"] + 0.7 * clock)
        smoke = np.clip(puff - 0.95, 0, 1) * (1 - gear) * (1 - 0.7 * st["heat"]) * (0.5 + 0.5 * front)
        rgb += (smoke * cold * hold * 0.8)[:, None] * c["smoke"]

    # --- running
    if fired > 0.02:
        # The bass is the fuel. Without it the blades stop dead and only their hot edge glows.
        want = 1.0 if h.on or ear.rumble > 0.55 else 0.0
        st["throttle"] += (want - st["throttle"]) * (1 - np.exp(-beats / (0.08 if want else 0.2)))
        gas = st["throttle"]
        mode = max(0, s.drops - 1) % 3
        way = -1 if mode == 2 and int(max(0, s.since) // 8) % 2 else 1
        st["rot"] += way * beats * (0.03 + (0.17 + 0.06 * h.level) * gas) * 3 / (3, 2, 3)[mode]
        rot = st["rot"]
        if act == 1:
            rot = np.floor(rot * 12) / 12  # it stutters round in jerks
        shake = (0.08 + 0.25 * kick + (0.2 if act == 3 else 0.0)) * gas * np.sign(np.sin(TURN * clock))
        if mode == 1:
            x, y, spin = st["x"] - st["half"] * 0.65 + shake * 0.5, st["y"], st["half"]
        elif mode == 2:
            x = st["x"] - 0.65 * np.sin(TURN * clock / 16) + shake
            y, spin = st["y"] - 0.5 * np.sin(TURN * clock / 8), 1.0
        else:
            x, y, spin = st["x"] + shake, st["y"], 1.0
        blades = (3, 2, 3)[mode]
        turn = (np.arctan2(y, x) / TURN * spin - rot + st["depth"] * (1 + act % 2)) * blades
        behind = (-turn if way > 0 else turn) % 1.0  # 0 at the leading edge
        wide = (0.19 + 0.07 * gas + 0.05 * snare) * (1, 0.7, 1)[mode]
        blade = behind < wide
        burn = np.clip(1 - (behind - wide) / 0.16, 0, 1) * ~blade
        near = 0.55 + 0.45 * front
        edge = c["hot"] if mode == 2 else c["oil"]
        dim = 0.5 if act == 2 else 1.0
        rgb += (blade * near * fired * dim * (0.35 + 0.65 * gas))[:, None] * c["blade"]
        rgb += (burn * near * fired * (0.3 + 0.6 * gas))[:, None] * edge
        # Backfire: the snare spits out of the corners the blade isn't on
        spit = st["corner"] * ~blade * snare * near * fired
        rgb += (spit * 0.9)[:, None] * edge
        if mode == 1:  # spray thrown up from the waterline by the kick
            top = -1.15 + 0.8 * kick + 0.2 * np.sin(4 * st["x"] + 3 * st["z"] + TURN * clock / 2)
            wet = np.clip((top - st["y"]) / 0.05, 0, 1) * ~blade
            rgb += (wet * front * fired * 0.8)[:, None] * c["spray"]

    # --- the cord itself, whipping round the front
    whip = fired > 0.5 and act == 2
    if whip:
        head = (clock / 2) % 1.0 * 4
        gap = (head - st["along"]) % 4
        line, grip = (gap < 1.3) * front, (gap < 0.3) * front
        power = 1.0
    else:
        far = 1.0 + 0.35 * min(5, st["tries"] // 4)
        out = far * (np.clip(pull / 0.3, 0, 1) if pull < 0.5 else np.exp(-(pull - 0.5) / 0.35))
        line = (st["along"] < out) * front
        grip = (np.abs(st["along"] - out) < 0.12) * front
        power = cold * hold * (1.0 if out > 0.04 else 0.0)
    rgb *= (1 - 0.8 * line * power)[:, None]
    rgb += (line * power * 0.7)[:, None] * c["cord"]
    rgb += (grip * power)[:, None] * c["blade"]
    rgb *= max(s.light, 0.0) * alive
