"""A dryer vent in a machine room. Square blocks of lint are sucked up the four ducts and jam, a layer more every
four bars, knocked down by each beat and trembling back against a hard flat ceiling they can't get past. Rust and mint
leak into the grey, one more coloured block in each layer. A bright fan blade sweeps the floor's four edges. When the beat
goes the fan runs down and they slump into a heap. The drop reverses the fan: the blocks slam into the
ceiling, get squashed into thin blinding strips along it, then peel off and fall back out of line, all
rust and mint. After that the ducts fire in turn, the whole room is tipped over so they hit the floor, and half
go up while the other half go down.
The heap is only as bright as the room is loud: when the bass stops it goes grey and starts to smoulder, embers creeping
up through its seams and along the skirting, until the fan blows them out."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dirty Space 16 Bit Master Limiter 1", "artist": "", "bpm": 122, "seconds": 315}
SWATCHES = {"lint": "#8b8a94", "rust": "#ff4210", "mint": "#38ffb0", "steel": "#33405c", "blade": "#a9c8ff", "flash": "#fff4e0"}
ROOF, HALF = 0.985, 0.062


def setup(cube):
    x, y, z = cube.xyz.T
    up = cube.xyz01[:, 1].astype(np.float32)
    ducts, strips = [], [[], []]
    # Ducts in order round the room, and four strips of ceiling and of floor for each
    for p, (a, b) in enumerate(((-1, 1), (1, 1), (1, -1), (-1, -1))):
        across, deep = 1.3 - x * a, 1.3 - z * b             # metres in from this corner
        ducts.append(np.flatnonzero((across < 0.36) & (deep < 0.36)))
        for level, flat in enumerate((up > 0.88, up < 0.12)):
            for along, other in ((across, deep), (deep, across)):
                for lo, hi in ((0.02, 0.56), (0.70, 1.24)):
                    strips[level].append(np.flatnonzero(flat & (other < 0.36) & (along > lo) & (along < hi)))
    rng = cube.rng
    return {"growl": Hero("bass"), "score": Score(), "ducts": ducts, "strips": strips, "up": up, "kick": 0.0,
            "leak": np.array([[(p - k % 2) % 4 <= k for k in range(4)] for p in range(4)], float),
            "around": (np.arctan2(z, x) / (2 * np.pi) % 1).astype(np.float32),
            "floor": np.flatnonzero(up < 0.09), "roof": np.flatnonzero(up > 0.955),
            "h": np.tile(np.arange(4) * 0.14 + 0.09, (4, 1)), "from": np.zeros((4, 4)), "gone": np.full((4, 4), 9.0),
            "hold": 0.32 + 0.45 * rng.random((4, 4)), "land": 0.12 + 0.20 * np.arange(4) + 0.10 * rng.random((4, 4)),
            "weight": 0.35 + 0.35 * rng.random((4, 4)), "down": np.zeros((4, 4), bool),
            "fan": 0.0, "speed": 0.0, "count": 0, "shake": 0.0, "clock": 0.0, "colour": 0.0, "was": False, "power": 1.0, "ember": 0.0,
            "low": np.flatnonzero(up < 0.66), "spot": (np.floor(x / 0.13) * 0.37 + np.floor(z / 0.13) * 0.61 + np.floor(y / 0.09) * 0.23) % 1}


def render(f, rgb):
    st, c = f.state, f.colour
    growl = st["growl"]
    s = st["score"].follow(f, growl)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    playing = s.drive > 0.5 or s.drop
    if f.discontinuity:
        st["gone"][:] = 9.0
    free = (s.drops > 0 or s.opened > 160) and playing     # the fan is running backwards
    st["clock"] += beats
    st["shake"] = 1.0 if growl.note or ear.kick else st["shake"] * np.exp(-beats / 0.35)
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.28)
    st["colour"] += (free - st["colour"]) * (1 - np.exp(-beats / (0.05 if free else 3.0)))
    h, layer = st["h"], np.arange(4)

    if free:
        if s.drop or not st["was"]:
            st["count"] = 0
        scene = (int(s.scene) + 2 * (s.drops > 1)) % 4
        if ear.beat or s.drop or not st["was"]:              # the first slam comes at once
            n = st["count"]
            st["count"] += 1
            duct, lay = np.mgrid[0:4, 0:4]
            down = np.zeros((4, 4), bool)
            if scene == 1:
                fire = duct == n % 4                         # one duct after another
            elif scene == 3:
                fire = np.full((4, 4), n % 2 == 0)
                down = (duct + lay + n // 2) % 2 == 1        # half of them each way
            else:
                fire = np.full((4, 4), n % 2 == 0) if n % 8 < 6 else (duct % 2 == n % 2)
                down[:] = scene == 2                         # the room tipped over
            st["from"] = np.where(fire, h, st["from"])
            st["down"] = np.where(fire, down, st["down"])
            st["gone"] = np.where(fire, 0.0, st["gone"])
        else:
            st["gone"] = st["gone"] + beats
        gone, down = st["gone"], st["down"]
        end = np.where(down, 1 - ROOF, ROOF)
        rest = np.where(down, 1 - st["land"], st["land"])
        rise = np.clip(gone / 0.12, 0, 1)
        fall = np.clip(st["weight"] * np.maximum(gone - st["hold"], 0) ** 2 * 1.6, 0, 1)
        h = np.where(gone < st["hold"], st["from"] + (end - st["from"]) * rise, end + (rest - end) * fall)
        flat = np.where(gone < st["hold"], rise, np.exp(-np.maximum(gone - st["hold"], 0) / 0.16))
        shown = np.ones(4)
    else:
        st["gone"][:] = 9.0
        # Jammed under the ceiling, or in a heap when the fan stops
        jam = 0.92 - 0.145 * layer if playing else 0.07 + 0.135 * layer
        h = h + (jam - h) * (1 - np.exp(-beats / (0.7 + 0.25 * layer if playing else 1.6)))
        flat = np.zeros((4, 4))
        layers = min(4, 1 + s.opened // 16) if s.drops == 0 else 4
        shown = (layer < layers) * 1.0 if playing or s.opened else np.ones(4)
    st["h"], st["was"] = h, free
    tremble = 0.012 * np.sin(st["clock"] * (31 + 7 * layer) + 2.1 * np.arange(4)[:, None]) * (0.25 + st["shake"]) * playing
    push = -0.085 * st["kick"] * (0 if free else playing)      # each beat knocks them down

    # The fan on the floor. It turns the other way after the drop.
    goal = (-0.5 if free else 0.25) if playing else 0.0
    st["speed"] += (goal - st["speed"]) * (1 - np.exp(-beats / (0.3 if free else 3.0)))
    st["fan"] = (st["fan"] + st["speed"] * beats) % 1.0
    # With the fan off, the power comes and goes with the weight of the bass
    full = getattr(ear, "_full", 0.0)
    weight = min(1.1, getattr(ear, "_loud", 0.0) / full) if full > 1e-3 else 0.8
    want = 1.0 if playing else 0.25 + 1.5 * weight ** 2
    st["power"] += (want - st["power"]) * (1 - np.exp(-beats / 0.25))
    idx = st["floor"]
    blade = (st["around"][idx] * 2 - st["fan"]) % 1 < 0.26      # two blades, half a turn apart
    rgb[idx] += c["blade"] * (blade * (0.70 + 0.30 * ear.rumble if playing else 0.15) * alive)[:, None]
    # Left alone in the quiet, the heap smoulders: embers wander through it and along the floor
    quiet = 0.0 if playing else float(np.clip((0.45 - weight) / 0.2, 0, 1))
    st["ember"] += (quiet - st["ember"]) * (1 - np.exp(-beats / (2.5 if quiet > st["ember"] else 0.4)))
    # The ceiling, only a hard cold line
    rgb[st["roof"]] += c["steel"] * ((0.16 + 0.35 * st["shake"] * playing) * (1 - 0.8 * st["colour"]) * alive)
    rgb *= s.light * st["power"]

    if st["ember"] > 0.02:
        idx = st["low"]
        phase = (st["spot"][idx] - 1.6 * st["up"][idx] + st["clock"] / 16) % 1
        hot = np.clip(1 - phase / 0.42, 0, 1)                # a hard front with a cooling tail, rising slowly
        rgb[idx] += c["rust"] * (hot * (0.55 + 0.45 * growl.level) * st["ember"] * alive * s.light)[:, None]

    # The blocks
    level = alive * s.hero_light * st["power"]
    new = st["colour"]
    glow = (0.62 + 0.25 * growl.level + 0.13 * st["kick"] + new * (0.21 + 0.27 * growl.level)) if playing else 0.22 + 0.15 * growl.level
    for p, idx in enumerate(st["ducts"]):
        half = HALF * (1 + 0.35 * new) * (1 - 0.75 * flat[p])
        mid = np.clip(h[p] + tremble[p] + push, half, 1 - half)
        block = np.abs(st["up"][idx][:, None] - mid) < half
        tint = np.maximum(new, st["leak"][p] * playing)
        tones = np.stack([c["lint"] * (1 - tint[k]) + c["rust" if (p + k) % 2 else "mint"] * tint[k] for k in range(4)])
        tones = tones * (1 - 0.6 * flat[p][:, None]) + c["flash"] * (0.6 * flat[p][:, None])
        power = shown * glow * (1 + 0.6 * flat[p]) * level
        rgb[idx] += (block * power) @ tones.astype(np.float32)
        for k in range(4):                                   # squashed out along the ceiling
            q = flat[p, k]
            if q > 0.03:
                strip = st["strips"][int(st["down"][p, k])][4 * p + k]
                rgb[strip] += tones[k] * float(q * 0.95 * level)
