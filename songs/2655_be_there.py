"""Be There: a heart in a picnic box, and the strangers who get it across the country in one night.

The frame is a map at night in deep navy. One steady rose glow rides along the front of it, never
hurrying, and the four corners there are traffic lights: red, until the one ahead goes green just before the
glow gets there. Each corner is a handover, a white flash and straight on. Round it the traffic
changes every eight bars: a van's road markings rushing under, a plane's wings banking up through the cube,
motorbike headlamps tearing up the posts, a helicopter's rotor turning over the roof. A silver strip on
the front left post is the time left. At the drop the glow is set down in the middle of the floor, waits one
awful beat in the dark, and kicks: lub-dub, thick rose rings running out to every corner that carried it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Be There - Original Mix", "artist": "Hamilton", "bpm": 174, "seconds": 275}
SWATCHES = {"rose": "#ff2a62", "blush": "#ff9a8c", "navy": "#1230b0", "road": "#7fb0ff",
            "silver": "#dfe8f4", "go": "#08ff70", "stop": "#ff2408", "white": "#ffffff"}
WAY = (1, 5, 7, 3, 1, 3, 7, 5)          # the corners of the front, there and back again
FLOOR = np.array([0.0, -1.3, 1.3], np.float32)
CEIL = np.array([0.0, 1.3, 1.3], np.float32)


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "lane", "around"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    strip = at.post & (at.x < 0) & (at.z > 0)
    runs = np.unique(at.run[strip & (np.abs(at.y) < 0.3)])
    along = np.where(np.abs(at.x) < np.abs(at.z), at.x, at.z)
    return {"hero": Hero("voice", 300, 900), "score": Score(), "at": at,
            "xyz": np.asarray(cube.xyz, np.float32), "corners": np.asarray(cube.corner_xyz, np.float32),
            "strip": strip & np.isin(at.run, runs[::2]), "along": along.astype(np.float32),
            "far": np.where(at.z > -0.8, 1.0, 0.6).astype(np.float32),
            "leg": 0, "gone": 0.0, "flash": np.zeros(8), "green": np.zeros(8), "rings": [], "n": 0,
            "road": 0.0, "kick": 0.0, "snap": 0.0, "side": 0, "bass": 0.0, "clock": 0.0, "dub": 0.0,
            "warm": np.zeros(8), "waiting": False, "where": FLOOR}


def render(f, rgb):
    st, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, beats, y = s.ear, f.dt / s.span, at.y
    if f.discontinuity:
        st["rings"].clear()
        st["warm"][:] = 0
        st["waiting"] = False
    alive = 0.4 + 0.6 * min(1.0, 3 * f.energy)
    held = 0.2 + 0.8 * np.clip((s.togo - 1) / 12, 0, 1)
    home = s.storm > 0.7 and s.drops > 0          # the heart has arrived
    go = s.drive * held

    # --- what the drums do ---
    st["kick"] *= np.exp(-beats / 0.45)
    st["snap"] *= np.exp(-beats / 0.6)
    st["flash"] *= np.exp(-beats / 0.8)
    st["warm"] *= np.exp(-beats / 0.7)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-beats / 0.3))
    beat = False
    if s.drop:
        st["rings"], st["n"], st["waiting"], st["dub"] = [], 0, True, 0.0
    if st["waiting"] and s.since > 0.9:
        st["waiting"], beat = False, True
    elif ear.beat and not st["waiting"]:
        beat = s.since > 1.5
    if beat:
        st["n"] += 1
        st["kick"] = 1.0
        if st["n"] % 2 == 0:
            st["snap"], st["side"] = 1.0, 1 - st["side"]
    n = st["n"]
    act = s.scene if home else s.opened // 32

    # --- the glow goes on: an edge every four beats ---
    st["gone"] += beats / 4
    if st["gone"] >= 1:
        st["gone"] %= 1.0
        st["leg"] = (st["leg"] + 1) % 8
        st["flash"][WAY[st["leg"]]] = 1.0
    a, b = WAY[st["leg"]], WAY[(st["leg"] + 1) % 8]
    glow = st["corners"][a] + (st["corners"][b] - st["corners"][a]) * st["gone"]
    if home:
        glow = FLOOR

    # --- the map ---
    lanes = at.lane < (0.06 if home else 0.12 + 0.14 * st["bass"] * go)
    rgb += c["navy"] * (lanes * (0.26 + 0.35 * st["bass"] * go) * st["far"] * alive * held)[:, None]

    if not home:
        # --- traffic, a different kind every eight bars ---
        st["road"] += beats * (0.35 + 0.8 * st["kick"])
        kinds = [act % 4] if not s.drops else [act % 4, (act + 2) % 4]
        for kind in kinds if go > 0.05 else ():
            if kind == 0:         # the van: road markings rushing under it, faster on every kick
                mark = ((st["along"] * 1.5 - st["road"] * np.where(y < 0, 1, -1)) % 1.0) < 0.30
                rgb += c["road"] * (mark * ~at.post * (0.45 + 0.5 * st["kick"]) * go * st["far"])[:, None]
            elif kind == 1:       # the plane: wings banking as it climbs through
                climb = (st["road"] / 6) % 1.0
                bank = 0.55 * np.sin(st["road"] * 0.9)
                p = turned(st["xyz"], roll=bank, pitch=0.15, at=(0, -1.6 + 3.2 * climb, 0))
                wing = np.clip((0.20 + 0.12 * st["kick"] - np.abs(p[:, 1])) * 18, 0, 1)
                trail = np.clip(1 + p[:, 1] / 1.1, 0, 1) * (p[:, 1] < 0) * (at.lane < 0.5)
                rgb += c["silver"] * (wing * 0.9 * go)[:, None]
                rgb += c["road"] * (trail * 0.45 * go)[:, None]
            elif kind == 2:       # the motorbike: headlamps up the posts, tail lights down the sides
                run = min(1.0, 1.25 * (1 - st["kick"])) * 2.4 - 1.2
                here = np.where(at.x * at.z > 0, 1, 0) == n % 2
                lamp = at.post * here * np.clip((run - y) * 20, 0, 1) * np.clip(1 - (run - y) / 1.5, 0, 1)
                rgb += c["road"] * (lamp * 1.1 * go)[:, None]
                tail = ~at.post & (np.abs(at.z) < 0.84) & (at.x * (2 * (n % 2) - 1) > 0)
                rgb += c["stop"] * (tail * st["kick"] * 0.8 * go)[:, None]
            else:                 # the helicopter: rotor over the roof, a searchlight below
                turn = (at.around * 2 - st["road"] / 3) % 1.0
                rgb += c["silver"] * ((y > 0.84) * np.clip(1 - turn / 0.42, 0, 1) * go)[:, None]
                aim = 0.95 * np.sin(st["road"] * 0.7)
                beam = np.abs(at.x - aim * (1 - y) / 2) < 0.16 + 0.22 * (1 - y) / 2
                rgb += c["road"] * (beam * (y < 0.84) * (at.z > 0) * (0.55 + 0.4 * st["kick"]) * go)[:, None]

        # --- the corners are traffic lights ---
        st["green"] += ((np.arange(8) == b) * (st["gone"] > 0.45) - st["green"]) * (1 - np.exp(-beats / 0.12))
        snap = np.zeros(8)
        snap[[1, 7] if st["side"] else [3, 5]] = st["snap"]
        red = (0.22 + 0.75 * snap * go) * (1 - st["green"]) * alive * held
        rgb[at.corner] *= 0.2
        shown = at.corner * (at.z > 0)
        rgb += c["stop"] * (shown * red[at.near])[:, None]
        rgb += c["go"] * (shown * st["green"][at.near] * 0.85 * alive * held)[:, None]

        # --- the time left ---
        st["clock"] += beats
        left = s.togo / 32 if s.togo < 32 else 1 - (st["clock"] / 64) % 1.0
        rgb += c["silver"] * (st["strip"] * (y < 2 * left - 1) * 0.55 * alive)[:, None]
    else:
        # --- it beats ---
        if beat:
            third = s.scene % 3
            where = (FLOOR, CEIL if n % 2 == 0 else FLOOR, st["corners"][WAY[n % 4]])[third]
            if s.drops > 1 and third == 0:
                where = CEIL if n % 4 > 1 else FLOOR
            st["rings"] = st["rings"][-3:] + [[0.0, where, 1.0]]
            st["dub"], st["where"] = 0.34, where
        elif st["dub"] > 0:
            st["dub"] -= beats
            if st["dub"] <= 0:
                st["rings"] = st["rings"][-3:] + [[0.0, st["where"], 0.55]]
        for ring in st["rings"]:
            ring[0] += beats
            size = 2.1 * ring[0] ** 0.85
            if size > 3.9:
                continue
            d = st["xyz"] - ring[1]
            gap = np.sqrt(np.einsum("ij,ij->i", d, d)) - size
            wide = 0.20 * ring[2] + 0.07
            much = np.clip((wide - np.abs(gap)) * 14, 0, 1) * ring[2] * (1 - 0.13 * size)
            rgb += (c["rose"] * 1.15 + c["blush"] * 0.35) * much[:, None]
            reach = np.linalg.norm(st["corners"] - ring[1], axis=1)
            st["warm"][np.abs(reach - size) < 0.25] = 1.0
        rgb += c["blush"] * (at.corner * st["warm"][at.near] * 0.55)[:, None]
        if st["waiting"]:
            rgb *= 0.0

    rgb *= s.light
    rgb += c["white"] * (at.corner * st["flash"][at.near] * (0.9 if not home else 0) * s.hero_light * alive)[:, None]

    # --- the glow itself, warmer when somebody sings ---
    d = st["xyz"] - glow
    gap = np.sqrt(np.einsum("ij,ij->i", d, d))
    size = 0.34 + 0.14 * h.shine + 0.16 * st["kick"] * (0.4 + 0.6 * home) + (0.12 if s.drops else 0)
    core = np.clip((size - gap) * 12, 0, 1)
    halo = np.clip(1 - gap / (size * 2.1), 0, 1) ** 2 * 0.5
    rgb *= (1 - 0.9 * core)[:, None]
    light = max(s.hero_light, 0.35) * (0.7 + 0.3 * alive)
    rgb += c["rose"] * ((core + halo) * light)[:, None]
    rgb += c["blush"] * (np.clip((size * 0.5 - gap) * 14, 0, 1) * 0.6 * light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
