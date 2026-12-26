"""A night siege. The roof square is a dark indigo battlement, blocks and gaps. Each note of the tune looses one
burning arrow from the ground at the back: it shoots up a back post, slows as it tops the wall, tips over and falls
faster and faster until it sticks somewhere at the front, and burns there, small and orange. In the last dark beat
before a drop the whole volley is in the air at once, and on the drop it lands and every place it strikes burns, the
posts in tall flames. Then the kicks feed the fires by turns, volleys fall on the beat, and the fire runs along the
battlement. In every other siege the fires burn violet at the tips."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Nights On Fire (2024)", "artist": "Virtual Riot", "bpm": 178.0, "seconds": 186}
SWATCHES = {"flame": "#ff5a00", "tip": "#e01000", "gold": "#ffc850", "hot": "#fff4d8", "wall": "#2a1cc8",
            "witch": "#8a10ff"}
KNOBS = {"fire": Knob(1.0, 0.2, 1.5), "wall": Knob(1.0, 0, 1.5)}
PADS = {"loose": Pad("fire", "gold"), "burn": Pad("hold", "flame")}
# Corners an arrow passes, and how far along the last edge it sticks. It always starts on the ground at the back.
SHOTS = (((0, 2, 3, 1), 0.45), ((4, 6, 7, 3), 0.50), ((4, 6, 7, 5), 0.70), ((0, 2, 6, 7), 0.45),
         ((0, 2, 3, 1, 5), 0.35), ((4, 6, 2, 3), 0.55), ((4, 6, 7, 5, 1), 0.12), ((0, 2, 6, 4), 0.60),
         ((4, 6, 2, 0), 0.40), ((0, 2, 3, 1), 0.90))
N = len(SHOTS)
ALONG = (1, 3, 4, 5, 6)                        # the ones that stick in a level edge


def setup(cube):
    g = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    ways, fires = [], []
    for stops, last in SHOTS:
        pos = np.full(cube.n, 99.0, np.float32)
        for i, (a, b) in enumerate(zip(stops, stops[1:])):
            idx, along = cube.route(a, b)
            pos[idx] = np.minimum(pos[idx], along + i)
        end = len(stops) - 2 + last
        idx = np.argsort(pos, kind="stable")[:np.count_nonzero(pos <= end)]
        ways.append((idx, pos[idx], end))
        a, b = cube.corner_xyz[stops[-2]], cube.corner_xyz[stops[-1]]
        hit = (a + (b - a) * last) * 0.94
        off = xyz - hit.astype(np.float32)
        # How far fire has to go to reach a light: easily up, slowly sideways, hardly down
        climb = np.maximum(off[:, 1], 0) + 2.8 * np.maximum(np.hypot(off[:, 0], off[:, 2]) - 0.14, 0)
        climb += 5 * np.maximum(-off[:, 1] - 0.14, 0)
        idx = np.argsort(climb, kind="stable")[:np.count_nonzero(climb < 2.4)]
        fires.append((idx, climb[idx].astype(np.float32), (TAU * g.lane[idx]).astype(np.float32)))
    top = cube.xyz[:, 1] > 1.12
    s = np.where(np.abs(cube.xyz[:, 0]) > np.abs(cube.xyz[:, 2]), cube.xyz[:, 2], cube.xyz[:, 0])
    block = np.flatnonzero(top & (np.abs((s / 0.52) % 1.0 - 0.5) < 0.25))
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "ways": ways, "fires": fires, "block": block,
            "around": g.around[block].astype(np.float32), "stuck": np.zeros(N), "blaze": np.zeros(N),
            "flying": [], "next": 0, "since": 9.0, "group": 0, "volley": False, "run": 0.0, "wind": 0.0}


def loose(st, which, beats):
    if all(a[0] != which for a in st["flying"]):
        st["flying"].append([which, 0.0, beats])


def land(st, which, blaze):
    st["stuck"][which] = 1.0
    st["blaze"][which] = max(st["blaze"][which], blaze)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["flying"].clear()
        st["stuck"][:] = st["blaze"][:] = 0
        st["volley"] = False
    alive = min(1.0, 3.5 * f.energy)
    storm = float(np.clip((s.storm - 0.6) / 0.25, 0, 1)) if s.drops else 0.0
    st["wind"] += f.dt * 9
    st["since"] += beats
    scene = (s.scene + (s.drops > 1)) % 4 if storm > 0.4 else -1

    # --- who shoots ------------------------------------------------------------------------
    if s.drop:
        st["flying"].clear()
        for i in range(N):
            land(st, i, 0.22 if i in ALONG else 1.2)  # tall up the posts, low along the edges
        st["volley"], st["since"] = False, 0.0
    elif s.togo < 1.05 and storm < 0.5 and not st["volley"]:
        st["volley"] = True                    # all of them, to land on the drop
        st["flying"].clear()
        for i in range(N):
            loose(st, i, max(0.3, s.togo))
    elif f.pad["loose"].pressed:
        for i in range(N):
            loose(st, i, 1.0)
    elif scene == -1 and not st["volley"]:
        wait = 1.9 if s.drive > 0.5 else 2.9
        if alive > 0.15 and s.togo > 3 and st["since"] > wait and (h.note or ear.snap and st["since"] > wait + 1):
            st["since"] = 0.0
            loose(st, st["next"] % N, 1.5 if s.drive > 0.5 else 2.2)
            st["next"] += 3                    # 3 and 10 share nothing, so every place gets its turn
    elif scene in (1, 3) and s.since > 6 and ear.beat and ear.beats % 2 == 0:
        for i in range(3):
            loose(st, (st["next"] + 3 * i) % N, 0.95)
        st["next"] += 1
    if s.togo > 3 or s.drop:
        st["volley"] = False
    if scene in (0, 3) and s.since > 3 and ear.kick:
        st["group"] ^= 1                       # the kicks feed every other fire, by turns
        fed = st["blaze"][st["group"]::2]
        np.maximum(fed, 1.0 if scene == 0 else 0.7, out=fed)

    # --- fly and strike -----------------------------------------------------------------------
    for a in st["flying"]:
        a[1] += beats / a[2]
    for a in [a for a in st["flying"] if a[1] >= 1]:
        land(st, a[0], 1.0 if storm > 0.4 else 0.30)
    st["flying"] = [a for a in st["flying"] if a[1] < 1]
    st["stuck"] *= np.exp(-beats / (6.0 if storm > 0.4 else 14.0))
    st["blaze"] *= np.exp(-beats / (1.5 if s.since > 4 else 5.0))
    if f.pad["burn"].held:
        st["blaze"][:] = 1.0

    # --- the battlement ---------------------------------------------------------------------------
    block = st["block"]
    dark = (1 - storm) * alive * k["wall"] * (0.30 + 0.28 * ear.rumble * s.drive)
    glow = c["wall"] * np.full(len(block), dark, np.float32)[:, None]
    if scene == 2:                             # the fire runs along the wall, two fronts chasing
        st["run"] += beats / 8
        behind = (st["run"] - st["around"]) % 0.5 * 2
        burn = np.clip(1 - behind / 0.62, 0, 1) * storm
        glow += c["flame"] * (burn * (0.8 + 0.4 * ear.thump))[:, None]
        glow += c["hot"] * (np.clip(1 - behind / 0.12, 0, 1) * storm)[:, None]
        if ear.beat and ear.beats % 2 == 0:    # and sets off what is stuck below it
            land(st, ear.beats // 2 % N, 1.1)
            land(st, (ear.beats // 2 + 5) % N, 1.1)
    rgb[block] += glow

    # --- fires ---------------------------------------------------------------------------------------
    tip = c["witch"] if s.drops and s.drops % 2 == 0 else c["tip"]
    for i in range(N):
        life, blaze = float(st["stuck"][i]), float(st["blaze"][i])
        if life < 0.06 and blaze < 0.04:
            continue
        tall = 0.16 * min(1.0, 2.5 * life) + 1.45 * blaze * (0.75 + 0.35 * ear.rumble) + 0.05
        idx, climb, lane = st["fires"][i]
        n = int(np.searchsorted(climb, min(2.4, tall * 1.25)))
        idx, climb, lane = idx[:n], climb[:n], lane[:n]
        # Every strip has a tongue of its own, and bright licks run up it
        tongue = tall * (1 + 0.24 * np.sin(st["wind"] * 1.1 + lane * 3))
        up = climb / tongue
        body = np.clip((1 - up) / 0.05, 0, 1)
        lick = 0.72 + 0.28 * np.sin(climb * 11 - st["wind"] * 1.6 + lane)
        heat = np.clip(1 - 1.6 * up, 0, 1)[:, None]
        much = min(1.0, 0.45 + 0.6 * life + blaze) * alive * k["fire"]
        paint = tip + (c["flame"] - tip) * np.clip(2.4 * (1 - up), 0, 1)[:, None]
        paint = paint + (c["gold"] - paint) * heat * heat
        rgb[idx] = np.maximum(rgb[idx], paint * (body * lick * much)[:, None])
    # In the dark before a drop the fires go out, but the arrows can be seen
    rgb *= s.light

    # --- the arrows, last and brightest ------------------------------------------------------------------
    for which, q, _ in st["flying"]:
        idx, pos, end = st["ways"][which]
        head = end * (q + 0.115 * np.sin(TAU * q))  # hangs at the top, falls fast
        tail = 0.55 if storm < 0.4 else 0.40
        lo, hi = np.searchsorted(pos, (head - tail, head + 0.035))
        if hi <= lo:
            continue
        idx, behind = idx[lo:hi], head - pos[lo:hi]
        point = np.clip(1.5 - np.abs(behind - 0.02) / 0.055, 0, 1)
        trail = np.clip(1 - behind / tail, 0, 1) ** 2 * (behind > 0)
        show = max(alive, 0.6 * st["volley"])
        rgb[idx] *= (1 - 0.8 * point)[:, None]
        rgb[idx] += (c["hot"] * (point * 1.3)[:, None] + c["flame"] * (trail * 0.95)[:, None]) * show
    f.light("loose", c["gold"], 0.3 + 0.7 * min(1.0, len(st["flying"])))
    f.light("burn", c["flame"], 0.3 + 0.7 * min(1.0, float(st["blaze"].max())))
