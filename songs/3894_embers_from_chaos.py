"""The firework stall and one stray spark. Paper-wrapped tubes in brick red and dull jade get stacked on the front
rails, fuses showing, while a single orange crumb drifts down among them and winks at each note. The growling bass is
the stallholder's boot, stamping the dark down hard where the crumb was a moment ago, always one behind. When the
music swells the bottom box goes and takes the rest with it: sideways rockets out of the boxes on the beat, white
bangs inside white bangs on the snare, wheels screaming round the front corners. When it falls away, scraps of copper
and rose paper rock down over the bare black frame."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Embers From Chaos", "artist": "KOAN Sound", "bpm": 103.09, "seconds": 211}
SWATCHES = {"brick": "#d42a12", "jade": "#1f9a70", "spark": "#ff8a1e", "copper": "#d86a28", "rose": "#ff4f7c", "white": "#fff3dc"}
BOXES = 7   # on each side of the front
ROCKETS, SCRAPS = 6, 12


def setup(cube):
    g = Place(cube)
    axis = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1)
    x, y = np.clip(g.x, -1, 1), np.clip(g.y, -1, 1)
    face = np.flatnonzero((g.z > 0.6) & (axis != 2) | (g.z > 0.85))
    # Once round the front square: floor 0-1, right post 1-2, top 2-3, left post 3-4
    flat = np.abs(x) < np.abs(y)
    q = np.where(flat, np.where(y < 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (y + 1) / 2, 3 + (1 - y) / 2)) % 4
    q = q[face].astype(np.float32)
    cell = np.minimum((q * BOXES).astype(np.int64), 4 * BOXES - 1)
    mid = (np.arange(4 * BOXES) + 0.5) / BOXES
    height = np.select([mid < 1, mid < 2, mid < 3], [0 * mid, mid - 1, 0 * mid + 1], 4 - mid)
    rng = cube.rng
    # Wheels: how far along a curved arm each light is, about the two top and two bottom front corners
    hubs = []
    for cx, cy in ((-1, 1), (1, -1), (1, 1), (-1, -1)):
        dx, dy = x[face] - cx, y[face] - cy
        hubs.append((np.hypot(dx, dy).astype(np.float32), (np.arctan2(dy, dx) / TAU).astype(np.float32)))
    return {"hero": Hero("bass"), "score": Score(fade=False), "xyz": np.asarray(cube.xyz, np.float32), "face": face,
            "q": q, "cell": cell, "within": (q * BOXES - cell).astype(np.float32), "lane": g.lane[face].astype(np.float32),
            "grain": g.grain[face], "order": np.argsort(height + 0.001 * mid), "hubs": hubs,
            "skew": (0.10 * (g.lane[face] - 0.5)).astype(np.float32),
            "red": np.arange(4 * BOXES) * 5 % 3 != 0, "stock": np.zeros(4 * BOXES), "goal": np.zeros(4 * BOXES),
            "rockets": [], "shells": [], "crumb": 1.9, "trail": 1.7, "boot": [0.0, 9.0], "wink": 0.0, "side": 1,
            "short": 0.0, "long": 0.0, "peak": 0.0, "wait": 0.0, "bangs": 0, "since": 99.0, "spin": 0.0, "whirl": 0.0,
            "fall": rng.random(SCRAPS), "slot": rng.random(SCRAPS), "speed": 0.6 + 0.6 * rng.random(SCRAPS), "quiet": 0.0, "busy": False}


def fire(st, rng, many, start=None):
    """Set off this many boxes that are in stock. Each one leaves a gap and a rocket going sideways."""
    ready = np.flatnonzero(st["goal"] > 0.5)
    for _ in range(many):
        if start is None and len(ready):
            i = int(rng.choice(ready))
            st["goal"][i] = 0.0
            at = (i + 0.5) / BOXES
        else:
            at = start if start is not None else 4 * rng.random()
        st["side"] = -st["side"]
        st["rockets"] = st["rockets"][-(ROCKETS - 1):] + [[0.0, at, st["side"] * (0.75 + 0.6 * rng.random())]]


def bang(st, rng, big=1.0, at=None):
    """A white shell on the front with another inside it."""
    if at is None:
        edge = rng.choice([-1.0, 1.0])
        at = (edge * 1.25, 1.1 * rng.uniform(-1, 1), 1.25) if rng.random() < 0.5 else (1.1 * rng.uniform(-1, 1), edge * 1.25, 1.25)
    at = np.array(at, np.float32)
    st["shells"] = st["shells"][-3:] + [[0.0, at, big, "white"], [-0.45, at, 0.8 * big, "rose"]]


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    way = -1 if f.reverse else 1
    q = st["q"]
    if f.discontinuity:
        st["rockets"], st["shells"] = [], []
        st.update(short=0.0, long=0.0, wait=0.0, since=99.0, whirl=0.0)

    # --- has it swelled? The song's own loudness against what it has been lately
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.2 * f.energy
    st["short"] += (loud - st["short"]) * (1 - np.exp(-beats / 2))
    st["long"] += (loud - st["long"]) * (1 - np.exp(-beats / 20))
    st["peak"] = max(st["long"], st["peak"] * np.exp(-beats / 500))
    st["wait"] = max(0.0, st["wait"] - beats)
    st["since"] = min(99.0, st["since"] + beats)
    swell = st["short"] > 1.22 * st["long"] and st["short"] > 0.095 and st["wait"] <= 0
    if ear.beat and (swell or s.drop):
        st["wait"], st["since"] = 32.0, 0.0
        st["bangs"] += 1
        st["goal"][:] = 1.0
        st["stock"][:] = 1.0
        bang(st, rng, 1.7, (0.0, -1.25, 1.25))
        for k in range(4):
            fire(st, rng, 1, start=0.3 + 0.13 * k)
    lit = st["bangs"] > 0
    busy = lit and st["short"] > (0.42 if st["busy"] else 0.52) * st["peak"]
    st["busy"] = busy
    act = st["bangs"] % 3
    st["quiet"] += ((lit and not busy) - st["quiet"]) * (1 - np.exp(-beats / 2))

    # --- hits
    if ear.beat:
        shelf = st["order"][:15] if busy else st["order"]  # in the thick of it only the bottom shelves get filled
        gone = shelf[st["goal"][shelf] < 0.5]
        st["goal"][gone[:3 if busy else 1 if not lit else 0]] = 1.0  # somebody keeps stacking
        if busy:
            fire(st, rng, 3 if act == 1 else 2)
    elif ear.kick and busy and act == 1:
        fire(st, rng, 1)
    if ear.snap and busy:
        bang(st, rng, 1.3 if act == 2 else 1.0)
        st["whirl"] = 1.0
    if h.note:
        st["wink"] = 1.0
        st["boot"] = [st["trail"], 0.0]
        st["trail"] = st["crumb"]
    if st["since"] < 3:  # the bottom box goes and the rest go after it, up both posts and over the top
        far = np.abs((np.arange(4 * BOXES) + 0.5) / BOXES - 0.5)
        st["goal"][np.minimum(far, 4 - far) < st["since"] * 1.1] = 0.0
    st["wink"] *= np.exp(-beats / 0.5)
    st["whirl"] *= np.exp(-beats / 2.5)
    st["boot"][1] += beats
    st["stock"] += (st["goal"] - st["stock"]) * (1 - np.exp(-beats / 0.10))
    st["crumb"] = (st["crumb"] - way * beats * (0.10 + 0.05 * np.sin(TAU * s.ear.beats / 8))) % 4
    st["spin"] += way * beats * (0.55 + 0.35 * h.level)

    face = np.zeros((len(q), 3), np.float32)
    # --- the stall
    stock = st["stock"][st["cell"]].astype(np.float32)
    if stock.max() > 0.02:
        w = st["within"]
        paper = (w > 0.10) & (w < 0.74)
        fuse = (w > 0.78) & (w < 0.88)
        red = st["red"][st["cell"]]
        glow = (0.30 + 0.22 * ear.thump + 0.15 * h.level) * alive * stock * (1.0 if not busy else 0.85)
        face += (paper * red * glow)[:, None] * c["brick"] + (paper * ~red * glow)[:, None] * c["jade"]
        face += (fuse * stock * alive * (0.18 + 0.5 * st["wink"]))[:, None] * c["spark"]
    # --- the boot: a hard black patch with dust squeezed out at its sides
    where, age = st["boot"]
    if age < 1.5:
        off = np.abs((q - where + 2) % 4 - 2)
        half = 0.26 if not busy else 0.34
        face *= 1 - (off < half)[:, None] * float(np.clip(2.5 - 2 * age, 0, 1))
        dust = (off > half) & (off < half + 0.05 + 0.22 * min(1.0, age * 3)) & (st["grain"] > 0.35 + 0.4 * age)
        face += (dust * np.exp(-age / 0.45) * alive * 0.9)[:, None] * c["copper"]
    # --- wheels on two opposite corners, then the other two
    if busy and (act == 2 or st["whirl"] > 0.05):
        power = max(st["whirl"], 0.75 if act == 2 else 0.0)
        pair = ear.beats // 16 % 2 * 2 if act == 2 else 0
        for i in (pair, pair + 1):
            r, turn = st["hubs"][i]
            arm = (turn + (1 if i % 2 else -1) * st["spin"] + r * 0.9) * 4 % 1.0
            jet = (arm < 0.42) & (r < 0.25 + 1.05 * power) & (st["grain"] > 0.35 * r)
            face += (jet * power * alive * (1 - 0.45 * r))[:, None] * (c["white"] if i % 2 else c["spark"])
    # --- rockets
    white, spark = np.zeros((2, len(q)), np.float32)
    for rocket in st["rockets"]:
        rocket[0] += beats
        age, start, speed = rocket
        travel = abs(speed) * (1.6 * age + 0.3 * age**2)
        behind = (travel - ((q - start) * np.sign(speed)) % 4)
        head = (behind > 0) & (behind < 0.09)
        tail = (behind >= 0.09) & (behind < 0.75) & (st["grain"] > behind * 1.1)
        fade = max(0.0, 1 - age / 1.7)
        white += head * (min(1.0, 2 * fade) * alive * 1.2)
        spark += tail * (0.9 - 0.7 * behind) * (fade * alive)
    st["rockets"] = [r for r in st["rockets"] if r[0] < 1.7]
    face += white[:, None] * c["white"] + spark[:, None] * c["spark"]
    # --- scraps of burning paper rock down the two front posts and settle along the floor
    if st["quiet"] > 0.05:
        paper = {"rose": np.zeros(len(q), np.float32), "copper": np.zeros(len(q), np.float32)}
        st["fall"] = st["fall"] + beats * 0.055 * st["speed"]
        for i in range(SCRAPS):
            down = st["fall"][i] % 1.0
            rock = np.sin(TAU * (st["fall"][i] * 5 + st["slot"][i]))
            along = 1.9 * down ** (1 + 0.1 * rock) + 0.04 * rock  # over the top, down a post, then in along the floor
            at = 2.5 - along if i % 2 else 2.5 + along
            off = np.abs((q + st["skew"] * 2 * rock - at + 2) % 4 - 2)
            paper["rose" if i % 3 == 0 else "copper"] += (off < 0.08) * float(st["quiet"] * alive * (0.55 + 0.45 * abs(rock)) * min(1.0, 5 * (1 - down)))
        for tint, much in paper.items():
            face += much[:, None] * c[tint]
    # --- the crumb, always the clearest thing there is
    off = np.abs((q - st["crumb"] + 2) % 4 - 2)
    crumb = (off < 0.06 + 0.07 * st["wink"]) * (0.7 + 0.6 * st["wink"]) * (1 if not busy else 0.8)
    face += (crumb * alive)[:, None] * (c["spark"] * (1 - 0.5 * st["wink"]) + c["white"] * 0.5 * st["wink"])
    rgb[st["face"]] += face

    # --- bangs inside bangs, right through the frame
    for shell in st["shells"]:
        shell[0] += beats
        age, at, big, tint = shell
        if age <= 0:
            continue
        gap = st["xyz"] - at
        r = np.sqrt(np.einsum("ij,ij->i", gap, gap))
        size = big * 1.5 * age ** 0.7
        ring = np.abs(r - size) < 0.10 + 0.07 * big
        rgb += (ring * alive * max(0.0, 1 - age / 1.6) * 1.15)[:, None] * c[tint]
    st["shells"] = [v for v in st["shells"] if v[0] < 1.6]
    rgb *= s.light
