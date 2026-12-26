"""A little hell, and it only takes up one corner. The braces of one bottom corner hold a whole red
nightclub: a coal floor that breathes with the bass, tiny horned shadows on the wall and sulphur strobes
on the snare. Red light leaks out under the door, a long way along the three edges from that corner, and
swells with every bass note. All round the far posts and the roof big sulphur eyes watch it, six pairs that
blink, shut and open somewhere else.
At the drop the hatch flies open. One lamp down in the corner throws horned shadows as tall as the posts
over the whole frame, and every bass note makes one of them jump. Later they turn into one giant, a
running parade and a slamming hatch, and from the second drop on they burn sulphur yellow at the edges.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Inferninho (Original Mix)", "artist": "Gunnar Stiller", "bpm": 125.8, "seconds": 383}
SWATCHES = {"red": "#ff1206", "blood": "#8c0010", "coal": "#ff5a08", "sulphur": "#ffe81a"}
DOOR = 5  # the corner hell is in


def setup(cube):
    x, y, z = cube.xyz.T
    # As the lamp sees it: how far round, and how high for how far away
    gone = np.hypot(1.36 - x, 1.36 - z)
    turn = np.arctan2(1.36 - z, 1.36 - x) / (np.pi / 2)
    rise = (y + 1.33) / np.maximum(gone, 0.2)
    club = np.asarray(cube.corner[DOOR])
    cx, cy, cz = cube.xyz[club].T
    ways = []
    for d in (4, 1, 2):
        idx, along = cube.route(DOOR, DOOR ^ d)
        out = along > 0.13
        ways.append((idx[out], along[out]))
    homes = []  # each pair of eyes has its own edge: the three far posts and the roof
    for a, b in ((1, 3), (3, 7), (4, 6), (6, 7), (0, 2), (2, 6)):
        idx, along = cube.route(a, b)
        homes.append((idx, along.astype(np.float32)))
    return {"hero": Hero("bass"), "score": Score(), "turn": turn.astype(np.float32), "rise": rise.astype(np.float32),
            "far": gone > 0.42, "floor": y < -1.0, "fade": np.clip(1.25 - 0.2 * gone, 0.4, 1).astype(np.float32),
            "club": club, "wall": (cx - cz) / 0.66 + 0.5, "high": (cy + 1.33) / 0.33,
            "brace": np.asarray(cube.diagonals)[club], "grain": cube.rng.random(len(club)), "ways": ways, "homes": homes, "leak": 0.0,
            "hatch": 0.0, "pump": 0.0, "flare": 0.0, "jump": np.zeros(5), "who": 0, "sway": 0.0, "side": 1.0, "giant": 0.5,
            "age": np.arange(6) * 2.6 + 0.5, "look": np.array([0.62, 0.35, 0.45, 0.6, 0.7, 0.4]),
            "run": 0.0, "rng": cube.rng, "strobe": 0}


def horned(u, wide):
    """How high a shadow reaches: shoulders, a head and two horns."""
    q = np.abs(u) / wide
    top = np.where(q < 0.28, 0.78, np.where(q < 0.62, 1.0, 0.55))
    return np.where(q < 1, top, 0.0)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["age"][:] = np.arange(6) * 2.6 + 0.5
        st["hatch"] = 0.0
        st["jump"][:] = 0.0
    alive = min(1.0, 4 * f.energy)
    st["flare"] = 1.0 if ear.beat else st["flare"] * np.exp(-beats / 0.6)
    st["pump"] = 1.0 if h.note else st["pump"] * np.exp(-beats / 0.45)
    st["jump"] *= np.exp(-beats / 0.5)
    if h.note:
        st["who"] = (st["who"] + 2) % 5
        st["jump"][st["who"]] = 1.0
    if ear.beat:
        st["side"] = -st["side"]
    if ear.snap:
        st["strobe"] += 1
    st["sway"] += (st["side"] - st["sway"]) * (1 - np.exp(-beats / 0.16))
    st["run"] += beats
    act = min(3, s.opened // 32) if not s.drops else 3
    scene = s.scene % 4 if s.drops else 0
    late = s.drops >= 2

    # --- the hatch, and what it throws over everything
    want = 1.0 if s.storm > 0.5 else 0.0
    st["hatch"] += (want - st["hatch"]) * (1 - np.exp(-beats / (0.12 if want else 0.8)))
    lid = 1.12 * st["hatch"]
    if scene == 3 and s.since > 4:  # it slams on every other beat
        lid *= 0.34 + 0.66 * np.clip(1.5 * (st["flare"] if ear.beats % 2 else 1 - st["flare"]), 0, 1)
    if lid > 0.03:
        u, e = st["turn"], st["rise"]
        if scene == 1:  # one giant, stepping from post to post
            step = (ear.beats // 4) % 4
            here = (0.03, 0.5, 0.97, 0.5)[step]
            st["giant"] += (here - st["giant"]) * (1 - np.exp(-beats / 0.35))
            shade = horned(u - st["giant"] - 0.02 * st["sway"], 0.27) * (0.95 + 0.22 * st["pump"])
        elif scene == 2:  # a parade, all running the same way
            way = -1 if late else 1
            q = (u - way * st["run"] / 12) % 0.2 - 0.1
            hop = 0.62 + 0.22 * np.abs(np.sin(np.pi * st["run"] / 2 + 9 * np.floor((u - way * st["run"] / 12) / 0.2)))
            shade = horned(q, 0.068) * hop
        else:
            shade = np.zeros_like(u)
            for k, mid in enumerate((0.03, 0.265, 0.5, 0.735, 0.97)):
                tall = (0.60, 0.78, 0.52, 0.84, 0.66)[k] + 0.34 * st["jump"][k]
                lean = 0.028 * st["sway"] * (1 if k % 2 else -1)
                shade = np.maximum(shade, horned(u - mid - lean * (0.4 + e), 0.085) * tall)
        lit = (e > shade) & (e < lid) & st["far"]
        glow = lit * st["fade"] * (0.85 + 0.4 * st["flare"]) * np.where(st["floor"], 0.55, 1.0)
        # Hot down by the coals, blood red high up
        warm = np.clip(1.1 - 1.5 * e, 0, 1)[:, None]
        rgb += (c["red"] * (1 - warm) + (0.55 * c["red"] + 0.45 * c["coal"]) * warm) * (glow * alive)[:, None]
        rim = lit & (e < shade + (0.24 if late else 0.045)) & (shade > 0.1)
        rgb[rim] = c["sulphur"] * ((0.9 if late else 0.5) * alive * (0.5 + 0.5 * st["flare"]))
        edge = (np.abs(e - lid) < 0.05) & st["far"] & (st["hatch"] < 0.97)  # the hatch's own edge as it opens
        rgb[edge] += c["sulphur"] * 0.9 * alive

    # --- the crack under the door: red light leaks, and eyes peep out
    shut = 1 - st["hatch"]
    if shut > 0.05:
        bass = max(st["pump"], 0.8 * h.level)
        st["leak"] += (bass - st["leak"]) * (1 - np.exp(-beats / (0.12 if bass > st["leak"] else 0.9)))
        reach = 0.36 + 0.05 * act + 0.30 * st["leak"]
        for j, (idx, along) in enumerate(st["ways"]):
            far = reach * (0.8 if j == 2 else 1.0)
            glow = (along < far) * (0.85 - 0.55 * along / far) * (0.32 + 0.40 * st["leak"])
            rgb[idx] = c["red"] * (glow * shut * alive)[:, None]
            if act >= 2 and s.drive > 0.4:
                bar = (st["run"] / 8 + j / 3) % 1.0  # out, a look round, and straight back in
                out = 0.2 + 0.6 * np.clip(np.floor(bar * 10) / 6, 0, 1) * (bar < 0.85)
                eye = (np.abs(np.abs(along - out) - 0.028) < 0.013) & (bar < 0.85)
                rgb[idx[eye]] += c["sulphur"] * (shut * alive)
    # six pairs of eyes, one shut at a time: when it opens again it's somewhere else on its edge
    age = st["age"]
    age += beats
    old = int(age.argmax())
    if age[old] > 15 and np.delete(age, old).min() > 1.2 and (h.note or ear.snap or age[old] > 18):
        age[old] = 0.0
        st["look"][old] = st["rng"].uniform(0.3, 0.7)
    for k, (idx, along) in enumerate(st["homes"]):
        open_ = np.clip(2.5 * age[k] - 1.2, 0, 1) * (age[k] % 5.3 > 0.22)
        if open_ * shut * alive < 0.02:
            continue
        gap = np.abs(along - st["look"][k])
        tall = 0.02 + 0.065 * open_  # the lids come apart
        eye = (gap > 0.03) & (gap < 0.03 + tall)
        rgb[idx[eye]] = c["sulphur"] * ((0.55 + 0.25 * st["leak"]) * open_ * shut * alive)
    rgb *= s.light

    # --- the club itself, always there and always the hottest thing: it follows the bass
    club, high = st["club"], st["high"]
    coal = high < 0.24
    ember = 0.35 + 0.65 * np.square(np.sin(3.1 * st["grain"] * 6 + st["run"] * (0.3 + 0.5 * st["grain"])))
    bass = max(st["pump"], 0.75 * h.level)
    out = c["red"] * ((0.18 + 0.82 * bass) * ~coal)[:, None] + c["coal"] * (coal * ember * (0.45 + 0.75 * bass))[:, None]
    for k in (0, 1):  # two little dancers on the back wall
        mid = 0.3 + 0.4 * k + 0.11 * st["sway"] * (1 if k else -1)
        dark = (high < horned(st["wall"] - mid, 0.16) * (0.75 + 0.3 * st["pump"])) & ~coal
        out[dark] *= 0.04
    flash = st["brace"] & (((np.arange(len(club)) // 25) + st["strobe"]) % 2 == 0)
    out[flash] += c["sulphur"] * (1.2 * ear.crack * (s.drive > 0.3))
    rgb[club] = out * (alive * s.hero_light)
