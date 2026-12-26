"""The last patch of jungle, seen from the air. Green squares tile the frame and are cut one by one, a red-hot
flash and then bare red earth, until a single green square is left at the front, breathing. The drop is that
square erupting: undergrowth races along the floor, trunks shoot up the posts and the canopy slams shut
overhead, with sap climbing the trunks on each kick and leaves crashing down on each snare. Then vines wind
round everything, the land is seen from the air again growing back in a checkerboard, and a red blade comes
through and the jungle closes behind it. The lead is a golden bird that lands on a new square with each note."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Last Jungle - Camo & Krooked & Mefjus Remix", "artist": "Sub Focus/Mefjus/Camo & Krooked", "bpm": 175, "seconds": 249}
SWATCHES = {"leaf": "#12e02c", "moss": "#00803c", "bark": "#b04a08", "earth": "#c01400", "blade": "#ff3a10", "bird": "#ffd95a"}
KNOBS = {"jungle": Knob(1.0, 0.4, 1.4), "saw": Knob(1.0, 0, 1.5)}
PADS = {"erupt": Pad("fire", "leaf"), "saw": Pad("hold", "blade")}

# Edges: posts 0 front right, 2 front left, 4 back right, 6 back left; floor 1 (front) 7 8 9; roof 10 (front) 3 5 11
POSTS, FLOOR, ROOF, FRONT = (0, 2, 4, 6), (1, 7, 8, 9), (3, 5, 10, 11), (0, 1, 2, 10)
CELLS, LAST = 5, 1 * 5 + 2  # squares along an edge, and the last one standing: the middle of the front floor
# Where the bird goes: squares on the front, edge * 5 + cell
PERCH = np.array([2 * 5 + 3, 10 * 5 + 1, 0 * 5 + 3, 10 * 5 + 3, 2 * 5 + 2, 0 * 5 + 1, 10 * 5 + 2, 2 * 5 + 1, 0 * 5 + 2, 1 * 5 + 3])


def setup(cube):
    at, rng = Place(cube), cube.rng
    e = at.edge
    kind = np.select([np.isin(e, POSTS), np.isin(e, (1, 5, 8, 10))], [0, 1], 2)
    xyz = np.stack((at.x, at.y, at.z), 1)
    i = np.arange(cube.n)
    u = xyz[i, np.array([1, 0, 2])[kind]]
    other = np.array([[0, 2], [2, 1], [0, 1]])[kind]
    a, b = ((xyz[i, other[:, j]] * np.sign(xyz[i, other[:, j]]) > 0.86).astype(int) for j in (0, 1))
    wind = np.where(a == 1, 1 + b, 3 * b) / 4.0  # which of the four pipes, counted round the truss
    along = np.clip((u + 1) / 2 * CELLS, 0, CELLS - 1e-3)
    cell = along.astype(int)
    tile = e * CELLS + cell
    # The order they're cut: any order at first, the front's own squares later, one last of all
    turn = rng.random(12 * CELLS)
    for edge in FRONT:
        turn[edge * CELLS:(edge + 1) * CELLS] += 0.45
    turn[LAST] = 9.0
    rank = np.argsort(np.argsort(turn))
    # Leaves come in clumps a hand long, not single lights
    clump = rng.random((len(cube.runs), 24))[at.run, np.clip((u + 1) * 12, 0, 23).astype(int)]
    face = np.isin(np.arange(60) // CELLS, FRONT)
    seen = np.where(face | ((np.arange(60) % CELLS + np.arange(60) // CELLS) % 3 == 0), 1.0, 0.0)
    return {"hero": Hero("lead", 300, 1000), "score": Score(), "at": at, "e": e, "u": u.astype(np.float32),
            "h": ((at.y + 1) / 2).astype(np.float32), "wind": wind.astype(np.float32), "tile": tile, "rank": rank,
            "plot": (np.abs(along - cell - 0.5) < 0.29).astype(np.float32),  # a dark track between the squares
            "furrow": ((along * 4 + 0.5 * wind) % 1.0 < 0.5).astype(np.float32),
            "tone": (0.55 + 0.45 * rng.random(12 * CELLS)), "seen": seen, "alt": np.arange(60) % CELLS % 2, "odd": (cell + e) % 2,
            "post": np.isin(e, POSTS), "roof": np.isin(e, ROOF), "floor": np.isin(e, FLOOR),
            "front": (0.42 + 0.58 * np.clip(at.z + 0.5, 0, 1)).astype(np.float32),
            "leafy": clump.astype(np.float32), "ahead": np.isin(e, FRONT), "streak": at.lane.astype(np.float32),
            "left": 60, "cut": np.zeros(60), "sap": [], "run": 0.0, "thump": 0.0, "crash": 0.0, "n": 0,
            "perch": 0, "flap": 0.0, "blade": 0.0, "gone": np.zeros(cube.n, np.float32), "jungle": 0.0, "grown": 9.0}


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    q = s["score"].follow(f, s["hero"])
    ear, hero, beats = q.ear, s["hero"], f.dt / q.span
    if f.discontinuity:
        s["sap"], s["left"], s["grown"] = [], 60, 9.0
        s["cut"][:], s["gone"][:] = 0.0, 0.0
    alive = min(1.0, 3 * f.energy)
    e, h, u, tile, front = s["e"], s["h"], s["u"], s["tile"], s["front"]
    wild = q.since < 20 or q.storm > 0.6 or (q.drops > 0 and q.drive > 0.5)
    s["thump"] *= np.exp(-beats / 0.40)
    s["crash"] *= np.exp(-beats / 0.45)
    s["cut"] *= np.exp(-beats / 0.9)
    s["run"] += beats * (0.12 + 0.35 * ear.rumble)
    s["grown"] += beats
    if ear.beat:
        s["n"] += 1
        s["thump"] = 1.0
    if ear.snap:
        s["crash"] = 1.0
    if q.drop or f.pad["erupt"].pressed:
        s["grown"], s["n"], s["thump"] = 0.0, 0, 1.0
        s["gone"][:] = 0.0
    s["jungle"] += (float(wild) - s["jungle"]) * (1 - np.exp(-beats / (0.05 if wild else 1.0)))
    calm = 1 - q.drive

    # --- from the air: what's left of it --------------------------------------------------------
    if s["jungle"] < 0.98:
        lost = 1 - s["jungle"]
        if q.drive > 0.4 and not q.drops:
            want = 60 - q.opened // 2                       # the intro: a square every other beat
        else:
            want = 60 - int(q.calm * 1.15)                  # a breakdown: quicker, all of it
        if q.togo < 9:
            want = min(want, 1 + int(max(0.0, q.togo - 5) * 3))
        want = max(1, min(60, want))
        if want > s["left"] + 3 or wild:
            s["left"] = want
        elif want < s["left"] and (ear.beat or ear.snap or calm > 0.5):
            now = max(want, s["left"] - 3)
            s["cut"][(s["rank"] >= 60 - s["left"]) & (s["rank"] < 60 - now)] = 1.0
            s["left"] = now
        stands = (s["rank"] >= 60 - s["left"]).astype(float)
        stands[LAST] = 0.0  # drawn by itself, below
        swap = np.where(s["alt"] == s["n"] % 2, 1.0, 1 - 0.90 * q.drive)  # neighbours take the beat in turn
        green = stands * s["seen"] * s["tone"] * swap * (0.62 + 0.45 * s["thump"] * q.drive + 0.10 * calm)
        # In a breakdown the live squares are breathing, not beating
        green = green * (1 - calm * 0.45 * (0.5 + 0.5 * np.sin(2 * np.pi * (s["run"] * 0.8 + s["tone"] * 5))))
        bare = (1 - stands) * s["seen"] * (0.20 + 0.34 * s["thump"] * q.drive + 0.10 * ear.rumble)
        bare[LAST] = 0.0
        rgb += c["leaf"] * (green[tile] * s["plot"] * front * lost * alive)[:, None]
        rgb += c["earth"] * (bare[tile] * s["furrow"] * s["plot"] * front * lost * alive)[:, None]
        rgb += c["blade"] * (s["cut"][tile] * s["plot"] * lost * alive * k["saw"] * 1.1)[:, None]

    # --- the jungle ------------------------------------------------------------------------------------
    if s["jungle"] > 0.02:
        t = s["grown"]
        full = s["jungle"] * alive * k["jungle"] * (1 + 0.45 * np.exp(-t / 4))
        spread = np.clip(t / 0.2, 0.3, 1)
        tall = np.clip((t + 0.08) / 0.42, 0, 1)
        shut = np.clip((t - 0.35) / 0.30, 0, 1)
        scene = (q.scene + (q.drops > 2) * 2 + (q.drops == 2)) % 4
        if ear.beat:
            s["sap"] = s["sap"][-3:] + [0.0]
        s["sap"] = [x + beats * 0.62 for x in s["sap"] if x < 1.4]
        lay = np.zeros((len(h), 3), np.float32)
        if scene in (0, 3):
            # undergrowth on the floor, jagged, heaving with the bass
            fern = s["floor"] * (np.abs(u) < spread) * (s["leafy"] < (0.18 + 0.45 * ear.rumble) * np.where(s["ahead"], 1.3, 0.45))
            lay += c["moss"] * (fern * (0.55 + 0.45 * s["thump"]))[:, None]
            # trunks: hard streaks of bark
            trunk = s["post"] * (h < tall) * (h < 0.80)
            bark = ((s["streak"] * 7 + h * 1.6) % 1.0 < np.where(s["ahead"], 0.66, 0.34))
            lay += c["bark"] * (trunk * bark * (0.85 + 0.35 * s["thump"]))[:, None]
            # the canopy, and on the snare a curtain of leaves crashes down the posts
            down = 0.80 - 0.42 * s["crash"]
            leaves = s["roof"] * (np.abs(u) > 1 - shut) + s["post"] * (h > down) * (shut > 0.5)
            rustle = (s["leafy"] + 0.25 * np.sin(6 * u + 6 * s["run"])) % 1.0 < np.where(s["ahead"], 0.54, 0.18) + 0.24 * s["crash"]
            lay += c["leaf"] * (leaves * rustle * (0.72 + 0.40 * s["crash"]))[:, None]
            slam = s["roof"] * (np.abs(np.abs(u) - (1 - shut)) < 0.12) * (shut > 0) * (t < 2.2)
            lay += c["bird"] * (slam * np.exp(-max(0.0, t - 0.65) / 0.4))[:, None]
        elif scene == 1:
            # vines wind round all twelve trusses, thick, tightening on the kick
            coil = np.where(s["post"], h * 2.4, u * 1.2) + s["wind"] - 1.4 * s["run"]
            thick = np.where(s["ahead"], 0.26, 0.12) + 0.16 * s["thump"]
            lay += c["leaf"] * ((coil % 1.0 < thick) * (0.75 + 0.30 * s["thump"]))[:, None]
            second = (np.where(s["post"], h * 2.4, u * 1.2) - s["wind"] + 1.0 * s["run"]) % 1.0 < 0.12
            lay += c["moss"] * (second * 0.75)[:, None]
            bud = (s["leafy"] > 0.86) * s["crash"]
            lay += c["bird"] * (bud * 0.9)[:, None]
        else:
            # from the air it has grown back: a checkerboard that swaps on the beat
            on = s["odd"] == s["n"] % 2
            lay += c["leaf"] * (on * s["plot"] * s["tone"][tile] * (0.65 + 0.45 * s["thump"]))[:, None]
            lay += c["moss"] * (~on * s["furrow"] * s["plot"] * (0.05 + 0.85 * s["crash"]))[:, None]
        if scene != 2:  # sap climbing the trunks, a ring for every kick
            ring = np.zeros_like(h)
            for x in s["sap"]:
                ring = np.maximum(ring, (np.abs(h - x) < 0.075) * (1.1 - 0.5 * x))
            ring *= s["post"] * (h < tall)
            lay *= (1 - 0.8 * (ring > 0))[:, None]
            lay += c["leaf"] * (ring * 1.0)[:, None]
        if scene == 3 or f.pad["saw"].held:
            # the blade: a red sheet goes through from side to side, and the green closes behind it
            s["blade"] = (s["blade"] + beats / 8) % 1.0
            way = s["blade"] * 2 % 1.0 * 2.8 - 1.4
            lead = (s["at"].x if s["blade"] < 0.5 else -s["at"].x) + 0.22 * s["at"].y
            s["gone"] = np.maximum(s["gone"] * np.exp(-beats / 1.3), (np.abs(lead - way + 0.1) < 0.18).astype(np.float32))
            bald = s["gone"] > 0.30
            lay *= (1 - bald)[:, None]
            lay += c["earth"] * (bald * s["furrow"] * 0.55 * s["gone"])[:, None]
            lay += c["blade"] * ((np.abs(lead - way) < 0.10) * (0.85 + 0.35 * s["crash"]) * k["saw"])[:, None]
        rgb += lay * (front * full)[:, None]

    rgb *= q.light

    # --- the last square: in the dark it's the only thing there is -----------------------------------------
    if s["jungle"] < 0.98:
        alone = np.clip(1.3 - s["left"] / 24, 0.35, 1)
        beat = 0.70 + 0.30 * max(s["thump"], 0.5 + 0.5 * np.sin(2 * np.pi * f.audio.beat) * calm)
        rgb += c["leaf"] * ((tile == LAST) * alone * beat * 1.1 * (1 - s["jungle"]) * alive * q.hero_light)[:, None]

    # --- the bird: a gold square that lands with each note --------------------------------------------------
    if hero.note:
        s["perch"] = (s["perch"] + 1 + int(5 * hero.pitch) % 3) % len(PERCH)
        s["flap"] = 1.0
    s["flap"] *= np.exp(-beats / 0.5)
    show = hero.shine * (0.55 + 0.45 * hero.level) * alive * q.hero_light * (1.0 if q.togo > 3 else 0.0)
    if show > 0.02:
        here = PERCH[s["perch"]]
        body = tile == here
        wing = (e == here // CELLS) & (np.abs(u - (here % CELLS + 0.5) / CELLS * 2 + 1) < 0.24 + 0.22 * s["flap"])
        rgb *= (1 - 0.92 * wing * show)[:, None]
        rgb += c["bird"] * ((body * 1.15 + (wing & ~body) * s["flap"] * 0.8) * show)[:, None]
