"""The snake that holds the sea in. One long body lies round the whole edge of the world: up one front post, over the
front, down the other and home round the back, bottle-black with glinting scales outside and a dull copper belly
inside. Its mouth is clamped on its own tail and it slides so slowly it seems still. The growl of the bass opens the
head, which always waits at the front. Every kick is a gulp that travels down the body.

On the drop it lets go. The head rears up the front post, water spills down all four corners and foams along the
ground, and for eight bars it lunges round the world after its own tail, a lunge on every snare, never quite there.
Then it bites: the ring closes and races. Eight bars later it slips again. From the second drop there's a second
gulp on every snare, and the sea turns from blue to storm-pale.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Serpent", "artist": "Alix Perez/Eprom", "bpm": 170, "seconds": 232}
SWATCHES = {"scale": "#007a62", "glint": "#4fffc8", "copper": "#e04e10", "eye": "#fff0a0", "sea": "#0838b8", "foam": "#a8ecff"}
WORLD = (1, 3, 7, 5, 4, 6, 2, 0)  # corners in the order the snake lies round them


def setup(cube):
    at = Place(cube)
    f32 = lambda v: np.asarray(v, np.float32)
    total, count = np.zeros(cube.n), np.zeros(cube.n)
    for k, a in enumerate(WORLD):
        idx, along = cube.route(a, WORLD[(k + 1) % 8])
        q = (k + along) / 8
        q = np.where((k == 7) & cube.corners[idx] & (along > 0.5), q - 1, q)   # the corner where the ring closes
        np.add.at(total, idx, q)
        np.add.at(count, idx, 1)
    ids = np.flatnonzero(count)
    big = np.sort(np.abs(cube.xyz[ids]), axis=1)[:, 1:].sum(axis=1)            # inner bars are the belly
    water = np.flatnonzero((np.abs(at.x) > 0.7) & (np.abs(at.z) > 0.7) | (at.y < -0.7))
    post = (np.abs(at.x[water]) > 0.7) & (np.abs(at.z[water]) > 0.7)
    sideways = np.where(np.abs(at.x[water]) > np.abs(at.z[water]), at.z[water], at.x[water])
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "ids": ids, "q": f32(total[ids] / count[ids] % 1.0),
        "skin": f32(np.clip((big - 1.94) / 0.72, 0, 1)), "belly": f32(big < 2.12),
        "side": f32(np.where(at.z[ids] > 0.7, 1.0, 0.6)),
        "water": water, "post": f32(post), "wy": f32(at.up[water]), "lane": f32(at.lane[water]),
        "flat": f32(1 - np.abs(sideways)), "wshade": f32(np.where(at.z[water] > 0.7, 1.0, 0.45)),
        "head": 0.2, "long": 1.0, "slide": 0.0, "fall": 0.0, "clock": 0.0, "lunge": 0.0, "gulps": [], "splash": 0.0,
        "spill": 0.0, "free": 0.0, "snap": 0.0,
    }


def render(f, rgb):
    s, c = f.state, f.colour
    h, sc = s["hero"], s["score"].follow(f, s["hero"])
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["gulps"].clear()
        s.update(lunge=0.0, splash=0.0, spill=0.0, free=0.0, snap=0.0, long=1.0)
    alive = min(1.0, 4 * f.energy)
    s["clock"] += beats
    going = float(np.clip((sc.drive - 0.3) / 0.3, 0, 1))
    storm, second = sc.storm, sc.drops >= 2
    might = np.float32(0.35 + 0.65 * min(1.0, 1.5 * storm))   # before the drop everything is held in
    chase = storm > 0.55 and going > 0.3 and sc.scene % 2 == 0 or sc.since < 8
    s["free"] += (chase - s["free"]) * (1 - np.exp(-beats / 0.5))
    s["lunge"] *= np.exp(-beats / 0.7)
    s["splash"] *= np.exp(-beats / 0.9)
    s["snap"] *= np.exp(-beats / 0.5)

    if sc.drop:                                         # it lets go, at the foot of the front post
        s["head"], s["lunge"], s["splash"], s["spill"] = 0.0, 1.0, 1.0, 1.0
    if (ear.beat or ear.kick) and going > 0.3 and (not s["gulps"] or s["gulps"][-1][0] > 0.06):
        s["gulps"] = s["gulps"][-4:] + [[0.0, 1.0]]
    if ear.snap and going > 0.3:
        s["snap"], s["splash"], s["lunge"] = 1.0, 1.0, max(s["lunge"], 0.9)
        if second and len(s["gulps"]) < 5:
            s["gulps"].append([0.5, 0.8])

    # --- where the snake is --------------------------------------------------------------------------
    if chase:
        s["head"] = (s["head"] + beats * (0.05 + 0.26 * s["lunge"])) % 1.0
        goal = 0.74 + 0.14 * s["lunge"]                   # stretched out in a lunge, bunched up after
    else:                                                 # home to the front, then hardly moving at all
        race = storm * going
        rest = 0.20 + 0.09 * np.sin(s["clock"] * np.pi / 32)
        off = (rest - s["head"] + 0.5) % 1.0 - 0.5
        s["head"] = (s["head"] + off * (1 - np.exp(-beats / 3))) % 1.0
        s["slide"] += beats * (0.004 + 0.07 * race)
        goal = 1.0
    s["long"] += (goal - s["long"]) * (1 - np.exp(-beats / 0.8))
    behind = (s["head"] - s["q"]) % 1.0

    # Body: the thick end is all four bars, the tail thins to the belly
    thin = np.clip((s["long"] - behind) / 0.14, 0, 1)
    body = (s["skin"] <= thin * 1.02) & (behind < s["long"])
    ring = ((behind + s["slide"]) * 40) % 1.0
    scales = (ring < 0.42).astype(np.float32)
    sheen = 0.5 + 0.5 * np.sin((behind * 3 + s["slide"] * 5 + s["clock"] / 32) * 2 * np.pi)
    swell = np.zeros_like(behind)
    for g in s["gulps"]:
        g[0] += beats * (0.11 + 0.05 * storm)
        swell += np.clip(1.6 - np.abs(behind - g[0]) / 0.035, 0, 1) * np.float32(g[1] * max(0.0, 1.1 - g[0]))
    s["gulps"] = [g for g in s["gulps"] if g[0] < 1.0]
    swell = np.minimum(swell, 1)
    glow = body * s["side"]
    back = 1 - s["belly"]
    dark = glow * back * (scales * np.float32(0.24 + 0.16 * going + 0.62 * storm) * (0.35 + 0.65 * sheen) + 0.05)
    under = glow * s["belly"] * scales * np.float32(0.30 + 0.45 * storm + 0.25 * h.level)
    hot = glow * swell * np.float32(0.35 + 0.65 * going) * might
    world = np.float32(alive * sc.light)
    snake = (dark * world)[:, None] * c["scale"] * 1.5 + (under * world)[:, None] * c["copper"]
    snake += (hot * back * world)[:, None] * (c["glint"] * 0.8) + (hot * s["belly"] * world)[:, None] * c["copper"]

    # --- the head: copper, opening with the growl. The eye is the last thing to go out ------------------------
    gape = 0.045 + 0.045 * h.level + 0.02 * s["snap"]
    face = (behind < gape).astype(np.float32)
    seen = np.float32(alive * sc.hero_light)
    mouth = (behind < gape * 0.45) & (s["skin"] > 0.3) & (s["skin"] < 0.7)     # the gap between the jaws
    eye = (np.abs(behind - gape * 0.75) < 0.012) & (s["skin"] > 0.2)
    snake *= (1 - face)[:, None]
    snake += (face * ~mouth * (seen * np.float32(0.45 + 0.65 * h.level)))[:, None] * (c["copper"] + c["eye"] * np.float32(0.35 * h.level))
    snake += (eye * seen)[:, None] * c["eye"]
    tongue = (behind > 1 - np.float32(0.05 * s["snap"])) & (s["belly"] > 0) & (s["snap"] > 0.2)
    snake += (tongue * seen)[:, None] * c["copper"] * 1.2

    # --- the sea: held flat in front, until the ring lets go --------------------------------------------------
    s["spill"] += ((0.75 * s["free"] + 0.30 * storm * going) - s["spill"]) * (1 - np.exp(-beats / 3))
    s["fall"] += beats * (0.45 + 0.25 * s["splash"])
    pour = ((s["wy"] * 1.7 + s["fall"] + s["lane"] * 3) % 1.0)
    drops = np.clip(1 - pour / 0.60, 0, 1) * s["post"] * np.float32(min(1.0, 1.5 * s["spill"]))
    reach = 0.12 + 0.10 * np.sin(s["clock"] * np.pi / 8) * (1 - going) + 0.95 * s["splash"] * max(going, 0.2)
    foam = (s["flat"] < reach) * (1 - s["post"]) * np.float32((0.15 + 0.85 * s["splash"]) * going) * might
    swellsea = (np.abs((s["flat"] * 2.5 - s["clock"] / 8) % 1.0 - 0.5) < 0.22) * (1 - s["post"]) * np.float32(0.35 + 0.25 * ear.rumble)
    deep = (drops * 1.3 + swellsea) * s["wshade"] * world
    top = (drops**3 * np.float32(1.0 if second else 0.6) + foam) * s["wshade"] * world
    rgb[s["water"]] += deep[:, None] * c["sea"] + top[:, None] * c["foam"]

    # The snake lies on top of the water
    rgb[s["ids"]] *= (1 - np.maximum(body * np.float32(0.75), face))[:, None]
    rgb[s["ids"]] += snake.astype(np.float32)
