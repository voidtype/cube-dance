"""Nigel, the gannet who fell for one made of concrete. Stiff white birds stand in rows on a dun ledge round the
front, all alike, and one with a primrose head shuffles along the bottom to her, step by step on her words,
leaving a strand of green weed at her feet each time. Behind them the sea turns from pewter to blue. At the drop
he dances for her anyway: a great white cross with black-tipped wings that beat right down and up the front
posts, head thrown to the roof, weed flying off the wingtips, while the little birds' shadows swing on the rock.
In the second drop the concrete birds start to beat along with him, row by row."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Nobody To Love - Extended Mix", "artist": "Sigma", "bpm": 175.0, "seconds": 250}
SWATCHES = {"bird": "#f4f6ff", "primrose": "#ffd23c", "weed": "#1fd14a", "dun": "#a8632a", "pewter": "#5a6f86",
            "sea": "#0a4dff"}


def setup(cube):
    g = Place(cube)
    front = g.z > 0.72
    # from the crowd's side: the angle round the frame from straight up, and how far back
    ang = np.arctan2(g.x, g.y).astype(np.float32)
    floor = g.y < -0.72
    rows = np.where(np.abs(g.x) > 0.72, (g.y + 1) * 5, (g.x + 1) * 5)   # ten birds to a side
    return {"hero": Hero("voice", 300, 1250), "score": Score(), "at": g, "front": front, "ang": ang,
            "deep": ((1 - g.z) / 2).astype(np.float32), "floor": floor, "roof": g.y > 0.72,
            "fx": g.x.astype(np.float32), "row": (rows % 1).astype(np.float32), "bird": np.floor(rows).astype(int),
            "clock": 0.0, "beat": 0.0, "nigel": -0.8, "want": -0.8, "weed": np.zeros(3), "gift": 0,
            "nod": 0.0, "dance": 0.0, "fly": [], "year": 0.0, "flap": 0.0, "turn": 1}


def add(rgb, colour, light):
    """Only touch the lights that are on: most of them are off."""
    on = np.flatnonzero(light > 0.004)
    rgb[on] += (light[on, None] * colour).astype(np.float32)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["fly"].clear()
        st["weed"][:] = 0
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    ease = lambda x, to, slow: x + (to - x) * (1 - np.exp(-beats / slow))
    st["dance"] = ease(st["dance"], max(float(np.clip((s.storm - 0.45) / 0.3, 0, 1)), 0.85 * (s.drive > 0.6 and s.drops > 0)), 0.3)
    dance = st["dance"]
    build = float(np.clip(1 - s.togo / 12, 0, 1)) if s.togo < 90 else 0.0
    front, deep, fx = st["front"], st["deep"], st["fx"]
    second, scene = s.drops % 2 == 0 and s.drops > 0, s.scene % 3

    # the sea behind: slow flat swells on the back of the frame, bluer every year
    st["year"] = ease(st["year"], 1.0 if s.drops else 0.15, 24)
    swell = np.clip(np.sin(TAU * (g.y * 1.4 - st["clock"] / 8 + 0.12 * np.sin(2 * fx + st["clock"] / 5))) * 5 - 2.2, 0, 1)
    water = c["pewter"] + (c["sea"] - c["pewter"]) * st["year"]
    add(rgb, water, swell * (deep > 0.75) * alive * (0.45 + 0.4 * ear.rumble) * (1 - 0.7 * build))
    # the ledge, dun and still. Its shadows swing when he dances.
    lean = 0.35 * np.sin(st["clock"] * np.pi) * dance
    shade = np.abs((st["row"] - 0.5 + lean + 0.5) % 1.0 - 0.5) > 0.33
    rock = st["floor"] * shade * (1 - 0.55 * deep)
    add(rgb, c["dun"], rock * alive * (0.3 + 0.55 * ear.thump * s.drive) * (1 - 0.7 * build))

    # the concrete birds: stiff white blocks in rows round the front. They never move, until the second dance.
    awake = dance * (0.9 if second else 0.0)
    wave = np.sin(np.pi * (st["clock"] - 0.25 * st["bird"]))
    size = 0.21 + 0.12 * awake * wave
    stiff = (np.abs(st["row"] - 0.5) < size) & front & ~st["floor"]
    odd = (st["bird"] + ear.beats) % 2 == 0
    busy = s.drive * (1 - dance)                     # drums before the dance: every other bird is lit, turn about
    add(rgb, c["bird"], stiff * alive * (0.26 + busy * (0.6 * odd * (0.35 + 0.65 * ear.thump)) + 0.3 * awake * np.maximum(wave, 0)
                                         - 0.16 * dance * (not second)) * (1 - 0.8 * build))
    # she is the one near the right hand end of the ledge
    her = (np.abs(fx - 0.62) < 0.09) & st["floor"] & front
    rgb[her] += c["bird"] * (0.75 * alive * (1 - dance) * (1 - 0.6 * build))

    # Nigel shuffles a step on every word, lays his weed, steps back to see, and tries again
    if h.note and dance < 0.4:
        st["want"] += 0.17
        st["nod"] = 1.0
        if st["want"] > 0.5:
            st["weed"][st["gift"] % 3] = 1.0
            st["gift"] += 1
            st["want"] = -0.75
    st["nod"] *= np.exp(-beats / 0.5)
    st["nigel"] = ease(st["nigel"], st["want"], 0.35)
    st["weed"] *= np.exp(-beats / 24)
    quiet = (1 - dance) * alive * s.hero_light
    for i, w in enumerate(st["weed"]):
        if w > 0.03:                                 # strands grow up the post beside her
            strand = (np.abs(fx - 1) < 0.28) & front & (g.y < -0.7 + 0.5 * (i + 1) * w) & (g.y > -0.95 + 0.5 * i)
            add(rgb, c["weed"], strand * w * quiet * (0.55 + 0.45 * np.sin(9 * g.y - st["clock"])))

    # the dance: wings from the middle of the front, down on the beat and up after it
    if ear.beat or ear.kick and st["beat"] > 0.6:
        st["beat"] = 0.0
        st["turn"] *= -1
        if dance > 0.4:
            st["fly"] = st["fly"][-3:] + [0.0]
    st["beat"] += beats
    st["fly"] = [x + beats for x in st["fly"] if x < 2.5]
    down = np.exp(-st["beat"] / 0.28)
    st["flap"] += (down - st["flap"]) * (1 - np.exp(-beats / 0.07))
    if dance > 0.02:
        ang = st["ang"]
        tilt = 0.0
        if scene == 1:
            tilt = 0.42 * st["turn"] * min(1.0, st["beat"] * 3)       # he rocks from foot to foot
        elif scene == 2:
            tilt = 0.7 * np.sin(st["clock"] * TAU / 8)                # and wheels
        a = (ang - tilt + np.pi) % TAU - np.pi
        wing = 0.95 + 1.15 * st["flap"]                               # from up above the shoulder to well below
        off = np.abs(np.abs(a) - wing - 0.22 * deep)
        span = 0.30 + 0.14 * ear.rumble + 0.5 * np.exp(-s.since / 1.5)   # flung wide open as the drop lands
        near = np.where(deep < 0.25, 1.0, 0.5 * (deep > 0.75))
        plume = np.clip((span - off) * 16, 0, 1)
        trail = np.clip((span + 0.42 - off) * 12, 0, 1) * (np.abs(a) < wing) * (np.sin(26 * np.abs(a)) > 0.5) * (deep < 0.25) * (1 - plume)
        body = np.clip((0.17 - np.abs(np.abs(a) - np.pi)) * 16, 0, 1)  # tail
        head = np.clip((0.24 + 0.1 * ear.crack - np.abs(a)) * 16, 0, 1)
        power = dance * alive * near
        rgb *= (1 - 0.9 * dance * np.clip(plume + head + body, 0, 1))[:, None]
        add(rgb, c["bird"], (plume * (0.75 + 0.35 * ear.thump) + 0.3 * trail + 0.8 * body) * power)
        add(rgb, c["primrose"], head * power * (0.65 + 0.5 * max(ear.crack, h.level)))
        for i, x in enumerate(st["fly"]):                             # weed thrown off both wingtips
            at = 0.9 + 1.25 * x
            blade = np.clip((0.11 - np.abs(np.abs(a) - at % np.pi)) * 20, 0, 1) * (1 - x / 2.5)
            add(rgb, c["weed"], blade * power * (1 - plume))
    rgb *= s.light

    # Nigel himself, on top: a white bird with a primrose head, bobbing
    if quiet > 0.02:
        at = np.abs(fx - st["nigel"]) + 2 * (~front | ~st["floor"])
        rgb *= (1 - quiet * np.clip((0.30 - at) * 20, 0, 1))[:, None]
        add(rgb, c["bird"], np.clip((0.17 - at) * 20, 0, 1) * quiet * 0.8)
        add(rgb, c["primrose"], np.clip((0.09 - np.abs(at - 0.1)) * 20, 0, 1) * (fx > st["nigel"]) * quiet * (0.9 + 0.5 * st["nod"]))
        # and the look he gives her: his head shows on the roof too, big enough for the back row
        roof = np.clip((0.12 + 0.14 * h.level - np.abs(fx - st["nigel"])) * 16, 0, 1) * st["roof"] * front
        rgb *= (1 - 0.8 * roof * h.shine)[:, None]
        add(rgb, c["primrose"], roof * h.shine * quiet)
