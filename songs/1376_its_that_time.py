"""A cuckoo clock with somewhere to be. A brass pendulum swings across the front from post to post, two pine-cone
weights creep down their chains, and the little door in the middle of the top rail stays shut, with gold light
rattling through the crack whenever somebody speaks. On the hour, the drop, the door bangs open and a scarlet bird
shoots from the back of the cube to the front and home again, high on one beat and low on the next, over a clock
face whose hand is racing. Each hour gets madder: a second bird, then a pendulum that goes right over the top.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "It's That Time (Dimension Remix)", "artist": "Marlon Hoffstadt", "bpm": 174, "seconds": 215}
SWATCHES = {"brass": "#ff9a18", "pine": "#0c7a2c", "wood": "#7a2404", "scarlet": "#ff0818", "cream": "#fff0c0",
            "beak": "#ffd000"}
TAU = 2 * np.pi


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    front = z > 0.75
    turn = np.arctan2(x, y) / TAU % 1.0
    return {
        "hero": Hero("voice", 300, 1300), "score": Score(), "x": x, "y": y, "z": z, "front": front,
        "f": front.astype(np.float32), "deep": np.where(front, 1.0, 0.4), "post": p.post,
        "hang": np.arctan2(x, 1.15 - y), "turn": turn,
        "hours": front & (np.abs((turn * 12 + 0.5) % 1.0 - 0.5) < 0.13),
        "chain": (y * 6) % 1.0 < 0.35, "scales": 0.55 + 0.45 * (((y * 9 + np.abs(x - z) * 6) % 1.0) < 0.6),
        "side": (np.abs(x) > 0.75) & (np.abs(z) < 0.75), "roof": front & (y > 0.6) & ~p.post,
        "clock": 0.0, "weight": 0.8, "door": 0.0, "bird": 9.0, "high": 1, "hand": 0.0, "swing": 0.7, "gears": 0.0,
    }


def add(rgb, colour, much):
    lit = np.flatnonzero(much > 0.004)
    rgb[lit] += np.multiply.outer(much[lit].astype(np.float32), colour)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, front, post = st["x"], st["y"], st["z"], st["front"], st["post"]
    if f.discontinuity:
        st.update(bird=9.0, door=0.0, weight=0.8)
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    st["clock"] += beats
    if ear.beat:  # keep the tick on the beat
        st["clock"] += 0.3 * ((st["clock"] + 0.5) % 1.0 - 0.5) * -1
    clock = st["clock"]
    near = np.clip((s.togo - 1) / 15, 0, 1) if s.togo < 16 else 1.0
    hour = float(np.clip(storm * 4 - 2.3, 0, 1))
    rest = 1 - hour
    mad = s.drops >= 3

    # The works: chains on the posts, weights creeping down, toothed wheels along the sides
    if ear.beat:
        st["weight"] -= 0.022
        if st["weight"] < -0.8:
            st["weight"] = 0.8
    if s.drop:
        st["weight"] = 0.8
    st["gears"] += beats * (0.06 + 0.10 * drive + 0.25 * hour)
    works = alive * (0.3 + 0.7 * near)
    add(rgb, c["brass"], (st["chain"] & post) * st["deep"] * (works * (0.20 + 0.2 * ear.air) * (1 - 0.6 * hour)))
    cone = np.abs(y - st["weight"]) < 0.27
    add(rgb, c["pine"], (cone & post) * st["scales"] * st["deep"] * (works * rest * 1.1))
    teeth = st["side"] & ((np.where(y > 0, z, -z) * 2.2 - st["gears"]) % 1.0 < 0.42)
    add(rgb, c["brass"], teeth * (works * (0.10 + 0.55 * ear.thump * drive)))
    add(rgb, c["wood"], (st["roof"] & ((np.abs(x) * 5) % 1.0 < 0.6)) * (works * 0.7))

    # The dial round the front, its hand racing once the hour has struck
    if hour > 0.02:
        st["hand"] += beats * (0.25 if s.scene % 2 else -0.25 if mad else 0.25)
        way = -1 if mad and s.scene % 2 == 0 else 1
        behind = ((st["hand"] - st["turn"]) * way) % 1.0
        sweep = np.where(behind < 0.05, 1.0, np.clip(1 - behind / 0.32, 0, 1) * 0.45)
        add(rgb, c["brass"], sweep * st["f"] * hour * alive * 0.8)
        add(rgb, c["cream"], st["hours"] * (hour * (0.08 + 0.72 * ear.crack)))

    # The pendulum: over to one post on one beat, back on the next
    wide = (0.78 if drive > 0.4 else 0.5) * (0.12 + 0.88 * near)
    st["swing"] += (wide - st["swing"]) * (1 - np.exp(-beats / 2))
    slow = 1.0 if drive > 0.4 else 0.5
    if mad and hour > 0.5:
        off = np.abs((st["turn"] - 0.125 * clock + 0.5) % 1.0 - 0.5) * TAU
    else:
        off = np.abs(st["hang"] - st["swing"] * np.sin(np.pi * clock * slow))
    bob = np.clip(1.7 - off / 0.10, 0, 1)
    add(rgb, c["brass"], bob * st["deep"] * (alive * (1.0 - 0.45 * hour)))
    add(rgb, c["cream"], np.clip(1.4 - off / 0.045, 0, 1) * st["f"] * alive * 0.7)
    rgb *= s.light

    # The door: a crack of gold when somebody speaks, wide open on the hour
    goal = 1.0 if hour > 0.4 else 0.32 * h.level
    st["door"] += (goal - st["door"]) * (1 - np.exp(-beats / 0.12))
    gap = 0.5 * st["door"]
    leaf = st["roof"] & (np.abs(x) > gap) & (np.abs(x) < gap + 0.3)
    hole = st["roof"] & (np.abs(x) <= gap)
    lit = alive * s.hero_light
    rgb[leaf | hole] = 0
    add(rgb, c["scarlet"], leaf * (lit * 0.55))
    add(rgb, c["beak"], hole * lit)
    # and the same gold spills down on the clock's feet
    add(rgb, c["beak"], (front & (y < -0.8) & (np.abs(x) < 1.6 * gap)) * (lit * rest * 0.8))

    # The bird: out in half a beat, home in the other half
    st["bird"] += beats
    if s.drop or hour > 0.4 and (ear.beat or st["bird"] > 1.15):
        st["bird"] = 0.0
        st["high"] = 1 if s.drop else -st["high"]
    gone = st["bird"]
    if hour > 0.02 and gone < 1.2:
        out = min(1.0, 0.25 + gone / 0.2, (1.1 - gone) / 0.5)  # there in a flash, a look round, and home
        reach = -1 + 2.05 * max(0.0, out)
        flock = [(reach, st["high"])] + ([(reach, -st["high"])] if s.drops == 2 or mad and s.scene % 2 else [])
        for k, (there, high) in enumerate(flock):
            level = y * high > 0.12
            body = level & (z < there + 0.12) & (z > there - (0.75 if k == 0 else 0.3))
            wing = np.clip((there - 0.55) / 0.4, 0, 1)
            flap = front & level & (np.abs(x) < 0.25 + 0.95 * wing) & (wing > 0)
            red = body & ~front | flap
            power = lit * hour * (1.0 if k == 0 else 0.75)
            rgb[red] = c["scarlet"] * power
            rgb[flap & (np.abs(x) < 0.24)] = c["beak"] * power
