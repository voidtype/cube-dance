"""Glow-in-the-dark stars stuck on a bedroom ceiling. In the intro a few pale green ones sit on the roof square
and fade, and the singer is a small warm torch that recharges whatever it passes over. The drop is somebody
flicking the lamp: a hard white blink, and every star comes back at full charge, peels off the roof and streams
down the walls. From then on the frame itself is phosphor: each kick flashes the lamp at one side of the front,
each snare at the opposite one, and the shape of that light stays behind in green and dies away slowly."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Last Night", "artist": "Brookes Brothers", "bpm": 174.0, "seconds": 318}
SWATCHES = {"glow": "#8dff9a", "deep": "#008a4a", "lamp": "#fff6dc", "torch": "#ffb765"}


def setup(cube):
    at = Place(cube)
    flat = np.abs(np.stack((at.x, at.y, at.z), 1))
    axis = flat.argmin(axis=1)
    mid = flat[np.arange(cube.n), axis]                 # 0 in the middle of an edge, 1 at its ends
    roof, floor = (axis != 1) & (at.y > 0), (axis != 1) & (at.y < 0)
    # the way a star falls: out along the roof, down a post, in along the floor
    way = np.where(roof, mid, np.where(floor, 4 - mid, 2 - at.y)).astype(np.float32)
    right, left, front = at.x > 0, at.x <= 0, at.z > 0.72
    near = np.where(front, 1.0, 0.6).astype(np.float32)
    post = axis == 1
    lamps = np.stack([
        front & post & left, front & post & right,
        front & roof & left | front & post & left & (at.y > 0.1), front & roof & right | front & post & right & (at.y > 0.1),
        front & floor | front & post & (at.y < -0.35), front & roof | front & post & (at.y > 0.35),
        front & right & (at.y < 0) | front & left & (at.y > 0), front & left & (at.y < 0) | front & right & (at.y > 0),
    ])
    # the back of the room catches a mirrored, weaker share of each
    back = at.z < -0.72
    echo = np.stack([
        back & post & right, back & post & left, back & roof & right, back & roof & left,
        back & floor, back & roof, back & post & left, back & post & right,
    ])
    side = (np.abs(at.x) > 0.72) & (axis == 2)
    rng = cube.rng
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "way": way, "roof": roof | (at.y > 0.8), "near": near,
            "lamps": lamps, "echo": echo, "side": side, "front": front, "x": at.x, "up": at.up,
            "lane": at.quarter, "hash": rng.random((4, 64)).astype(np.float32), "place": rng.random((4, 64)).astype(np.float32),
            "charge": np.zeros(cube.n, np.float32), "flash": np.zeros(cube.n, np.float32),
            "fall": 0.0, "speed": 0.0, "turn": 0, "blink": 0.0, "begun": False, "low": 0.0, "rest": 9.0, "torch": 0.5, "beam": 0.0,
            "age": 999.0}


def stars(st, scale, shift, share, size):
    """Which lights are under a star, in a sky that slides along the way they fall."""
    q = st["way"] * scale - shift
    k = np.floor(q).astype(int)
    lane, i = st["lane"], k % 64
    middle = 0.3 + 0.4 * st["place"][lane, i]
    here = st["hash"][lane, i]
    return (np.abs(q - k - middle) < size * (0.7 + 0.6 * here)) & (here < share)


def past_first(track):
    """Mixed in after the first chorus: the deck knows it has been."""
    now = getattr(track, "elapsed", None)
    return now is not None and any(p.kind == "chorus" and p.end <= now for p in track.phrases or ())


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["charge"][:] = st["flash"][:] = 0
        st.update(begun=False, low=0.0, blink=0.0, age=999.0)
    alive = min(1.0, 4 * f.energy)
    fall = lambda n: float(np.exp(-beats / n))
    go = s.drop or (ear.drive > 0.7 and st["low"] > 10 and s.togo > 90 and st["begun"])
    st["low"] = st["low"] + beats if ear.drive < 0.4 else 0.0 if ear.drive > 0.7 else st["low"]
    st["age"] += beats
    if go or s.opened > 260 and not st["begun"]:
        st.update(begun=True, blink=1.0, low=0.0, age=0.0, turn=0)
        st["charge"][:] = 1.0
    elif not st["begun"] and s.opened > 4 and past_first(f.track):
        st.update(begun=True, age=0.0)
    awake = st["begun"] and (st["age"] < 16 or ear.drive > 0.5)
    charge, flash = st["charge"], st["flash"]
    charge *= fall(3.0 if awake else 7.0)
    flash *= fall(0.28)
    st["blink"] *= fall(0.3)
    scene = int(st["age"] // 32) % 4

    # The lamp: kick on one side, snare on the other
    st["rest"] += beats
    hit = (ear.kick or ear.snap) and st["rest"] > 0.42
    if hit and awake:
        st["rest"] = 0.0
        pair = (0, 2, 6, 4)[scene]
        i = pair + (st["turn"] % 2)
        st["turn"] += 1
        flash[st["lamps"][i]] = 1.0
        charge[st["lamps"][i]] = 1.0
        charge[st["echo"][i]] = 0.8
        if ear.snap:
            charge[st["side"]] = np.maximum(charge[st["side"]], 0.6)
    elif ear.beat and not awake:  # a nearly flat battery: the roof only
        charge[st["roof"]] = np.maximum(charge[st["roof"]], 0.55 if st["begun"] else 0.45)

    # Stars, stuck to the roof until the drop
    st["speed"] += ((0.42 + 0.25 * ear.rumble if awake else 0.0) - st["speed"]) * (1 - fall(1.0))
    st["fall"] += st["speed"] * beats * (1.5 if scene == 3 else 1.0)
    big = stars(st, 3.0, st["fall"] * 3.0, 0.75 if awake else 0.65, 0.24)
    small = stars(st, 5.0, st["fall"] * 7.5 + 20, 0.5, 0.20)
    sky = np.maximum(big * 1.0, small * 0.7).astype(np.float32)
    twinkle = 0.85 + 0.15 * np.sin(1.7 * f.t + 9 * st["hash"][st["lane"], 3])
    if not awake:
        sky = sky * st["roof"]
    lit = (np.maximum(charge, 0.42 * awake) * sky * twinkle * st["near"] * alive).astype(np.float32)
    fresh = np.clip(charge * 1.4 - 0.3, 0, 1)[:, None]
    rgb += (c["deep"] + (c["glow"] - c["deep"]) * fresh) * lit[:, None]
    # the frame's own afterglow, in the shape of the light that hit it
    if awake:
        rgb += c["deep"] * (np.square(charge) * 0.55 * st["near"] * alive * (0.75 + 0.25 * ear.rumble))[:, None]
        rgb += c["lamp"] * (flash * 0.85 * alive)[:, None]

    # The singer's torch, high notes on the roof and low ones down the posts, on both sides of the front
    st["torch"] += (float(np.clip(h.pitch, 0, 1)) - st["torch"]) * (1 - fall(0.6))
    st["beam"] += (h.level * (h.held > 0.1) - st["beam"]) * (1 - fall(0.3))
    beam = st["beam"]
    rgb *= s.light
    if beam > 0.05:
        where = 2.9 - 2.5 * st["torch"]
        wide = 0.16 + 0.22 * beam
        spot = (np.abs(st["way"] - where) < wide) & st["front"]
        charge[spot] = np.maximum(charge[spot], 0.9 * beam)
        mark = spot * beam * alive * s.hero_light * (0.55 if awake else 0.8)
        if not awake:  # it leaves its own green trail behind it
            trail = st["front"] * ~spot * np.square(charge) * 0.4 * alive
            rgb += c["deep"] * (trail * s.light)[:, None]
        rgb += c["torch"] * mark[:, None]
    if st["blink"] > 0.03:
        rgb += c["lamp"] * (st["blink"] * 0.9 * st["front"] * (st["up"] > 1 - 1.2 * min(1.0, 0.3 + 3 * st["age"])))[:, None]
