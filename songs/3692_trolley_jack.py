"""Pumping up a car on a trolley jack. A long pink-red handle on the right goes down, and a big sky-blue slab
of car on the left goes up a notch, always the opposite way: down to get up. It hisses, sinks a little, and
gets pumped again until it nudges the roof. The drop kicks the valve open. The car falls the full height,
lands on fat yellow tyres and bounces, and from then on it's a lowrider: slab and handle keep passing each
other on every kick, tip against each other, and pump the posts like pistons while chrome flies off.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Get Down 2 Get Up (original mix)", "artist": "Mat Zo & The Knocks", "bpm": 120.0, "seconds": 325}
SWATCHES = {"sky": "#12b4ff", "cherry": "#ff1450", "tyre": "#ffc400", "chrome": "#fff4fa", "jack": "#3a4cff"}


def setup(cube):
    g = Place(cube)
    ax, ay, az = np.abs(g.x), np.abs(g.y), np.abs(g.z)
    front = g.z > 0.70
    return {
        "hero": Hero("stab"), "score": Score(), "at": g, "front": front, "ax": ax,
        "post": (ax > 0.70) & (az > 0.70), "rail": ay > 0.70, "left": g.x < 0,
        "near": np.where(front, 1.0, 0.45).astype(np.float32),
        "tooth": (g.y * 5.0) % 1.0 < 0.5, "angle": np.arctan2(g.y, g.x),
        "tyre": front & (ay > 0.72) & (g.y < 0) & (ax > 0.72),
        "car": -0.70, "goal": 0, "handle": 0.9, "push": 0.0, "beats": 0, "hiss": 0.0,
        "fall": 0.0, "speed": 0.0, "lean": 0.0, "glints": [], "bump": 0.0, "where": 0.0, "high": 1.0, "land": 0.0,
        "spin": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    step = dt / s.span
    small = min(step, 0.08)
    alive = min(1.0, 3 * f.energy)
    y, front, post, rail, left, near = g.y, st["front"], st["post"], st["rail"], st["left"], st["near"]
    if f.discontinuity:
        st["glints"].clear()
        st.update(goal=0, car=-0.70, push=0.0)
    if s.drop:  # the valve
        st["fall"], st["speed"], st["beats"], st["goal"] = 1.5, 0.0, 0, 0
    elif ear.beat:
        st["beats"] += 1
    beats = st["beats"]
    st["push"] *= np.exp(-step / 0.35)
    st["land"] *= np.exp(-step / 0.40)
    st["hiss"] *= np.exp(-step / 0.60)
    st["bump"] = 1.0 if h.note else st["bump"] * np.exp(-step / 0.40)
    if h.note:
        st["high"] = -st["high"]
        st["where"] = -0.42 + 0.84 * h.pitch
    # A fall with a springy landing, in units of half the cube
    if st["fall"] > 0.002 or abs(st["speed"]) > 0.02:
        st["speed"] -= 9.0 * small
        st["fall"] += st["speed"] * small
        if st["fall"] < 0:
            st["land"] = max(st["land"], min(1.0, -st["speed"] / 3))
            st["fall"], st["speed"] = 0.0, -0.58 * st["speed"] if st["speed"] < -0.9 else 0.0

    if s.storm < 0.5:
        # --- on the jack ---------------------------------------------------------------------
        building = s.togo < 16
        if ear.beat and (s.drive > 0.4 or beats % 2 == 0):
            st["push"] = 1.0
            if building:
                st["goal"] = max(st["goal"], int(9 - s.togo / 2))
            elif st["goal"] >= 8 or beats % 8 == 7:
                st["goal"], st["hiss"], st["push"] = max(0, st["goal"] - (5 if st["goal"] >= 8 else 1)), 1.0, 0.0
            else:
                st["goal"] += 1
        up = -0.62 + 0.155 * min(st["goal"], 9)
        st["car"] += (up - st["car"]) * (1 - np.exp(-step / (0.13 if up > st["car"] else 0.45)))
        car = st["car"]
        # it thins to its underside as it nears the roof, so there is something to let go of
        thick = 0.30 - 0.16 * np.clip(1 - s.togo / 8, 0, 1)
        beat = max(ear.thump * s.drive, st["push"] * 0.6)
        body = left & (post | rail) & (np.abs(y - car) < thick)
        body = body & (post | (st["ax"] < 0.98))
        rgb += c["sky"] * (body * near * (0.55 + 0.40 * beat) * alive)[:, None]
        jack = left & post & (y < car - thick - 0.04) & st["tooth"]
        rgb += c["jack"] * (jack * near * (0.30 + 0.35 * beat) * alive)[:, None]
        # the handle: a long bar, straight up when it's let go and down as it's pushed
        tip = 0.92 - 1.35 * st["push"] ** 0.8
        st["handle"] += (tip - st["handle"]) * (1 - np.exp(-step / 0.07))
        bar = ~left & post & (y < st["handle"])
        grip = ~left & post & (np.abs(y - st["handle"]) < 0.13)
        rgb += c["cherry"] * (bar * near * (0.34 + 0.30 * beat) * alive)[:, None]
        rgb += c["cherry"] * (grip * near * 0.65 * alive)[:, None] + c["chrome"] * (grip & front)[:, None] * (0.45 * alive)
        # the sill passes the push from one to the other
        link = front & (y < -0.72) & (np.abs(g.x - (0.7 - 1.4 * (1 - st["push"]))) < 0.22)
        rgb += c["chrome"] * (link * st["push"] * 0.7 * alive)[:, None]
        # the hiss: air spat out under the slab
        if st["hiss"] > 0.03:
            puff = front & rail & (g.x > -0.75) & (g.x < -0.7 + 1.5 * (1 - st["hiss"])) & (g.grain < 0.45)
            rgb += c["chrome"] * (puff * st["hiss"] * 0.6 * alive)[:, None]
    else:
        # --- the valve's open: lowrider -----------------------------------------------------------
        scene = s.scene % 4 if s.since < 900 else beats // 32 % 4
        kick = ear.thump
        settled = st["fall"] < 0.05 and s.since > 3
        rate = 1 - np.exp(-step / 0.12)
        if scene == 0 or not settled:  # slab and handle trade places
            target = -0.45 if not settled else (0.42 if beats % 2 else -0.42)
            st["car"] += (target - st["car"]) * (rate if settled else 1.0)
            car = st["car"] + st["fall"]
            slab = np.abs(y - car) < 0.34
            bar = np.abs(y + st["car"]) < 0.17
            rgb += c["sky"] * ((slab & (post | rail)) * near * (0.66 + 0.34 * max(kick, st["land"])))[:, None]
            rgb += c["cherry"] * ((bar & post & ~slab) * near)[:, None]
            ends = front & rail & (np.sign(y) == (1 if st["car"] < 0 else -1)) & (st["ax"] < 0.72)
            rgb += c["cherry"] * (ends * (0.35 + 0.45 * kick) * settled)[:, None]
        elif scene == 1:  # tipping: the car one way, the handle the other
            st["lean"] += ((0.62 if beats % 2 else -0.62) - st["lean"]) * rate
            slab = np.abs(y - st["lean"] * g.x * 1.25 + 0.05) < 0.30
            bar = np.abs(y + st["lean"] * g.x * 1.25 + 0.05) < 0.15
            rgb += c["sky"] * ((slab & post) * near * (0.62 + 0.38 * kick))[:, None]
            rgb += c["cherry"] * ((bar & post & ~slab) * near)[:, None]
            low = front & rail & (y < 0) & (g.x * st["lean"] < 0) & (st["ax"] < 0.72)
            rgb += c["tyre"] * (low * (0.25 + 0.75 * kick))[:, None]
        elif scene == 2:  # the wheels go round: fat spokes rolling over the front and the sides
            st["spin"] += step * (0.35 + 0.5 * kick)
            spoke = ((st["angle"] + st["spin"]) / (2 * np.pi) * 5) % 1.0
            tread = spoke < 0.42
            hub = (spoke > 0.55) & (spoke < 0.70)
            rgb += c["tyre"] * (tread * near * (0.55 + 0.40 * kick))[:, None]
            rgb += c["sky"] * (hub * near * 0.95)[:, None]
        else:  # pistons: one side up is the other side down
            st["lean"] += ((1.0 if beats % 2 else -1.0) - st["lean"]) * rate
            level = -0.05 + 0.80 * st["lean"] * np.where(left, 1.0, -1.0)
            fill = post & (y < level)
            head = post & (np.abs(y - level) < 0.10)
            tone = np.where(left[:, None], c["sky"], c["cherry"])
            rgb += tone * (fill * near * (0.58 + 0.30 * kick))[:, None]
            rgb += c["chrome"] * (head * near * 0.9)[:, None]
            tops = front & (y > 0.72) & (st["ax"] < 0.70) & (left == (st["lean"] > 0))
            rgb += tone * (tops * (0.3 + 0.6 * kick))[:, None]
        # fat tyres squash on every kick
        squash = st["ax"] > 0.72 - 0.35 * max(kick * 0.6, st["land"])
        rgb += c["tyre"] * ((front & (y < -0.72) & squash) * (0.35 + 0.65 * max(kick, st["land"])) * (scene != 2))[:, None]
        if (ear.snap or s.drop) and len(st["glints"]) < 4:
            st["glints"].append([0.0, 1.0 if beats % 2 else -1.0])
    # chrome flying off the bumpers, out from the middle and back down the sides
    for one in st["glints"]:
        one[0] += step
        far = 0.1 + 1.7 * one[0]
        path = np.where(front, st["ax"], 1.7 - g.z)
        bit = rail & (y * one[1] > 0) & (np.abs(path - far) < 0.085) & (front | (st["ax"] > 0.70))
        rgb[bit] = c["chrome"] * float(np.clip(1.7 - one[0], 0, 1))
    st["glints"] = [v for v in st["glints"] if v[0] < 1.7]
    rgb *= s.light

    # --- the chords: the bumper, a chrome bar that jumps between lintel and sill and leans with the pitch ---
    shine = max(st["bump"], 0.5 * h.level * (h.since < 1)) * alive * s.hero_light
    if shine > 0.03:
        bar = front & (y * st["high"] > 0.70) & (np.abs(g.x - st["where"]) < 0.26)
        rgb[bar] *= 1 - 0.9 * min(1.0, shine)
        rgb += c["chrome"] * (bar * shine)[:, None]
