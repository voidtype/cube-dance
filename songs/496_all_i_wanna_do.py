"""Matches struck in a bar at noon, opposite a car wash. One match is dragged along the top rail, flares,
and burns down a single post, jumping at each word she sings, until it's dropped and somebody lights
another at the next post. Across the bar two soapy blue brushes turn, against each other, slinging foam. Then
a fat orange sun comes up over the boulevard and floods low along the floor, sliced by the shadows of palm
trees. It starts and ends with just the match."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "All I Wanna Do", "artist": "Sheryl Crow", "bpm": 120.11, "seconds": 274}
SWATCHES = {"flame": "#ffb020", "heart": "#fff4d0", "gas": "#2038ff", "ember": "#ff2a00", "stick": "#c88850",
            "soap": "#0a84ff", "foam": "#c8f0ff", "sun": "#ff6a00", "haze": "#ff1e28"}
TOPS = (7, 3, 2, 6)  # the top corner of each post, going round
STRIKE, BURN, FALL, REST = 1.0, 20.0, 0.8, 1.7  # beats in the life of a match


def setup(cube):
    at = Place(cube)
    own = [np.flatnonzero((np.abs(at.x) > 0.72) & (np.abs(at.z) > 0.72) & (at.quarter == q)) for q in range(4)]
    brush = []
    for q in range(4):  # a tall roller round each post, whose bristles just reach the rails
        x, z = np.array([1, -1, -1, 1])[q], np.array([1, 1, -1, -1])[q]
        dx, dz = at.x - x * 0.62, at.z - z * 0.62
        near = np.flatnonzero((np.abs(at.x - x) < 0.72) & (np.abs(at.z - z) < 0.72) & (np.hypot(dx, dz) < 0.73))
        turn = np.arctan2(dz, dx)[near] / (2 * np.pi)
        brush.append((near, turn.astype(np.float32), at.up[near].astype(np.float32),
                      np.hypot(dx, dz)[near].astype(np.float32)))
    floor = np.flatnonzero(at.up < 0.62)
    return {"hero": Hero("voice", 260, 1100), "score": Score(fade=False), "at": at, "own": own, "brush": brush,
            "floor": floor, "age": 0.0, "post": 0, "flare": 0.0, "wash": np.zeros(4), "spin": 0.0, "squash": 0.0,
            "sun": 0.0, "sunny": 0.0, "scene": 0, "side": 0, "beam": 0.0, "clock": 0.0, "tall": 0.0, "thump": 0.0}


def render(f, rgb):
    st, c, dt, cube = f.state, f.colour, f.dt, f.cube
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["sun"] = st["sunny"] = 0.0
    alive = min(1.0, 0.35 + 3 * f.energy)
    st["clock"] += beats
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.4)
    here = s.drops > 0 or s.opened > 24
    band = s.drive > 0.45 and here  # more than a voice and a guitar

    # --- the sun over the boulevard
    if s.scene != st["scene"]:
        st["scene"] = s.scene
        if s.scene % 2 == 1:
            st["sunny"], st["side"] = 32.0, st["side"] + 1
    if s.drop or ear.drop:
        st["sunny"] = max(st["sunny"], 16.0)
    st["sunny"] = max(0.0, st["sunny"] - beats)
    up = st["sunny"] > 0 and band
    st["sun"] += (up - st["sun"]) * (1 - np.exp(-beats / (0.8 if up else 2.0)))
    sun = st["sun"]
    if sun > 0.02:
        i = st["floor"]
        x, z, y = at.x[i], at.z[i], at.up[i] * 2
        for _ in range(st["side"] % 4):
            x, z = z, -x
        away = np.sqrt(x * x + (z - 1) ** 2 + (1.25 * (y - 0.1)) ** 2)
        size = sun * (1.62 + 0.16 * st["thump"])
        st["beam"] += beats
        palms = np.abs((x * 0.9 + 0.35 * z + 0.05 * st["beam"]) % 0.62 - 0.31) > 0.055  # their trunks
        disc = np.clip((size - away) / 0.04, 0, 1) * palms
        core = np.clip(1.15 - away / max(size, 0.1), 0, 1)[:, None]
        rgb[i] += (c["haze"] * (1 - core) + c["sun"] * core) * (disc * (0.85 + 0.25 * st["thump"]) * alive)[:, None]
        rim = np.clip(1.5 - 1.5 * np.abs(away - size) / 0.09, 0, 1)
        rgb[i] += c["flame"] * (rim * 0.8 * sun * alive)[:, None]

    # --- the car wash, on the two posts across from the match
    st["spin"] += beats * (0.22 + 0.10 * ear.rumble)
    for q in range(4):
        far = (q - st["post"]) % 4 in (2, 3) and here
        st["wash"][q] += (far * (0.25 + 0.75 * band) - st["wash"][q]) * (1 - np.exp(-beats / 1.2))
        much = st["wash"][q] * (1 - 0.65 * sun)
        if much < 0.02:
            continue
        i, turn, high, out = st["brush"][q]
        way = 1 if q % 2 else -1
        bristle = (3 * turn + way * (2.2 * high - st["spin"] * 1.5)) % 1.0
        reach = out < 0.62 + 0.10 * st["thump"]  # it squashes against the car on the beat
        on = (bristle < 0.36) * reach
        rgb[i] += c["soap"] * (on * much * (0.65 + 0.35 * st["thump"]) * alive)[:, None]
        suds = reach * (np.abs(bristle - 0.38) < 0.035)
        drip = (at.grain[i] > 0.93) * ((high + at.lane[i] + 0.12 * st["clock"]) % 0.5 < 0.13)
        rgb[i] += c["foam"] * ((suds * 0.7 + drip * 0.8 * (0.3 + 0.7 * ear.air)) * much * alive)[:, None]

    # --- the match
    rgb *= 1 - 0.40 * h.shine
    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.35)
    st["age"] += beats
    if st["age"] > STRIKE + BURN + FALL + REST:
        st["age"], st["post"] = 0.0, (st["post"] + 1) % 4
    age, q = st["age"], st["post"]
    i = st["own"][q]
    high, lane = at.up[i], at.lane[i]
    if age < STRIKE:  # dragged along the top rail from the last post, spitting
        idx, along = cube.route(TOPS[q - 1], TOPS[q])
        head = (age / STRIKE) ** 1.5 * 1.05
        streak = np.clip(1 - (head - along) / 0.35, 0, 1) * (along < head)
        spit = at.grain[idx] > 0.35
        rgb[idx] += (c["ember"] * (streak * spit)[:, None] + c["heart"] * (np.abs(along - head) < 0.05)[:, None])
        return
    age -= STRIKE
    if age < BURN:
        new = np.exp(-age / 0.8)
        y = 0.80 - 0.68 * age / BURN
        want = 0.13 + 0.09 * h.level * h.on + 0.09 * st["flare"] + 0.10 * new
        st["tall"] += (want - st["tall"]) * (1 - np.exp(-beats / 0.12))
        t = st["clock"]
        lick = 0.74 + 0.20 * np.sin(5.3 * t + 40 * lane) + 0.14 * np.sin(8.9 * t + 71 * lane)
        d = (high - y) / (st["tall"] * lick)  # 0 at the wick, 1 at each tongue's tip
        inside = (d > 0) & (d < 1)
        hot = np.clip(1.25 - 1.5 * d, 0, 1)[:, None]
        fire = (c["ember"] * np.clip(1.2 * d, 0, 1)[:, None] + c["flame"] * np.clip(1.3 - d, 0, 1)[:, None]) * (1 - hot) + c["heart"] * hot
        lit = (0.85 + 0.35 * st["flare"] + 0.4 * new) * alive
        wick = (high <= y) & (high > y - 0.035)
        stick = high <= y - 0.035
        char = (d >= 1) & (at.grain[i] > 0.90) & (high < y + 0.45)
        rgb[i] = 0.0
        rgb[i] += fire * (inside * lit)[:, None]
        rgb[i] += c["gas"] * (wick * 0.9 * alive)[:, None]
        rgb[i] += c["stick"] * (stick * 0.13)[:, None]
        rgb[i] += c["ember"] * (char * 0.45 * (0.5 + 0.5 * np.sin(3 * t + 60 * at.grain[i])))[:, None]
        return
    age -= BURN
    if age < FALL:  # ow. It goes out on the floor and rolls a little
        idx, along = cube.route(TOPS[q] ^ 2, TOPS[(q + 1) % 4] ^ 2)
        roll = 0.55 * age / FALL
        rgb[idx] += c["flame"] * ((np.abs(along - roll) < 0.07) * (1.1 - 0.7 * age / FALL))[:, None]
        rgb[idx] += c["ember"] * ((along < roll) * 0.35)[:, None]
        return
    puff = (age - FALL) / REST
    smoke = np.abs(high - 0.12 - 0.8 * puff) < 0.05 + 0.08 * puff
    rgb[i] += c["foam"] * (smoke * 0.28 * (1 - puff))[:, None]
