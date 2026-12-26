"""A ship's speaking tube, bridge to engine room: one brass pipe down the front right post with a flared mouth at
each end. Every time the voice asks, a puff of pale apricot is blown in at the top, slides down and waits, and
nothing comes back. The puffs queue up the pipe, then along the floor and on round the front, nudged by each kick.
The drop is the answer: a roar of furnace red shoots up the post, blows the whistle and rattles the ceiling."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tell Me", "artist": "No Mana", "bpm": 128, "seconds": 398}
SWATCHES = {"brass": "#c07a1c", "puff": "#ffc79a", "fire": "#ff2a08", "coal": "#a00c04", "steam": "#fff1dc"}
ROOM = 23      # puffs that fit round the front
APART = 0.168  # edges between two puffs in the queue


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    right, floor, left = (x >= np.abs(y)), (-y > np.abs(x)), (-x >= np.abs(y))
    # The way a question goes: down the right post 0-1, along the floor 1-2, up the left post 2-3, the roof 3-4
    ask = np.where(right, (1 - y) / 2, np.where(floor, 1 + (1 - x) / 2, np.where(left, 2 + (y + 1) / 2, 3 + (x + 1) / 2)))
    deep = np.abs(z) < 0.72
    corner = np.where(x > 0, np.where(y > 0, 0.0, 1.0), np.where(y > 0, 3.0, 2.0))
    back = (1 - z) / 2
    ask = np.where(deep, corner + 0.55 * back, ask)
    # The way an answer goes: up the right post, over the roof, down the left, back along the floor
    answer = (1 - np.where(deep, corner, ask)) % 4 + np.where(deep, 0.55 * back, 0)
    # or out from the middle of the floor, up both posts at once, to meet in the middle of the roof
    ax = np.abs(x)
    pair = np.where(right | left, (y + 1) / 2, np.where(floor, ax - 1, 2 - ax))
    pair = np.where(deep, np.where(y > 0, 1.0, 0.0) + 0.55 * back, pair)
    near = (~deep) & (z > 0)
    mouth = [np.sqrt((x - a) ** 2 + (y - 1) ** 2 + (z - 1) ** 2) for a in (1, -1)]
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "ask": ask.astype(np.float32),
            "answer": answer.astype(np.float32), "pair": pair.astype(np.float32),
            "weight": np.where(near, 1.0, np.where(deep, 0.6, 0.0)).astype(np.float32),
            "all": np.where(near, 1.0, np.where(deep, 0.75, 0.5)).astype(np.float32),
            "pipe": near & (x > 0.6), "brass": near & (x > 0.6) & at.corner, "low": near & (y < 0), "roof": y > 0.8,
            "cell": np.floor((x + z * 0.5) * 6).astype(int), "mouths": np.min(mouth, axis=0).astype(np.float32),
            "x": x.astype(np.float32), "y": y.astype(np.float32), "lick": (0.22 * at.lane).astype(np.float32),
            "puffs": [], "roars": [], "wait": 9.0, "kick": 0.0, "clap": 0.0, "bump": 9.0, "hot": 0.0, "slide": 0.0,
            "tick": 0, "blow": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span * (0 if f.freeze else 1)
    alive = min(1.0, 3 * f.energy)
    beating = s.drive > 0.4
    storm = s.storm if s.drops else 0.0
    wild = storm > 0.35 and s.togo > 32  # before the next answer, he goes back to asking
    scene = (s.scene + 2 * (s.drops - 1)) % 4 if wild else 0
    if f.discontinuity:
        st["puffs"].clear(), st["roars"].clear()
        st.update(wait=9.0, bump=9.0, kick=0.0, clap=0.0, hot=0.0)
    st["hot"] += (float(wild) - st["hot"]) * (1 - np.exp(-beats / (0.15 if wild else 2.0)))
    hot = st["hot"]
    st["kick"] *= np.exp(-beats / 0.4)
    st["clap"] *= np.exp(-beats / 0.45)
    st["blow"] *= np.exp(-beats / 1.6)
    st["wait"] += beats
    st["bump"] += beats
    if ear.kick:
        st["kick"], st["bump"] = 1.0, 0.0
    if ear.snap:
        st["clap"] = 1.0
        st["tick"] += 1

    # --- the questions: each one is blown in at the top and joins the queue ---
    puffs = st["puffs"]
    pressing = 0.45 if s.togo < 16 else 0.9 if s.togo < 40 else 1.8
    if not wild and alive > 0.3 and (h.note and st["wait"] > pressing or ear.beat and st["wait"] > 2.2 * pressing):
        puffs.append([-0.12, 0.0])
        st["wait"] = 0.0
        if len(puffs) > ROOM:
            puffs.pop(0)
    ends = 1.0 + max(0, len(puffs) - 6) * APART  # a full pipe pushes the first ones out along the floor
    for i, one in enumerate(puffs):
        goal = ends - i * APART
        step = goal - one[0]
        one[0] += np.sign(step) * min(abs(step), beats * (0.9 + 0.8 * (beating)))
        one[1] += beats
    ask = st["ask"]
    if hot < 0.98:
        calm = 1 - hot
        # The pipe itself: dim brass, its two mouths a little brighter and flashing on the clap
        rgb += (st["pipe"] * 0.15 * alive * calm)[:, None] * c["brass"]
        rgb += (st["brass"] * (0.30 + 0.65 * st["clap"] * s.drive) * alive * calm)[:, None] * c["brass"]
        light = np.zeros_like(ask)
        wave = st["bump"] * 2.2  # the kick bumps the queue from the top, and it travels
        for i, one in enumerate(puffs):
            gap = np.abs(ask - one[0])
            wide = 0.055 + 0.030 * np.exp(-np.square((one[0] - wave) / 0.45)) * s.drive
            fresh = np.exp(-max(0.0, one[1] - 0.6) / 1.5)
            shine = 0.34 + 0.55 * fresh + 0.40 * np.exp(-np.square((one[0] - wave) / 0.4)) * beating
            if i == len(puffs) - 1:
                shine += 0.4 * h.level
            np.maximum(light, np.clip((wide * f.size - gap) * 60, 0, 1) * shine, out=light)
        rgb += (light * st["weight"] * calm * alive)[:, None] * c["puff"]
        # The engine room hears it all: a sullen red under the floor on each kick, but no answer
        rgb += (st["low"] * (st["y"] < -0.9) * (0.10 + 0.42 * st["kick"] * s.drive) * calm * alive
                * np.clip((0.35 + 0.65 * st["kick"] - np.abs(st["x"])) * 10, 0, 1))[:, None] * c["coal"]

    # --- the answer: fire up the pipe on every kick ---
    roars = st["roars"]
    if s.drop:
        puffs.clear()
        roars[:] = [[0.35, 1.9, 2.4]]
        st["blow"] = 1.0
    elif wild and (ear.kick or ear.beat and ear.rumble > 0.4) and (not roars or roars[-1][0] > 0.45):
        roars.append([0.0, 1.0 if scene != 2 else 0.8, 1.5])
        del roars[:-4]
        puffs.clear()
    way = st["pair"] + 1.0 if scene in (1, 3) else st["answer"]
    if roars:
        heat = np.zeros_like(ask)
        tip = np.zeros_like(ask)
        for one in roars:
            one[0] += beats * one[2]
            behind = one[0] - way - st["lick"]
            body = np.clip(behind * 30, 0, 1) * np.clip((one[1] - behind) / one[1], 0, 1)
            np.maximum(heat, body, out=heat)
            np.maximum(tip, np.clip(behind * 30, 0, 1) * np.clip((0.26 - behind) * 20, 0, 1), out=tip)
        roars[:] = [one for one in roars if one[0] < 4.4 + one[1]]
        glow = st["all"] * alive * max(hot, 0.3)
        rgb += (heat * (0.45 + 0.75 * heat) * glow)[:, None] * (c["fire"] * (0.75 + 0.25 * ear.rumble))
        rgb += (tip * 0.85 * glow)[:, None] * c["puff"]
    if hot > 0.02:
        if scene == 2:  # still asking, against the fire: puffs run the other way
            st["slide"] += beats * 0.5
            spot = np.abs((ask * 2 - st["slide"]) % 1.0 - 0.5) < 0.13
            shine = spot * (0.35 + 0.65 * st["clap"]) * st["all"] * hot * alive
            rgb *= (1 - spot * hot)[:, None]
            rgb += shine[:, None] * c["puff"]
        if scene == 3:  # the furnace door: the floor burns and climbs the posts with the bass
            high = -0.85 + (0.9 * ear.rumble + 0.6 * st["kick"]) + 3 * (st["lick"] - 0.11)
            bed = np.clip((high - st["y"]) * 14, 0, 1) * st["all"] * hot * alive
            rgb += (bed * 0.55)[:, None] * c["fire"]
        # The ceiling rattles: loose plates, every other one, swapping on the clap
        plate = st["roof"] * ((st["cell"] + st["tick"]) % 2 == 0)
        rgb += (plate * (0.75 * st["clap"] + 0.25 * ear.air) * st["all"] * hot * alive)[:, None] * c["brass"]
        # The whistle is blown out of the top of the pipe
        size = 0.15 + 0.75 * st["blow"] + 0.35 * st["clap"]
        puff = np.clip((size - st["mouths"]) * 14, 0, 1) * max(st["blow"], 0.8 * st["clap"])
        rgb += (puff * hot * alive * (1.0 if scene in (1, 3) else np.where(st["x"] > 0, 1.0, 0.35)))[:, None] * c["steam"]
    rgb *= s.light
    if not wild and puffs and s.light < 0.95:  # before the answer only the last question is left
        gap = np.abs(ask - puffs[-1][0])
        rgb += (np.clip((0.07 - gap) * 60, 0, 1) * st["weight"] * (1 - s.light) * s.hero_light * 0.9)[:, None] * c["puff"]
