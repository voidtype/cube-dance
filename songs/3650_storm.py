"""A waterspout walking in off the bay. A flat lid of slate cloud lies on the roof and choppy dark water fills the
floor. A crooked grey-green rope hangs from the cloud down one front post and feels about for the sea: each bass note
makes it reach lower, and it whips across to the other post. Where it nearly touches, the kick throws up white spray,
and claps send a wave along the whole front. In the breakdown the water lies almost still and the tide creeps up the
posts while the cloud flickers from inside on the lead.

At the drop it connects. The rope becomes a black twisting column as wide as the frame, seen only by the bands of sea
wound round it, and every kick drags a ring of foam off the floor, up through the bands and into the cloud, with
lightning on the claps. Then a funnel walks from post to post, and then two winds wind against each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Storm (feat. Chris Lorenzo)", "artist": "Justin Jay/Chris Lorenzo", "bpm": 124.0, "seconds": 374}
SWATCHES = {"slate": "#51688f", "rope": "#8fd8a4", "sea": "#00806e", "foam": "#e6fff4", "bolt": "#b9a6ff"}
LAYERS = ("slate", "rope", "sea", "foam", "bolt")


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    around = at.around.astype(np.float32)
    puffs = np.repeat(cube.rng.random(24), 1)  # lumps in the cloud, going round
    return {"hero": Hero("bass"), "lead": Hero("lead", 320, 1100), "score": Score(), "x": x, "y": y, "z": z,
            "around": around, "grain": at.grain, "puffs": puffs, "lid": y > 0.74, "floor": y < -0.84,
            "front": (z > 0.7).astype(np.float32),
            "near": np.where(z > 0.7, 1.0, np.where(z > -0.7, 0.5, 0.15)).astype(np.float32),
            "layers": np.zeros((cube.n, len(LAYERS)), np.float32),
            "clock": 0.0, "side": -1, "rope": -0.95, "reach": 0.4, "steps": 0, "spray": [], "waves": [], "rings": [],
            "bolts": [], "spin": 0.0, "roll": 0.0, "swell": 0.0, "walk": -0.8, "flick": 0.0, "flicks": 0}


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, lead, x, y, near = st["hero"], st["lead"], st["x"], st["y"], st["near"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    lead.hear(a, ear, dt, s.span)
    if f.discontinuity or s.drop:
        for name in ("spray", "waves", "rings", "bolts"):
            st[name].clear()
    if s.drop:
        st["clock"] = 0.0
        st["rings"] = [[0.0, 1.4], [-0.35, 1.0]]
        st["bolts"] = [[0.0, -1, 1.3], [0.0, 1, 1.3]]
    if beats > 0:
        st["clock"] += beats + 0.08 * ((a.beat - st["clock"] + 0.5) % 1.0 - 0.5)
    alive = min(1.0, 3 * f.energy)
    busy = s.drive
    hit = ear.thump * busy
    raging = s.drops > 0 and (s.storm > 0.7 or busy > 0.75)
    scene = (s.scene + s.drops - 1) % 3 if raging else -1
    out = st["layers"]
    out[:] = 0
    slate, rope, sea, foam, bolt = out.T

    # --- the lid: lumps of cloud rolling round the roof ---
    st["roll"] += beats * (0.10 + 0.55 * raging)
    lump = st["puffs"][((st["around"] * 24 + st["roll"]).astype(int)) % 24]
    slate += st["lid"] * near * np.where(lump > 0.45, 0.42 + 0.35 * hit, 0.0)
    if lead.note and alive > 0.2 and not raging:
        st["flick"], st["flicks"] = 1.0, st["flicks"] + 5
    st["flick"] *= np.exp(-beats / 0.6)
    if st["flick"] > 0.05:
        lit = np.abs((st["around"] * 24 + st["roll"]).astype(int) % 8 - st["flicks"] % 8) < 2
        bolt += st["lid"] * lit * near * st["flick"] * (1.0 - 0.4 * busy)

    # --- the sea: chop along the floor, and a tide up the posts when it's calm ---
    st["swell"] += beats * (0.12 + 0.30 * busy)
    chop = np.sin(9 * x + 5 * st["z"] - TAU * st["swell"]) > 0.15 - 0.5 * ear.rumble
    sea += st["floor"] * near * np.where(chop, 0.55 + 0.45 * hit, 0.10)
    calm = 1 - busy
    if calm > 0.05 and not raging:
        tide = -0.35 + 0.42 * np.sin(TAU * st["swell"] * 0.5) + 0.12 * np.sin(4 * x + TAU * st["swell"])
        line = np.abs(y - tide) < 0.07
        sea += ((y < tide) * ((3.5 * (tide - y)) % 1.0 < 0.30) * 0.45 + line * 0.9) * near * calm

    # --- what kicks and claps throw up, in every part of the song ---
    if ear.beat and busy > 0.5:
        st["steps"] += 1
        if raging:
            st["rings"] = st["rings"][-3:] + [[0.0, 1.0]]
        else:
            st["spray"] = st["spray"][-2:] + [[0.0, st["rope"]]]
    if ear.snap and busy > 0.5:
        if raging:
            last = st["bolts"][-1] if st["bolts"] else [9, 1, 0]
            if last[0] > 0.7:
                st["bolts"] = st["bolts"][-1:] + [[0.0, -last[1], 1.0]]
        elif not st["waves"] or st["waves"][-1][0] > 0.8:
            st["waves"] = st["waves"][-1:] + [[0.0, st["rope"]]]

    if not raging:
        # --- the rope: hangs down a post, whips over to the other one ---
        if (ear.beat and st["steps"] % 4 == 0 and busy > 0.5) or (busy <= 0.5 and ear.beat and ear.beats % 8 == 0):
            st["side"] = -st["side"]
        st["rope"] += (0.95 * st["side"] - st["rope"]) * (1 - np.exp(-beats / (0.16 if busy > 0.5 else 1.1)))
        low = -0.92 if h.on else -0.25 + 0.25 * np.sin(TAU * st["swell"] * 0.7)
        low = low * (0.45 + 0.55 * busy) + 0.25 * (1 - busy)
        st["reach"] += (low - st["reach"]) * (1 - np.exp(-beats / (0.10 if low < st["reach"] else 0.5)))
        crook = 0.13 * np.sin(5.5 * y + TAU * st["swell"] * 2) + 0.05 * np.sin(13 * y - TAU * st["swell"] * 3)
        off = np.abs(x - st["rope"] + crook)
        moving = min(1.0, 2 * abs(0.95 * st["side"] - st["rope"]))
        hung = (off < 0.17 + 0.22 * moving) & (y > st["reach"]) & (st["z"] > 0.55)
        twist = (3.2 * y + 2.5 * x + 2.0 * st["swell"]) % 1.0 < 0.72
        rope += hung * np.where(twist, 1.0, 0.25) * (0.75 + 0.45 * h.level)
        foam += (off < 0.34) * (np.abs(y - st["reach"]) < 0.06) * st["front"]  # the tip
        # later in the intro a fainter one hangs down the other post
        if s.opened > 48 and busy > 0.5:
            twin = (np.abs(x + st["rope"] - crook) < 0.17) & (y > 0.1 - 0.6 * ear.rumble) & (st["z"] > 0.55)
            rope += twin * twist * 0.65
        for drops in st["spray"]:
            drops[0] += beats
            up = -1.0 + 1.35 * np.sin(np.pi * min(1.0, drops[0] / 1.3))
            wide = 0.35 + 0.5 * drops[0]
            jet = (np.abs(x - drops[1]) < wide) * (y < up) * (y > up - 0.55) * (st["grain"] > 0.35 + 0.35 * drops[0])
            foam += jet * near * 1.1
        st["spray"] = [d for d in st["spray"] if d[0] < 1.3]
        for wave in st["waves"]:
            wave[0] += beats
            crest = np.abs(np.abs(x - wave[1]) - 2.1 * wave[0]) < 0.24
            foam += crest * (y < -0.55) * near * np.clip(1.3 - wave[0], 0, 1)
        st["waves"] = [w for w in st["waves"] if w[0] < 1.2]
    else:
        # --- connected: bands of sea wound round a black column ---
        way = 1 if s.drops % 2 else -1
        st["spin"] += way * beats * (0.20 + 0.10 * ear.rumble)
        gain = near + 0.10
        if scene == 1:  # a funnel that walks from post to post
            goal = 0.85 * (1 if (st["clock"] // 4) % 2 else -1)
            st["walk"] += (goal - st["walk"]) * (1 - np.exp(-beats / 0.45))
            ox, oz = x - st["walk"], st["z"] - 0.85
            far = np.sqrt(ox * ox + oz * oz) - (0.30 + 0.48 * (y + 1))
            turn = np.arctan2(oz, ox) / TAU
            wound = (2 * (turn - 3 * st["spin"]) + 2.2 * y) % 1.0
            arm = (far < 0) * (wound < 0.50)
            edge = (np.abs(far) < 0.07) * (y > -0.8)
            sea += arm * gain * (0.75 + 0.45 * hit)
            rope += edge * gain * 0.9
            # the kick throws the sea up the other post
            up = -1.0 + 1.5 * hit
            foam += (x * st["walk"] < 0) * (np.abs(x) > 0.7) * (y < up) * (st["grain"] > 0.4) * st["front"] * 0.9
        else:
            wound = (3 * (st["around"] - st["spin"]) - 0.95 * way * y) % 1.0
            wide = 0.34 + 0.10 * ear.rumble if scene == 0 else 0.26
            arm = wound < wide
            sea += arm * gain * (0.80 + 0.45 * hit)
            rope += ((wound > wide - 0.09) & arm) * gain * 0.9
            if scene == 2:  # a second wind the other way. Where they cross it goes white
                other = (3 * (st["around"] + 0.8 * st["spin"]) + 0.95 * way * y) % 1.0 < 0.24
                rope += (other & ~arm) * gain * (0.60 + 0.35 * hit)
                foam += (other & arm) * gain * 1.0
                arm = arm | other
        for ring in st["rings"]:  # foam dragged up into the cloud
            ring[0] += beats
            if ring[0] > 0:
                at = -1.05 + 1.5 * ring[0] ** 1.2
                band = (np.abs(y - at) < 0.17) * near
                foam += band * np.where(arm, 1.0, 0.45) * ring[1]
        st["rings"] = [r for r in st["rings"] if r[0] < 1.5]
        for one in st["bolts"]:
            glow = np.exp(-max(0.0, one[0]) / 0.22) * one[2]
            one[0] += beats
            jag = 0.07 * np.sign(np.sin(11 * y + 3 * one[1]))
            path = (np.abs(x - one[1] * 0.93 + jag) < 0.12) & (y > 1 - 7 * (one[0] + 0.1))
            fork = st["lid"] & (x * one[1] > 0)
            bolt += (path | fork) * st["front"] * glow * 1.2
        st["bolts"] = [b for b in st["bolts"] if b[0] < 1.0]
    rgb += (out @ np.array([c[k] for k in LAYERS], np.float32)) * np.float32(alive)
    rgb *= np.where(rope + foam > 0.05, s.hero_light, s.light)[:, None]
