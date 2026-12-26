"""The upside-down model an architect hung from his ceiling: loops of brass chain droop from the roof with bags of
vermilion shot at the joints, all swinging their hips to the beat over a dark mirror floor, one more chain for every
phrase. The drop turns the whole world over, front face first, and what hung now stands: ochre honeycomb towers with
vermilion tips and a row of arches, still dancing. When the breath runs out it all rolls back and hangs again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "La Danza (David Penn Extended Remix)", "artist": "John Summit", "bpm": 125, "seconds": 307}
SWATCHES = {"brass": "#ffb52e", "ochre": "#c96f08", "shot": "#ff2408", "mirror": "#0d5560", "shine": "#fff0b8"}
REACH = (0.30, 0.52, 0.74, 0.96)  # how far down each chain hangs
LOOPS = (2, 1, 3, 2)
BAG = (-0.75, 0.25, 0.75, -0.25)  # where the big bag of shot swings to along the front


def setup(cube):
    g = Place(cube)
    wide = np.abs(g.z) >= np.abs(g.x)
    u = np.where(wide, g.x, g.z).astype(np.float32)
    cell = (g.up * 11 + 0.5 * (g.run % 2)) % 1.0
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "at": g, "u": u, "y": g.y.astype(np.float32), "z": g.z.astype(np.float32),
            "front": (g.z > 0.72).astype(np.float32), "comb": ((cell > 0.42) * (0.55 + 0.45 * g.lane)).astype(np.float32),
            "link": (np.sin(g.up * 90) > -0.35).astype(np.float32),
            "sway": 0.0, "hip": 1, "turn": 0.0, "goal": 0.0, "stand": False, "flare": 0.0, "bag": 0.0, "step": 0,
            "pulse": 0.0, "drift": 0.0, "chains": 1.0, "scene": 0}


def hard(d, half, soft=0.02):
    return np.clip((half - np.abs(d)) / soft + 0.5, 0, 1)


def render(f, rgb):
    st, g, h, c = f.state, f.state["at"], f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, time):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / time)))

    # Standing or hanging
    was = st["stand"]
    st["stand"] = s.since < 16 or s.storm > (0.30 if was else 0.62)
    if st["stand"] != was:
        st["goal"] += np.pi
        st["scene"] = s.scene
    elif st["stand"] and s.scene != st["scene"]:  # later drops go right over again at each new scene
        st["scene"] = s.scene
        if s.drops >= 2 and s.scene % 2 == 0:
            st["goal"] += 2 * np.pi
    st["turn"] += np.clip(st["goal"] - st["turn"], 0, beats * (3.6 if st["stand"] else 0.9))
    if st["turn"] > 4 * np.pi and st["turn"] == st["goal"]:
        st["goal"] = st["turn"] = st["goal"] % (2 * np.pi)
    turning = st["goal"] - st["turn"] > 0.02
    spun = float(np.cos(st["turn"])), float(np.sin(st["turn"]))
    deep = 0.5 - 0.5 * (st["y"] * spun[0] + st["z"] * spun[1])  # 0 at the ceiling it hangs from, or the ground it stands on
    stand = st["stand"]

    # The hips: a push to one side on every beat
    if ear.beat:
        st["hip"] = -st["hip"]
    if ear.kick or ear.beat:
        st["pulse"] = 1.0
    st["pulse"] *= np.exp(-beats / 0.35)
    ease("sway", st["hip"] * (0.10 + 0.13 * s.drive), 0.22)
    st["drift"] += beats / 16 * (1 if s.scene % 2 else 0) * stand
    if h.note:
        st["step"] += 1
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.45)
    ease("bag", BAG[st["step"] % 4], 0.16)

    n = LOOPS[s.scene % 4] if stand else 2
    ease("chains", 4.0 if stand else 1.0 + min(3, s.opened // 32 + (1 if s.drops else 0)), 0.8)
    tight = 1.0 if stand else float(np.clip(s.togo / 8, 0.2, 1))  # the chains are drawn up before it turns
    near = deep < 0.14
    for k, reach in enumerate(REACH):
        there = float(np.clip(st["chains"] - k, 0, 1))
        if there < 0.02:
            break
        lean = st["sway"] * (1 + 0.35 * k) * (-1 if k % 2 else 1)
        v = (st["u"] * n / 2 + 0.25 + 0.17 * k + lean + st["drift"]) % 1.0
        belly = 1 - np.square(2 * v - 1)
        hem = reach * tight * (0.40 + 0.60 * belly)
        lit = 0.55 + 0.45 * st["pulse"] + 0.5 * st["flare"] * (st["step"] % 4 == k)
        if stand and k == 3:
            # Towers: honeycomb walls up to the hem, each with a vermilion tip
            body = (deep < hem) * ~near * st["comb"]
            rgb += c["ochre"] * (body * 0.85 * (0.65 + 0.35 * st["pulse"]))[:, None]
        chain = hard(deep - hem, 0.032 if stand else 0.028) * ~near
        if stand:
            tone = c["shot"] if k in (1, 3) else c["brass"]
            rgb += tone * (chain * lit * 1.1)[:, None]
        else:
            rgb += c["brass"] * (chain * lit * there * alive)[:, None]
            knot = hard(deep - hem - 0.052, 0.022) * ~near
            rgb += c["shot"] * (knot * there * alive * (0.45 + 0.55 * st["pulse"]))[:, None]
        if k == 0:
            # Along the ceiling or the ground: a row of loops, a bag at each joint
            row = near * (belly > (0.66 if stand else 0.78))
            rgb += (c["brass"] if not stand else c["ochre"] * 1.2) * (row * lit * (1.25 if stand else 0.65) * alive)[:, None]
            joint = near * (belly < 0.17)
            rgb += c["shot"] * (joint * (0.45 + 0.6 * st["pulse"]) * alive)[:, None]
            # and the mirror at the far end, a dim copy that sways the other way
            if not stand:
                u2 = (st["u"] * n / 2 + 0.25 - lean) % 1.0
                glass = (deep > 0.86) * (np.abs(u2 - 0.5) < 0.15)
                rgb += c["mirror"] * (glass * (0.55 + 0.5 * ear.rumble) * alive * tight)[:, None]
    if turning and s.since < 6:
        rgb += c["shine"] * (hard(deep - 0.5, 0.07) * 0.9)[:, None]  # the horizon rolls past as it goes over

    rgb *= s.light * (1 - 0.35 * h.shine)
    # The hero: one heavy bag of shot swinging along the front with the brass, and its reflection
    size = (0.13 + 0.09 * h.level + 0.05 * st["flare"]) * f.size
    glow = st["front"] * alive * s.hero_light * (0.35 + 0.65 * max(h.shine, st["flare"]))
    bag = hard(g.x - st["bag"], size, 0.05) * glow * (np.abs(g.y) > 0.8)
    bag = bag * np.where(deep < 0.5, 1.0, 0.5)
    m = np.clip(bag, 0, 1)[:, None]
    rgb *= 1 - m
    rgb += (c["shot"] + (c["shine"] - c["shot"]) * st["flare"]) * m * 1.15
