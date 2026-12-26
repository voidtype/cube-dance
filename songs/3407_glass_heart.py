"""A sign shop bends one heart, and the drop switches it on.

The front face is the workbench. A straight glass tube lies along the bottom over a ribbon of blue
flame. Each kick heats a joint until it glows apricot, and every eight bars the tube folds a bit
further up the front posts, until it is a heart: two humps in the top corners, a dark cleft between
them, a point at the bottom, and dead clear glass. In a breakdown the glass only breathes with the voice, and
the build is the pump, sucking the last colour down to the point. The drop throws the switch: neon
races down both sides from the cleft, meets at the point with a buzz, and a second, bigger heart
lights round the first. Each syllable is a spark running down both sides at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Like Love (I Love Love) - Extended", "artist": "Solitaire", "bpm": 126.98, "seconds": 504}
SWATCHES = {"glass": "#9fc4ff", "flame": "#1238ff", "tip": "#38b6ff", "hot": "#ff8a2a", "berry": "#ff0f4f",
            "peach": "#ff7a30", "violet": "#8a1cff", "aqua": "#19d8e8", "spark": "#ffe6d8"}
JOINTS = (1.0, 0.75, 0.5, 0.25, 0.62, 0.38)
FOLD = (0.74, 0.56, 0.36, 0.14, 0.0)  # how far up the front the glass has been bent, act by act


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz.T / 1.3).astype(np.float32)
    t = np.linspace(0, np.pi, 400)
    hx = 16 * np.sin(t) ** 3
    hy = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    turn = np.maximum.accumulate(np.arctan2(hx, hy))
    angle = np.arctan2(np.abs(x), y)
    size = np.hypot(x, y) / np.interp(angle, turn, np.hypot(hx, hy) / 16)
    front, back = np.clip((z - 0.72) * 20, 0, 1), np.clip((-z - 0.72) * 20, 0, 1)
    cleft = np.clip((np.abs(x) - 0.40) * 14, 0, 1)  # the notch between the humps, wide enough to see from far off
    cleft[y < 0.7] = 1
    outer = np.maximum(np.abs(x), np.abs(y)) > 0.9
    return {"hero": Hero("voice", 380, 1400), "score": Score(), "at": g, "x": x, "y": y, "z": z,
            "w": (angle / np.pi).astype(np.float32), "size": size.astype(np.float32),
            "cleft": cleft, "heart": (cleft * np.clip((1.46 - size) * 14, 0, 1)).astype(np.float32),
            "front": front.astype(np.float32), "back": back.astype(np.float32),
            "between": (1 - np.maximum(front, back)).astype(np.float32),
            "outer": outer.astype(np.float32), "inner": (~outer).astype(np.float32),
            "bent": 0.0, "neon": 0.0, "big": 0.0, "sparks": [], "glints": [], "heat": 0.0, "joint": 1.0,
            "blow": 0.0, "gas": 0.0, "flip": 0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    beats = dt / span
    w, x, y, z = st["w"], st["x"], st["y"], st["z"]
    front, back, between, heart = st["front"], st["back"], st["between"], st["heart"]
    if f.discontinuity:
        st["sparks"], st["glints"] = [], []
        st["neon"] = st["big"] = 0.0

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    def add(tone, amount):
        tones.append(tone), amounts.append(amount)

    def pour():  # one sum for everything drawn so far
        if tones:
            np.add(rgb, np.stack(amounts, 1).astype(np.float32) @ np.stack(tones), out=rgb)
            tones.clear(), amounts.clear()

    tones, amounts = [], []
    alive = min(1.0, 3 * f.energy)
    power = s.drops > 0 and (s.since < 20 or s.drive > 0.45)
    ease("neon", float(power), 0.05, 1.5)
    ease("big", max(s.storm * power, 0.0), 0.3, 1.5)
    neon, big = st["neon"], st["big"]
    shop = 1 - neon
    if ear.beat:
        st["flip"] += 1
        st["heat"], st["joint"] = 1.0, JOINTS[st["flip"] % len(JOINTS)]
    st["heat"] *= np.exp(-beats / 0.7)
    heat = st["heat"]
    st["blow"] += beats * (0.6 + 1.2 * ear.rumble)
    st["gas"] += beats * (1.0 + 1.0 * big)

    # --- the workshop: flame, glass, and one more fold every eight bars ------------------------
    if shop > 0.02:
        act = min(4, s.opened // 32) if not s.drops and s.drive > 0.4 else 4
        ease("bent", float(act), 1.2)
        low = float(np.interp(st["bent"], range(5), FOLD))
        limit = 2.6 - 1.14 * max(0.0, st["bent"] - 2) / 2  # the bottom corners let go as the heart closes
        tube = np.clip((w - low) * 25, 0, 1) * np.clip((limit - st["size"]) * 14, 0, 1)
        if st["bent"] > 3.9:
            tube = heart
        lick = 0.5 + 0.3 * np.sin(7 * x + 4 * z + 5.1 * st["blow"]) + 0.2 * np.sin(17 * x - 9 * z - 8.3 * st["blow"])
        tall = -0.98 + (0.12 + 0.75 * ear.rumble) * lick * s.drive
        flame = np.clip((tall - y) * 9, 0, 1) * (0.35 + 0.65 * lick) * (0.12 + 0.88 * s.drive) * shop * alive
        add(c["flame"], flame * 0.9)
        add(c["tip"], flame * np.clip(1 - (tall - y) * 6, 0, 1) * 0.5)
        breath = 0.8 + 0.2 * np.sin(1.6 * st["blow"])
        add(c["glass"], tube * (front * 0.30 + back * 0.10) * breath * shop * alive)
        # the joint under the flame, on both sides at once
        soft = np.clip(1.5 - np.abs(w - st["joint"]) / (0.05 + 0.05 * heat), 0, 1)
        add(c["hot"], soft * np.clip((2.6 - st["size"]) * 14, 0, 1) * (front + 0.4 * back) * heat * s.drive * shop * 1.1)
        # what colour there is follows the voice, and the pump pulls it down to the point
        left = np.clip((s.togo - 1) / 18, 0, 1) if s.togo < 19 else 1.0
        full = np.clip((w - (1 - left)) * 12, 0, 1)
        calm = 1 - s.drive
        add(c["berry"], heart * full * (front * (0.16 + 0.62 * h.level) + back * 0.25 * h.level) * calm * shop * alive)
        edge = np.clip(1.5 - np.abs(w - (1 - left)) / 0.035, 0, 1) * (left < 1)
        add(c["peach"], edge * heart * (front + 0.5 * between) * calm * shop)
        if ear.snap and s.drive > 0.5 and len(st["glints"]) < 4:
            st["glints"].append(0.0)
        for i, go in enumerate(st["glints"]):  # a glint slides up the glass from the point
            add(c["spark"], np.clip(1.5 - np.abs(w - (1 - go)) / 0.05, 0, 1) * tube * front * 0.75 * shop)
        st["glints"] = [go + beats * 0.9 for go in st["glints"] if go < 1.1]

    # --- the sign -----------------------------------------------------------------------------
    if neon > 0.02:
        since = s.since
        lit = np.clip((since * 1.15 - w) * 14, 0, 1)          # both ends run down to the point
        lit2 = np.clip(((since - 1.5) * 0.9 - (1 - w)) * 14, 0, 1)  # the bigger one climbs back up
        pair = (("berry", "peach"), ("berry", "violet"), ("violet", "aqua"), ("berry", "peach"))[(s.drops - 1) % 4]
        one, two = c[pair[0]], c[pair[1]]
        kick = ear.thump
        scene = (s.scene + s.drops - 1) % 4 if big > 0.4 else 4
        a = st["inner"] * (0.16 + 0.95 * kick)
        b = st["outer"] * (1.0 - 0.85 * kick)
        depth = back * (0.12 + 0.5 * kick) + between * np.clip(0.9 - np.abs(z - 0.75 + 1.5 * (1 - kick)) * 5, 0, 1)
        if scene == 1:    # hearts fly out of the back and through the front, one a beat
            hoop = np.clip(1.4 - np.abs((z + 1.25) / 2.5 - st["gas"] % 2 * 0.62) / 0.16, 0, 1)
            depth = between * hoop * 1.1 + back * (0.15 + hoop)
            a, b = a, b * (0.4 + 0.8 * hoop)
        elif scene == 2:  # the two halves take turns
            side = np.clip(0.5 + x * 12 * (1 if st["flip"] % 2 else -1), 0, 1)
            a, b = a * (0.12 + 1.1 * side), b * (0.12 + 1.1 * (1 - side))
            depth = depth * (0.3 + side)
        elif scene == 3:  # the gas breaks into beads that pour down to the point
            bead = np.clip(2.2 * np.sin(2 * np.pi * (5 * w - st["gas"])) + 0.6, 0, 1)
            bead2 = np.clip(2.2 * np.sin(2 * np.pi * (5 * w + st["gas"])) + 0.6, 0, 1)
            a, b, depth = a * (0.08 + 1.25 * bead), b * (0.08 + 1.15 * bead2), depth * (0.2 + bead)
        grow = 1 + 0.12 * kick  # the whole shape swells with the kick
        shape = st["cleft"] * np.clip((1.46 * grow - st["size"]) * 14, 0, 1)
        add(one, shape * lit * (front * a * 1.25 + depth * st["inner"]) * neon)
        add(two, shape * lit2 * (front * b * 1.25 + depth * st["outer"]) * big * neon)
        # before the bigger heart has its gas it's empty glass
        add(c["glass"], heart * front * st["outer"] * (1 - lit2 * big) * 0.09 * neon)
        # the electrodes, racing, and the buzz where they meet
        if since < 1.2:
            add(c["spark"], np.clip(1.5 - np.abs(w - since * 1.15) / 0.07, 0, 1) * heart * (front + 0.6 * back) * 1.2)
        elif since < 3:
            buzz = np.exp(-(since - 0.9) / 0.6) * (0.7 + 0.3 * np.sin(45 * since))
            add(c["spark"], np.clip((w - 0.80) * 9, 0, 1) * heart * front * buzz)
        # the bass still burns blue under it, and the snare jumps across the cleft
        glow = np.clip((-0.80 - y) * 9, 0, 1) * (st["size"] > 1.75) * front
        add(c["flame"], glow * 0.45 * ear.rumble * neon)
        gap = np.clip((0.26 - np.abs(x)) * 14, 0, 1) * (y > 0.7) * front
        add(c["spark"], gap * ear.crack * 0.8 * s.drive * neon)

    pour()
    rgb *= (1 - 0.28 * h.shine) * s.light

    # --- the voice: a spark down both sides for each syllable -----------------------------------
    if h.note:
        st["sparks"] = st["sparks"][-3:] + [0.0]
    for go in st["sparks"]:
        head = np.clip(1.5 - np.abs(w - go) / 0.045, 0, 1)
        tail = np.clip(1 - (go - w) / 0.22, 0, 1) * (w < go)
        run = heart * front
        add(c["spark"], run * head * 1.1 * s.hero_light * alive)
        add(c["hot"] if shop > 0.5 else c["berry"], run * tail * 0.6 * s.hero_light * alive)
    st["sparks"] = [go + beats * 0.75 for go in st["sparks"] if go < 1.25]
    pour()
