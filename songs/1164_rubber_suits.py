"""Two men in rubber suits wreck a cardboard city.

Knee-high tower blocks with tiny lemon windows ring the floor. In the verses a spiny moss-green bulk stomps in from
the left and a three-necked gold one from the right, one heavy step on each kick, while toy tanks on the ground
spit pink sparks up the posts on the snare. They circle with their heads down and the city shakes. The drop is the
grapple: locked together they slam from wall to wall across the front, green on one side of the seam and gold on
the other, tails sweeping whole districts dark. Then they breathe at each other along the roof and floor, and the
bass decides who is winning; then they stamp. For a moment a zip shows up the green one's back.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Showdown", "artist": "Virtual Riot/ShockOne", "bpm": 150.0, "seconds": 242}
SWATCHES = {"moss": "#2fd020", "gold": "#ffa800", "lemon": "#fff04a", "spark": "#ff2f9a", "teeth": "#fffbe8"}


def setup(cube):
    g, rng = Place(cube), cube.rng
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    fore = z > 0.6
    # The city: a skyline of blocks round the floor, each with its own height, and windows a hand apart
    round_ = np.floor(g.around * 40).astype(int) % 40
    height = rng.uniform(-0.72, -0.18, 40)[round_].astype(np.float32)
    pane = np.floor((np.asarray(cube.xyz) + 1.4) / 0.085).astype(int)
    window = ((pane.sum(axis=1) % 3) == 0) & (rng.random(cube.n) < 0.92)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "z": z,
            "fore": fore.astype(np.float32), "look": np.where(fore, 1.0, 0.45).astype(np.float32),
            "block": round_, "height": height, "window": window, "power": np.ones(40),
            "bx": np.array([np.cos((k + 0.5) / 40 * 2 * np.pi) for k in range(40)]),
            # spines lean one way on the green one, scales go round the gold one in bands
            "spine": ((x * 0.8 + y * 1.0 + z * 0.6) * 4.0 % 1.0).astype(np.float32),
            "band": ((np.abs(y) + np.abs(x) - 0.5 * z) * 3.2 % 1.0).astype(np.float32),
            "street": np.where(fore, 1.0, np.where(z > -0.2, 0.7, 0.1)).astype(np.float32), "post": g.post.astype(np.float32), "b": 0.0, "go": 0.0, "seam": 0.0,
            "dash": (x * 0.8 + y + z * 0.6) * 12 % 1.0 < 0.6, "zip": y * 9 % 1.0 < 0.4, "tank": np.array([-0.6, -0.1, 0.5]), "win": 0.0, "crawl": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span = s.ear, f.dt, s.span
    if f.discontinuity:
        st.update(b=0.0, go=0.0, seam=0.0, win=0.0)
        st["power"][:] = 1.0
    x, y, z, fore, look = st["x"], st["y"], st["z"], st["fore"], st["look"]
    beats = dt / span
    st["b"] = 0.0 if ear.beat else st["b"] + beats
    b = min(1.0, st["b"])
    n = ear.beats - s._began if s.drops else ear.beats
    alive, growl = float(min(1.0, 4 * f.energy)), float(h.level)
    lay = np.zeros((5, len(x)), np.float32)              # moss, gold, lemon, spark, teeth
    moss, gold, lemon, spark, teeth = lay

    near = float(np.clip((s.togo - 1) / 7, 0, 1)) if s.togo < 8 else 1.0
    goal = max(float(np.clip((s.storm - 0.4) / 0.4, 0, 1)), 0.9 * float(s.drive > 0.75) if s.drops > 1 else 0.0)
    if near < 1 and s.since > 4:
        goal = 0.0
    st["go"] += (goal - st["go"]) * (1 - np.exp(-dt / (0.03 if s.since < 1 else 0.4)))
    go = float(st["go"])
    calm = 1 - go
    scene = (s.scene + (s.drops > 2)) % 3 if s.since >= 16 else 0
    st["crawl"] += beats * (0.25 + 0.9 * growl)
    spines = (st["spine"] + st["crawl"] * 0.5) % 1.0 < 0.55
    scales = (st["band"] - st["crawl"] * 0.5) % 1.0 < 0.60

    # --- the city -----------------------------------------------------------------------------
    st["power"] += (1 - st["power"]) * (1 - np.exp(-beats / 6))       # the lights come back slowly
    shake = 0.07 * ear.thump * (0.4 + 0.6 * max(s.drive, go))
    up = (y < st["height"] + shake) & st["window"]
    on = st["power"][st["block"]].astype(np.float32)
    lemon += up * on * (alive * (0.55 + 0.25 * ear.thump) * (1 - 0.35 * go) * (0.35 + 0.65 * near)) * st["street"]

    # --- they circle ---------------------------------------------------------------------------
    if calm > 0.02:
        step = n % 16
        come = (step + min(1.0, 4 * b)) / 16              # a step closer on every beat, for four bars
        come = come if s.togo > 90 else 1 - 0.8 * near
        crouch = 0.35 + 0.45 * abs(((n + b) / 8) % 2 - 1)
        size = 0.20 + 0.28 * come + 0.08 * ear.thump * s.drive
        mean = float(calm * alive * (0.30 + 0.70 * near) * (0.75 + 0.35 * s.drive))
        flip = (n // 16) % 2 == 1                         # and change sides every time round
        side = -x if flip else x
        left, right = (side + 1) < size + 0.10, (1 - side) < size + 0.10
        body = (y < 2.0 * crouch - 0.55) | (y > 0.7) * (come > 0.55)
        moss += left * body * spines * fore * (mean * (0.60 + 0.45 * ear.thump + 0.25 * growl))
        for k in range(3):                                # three necks, each swaying by itself
            sway = float(-0.35 + 0.42 * k + 0.16 * np.sin((n + b) * 0.8 + 2.1 * k))
            neck = right * (np.abs(y - sway) < 0.12)
            gold[:] += neck * fore * (mean * 0.95)
        gold += right * (y < -0.55) * scales * fore * (mean * (0.55 + 0.45 * ear.thump))
        gold += ((side > 0.75 - 0.5 * size) & (y > 0.7)) * scales * fore * (mean * (0.45 + 0.4 * growl))
        eye = np.abs(y - (2.0 * crouch - 0.62)) < 0.05
        teeth += left * eye * fore * mean

    # --- toy tanks ------------------------------------------------------------------------------
    st["tank"] += beats * np.array([0.05, -0.07, 0.06]) * (1 + go)
    st["tank"][:] = (st["tank"] + 0.8) % 1.6 - 0.8
    shot = float(np.clip(1.3 * ear.crack - 0.15, 0, 1))
    for at in st["tank"]:
        spark += (np.abs(x - at) < 0.05) * (y < -0.6) * fore * (alive * near * (0.5 + 0.5 * shot))
    if shot > 0:
        flight = (1 - ear.crack) * 2.2 - 1.0              # tracer fire climbing the front posts
        trace = (np.abs(y - flight) < 0.16) * st["dash"]
        spark += trace * st["post"] * look * (alive * near * (0.35 + 0.65 * max(s.drive, go)) * min(1.0, 2 * shot))

    # --- the fight ---------------------------------------------------------------------------------
    if go > 0.02:
        power = float(go * alive)
        if scene == 0:
            # Locked together: thrown at the right wall on one beat, at the left one on the next
            to = 0.80 if n % 2 == 0 else -0.80
            seam = -to + 2 * to * min(1.0, 2.0 * b) ** 2
            st["seam"] = seam
            wide = 0.42 + 0.10 * growl
            d = x - seam
            bob = 0.25 * np.sin(np.pi * b)
            reach = (np.abs(y) > 0.7) | (np.abs(y - bob) < 0.75)
            moss += ((d < 0) & (d > -wide)) * reach * spines * look * (power * 1.1)
            gold += ((d >= 0) & (d < wide)) * reach * scales * look * (power * 1.1)
            teeth += (np.abs(d) < 0.05) * fore * power
            if b > 0.5:                                   # they hit the wall, and it lights from floor to roof
                hit = float(np.clip(1.6 - 1.5 * b, 0, 1))
                wall = x * np.sign(to) > 0.9
                (gold if to > 0 else moss)[:] += wall * look * (power * hit * 0.9)
                st["power"][st["bx"] * np.sign(to) > 0.45] = 0.0
            tail = np.abs(np.abs(z) - 0.9 * b) < 0.18      # tails take the side streets with them
            moss += tail * (1 - fore) * (x < 0) * spines * (power * 0.8)
            gold += tail * (1 - fore) * (x > 0) * scales * (power * 0.8)
        elif scene == 1:
            # Breath against breath, along the roof and the floor. The growl pushes the green one's forward.
            push = 1.3 * (h.pitch - 0.35) * growl + 0.45 * (1 if n % 4 < 2 else -1)
            st["win"] += (float(np.clip(push, -0.75, 0.75)) - st["win"]) * (1 - np.exp(-beats / 0.25))
            meet = st["win"]
            rail = np.abs(y) > 0.7
            flow = ((np.abs(x - meet) * 2.4 + 2.0 * (n + b)) % 1.0) < 0.45 + 0.35 * growl
            blast = 0.55 + 0.55 * growl
            moss += rail * (x < meet) * flow * fore * (power * blast)
            gold += rail * (x >= meet) * flow * fore * (power * blast)
            teeth += (np.abs(x - meet) < 0.10 + 0.10 * ear.thump) * rail * fore * power
            # and the bodies behind it heave on the drums
            tall = -0.6 + 1.6 * ear.thump
            moss += (x < -0.7) * (y < tall) * spines * look * (power * 0.9)
            gold += (x > 0.7) * (y < -0.6 + 1.6 * ear.crack) * scales * look * (power * 0.9)
        else:
            # Stamping: a foot comes down each beat, left then right, and the ground wave runs out from it
            foot = -1 if n % 2 == 0 else 1
            drop = 1.1 - 2.2 * min(1.0, 3.0 * b) ** 2
            leg = (x * foot > 0.7) & (y > drop)
            wave = 2.2 * max(0.0, b - 0.30) / 0.7
            ring = (np.abs((1 - x * foot) - wave) < 0.22) * (np.abs(y) > 0.7)
            tone, skin_ = (moss, spines) if foot < 0 else (gold, scales)
            tone += leg * skin_ * look * (power * 1.1)
            tone += ring * look * (power * float(b > 0.30) * (1.1 - 0.6 * b))
            other = gold if foot < 0 else moss
            other += (x * foot < -0.7) * (np.abs(y - 0.55 * np.sin(np.pi * b)) < 0.30) * look * (power * 0.8)
            if b > 0.33:
                st["power"][st["bx"] * foot > 0.6] = 0.0
        # The zip: once in every scene, a dotted white line runs up the green one's back
        if n % 32 >= 28:
            rise = -1 + 2.2 * (n % 4 + b) / 4
            teeth += st["post"] * fore * (x < 0) * (y < rise) * st["zip"] * power

    lay *= s.light

    # --- the grapple begins: they charge in from both walls and crash in the middle ----------------------
    if s.since < 4:
        t = s.since
        left = max(0.0, 1 - t / 4) ** 1.2
        edge = max(0.0, 1 - 2.2 * t) if t < 0.5 else 1.3 * (t - 0.5)
        crash = np.abs(x) > edge if t < 0.5 else np.abs(x) < edge
        moss += (crash & (x < 0)) * look * (0.85 * left)
        gold += (crash & (x >= 0)) * look * (0.85 * left)
        teeth += (np.abs(np.abs(x) - edge) < 0.08) * look * left
        if t > 0.4:
            st["power"][:] = 0.0

    lemon *= 1 - np.clip(moss + gold, 0, 1)
    rgb += lay.T @ np.stack([c[k] for k in ("moss", "gold", "lemon", "spark", "teeth")]).astype(np.float32)
