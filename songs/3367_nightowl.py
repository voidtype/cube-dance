"""How an owl finds supper in the dark. A tick of rust under the front floor edge sends arcs of moon-grey up
to two ears, the top front corners, and one always lands a hair late, until the perch leans and both land
together. While the drums play each kick is a footstep that rings out through the frame and the bass is dry
grass. At the drop the cube goes tawny and the barred shadow of two wings falls through it, then the wings
beat with the kick; later the owl glides in from the back, listens again with its eyes open, and strikes with
its talons. The synth is the eyes: two amber blocks that open on every note."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Nightowl", "artist": "Justin Martin", "bpm": 125, "seconds": 514}
SWATCHES = {"rust": "#b8300a", "moon": "#8fa4dc", "tawny": "#ff8412", "cream": "#ffdca0", "eye": "#ffb400",
            "night": "#0a1040"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    ax = np.abs(x)
    rng = cube.rng
    blades = 0.35 + 0.65 * rng.random(97)
    where = ((x * 1.0 + z * 1.7 + 3) * 16).astype(int) % 97
    return {"hero": Hero("lead", 220, 900), "score": Score(), "at": at, "x": x, "y": y, "z": z, "ax": ax,
            "front": (z > 0.7).astype(np.float32), "back": np.clip((1 - z) / 2, 0, 1),
            "blade": blades[where].astype(np.float32),
            "eye": ((y > 0.74) & (ax > 0.74) & (z > 0.7)).astype(np.float32), "left": x < 0,
            "ears": ((y > 0.74) & (ax > 0.74)).astype(np.float32),
            "rings": [], "steps": [], "clock": 0.0, "idle": 0.0, "wing": 0.0, "aim": 1.0, "drift": 0.0,
            "heard": np.zeros(2), "open": np.zeros(2), "turn": 0, "strike": 9.0, "snare": 0.0, "side": 1.0}


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, ax = m["x"], m["y"], m["z"], m["ax"]
    if f.discontinuity:
        m["rings"].clear(), m["steps"].clear()
        m["heard"][:] = 0
    alive = min(1.0, 3 * f.energy)
    full = max(s.storm, s.drive if s.drops else 0.0) if s.since < 900 else 0.0
    drums = s.drive * (1 - full)
    calm = 1 - s.drive
    m["clock"] += beats
    m["idle"] += beats
    m["drift"] += beats
    m["strike"] += beats
    if s.drop:
        m["side"] = -m["side"]
        m["rings"].clear()

    def add(name, v):
        rgb[:] += c[name] * v[:, None]

    # How far off centre the footstep is: the owl leans until it's straight ahead
    lean = max(0.0, 1 - (s.calm if calm > 0.5 and s.drops else ear.beats % 96) / 60)
    tick = m["side"] * 0.72 * lean
    step = ear.beat or m["idle"] > 2
    if step and alive > 0.05:
        m["idle"] = 0.0
        m["rings"] = m["rings"][-4:] + [[0.0, tick]]
        m["aim"] = -m["aim"]
        m["strike"] = 0.0 if ear.beat else m["strike"]
    if ear.snap:
        m["snare"] = 1.0
        m["steps"] = m["steps"][-3:] + [[0.0, float(f.cube.rng.uniform(-0.8, 0.8))]]
    m["snare"] *= np.exp(-beats / 0.35)
    scene = s.scene % 4 if s.drops else 0
    listening = 1.0 if full < 0.4 else 1.0 if scene == 2 else 0.0

    # --- footsteps, and the sound of them on its way to each ear
    m["heard"] *= np.exp(-beats / 0.5)
    bold = s.drive
    for ring in m["rings"]:
        was = 2.0 * ring[0]
        ring[0] += beats
        far = 2.0 * ring[0]
        for k, sign in enumerate((-1, 1)):
            gap = np.hypot(sign - ring[1], 1.8)
            if was < gap <= far:
                m["heard"][k] = 1.0
        if listening:
            d = np.sqrt(np.square(x - ring[1]) + np.square(y + 1) + 0.5 * np.square(z - 1))
            wide = 0.10 + 0.36 * bold
            behind = far - d
            arc = ((behind > 0) & (behind < wide)) * (0.45 + 0.55 * np.clip(1 - behind / wide, 0, 1))
            arc = arc * np.clip(1.6 - 0.35 * far, 0, 1) * (m["front"] + (1 - m["front"]) * 0.8 * bold)
            add("moon" if full < 0.4 else "tawny", arc * alive * (0.75 + 0.25 * bold))
            near = np.clip(1 - 2.2 * ring[0], 0, 1)
            if near > 0:
                spot = (np.abs(x - ring[1]) < 0.09 + 0.12 * bold) & (y < -0.7) & (z > 0.7)
                add("rust", spot * near * 1.5 * alive)
    m["rings"] = [r for r in m["rings"] if r[0] < 2.2]

    # --- the ground: a dark floor, and dry grass that the bass blows up
    grass = 0.05 + (0.22 + 0.62 * ear.rumble) * s.drive * (1 - 0.6 * full)
    blades = (y + 1) / 2 < grass * m["blade"]
    add("rust", blades * (0.35 + 0.5 * ear.rumble) * alive * (0.35 + 0.65 * s.drive))
    add("night", (0.5 * calm + 0.12) * alive * np.clip(y * 0.6 + 0.25, 0, 1) * (np.sin(9 * y + 2 * ax - 0.6 * m["drift"]) > 0.1))
    # the snare is something small that bolts along the floor, away from the middle
    for run in m["steps"]:
        run[0] += beats
        go = run[1] + np.sign(run[1]) * 1.6 * run[0]
        mark = (np.abs(np.abs(x - go) - 0.09) < 0.06) & (np.abs(y) > 0.72)
        add("cream", mark * np.clip(1.3 - run[0], 0, 1) * s.drive * alive)
    m["steps"] = [r for r in m["steps"] if r[0] < 1.3]

    # --- the owl
    m["wing"] += (m["aim"] - m["wing"]) * (1 - np.exp(-beats / 0.16))
    wing = m["wing"]
    if full > 0.03:
        punch = 0.62 + 0.38 * np.exp(-m["strike"] / 0.4)
        if s.since < 6:
            # A sudden glow, and the shadow of the wings falling through it from roof to floor
            fall = 1.7 - 1.0 * s.since
            u = y - fall + 0.55 * ax
            shadow = (u > -0.35) & (u < 1.25) & ((u * 3.1) % 1.0 < 0.62) | (np.abs(u + 0.1) < 0.12)
            glow = np.where(shadow, 0.0, 0.92 - 0.10 * s.since)
            add("tawny", glow)
            add("cream", (np.abs(u + 0.30) < 0.07) * 1.0)
        elif scene in (0, 3):
            # Wings: barred feathers either side of the front, up on one kick and down on the next
            u = y - 0.75 * wing * (ax - 0.45) - 0.30 * wing * m["back"]
            bar = (u * 2.2 - 0.25 * m["drift"]) % 1.0
            if scene == 0:
                on = bar < 0.46
                add("tawny", on * punch * full * (1 - 0.35 * m["back"]))
                add("cream", ((bar > 0.38) & (bar < 0.46)) * 0.7 * punch * full)
            else:
                # Talons: light grabs down every post, three claws at a time, and lets go
                reach = 1 - 2.1 * np.clip(m["strike"] * 2.2, 0, 1) if m["aim"] > 0 else -1.1 + 2.1 * np.clip(m["strike"] * 1.6, 0, 1)
                claw = (y > reach) & (((ax - z * 0.5) * 7.5 + y) % 1.0 < 0.6)
                add("tawny", claw * punch * full * (ax > 0.7))
                add("cream", (np.abs(y - reach) < 0.12) * (ax > 0.7) * full)
                add("tawny", (bar < 0.4) * (ax <= 0.7) * 0.8 * punch * full)
        elif scene == 1:
            # The glide: barred wings come from over the back post to the front, once a bar
            way = z + 0.35 * m["side"] * x + 0.45 * ax * wing
            come = -1.9 + 3.6 * ((m["drift"] / 4) % 1.0)
            body = np.abs(way - come)
            on = (body < 0.95) & (((way - come) * 3.0 + 0.5 * y) % 1.0 < 0.55)
            add("tawny", on * punch * full)
            add("cream", (np.abs(way - come - 0.9) < 0.06) * full)
            perch = (z > 0.7) * (((y + 0.35 * wing * ax) * 2.4) % 1.0 < 0.3)
            add("tawny", perch * 0.55 * punch * full)
        else:
            # Listening again, wide awake: the feathers of the face, a heart shape round the front
            face = np.hypot(ax - 0.75, y - 0.45)
            on = (face * 3.4 + 0.5 * m["drift"]) % 1.0 < 0.34
            add("tawny", on * 0.55 * full * punch * (0.4 + 0.6 * m["front"]))
        # the backbeat lifts the brow, a hard line along the roof
        add("cream", ((y > 0.80 - 0.1 * ax) & (z > 0.7)) * m["snare"] * 0.5 * full)

    # It holds its breath before a drop
    if s.togo < 8 and s.since > 20:
        rgb *= 0.25 + 0.75 * max(0.0, s.togo - 1) / 7
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- ears in the dark, eyes for the synth
    ears = np.where(m["left"], m["heard"][0], m["heard"][1])
    add("moon", m["eye"] * ears * (1 - 0.8 * full) * alive * s.hero_light)
    if h.note:
        m["turn"] += 1
        m["open"][:] = np.maximum(m["open"], (1.0, 0.55) if m["turn"] % 2 else (0.55, 1.0))
    m["open"] += (h.level * 0.7 * h.shine - m["open"]) * (1 - np.exp(-beats / 0.45))
    lid = np.where(m["left"], m["open"][0], m["open"][1])
    rim = np.hypot(ax - 0.87, y - 0.87)
    big = m["eye"] + ((ax > 0.70) & (z > 0.7) & (y > 0.74 - 0.34 * lid) & (y <= 0.74))
    look = np.clip(big, 0, 1) * (lid > 0.08) * (0.25 + 1.0 * lid)
    pupil = rim < 0.05
    rgb *= (1 - np.clip(big, 0, 1) * np.clip(lid * 2, 0, 1))[:, None]
    add("eye", look * ~pupil * alive * s.hero_light * (0.35 + 0.65 * max(h.shine, full)))
