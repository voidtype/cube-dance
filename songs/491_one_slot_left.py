"""The pop-up shape game, played on the front of the cube against a clock.

Verses: a plain white hand ticks round the front square, a notch a beat, leaving tick marks behind it, while
stars, crosses and half moons slide in and click into eight slots in baby blue and tomato, one every bar. The
singer makes the pieces already home glow and hop. One slot always stays empty, and blinks when time is short.
The drop: the clock stops, only the empty slot is left, then the tray springs up and throws every piece at the
roof. After that the show moves between the tray bouncing on its coils (up on the kick, squashed on the snare),
the shapes stamped over the whole frame one a beat, and the pieces racing round the dial, turning on the bar.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Just One Second - Apex Remix", "artist": "London Elektricity", "bpm": 173.0, "seconds": 377}
SWATCHES = {"baby": "#38a8ff", "tomato": "#ff3218", "plain": "#fff2dc", "deep": "#0a2a78"}


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    # Once round the square, clockwise from the top as the crowd sees it: 0 top, 1 a corner, 2 right, 4 bottom, 6 left
    flat = np.abs(y) >= np.abs(x)
    dial = (np.where(flat, np.where(y > 0, x, 4 - x), np.where(x > 0, 2 - y, 6 + y)) % 8).astype(np.float32)
    front, back = z > 0.7, z < -0.7
    side = ~front & ~back
    arm = g.arm.astype(np.float32)
    # The three shapes, as big as the cube
    stamps = [(arm > 0.66).astype(np.float32),                                       # a cross: the middle of every edge
              ((arm < 0.30) | (arm > 0.40) & (arm < 0.48)).astype(np.float32),       # a star: corners with spikes
              ((x > 0.25) & ~((x < 0.80) & (np.abs(y) < 0.35))).astype(np.float32)]  # a half moon
    stamps.append(((x < -0.25) & ~((x > -0.80) & (np.abs(y) < 0.35))).astype(np.float32))
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "x": x, "y": y, "z": z, "dial": dial,
            "depth": np.where(front, 1.0, np.where(back, 0.6, 0.0)).astype(np.float32), "side": side.astype(np.float32),
            "post": g.post.astype(np.float32), "mark": (np.abs((dial * 2 + 0.5) % 1.0 - 0.5) < 0.15).astype(np.float32),
            "stamps": stamps, "fore": front.astype(np.float32), "look": np.where(front, 1.0, 0.65).astype(np.float32),
            "patch": ((dial * 1.5).astype(int) % 2).astype(bool),
            "b": 0.0, "go": 0.0, "hop": np.zeros(8), "turn": 0, "drift": 0.0, "run": 0.0, "way": 1.0, "crack": 0.0}


def _piece(dial, at, kind):
    """One piece of the game with its middle at ``at`` on the dial."""
    d = (dial - at + 4) % 8 - 4
    a = np.abs(d)
    if kind == 0:
        lit = (a < 0.20) | (a > 0.30) & (a < 0.38)      # star
    elif kind == 1:
        lit = (a < 0.10) | (a > 0.19) & (a < 0.31)      # cross
    else:
        lit = (d > -0.32) & (d < 0.16)                  # half moon
    return lit.astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span = s.ear, f.dt, s.span
    if f.discontinuity:
        st.update(b=0.0, go=0.0, drift=0.0, run=0.0, way=1.0)
        st["hop"][:] = 0
    y, dial, depth = st["y"], st["dial"], st["depth"]
    beats = dt / span
    st["b"] = 0.0 if ear.beat else st["b"] + beats
    b = min(st["b"], 1.0)
    n = ear.beats - s._began if s.drops else ear.beats
    alive = min(1.0, 4 * f.energy)
    lay = np.zeros((4, len(y)), np.float32)      # light in white, baby blue, tomato and deep blue

    # How much of the full game is on. Loud parts count as well as the marked choruses.
    goal = max(float(np.clip((s.storm - 0.4) / 0.4, 0, 1)), 0.95 * s.drive if s.drops else 0.0)
    near = float(np.clip((s.togo - 1) / 7, 0, 1)) if s.togo < 8 else 1.0   # time is running out
    goal *= near if s.since > 4 else 1.0
    st["go"] += (goal - st["go"]) * (1 - np.exp(-dt / (0.03 if s.since < 1 else 0.35)))
    go = st["go"]
    game = 1 - go

    # --- the game against the clock --------------------------------------------------------
    count = n % 32
    if game > 0.02:
        drums = s.drive * alive
        stopped = s.togo < 2
        tick = count % 16 - (1 - min(1.0, b * 5)) * (1 - 0.35 * np.sin(min(1.0, b * 5) * np.pi))
        hand = (tick / 2) % 8
        level = game * alive * (0.35 + 0.65 * near)
        gap = np.abs((dial - hand + 4) % 8 - 4)
        if not stopped:
            lay[0] += ((gap < 0.17) * depth) * (level * 1.1)
            lay[0] += (st["mark"] * ((hand - dial) % 8 < 1.8) * st["fore"]) * (level * (0.20 + 0.30 * drums * ear.thump))
        # Pieces slide in from the slot before and click home on the first beat of each bar
        st["drift"] += beats * 0.04 * (1 - s.drive)
        st["hop"] *= np.exp(-dt / (0.6 * span))
        home = count // 4
        if h.note and home:
            st["turn"] += 1
            st["hop"][st["turn"] % home] = 1.0
        for j in range(home + 1):
            slot = (j * 3) % 8                         # so both sides of the dial fill up together
            if j == home:
                if home == 7:
                    break
                come = (count % 4 + b - 2.6) / 1.2     # still on its way
                if come < 0:
                    break
                fresh = 1.0
                at, bright = slot - 1.7 * (1 - min(1.0, come)) ** 2, 0.8
            else:
                fresh = np.exp(-max(0.0, count - 4 * (j + 1) + b) / 1.2)
                at = slot + 0.16 * st["hop"][j] + st["drift"] % 8 * (1 - s.drive)
                bright = 0.34 + 0.26 * ear.thump * drums + 0.75 * fresh + 0.7 * st["hop"][j] * s.hero_light
            lay[1 + j % 2] += _piece(dial, at, j % 3) * (depth if fresh > 0.3 else st["fore"]) * (level * bright)
        # The snare rattles the sides of the box, the bass sits along the floor
        lay[1] += st["side"] * (y > 0) * (level * drums * ear.crack * 0.8)
        lay[2] += (y < -0.7) * st["side"] * (level * drums * ear.rumble * 0.40)

    # --- the tray has sprung ---------------------------------------------------------------
    if go > 0.02:
        scene = (s.scene + max(0, s.drops - 1)) % 3
        if s.since < 8:
            scene = 0
        up = n % 2 == 0
        glow = go * alive * st["look"]
        if scene == 0:
            tray = 1 - 2 * np.exp(-6 * b) * np.cos(7 * b) if up else 1 - 2 * min(1.0, 1.25 * b) ** 2
            tray = min(1.0, tray)
            # the coils under it stretch and squash
            along = (y + 1) / max(0.12, tray + 1)
            coil = ((along * 5 + 0.25 * st["x"]) % 1.0 < 0.30) & (y < tray)
            lay[0] += coil * st["post"] * (glow * st["fore"]) * 0.7
            lay[0] += (np.abs(y - tray * 0.87) < 0.11) * glow
            # everything on it goes up and splats on the roof, in patches of the two colours
            splat = max(0.0, 1 - 1.5 * abs(b - 0.45)) if up else max(0.0, 0.4 - b)
            roof = (y > 0.9) * glow * (0.95 * splat)
            lay[1 + 0] += roof * st["patch"]
            lay[1 + 1] += roof * ~st["patch"]
            t = (n % 2 + b) / 2
            for j, (sx, lead) in enumerate(((-1, 0.0), (1, 0.12), (-1, 0.30), (1, 0.42))):
                q = (t + lead) % 1.0
                at = -0.95 + 2.0 * 4 * q * (1 - q)
                lay[1 + (j + n // 8) % 2] += ((np.abs(y - at) < 0.20) & (st["x"] * sx > 0.6)) * st["post"] * glow
        elif scene == 1:
            which = (0, 1, 2, 0, 1, 3)[n % 6]
            hit = float(np.clip(1.25 - 1.7 * b, 0, 1))
            lay[1 + n % 2] += st["stamps"][which] * glow * (1.05 * hit)
        else:
            if ear.beat and n % 4 == 0:
                st["way"] = -st["way"]
            st["run"] += st["way"] * beats * (0.55 + 0.9 * np.exp(-3 * b))
            for j in range(5):
                shape = _piece(dial, (st["run"] + 1.6 * j) % 8, j % 3)
                lay[1 + j % 2] += shape * depth * (go * alive * (0.7 + 0.4 * ear.thump))
            lay[0] += st["side"] * (np.abs(st["z"] - 0.7 + 1.4 * b) < 0.28) * (go * alive)
            lay[3] += (y < -0.7) * st["side"] * (go * ear.rumble * 0.45)
        # the clock never stops completely: one white tick jumps round on every beat
        gap = np.abs((dial - (n % 16) / 2 + 4) % 8 - 4)
        lay[0] += (gap < 0.20) * depth * (go * alive * (0.5 + 0.5 * np.exp(-2 * b)))
        if h.shine > 0.1:       # the singer lights the two front posts' coils
            lay[1] += st["mark"] * st["fore"] * (gap < 1.6) * (go * 0.8 * h.level * h.shine)

    lay *= s.light

    # --- one second to go, and the throw ---------------------------------------------------
    if s.togo < 8 or count >= 28 and game > 0.5:
        slot = (7 * 3) % 8
        blink = 1.0 if s.togo < 1 else float(b < 0.5)
        a = np.abs((dial - slot + 4) % 8 - 4)
        ring = ((a > 0.30) & (a < 0.48)) * depth
        lay[0] += ring * (blink * alive * max(game, 0.3) * max(0.35, s.hero_light))
    if s.since < 3.3:
        rise = -1.2 + 4.6 * s.since
        left = max(0.0, 1 - 0.3 * s.since) ** 1.5
        under = (y < rise) * (st["fore"] + 0.6 * st["post"] * (1 - st["fore"])) * left
        lay[1 + 0] += under * st["patch"] * 0.8
        lay[1 + 1] += under * ~st["patch"] * 0.8
        lay[0] += (np.abs(y - min(rise, 0.9)) < 0.16) * left
    rgb += lay.T @ np.stack([c[k] for k in ("plain", "baby", "tomato", "deep")]).astype(np.float32)
