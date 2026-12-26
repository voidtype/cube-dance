"""Hey, ho: four enormous arms in varsity sleeves, one up each post, waving over the crowd. The feet stay planted
at the bottom. At the top each arm bends along the rail and a big white hand swings all left, then all right, and
opens wide on every shout. The sleeve is green with gold stripes and a white cuff. Kicks stamp gold out along the
floor, snares light the cuffs. Before a chorus the arms sink down, and on it they're thrown up and cross: the front
pair reaches in over each other while the back pair goes out. Later they wave together, answer each other in turn,
and pass a wave round the ring."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hip Hop Hooray", "artist": "Naughty By Nature", "bpm": 99.37, "seconds": 267}
SWATCHES = {"green": "#00b838", "gold": "#ffae00", "white": "#fff6e4"}


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    # once round the walls, 8 long: front left post 0, front right 2, back right 4, back left 6
    wall = np.abs(z) >= np.abs(x)
    ring = np.where(wall & (z > 0), x + 1, np.where(wall, 5 - x, np.where(x > 0, 3 - z, 7 + z)))
    arm = [((ring - 2 * i + 4) % 8 - 4).astype(np.float32) for i in range(4)]  # how far round from each post
    high = ((y + 1) / 2).astype(np.float32)
    top = (y > 0.78).astype(np.float32)
    return {"hero": Hero("voice", 250, 1500), "score": Score(), "arm": arm, "high": high, "top": top,
            "low": (y < -0.78).astype(np.float32), "post": np.where((np.abs(x) > 0.75) & (np.abs(z) > 0.75) & (y <= 0.78), 1, 0).astype(np.float32),
            "front": np.where(z > 0.75, 1.0, 0.3).astype(np.float32),
            "clock": 0.0, "beat": 0, "kick": 0.0, "clap": 0.0, "shout": 0.0, "reach": 0.5, "up": 1.0, "stamp": 9.0}


def swing(clock):
    """-1 to 1 and back, one way a step: a quick throw, then a hold."""
    step = np.floor(clock)
    go = min(1.0, (clock - step) * 1.5)
    go = go * go * (3 - 2 * go)
    return float((2 * go - 1) * (1 if step % 2 == 0 else -1))


def poses(act, clock, reach):
    """How far round the top each hand is, for front left, front right, back right, back left."""
    if act == 0:  # crossed: the front pair in over each other, the back pair out, then swap
        a = swing(clock)
        inward, out = reach * (0.55 + 0.6 * a), reach * (0.4 - 0.75 * a)
        return inward, -inward, out, -out
    if act == 1:  # everybody together, as the crowd sees it: all left, all right
        a = swing(clock) * reach
        return a, a, -a, -a
    if act == 2:  # call and answer: one side shouts, the other waits its turn
        a, b = max(0.0, swing(clock)), max(0.0, -swing(clock))
        return 1.2 * reach * a - 0.15, 0.15 - 1.2 * reach * b, 1.2 * reach * a, -1.2 * reach * b
    return tuple(swing(clock - 0.25 * i) * reach for i in range(4))  # a wave passed round


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, high, top = s.ear, st["high"], st["top"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["up"], st["stamp"] = 1.0, 9.0
    alive = min(1.0, 3 * f.energy)
    storm, drive = float(s.storm), float(s.drive)
    # a clock that steps on the beat it hears
    st["clock"] = (st["clock"] + beats) % 4096
    if ear.beat:
        st["clock"] += 0.5 * ((round(st["clock"]) - st["clock"]))
    if s.drop:
        st["clock"] = 0.0
    party = storm > 0.6
    act = (s.scene + (s.drops > 2)) % 4 if party else 1
    clock = st["clock"] if party else st["clock"] / 2
    st["kick"] = 1.0 if ear.kick else float(st["kick"] * np.exp(-beats / 0.35))
    st["clap"] = 1.0 if ear.snap else float(st["clap"] * np.exp(-beats / 0.35))
    st["shout"] = 1.0 if h.note else float(st["shout"] * np.exp(-beats / 0.4))
    st["stamp"] = 0.0 if ear.kick else st["stamp"] + beats
    kick, clap, shout = st["kick"] * drive, st["clap"] * drive, st["shout"]

    # arms sink before a chorus and are thrown up on it
    up = float(np.clip((s.togo - 1) / 9, 0.12, 1)) if s.togo < 10 else 1.0
    st["up"] += (up - st["up"]) * (1 - np.exp(-beats / (0.12 if up > st["up"] else 0.3)))
    up = float(st["up"])
    reach = (0.75 + 0.35 * drive + 0.40 * storm) * float(np.clip(1.6 * up - 0.6, 0, 1))
    st["reach"] += (reach - st["reach"]) * (1 - np.exp(-beats / 0.3))
    reach = float(st["reach"])
    now, was = poses(act, clock, reach), poses(act, max(0.0, clock - 0.22), reach)
    shown = float(np.clip((up - 0.8) * 8, 0, 1))  # no hands on the rail until the arm is up there

    # --- the sleeves, up the posts ---
    post = st["post"]
    raised = np.clip((up * 1.02 - high) * 25, 0, 1) * post
    sleeve = (high < 0.52).astype(np.float32)
    ribs = ((high > 0.58) & (high < 0.66) | (high > 0.72) & (high < 0.80)).astype(np.float32)
    cuff = np.clip(1.5 - np.abs(high - min(0.87, up - 0.05)) / 0.04, 0, 1) * post
    beat_up = np.clip(1 - np.abs(high - 0.9 * st["stamp"]) / 0.22, 0, 1)  # the stamp runs up the arm
    rgb += c["green"] * (raised * sleeve * st["front"] * (0.42 + 0.30 * storm + 0.45 * beat_up * drive) * alive)[:, None]
    rgb += c["gold"] * (raised * ribs * st["front"] * (0.5 + 0.5 * clap) * alive)[:, None]

    # --- forearms along the rail, and the green blur behind each hand ---
    hands = np.zeros_like(high)
    forearm, blur = np.zeros_like(high), np.zeros_like(high)
    size = 0.24 + 0.10 * storm + 0.16 * shout
    for i, gap in enumerate(st["arm"]):
        at, old = now[i], was[i]
        lo, hi = min(0.0, at), max(0.0, at)
        dim = 1.0 if i < 2 else 0.6
        forearm = np.maximum(forearm, dim * np.clip((gap - lo) * 14 + 0.5, 0, 1) * np.clip((hi - gap) * 14 + 0.5, 0, 1))
        hands = np.maximum(hands, dim * np.clip((size - np.abs(gap - at)) * 14, 0, 1))
        blur = np.maximum(blur, dim * np.clip((size - np.abs(gap - old)) * 14, 0, 1))
    hands *= top
    rgb += c["gold"] * (forearm * top * (0.30 + 0.25 * storm + 0.35 * clap) * shown * alive)[:, None]
    rgb += c["green"] * (blur * top * (0.35 + 0.35 * storm) * shown * alive)[:, None]

    # --- feet: planted, and stamping gold out along the floor ---
    foot = np.minimum(np.minimum(np.abs(st["arm"][0]), np.abs(st["arm"][1])),
                      np.minimum(np.abs(st["arm"][2]), np.abs(st["arm"][3])))
    boot = np.clip((0.24 - foot) * 20, 0, 1) * st["low"]
    wide = 0.25 + (0.85 if party else 0.55) * min(1.0, st["stamp"] * 3)
    stamp = np.clip((wide - foot) * 20, 0, 1) * st["low"]
    rgb += c["gold"] * (stamp * st["front"] * kick * 0.95 * alive)[:, None]
    rgb += c["white"] * (boot * st["front"] * (0.25 + 0.6 * kick) * alive)[:, None]
    rgb *= s.light

    # --- the hands and cuffs shout ---
    hello = (0.62 + 0.38 * max(shout, float(h.level))) * alive * s.hero_light
    lit = hands * shown * hello
    lit = np.maximum(lit, cuff * st["front"] * (0.45 + 0.55 * clap) * alive * s.hero_light)
    rgb *= (1 - 0.9 * np.minimum(lit, 1))[:, None]
    rgb += c["white"] * lit[:, None]
