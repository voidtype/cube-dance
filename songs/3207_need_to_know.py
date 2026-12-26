"""A file with the good parts inked out. Rows of ice-blue writing slide across all four sides, and thick black bars
sit over the middle of every line. Each kick types one row white, a line lower every beat. Each snare stamps the
ink out wide, right over the posts, and it springs back. The voice is a fingernail: as she sings, a white point
scratches at the bar on the front and hot coral writing shows underneath, then the ink heals over.

Before a drop the ink closes over everything. The drop peels it: every bar rips off sideways at once, long black
strips whipping round the corners, and the coral words are left bare, climbing fast, too many to read. From then
on every snare drags another black strip round the cube. The second drop runs two files against each other, one
climbing and one falling, and in the third the words pour in from both sides to the middle of the front."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Need To Know (Original Mix)", "artist": "Wilkinson feat. Iman", "bpm": 174.0, "seconds": 266}
SWATCHES = {"ice": "#4fb4ff", "paper": "#e8f6ff", "coral": "#ff4a38", "hot": "#ff8a4c"}

LINE = 0.2                    # metres from one line of writing to the next
LINES, CELLS = 14, 52         # the page wraps after this many lines, and 52 letters go round the cube
AROUND = CELLS * LINE


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    rng = cube.rng
    # Which side each light is on (0 is the front), and how far along it
    face = np.where(np.abs(z) >= np.abs(x) - 0.02, np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    t = np.choose(face, (x, -z, -x, z)).astype(np.float32)
    page = np.zeros((LINES, CELLS), np.float32)
    for row in page:                      # words of two to five letters with a space between
        at = 0
        while at < CELLS:
            long = int(rng.integers(2, 6))
            row[at:at + long] = rng.uniform(0.65, 1.0)
            at += long + int(rng.integers(1, 3))
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": Place(cube), "t": t, "far": np.abs(t),
            "round": (t + face * 2.6 + 1.3).astype(np.float32), "y": y + 1.4, "front": face == 0,
            "near": np.choose(face, (1.0, 0.65, 0.4, 0.65)).astype(np.float32),
            "page": page, "way": np.where(np.arange(LINES) % 2, 1.0, -1.0), "bar": rng.uniform(0.6, 0.98, LINES),
            "slide": rng.uniform(0, AROUND, LINES), "climb": np.zeros(2), "bare": 0.0, "naked": False,
            "stamp": 0.0, "stamps": 0, "nail": 0.0, "open": 0.0, "high": 1, "strips": [], "flash": 0.0, "clock": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, float(f.dt / s.span)
    thump, drive, level, rumble = float(ear.thump), float(s.drive), float(h.level), float(ear.rumble)
    if f.discontinuity:
        st["strips"].clear()
        st.update(bare=0.0, naked=False, open=0.0)
    alive = float(min(1.0, 3 * f.energy))
    st["clock"] += beats
    ease = lambda now, to, slow: float(now + (to - now) * (1 - np.exp(-beats / slow)))

    # Bare from a drop until the drums leave, or until a long verse has inked it all in again
    if s.drop:
        st["naked"] = True
        st["bare"] = 1.0
        st["strips"] = [[0.0, 1 if i % 2 else -1, 0.65 * i, 0.3 * i, 1.0] for i in range(4)]
    elif s.since > 60 and s.storm < 0.62 or s.calm > 4:
        st["naked"] = False
    st["bare"] = ease(st["bare"], float(st["naked"]), 0.1 if st["naked"] else 3.0)
    bare = st["bare"]
    fresh = float(np.exp(-s.since / 6)) * bare       # the first bars after a drop burn hottest
    act = (max(s.drops, 1) - 1 + s.scene) % 3

    # --- the page ---------------------------------------------------------------------------------------------
    speed = beats * (0.12 + 0.30 * drive)
    st["slide"] = (st["slide"] + st["way"] * speed * (0.6 + 0.8 * st["bar"])) % AROUND
    pull = beats * bare * (0.25 + 0.6 * thump)
    st["climb"] += pull * np.array([1.0, -1.0 if act == 1 else 1.0]) * (0.25 if act == 2 else 1.0)
    st["climb"] %= LINE * LINES
    y = st["y"] - np.where(st["t"] < 0, *st["climb"].astype(np.float32)) + 2 * LINE * LINES
    y /= LINE
    line = y.astype(int)
    ink = (y - line) < 0.66 + 0.18 * bare                 # the gap between two lines
    line %= LINES
    along = st["round"] + st["slide"].astype(np.float32)[line]
    if act == 2 and bare > 0.01:            # everything pours in to the middle of each side
        along = along * (1 - bare) + bare * (st["far"] + 1.3 * st["clock"] % AROUND + 0.7 * line)
    words = st["page"][line, (along / LINE).astype(int) % CELLS] * ink
    words = words * np.where(st["front"] | (line % 2 == 0), 1.0, bare).astype(np.float32)

    # --- the black bars ---------------------------------------------------------------------------------------
    if ear.snap:
        st["stamp"] = 1.0
        st["stamps"] += 1
        if bare > 0.5 and s.since > 3:
            n = st["stamps"]
            st["strips"] = st["strips"][-3:] + [[0.0, 1 if n % 2 else -1, (0.2, 1.5, 0.8)[n % 3], 0.0, 0.0]]
    st["stamp"] *= float(np.exp(-beats / 0.45))
    closing = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.since > 20 else 0.0
    wide = st["bar"] + 0.12 * np.sin(0.4 * st["clock"] + 1.7 * np.arange(LINES))
    odd = (np.arange(LINES) + st["stamps"]) % 2 == 0
    wide = wide + (1.42 - wide) * np.maximum(closing, st["stamp"] * odd * drive)
    edge = st["far"] - wide.astype(np.float32)[line]
    covered = np.clip(0.5 - edge * 25, 0, 1)
    end = np.clip(1.5 - np.abs(edge) / 0.045, 0, 1) * ink
    blue = words * (1 - covered) * (1 - bare)

    # Each kick types a line, going down the page
    typed = (LINES - 1 - ear.beats % LINES)
    hit = np.clip(1.4 - np.abs(st["y"] / LINE - typed - 0.5), 0, 1) * thump * drive
    look = st["near"] * alive * (0.34 + 0.26 * drive)
    rgb += c["ice"] * (blue * look)[:, None]
    rgb += c["paper"] * ((blue + 0.25 * (1 - bare) * (1 - covered)) * hit * st["near"] * alive)[:, None]
    rgb += c["ice"] * (end * (1 - bare) * look * (0.35 + 0.9 * st["stamp"]))[:, None]
    # The bass pushes at the ink from underneath
    if bare < 0.99:
        seep = covered * words * (line % 4 == ear.beats // 4 % 4) * rumble * drive * (1 - closing)
        rgb += c["coral"] * (seep * (1 - bare) * 0.55 * st["near"] * alive)[:, None]

    # --- what was underneath ------------------------------------------------------------------------------------
    if bare > 0.01:
        sung = 0.35 * level
        glow = words * st["near"] * bare * alive * (0.85 + 0.15 * thump)
        hot = np.clip((words - 0.88 + sung * 0.6) * 8 + 2 * fresh, 0, 1) * min(1.0, 0.35 + 0.65 * level + fresh)
        rgb += c["coral"] * glow[:, None]
        rgb += c["hot"] * (0.5 * hot * glow)[:, None]
        rgb += c["ice"] * (words * (line % 5 == 0) * bare * (act == 1) * 0.6 * st["near"] * alive)[:, None]
    # Black strips whip round the corners, each with a torn white end
    for strip in st["strips"]:
        strip[0] += beats
        age, way, low, late, first = strip
        run = max(0.0, age - late * 0.5)
        head = way * (1.5 + run * (2.2 + 0.5 * run)) + 1.3
        long = 1.5 if first else 1.1
        behind = ((head - st["round"]) * way) % AROUND
        tall = np.abs(st["y"] - low - 0.45) < (0.3 if first else 0.5)
        black = (behind < long) * tall
        fade = float(np.clip((7 - age) / 2, 0, 1))
        rgb *= (1 - 0.97 * fade * black)[:, None]
        rgb += c["paper"] * ((behind < 0.13) * tall * fade * alive * st["near"])[:, None]
    st["strips"] = [v for v in st["strips"] if v[0] < 7]
    rgb *= float(s.light)

    # --- the fingernail -----------------------------------------------------------------------------------------
    if h.note:
        st["flash"] = 1.0
        if h.held < 0.25:
            st["high"] ^= 1
    st["flash"] *= float(np.exp(-beats / 0.5))
    want = (0.08 + 0.5 * level) * (1 - closing) if h.on else 0.0
    st["open"] = ease(st["open"], want, 0.25 if want > st["open"] else 1.6)
    if bare < 0.99 and st["open"] > 0.03:
        wide = st["open"] * (1 - bare)
        st["nail"] = float(np.sin(0.8 * st["clock"])) * 0.5
        gap = np.abs(st["t"] - st["nail"])
        rows = np.where(st["y"] > 1.4, 1.0, 0.75) if st["high"] else np.where(st["y"] < 1.4, 1.0, 0.75)
        bit = np.clip((wide - gap) * 12, 0, 1) * rows * (st["near"] > 0.5)
        lit = float(s.hero_light) * alive
        rgb *= (1 - 0.8 * bit)[:, None]
        rgb += c["coral"] * (bit * (0.45 + 0.55 * (words > 0)) * st["near"] * lit)[:, None]
        point = st["nail"] + wide * float(np.sin(4.7 * st["clock"]))
        tip = np.clip(1.6 - np.abs(st["t"] - point) / 0.07, 0, 1) * rows * st["front"]
        rgb += c["paper"] * (tip * lit * (0.6 + 0.4 * st["flash"]))[:, None]
