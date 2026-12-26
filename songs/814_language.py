"""Two telegraph operators who don't share a language. Rose dots and dashes leave the bottom left
corner of the front, sky-blue ones leave the top right, and both really are the tune: low notes are
keyed in rose, high ones in blue, and they run down the wire at an edge a beat. Where the two meet,
in the other two corners, it's garble: broken scraps in both colours that change with every tick.

Phrase by phrase one side starts to leave its gaps where the other has its dashes and the garble
shrinks. At the drop they turn to run the same way and interlock, gap in dash, along one unbroken
white line. Later eight-bar scenes: the message goes round the sides, then each takes half the frame
and they press together until the overlap turns white, then the whole frame speaks in long dashes."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Language - Extended Mix", "artist": "Porter Robinson", "bpm": 128, "seconds": 368}
SWATCHES = {"rose": "#ff2f5e", "sky": "#1fa2ff", "line": "#fff6f0"}
TICKS = 16  # a beat, for what was heard


def morse(rng, length=128):
    """Made-up letters: a dot is one sixteenth, a dash three, and there's a longer gap after a letter."""
    out = []
    while len(out) < length:
        for _ in range(int(rng.integers(2, 5))):
            out += [1, 0] if rng.random() < 0.5 else [1, 1, 1, 0]
        out += [0, 0]
    return np.array(out[:length], bool)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    # Wire length from each operator, in edges
    du = (np.abs(x + 1.3) + np.abs(y + 1.3) + np.abs(z - 1.3)) / 2.6
    dv = (np.abs(x - 1.3) + np.abs(y - 1.3) + np.abs(z - 1.3)) / 2.6
    front = z > 0.95
    post = np.abs(x) > np.abs(y)
    outer = np.where(np.abs(np.abs(x) - np.abs(y)) < 0.3, np.maximum(np.abs(x), np.abs(y)) > 1.2,
                     np.where(post, np.abs(x), np.abs(y)) > 1.2)
    rng = cube.rng
    # Only the lights before the back face are used
    use = np.flatnonzero(z > -0.95)
    scrap = np.floor((x + 9) * 5).astype(int) * 7 + np.floor((y + 9) * 5).astype(int) * 31
    return {"hero": Hero("lead", 300, 640), "reply": Hero("lead", 640, 1500), "score": Score(), "at": at, "use": use,
            "du": du[use].astype(np.float32), "dv": dv[use].astype(np.float32), "front": front[use], "outer": (outer & (z > 1.25) & (np.maximum(np.abs(x), np.abs(y)) > 1.25))[use],
            "scrap": scrap[use] % 1009, "dice": rng.random((16, 1009)).astype(np.float32), "say": morse(rng), "answer": morse(rng),
            "rail": (np.abs(y) > 0.95)[use], "luck": rng.random(128).astype(np.float32), "clock": 0.0, "told": 0, "a": np.zeros(128, np.float32), "b": np.zeros(128, np.float32),
            "fit": 0.0, "swap": 1, "surge": 9.0, "clap": 0.0, "key": 0.0, "who": 0, "wide": 0.0, "run": 0.0}


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    hero, reply = st["hero"], st["reply"]
    s = st["score"].follow(f, hero)
    ear = s.ear
    beats = f.dt / s.span
    reply.hear(a, ear, f.dt, s.span)
    if f.discontinuity:
        st["a"][:] = st["b"][:] = 0
        st.update(fit=0.0, surge=9.0)
    alive = min(1.0, 3 * f.energy)
    du, dv, front, outer = st["du"], st["dv"], st["front"], st["outer"]

    # --- the clock, and what has been keyed so far ---------------------------------------
    st["clock"] += beats
    if a.bpm:
        st["clock"] += 0.12 * (((a.beat - st["clock"] + 0.5) % 1.0) - 0.5) * min(1.0, 8 * beats)
    clock = st["clock"]
    now = int(clock * TICKS)
    for tick in range(max(st["told"] + 1, now - 12), now + 1):
        nick = tick % TICKS < TICKS - 4  # a long note goes out as dashes, one a beat
        st["a"][tick % 128] = hero.level if nick and hero.on and hero.since > 0.03 else 0.0  # a nick between two notes
        st["b"][tick % 128] = reply.level if nick and reply.on and reply.since > 0.03 else 0.0
    st["told"] = max(now, st["told"]) if now > st["told"] - 64 else now

    if ear.kick:
        st["key"], st["surge"] = 1.0, 0.0
        st["who"] = 1 - st["who"]
    if ear.snap:
        st["clap"] = 1.0
    if hero.note:
        st["swap"] = -st["swap"]
    if s.drop:
        st["surge"], st["key"], st["clap"], st["swap"] = 0.0, 1.0, 1.0, 1
        st["run"] = 0.0
    st["surge"] += beats
    st["run"] += beats
    st["key"] *= np.exp(-beats / 0.35)
    st["clap"] *= np.exp(-beats / 0.45)
    # How well they understand each other: a little more each phrase, and quickly before a drop
    want = max(min(0.75, s.opened / 160), float(ear.lift)) if s.drive > 0.4 or ear.lift > 0.1 else 0.25 * (s.drops > 0)
    st["fit"] += (want - st["fit"]) * (1 - np.exp(-beats / 6))
    fit = st["fit"]
    storm = float(np.clip((s.storm - 0.45) * 4, 0, 1)) if s.storm < 0.7 else 1.0
    if not s.drops:
        storm = 0.0
    paint = np.zeros((len(du), 3), np.float32)

    # --- before they understand -------------------------------------------------------------
    if storm < 1:
        dot = lambda d: np.floor((clock - d) * 4).astype(int) % 128
        ears = lambda d: np.floor((clock - d) * TICKS).astype(int) % 128
        i, j = dot(du), dot(dv)
        answer = np.where(st["luck"] < fit, ~st["say"], st["answer"])
        base = (0.24 + 0.30 * s.drive) * (0.75 + 0.25 * st["key"])
        rose = np.maximum(st["say"][i] * base, st["a"][ears(du)])
        blue = np.maximum(answer[j] * base, st["b"][ears(dv)])
        fade = lambda d: np.clip(1.4 - d, 0, 1) ** 0.6 * np.where(front, 1.0, 0.3)
        rose, blue = rose * fade(du), blue * fade(dv)
        # Garble where the wires meet
        zone = (np.abs(du - dv) < 0.75 * (1 - 0.75 * fit) + 0.25 * st["clap"]) & (du + dv < 2.7)
        roll = st["dice"][int(clock * 4) % 16][st["scrap"]]
        noise = (0.42 + 0.5 * st["clap"]) * (0.35 + 0.65 * s.drive)
        rose = np.where(zone, (roll < 0.26) * noise, rose)
        blue = np.where(zone, (roll > 0.74) * noise, blue)
        met = zone & (np.abs(roll - 0.5) < 0.05 + 0.12 * fit)  # a word they share
        # The key itself, in each operator's corner
        near_a = (du < 0.17) * (0.25 + 0.75 * (st["key"] if st["who"] else 0) * s.drive + 0.5 * hero.shine)
        near_b = (dv < 0.17) * (0.25 + 0.75 * (0 if st["who"] else st["key"]) * s.drive + 0.5 * reply.shine)
        rose, blue = np.maximum(rose, near_a), np.maximum(blue, near_b)
        paint += c["rose"][None] * (rose * (1 - storm))[:, None] + c["sky"][None] * (blue * (1 - storm))[:, None]
        paint += c["line"][None] * (met * noise * 0.8 * (1 - storm))[:, None]
        paint *= max(s.light, 0.0)

    # --- one language ---------------------------------------------------------------------------
    if storm > 0:
        scene = ((2, 3, 1, 0) if s.drops % 2 == 0 else (0, 1, 2, 3))[s.scene % 4]
        kick = np.clip(1 - np.abs(np.minimum(du, dv) - 1.25 * st["surge"]) / 0.18, 0, 1)
        if scene == 2:
            # Half the frame each. The bass presses them into each other and the overlap is white
            st["wide"] += (0.10 + 0.55 * max(ear.thump, 0.7 * ear.rumble) - st["wide"]) * (1 - np.exp(-beats / 0.15))
            mine, yours = du - dv < st["wide"], dv - du < st["wide"]
            both = mine & yours & front
            teeth = np.floor((clock * 0.5 + np.where(mine, du, dv)) * 4) % 2 < 1  # still talking, in long even dashes
            shade = np.where(front, 0.80 * teeth + 0.06, 0.34 * teeth)
            paint += c["rose"][None] * (mine * ~both * shade * storm)[:, None] + c["sky"][None] * (yours * ~both * shade * storm)[:, None]
            paint += c["line"][None] * (both * storm)[:, None]
        else:
            speed, size = ((1.0, 4), (1.0, 2), (0, 0), (2.0, 2))[scene]
            cell = np.floor((clock * speed - du) * size).astype(int)
            one = st["say"][cell % 128] if scene == 0 else (cell // (4 if scene == 3 else 1)) % 2 == 0
            if st["swap"] < 0:
                one = ~one
            shade = np.where(front, 0.95, 0.42 if scene else 0.0) * (0.75 + 0.25 * st["clap"])
            if scene == 3:
                shade = shade * np.where(cell % 4 < 2, 1.0, 0.08)
            paint += c["rose"][None] * (one * shade * storm)[:, None] + c["sky"][None] * (~one * shade * storm)[:, None]
        # The unbroken line, drawn from both corners at the drop. Kicks run along it.
        drawn = np.minimum(du, dv) < 2.2 * st["run"] + 0.3
        # Whole at first. Then it runs in long strokes, or lies along the top and bottom only.
        stroke = (clock * 0.5 - du) % 2.0 < 1.0
        line = outer & drawn & (True if scene == 0 else stroke if scene == 1 else st["rail"] if scene == 3 else False)
        paint[line] *= 0.15
        paint += c["line"][None] * (line * (0.62 + 0.38 * st["key"]) * storm)[:, None]
        swell = kick * (0.9 if scene else 0.7) * front * storm
        paint += c["line"][None] * swell[:, None]
        paint *= s.hero_light
    rgb[st["use"]] += paint * alive
