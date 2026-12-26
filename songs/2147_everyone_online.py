"""The friends list on an old messenger. A column of grey dots stands on each post: everybody is away. A lead
note signs somebody on, their dot creaking open in green, and a few beats later they are gone again. The
build has them flicker on in twos and threes, then all sign off for one beat. At the drop the whole list is
green and every kick is a nudge: the lists, the blue title bar and the task bar all rattle sideways, and
the task bar blinks orange on the clap. Then the lists scroll in green, amber and red under three fat
typing dots, and then everyone talks at once and messages shoot along every rail between them."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "04 - Digital Friends", "artist": "", "bpm": 131, "seconds": 221}
SWATCHES = {"away": "#7f8794", "online": "#25f03c", "window": "#1f6bff", "alert": "#ff7a00", "busy": "#ff1f2e",
            "idle": "#ffc21a", "text": "#f2f6ff"}
ROWS = 9


def setup(cube):
    g = Place(cube)
    post = (np.abs(g.x) > 0.62) & (np.abs(g.z) > 0.62)
    # 0 front left, 1 front right, 2 back left, 3 back right
    which = (g.x > 0).astype(int) + 2 * (g.z < 0)
    front = g.z > 0.6
    rail = ~post
    along = np.where(np.abs(g.x) < 0.62, g.x, g.z)  # -1 to 1 down any rail
    lane = np.where(np.abs(g.x) < 0.62, np.where(front, 0, 2), np.where(g.x < 0, 1, 3)) + 4 * (g.y < 0)
    rng = cube.rng
    return {"hero": Hero("lead", 370, 1300), "score": Score(), "at": g, "post": post, "which": which, "front": front,
            "rail": rail, "along": along.astype(np.float32), "lane": lane, "roof": rail & (g.y > 0), "ground": rail & (g.y < 0),
            "near": np.where(front, 1.0, 0.6).astype(np.float32), "on": np.zeros(4 * ROWS), "left": np.zeros(4 * ROWS),
            "pop": np.zeros(4 * ROWS), "mood": rng.choice(4, 4 * ROWS, p=(0.55, 0.0, 0.25, 0.2)),
            "nudge": 9.0, "blink": 0.0, "mail": [], "n": 0, "scroll": 0.0, "goal": 0, "dot": 0, "wait": 0.0}


def sign_on(m, rng, many, stay, front=0.75):
    for _ in range(many):
        post = int(rng.integers(2)) + 2 * int(rng.random() > front)
        who = post * ROWS + int(rng.integers(ROWS))
        m["left"][who] = stay
        m["pop"][who] = 1.0


def render(f, rgb):
    m, c, dt, rng = f.state, f.colour, f.dt, f.cube.rng
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        m["mail"].clear()
        m["left"][:] = 0
        m["nudge"] = 9.0
    alive = min(1.0, 3 * f.energy)
    party = bool(s.drops and s.storm > 0.45 and s.drive > 0.4)
    scene = (s.scene + s.drops - 1) % 3 if party else 0

    # --- who is online -----------------------------------------------------------------------
    m["wait"] += beats
    m["left"] = np.maximum(m["left"] - beats, 0)
    m["pop"] *= np.exp(-dt / (0.5 * s.span))
    if s.drop:
        m["left"][:], m["pop"][:] = 4.0, 1.0
        m["mail"].clear()
    if party:
        m["left"][:] = np.maximum(m["left"], 1.0)
    elif s.togo < 1 and s.since > 8:
        m["left"][:] = 0  # everybody signs off
    else:
        if h.note and m["wait"] > 0.2:
            m["wait"] = 0.0
            sign_on(m, rng, 1 if s.drive < 0.5 else 2, 3.0)
        if ear.beat and s.drive > 0.5:
            sign_on(m, rng, 4, 1.6)
        if ear.beat and s.togo < 17:
            sign_on(m, rng, 2 + int((17 - s.togo) / 4), 1.2)
    goal = m["left"] > 0
    m["on"] += (goal - m["on"]) * (1 - np.exp(-dt / np.where(goal, 0.05 if party or s.drive > 0.5 else 0.22, 0.08)))

    # --- the nudge --------------------------------------------------------------------------------
    m["nudge"] += beats
    if s.drop or ear.beat and s.drive > 0.5:
        m["nudge"] = 0.0
        m["goal"] += 1
        m["dot"] = (m["dot"] + 1) % 3
    m["scroll"] += (m["goal"] - m["scroll"]) * (1 - np.exp(-dt / 0.05))
    hard = (1.0 if party else 0.35) * (1.6 if s.since < 4 else 1.0)
    shake = hard * np.sin(2 * np.pi * 2.6 * m["nudge"]) * np.exp(-m["nudge"] / 0.42)
    m["blink"] = 1.0 if ear.snap else m["blink"] * np.exp(-dt / (0.32 * s.span))

    # --- the lists: dots in rows, fatter with the bass ------------------------------------------------
    tilt = np.where(g.x > 0, 1.0, -1.0)  # one side goes up as the other goes down
    place = g.up * ROWS * 0.999 + 0.75 * shake * tilt
    scrolling = party and scene == 1
    if scrolling:
        place = place + m["scroll"]
    row = np.floor(place).astype(int)
    off = np.abs(place - row - 0.5) * 2
    row = row % ROWS if scrolling else np.clip(row, 0, ROWS - 1)
    who = m["which"] * ROWS + row
    fat = 0.42 + (0.45 * ear.rumble if party else 0.12 * ear.rumble)
    lit = m["on"][who]
    size = np.where(lit > 0.5, fat, 0.36) * (0.35 + 0.65 * np.maximum(lit, 1 - lit))
    dots = m["post"] * np.clip((size - off) * 7 + 0.5, 0, 1) * m["near"]
    rgb += c["away"] * (dots * (1 - lit) * 0.30 * alive * s.light)[:, None]
    glow = dots * lit * (0.75 + 0.45 * m["pop"][who] + (0.25 * ear.thump if party else 0))
    if scrolling:
        status = np.stack((c["online"], c["online"], c["idle"], c["busy"]))[m["mood"][who]]
        rgb += status * (glow * alive * s.hero_light)[:, None]
    else:
        rgb += c["online"] * (glow * alive * s.hero_light)[:, None]
        rgb += c["text"] * (dots * lit * m["pop"][who] ** 2 * 0.35 * alive * s.hero_light)[:, None]

    # --- the window: a title bar above and a task bar below, both knocked about --------------------------
    along = m["along"]
    drums = s.drive * (1.0 if party else 0.6)
    slide = np.abs(along - 0.42 * shake)
    if party and scene == 1:  # someone is typing
        spot = np.stack([np.abs(along - x) for x in (-0.40, 0.0, 0.40)])
        k = spot.argmin(axis=0)
        jump = np.where(k == m["dot"], 1.0, 0.22) * np.where(m["front"], 1.0, 0.55)
        wide = 0.10 + 0.05 * (k == m["dot"]) * np.exp(-m["nudge"] / 0.6)
        rgb += c["text"] * (m["roof"] * (spot.min(axis=0) < wide) * jump * alive * s.light)[:, None]
    else:
        bar = m["roof"] * m["front"] * (slide < 0.44) * (0.25 + 0.75 * ear.thump) * drums
        rgb += c["window"] * (bar * alive * s.light)[:, None]
    task = m["ground"] * (slide < 0.44) * np.where(m["front"], 1.0, 0.5) * drums
    rgb += c["alert"] * (task * m["blink"] * alive * s.light)[:, None]
    rgb += c["window"] * (task * (1 - m["blink"]) * 0.35 * alive * s.light)[:, None]

    # --- messages from friend to friend ----------------------------------------------------------------------
    chatty = party and scene == 2
    if (h.note or chatty and (ear.beat or ear.snap)) and s.light > 0.5 and (not m["mail"] or m["mail"][-1][0] > 0.2):
        m["n"] += 1
        lanes = (0, 4, 1, 0, 3, 4, 2, 5) if chatty else (0, 0, 4, 0)
        for k in range(2 if chatty else 1):
            m["mail"].append([0.0, lanes[(m["n"] + 3 * k) % len(lanes)], 1 if (m["n"] + k) % 2 else -1, 0.14 + 0.22 * rng.random()])
        m["mail"] = m["mail"][-10:]
    for one in m["mail"]:
        one[0] += beats
        at = one[2] * (-0.75 + 1.5 * one[0])
        strip = (m["lane"] == one[1]) & m["rail"] & (np.abs(along - at) < one[3])
        tone = c["text"] if one[2] > 0 else c["online"]
        rgb[strip] = tone * (0.95 * alive * s.hero_light)
    m["mail"] = [one for one in m["mail"] if one[0] < 1.3]
