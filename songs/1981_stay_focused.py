"""An archer's sight. While he aims there's almost nothing: four magenta marks where the cross hairs meet the front of
the cube, and one thin violet square inside them. The marks wander, less with each breath. As the string is drawn back
the square closes from the bottom up and the marks slide round the frame after it, until all that's left is one
magenta point in the middle of the top. When the sound thins out, that goes nearly black too.

The drop is the loose, and only two beats of real weight can let go of the string. A fat white shaft crosses the
cube from the back to the front, and magenta squares break outwards from it with black between them. The violet is gone.
From then on every kick is an arrow that strikes a square, small and then big, and the snare throws the sight somewhere new.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Stay Focused", "artist": "Feed Me", "bpm": 125.0, "seconds": 290}
SWATCHES = {"pin": "#ff1480", "shaft": "#ffffff", "ink": "#4310ff", "ice": "#9fd8ff"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    ax, ay = np.abs(x), np.abs(y)
    front, back = z > 0.74, z < -0.74
    square = np.maximum(ax, ay)
    sides = (ax > 0.74) & (ay > 0.74)
    posts, ends = front & (ax > 0.74), front & (ay > 0.74)
    out, plain = np.full(cube.n, 9.0), ~at.corner
    flights = [np.where((ax > 0.74) & plain & ~sides, (1 - y) / 2, out),    # down all four posts
               np.where((ay > 0.74) & plain & ~sides, (1 + x * np.sign(y)) / 2, out),    # across the top and back along the bottom
               np.where((ay > 0.74) & plain & ~sides, 1 - ax, out),         # in from both ends, top and bottom
               np.where(front & plain, (np.arctan2(y, x) / TAU * 2) % 1.0, out)]  # two, round the target
    # How far out each light is for a square that starts at the back, comes forward and opens to the front's outer edge
    wide = np.where(front, 3 + (square - 0.7) / 0.3, np.where(back, 1.0 - (square - 0.7) / 0.3, 2 + z))
    return {
        "hero": Hero("bass", 60, 400), "score": Score(fade=False), "at": at, "front": front, "posts": posts, "ends": ends,
        "faces": np.where(front, 1.0, np.where(back, 0.75, 0.0)).astype(np.float32), "flights": [q.astype(np.float32) for q in flights], "square": square.astype(np.float32), "wide": wide.astype(np.float32),
        "plain": front & plain, "thin": front & (z > 0.9) & (square < 0.74), "bow": front & plain & (ax > 0.9),
        "turn": (np.arctan2(x, y) * front).astype(np.float32),    # angle from the middle of the top, clockwise
        "aim": np.zeros(2), "to": np.zeros(2), "draw": 0.0, "clock": 0.0, "arrow": 9.0, "count": 0, "snare": 0.0,
        "loose": 0.0, "usual": 0.0, "body": 0.0, "age": 999.0, "loosed": False, "most": 1e-4, "turns": 0, "wave": 0.0, "heavy": False, "light": 0.0, "dark": 0.0,
        "twang": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(loosed=False, usual=0.0, body=0.0, age=999.0, draw=0.0, loose=0.0, heavy=False, light=0.0, dark=0.0, clock=0.0, turns=0, most=1e-4)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    # There's no deck to say where a chorus is, so hear the weight of the song come back. One boom isn't enough
    loud = ear._loud
    st["most"] = max(loud, st["most"] * np.exp(-f.dt / 300), 1e-4)
    st["usual"] += (loud - st["usual"]) * (1 - np.exp(-beats / (3 if st["usual"] < 0.3 * loud else 14)))
    st["body"] = max(loud, st["body"] * np.exp(-beats / 50))
    power = loud / st["most"]
    high = loud > 0.24 or st["turns"] and power > 0.62 or st["clock"] > 72 and loud > 2.6 * st["usual"]
    st["age"] += beats
    st["light"] = 0.0 if power > 0.5 else st["light"] + beats
    if ear.beat:  # a beat is heavy if the weight was there during it, and this one makes two running
        if st["heavy"] and high and not st["loosed"]:
            st.update(loosed=True, age=0.0, turns=st["turns"] + 1, count=0, arrow=0.0)
        st["heavy"] = False
    elif high and not st["heavy"]:
        st["heavy"], st["twang"] = True, 1.0
    if st["loosed"] and st["light"] > 3 and st["age"] > 32:
        st.update(loosed=False, draw=0.0)
    go = float(st["loosed"])
    st["loose"] += (go - st["loose"]) * (1 - np.exp(-beats / (0.04 if go > st["loose"] else 1.0)))
    loose, hold = st["loose"], 1 - st["loose"]
    st["twang"] *= np.exp(-beats / 0.4)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.5)

    # --- aiming: one thin square, and four marks -------------------------------------------------------------------
    turn = np.abs(st["turn"])
    if go < 0.5:
        st["draw"] = min(1.0, st["draw"] + beats / (34 if st["turns"] else 110))
    closing = np.clip((st["draw"] - 0.35) / 0.6, 0, 1)
    quiet = float(loud < 0.52 * st["body"]) * np.clip((st["draw"] - 0.68) * 10, 0, 1)
    st["dark"] += (quiet - st["dark"]) * (1 - np.exp(-beats / (0.8 if quiet > st["dark"] else 0.3)))
    seen = 1 - 0.93 * st["dark"]
    if hold > 0.02:
        line = st["thin"] * np.clip((np.pi * (1 - closing) - turn) * 9 + 1, 0, 1) * (closing < 0.99)
        rgb += c["ink"] * (line * (0.42 + 0.2 * ear.rumble) * hold * alive * seen)[:, None]
        drift = 0.62 * (1 - 0.9 * st["draw"])
        w = TAU * st["clock"]
        st["to"] = drift * np.array([np.sin(w / 22) + 0.3 * np.sin(w / 8.6), np.cos(w / 15.4) + 0.3 * np.sin(w / 10.2)])
        x, y = st["aim"]
        # where the marks are round the frame. The bottom one goes both ways at once
        low = np.arctan2(x, -0.95)
        for k, a in enumerate((np.arctan2(x, 0.95), np.arctan2(0.95, y), np.arctan2(-0.95, y), low, low - np.sign(low + 1e-9) * TAU)):
            off = np.abs(st["turn"] - a * (1 - closing))
            mark = st["plain"] * np.clip((0.17 - off) * 18, 0, 1) * (np.clip(1.4 - 1.6 * closing, 0, 1) if k else 1)
            np.maximum(rgb, (c["pin"] + (c["shaft"] - c["pin"]) * st["twang"]) * (mark * hold * alive * seen)[:, None], out=rgb)

    # --- loosed: arrows, and the squares they strike -------------------------------------------------------------
    st["arrow"] += beats
    if ear.beat:
        st["arrow"] = 0.0
        st["count"] += 1
    age = st["age"]
    if loose > 0.02:
        burst = float(np.exp(-max(0.0, age - 6) / 2)) if age < 16 else 0.0
        if burst > 0.02:
            # the squares, one after another out to the edge, with black between them
            band = ((st["wide"] - 1.5 * age) % 1.2 < 0.55) * (st["wide"] < 6.0 * age - 1.2)
            rgb += c["pin"] * (band * burst * loose)[:, None]
        if age < 1.2:  # the shaft: it has gone through the whole cube in well under a beat
            behind = 1.6 + 6.0 * age - st["wide"]
            rgb += c["shaft"] * ((behind > 0) * np.clip(2.6 - behind, 0, 1))[:, None]
        steady = 1 - burst
        q, head = st["flights"][int(st["count"] // 32 % 4)], 2.8 * st["arrow"]
        behind = head - q
        fly = (behind > 0) * np.clip(1.25 - behind / 0.8, 0, 1) * (q < 2)
        rgb += c["shaft"] * (fly * steady * loose * alive)[:, None]
        # it strikes: the small square, black, then the big one
        since = st["arrow"] - 0.22
        if since > 0:
            small = (st["square"] < 0.86) * np.exp(-max(0.0, since - 0.24) / 0.10)
            big = (st["square"] >= 0.86) * (since > 0.28) * np.exp(-max(0.0, since - 0.6) / 0.35)
            rgb += c["pin"] * ((small + big) * st["faces"] * steady * loose * alive)[:, None]
        # the growl stands in waves on the bowstrings
        st["wave"] += beats * (0.5 + h.pitch)
        if h.level > 0.05:
            hum = np.sin((2 + round(5 * h.pitch)) * np.pi * (g.y + 1) / 2 + np.pi * st["wave"])
            rgb += c["ice"] * (st["bow"] * (np.abs(hum) > 0.72) * h.level * 0.45 * steady * loose * alive)[:, None]
        # the sight, thrown about by the snare
        if ear.snap:
            st["to"] = f.cube.rng.uniform(-0.62, 0.62, 2)
        fat = 0.17 + 0.07 * st["snare"]
        marks = st["ends"] * np.clip((fat - np.abs(g.x - st["aim"][0])) * 20, 0, 1)
        marks = np.maximum(marks, st["posts"] * np.clip((fat - np.abs(g.y - st["aim"][1])) * 20, 0, 1)) * steady * loose
        rgb *= (1 - 0.85 * marks)[:, None]
        rgb += (c["pin"] + (c["shaft"] - c["pin"]) * 0.7 * st["snare"]) * (marks * alive)[:, None]
    st["aim"] += (st["to"] - st["aim"]) * (1 - np.exp(-beats / (0.12 if loose > 0.5 else 0.8)))
