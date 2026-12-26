"""The row of chairs at the school dance. Eight chairs in their best colours sit along the front of the floor, and the
mustard one on the right has combed his hair for this. Plum and peach couples turn overhead, stepping on every kick and
dipping down the posts; the snare throws paper streamers across the front. She is a tall pane of rose light who comes
along the row, stops, thinks about it and comes on, brighter with every word sung.
On the drop she stops in front of him: his post shoots up gold, runs over the roof and down the far side, an arch for two.
Then he dances with her (in his head), then she reaches past him for her coat and the gold sinks back into his chair.
From the second drop on the gold goes up all four posts and rings the whole roof before she walks out."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Passin' Me By", "artist": "The Pharcyde", "bpm": 174.1, "seconds": 304}
SWATCHES = {"mustard": "#ffae08", "rose": "#ff2f6e", "plum": "#6a12a8", "peach": "#ff4a1c", "floor": "#a83c08",
            "paper": "#ffd9a8"}
SUITS = ("#0a9c90", "#2456e0", "#b01238", "#1f9a3c", "#8a4ae0", "#0f7fc4", "#c4481a")  # the other seven
STOPS = (0, 1, 1, 2, 3, 3, 5, 6)  # which chair she has got to, every four beats


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    row = np.clip((x + 1) * 4, 0, 7.999)
    seat = row.astype(int)
    front = z > 0.78
    suits = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in SUITS] + [[1.0, 0.62, 0.02]], np.float32)
    gap = np.abs(row % 1 - 0.5) < 0.37
    # The arch over the front: 0 at the foot of his post, 1 at its top, 2 across the roof, 3 at the far foot
    arch = np.full(cube.n, 99.0, np.float32)
    right, left, top = front & (x > 0.78), front & (x < -0.78), front & (y > 0.78)
    arch[left] = 2 + (1 - y[left]) / 2
    arch[top] = 1 + (1 - x[top]) / 2
    arch[right] = (y[right] + 1) / 2
    # All four posts at once, then the roof from its corners to the middles
    roof = np.where(y > 0.78, 1 + np.minimum(1 - np.minimum(np.abs(x), np.abs(z)), 1), 99.0)
    allup = np.where((np.abs(x) > 0.78) & (np.abs(z) > 0.78), (y + 1) / 2, roof).astype(np.float32)
    return {"hero": Hero("voice", 250, 1200), "score": Score(), "at": at, "seat": seat, "suits": suits[seat],
            "chairs": front & (y < -0.72) & gap, "low": y < -0.72, "front": front, "arch": arch, "allup": allup,
            "boards": (y < -0.78) & ~front & ((np.maximum(np.where(np.abs(x) < np.abs(z), x, z), -1) * 5) % 1 < 0.32),
            "stream": front & (y > 0.55) & ((x * 4 + y * 3) % 1 < 0.4), "his": front & (x > 0.72),
            "her": -1.2, "turn": 0.0, "goal": 0.0, "hop": 0.0, "clap": 0.0, "dip": 0.0}


def render(f, rgb):
    q, c, dt = f.state, f.colour, f.dt
    h, g, dim = q["hero"], q["at"], q["score"]
    s = dim.follow(f, h)
    ear, span = s.ear, s.span
    x, y = g.x, g.y
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        q["her"], q["goal"], q["turn"], q["dip"], q["clap"] = -1.2, 0.0, 0.0, 0.0, 0.0
    ease = lambda beats: 1 - np.exp(-dt / (beats * span))

    def lay(mask, colour):
        rgb[:] += np.asarray(mask, np.float32)[:, None] * colour

    beat = ear.beats
    step = (beat - s._began) % 32
    scene = s.scene % 4 if s.drops else 1
    if s.since < 2:
        scene = 0
    if ear.kick:
        q["dip"] = 1.0
        q["goal"] += 1 / 16
    if ear.snap:
        q["clap"] = 1.0
    q["dip"] *= np.exp(-dt / (0.9 * span))
    q["clap"] *= np.exp(-dt / (0.8 * span))
    q["goal"] += dt / span / 64
    q["turn"] += (q["goal"] - q["turn"]) * ease(0.35)
    # The whole hall holds its breath before a chorus: the couples and floor go down, the row stays
    hush = float(np.clip((s.togo - 1) / 8, 0.12, 1)) if s.togo < 10 else 1.0
    drive = s.drive

    # --- the couples overhead, turning on the kick
    a = (g.around - q["turn"]) % 0.5 * 2
    foot = 0.45 - (0.25 + 0.9 * q["dip"]) * drive if scene != 2 else -0.72
    arched = s.drops > 0 and scene == 0  # the front is his alone then
    up = y > foot
    if arched:
        up = up & ~q["front"]
    slim = 0.24 if scene == 2 else 0.17
    him, them = (a < slim) & up, (a > slim + 0.05) & (a < 2 * slim + 0.05) & up
    level = alive * hush * (0.30 + 0.35 * drive + 0.35 * q["dip"] * drive)
    one, two = (c["mustard"], c["rose"]) if scene == 2 else (c["plum"] * 1.4, c["peach"])
    lay(him, one * level)
    lay(them, two * level)

    # --- the varnished floor is the bass
    lay(q["boards"], c["floor"] * (alive * hush * (0.15 + 0.85 * ear.rumble)))

    # --- the snare throws paper streamers over the front
    lay(q["stream"], c["paper"] * (0.75 * q["clap"] * drive * hush * alive * (not arched)))

    # --- the row of chairs. The one she's beside sits up, the rest bob in twos
    where = STOPS[step // 4] if scene != 0 else 6
    if scene == 3:
        where = 6 if step < 12 else 9
    elif scene == 2:
        where = 6
    goal = -0.875 + where * 0.25
    if step == 0 and scene == 1 and q["her"] > 0.9:
        q["her"] = -1.3  # and round again
    q["her"] += (goal - q["her"]) * ease(1.1 if scene else 0.3)
    her = q["her"]
    bob = 0.45 + 0.55 * q["dip"] * (q["seat"] % 2 == beat % 2)
    close = np.clip(1.4 - np.abs(x - her) * 3.2, 0, 1)
    lay(q["chairs"], q["suits"] * np.maximum(bob, close)[:, None] * (0.25 + 0.75 * alive))
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- him. In a verse the gold climbs his post as she comes near, and falls back
    near = float(np.clip(1.25 - abs(her - 0.875), 0, 1))
    gold = c["mustard"]
    if arched:
        path = q["arch"] if s.drops % 2 else q["allup"]
        ahead = 0.6 + s.since * (1.5 if s.drops % 2 else 1.2)
        lit = path < ahead
        pulse = 0.85 + 0.40 * q["dip"]
        rgb *= 1 - 0.9 * lit[:, None]
        lay(lit, gold * pulse * s.hero_light)
        lay(np.abs(path - ahead) < 0.10, c["paper"] * s.hero_light)
    else:
        tall = -0.72 + 1.5 * near**2 * (0.55 + 0.45 * h.level)
        if scene == 3:
            tall = 1.05 - 1.8 * min(1.0, step / 20)  # sinking back into his chair
        lay(q["his"] & (y < tall), gold * (0.75 + 0.25 * q["dip"]) * s.hero_light * max(0.3, alive))

    # --- her: a pane of rose across the whole hall, wider and brighter as he sings about her
    wide = 0.09 + 0.12 * h.level + (0.22 + 0.15 * q["dip"]) * arched
    pane = np.clip((wide - np.abs(x - her)) * 25, 0, 1) * (0.45 + 0.55 * q["front"])
    under = 1 - 0.85 * np.clip(pane, 0, 1)
    rgb *= under[:, None]
    lay(pane, (c["rose"] + 0.25 * h.level * c["paper"]) * ((0.55 + 0.6 * h.level) * s.hero_light * alive))
