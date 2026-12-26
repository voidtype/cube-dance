"""The bench where they make disco balls. A bald grey globe hangs over a dark frame while tweezers set little square
mirrors on it, tick, tick, tick, a row at a time from the floor up, and every one leaves a champagne freckle on the
edges. One hole stays open at the crown. The drop pushes the last mirror in, somebody finds the lamp, and hard white
squares go sliding up every edge from the floor to the crown, a step on each kick. The singer is one big pink mirror
that jumps about the front face. Later choruses turn the ball sideways, then swap to fat slow squares.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shiny Disco Balls", "artist": "Who Da Funk/Jessica Eve", "bpm": 127.99, "seconds": 205}
SWATCHES = {"grey": "#3c4250", "champagne": "#ffc877", "white": "#fff8ee", "pink": "#ff1f7a", "ice": "#58c8ff"}
CELLS = 6  # mirrors along an edge


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    flat = np.minimum(np.abs(x), np.abs(z))  # 0 in the middle of a side, 1 at a post
    # The way up: out from the middle of the floor edge, up the post, in to the middle of the roof edge
    climb = np.where(at.post, 2 + y, np.where(y < 0, flat, 4 - flat)).astype(np.float32)
    # Every mirror: a stretch of one edge
    along = np.where(at.post, y, np.where(np.abs(x) < np.abs(z), x, z))
    part = np.clip(((along + 1) / 2 * CELLS).astype(int), 0, CELLS - 1)
    ids, cell = np.unique(at.edge * CELLS + part, return_inverse=True)
    n = len(ids)
    where = np.stack([np.bincount(cell, v, n) / np.bincount(cell, minlength=n) for v in (x, y, z)], 1)
    # Set from the floor up, a row at a time, the crowd's side first in each row
    row = np.round((where[:, 1] + 1) * 3)
    order = np.lexsort((cube.rng.random(n), -np.round(where[:, 2]), row))
    order = order[(ids[order] // CELLS + ids[order] % CELLS) % 2 == 0]  # every other one stays bare
    rank = np.full(n, 9999)
    rank[order] = np.arange(len(order))
    # The singer's mirrors: places on the front face, in an order that jumps across it
    spots = np.array([[-1, .35], [1, -.35], [.35, 1], [-.35, -1], [1, .5], [-1, -.5], [-.4, 1], [.4, -1]], np.float32)
    front = z > 0.7
    near = [np.flatnonzero(front & (np.maximum(np.abs(x - a), np.abs(y - b)) < 0.36)) for a, b in spots]
    lat = np.arcsin(np.clip(y / np.sqrt(x * x + y * y + z * z), -1, 1)) / (np.pi / 2)
    return {"hero": Hero("voice", 380, 1300), "score": Score(), "at": at, "climb": climb, "cell": cell,
            "rank": rank[cell], "all": len(order), "lat": lat.astype(np.float32), "near": near, "face": front,
            "set": 0.0, "shown": 0, "glint": np.zeros(n, np.float32), "n": n, "tick": 0.0,
            "slide": 0.0, "to": 0.0, "spin": 0.0, "spot": 0, "sung": 9.0, "clap": 9.0, "wait": 9.0}


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, storm, drive = s.ear, s.storm, s.drive
    b = dt / s.span
    alive = min(1.0, 3 * f.energy)
    near = np.clip(s.togo / 4, 0, 1)
    if f.discontinuity:
        m.update(set=0.0, shown=0, sung=9.0, clap=9.0, wait=9.0)
        m["glint"][:] = 0
    bench = 1 - storm  # how much we're at the bench, not under the lamp

    # --- the bench: mirrors go on in ticks, two to a beat, quicker when the drop is close
    if s.drop:
        m["set"] = 0.35 * m["all"] if s.drops % 2 else 0.2 * m["all"]  # the next ball starts part done
        m["slide"], m["to"] = 0.0, 0.0
    if storm < 0.5:
        m["set"] = min(m["all"] - 1.0, m["set"] + b * (1.0 + 1.0 * (s.togo < 16)) * alive)
    m["tick"] *= np.exp(-b / 0.35)
    m["glint"] *= np.exp(-b / 0.6)
    shown = int(m["set"])
    if shown != m["shown"]:
        fresh = (m["rank"] < shown) & (m["rank"] >= shown - 1)
        m["glint"][np.unique(m["cell"][fresh])] = 1.0
        m["shown"], m["tick"] = shown, 1.0
    if bench > 0.01:
        # the globe itself: grey rings of latitude, bald above the last row
        level = shown / m["all"] * 2 - 1
        ring = (m["lat"] * 5 + 0.5) % 1 < 0.13
        rgb += c["grey"] * (ring * (m["lat"] > level) * alive * bench * 0.55)[:, None]
        have = m["rank"] < shown
        # each mirror only glints while the ball holds it to the light
        glance = np.sin(6.283 * (m["rank"] * 0.381 + 2 * m["spin"]))
        shimmer = np.clip(0.9 * glance, 0, 0.5) + 0.25 * ear.thump * drive * (glance > 0)
        rgb += c["champagne"] * (have * shimmer * alive * bench * (0.35 + 0.65 * near))[:, None]
        rgb += c["white"] * (m["glint"][m["cell"]] * bench * alive)[:, None]
        # the tweezers: a thin white line round the row being set, on the crowd's side
        jaw = np.clip(1.5 - np.abs(g.y - level) / 0.035, 0, 1) * m["face"]
        rgb += c["white"] * (jaw * bench * alive * (0.25 + 0.6 * m["tick"]))[:, None]

    # --- the lamp is on: hard squares climb a step with every kick
    m["spin"] += b / 32
    if ear.beat:
        m["to"] += 1.0
    m["to"] += 0.25 * b
    m["slide"] += (m["to"] - m["slide"]) * (1 - np.exp(-b / 0.16))
    if storm > 0.01:
        kind = (s.scene + s.drops - 1) % 3
        if kind == 0:      # up every edge to the crown
            track, wide = m["climb"] / 0.64 - 0.5 * m["slide"], 0.29
        elif kind == 1:    # the ball turns: they slide round, rows going opposite ways
            way = np.where(g.y > 0.6, 1.0, np.where(g.y < -0.6, -1.0, 0.0))
            track = np.where(g.post, g.y * 1.6 - 0.5 * m["slide"], g.around * 12 - way * 0.5 * m["slide"])
            wide = 0.27
        else:              # up close: fat slow squares, left side against right
            track, wide = m["climb"] / 1.3 - 0.25 * m["slide"] * np.where(g.x > 0, 1, -1), 0.26
        hard = (track % 1) < wide
        number = np.floor(track).astype(int)
        tint = np.where((number % 4 == 0)[:, None], c["champagne"], c["white"])
        # one in five catches the ice-blue gel, once the ball has had its second drop
        if s.drops >= 2:
            tint = np.where((number % 5 == 2)[:, None], c["ice"], tint)
        rgb += tint * (hard * storm * (0.62 + 0.38 * ear.thump) * np.where(g.z > 0, 1.0, 0.75))[:, None]
        # the lamp's own beam: a pink wedge behind the squares that swells with the bass
        beam = np.abs((g.around - 0.25 - 0.17 * np.sin(6.283 * m["spin"] * 2) + 0.5) % 1 - 0.5)
        rgb += c["pink"] * ((beam < 0.02 + 0.035 * ear.rumble) * ~hard * storm * 0.45)[:, None]

    # --- claps: the four front corners wink
    m["wait"] += b
    m["clap"] += b
    if ear.snap and m["wait"] > 1.4 and drive > 0.4:
        m["wait"] = m["clap"] = 0.0
    wink = np.exp(-m["clap"] / 0.35)
    rgb += c["champagne"] * (g.corner * m["face"] * wink * drive * 0.6 * near)[:, None]

    # --- the last mirror goes in: light bursts from the crown and runs down to the floor
    if s.since < 3:
        run = 4 - s.since * 2.2
        blaze = np.clip(1.5 - np.abs(m["climb"] - run) / 0.30, 0, 1)
        rgb += c["white"] * blaze[:, None]
    rgb *= s.light
    # with the roof dark, the hole at the crown is all that's left before it
    if s.togo < 4:
        hole = (m["climb"] > 3.75) & m["face"]
        rgb += c["pink"] * (hole * alive * 0.7 * (1 - near))[:, None]

    # --- the singer: one big pink mirror on the front, a new place for every syllable
    m["sung"] += b
    if h.note and m["sung"] > 0.45:
        m["spot"], m["sung"] = (m["spot"] + 1) % len(m["near"]), 0.0
    glow = h.shine * s.hero_light * min(1.0, 0.45 + 0.6 * h.level)
    if glow > 0.02:
        idx = m["near"][m["spot"]]
        flash = np.exp(-m["sung"] / 0.25)
        rgb[idx] *= 1 - min(1.0, glow * 1.2)
        rgb[idx] += (c["pink"] * (1 - 0.6 * flash) + c["white"] * 0.6 * flash) * glow * 1.1
