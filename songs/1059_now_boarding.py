"""An airport split-flap board. The posts are eight rows of cream slats on black, and the top and bottom rails
are whole lines of letters. On each click exactly one row tips over, flap by flap from left to right, and a
small amber lamp on the front post ticks beside the next flight. Before the drop the board clears itself a row
at a time until only the lamp is left. At the drop every row riffles at once, then they lock from the top down,
one clack each, into solid amber bars: now boarding. After that the bars climb the board a row with each kick
and cream letters run along the rails on the claps, and every eight bars the board riffles into a new layout.
The second drop is the last call: it locks from the bottom up, with red among the amber.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Click Track", "artist": "Tracques", "bpm": 129.0, "seconds": 243}
SWATCHES = {"cream": "#ffe9c4", "amber": "#ff7400", "red": "#ff1e0a", "glint": "#fffaf0"}

ROWS, COLS = 8, 8
BLACK, CREAM, AMBER, RED = range(4)


def setup(cube):
    at = Place(cube)
    flat = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    y = np.clip((at.y + 1) / 2, 0, 0.9999) * ROWS
    side = np.where(flat == 2, -at.z, at.x)          # the side rails read the same way, from the front back
    c = np.clip((side + 1) / 2, 0, 0.9999) * COLS
    rail = (flat != 1) & ~at.corner
    row = np.where(rail, np.where(at.y > 0, ROWS - 1, 0), y.astype(int))
    col = np.where(rail, c.astype(int), np.where(at.x > 0, COLS - 1, 0))
    v = np.where(rail, 1 - c % 1.0, y % 1.0).astype(np.float32)
    slat = ((v > 0.07) & (v < 0.93)).astype(np.float32)          # the gap between two flaps
    slat *= np.where(np.abs(v - 0.5) < 0.03, 0.25, 1.0)          # the hinge
    face = np.where(at.z > 0.8, 1.0, np.where(at.z < -0.8, 0.55, 0.75))
    lamp = (at.z > 0.75) & (at.x > 0.75)
    return {"hero": Hero("lead", 850, 1200), "score": Score(), "cell": row * COLS + col, "v": v,
            "face": face.astype(np.float32), "shade": (slat * face).astype(np.float32), "lamp": lamp, "row": row, "y": y.astype(np.float32),
            "old": np.zeros(ROWS * COLS, int), "new": np.zeros(ROWS * COLS, int), "p": np.ones(ROWS * COLS, np.float32),
            "next": ROWS - 1, "gap": 9.0, "rng": np.random.default_rng(1059), "riffle": 0.0, "locked": ROWS,
            "shift": 0, "layout": 0, "scene": 0, "letter": 0, "tick": 0.0}


def flip(st, cells, to, wait=0.0):
    """Tip these flaps over to new colours, after a wait. A flap that already shows it stays still."""
    to = np.broadcast_to(to, np.shape(cells))
    go = st["new"][cells] != to
    cells, wait = cells[go], np.broadcast_to(wait, np.shape(go))[go]
    st["old"][cells] = np.where(st["p"][cells] > 0.5, st["new"][cells], st["old"][cells])
    st["new"][cells] = to[go]
    st["p"][cells] = -wait


def line(r):
    return np.arange(COLS) + r * COLS


def words(rng, colour=CREAM):
    """A row of the board: a word or two, with the ends shown so that the posts carry it."""
    row = np.full(COLS, colour)
    row[rng.integers(2, 6)] = BLACK
    row[rng.integers(1, 7)] = BLACK
    return row


def boarding(st, r, late):
    """The colours of row ``r`` in the layout the board has now."""
    k, c = st["shift"], np.arange(COLS)
    if st["layout"] % 3 == 0:      # solid bars two rows deep, climbing
        on = np.full(COLS, (r - k) % 4 < 2)
    elif st["layout"] % 3 == 1:    # chevrons pointing up the board
        on = (r + np.abs(c - 3.5).astype(int) - k) % 4 < 2
    else:                          # bars that run out from the left and from the right in turn
        long = 2 + (r * 3 + k * 2) % 6
        on = c < long if r % 2 else c >= COLS - long
    warm = RED if late and (r - k) % 8 < 2 else AMBER
    return np.where(on, warm, BLACK)


def render(f, rgb):
    st, h, rng = f.state, f.state["hero"], f.state["rng"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, min(0.2, f.dt / s.span)
    if f.discontinuity:
        st["new"][:] = st["old"][:] = BLACK
        st["p"][:] = 1
        st["riffle"], st["locked"], st["layout"], st["scene"] = 0.0, ROWS, 0, 0
    st["gap"] += step
    late = s.drops % 2 == 0 and s.drops > 0
    party = s.storm > 0.5 and s.since < 900
    ripple = np.arange(COLS) * 0.045

    if s.drop:
        st["riffle"], st["locked"], st["layout"], st["scene"], st["shift"] = 4.0, 0, 0, 0, 0
    elif party and s.scene != st["scene"]:
        st["scene"], st["layout"] = s.scene, st["layout"] + 1
        st["riffle"], st["locked"] = 1.5, 0

    if st["riffle"] > 0:                     # every row at once, a few flaps at a time
        before, st["riffle"] = st["riffle"], st["riffle"] - step
        if int(before * 4) != int(st["riffle"] * 4) or s.drop:
            pick = np.flatnonzero(rng.random(ROWS * COLS) < (1.0 if s.drop else 0.45))
            flip(st, pick, rng.choice([BLACK, CREAM, AMBER], len(pick), p=[0.4, 0.35, 0.25]), rng.random(len(pick)) * 0.1)
    elif party and st["locked"] < ROWS:      # then lock, one row for each clack
        if ear.beat or st["gap"] > 1.2:
            many = 1 if s.since < 20 else 2
            for _ in range(min(many, ROWS - st["locked"])):
                r = st["locked"] if late else ROWS - 1 - st["locked"]
                flip(st, line(r), boarding(st, r, late), ripple * 0.5)
                st["locked"] += 1
            st["gap"] = 0.0
        # rows still waiting go on riffling
        rest = [r for r in range(ROWS) if (r >= st["locked"] if late else r < ROWS - st["locked"])]
        if rest and (ear.snap or ear.beat):
            pick = np.concatenate([line(r) for r in rest])
            pick = pick[rng.random(len(pick)) < 0.4]
            flip(st, pick, rng.choice([BLACK, CREAM, AMBER], len(pick), p=[0.45, 0.35, 0.2]))
    elif party:                              # now boarding
        if ear.beat or (ear.kick and st["gap"] > 0.6):
            st["shift"] += 1
            st["gap"] = 0.0
            for r in range(ROWS):
                flip(st, line(r), boarding(st, r, late), r * 0.03)
        if ear.snap:                         # letters run along the rails
            st["letter"] = (st["letter"] + 3) % COLS
            pick = np.array([(st["letter"] + d) % COLS + r for r in (0, (ROWS - 1) * COLS) for d in (0, 1)])
            flip(st, pick, CREAM)
    elif s.togo < 9:                         # the board clears for the next flight
        if ear.beat or st["gap"] > 1.0:
            st["gap"] = 0.0
            shown = [r for r in range(ROWS - 1, -1, -1) if st["new"][line(r)].any()]
            for r in shown[:2 if s.togo < 5 else 1]:
                flip(st, line(r), BLACK, ripple)
    else:                                    # departures: one click, one row
        click = ear.beat or ear.snap or h.note
        if click and st["gap"] > (0.45 if s.drive > 0.5 else 0.9) and f.energy > 0.02:
            st["gap"] = 0.0
            busy = s.drive > 0.5 and s.opened > 64
            for j in range(2 if busy else 1):
                r = (st["next"] - j * 4) % ROWS
                full = sum(bool(st["new"][line(q)].any()) for q in range(ROWS) if q != r)
                room = 5 if busy else 3
                show = full < room and (not st["new"][line(r)].any() or rng.random() < 0.4)
                flip(st, line(r), words(rng, AMBER if busy and j else CREAM) if show else BLACK, ripple)
            st["next"] = (st["next"] - 1) % ROWS
            st["tick"] = 1.0

    # Draw the board. A flap falls from the top of its cell to the bottom, and its lip catches the light.
    st["p"] += step / 0.32
    np.minimum(st["p"], 1, out=st["p"])
    p = np.maximum(st["p"], 0)[st["cell"]]
    fall = 1 - p
    new, old = st["new"][st["cell"]], st["old"][st["cell"]]
    C = f.colour
    paint = np.stack((np.zeros(3, np.float32), C["cream"] * 0.72, C["amber"], C["red"]))
    show = np.where(st["v"] > fall, new, old)
    solid = party & (show >= AMBER) & (st["riffle"] <= 0)      # locked bars close up, with no gaps between flaps
    shade = np.where(solid, st["face"], st["shade"]) * np.float32(0.72 + 0.28 * (ear.thump if party else h.level))
    rgb += paint[show] * shade[:, None]
    lip = (np.abs(st["v"] - fall) < 0.10) & (p > 0) & (p < 1) & ((new > 0) | (old > 0))
    rgb[lip] = C["glint"] * 0.95
    rgb *= max(s.light, 0.0)

    # The lamp beside the next flight, ticking
    st["tick"] = 1.0 if ear.beat else st["tick"] * np.exp(-step / 0.5)
    if not party:
        lamp = st["lamp"] & (np.abs(st["y"] - st["next"] - 0.5) < 0.42)
        rgb[lamp] = C["amber"] * np.float32((0.3 + 0.7 * st["tick"]) * max(s.hero_light, 0.25) * min(1.0, f.energy * 6))
