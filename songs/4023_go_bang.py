"""Five in a row wins. The front of the cube is the board: four edges with five places on each.
Two players set down fat round stones in turn, black glass with a jade rim and milk white, on the
kick and on the clap, and each one lands with a knock that runs along the board. Threes get blocked
with a cheeky shove. Then somebody leaves both ends open: the board goes dark but for four in a row.

The drop is the fifth stone. The winning line flares persimmon from end to end, jumps clean off the
board and smacks into the far side, while every other stone hops up and comes down somewhere stupid.
Then two, three, four are laid on another edge, and bang, it wins again on the next bar. In the
second drop the two players win at once, persimmon against jade. The voice puts a dot in the stones just played.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Go Bang", "artist": "PNAU", "bpm": 121.0, "seconds": 189}
SWATCHES = {"jade": "#00c878", "milk": "#fff0dc", "persimmon": "#ff4a0c"}
BLACK, WHITE = 1, 2
# (line, place, who, is it a block). The lines are the bottom, right, top and left of the front.
GAME = [(0, 1, BLACK, 0), (2, 3, WHITE, 0), (0, 2, BLACK, 0), (2, 2, WHITE, 0), (0, 3, BLACK, 0), (0, 4, WHITE, 1),
        (3, 1, BLACK, 0), (2, 1, WHITE, 0), (2, 0, BLACK, 1), (3, 3, WHITE, 0), (1, 0, BLACK, 0), (0, 0, WHITE, 1),
        (1, 1, BLACK, 0), (3, 4, WHITE, 0), (1, 2, BLACK, 0), (1, 3, WHITE, 1)]
WINS = (0, 2, 1, 3)


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T.astype(np.float32)
    line = np.full(cube.n, -1)
    along = np.zeros(cube.n, np.float32)
    # The back carries the same board, so the crowd's side is always the one that counts
    for edges, k, way in (((1, 8), 0, x), ((0, 4), 1, y), ((10, 5), 2, 1 - x), ((2, 6), 3, 1 - y)):
        on = np.isin(g.edge, edges)
        line[on], along[on] = k, way[on]
    board = line >= 0
    return {
        "hero": Hero("voice"), "score": Score(),
        "board": board, "front": board & (z > 0.5), "line": line, "side": ~board, "deep": 1 - z,
        "u": (np.clip(along, 0, 0.9999) + np.maximum(line, 0)) * 5,
        "off": np.stack((y, 1 - x, 1 - y, x)),  # how far across the face from each line
        "who": np.zeros(20, int), "age": np.full(20, 99.0),
        "move": 0, "turn": 0, "last": 0, "knock": 99.0, "shove": 99.0,
        "from": 0.0, "to": 0.0, "hop": 99.0,
        "n": 0, "won": 99.0, "winner": 0, "row": 0, "in_row": 0, "dot": 0.0, "calm_line": 0.0,
    }


def lay(s, cell, who):
    s["who"][cell], s["age"][cell] = who, 0.0
    s["last"], s["knock"] = cell, 0.0


def scatter(s, rng):
    """Everybody up, and down again somewhere stupid."""
    s["who"][:] = rng.permutation([BLACK] * 4 + [WHITE] * 4 + [0] * 12)
    s["age"][:] = rng.random(20) * 0.3


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, rng, beats = s.ear, f.cube.rng, f.dt / s.span
    if f.discontinuity:
        st["who"][:] = 0
        st.update(won=99.0, hop=99.0, knock=99.0, shove=99.0, move=0, n=0, in_row=0)
    for name in ("knock", "shove", "hop", "won"):
        st[name] += beats
    st["age"] += beats
    alive = min(1.0, 3 * f.energy)
    playing = s.storm > 0.5 and s.since < 900
    st["dot"] = 1.0 if h.note else st["dot"] * np.exp(-beats / 0.7)

    # --- whose move is it ---------------------------------------------------------
    if s.drop:
        st["n"] = 0
        st["row"] = WINS[0]
    elif ear.beat:
        st["n"] += 1
    if playing:
        if s.drop or ear.beat:
            quick = 2 if s.scene % 4 == 2 else 4  # one stretch wins twice as often
            step = st["n"] % quick
            if step == 0:
                st["won"], st["winner"] = 0.0, st["row"]
                st["row"] = WINS[(st["n"] // quick + 1) % 4]
                st["in_row"] = 0
                scatter(st, rng)
            else:
                st["in_row"] = step + 1 if quick == 4 else 4
                st["knock"], st["last"] = 0.0, st["row"] * 5 + st["in_row"] - 1
        if ear.snap and st["hop"] > 0.4:
            st["from"] = st["to"]
            st["to"] += float(rng.integers(1, 4) * rng.choice((-1, 1)))
            st["hop"] = 0.0
    else:
        st["in_row"] = 0
        if ear.beat and s.drive > 0.4 or h.note and s.drive <= 0.4 and st["knock"] > 0.9:
            line, place, who, block = GAME[st["move"] % 16]
            lay(st, (line + st["move"] // 16) % 4 * 5 + place, who)
            if block:
                st["shove"] = 0.0
            st["move"] += 1
        old = st["age"] > 13
        st["who"][old] = 0

    # --- the stones --------------------------------------------------------------
    go = min(1.0, st["hop"] / 0.45)
    go = 1 + 2.2 * (go - 1) ** 3 + 1.2 * (go - 1) ** 2  # overshoots, then settles
    shift = st["from"] + (st["to"] - st["from"]) * go
    if st["hop"] > 2:
        st["from"] = st["to"] = st["to"] % 20
        shift = st["to"]
    u = (st["u"] - shift) % 20
    # A block shoves its neighbours, and they wobble back
    if st["shove"] < 1.5:
        gap = (u - st["last"] - 0.5 + 10) % 20 - 10
        u = (u + 0.45 * np.sign(gap) * (np.abs(gap) < 3.5) * np.exp(-st["shove"] / 0.35) * np.cos(7 * st["shove"])) % 20
    cell = np.minimum(u.astype(int), 19)
    w = np.abs(u - cell - 0.5)
    age, who = st["age"], st["who"]
    grow = np.clip(age / 0.12, 0, 1) * (0.40 + 0.09 * np.exp(-age / 0.25)) * np.clip((13 - age) / 2 + 9 * playing, 0, 1)
    if playing:
        grow = grow * (0.86 + 0.16 * ear.thump)
    r = grow[cell]
    stone = (w < r) & (st["front"] if playing else st["board"])  # in the drop the back keeps only the wins
    level = (0.55 + 0.6 * np.exp(-age / 0.6) + 0.25 * ear.thump)[cell] * stone
    white = who[cell] == WHITE
    black = who[cell] == BLACK
    rim = w > r * 0.45
    rgb += c["milk"] * (level * white * 0.8)[:, None]
    rgb += c["jade"] * (level * black * np.where(rim, 1.0, 0.07))[:, None]
    # Each stone lands with a knock that runs along the board both ways
    if st["knock"] < 2:
        gap = np.abs((st["u"] - st["last"] - 0.5 + 10) % 20 - 10)
        ring = (np.abs(gap - 5.0 * st["knock"]) < 0.38) & st["board"]
        tone = c["jade"] if who[st["last"]] == BLACK else c["milk"]
        rgb += tone * (ring * np.exp(-st["knock"] / 0.6) * 0.8)[:, None]
    # ...and is felt down the sides
    if s.drive > 0.4 and not playing:
        rgb += c["jade"] * ((st["side"] & (st["deep"] < 0.75 * ear.thump)) * 0.4)[:, None]

    # --- both ends left open -------------------------------------------------------
    waiting = s.togo < 8 and not playing
    st["calm_line"] += (waiting - st["calm_line"]) * (1 - np.exp(-beats / 0.8))
    if st["calm_line"] > 0.02:
        rgb *= 1 - 0.9 * st["calm_line"]
    rgb *= s.light * alive
    if st["calm_line"] > 0.02:
        place = st["u"]
        four = (st["line"] == 0) & (place > 0.5) & (place < 4.5) & (np.abs((place + 0.5) % 1 - 0.5) < 0.38)
        four &= place < 0.5 + 4 * np.clip((9 - s.togo) / 5, 0, 1)
        rgb += c["milk"] * (four * st["calm_line"] * alive * s.hero_light * 0.7)[:, None]

    # --- five in a row -----------------------------------------------------------------
    if playing or st["won"] < 3:
        if st["in_row"]:
            place = st["u"] - st["row"] * 5
            on = st["line"] == st["row"]
            rgb[on] = 0
            laid = on & (place < st["in_row"]) & (np.abs(place % 1 - 0.5) < 0.42)
            rgb += c["persimmon"] * (laid * (0.55 + 0.45 * ear.thump) * alive)[:, None]
        won = st["won"]
        lines = [(st["winner"], c["persimmon"])]
        if s.drops >= 2 or s.scene % 4 == 1:
            lines.append(((st["winner"] + 2) % 4, c["jade"] if s.drops >= 2 else c["persimmon"]))
        for k, tone in lines:
            if won > 3.6:
                break
            on = st["line"] == k
            if won < 1.0 or (st["row"] != k or not st["in_row"]):
                fifth = (np.abs(st["u"] % 1 - 0.5) < 0.42) | (won < 0.8)
                rgb[on] = tone * (fifth[on] * (0.55 + 0.6 * np.exp(-won / 0.7)) * alive)[:, None]
            # It jumps off, crosses the face and smacks into the other side
            fly = min(1.0, max(0.0, won - 0.15) / 0.9) ** 0.8
            bar = np.abs(st["off"][k] - fly) < 0.10
            fade = np.exp(-max(0.0, won - 1.05) / 0.35)
            hit = bar & st["board"] & ~on if won > 0.15 else np.zeros(len(bar), bool)
            rgb[hit] = rgb[hit] * (1 - fade) + tone * (1.1 * fade * alive)
        # and rattles the sides on its way past
        run = np.abs(st["deep"] - won * 0.9) < 0.15
        rgb += c["persimmon"] * (st["side"] * run * alive * 0.9)[:, None]
        rgb += c["milk"] * ((st["side"] & (np.abs(st["deep"] * 5 % 1 - 0.5) < 0.36)) * ear.crack * s.storm * 0.55 * alive)[:, None]

    # --- the voice puts a dot in the newest stones -------------------------------------------
    dot = stone & (w < 0.10 + 0.12 * h.level) & (age < (5.0 if playing else 3.2))[cell]
    glow = max(h.shine * h.level, 0.8 * st["dot"]) * alive * s.hero_light * (1 - st["calm_line"])
    rgb += (c["persimmon"] - 0.9 * rgb) * (dot * min(1.0, glow))[:, None]
