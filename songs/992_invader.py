"""Arcade aliens, coming down. Blocky lime ranks shuffle sideways, step down a notch, and thin out as white bolts climb
both front posts and pick them off, and the fewer there are the faster they march. In a breakdown only the magenta saucer
is left, sliding along the top. The drop lets one land: a single alien as big as the cube falls in from the top, its square
legs bend the bottom edges, the blue cannon under it goes dark, and it stomps from side to side on the beat, opening up
with every growl of the bass. Each eight bars another kind lands. After the second landing they come in negative, black
aliens cut out of a magenta screen."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Invader [EDM.com Premiere]", "artist": "Far Too Loud", "bpm": 128.0, "seconds": 281}
SWATCHES = {"lime": "#5dff14", "acid": "#e6ff8a", "saucer": "#ff1fa8", "cannon": "#19c8ff", "bolt": "#f4fff0"}

CRAB = ("..#.....#..", "#..#...#..#", "#.#######.#", "###.###.###", "###########", ".#########.", "..#.....#..", ".#.......#.",
        "..#.....#..", "...#...#...", "..#######..", ".##.###.##.", "###########", "#.#######.#", "#.#.....#.#", "...##.##...")
SQUID = ("....###....", "..#######..", "###########", "##..###..##", "###########", "..##...##..", ".#..###..#.", "#.........#",
         "....###....", "..#######..", "###########", "##..###..##", "###########", "...##.##...", "##..#.#..##", "..##...##..")
BLOB = ("...#####...", ".#########.", "###########", "#..##.##..#", "###########", "..###.###..", "##.......##", "##.......##",
        "...#####...", ".#########.", "###########", "#..##.##..#", "###########", "..###.###..", ".##.....##.", "..##...##..")


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    flat = np.where(np.abs(z) > 0.74, x, z)  # each face has its own screen
    kinds = np.zeros((3, 2, 8, 17), np.float32)  # with three empty columns each side to walk into
    for i, rows in enumerate((CRAB, SQUID, BLOB)):
        for j, row in enumerate(rows):
            kinds[i, j // 8, j % 8, 3:14] = [q == "#" for q in row]
    return {"hero": Hero("bass"), "score": Score(), "at": at, "kinds": kinds,
            "col": np.clip(((flat + 1) / 2 * 11).astype(int), 0, 10), "row": np.clip(((1 - y) / 2 * 8).astype(int), 0, 7),
            "fine_c": np.clip(((flat + 1) / 2 * 16).astype(int), 0, 15), "fine_r": np.clip(((1 - y) / 2 * 15).astype(int), 0, 14),
            "front": z > 0.74, "flat": flat, "low": (y < -0.74), "top": y > 0.74,
            "alive": np.ones((3, 5), bool), "march": 0, "down": 0, "wait": 0.0, "bolts": [], "gun": 0.0, "aim": 0.5, "kick": 0.0,
            "land": 9.0, "legs": 0, "step": 0, "giant": False, "lands": 0, "ufo": -1.6, "heard": 0, "boom": 0.0, "rest": 0.0, "bars": 0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, rng = s.ear, f.cube.rng
    beats = min(f.dt / s.span, 0.3)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(giant=False, lands=0, heard=0, bolts=[], land=9.0, rest=0.0, bars=0)
        st["alive"][:] = True
    if ear.beat and s.drive > 0.5:
        st["heard"] += 1

    # --- has one landed? Ranks again for eight bars in every thirty-two ---
    # The weight only has to come back after a rest, it needn't be all of it
    st["rest"] = min(1.0, st["rest"] + beats * 0.12) if ear.drive < 0.25 else st["rest"]
    enough = 0.10 if st["giant"] else 0.28 if st["rest"] >= 1 else 0.6
    heavy = (s.drops > 0 or st["lands"] > 0 or st["heard"] >= 32 or st["rest"] >= 1) and ear.drive > enough
    if s.drop or heavy and st["rest"] >= 1 and not st["giant"]:
        st["bars"], st["rest"] = 0, 0.0
    elif ear.beat:
        st["bars"] += 1
    big = heavy and st["bars"] % 128 < 96
    if s.drop or big and not st["giant"] and (ear.beat or ear.kick):
        st["land"], st["giant"] = 0.0, True
        st["lands"] += 1
        st["alive"][:] = True
    elif not big and st["land"] > 8:
        st["giant"] = False
    st["land"] = min(99.0, st["land"] + beats)
    if ear.kick:
        st["kick"] = 1.0
    st["kick"] *= np.exp(-beats / 0.6)
    st["boom"] = 1.0 if ear.snap else st["boom"] * np.exp(-beats / 0.5)

    if st["giant"]:
        # --- the big one, stomping ---
        if ear.beat:
            st["step"] += 1
        if h.note or ear.beat:
            st["legs"] ^= 1
        walk = (0, 1, 2, 1, 0, -1, -2, -1)[st["step"] % 8]
        kind = st["kinds"][(st["bars"] // 32 + st["lands"] - 1) % 3, st["legs"]]
        fall = int(np.ceil(8 * max(0.0, 1 - st["land"] * 2.5)))  # half a beat from the top to the floor
        row = st["row"] + fall
        shown = np.where(row < 8, kind[np.minimum(row, 7), st["col"] + 3 - walk], 0)
        negative = s.drops > 1 or st["lands"] > 2
        body = c["saucer"] if negative else c["lime"]
        if negative:
            shown = 1 - shown
        power = (0.62 + 0.23 * h.level + 0.25 * st["kick"]) * np.where(st["front"], 1.0, 0.6)
        rgb += body * (shown * power * alive)[:, None]
        hot = shown * (st["row"] >= 3) * (st["row"] <= 4) * st["front"]  # it opens its mouth on the growl
        rgb += c["acid"] * (hot * h.level * 0.7 * alive)[:, None]
        # its feet bend the bottom edges: a dent under each one that runs out to the corners
        out = np.abs(np.abs(st["flat"] - walk * 0.18) - 0.35)
        dent = np.clip(2 - np.abs(out - 0.9 * (1 - st["kick"])) / 0.07, 0, 1) * st["low"]
        rgb += c["bolt"] * (dent * st["kick"] * 0.9 * alive)[:, None]
        if st["land"] < 3:
            wave = np.clip(2 - np.abs((1 - g.y) / 2 - 1 + 0.55 * st["land"]) / 0.05, 0, 1)  # the thud climbs the posts
            rgb += c["bolt"] * (wave * (1 - st["land"] / 3) * alive)[:, None]
    else:
        # --- the ranks ---
        left = st["alive"].mean()
        calm = s.drive < 0.4 and ear.drive < 0.35
        st["wait"] += beats * (1 + (left < 0.7) + 2 * (left < 0.35)) * (0.5 if calm else 1.0)
        if st["wait"] >= 1:
            st["wait"] = 0.0
            st["march"] += 1
            if st["march"] % 4 == 0:
                st["down"] += 1
        shift = (0, 1, 2, 1)[st["march"] % 4]
        r, q = (st["fine_r"] - st["down"]) % 15, (st["fine_c"] - shift) % 16
        # each alien is three blocks by three, on legs that open and shut
        inr, inq = r % 5, q % 4
        legs = np.where(inr == 3, (inq == 1) if st["march"] % 2 else (inq != 1), True)
        up = st["alive"][r // 5, np.minimum(q // 4, 4)] & (inr < 4) & (inq < 3) & legs & (st["front"] | (r < 5))
        tone = (0.40 + 0.35 * h.level + 0.25 * st["kick"]) * np.where(st["front"], 1.0, 0.5) * (0.12 + 0.95 * min(1.0, 1.2 * f.energy) if calm else 1.0)
        rgb += c["lime"] * (up * tone * alive)[:, None]

        # --- the cannon, and bolts up both front posts ---
        if ear.snap and not calm or calm and ear.beat and ear.beats % 4 == 0:
            st["bolts"] = st["bolts"][-3:] + [0.0]
            st["aim"] = rng.uniform(-0.7, 0.7)
        st["gun"] += (st["aim"] - st["gun"]) * (1 - np.exp(-beats / 0.35))
        gun = st["low"] & st["front"] & (np.abs(g.x - st["gun"]) < 0.24)
        rgb[gun] = c["cannon"] * ((0.65 + 0.35 * st["boom"]) * alive)
        for i, k in enumerate(st["bolts"]):
            st["bolts"][i] = k = k + beats * 1.6
            shot = st["front"] & (np.abs(g.x) > 0.74) & (np.abs((g.y + 1) / 2 - k) < 0.09)
            rgb[shot] = c["bolt"] * alive
            if k > 1:
                there = np.argwhere(st["alive"][:, :4])
                if len(there) > 3:
                    st["alive"][tuple(there[rng.integers(len(there))])] = False
                else:
                    st["alive"][:] = True  # the next wave
        st["bolts"] = [k for k in st["bolts"] if k <= 1]

        # --- the saucer has the top to itself when the drums stop ---
        if calm:
            st["ufo"] += beats * 0.35
            if st["ufo"] > 1.6:
                st["ufo"] = -1.6
            off = np.abs(g.x - st["ufo"])
            hull = st["top"] & st["front"] & (off < 0.42)
            lamp = ((g.x - st["ufo"]) * 6 + st["march"]) % 1.0 < 0.6
            rgb[hull] = c["saucer"] * (np.where(lamp[hull], 1.0, 0.25) * (0.6 + 0.4 * h.level) * alive)[:, None]
    rgb *= s.light
