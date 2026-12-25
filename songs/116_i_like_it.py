"""A crush. One is a solid coral block, the other a hollow lilac bracket, exactly the size to fit round it.
They start at the two feet of an arch of the frame, everything else black. Each sung note one of them dares a
step closer, the rail between them blushes, and every four bars one loses its nerve and hops back.

The drop is the moment the bracket clamps shut on the block: wedged in one corner of a black cube, and again in
swapped colours in the corner opposite. Each beat sends a lub-dub of red dots from each corner to the other by a single route, and
every four beats the pair jumps corner. The voice hops a white-hot pair from edge to edge. Then they run laps in
opposite directions and burst where they meet, and a ball and a box lean through each other, red only where they
overlap. The breakdown parts them to the ends of a smile, the arch upside down, sending each other single dots of
light. The second drop is two hearts at right angles, his and hers, each with half the frame, beating in turn.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, box, inside, skin, turned

API = 1
SONG = {"title": "I Like It", "artist": "SLESS/Loboski", "bpm": 174, "seconds": 179}
SWATCHES = {"coral": "#ff4a38", "lilac": "#7a48ff", "heart": "#ff0626", "blush": "#ff4f8c", "hot": "#ffdcd8"}
LAP = (0, 2, 6, 4, 5, 7, 3, 1)  # once round all eight corners


def heart(across, up):
    """How big a heart has to be for its outline to pass through each light."""
    turn = np.linspace(-np.pi, np.pi, 721)
    low, high = np.full(721, 0.3), np.full(721, 2.0)
    bend = np.cos(turn) ** 2 * np.sin(turn) ** 3
    for _ in range(30):
        mid = (low + high) / 2
        out = (mid**2 - 1) ** 3 - mid**5 * bend > 0
        low, high = np.where(out, low, mid), np.where(out, mid, high)
    return (np.hypot(across, up) / np.interp(np.arctan2(up, across), turn, low)).astype(np.float32)


def rail(cube, stops):
    """Lights along a path of edges, and how many edges along it each one is.

    An open path has a twin through the middle of the cube, so both sides of the floor see it.
    """
    twins = [stops] if stops[0] == stops[-1] else [stops, [a ^ 7 for a in stops]]
    legs = [(n, *cube.route(a, b)) for way in twins for n, (a, b) in enumerate(zip(way, way[1:]))]
    return np.concatenate([i for _, i, _ in legs]), np.concatenate([p + n for n, _, p in legs])


def setup(cube):
    g = Place(cube)
    reach = g.gaps  # to each corner in edges, then on round the bend, so a dot keeps its size
    walk = np.where(reach > 1, 1 + np.sqrt(np.maximum(reach**2 - 1, 0)), reach).astype(np.float32)
    return {"walk": walk, "notes": [rail(cube, (k, k ^ 4, k ^ 6, k ^ 7)) for k in range(8)], "halves": (g.x > g.z, g.x <= g.z),
            "hero": Hero("voice", 280, 1000), "score": Score(), "at": g,
            "arch": rail(cube, (1, 3, 7, 5)), "smile": rail(cube, (7, 5, 4, 6)), "lap": rail(cube, LAP + (0,)),
            "hearts": (heart((g.x + g.z) / 1.3, g.y + 0.1), heart((g.x - g.z) / 1.3, g.y + 0.1)),
            "gap": 3.0, "a": 0.0, "b": 3.0, "turn": 0, "beats": 0.0, "shy": 0, "run": 0.0, "met": 0,
            "pulses": [], "kiss": [], "spot": 0, "hop": 9.0, "dots": [], "parted": True, "began": 0.0, "since": 0.0, "apart": 0.0, "missed": False}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        st["pulses"], st["kiss"], st["dots"] = [], [], []
        st.update(gap=3.0, a=0.0, b=3.0, parted=False, missed=False, apart=0.0)
    alive = min(1.0, 4 * f.energy)
    st["beats"] += dt
    st["hop"] += dt
    together = s.storm > (0.3 if s.drops else 0.6)
    if h.note:
        st["turn"] += 1
        st["hop"] = 0.0

    def paint(where, amount, tone):
        rgb[where] += np.asarray(amount, np.float32)[:, None] * tone

    if together:
        met = st["parted"] or s.drop
        if met:  # it lands on this frame, whether or not the song calls it a drop
            st["since"], st["pulses"], st["kiss"] = 0.0, [[0.0, 0]], []
        st["parted"] = False
        st["since"] += dt
        second = s.drops >= 2 or st["missed"]  # they've been apart, so it's different now
        scene = ((3, 1, 2, 0) if second else (0, 1, 2, 3))[int(st["since"] / 32) % 4]
        if ear.beat and not met:
            st["pulses"] = st["pulses"][-3:] + [[0.0, int(ear.beats) % 2]]
        for p in st["pulses"]:
            p[0] += dt
        st["pulses"] = [p for p in st["pulses"] if p[0] < 2.6]
        if scene == 0:
            # Block in bracket, wedged in a corner, and the same in swapped colours in the corner opposite.
            # Every four beats they jump, the bracket flying up the three arms to clamp the block.
            turn = st["since"] % 4
            spot = LAP[int(st["since"] / 4) * 3 % 8]
            beat = np.exp(-st["pulses"][-1][0] / 0.3) if st["pulses"] else 0.0
            for corner, block, clamp in ((spot, c["coral"], c["lilac"]), (spot ^ 7, c["lilac"], c["coral"])):
                walk = st["walk"][:, corner]
                rgb += inside(walk - 0.27 - 0.07 * beat, 0.01)[:, None] * block
                grip = 0.48 + 0.07 * beat + 0.85 * max(0.0, 1 - turn / 0.75) ** 2
                rgb += inside(np.abs(walk - grip) - 0.07, 0.01)[:, None] * clamp * 1.3
            # lub-dub: a long dot and a short one leave each corner for the other, by one route only
            idx, along = st["notes"][spot]
            for age, _ in st["pulses"]:
                for far, half in ((0.4 + 1.3 * age, 0.09), (0.1 + 1.3 * age, 0.04)):
                    if 0.55 < far < 2.45 and age < turn + 0.01:
                        paint(idx, inside(np.abs(along - far) - half, 0.01), c["heart"] * 1.2)
        elif scene == 3:
            # His and hers: two heart outlines at right angles, each kept to its own half of the frame.
            # They take turns, one opening on the beat while the other holds still.
            for side, tone in ((0, c["heart"]), (1, c["lilac"])):
                mine = [p[0] for p in st["pulses"] if p[1] == side]
                grow = 1 - np.exp(-min(mine) / 0.35) if mine else 1.0
                size = 0.62 + 0.62 * grow
                rho, half = st["hearts"][side], st["halves"][side]
                thick = 0.10 + 0.08 * (1 - grow)
                line = inside(np.abs(rho - size) - thick, 0.012)
                rgb += (line * half)[:, None] * tone * 1.2
        elif scene == 1:
            # laps in opposite directions: they pass every four beats, and it goes off
            idx, along = st["lap"]
            st["run"] += dt
            here, there = st["run"] % 8, -st["run"] % 8
            for head, way, tone in ((here, 1, c["coral"]), (there, -1, c["lilac"])):
                behind = (way * (head - along)) % 8
                paint(idx, inside(np.abs(behind - 0.45) - 0.45, 0.01), tone * 1.0)
            if int(st["run"] / 4) != st["met"]:
                st["met"] = int(st["run"] / 4)
                corner = f.cube.corner_xyz[LAP[int(round(here)) % 8]]
                st["kiss"] = [[0.0, np.linalg.norm(f.cube.xyz - corner, axis=1)]]
        else:
            # a ball and a box lean through each other. Outlines, and red where they overlap.
            lean = 0.75 * np.cos(st["beats"] * np.pi / 4)
            yaw = st["beats"] * np.pi / 16
            to = np.array([np.cos(yaw), 0.35 * np.sin(yaw * 2), np.sin(yaw)])
            one = ball(f.cube.xyz - to * lean, 1.45 + 0.08 * ear.thump)
            two = box(turned(f.cube.xyz, yaw, 0.6, at=-to * lean), 0.95, 0.95, 0.95)
            rgb += skin(one, 0.11)[:, None] * c["coral"]
            rgb += skin(two, 0.11)[:, None] * c["lilac"]
            rgb += (inside(np.maximum(one, two)) * (0.35 + 0.65 * ear.thump))[:, None] * c["heart"]
        for k in st["kiss"]:
            k[0] += dt
            rgb += (inside(np.abs(k[1] - 1.1 * k[0]) - 0.16) * np.clip(2.4 - k[0], 0, 1))[:, None] * c["heart"]
        st["kiss"] = [k for k in st["kiss"] if k[0] < 2.4]
        rgb *= (1 - 0.45 * h.shine) * s.storm * alive * s.light
        # The pair, one shape now, hops to a new edge with every note
        if met or h.note and st["since"] > 2:  # the first two beats belong to the two of them
            st["spot"] = 4 if met else (st["spot"] + 3) % 8
        idx, along = f.cube.route(LAP[st["spot"]], LAP[(st["spot"] + 1) % 8])
        open_up = 0.13 + 0.08 * np.exp(-st["hop"] / 0.4)
        off = np.abs(along - 0.5)
        power = (0.35 + 0.65 * max(h.level, np.exp(-st["hop"]))) * alive * s.hero_light
        rgb[idx] *= (off > 0.36)[:, None]  # a dark moat so it reads as one thing
        paint(idx, inside(off - open_up, 0.01) * power, c["hot"] * 1.2)
        paint(idx, inside(np.abs(off - open_up - 0.09) - 0.035, 0.01) * power, c["lilac"] * 1.4)
        return

    # --- apart ------------------------------------------------------------------------------
    if not st["parted"]:
        st["parted"], st["gap"], st["shy"] = True, 3.0, 0
        st["began"] = st["beats"]
    floating = s.drops > 0 and s.drive < 0.5
    st["apart"] = st["apart"] + dt if floating else 0.0
    st["missed"] = st["missed"] or st["apart"] > 16
    idx, along = st["smile"] if s.drops else st["arch"]
    if h.note:  # a step closer, but never quite
        st["gap"] -= 0.10 * (st["gap"] - 0.55)
    if int((st["beats"] - st["began"]) / 16) != st["shy"]:
        st["shy"] += 1
        st["gap"] = min(3.0, st["gap"] + 0.55)
    # Whose turn it is leans in, the other waits
    mine = 0.12 if st["turn"] % 2 else -0.12
    goal = 1.5 + mine * (st["gap"] < 2.6)
    ease = 1 - np.exp(-dt / (1.6 if floating else 0.18))
    st["a"] += (np.clip(goal - st["gap"] / 2, 0.12, 2.9) - st["a"]) * ease
    st["b"] += (np.clip(goal + st["gap"] / 2, 0.1, 2.88) - st["b"]) * ease
    a, b = st["a"], st["b"]
    near = float(np.clip(1 - (b - a - 0.55) / 2.2, 0, 1))
    between = (along > a) & (along < b)
    paint(idx, between * (0.03 + 0.30 * near**2) * alive, c["blush"])
    # Heartbeats: each beat a dot leaves one for the other
    if ear.beat or floating and int(st["beats"] / 2) != int((st["beats"] - dt) / 2):
        st["dots"] = st["dots"][-5:] + [[0.0, len(st["dots"]) % 2 if not st["dots"] else 1 - st["dots"][-1][1]]]
    for d in st["dots"]:
        d[0] += dt / (4.0 if floating else 1.5)
        spot = a + (b - a) * (d[0] if d[1] else 1 - d[0])
        paint(idx, inside(np.abs(along - spot) - 0.045, 0.01) * between * alive, c["heart"] * 1.1)
    st["dots"] = [d for d in st["dots"] if d[0] < 1]
    if s.drops == 0 and s.opened >= 32 or s.drops and not floating:
        # Friends watch from the far side: one corner a beat catches the blush
        who = f.cube.corner[(1, 7, 3, 5)[int(ear.beats) % 4] if not s.drops else (0, 6, 2, 4)[int(ear.beats) % 4]]
        rgb[who] += c["blush"] * (0.7 * ear.thump * s.drive)
    rgb *= (1 - 0.5 * h.shine) * s.light
    glow = (0.55 + 0.45 * max(h.level, np.exp(-st["hop"] / 0.8))) * alive * s.hero_light
    red = near**1.5
    tone_a = c["coral"] + (c["heart"] - c["coral"]) * red + c["hot"] * 0.15 * h.shine
    tone_b = c["lilac"] + (c["blush"] - c["lilac"]) * red + c["hot"] * 0.1 * h.shine
    paint(idx, inside(np.abs(along - a) - 0.18, 0.01) * glow, tone_a * 1.2)
    paint(idx, inside(np.abs(np.abs(along - b) - 0.26) - 0.06, 0.01) * glow, tone_b * 1.5)
