"""One post, one cord. A copper cord feeds in along a rail and is wound round a single post, tighter
with every beat, until it can't take more: it buckles, and fat loops drop and stack on the same post.
At the drop the end is let go. The cord cracks out across four edges as a tight helix and spins itself
straight, then flies off and lashes somewhere else. Later it's a spring that gets squashed by the kick, and
a two-strand rope creeping round the frame. After the second break the winding hangs upside down from
the opposite side, and a verdigris cord lashes back at the copper one. Every bass note gives
the cord a jerk and sends a white-hot bead down it."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Supercoil (Extended Mix)", "artist": "Funkin Matt", "bpm": 125.0, "seconds": 389}
SWATCHES = {"copper": "#ff5a14", "hot": "#ffe2bc", "verdigris": "#08c795", "dull": "#7a1c05"}
LASHES = ((5, 7, 3, 2, 0), (5, 1, 3, 2, 6), (5, 7, 6, 4, 0), (5, 4, 6, 7, 3))  # held at corner 5
LOOP = (5, 7, 3, 1, 0, 2, 6, 4)  # all eight corners, back to the start


def setup(cube):
    legs = {}
    for a in range(8):
        for bit in (4, 2, 1):
            idx, along = cube.route(a, a ^ bit)
            u, v = [k for k, b in enumerate((4, 2, 1)) if b != bit]
            off = cube.xyz[idx] - cube.corner_xyz[a]
            turn = np.arctan2(off[:, v], off[:, u]) / (2 * np.pi)  # which side of the truss
            legs[a, a ^ bit] = idx, np.asarray(along, np.float32), turn.astype(np.float32)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "legs": legs, "wind": 0.0, "phase": 0.0,
            "jerk": 0.0, "beads": [], "clock": 0.0, "loose": False, "rolled": 0.0, "snap": 0.0}


def strand(along, turn, turns, phase, width):
    """The cord as a helix round the truss: hard-sided dashes that climb. No turns: a straight line."""
    d = (turns * along - turn - phase) % 1.0
    return np.clip((width - np.minimum(d, 1 - d) * 2) * 9, 0, 1)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    legs, ear, beats = st["legs"], s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(wind=0.0, beads=[], clock=0.0, loose=False, snap=0.0, jerk=0.0, phase=0.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    way = -1 if f.reverse else 1

    if s.drop:
        st.update(clock=0.0, loose=True, beads=[], snap=1.0)
    elif s.storm > 0.5:
        st["loose"] = True
    elif s.storm < 0.3 and st["loose"]:
        st.update(loose=False, wind=0.0, beads=[])
    st["clock"] += beats
    st["snap"] *= np.exp(-beats / 1.2)
    if h.note:
        st["jerk"] += 0.22
        st["beads"] = st["beads"][-3:] + [0.0]
    give = st["jerk"] * (1 - np.exp(-beats / 0.12))
    st["jerk"] -= give
    st["phase"] = (st["phase"] + way * (give + beats * (0.5 if st["loose"] else 0.12 + 0.3 * st["wind"]))) % 1000
    st["beads"] = [b + 3.2 * beats for b in st["beads"] if b < 4.5]
    phase, lift = st["phase"], 0.72 + 0.28 * h.level

    def beads(u):
        glow = np.zeros_like(u)
        for b in st["beads"]:
            glow = np.maximum(glow, np.clip(2.2 - np.abs(u - b) * 13, 0, 1))
        return glow

    def paint(idx, lit, tone, hot, much):
        rgb[idx] += (tone + (c["hot"] - tone) * hot[:, None]) * (lit * much * (1 + 0.12 * hot))[:, None]

    if not st["loose"]:
        # --- winding it up ------------------------------------------------------------------
        flip = 6 if s.drops % 2 else 0  # the second time it hangs from the other side
        st["wind"] = min(1.0, st["wind"] + beats / 120)
        if s.togo < 64:
            st["wind"] = max(st["wind"], 1 - s.togo / 64)
        w = st["wind"]
        idx, along, turn = legs[5 ^ flip, 7 ^ flip]
        stack = 5 * max(0.0, (w - 0.45) / 0.5)
        squash = 0.19 - 0.02 * ear.thump
        whole = int(stack)
        slope = along + 0.012 * np.cos(2 * np.pi * (turn - phase * 0.25))  # loops sit crooked
        level = slope / squash
        loops = (level < whole) & (level % 1.0 > 0.10) & (level % 1.0 < 0.80) & (level > 0)
        lit = loops * (0.35 + 0.25 * ear.thump + 0.4 * (level.astype(int) % 2))
        if 0 < stack < 5:  # the next loop comes down the post and lands on the pile
            fall = min(1.0, (stack - whole) * 1.6)
            at = whole + (1 - fall * fall) * (1 / squash - whole)
            lit = np.maximum(lit, 1.0 * ((level > at + 0.1) & (level < at + 0.80)))
        cord = strand(along, turn, 1.2 + 5.5 * w, phase, 0.46) * (level > whole) * (0.5 + 0.35 * w)
        hot = beads(along * 2.2) * 0.9 + 0.25 * w * ear.thump
        paint(idx, np.maximum(lit, cord), c["copper"], np.clip(hot, 0, 1), alive * lift)
        for bit in (4, 1):  # the pile bulges out along both rails at its foot
            spill, out, _ = legs[5 ^ flip, 5 ^ flip ^ bit]
            rings = sum((np.abs(out - 0.17 - 0.13 * n) < 0.045) * min(1.0, max(0.0, stack - 1.5 * n - 0.5))
                        for n in range(3))
            paint(spill, rings, c["copper"], np.zeros_like(out), alive * (0.45 + 0.45 * ear.thump))
        # the slack still to come lies along the rail, and gets shorter
        idx, along, turn = legs[7 ^ flip, 3 ^ flip]
        tail = strand(along, turn, 0.6 + 2 * w, phase, 0.26) * (along > 0.1) * (along < 0.98 - 0.75 * w)
        paint(idx, tail, c["dull"], np.zeros_like(along), alive)
        # the hand that turns it: a dot going round the free end
        spot = np.clip(1.6 - np.abs(along - (0.98 - 0.75 * w)) * 22, 0, 1) * strand(along, turn, 0, phase * 2, 0.6)
        paint(idx, spot, c["copper"], np.ones_like(along), alive)
    else:
        act = s.scene % 4 if s.since < 900 else 0
        two = s.drops >= 2
        if act in (0, 2):
            # --- let go: it lashes, spins straight and flies off, every eight beats ----------------
            ropes = [(0, st["clock"], c["copper"])]
            if two or act == 2 or s.since > 16:
                ropes.append((7, st["clock"] + 4, c["verdigris"]))
            for mask, clock, tone in ropes:
                route = LASHES[int(clock // 8) % 4]
                k = clock % 8
                tip = 4.15 * (1 - (1 - min(1.0, k / 1.6)) ** 3)
                left = 4.2 * max(0.0, (k - 6.2) / 1.8) ** 2  # the held end comes free
                turns = 6.0 * max(0.0, 1 - k / 6.0) ** 1.5
                wide = 0.54 + 0.12 * min(1.0, k / 6)
                for j in range(4):
                    if tip < j or left > j + 1:
                        continue
                    idx, along, turn = legs[route[j] ^ mask, route[j + 1] ^ mask]
                    u = along + j
                    on = (u < tip) & (u > left)
                    end = np.clip(1.5 - (tip - u) * 6, 0, 1) * (k < 2.4)
                    lit = strand(along, turn, turns * way, phase * (0.35 + turns / 6), wide) * on
                    lit = np.maximum(lit, end * on)  # the cracking tip is solid
                    paint(idx, lit, tone, np.clip(np.maximum(beads(u), end) + 0.35 * st["snap"], 0, 1),
                          alive * (0.62 + 0.38 * h.level + 0.15 * ear.thump))
        elif act == 1:
            # --- springs: two are squashed by a beat while the other two stretch -------------------
            axis = (4, 1, 2)[(s.scene // 4 + s.drops) % 3]
            sides = [b for b in (4, 2, 1) if b != axis]
            for n, a in enumerate((0, sides[0] | sides[1], sides[0], sides[1])):
                mine = (ear.beats + n // 2) % 2 == 0
                squeeze = ear.thump if mine else 0.25 * (1 - ear.thump)
                start = a if n % 2 else a ^ axis
                idx, along, turn = legs[start, start ^ axis]
                length = 0.92 - 0.55 * squeeze
                lit = strand(along / length, turn, 4.0, 0.1 * phase, 0.52) * (along < length)
                cap = np.clip(1.6 - np.abs(along - length) * 24, 0, 1)
                tone = c["verdigris"] if two and n // 2 else c["copper"]
                paint(idx, np.maximum(lit, cap), tone, np.clip(cap + beads(along * 3) * 0.7, 0, 1),
                      alive * (0.5 + 0.5 * squeeze + 0.2 * h.level))
        else:
            # --- a rope of two strands creeps round all eight corners --------------------------------
            head = way * st["clock"] * 0.5 % 8
            for j in range(8):
                gone = (head - j) % 8
                idx, along, turn = legs[LOOP[j], LOOP[(j + 1) % 8]]
                back = (gone - along) % 8
                on = back < 4.2
                if not on.any():
                    continue
                front = np.clip(1.5 - back * 7, 0, 1)
                hot = np.clip(front + beads(back), 0, 1)
                level = alive * (0.6 + 0.4 * h.level)
                paint(idx, np.maximum(strand(along, turn, 2.5, phase, 0.46), front) * on, c["copper"], hot, level)
                paint(idx, strand(along, turn, 2.5, phase + 0.5, 0.40) * on, c["verdigris"], beads(back), level * 0.85)
    # The returning end bows under the drum and pulls tight on the clap.
    if s.drive > 0.18:
        lift = s.drive * alive
        bar = (ear.beats // 8) % 4
        post = 1 if not (s.drops % 2) else 5
        idx, u, turn = legs[post, post ^ 2]
        tension = 0.22 + 0.46 * ear.thump + 0.19 * ear.rumble
        wrap = strand(u, turn, 3 + bar, -phase, .64)
        lit = wrap * (u < tension) + .56 * (np.abs(u - tension) < .06)
        paint(idx, lit, c["verdigris"], np.zeros_like(u), .84 * lift)
        idx, u, _ = legs[3, 7]
        teeth = ((u * (6 + bar * 2)) % 1 < .38) & (u > .08) & (u < .92)
        split = np.abs(u - .5)
        arc = np.clip(1.3 - 14 * np.abs(split - .49 * (1 - ear.crack)), 0, 1)
        paint(idx, teeth * ear.air * .68 + arc * ear.crack, c["copper"], arc * .45, lift)
    rgb *= max(s.light, s.hero_light * 0.5)
