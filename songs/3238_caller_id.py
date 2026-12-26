"""Unknown number, two in the morning. Ten blank slots sit along the top front edge, and as it rings the posts
rattle and one more digit tumbles, then holds: a little block pattern in seafoam. Nine are in and the last just
spins. When the song opens up the call is answered: the number burns coral on the front, a ring runs down the sides
and the same ten digits light on the back edge. It's coming from inside the house. From then on the voice talks up
the posts, keys are punched on the kick, the number marches round the frame, and it jumps from edge to edge.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Caller ID", "artist": "Mat Zo", "bpm": 150, "seconds": 242}
SWATCHES = {"foam": "#38ffb0", "coral": "#ff4a2e", "grey": "#8c98a8", "white": "#fff2ea", "blue": "#2a50ff"}
# Four blocks to a digit, two over two, so each one is a shape of its own
DIGITS = np.array([0b1111, 0b1010, 0b0111, 0b1011, 0b1101, 0b1110, 0b0110, 0b1001, 0b0101, 0b0011])
BITS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.float32)


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    st = {"hero": Hero("voice", 280, 1600), "score": Score(fade=False), "rng": cube.rng}
    # Forty slots round the front square and forty round the back: top, right post, bottom, left post
    for name, face in (("front", z > 0.95), ("back", z < -0.95)):
        k = np.flatnonzero(face)
        u, v = x[k], y[k]
        flat = np.abs(v) >= np.abs(u)
        way = np.where(flat, np.where(v > 0, 0, 2), np.where(u > 0, 1, 3))
        along = np.choose(way, (u, -v, -u, v)) / 2.62 + 0.5
        at = np.clip(along, 0, 0.9999) * 10
        inner = np.maximum(np.abs(u), np.abs(v)) < 1.15
        half = (at % 1 >= 0.5).astype(int)
        st[name] = k
        st[name + "_cell"] = (way * 10 + at.astype(int)) * 4 + inner * 2 + half
        st[name + "_solid"] = ((at % 1 > 0.10) & (at % 1 < 0.90)).astype(np.float32)
    k = np.flatnonzero(np.abs(z) <= 0.95)
    st.update(side=k, depth=(1.0 - z[k] / 0.95) / 2, high=y[k] > 0, right=x[k] > 0,
              number=cube.rng.integers(0, 10, 10), spin=np.zeros(10, int), tick=0.0, rung=0.0, answered=False,
              since=99.0, beats=0, quick=0.0, slow=0.0, top=1e-3, heard=0.0, waves=[], press=np.zeros(10),
              key=0, knock=0.0, meter=0.0, hush=0.0, back_glow=0.0, buzz=0, rung_for=0.0)
    return st


def loudness(f, st):
    """True when the song suddenly opens up, which is the moment the call is answered."""
    wave, dt = f.audio.wave, f.dt
    now = float(f.audio.level) * 0.3 if wave is None or len(wave) < 32 else float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
    if dt <= 0:
        return False
    st["heard"] += dt if now > 0.01 else 0.0
    st["quick"] += (now - st["quick"]) * (1 - float(np.exp(-dt / 0.22)))
    st["slow"] += (now - st["slow"]) * (1 - float(np.exp(-dt / (0.6 if st["heard"] < 2 else 5.0))))
    st["top"] = max(st["slow"], st["top"] * float(np.exp(-dt / 300)), 1e-3)
    return st["heard"] > 6 and st["quick"] > 1.45 * st["slow"] and st["quick"] > 0.8 * st["top"]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    b = dt / s.span
    if f.discontinuity:
        st.update(answered=False, since=99.0, rung=0.0, heard=0.0, quick=0.0, slow=0.0, rung_for=0.0)
        st["waves"].clear()
    opened = loudness(f, st)
    alive = min(1.0, 3 * float(f.energy))
    level, thump, crack = float(h.level), float(ear.thump), float(ear.crack)
    busy = float(np.clip(st["slow"] / st["top"] * 1.6 - 0.5, 0, 1)) * alive
    st["since"] += b
    st["tick"] += b
    if alive > 0.3 and not st["answered"]:
        st["rung"] += b
    # Answered when it opens up, or if it has been ringing at full power for ages
    st["rung_for"] = st["rung_for"] + b if float(s.drive) > 0.8 and not st["answered"] else 0.0
    if not st["answered"] and (opened or s.drop and st["rung"] > 40 or st["rung_for"] > 190):
        st.update(answered=True, since=0.0, beats=0, hush=0.0)
        st["waves"] = [[0.0, 1.0]]
        st["back_glow"] = 1.0
    st["hush"] = st["hush"] + b if st["answered"] and busy < 0.35 else 0.0
    if st["hush"] > 6:  # hung up: a new number starts to come in
        st.update(answered=False, rung=0.0, rung_for=0.0)
        st["number"] = st["rng"].integers(0, 10, 10)
    fast = int(st["tick"] * 4)
    if fast != st["buzz"]:
        st["buzz"] = fast
        st["spin"] = st["rng"].integers(0, 10, 10)
    st["knock"] = 1.0 if ear.beat else st["knock"] * float(np.exp(-b / 0.35))
    st["press"] *= float(np.exp(-b / 0.7))
    st["meter"] += (level - st["meter"]) * (1 - float(np.exp(-b / 0.12)))
    knock = st["knock"]

    code = np.zeros(40, int)      # which blocks are lit in each slot
    glow = np.zeros((40, 3), np.float32)
    behind, haunt = np.zeros(40, int), np.zeros((40, 3), np.float32)

    if not st["answered"]:
        # --- it rings: a digit every eight beats, the last one never settles ---
        n = min(9, int(st["rung"] / 8))
        part = st["rung"] / 8 - n
        code[:10] = 15
        glow[:10] = c["grey"] * 0.17
        code[:n] = DIGITS[st["number"][:n]]
        glow[:n] = c["foam"] * (0.45 + 0.30 * thump * busy + 0.15 * level)
        if n < 9 and part > 0.55 or n == 9:
            code[n] = DIGITS[st["spin"][n]]
            glow[n] = c["white"] * 0.95
        if st["rung"] > 8:
            # Two rings and a gap: the posts rattle, one row and then the other
            ringing = (st["rung"] % 4 < 2.5) * (0.4 + 0.6 * knock) * busy
            rattle = 0b1001 if fast % 2 else 0b0110
            reach = min(10, 3 + n)
            for post, order in ((10, np.arange(10)), (30, np.arange(9, -1, -1))):
                here = post + order[:reach]
                code[here] = rattle
                glow[here] = c["foam"] * (0.62 * ringing)
            # The bass hums in the floor rail, out from the middle
            hum = np.abs(np.arange(10) - 4.5) < 5.2 * float(ear.rumble)
            code[20:30] = np.where(hum, 0b0011, 0)
            glow[20:30] = c["blue"] * (0.75 * busy)
    else:
        beat = st["beats"]
        scene, turn = beat // 32 % 4, beat // 128
        if ear.beat:
            st["beats"] += 1
            if turn != st["beats"] // 128:
                st["number"] = st["rng"].integers(0, 10, 10)
            if scene == 1:
                st["key"] = int((st["key"] + st["rng"].integers(2, 9)) % 10)
                st["press"][st["key"]] = 1.0
                st["number"][st["key"]] = st["rng"].integers(0, 10)
            if beat % 2 == 1:
                st["waves"] = st["waves"][-3:] + [[0.0, 0.85]]
        elif ear.snap and st["waves"] and st["waves"][-1][0] > 0.4:
            st["waves"] = st["waves"][-3:] + [[0.0, 0.6]]
        main, other = (c["coral"], c["foam"]) if turn % 2 == 0 else (c["foam"], c["coral"])
        digits = DIGITS[st["number"]]
        burn = main * (0.62 + 0.38 * knock) + c["white"] * (0.45 * max(0.0, 1 - st["since"] / 2))
        behind[:10], haunt[:10] = digits, main * (0.25 + 0.75 * st["back_glow"])
        if scene == 0:  # the voice talks up both posts from the floor, under the number
            code[:10], glow[:10] = digits, burn
            code[20:30], glow[20:30] = digits[::-1], burn * 0.75
            tall = st["meter"] * 0.75 + 0.35 * knock * busy
            for post, order in ((10, np.arange(9, -1, -1)), (30, np.arange(10))):
                on = np.arange(10) / 10 < tall
                code[post + order] = np.where(on, 15, 0)
                glow[post + order] = other * 0.80
        elif scene == 1:  # keys: a slot is punched on top and its answer lands on the floor and the posts
            press = st["press"]
            for start, order in ((0, np.arange(10)), (20, np.arange(9, -1, -1)), (10, np.arange(10)), (30, np.arange(9, -1, -1))):
                near = start in (0, 20)
                code[start + order] = np.where(press > 0.25, 15, digits)
                glow[start + order] = (main * (0.55 if near else 0.16) + (c["white"] if near else other) * (press[:, None] * 1.1)).astype(np.float32)
        elif scene == 2:  # traced: the number marches round the front, and the other way round the back
            step = int(st["tick"] * 2)
            for lap in (0, 20):
                here = (step + lap + np.arange(10)) % 40
                code[here], glow[here] = digits, burn if lap == 0 else other * (0.55 + 0.45 * knock)
            here = (-step + np.arange(10)) % 40
            behind[:], haunt[:] = 0, 0
            behind[here], haunt[here] = digits, main * 0.8
        else:  # inside the house: it jumps to another edge on every kick, and leaves its blocks behind
            edge = (0, 2, 1, 3, 0, 1, 2, 3)[beat % 8]
            last = (0, 2, 1, 3, 0, 1, 2, 3)[(beat - 1) % 8]
            for e in range(4):
                code[e * 10:e * 10 + 10] = digits
                glow[e * 10:e * 10 + 10] = main * 0.16
            glow[last * 10:last * 10 + 10] = other * (0.25 + 0.55 * knock)
            code[edge * 10:edge * 10 + 10] = 15 if knock > 0.6 else digits
            glow[edge * 10:edge * 10 + 10] = main * 0.85 + c["white"] * (0.45 * knock)
        if st["since"] < 2:  # the answer
            code[10:20] = code[30:40] = 0b1111
            glow[10:20] = glow[30:40] = main * (1 - st["since"] / 2)

    # --- the ring runs down the four side rails and lights the number at the back ---
    st["back_glow"] *= float(np.exp(-b / 1.2))
    side = np.zeros(len(st["side"]), np.float32)
    for wave in st["waves"]:
        before = wave[0]
        wave[0] += b
        for gap in (0.0, 0.28):  # ring-ring
            side += np.clip(1.5 - np.abs(st["depth"] - (wave[0] * 1.1 - gap)) / 0.07, 0, 1) * wave[1]
        if before < 0.9 <= wave[0]:
            st["back_glow"] = 1.0
    st["waves"] = [w for w in st["waves"] if w[0] < 1.3]
    tone = c["white"] * 0.35 + c["coral"] * 0.65 if st["answered"] else c["foam"]
    rgb[st["side"]] += tone * np.minimum(side, 1.2)[:, None]

    for name, blocks, tint in (("front", code, glow), ("back", behind, haunt)):
        table = (BITS[blocks][:, :, None] * tint[:, None, :]).reshape(160, 3).astype(np.float32)
        rgb[st[name]] += table[st[name + "_cell"]] * st[name + "_solid"][:, None]
