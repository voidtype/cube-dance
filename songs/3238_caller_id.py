"""Unknown number, two in the morning. Ten blank slots sit along the top front edge and nothing else is on. One more
digit at a time tumbles, then holds: a little block pattern in seafoam. The posts give a short rattle as it rings, and
every eighth bar the line goes dead for a beat. Nine are in and the last just spins. The bass answers: the number burns
solid coral on every edge of the front and the back at once. It's coming from inside the house. From then on it never
stands still: it marches round the frame, keys are punched on the kick, the voice climbs the posts under it, and it
jumps from edge to edge. When the bass drops out the line is cut, and when it's back the number burns again.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Caller ID", "artist": "Mat Zo", "bpm": 150, "seconds": 242}
SWATCHES = {"foam": "#38ffb0", "coral": "#ff4a2e", "grey": "#8c98a8", "white": "#fff2ea", "blue": "#2a50ff"}
# Four blocks to a digit, two over two, so each one is a shape of its own
DIGITS = np.array([0b1111, 0b1010, 0b0111, 0b1011, 0b1101, 0b1110, 0b0110, 0b1001, 0b0101, 0b0011])
# The same digits once it's answered: thick, each one two solid halves of its slot
BARS = np.array([(1, 1), (0, 1), (1, 1), (1, 0), (1, 1), (0, 1), (1, 0), (1, 1), (0, 1), (1, 0)], np.float32)
BITS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.float32)


class Bass:
    """Hears the call being answered: a low end far above any so far, or back after a gap."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.peak, self.gap, self.ready, self.since = 0.03, 0.0, 0.0, 99.0

    def hear(self, f, beats, waiting):
        wave, self.since = f.audio.wave, self.since + beats
        if wave is None or len(wave) < 64 or f.dt <= 0:
            return False
        total = np.cumsum(np.asarray(wave, np.float32).mean(axis=1))
        low = float(((total[12:] - total[:-12]) / 12).std())
        self.ready = 0.6 if self.gap > 2.5 else self.ready - beats
        first = low > 1.7 * self.peak
        again = low > 0.7 * self.peak and self.ready > 0
        self.gap = self.gap + beats if low < 0.45 * self.peak else 0.0
        self.peak = max(low, self.peak * float(np.exp(-f.dt / 300)))
        hit = low > 0.05 and self.since > 16 and (first if waiting else again)
        if hit:
            self.since = self.ready = 0.0
        return hit


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    st = {"hero": Hero("voice", 280, 1600), "score": Score(fade=False), "bass": Bass(), "rng": cube.rng}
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
        st[name + "_half"] = (way * 10 + at.astype(int)) * 2 + half
        st[name + "_solid"] = ((at % 1 > 0.10) & (at % 1 < 0.90)).astype(np.float32)
    k = np.flatnonzero(np.abs(z) <= 0.95)
    st.update(side=k, depth=(1.0 - z[k] / 0.95) / 2, high=y[k] > 0, right=x[k] > 0,
              number=cube.rng.integers(0, 10, 10), spin=np.zeros(10, int), tick=0.0, rung=0.0, answered=False,
              since=99.0, beats=0, quick=0.0, slow=0.0, low=0.0, deep=0.0, top=1e-3, waves=[], press=np.zeros(10), calls=0, ago=0.0,
              key=0, knock=0.0, meter=0.0, buzz=0, rung_for=0.0)
    return st


def listen(f, st):
    """How much of the sound is deep, 0 to 1. The ringing has next to no low end; the call is full of it."""
    wave, dt = f.audio.wave, f.dt
    if dt <= 0:
        return st["deep"]
    if wave is None or len(wave) < 32:
        now, low = float(f.audio.level) * 0.3, float(f.audio.bass) * 0.3
    else:
        mono = np.asarray(wave, np.float64).mean(axis=1)
        n = max(2, len(mono) // 16)
        total = np.cumsum(mono)
        now = float(np.sqrt(np.square(mono).mean()))
        low = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    ease = 1 - float(np.exp(-dt / 0.2))
    st["quick"] += (now - st["quick"]) * ease
    st["low"] += (low - st["low"]) * ease
    st["slow"] += (now - st["slow"]) * (1 - float(np.exp(-dt / 2.0)))
    st["top"] = max(st["slow"], st["top"] * float(np.exp(-dt / 300)), 1e-3)
    st["deep"] = st["low"] / max(st["quick"], 1e-3)
    return st["deep"]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    b = dt / s.span
    if f.discontinuity:
        st.update(answered=False, calls=0, since=99.0, rung=0.0, quick=0.0, slow=0.0, low=0.0, deep=0.0, rung_for=0.0)
        st["waves"].clear()
        st["bass"].clear()
    deep = listen(f, st)
    alive = min(1.0, 3 * float(f.energy))
    level, thump, crack = float(h.level), float(ear.thump), float(ear.crack)
    busy = float(np.clip(st["slow"] / st["top"] * 1.6 - 0.5, 0, 1)) * alive
    st["since"] += b
    st["tick"] += b
    if alive > 0.3 and not st["answered"]:
        st["rung"] += b
    # Answered on the first heavy bass note, or a little later if that was missed, or if it has been ringing for ages
    st["rung_for"] = st["rung_for"] + b if float(s.drive) > 0.8 and not st["answered"] else 0.0
    call = st["bass"].hear(f, b, not st["answered"] and not st["calls"]) and st["rung"] > 14
    late = not st["answered"] and (deep > 0.72 and st["rung"] > 14 and st["quick"] > 0.4 * st["top"] or st["rung_for"] > 190)
    if call or late:
        st["beats"] = 32 * round(st["beats"] / 32) if st["answered"] else 0
        st.update(answered=True, since=0.0, calls=st["calls"] + 1)
        st["waves"] = [[0.0, 1.0]]
    gone = st["bass"].gap if st["answered"] else 0.0  # beats without any bass: the line is cut
    if gone > 28:  # hung up: a new number starts to come in
        st.update(answered=False, rung=0.0, rung_for=0.0)
        st["number"] = st["rng"].integers(0, 10, 10)
    fast = int(st["tick"] * 4)
    if fast != st["buzz"]:
        st["buzz"] = fast
        st["spin"] = st["rng"].integers(0, 10, 10)
    st["ago"] = 0.0 if ear.beat else st["ago"] + b
    st["knock"] = 1.0 if ear.beat else st["knock"] * float(np.exp(-b / 0.35))
    st["press"] *= float(np.exp(-b / 0.7))
    st["meter"] += (level - st["meter"]) * (1 - float(np.exp(-b / 0.12)))
    knock = st["knock"]

    code = np.zeros(40, int)      # which blocks are lit in each slot
    glow = np.zeros((40, 3), np.float32)
    behind, haunt = np.zeros(40, int), np.zeros((40, 3), np.float32)
    dead = False

    if not st["answered"]:
        # --- it rings: a digit every twelve beats, the last one never settles ---
        n = min(9, int(st["rung"] / 12))
        part = st["rung"] / 12 - n
        code[:10] = 15
        glow[:10] = c["grey"] * 0.17
        code[:n] = DIGITS[st["number"][:n]]
        glow[:n] = c["foam"] * (0.45 + 0.30 * thump * busy + 0.15 * level)
        if n < 9 and part > 0.55 or n == 9:
            code[n] = DIGITS[st["spin"][n]]
            glow[n] = c["white"] * 0.95
        if st["rung"] > 8 and st["rung"] % 8 < 2.4:  # ring-ring: a short rattle at the top of the posts, then dark again
            ringing = float(st["rung"] % 0.8 < 0.5) * busy
            reach = 2 + n // 2
            rattle = np.where((np.arange(reach) + fast) % 2, 15, 0b1001)
            for post, order in ((10, np.arange(10)), (30, np.arange(9, -1, -1))):
                code[post + order[:reach]] = rattle
                glow[post + order[:reach]] = c["foam"] * (0.62 * ringing)
            if not st["waves"]:
                st["waves"] = [[0.0, 0.7]]
        dead = 30 <= st["rung"] % 32 < 31.4  # the line goes dead for a beat
    else:
        if ear.beat:
            st["beats"] += 1
            if st["beats"] % 128 == 0:
                st["number"] = st["rng"].integers(0, 10, 10)
        beat = st["beats"]
        scene, turn = beat // 32 % 4, beat // 128
        if ear.beat:
            if scene == 1:
                st["key"] = int((st["key"] + st["rng"].integers(2, 9)) % 10)
                st["press"][st["key"]] = 1.0
                st["number"][st["key"]] = st["rng"].integers(0, 10)
            if beat % 2 == 1:
                st["waves"] = st["waves"][-3:] + [[0.0, 0.85]]
        elif ear.snap and st["waves"] and st["waves"][-1][0] > 0.4:
            st["waves"] = st["waves"][-3:] + [[0.0, 0.6]]
        main, other = (c["coral"], c["blue"]) if turn % 2 == 0 else (c["white"] * 0.8, c["coral"])
        digits = st["number"]
        burn = main * (0.66 + 0.34 * knock)
        code[:], behind[:] = -1, -1
        step = 2 * beat + (st["ago"] > 0.5)  # it moves on every half beat, and never stops
        every = np.arange(40)
        if gone > 3:  # cut off: what's left of the number, going out one digit at a time while the last one spins
            left = max(1, 10 - int((gone - 3) / 2.5))
            code[:left] = digits[:left]
            glow[:left] = c["coral"] * 0.45
            code[left - 1] = st["spin"][0]
            glow[left - 1] = c["white"] * 0.8
        elif st["since"] < 8:  # the answer: solid on all four edges, at the front and at the back at once
            code[:] = behind[:] = digits[every % 10]
            hot = max(0.0, 1 - st["since"] / 0.8)
            glow[:] = c["coral"] * (0.80 + 0.25 * knock) + c["white"] * (0.45 * hot)
            haunt[:] = c["coral"] * (0.70 + 0.20 * knock) + c["white"] * (0.25 * hot)
        elif scene == 0:  # it marches: two numbers go round the front, and two the other way round the back
            for lap in (0, 20):
                here = (step + lap + np.arange(10)) % 40
                code[here], glow[here] = digits, burn
                here = (lap - step + np.arange(10)) % 40
                behind[here], haunt[here] = digits[::-1], main * 0.75
            rest = code < 0
            code[rest], glow[rest] = 0, other * 0.20 * (1 + knock)
        elif scene == 1:  # keys: a slot is punched and all four edges of the front answer, over a number still on the move
            press = np.concatenate([st["press"], st["press"], st["press"][::-1], st["press"][::-1]])
            code[:] = digits[(every + step) % 10]
            glow[:] = main * 0.42
            glow[20:30] *= 1.4
            hit = press > 0.2
            code[hit] = 0
            glow[hit] = c["white"] * press[hit, None] + other * (1 - press[hit, None])
            behind[:20], haunt[:20] = digits[(np.arange(20) - step) % 10], other * 0.6
        elif scene == 2:  # the voice climbs both posts from the floor, and the number runs along above and below it
            code[:10], glow[:10] = digits[(np.arange(10) + step) % 10], burn
            code[20:30], glow[20:30] = digits[(np.arange(10) + step) % 10], burn * 0.85
            tall = 0.15 + st["meter"] * 0.6 + 0.35 * knock * busy
            for post, order in ((10, np.arange(9, -1, -1)), (30, np.arange(10))):
                on = np.arange(10) / 10 < tall
                code[post + order] = np.where(on, 0, -1)
                glow[post + order] = other * 0.95
            here = (every + 10 - step) % 40
            behind[here[:20]], haunt[here[:20]] = digits[np.arange(20) % 10], main * 0.7
        else:  # inside the house: it jumps to another edge on every kick, and leaves its blocks behind
            edge, last, old = ((0, 2, 1, 3, 0, 1, 2, 3)[(beat - j) % 8] for j in range(3))
            for e, tint in ((old, main * 0.22), (last, other * (0.35 + 0.5 * knock)), (edge, burn + c["white"] * (0.35 * knock))):
                code[e * 10:e * 10 + 10] = digits if knock < 0.6 or e != edge else 0
                glow[e * 10:e * 10 + 10] = tint
            for e, tint in (((last + 2) % 4, main * 0.75), ((edge + 2) % 4, other * 0.8)):
                behind[e * 10:e * 10 + 10], haunt[e * 10:e * 10 + 10] = digits, tint

    # --- the ring runs down the four side rails ---
    side = np.zeros(len(st["side"]), np.float32)
    for wave in st["waves"]:
        wave[0] += b
        for gap in (0.0, 0.28):  # ring-ring
            side += np.clip(1.5 - np.abs(st["depth"] - (wave[0] * 1.1 - gap)) / 0.07, 0, 1) * wave[1]
    st["waves"] = [w for w in st["waves"] if w[0] < 1.3]
    if dead or gone > 3:
        side *= 0
    tone = c["white"] * 0.35 + c["coral"] * 0.65 if st["answered"] else c["foam"]
    rgb[st["side"]] += tone * np.minimum(side, 1.2)[:, None]

    for name, blocks, tint in (("front", code, glow), ("back", behind, haunt)):
        if st["answered"]:  # thick, right across the frame and with no gaps. -1 is dark and 0 a whole slot
            table = (BARS[blocks] * (blocks >= 0)[:, None])[:, :, None] * tint[:, None, :]
            rgb[st[name]] += table.reshape(80, 3).astype(np.float32)[st[name + "_half"]]
        elif not dead:
            table = (BITS[blocks][:, :, None] * tint[:, None, :]).reshape(160, 3).astype(np.float32)
            rgb[st[name]] += table[st[name + "_cell"]] * st[name + "_solid"][:, None]
