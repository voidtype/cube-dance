"""An organic chemist drawing in chalk on black glass. In the build there is only an open zigzag chain on the front,
one bond a beat, zig on the outside of the truss and zag on the inside, with fat red oxygens and blue nitrogens on its
corners. Every eight bars the chalk lifts off the glass and it's black for a beat. When the kick lands the chain bites
its tail: a ring of six thick bonds slams shut on the front, and a yellow circle spins in it. When the bass comes back
for good a second ring locks on behind the first, and the two turn, flip like a chair and trade atoms."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "organi", "artist": "", "bpm": 120.0, "seconds": 392}
SWATCHES = {"chalk": "#fff4e0", "oxygen": "#ff1c0a", "nitrogen": "#1440ff", "sulphur": "#ffbe00"}
ZIGS = 8  # bonds in one lap of the open chain
ONE = (0, 1, 2, 1)  # what one ring does, eight bars each
TWO = (3, 4, 2, 5, 1, 6)  # and what two do


def setup(cube):
    g = Place(cube)
    x, y = g.x, g.y
    lap = np.where(np.abs(x) > np.abs(y), np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2),
                   np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2)).astype(np.float32) / 4
    outer = np.maximum(np.abs(x), np.abs(y)) > 0.885
    faces = [{"at": k, "lap": lap[k], "outer": outer[k], "y": y[k]}
             for k in (np.flatnonzero(g.z > 0.72), np.flatnonzero(g.z < -0.72))]
    side = np.flatnonzero(np.abs(g.z) <= 0.72)
    return {"hero": Hero("stab"), "score": Score(fade=False), "faces": faces, "side": side, "deep": (1 - g.z[side]) / 2,
            "count": 0, "head": 0.0, "goal": 0.0, "wheel": 0.0, "wheelto": 0.0, "spin": 0.0, "swell": 0.0, "clap": 0.0,
            "pop": 0.0, "kind": 0, "shut": 0.0, "since": 999.0, "lands": 0, "began": 0, "ringing": False,
            "quick": 0.0, "loud": 0.0, "most": 1e-3, "low": 0.0, "heard": 0.0, "tops": np.zeros(32), "slot": 0,
            "hi": 0.0, "his": 0.0, "himost": 1e-3, "phrase": -1.0}


def weigh(f, st, beats):
    """True as the kick lands: a hit well above everything in the last sixteen beats. Also notices the chalk being
    lifted, when the treble stops for a moment at the end of a phrase."""
    wave, dt = f.audio.wave, f.dt
    st["since"] = min(999.0, st["since"] + beats)
    if wave is None or len(wave) < 64 or dt <= 0:
        return st["score"].drop
    mono = np.asarray(wave).mean(axis=1)
    now = float(np.sqrt(np.square(mono).mean()))
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 192)) / len(mono)
    hi = float(np.sqrt(np.square(spec[22:]).sum()))
    st["quick"] += (now - st["quick"]) * (1 - np.exp(-dt / 0.05))
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / 0.8))
    st["most"] = max(st["loud"], st["most"] * np.exp(-dt / 200), 1e-3)
    st["low"] = st["low"] + beats if st["loud"] < 0.68 * st["most"] else 0.0
    st["heard"] += beats
    slot = int(st["heard"]) % 32
    if slot != st["slot"]:
        st["slot"], st["tops"][slot] = slot, 0.0
    old = np.delete(st["tops"], [slot, (slot - 1) % 32]).max()
    land = st["quick"] > 1.13 * old and st["quick"] > 0.02 and st["heard"] > 24 and st["since"] > 24
    st["tops"][slot] = max(st["tops"][slot], st["quick"])
    st["hi"] += (hi - st["hi"]) * (1 - np.exp(-dt / 0.08))
    st["his"] += (hi - st["his"]) * (1 - np.exp(-dt / 3))
    st["himost"] = max(st["his"], st["himost"] * np.exp(-dt / 200))
    if st["phrase"] >= 0:
        st["phrase"] += beats
    if land or (st["hi"] < 0.5 * st["his"] and st["his"] > 0.45 * st["himost"] and st["heard"] > 16
                and not 0 <= st["phrase"] < 14):
        st["phrase"] = 0.0
    return land


def bonds(face, turn, wide, count=6):
    """Bond number, how far along it (0 to 1), which lights are on it, and which are its atoms."""
    w = (face["lap"] - turn) % 1.0 * count
    n = np.minimum(w.astype(int), count - 1)
    m = w - n
    return n, m, np.abs(m - 0.5) < wide


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(0.25, f.dt / s.span)
    if f.discontinuity:
        st.update(head=0.0, goal=0.0, swell=0.0, clap=0.0, pop=0.0, count=0, quick=0.0, loud=0.0, low=0.0, heard=0.0,
                  since=999.0, lands=0, began=0, ringing=False, phrase=-1.0, shut=0.0)
        st["tops"][:] = 0
    if weigh(f, st, beats):
        st.update(since=0.0, low=0.0, ringing=True, shut=0.0, swell=1.0)
        st["lands"] += 1
        st["began"] = st["count"]
    if st["low"] > 3:
        st["ringing"] = False
    alive = min(1.0, 3 * f.energy)
    if ear.beat:
        st["count"] += 1
        st["goal"] += 1.0
        st["wheelto"] += 0.5
    if ear.kick:
        st["swell"] = 1.0
    if ear.snap:
        st["clap"] = 1.0
    if h.note and st["pop"] < 0.3:
        st["pop"], st["kind"] = 1.0, st["kind"] + 1
    st["swell"] *= np.exp(-beats / 0.40)
    st["clap"] *= np.exp(-beats / 0.35)
    st["pop"] *= np.exp(-beats / 0.8)
    st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-beats * 9))
    st["wheel"] += (st["wheelto"] - st["wheel"]) * (1 - np.exp(-beats * 9))
    st["spin"] += beats * 0.125
    st["shut"] = min(1.0, st["shut"] + beats / 0.35)
    front, back = st["faces"]

    if not st["ringing"]:
        # --- the open chain, and a shorter one on the other side of the frame
        long = 3.2 + min(1.2, st["count"] / 40)
        out = np.zeros((len(front["at"]), 3), np.float32)
        n, m, body = bonds(front, 0.0, 0.40, ZIGS)
        zig = np.where((n % 2 == 0) == front["outer"], 1.0, 0.30)  # the other side keeps a smudge of it
        behind = (st["head"] - (n + m)) % ZIGS
        for start, much in ((0.0, 1.0), (ZIGS / 2, 0.8)):
            b = (behind - start) % ZIGS
            on = (b < (long if start == 0 else long - 0.4)) & body
            out += np.multiply.outer(on * zig * (much * (1 - 0.13 * b)), c["chalk"])
        out *= 0.50 + 0.18 * st["swell"]
        # an atom on every other corner of it, oxygen then nitrogen, fat enough to read
        w = (front["lap"] * ZIGS) % ZIGS
        v = np.round(w).astype(int) % ZIGS
        near = np.abs((w - v + ZIGS / 2) % ZIGS - ZIGS / 2) < 0.27 + 0.10 * st["swell"]
        old = (st["head"] - v) % ZIGS
        atom = near & (v % 2 == 0) & (old % (ZIGS / 2) < long)
        red = (v // 2 + int(st["head"]) // ZIGS) % 2 == 0
        out[atom] = 0
        out += np.multiply.outer(atom * red, c["oxygen"] * (0.62 + 0.38 * st["pop"]))
        out += np.multiply.outer(atom * ~red, c["nitrogen"] * (0.72 + 0.38 * st["pop"]))
        rgb[front["at"]] += out * alive
        # the chalk comes off the glass for the last beat of a phrase
        if st["phrase"] >= 0 and st["phrase"] % 16 > 15:
            rgb *= 0.03
        return

    # --- the ring
    two = st["lands"] > 1
    acts = TWO if two else ONE
    act = acts[(st["count"] - st["began"]) // 32 % len(acts)]
    beat = st["count"] - st["began"]
    shut = 1 - (1 - st["shut"]) ** 2
    for which, face in enumerate((front, back)):
        if which and not two and act != 2:
            continue
        turn = st["wheel"] / 6 * (1 if which == 0 else -1) if act in (1, 4) else 0.0
        n, m, body = bonds(face, turn, 0.29 + 0.05 * st["swell"])
        double = (n + beat) % 2 == 0
        level = body * np.where(double, 1.0, np.where(face["outer"], 0.6, 0.25))
        tone = np.empty((len(n), 3), np.float32)
        tone[:] = c["chalk"]
        if act == 2:  # it flips like a chair: the top half on the front, the bottom half on the back, and over
            up = (face["y"] > 0) == ((beat // 2 + which) % 2 == 0)
            level = body * np.where(up, 1.0, 0.24)
            tone[:] = c["chalk"] if which == 0 else c["sulphur"]
        elif act == 5:  # bonds go off round the ring, two at a time
            level = body * np.where((n - beat) % 3 == 0, 1.0, 0.22)
        elif act == 6:  # one ring is all oxygen, the other all nitrogen, and they swap every bar
            tone[:] = c["oxygen"] if (beat // 4 + which) % 2 == 0 else c["nitrogen"]
        ends = np.minimum(m, 1 - m)
        v = np.round(n + m).astype(int) % 6
        atom = (ends < 0.105 + 0.03 * st["swell"]) & ((v + which) % 2 == 0)
        red = ((v + which) // 2 + beat // 8) % 2 == 0
        # the yellow circle: a third of the lap, solid and wide, running round
        run = (face["lap"] - st["spin"] * (1 if which == 0 else -1)) % 1.0
        arc = (run < 0.36) & (which == 0 or act == 3)
        if act == 6 or act == 2:
            arc[:] = False
        if act == 4:  # atoms trade places through the frame, so no circle, only bonds and big atoms
            arc[:] = False
            atom = (ends < 0.17) & ((v + which + beat // 4) % 2 == 0)
        light = tone * (level * (0.66 + 0.34 * st["swell"]) * (1.0 if which == 0 else 0.6))[:, None]
        light[arc] = c["sulphur"] * (0.75 + 0.25 * st["swell"])
        light[atom & red] = c["oxygen"] * (0.85 + 0.25 * st["clap"])
        light[atom & ~red] = c["nitrogen"] * (0.9 + 0.3 * st["clap"])
        # it slams shut from the bottom up, both ends meeting at the top
        apart = np.abs((face["lap"] - 0.375 + 0.5) % 1.0 - 0.5) * 2
        light *= (apart >= 1 - shut)[:, None]
        if st["since"] < 2 and which == 0:
            light[apart < 0.16] = c["oxygen"] * (1.2 * np.exp(-st["since"] / 0.8) * (shut > 0.95))
        rgb[face["at"]] += light * alive
    if act in (4, 5):  # and the bridges between the two rings carry one bond through
        go = (beat % 4 + (f.audio.beat if f.audio.bpm else 0.5)) / 4
        rgb[st["side"]] += np.multiply.outer(np.abs(st["deep"] - (go if beat // 4 % 2 == 0 else 1 - go)) < 0.13, c["chalk"] * (0.8 * alive))
    if st["phrase"] >= 0 and st["phrase"] % 16 > 15 and st["since"] > 8:
        rgb *= 0.25
