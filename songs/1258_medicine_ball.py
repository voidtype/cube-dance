"""A medicine ball before breakfast. One ox-blood leather ball, far heavier than it looks, is heaved across the front
between two pairs of peach arms on the left and right posts. It hangs for a moment at the top of its arc, and
whoever catches it is knocked back with a grunt of light. Along the floor lies a blue gym mat. When the real bass
lands the ball goes overhead and is slammed straight down: it spreads as it hits, the mat bends and sends a wave out
and up the posts, and all the arms are jolted off the ground. Then come two balls crossing, slams from corner to
corner, and a circuit with the ball batted round the frame. The second drop starts with the corner slams.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Get Physical", "artist": "Culture Shock", "bpm": 174.0, "seconds": 295}
SWATCHES = {"blood": "#b80d1e", "rim": "#ff3b2e", "stitch": "#ffe3b8", "peach": "#ff9566", "mat": "#1f5cff"}


def setup(cube):
    at = Place(cube)
    ends = np.abs(at.z) > 0.8
    return {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "at": at, "ends": ends,
            "face": np.where(at.z > 0.8, 1.0, np.where(ends, 0.8, 0.6)).astype(np.float32),
            "sides": ~ends, "floor": ~at.post & (at.y < -0.8), "shoulder": at.corner & (at.y > 0.8),
            "right": at.x > 0, "clock": 0.0, "since": 999.0, "drops": 0, "low": 0.0, "slow": 0.05, "peak": 0.05,
            "heavy": 0.0, "worked": 0.0, "grunt": 0.0, "flex": 0.0, "kick": 0.0}


def bass_weight(f, st):
    """How heavy the low end really is. True when it lands after a lighter stretch."""
    wave, dt = f.audio.wave, f.dt
    now = f.audio.bass * 0.3
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
        n = len(total) // 16
        now = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
    st["low"] += (now - st["low"]) * (1 - np.exp(-dt / (0.05 if now > st["low"] else 0.5)))
    st["peak"] = max(st["low"], st["peak"] * np.exp(-dt / 200))
    lands = st["low"] > max(0.15, 0.4 * st["peak"]) and st["low"] > 2.5 * st["slow"]
    st["slow"] += (st["low"] - st["slow"]) * (1 - np.exp(-dt / 5))
    full = st["low"] > max(0.12, 0.3 * st["peak"])
    st["heavy"] += (full - st["heavy"]) * (1 - np.exp(-dt / (0.15 if full else 0.9)))
    return lands


def heave(beats, every):
    """Where a thrown ball is: x, y, who last caught it (-1 or 1) and beats since."""
    turn = np.floor(beats / every)
    q = beats / every - turn
    side = -1.0 if int(turn) % 2 == 0 else 1.0
    fly = np.clip((q - 0.3) / 0.7, 0, 1)
    fly = fly + 0.10 * np.sin(2 * np.pi * fly)  # quick off the hands, and it hangs at the top
    return side * (1 - 2 * fly), 4 * fly * (1 - fly), side, q * every


def slam(beats):
    """Overhead and down, landing on every other beat: height, width, thickness, beats since it hit."""
    q = beats % 2.0
    if q < 0.35:
        return -1.0, 1.32 - 0.5 * q, 0.42 + 0.3 * q, q
    if q < 1.25:
        e = (q - 0.35) / 0.9
        return -1 + 2 * (e * e * (3 - 2 * e)), 1.06, 0.52, q
    if q < 1.6:
        return 1.0 + 0.05 * np.sin(40 * q), 0.95, 0.60, q
    return 1 - 2 * ((q - 1.6) / 0.4) ** 2, 1.12, 0.62, q


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, dt / s.span
    if f.discontinuity:
        st.update(since=999.0, drops=0, low=0.0, slow=0.05, heavy=0.0, worked=0.0)
    lands = bass_weight(f, st)
    alive = min(1.0, 4 * f.energy)
    st["since"] = min(999.0, st["since"] + step)
    st["clock"] += step
    if ear.beat:
        st["clock"] += 0.35 * (round(st["clock"]) - st["clock"])
    if lands and st["since"] > 24:
        st["since"], st["clock"] = 0.0, 0.0
        if st["worked"] > 32 or not st["drops"]:  # one boom on its own is a slam, not a new round
            st["drops"] += 1
            st["worked"] = 0.0
    for name, hit, last in (("grunt", h.note, 0.5), ("flex", ear.snap, 0.45), ("kick", ear.kick, 0.5)):
        st[name] = 1.0 if hit else st[name] * np.exp(-step / last)
    heavy, kick = st["heavy"], st["kick"]
    st["worked"] += step * (heavy > 0.45)
    beats, face, x, y = st["clock"], st["face"], g.x, g.y
    loud = heavy > 0.45
    act = -1
    if loud:
        part = int(st["since"] // 32) % 4 if st["since"] < 900 else int(beats // 32) % 4
        act = ((0, 1, 2, 3), (2, 3, 0, 1))[(st["drops"] + 1) % 2][part]
    power = (0.46 + 0.16 * s.drive + 0.55 * heavy) * alive

    # Each ball is x, y, width, thickness. ``hits`` are the knocks it gives: x, y, beats ago, strength
    balls, hits = [], []
    held = [0.0, 0.0]   # how firmly the left and right arms have a ball
    knock = [0.0, 0.0]  # and how far they've been knocked back
    reach = [0.0, 0.0]  # the height of their hands
    if act in (0, 2):
        by, w, tall, ago = slam(beats)
        bx = 0.0 if act == 0 else (-0.62 if int(beats // 2) % 2 == 0 else 0.62)
        if act == 2:
            w *= 0.72
            if ago > 0.35:  # carried across to the other corner on its way up
                bx *= 1 - 2 * np.clip((ago - 0.35) / 0.9, 0, 1)
        balls.append((bx, by, w, tall))
        hits.append((bx, -1.0, ago, 1.0))
        up = 0.75 * np.exp(-ago / 0.35) * np.sin(min(np.pi, ago * 5))  # jolted off the ground
        reach = [by * 0.62 + up] * 2
        held, knock = [1.0, 1.0], [np.exp(-ago / 0.4)] * 2
    elif act == 3:  # the circuit: a side a beat, two balls opposite each other
        for off in (0.0, 2.0):
            leg = (beats + off) % 4
            k, e = int(leg), leg % 1.0
            e = e * e * (3 - 2 * e)
            a, b = ((-1, -1), (-1, 1), (1, 1), (1, -1))[k], ((-1, 1), (1, 1), (1, -1), (-1, -1))[k]
            balls.append((a[0] + (b[0] - a[0]) * e, a[1] + (b[1] - a[1]) * e, 0.52, 0.52))
            hits.append((a[0], a[1], leg % 1.0, 0.55))
            j = int(a[0] > 0)
            reach[j], held[j], knock[j] = balls[-1][1] * 0.8, 0.8, np.exp(-(leg % 1.0) / 0.3)
    else:
        every = 2.0 if act == 1 else 4.0
        for flip in (1, -1)[:2 if act == 1 else 1]:
            bx, lift, side, ago = heave(beats, every)
            side *= flip
            by = -0.05 + (1.0 if flip > 0 else -1.0) * lift
            big = 0.60 + 0.06 * kick
            balls.append((bx * flip, by, big, big))
            hits.append((side, -0.1, ago, 0.45 if act < 0 else 0.6))
            j = int(side > 0)
            back = np.exp(-ago / 0.6)
            held[j] = max(held[j], np.clip((0.3 * every + 0.5 - ago) * 3, 0, 1))
            knock[j] = max(knock[j], back)
            reach[j] = -0.05 - 0.28 * back * np.cos(5 * ago)

    # --- the mat, and the wave each landing sends through it ---
    mat = st["floor"] * (0.05 + (0.22 + 0.55 * kick) * heavy + 0.10 * kick * s.drive)
    for hx, hy, ago, strong in hits:
        if ago < 1.9:
            far = np.hypot(x - hx, y - hy)
            wave = np.clip(1 - np.abs(far - 0.25 - 1.7 * ago) / 0.24, 0, 1)
            mat = mat + wave * st["ends"] * strong * np.exp(-ago / 0.8) * (1.4 if loud else 0.7)
    rgb += c["mat"] * (mat * face * power)[:, None]

    # --- arms: two hands on each post, above and below the ball, and a shoulder thrown back along the sides ---
    arms = np.zeros(g.n, np.float32)
    for j, mine in enumerate((~st["right"], st["right"])):
        grip = 0.32 + 0.34 * held[j]
        gap = np.abs(np.abs(y - reach[j]) - grip)
        hand = np.clip((0.13 + 0.05 * st["flex"] - gap) * 18, 0, 1) * g.post
        forearm = np.clip((grip - np.abs(y - reach[j])) * 18, 0, 1) * g.post
        arms += mine * forearm * heavy * (0.22 + 0.35 * knock[j] + 0.25 * kick)
        arms += mine * hand * (0.55 + 0.45 * held[j] + 0.6 * knock[j])
        recoil = np.clip((knock[j] * 1.1 - np.abs(np.abs(g.z) - 1) * 0.9) * 6, 0, 1)
        arms += mine * st["sides"] * ~g.post * recoil * knock[j] * 0.8
    arms += st["shoulder"] * st["flex"] * (0.25 + 0.5 * heavy)
    rgb += c["peach"] * (arms * face * power)[:, None]

    # --- the ball, last, heavy and on top of everything ---
    turn = 0.8 * beats
    for bx, by, w, tall in balls:
        u, v = (x - bx) / w, (y - by) / tall
        r = np.sqrt(u * u + v * v)
        inside = np.clip((1 - r) * 14, 0, 1) * np.where(st["ends"], 1.0, 0.7)
        rim = np.clip(1 - np.abs(r - 0.86) / 0.14, 0, 1)
        seam = np.abs(u * np.cos(turn) + v * np.sin(turn)) < 0.075
        rgb *= (1 - inside)[:, None]
        shade = c["blood"] * (0.75 + 0.25 * heavy + 0.35 * st["grunt"]) + c["rim"] * (0.30 * heavy + rim * (0.35 + 0.65 * st["grunt"]))[:, None]
        shade = np.where(seam[:, None], c["stitch"] * 0.95, shade)
        rgb += shade * (inside * face * min(1.0, power + 0.15) * alive)[:, None]
    # The first slam of a drop kicks up chalk where it lands
    if st["since"] < 1.5 and st["drops"]:
        dust = np.clip(1 - np.abs(np.hypot(x, y + 1) - 0.3 - 1.6 * st["since"]) / 0.35, 0, 1) * st["ends"]
        rgb += c["stitch"] * (dust * (1.5 - st["since"]) / 1.5)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
