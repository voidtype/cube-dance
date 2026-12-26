"""A gothic nave that learns to can-can. Pale stone ribs stand on the four posts, and a gold cross
holds very still: a bar across the posts and a heart in the middle of the roof edge.

Four buttresses lean from the roof edge like legs, lit only where they cut the frame, so standing
still they're four feet in a row on the floor. On the first handclap one lifts its foot and puts it
straight back; later two, then three. When the bass arrives the whole line hitches up its skirts and
kicks, left, right, left: a ladder of rose, cobalt, gold and violet feet sweeps along the floor and up
the post, over a frilled petticoat that flounces to the choir, and the cross shrugs its arms on every
clap. The line then kicks one after another, does the splits, and turns cartwheels.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Justice - † - 03 - D.A.N.C.E.", "artist": "", "bpm": 113, "seconds": 242}
SWATCHES = {"stone": "#b9b4e0", "rose": "#ff1f6b", "cobalt": "#1540ff", "gold": "#ffae12", "violet": "#a01cff",
            "white": "#fff2dc"}
HIPS = (-0.60, -0.20, 0.20, 0.60)


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    flat = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    outer = (np.abs(x) > 0.87) & (np.abs(z) > 0.87)
    ribs = (flat == 1) & outer
    courses = ((y + 1) * 5.0) % 1.0 > 0.16  # the joints between the stones
    hem = np.flatnonzero((flat == 0) & (y > 0) & (z > 0))
    front = np.where(z > 0, 1.0, 0.45).astype(np.float32)
    return {
        "hero": Hero("voice", 300, 1400), "score": Score(fade=False), "x": x, "y": y, "front": front, "stage": np.clip((z + 0.1) / 0.8, 0, 1),
        "ribs": (ribs * courses * (z > 0)).astype(np.float32), "post": flat == 1,
        "hem": hem, "hem_x": x[hem], "hem_y": ((y[hem] - 0.72) / 0.28).astype(np.float32),
        "heart": ((flat == 0) & (y > 0) & (np.abs(x) < 0.13)).astype(np.float32) * front,
        "caps": at.corner & (y > 0) & (z > 0),
        "film": np.zeros((cube.n, 3), np.float32), "party": 0.0, "low": 0.0, "quiet": 0.0, "began": 0,
        "phase": 9.0, "count": 0, "claps": 0, "shrug": 0.0, "flounce": 0.0, "frill": 0.0, "wheel": 0.0,
        "hitch": 0.0, "lifted": 9.0,
    }


def bottom_share(audio, was):
    """How much of the sound is bass, whatever the volume: about 0.3 with only the choir, 0.8 dancing."""
    wave = audio.wave
    if wave is None or len(wave) < 64:
        return was
    mono = np.asarray(wave).mean(axis=1)
    power = np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)))))
    if power.sum() < 1e-6:
        return 0.0
    cut = max(2, int(round(300 / 4410 * len(mono))))
    return float(np.sqrt(power[:cut].sum() / power.sum()))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, front = s.ear, st["x"], st["y"], st["front"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["film"][:] = 0
        st["quiet"], st["phase"] = 0.0, 9.0
    alive = min(1.0, 4 * f.energy)

    # --- is it a dance yet?
    st["low"] += (bottom_share(f.audio, st["low"]) - st["low"]) * (1 - np.exp(-beats / 0.8))
    goal = float(np.clip((st["low"] - 0.52) / 0.16, 0, 1)) * alive
    was = st["party"]
    st["party"] += (goal - was) * (1 - np.exp(-beats / (0.35 if goal > was else 1.5)))
    party = st["party"]
    if was < 0.6 <= party and st["quiet"] > 8:  # hitch up those skirts
        st["hitch"], st["began"], st["quiet"] = 1.0, ear.beats, 0.0
    st["quiet"] = st["quiet"] + beats if party < 0.5 else 0.0
    st["hitch"] *= np.exp(-beats / 4.0)
    scene = (ear.beats - st["began"]) // 32 % 4 if party > 0.5 else 0

    # --- what's heard
    st["phase"] += beats
    if ear.beat:
        st["phase"], st["count"] = 0.0, st["count"] + 1
    if ear.snap:
        st["claps"] += 1
        st["shrug"] = 1.0
        if party < 0.5 and st["lifted"] > 1.5:
            st["lifted"] = 0.0
    if h.note:
        st["flounce"] = 1.0
    st["shrug"] *= np.exp(-beats / 0.35)
    st["flounce"] *= np.exp(-beats / 0.6)
    st["lifted"] += beats
    st["frill"] += beats * (0.15 + 0.5 * party)
    st["wheel"] += beats * np.pi / 4 * (party > 0.5)

    # --- the stones, and the cross that tries to keep a straight face
    rgb += c["stone"] * (st["ribs"] * (0.30 - 0.20 * party + 0.12 * ear.thump * party) * alive)[:, None]
    arms = 0.28 + 0.24 * st["shrug"] * (0.35 + 0.65 * party)
    cross = st["post"] * front * np.clip(1.5 - np.abs(y - arms) / 0.075, 0, 1)
    rgb += c["gold"] * ((cross + st["heart"]) * (0.65 + 0.35 * max(st["shrug"], h.level)) * alive)[:, None]

    # --- the petticoat: scallops along the roof edge, blown about by the choir
    hx, hy = st["hem_x"], st["hem_y"]
    fold = np.abs(np.sin(hx * 7.0 + 2.2 * np.sin(st["frill"] * 1.6)))
    drop = 0.25 + 0.55 * max(st["flounce"], st["shrug"] * party) * (0.4 + 0.6 * party)
    cloth = np.clip((hy - (1 - drop) + 0.45 * fold - 0.1) * 6, 0, 1) * (np.abs(hx) > 0.17)
    edge = np.clip(1.5 - np.abs(hy - (1 - drop) + 0.45 * fold - 0.1) * 5, 0, 1) * (np.abs(hx) > 0.17)
    amount = alive * (0.06 + 0.5 * h.level * (0.4 + 0.6 * party) + 0.16 * party)
    rgb[st["hem"]] += c["rose"] * (cloth * amount)[:, None] + c["white"] * (edge * amount * 0.6)[:, None]
    rgb[st["caps"]] += c["gold"] * (0.7 * st["shrug"] * party * alive)

    # --- the legs
    film = st["film"]
    film *= np.exp(-beats / (0.20 + 0.08 * party + 0.25 * st["hitch"]))
    glass = (c["rose"], c["cobalt"], c["gold"], c["violet"])
    way = -1.0 if st["count"] % 2 else 1.0
    learned = min(3, 1 + st["claps"] // 8)
    for i, hip in enumerate(HIPS):
        if party > 0.5:
            late, side, most = 0.0, way, 1.42
            if scene == 1:
                late = 0.14 * (i if way > 0 else 3 - i)
            elif scene == 2:
                side = -1.0 if hip < 0 else 1.0
                most = 1.42 if (st["count"] + i) % 2 else 0.75
            t = float(np.clip((st["phase"] - late) / 0.85, 0, 1))
            angle = side * most * np.sin(np.pi * t) ** 0.8 * (0.75 + 0.25 * party)
            if scene == 3:
                angle = st["wheel"] + i * np.pi / 2
            stone, bright = 0.0, 1.0
        else:
            moves = (i + 1) % 4 < learned
            t = float(np.clip(st["lifted"] / 0.9, 0, 1))
            angle = (0.55 + 0.12 * learned) * np.sin(np.pi * t) * moves * (-1 if hip < 0 else 1)
            stone, bright = (0.35, 0.75) if moves else (0.8, 0.45)
        if scene == 3 and party > 0.5:  # cartwheels turn about the middle, not the roof
            vx, vy = x, y
        else:
            vx, vy = x - hip, y - 0.96
        sx, sy = np.sin(angle), -np.cos(angle)
        off = np.abs(vx * sy - vy * sx)
        leg = np.clip((0.10 - off) / 0.03, 0, 1) * (vx * sx + vy * sy > 0.35) * st["stage"] * bright * alive
        tint = glass[i] + (c["stone"] - glass[i]) * stone
        np.maximum(film, tint * leg[:, None], out=film)
    rgb *= 1 - 0.7 * film.max(axis=1, keepdims=True)
    rgb += film
    np.minimum(rgb, 1.0, out=rgb)
