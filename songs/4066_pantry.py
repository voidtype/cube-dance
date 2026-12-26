"""What's hidden in the pantry. Neat shelves run round the walls, loaded with cupcakes in pistachio,
primrose and pink icing, a cherry lighting on the next one with every sung note. Behind them is one dark
bottle-shaped gap with a green glint at its edge. Each strum a tidy hand shuffles the cakes along to cover it, and the gap
turns up on another shelf. On the chorus the pantry door swings wide: hard daylight rakes across from the right and every
cake throws a bottle's shadow, leaning and sliding as the door moves with the beat."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mrs. Robinson", "artist": "Simon & Garfunkel", "bpm": 91.61, "seconds": 243}
SWATCHES = {"pistachio": "#7fd44c", "primrose": "#ffd84a", "pink": "#ff6fa3", "case": "#7a3d12", "cherry": "#ff0a1e",
            "bottle": "#0c7a3a", "day": "#fff2dc", "shelf": "#a8703a"}
ROW = 5     # cakes on a rail


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    axis = np.abs(p).argmin(axis=1)
    post = axis == 1
    # Along a rail the cakes sit side by side. Up a post there's one on each small shelf.
    line = np.where(axis == 0, g.x, np.where(axis == 2, -g.z * np.sign(g.x), g.y))
    front = g.z > 0.7
    shelf = np.where(post, 2 + (g.x > 0), np.where(g.y > 0, 1, 0)) + 4 * np.where(front, 0, np.where(axis == 2, 1 + (g.x > 0), 3))
    # The gap's hiding places: the front only, three on each rail and two on each post
    spots = np.array([(-.55, -.86), (0, -.86), (.55, -.86), (.86, -.35), (.86, .35), (.5, .86), (0, .86), (-.5, .86),
                      (-.86, .35), (-.86, -.35)], np.float32)
    return {"hero": Hero("voice"), "strum": Hero("stab", 250, 1800), "score": Score(fade=False), "at": g,
            "line": ((line + 1) / 2 * ROW).astype(np.float32), "post": post, "front": front,
            "far": np.where(front, 1.0, np.where(g.x > 0.7, 0.60, 0.08)).astype(np.float32), "shelf": shelf.astype(int),
            "spots": spots, "shift": np.zeros(16), "to": np.zeros(16), "hop": np.zeros(16), "turn": 0,
            "gap": 1, "hide": 0.0, "covered": 0.0, "strums": 0, "sung": 0, "cherry": 0.0, "door": 0.0, "wide": False, "swing": 0.0,
            "lean": 0.0, "fast": 0.0, "slow": 0.0, "heard": 0.0, "visit": 1, "knock": 0.0, "since": 9.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, dt, b = s.ear, f.dt, f.dt / s.span
    strum = q["strum"].hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        q.update(fast=0.0, slow=0.0, heard=0.0, wide=False, door=0.0)
    alive = min(1.0, 3 * f.energy)

    # --- is this the chorus? Louder than the song has been lately, for a while
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.2 * f.energy
    q["heard"] += dt
    q["fast"] += (loud - q["fast"]) * (1 - np.exp(-dt / 1.6))
    q["slow"] += (loud - q["slow"]) * (1 - np.exp(-dt / min(30.0, max(2.0, q["heard"]))))
    over = q["fast"] / max(q["slow"], 1e-3)
    if q["heard"] > 20:
        q["wide"] = over > (1.03 if q["wide"] else 1.13)
    q["door"] += (q["wide"] - q["door"]) * (1 - np.exp(-b / (0.55 if q["wide"] else 1.6)))
    door = q["door"] if q["door"] > 0.01 else 0.0

    # --- a tidy hand: every strum moves a shelf along by one cake
    q["since"] += b
    if (strum.note or ear.snap) and q["since"] > 0.4 and alive > 0.2:
        q["since"] = 0.0
        q["strums"] += 1
        n = q["strums"]
        for k in ((0, 5), (3, 9), (1, 13), (2, 6))[n % 4]:
            q["to"][k] += 1 if k % 2 else -1
            q["hop"][k] = 1.0
        q["covered"] = min(1.0, q["covered"] + 0.17)
        if n % 8 == 0:      # found: it's somewhere else now
            q["gap"], q["covered"] = (q["gap"] + 3) % len(q["spots"]), 0.0
        q["lean"] += 0.16
    if ear.beat:
        q["turn"] += 1
        q["visit"] = 1 + (q["turn"] // 4) % 3
    if ear.kick:
        q["knock"] = 1.0
    q["knock"] *= np.exp(-b / 0.35)
    q["shift"] += (q["to"] - q["shift"]) * (1 - np.exp(-b / 0.13))
    q["hop"] *= np.exp(-b / 0.45)
    q["cherry"] *= np.exp(-b / 0.5)
    if h.note:
        q["sung"] += 1
        q["cherry"] = 1.0

    # --- the cakes
    shelf, front = q["shelf"], q["front"]
    place = q["line"] + q["shift"][shelf]
    which = np.floor(place).astype(int)
    part = place - which
    hop = q["hop"][shelf]
    cake = np.abs(part - 0.5) < 0.40
    icing = np.abs(part - 0.5) < 0.25
    top = np.abs(part - 0.5) < 0.085
    kind = (which + shelf) % 3
    tint = np.stack((c["pistachio"], c["primrose"], c["pink"]))[kind]
    # The front shelves are always stocked. One wall at a time is lit behind them.
    lit = np.where(front, 1.0, np.where(shelf // 4 == q["visit"], 0.34, 0.03))
    glow = lit * alive * (0.75 + 0.25 * ear.voice)
    rgb += c["case"] * ((cake & ~icing) * glow * 0.20)[:, None]
    rgb += tint * (icing * glow * (0.50 + 0.50 * hop))[:, None]
    # A knock on the shelf boards from the low end
    rgb += c["shelf"] * (~cake * glow * (0.04 + 0.60 * q["knock"]**2))[:, None]

    # --- a cherry for each sung note, on the next cake
    pick = (which * 2 + shelf) % 5 == q["sung"] % 5
    ripe = top & pick & front
    rgb *= (1 - 0.95 * ((np.abs(part - 0.5) < 0.17) & pick & front) * min(1.0, 2 * q["cherry"]))[:, None]
    rgb += c["cherry"] * (ripe * alive * (0.2 + 1.1 * q["cherry"]))[:, None]
    rgb += c["cherry"] * (((np.abs(part - 0.5) < 0.17) & pick & front) * alive * 0.9 * q["cherry"])[:, None]

    # --- the door: daylight from the right, and the shadows of what's hidden
    if door:
        q["swing"] += b / 4
        breathe = 0.16 * np.sin(2 * np.pi * q["swing"])
        slant = g.x * 1.0 - 0.55 * g.y + 0.35 * g.z
        beam = np.clip((slant + 1.95 - 3.9 * (1 - door) + 0.0) * 9, 0, 1)
        q["lean"] += b * 0.10
        # A bottle: a fat body low down, sloping shoulders, a thin neck
        body = np.clip(0.36 - 0.50 * np.clip(g.y + 0.05, 0, 0.42), 0.15, 0.36)
        cast = (g.x * 0.95 + 0.42 * (1 + breathe * 2) * g.y - 0.8 * g.z + 0.5 * q["lean"] + breathe) * 1.05
        off = np.abs(cast % 1.0 - 0.5)
        shade = off < body
        rim = np.abs(off - body) < 0.035
        far = q["far"]
        day = beam * ~shade * far
        rgb *= (1 - beam * (0.60 + 0.25 * ~shade))[:, None]
        rgb += c["day"] * (day * alive * (0.66 + 0.24 * hop + 0.12 * q["knock"]))[:, None]
        rgb += c["bottle"] * (beam * shade * rim * front * alive * 0.9)[:, None]

    # --- the gap: it swallows the light round it, with one green glint
    sx, sy = q["spots"][q["gap"]]
    dx, dy = g.x - sx, g.y - sy
    near = np.where(front, 1.0, 0.0)
    q["hide"] += (q["covered"] - q["hide"]) * (1 - np.exp(-b / 0.3))
    room = 1 - 0.75 * q["hide"]
    level = abs(sy) > 0.7
    d = np.abs(dx) if level else np.abs(dy)
    reach = near * ((np.abs(dy) < 0.4) if level else (np.abs(dx) < 0.4))
    dark = np.clip((0.40 * room - d) * 6, 0, 1) * reach * (1 - 0.7 * door)
    rgb *= (1 - dark)[:, None]
    # A fat end and a thin one, so it reads as a bottle lying down or standing
    edge = np.abs(d - 0.21 * room) < 0.032
    rgb += c["bottle"] * (edge * reach * alive * (0.75 + 0.5 * q["hop"][0]) * (1 - door))[:, None]
