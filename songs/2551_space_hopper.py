"""A space hopper with something wrong with it. One great orange rubber ball with two yellow horns bounces against the
front of the cube, squashing wide on the floor and going thin off it, and its black grin gets wider with each bounce. On the
drop it stops bouncing and chews: two rubber lips slam open to the floor and roof and snap shut across the posts, with teeth
on their edges, and each snare bites a half-moon out of the frame. The mouth tips, turns on its side and creeps round the
back. In the second drop the head rolls over as it eats. Two white eyes on the roof edge never blink, whatever else goes dark."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mr Happy", "artist": "DJ Hazard & D*Minds", "bpm": 174.0, "seconds": 358}
SWATCHES = {"rubber": "#ff5a00", "shade": "#c21c00", "horn": "#ffc400", "tooth": "#fff4dc", "gum": "#ff0a6c"}

BITES = np.array([(-1.2, 0.5, 1.2), (1.2, -0.3, 1.2), (0.5, 1.2, 1.2), (-0.5, -1.2, 1.2), (1.2, 0.7, 1.2),
                  (-1.2, -0.6, 1.2), (-0.6, 1.2, 1.2), (0.7, -1.2, 1.2)], np.float32)


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    way = np.where(x >= 0, 1.0, -1.0)
    front = z > 0.95
    # The face unrolled: across the front, then back along each side
    u = np.where(front, x, way * (1.25 + np.maximum(1.25 - z, 0))).astype(np.float32)
    bite = np.linalg.norm(cube.xyz[:, None] - BITES[None], axis=2).astype(np.float32)
    eye = front & (y > 0.95)
    return {"deep": np.square(np.maximum(0.9 - z, 0)), "bend": 0.16 * np.square(u), "hero": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "z": z, "u": u, "front": front,
            "bite": bite.T.copy(), "one": np.ones(cube.n, np.float32), "side": np.where(front, 1.0, 0.75).astype(np.float32), "eye": eye, "bites": [], "nth": 0, "gape": 0.0, "goal": 0.0, "wait": 0.0, "wide": 1.3,
            "roll": 0.0, "turn": 0.0, "hop": 0.0, "clap": 0.0, "stare": 0.0, "look": 0.0, "chew": 0.0}


def hopper(st, c, q, upside, grin, fly):
    """The ball at this point in its bounce, 0 on the floor and 0.5 at the top."""
    x, y = st["x"], (-st["y"] if upside else st["y"])
    high = 4 * q * (1 - q)
    squash = max(0.0, 1 - high * 2.2)
    ry, rx = 1.25 - 0.25 * squash, 1.02 + 1.10 * squash
    cy = -1.3 + ry + high * fly
    rise = (y - cy) * (1 / ry)
    d = np.square(x) * (1 / rx**2) + np.square(rise) + st["deep"] * (1 / rx**2)
    body = np.clip((1 - d) * 7, 0, 1)
    smile = st["bend"] + (cy - 0.12)
    gap = np.abs(y - smile)
    mouth = (gap < 0.13) & (np.abs(st["u"]) < grin) & (np.abs(y) < 0.95)
    tooth = mouth & (gap < 0.05)
    horns = st["front"] & (np.abs(np.abs(x) - 0.45) < 0.15) & (y > cy + 0.55 * ry) & (y < cy + ry + 0.5)
    tone = c["shade"] + (c["rubber"] - c["shade"]) * np.clip(0.75 + rise * 0.6, 0, 1)[:, None]
    out = tone * (body * ~mouth)[:, None]
    out[tooth & (body > 0)] = c["tooth"]
    out[horns] = c["horn"]
    return out


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, u, front = st["x"], st["y"], st["u"], st["front"]
    if f.discontinuity:
        st["bites"].clear()
        st.update(gape=0.0, goal=0.0, chew=0.0, wide=1.3)
    alive = float(min(1.0, 4 * f.energy))
    out = s.since < 999 or s.opened >= 96                       # it has shown its teeth
    eating = out and (s.drive > 0.45 or s.since < 8)
    st["chew"] += (eating - st["chew"]) * (1 - np.exp(-beats / (0.08 if eating else 0.8)))
    late = s.drops >= 2
    act = (s.scene + (3 if late else 0)) % 4  # 0 chews, 1 tips from side to side, 2 two balls, 3 jaws on their side
    hopping = not eating or act == 2 and s.since > 8
    hold = float(np.clip(s.togo / 8, 0.15, 1)) if s.togo < 8 else 1.0

    # --- the chewing: open on a snarl or a kick, shut on the snare
    st["wait"] -= beats
    st["clap"] *= np.exp(-beats / 0.35)
    if s.drop:
        st.update(gape=1.0, goal=1.0, wait=1.5, wide=2.0)
    elif eating and ear.snap and st["goal"] > 0 and st["wait"] < 0.3:
        st.update(goal=0.0, wait=0.45, clap=1.0)
        st["nth"] += 1
        st["bites"] = st["bites"][-2:] + [[0.0, st["nth"] * 3 % 8]]
    elif (h.note or ear.kick) and st["wait"] <= 0 and st["goal"] == 0:
        st.update(goal=1.0, wait=0.6)
    elif st["goal"] > 0 and st["wait"] < -1.3:
        st.update(goal=0.0, wait=0.4, clap=0.6)
    st["gape"] += (st["goal"] - st["gape"]) * (1 - np.exp(-beats / (0.13 if st["goal"] else 0.08)))
    st["wide"] = min(3.9, st["wide"] + beats * (0.012 if eating else 0.03))

    # --- the head
    if act == 1:
        tip = 0.42 * (1 if ear.beats // 4 % 2 else -1)
    elif act == 3 and not late:
        tip = np.pi / 2
    elif late:
        tip = np.pi / 4 * (ear.beats // 4)     # rolls an eighth over each bar
    else:
        tip = 0.0
    gap = (tip - st["turn"] + np.pi) % (2 * np.pi) - np.pi
    st["turn"] += gap * (1 - np.exp(-beats / 0.3))

    if hopping:
        st["hop"] += beats * (0.5 if s.drive > 0.45 else 0.25)
        q = st["hop"] % 1.0
        ball = hopper(st, c, q, False, st["wide"], 0.55)
        if eating:
            ball = np.maximum(ball, hopper(st, c, (q + 0.5) % 1.0, True, st["wide"], 0.55)[:, [0, 2, 1]] * 0.9)
        rgb += ball * ((0.80 + 0.2 * ear.thump) * alive * hold)
    else:
        co, si = float(np.cos(st["turn"])), float(np.sin(st["turn"]))
        a, v = u * co + y * si, y * co - u * si
        if abs(si) > 0.3:                      # on its side the unrolled face would tear: use the front as it is
            a, v = x * co + y * si, y * co - x * si
        w = v + 0.18 - 0.20 * np.square(np.minimum(np.abs(a), 2.2))
        gulp = float(0.07 + 1.02 * st["gape"] + 0.10 * h.level * st["gape"])
        off = np.abs(w)
        face = (np.abs(u) < st["wide"]).astype(np.float32) * st["side"]
        lips = np.clip((off - gulp) * 25, 0, 1) * np.clip((gulp + 0.72 - off) * 25, 0, 1) * face
        warm = np.clip(1.15 - (off - gulp) * 1.3, 0, 1)[:, None]
        rgb += (c["shade"] + (c["rubber"] - c["shade"]) * warm) * (lips * float((0.72 + 0.28 * h.level) * alive))[:, None]
        edge = 0.09 + 0.12 * np.abs((a * 2.4) % 2 - 1)
        teeth = (off < gulp) & (off > gulp - edge) & (face > 0)
        gum = (off <= gulp - edge) & (w < 0.1) & (face > 0)
        rgb += c["gum"] * (gum * st["one"] * float((0.22 + 0.35 * h.level) * st["gape"] * alive))[:, None]
        rgb += c["tooth"] * (teeth * st["one"] * float((0.70 + 0.3 * st["clap"]) * alive * s.hero_light))[:, None]
    # The kick slaps the chin on the floor
    chin = (y < -0.98) & (np.abs(u) < 2.6)
    rgb += c["shade"] * (chin * st["one"] * float(ear.thump * st["chew"] * 0.55 * alive))[:, None]

    # --- half-moons, gone for a couple of beats, with a wet edge
    for b in st["bites"]:
        b[0] += beats
        d = st["bite"][b[1]]
        r = float(0.46 * np.clip((3.2 - b[0]) / 1.2, 0, 1))
        rgb *= np.clip((d - r) * 25, 0, 1)[:, None]
        rgb += c["gum"] * ((np.abs(d - r - 0.05) < 0.06) * st["one"] * float(np.clip(1.3 - b[0] * 0.8, 0, 1) * alive))[:, None]
    st["bites"] = [b for b in st["bites"] if b[0] < 3.2]
    rgb *= s.light

    # --- the eyes. They don't fade before the drop, and they don't blink
    st["stare"] += ((1.0 if out else 0.0) * min(1.0, alive * 2) - st["stare"]) * (1 - np.exp(-beats / 0.2))
    if st["stare"] > 0.02:
        side = 0.10 * np.sin(np.pi * ear.beats / 4)
        st["look"] += (side - st["look"]) * (1 - np.exp(-beats / 0.15))
        gap = np.abs(np.abs(x) - 0.55)
        pupil = np.abs(np.abs(x - st["look"]) - 0.55) < 0.055
        rgb[st["eye"] & (gap < 0.33)] *= 1 - st["stare"]
        rgb[st["eye"] & (gap < 0.22) & ~pupil] += c["tooth"] * st["stare"]
