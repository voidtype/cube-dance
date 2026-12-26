"""A cold-war map table. Green arcs climb out of the floor corners, slow down as they hang along the top, tip over and
fall on the corner across, and each lands with a ring on the glass. A sweep reads the floor rail, the bass
fills it as a yield meter, and the riff puts amber target boxes on the map.

Before a drop two keys turn on opposite posts. Then the picture goes blank white with the posts left black, and what stays
is hard black shadows on bright orange: the fireball leaps from side to side and every shadow swings round to
point away from it. Each kick throws the light out again, the growl squeezes the shadows thin, and each note of the riff burns
one of them white. Later the arcs come back as a barrage with orange blasts, and a mushroom cloud rolls up both posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Nuke - Original Mix", "artist": "Wolfgang Gartner", "bpm": 128, "seconds": 337}
SWATCHES = {"radar": "#1cff5a", "grid": "#0a7a34", "amber": "#ffb000", "blast": "#ff5a00", "ember": "#b81800", "white": "#fff6e0"}
THINGS = np.array([(-0.42, -0.40), (0.42, -0.40), (0.42, 0.42), (-0.42, 0.42)], np.float32)  # what casts the shadows
FIRE = ((-0.12, -0.75), (0.75, 0.1), (0.1, 0.75), (-0.75, -0.1), (0.7, -0.7), (-0.7, 0.7))
ORDER = ((0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1))


def setup(cube):
    at = Place(cube)
    use = np.flatnonzero((at.z > 0.72) | (at.z < -0.72) | (np.abs(at.y) > 0.72))
    x, y, z = (v[use].astype(np.float32) for v in (at.x, at.y, at.z))
    front, back = z > 0.72, z < -0.72
    face = np.flatnonzero(front)
    fx, fy = x[face], y[face]
    tall = np.abs(fx) > np.abs(fy)
    # The way a missile flies: 0 at the left floor corner, 2 and 4 at the top corners, 6 at the right floor corner
    way = np.where(tall, np.where(fx < 0, 1 + fy, 5 - fy), np.where(fy > 0, 3 + fx, 99)).astype(np.float32)
    corner = np.stack([np.hypot(fx - e, fy + 1) for e in (-1, 1)], 1).astype(np.float32)
    rail = ~(np.abs(x) > 0.72) | ~(front | back)
    floor = np.flatnonzero(front & (y < -0.8))
    return {"hero": Hero("stab", 350, 2000), "growl": Hero("bass", 60, 260), "score": Score(), "use": use, "face": face,
            "fx": fx, "fy": fy, "way": way, "corner": corner, "blank": (rail & ~back) * np.where(front, 1.0, 0.55).astype(np.float32),
            "floor": floor, "dx": x[floor], "tick": np.abs(x[floor] * 3 % 1.0 - 0.5) > 0.42,
            "sides": np.flatnonzero(~front & ~back), "sx": x[~front & ~back], "sy": y[~front & ~back], "sz": z[~front & ~back],
            "arcs": [], "booms": [], "marks": [], "fired": 0, "fire": np.array(FIRE[0], np.float32), "jump": 0, "burnt": 0,
            "burn": 0.0, "blow": 9.0, "sweep": 0.0, "cloud": 0.0, "grip": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["growl"]
    s = st["score"].follow(f, h)
    ear = s.ear
    g.hear(f.audio, ear, dt, s.span)
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = np.float32(min(1.0, 3 * f.energy))
    if f.discontinuity or s.drop:
        st["arcs"].clear(), st["booms"].clear(), st["marks"].clear()
    out = np.zeros((len(st["use"]), 3), np.float32)
    n = len(st["face"])
    war = s.storm > 0.7
    scene = ORDER[max(0, s.drops - 1) % 3][s.scene % 4] if war else 1
    heavy = s.drive > 0.5
    st["grip"] += (g.level * s.drive - st["grip"]) * (1 - np.exp(-dt / 0.06))
    st["blow"] = 0.0 if ear.kick or s.drop else st["blow"] + beats
    pic = np.zeros((n, 3), np.float32)
    fx, fy = st["fx"], st["fy"]
    hot = c["blast"] if s.drops else c["radar"]

    # --- the map table: arcs, landings, the sweep ---------------------------------------------
    if scene == 1:
        gap = 1 if heavy else 4
        if ear.beat and ear.beats % gap == 0:
            st["arcs"].append([0.0, st["fired"] % 2 * 2 - 1, 4.0 if heavy else 9.0])
            if war and ear.beats % 2 == 0:
                st["arcs"].append([0.0, 1 - st["fired"] % 2 * 2, 3.0])
            st["fired"] += 1
        k = st["floor"]
        st["sweep"] = (st["sweep"] + way * beats / 4) % 1.0
        line = np.abs(st["dx"] + 1.1 - 2.2 * st["sweep"]) < 0.07
        meter = np.abs(st["dx"]) < 0.9 * st["grip"]
        ticks = st["tick"] * (0.35 + 0.65 * ear.crack * s.drive)
        out[k] += c["grid"] * (np.maximum(ticks, 0.55 * meter) * alive)[:, None] + c["radar"] * (line * alive * 0.9)[:, None]
        # The clap reads the whole grid: ticks up both posts and along the side rails
        pic += c["grid"] * (((fy * 3 % 1.0) > 0.62) * (fy > -0.8) * alive * np.float32(0.08 + 0.6 * ear.crack * s.drive))[:, None]
        k = st["sides"]
        out[k] += c["grid"] * (((st["sz"] * 3 % 1.0) > 0.7) * alive * np.float32(0.10 + 0.6 * ear.crack * s.drive))[:, None]
    flying = []
    for arc in st["arcs"]:
        arc[0] += beats / arc[2]
        v = 2 * arc[0] - 1
        if v >= 1:
            st["booms"].append([0.0, int(arc[1] > 0)])
            continue
        flying.append(arc)
        if scene != 1:
            continue
        head = 3 + arc[1] * 3 * np.sign(v) * abs(v) ** 1.5  # it hangs at the top
        behind = (head - st["way"]) * arc[1]
        tail = 0.45 + 1.1 * abs(v) ** 0.5
        on = (behind > 0) & (behind < tail)
        pic[on] = c["radar"] * ((0.12 + 0.44 * (1 - behind[on] / tail)) * (1.4 if war else 1.0))[:, None] * alive
        pic[np.abs(behind) < 0.13] = c["white"] * alive
    st["arcs"] = flying
    st["booms"] = st["booms"][-4:]
    for b in st["booms"]:
        b[0] += beats
        if b[0] < 1.3:
            r = st["corner"][:, b[1]]
            size = 1.25 * b[0] ** 0.6
            ring = (r < size) & (r > size - 0.30) if not s.drops else (r < size) & (r > 1.6 * (b[0] - 0.4))
            pic[ring] = (hot * np.float32(1.05 - 0.6 * b[0]) + c["white"] * np.float32(0.5 * max(0.0, 1 - 3 * b[0]))) * alive
    st["booms"] = [b for b in st["booms"] if b[0] < 1.3]

    # --- after the flash: shadows on orange ---------------------------------------------------------
    if h.note:
        st["burnt"], st["burn"] = st["burnt"] + 1, 1.0
    st["burn"] *= np.exp(-beats / (1.2 if h.on else 0.35))
    if ear.beat and (ear.beats % 2 == 0 or scene == 3):
        st["jump"] += way
    goal = np.array(FIRE[st["jump"] % len(FIRE)], np.float32)
    st["fire"] = st["fire"] + (goal - st["fire"]) * np.float32(1 - np.exp(-beats / 0.30))
    if scene in (0, 3):
        # Light goes out from the fire with every kick, then sinks back towards it
        reach = min(3.0, 0.7 + 5.0 * st["blow"]) if st["blow"] < 0.5 else 3.0 - 0.7 * min(1.0, st["blow"] - 0.5)
        for part, px, py, dim in ((None, fx, fy, 1.0), (st["sides"], st["sx"], st["sy"], 0.8)):
            vx, vy = px - st["fire"][0], py - st["fire"][1]
            r = np.hypot(vx, vy)
            lit = r < reach
            burn = np.zeros(len(px), bool)
            for i, thing in enumerate(THINGS):
                ox, oy = thing - st["fire"]
                far = float(np.hypot(ox, oy)) + 1e-3
                along = (vx * ox + vy * oy) / far
                aside = np.abs(vx * oy - vy * ox) / far
                shade = (along > 0) & (aside < along * (0.23 - 0.11 * st["grip"]) / max(far, 0.35))
                lit &= ~shade
                if i == st["burnt"] % 4:
                    burn = shade
            if scene == 3:  # the second fire cuts the light into slices
                lit &= (r * 2.2 - f.t / s.span) % 1.0 < 0.62
            edge = np.abs(r - reach) < 0.16
            fade = np.clip(1.25 - 0.22 * r, 0.7, 1) * (0.80 + 0.20 * ear.thump)
            glow = c["blast"] * (lit * fade * alive * np.float32(dim))[:, None]
            glow[edge & lit] = c["amber"] * alive * np.float32(dim)
            if part is None:
                pic += glow
                pic[burn] = c["white"] * np.float32(st["burn"] * s.hero_light) * alive
            else:
                out[part] += glow
    elif scene == 2:
        # The cloud: bands climb both posts, fold in over the top and roll into the middle
        st["cloud"] += way * beats * (0.45 + 0.55 * st["grip"])
        climb = np.where(np.abs(fx) > np.abs(fy), 1 + fy, np.where(fy > 0, 3 - np.abs(fx), -1 + np.abs(fx)))
        band = (climb * 1.05 - st["cloud"]) % 1.0
        cap = climb > 1.35
        on = band < np.where(cap, 0.62, 0.34) + 0.12 * ear.thump
        tone = np.where(cap[:, None], c["blast"], c["ember"])
        pic += tone * (on * alive * (0.72 + 0.28 * ear.thump))[:, None]
        pic[on & (band > 0.28) & cap & (band < 0.36)] = c["amber"] * alive
        dome = (np.abs(fx) < 0.25 + 1.1 * min(1.0, 2 * st["blow"])) & (fy < -0.8)
        pic[dome] = c["amber"] * np.float32(max(0.25, 1 - st["blow"])) * alive
        if st["burn"] > 0.05:  # each note is a flash inside the cloud
            spot = (st["burnt"] * 0.37) % 1.0 * 2.2 + 0.9
            pic[np.abs(climb - spot) < 0.20] = c["white"] * np.float32(st["burn"] * s.hero_light) * alive
    out[st["face"]] += pic

    # --- blank white, with the posts left black -----------------------------------------------------
    if s.since < 1.6 and s.drops:
        white = 1.0 if s.since < 0.8 else np.exp(-(s.since - 0.8) / 0.25)
        out *= np.float32(1 - white)
        out += c["white"] * (st["blank"] * np.float32(white))[:, None]
    out *= np.float32(s.light)

    # --- targets on the map: the riff ------------------------------------------------------------------
    if h.note and scene == 1 and s.since > 1.6:
        spot = (0.6 + 4.8 * ((st["burnt"] * 0.382) % 1.0))
        st["marks"] = st["marks"][-2:] + [[0.0, spot]]
    face = st["face"]
    for m in st["marks"]:
        m[0] += beats
        if m[0] < 1.0:
            gap = np.abs(st["way"] - m[1])
            box = (gap < 0.27) & (gap > 0.27 * min(1.0, m[0] * 3) - 0.09)
            out[face[box]] = c["amber"] * np.float32((1.1 - m[0]) * s.hero_light) * alive

    # --- two keys turn -----------------------------------------------------------------------------------
    if 0.8 < s.togo < 16 and s.since > 20:
        turn = np.clip(1 - (s.togo - 1.5) / 4, 0, 1)
        tall = 0.52 - 0.42 * turn
        post = np.abs(fx) > 0.72
        key = post & (np.abs(fy) < tall)
        slot = post & (np.abs(np.abs(fy) - 0.62) < 0.05)
        out[face[key | slot]] = 0
        out[face[key]] = (c["amber"] + (c["white"] - c["amber"]) * np.float32(turn)) * alive * np.float32(0.55 + 0.45 * turn)
        out[face[slot]] = c["ember"] * alive
    rgb[st["use"]] += out
