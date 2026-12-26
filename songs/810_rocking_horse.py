"""A painted rocking horse. Two curved cherry-red runners with cream spots seesaw across the floor of the
frame, nose down, tail down, and each time they go a little too far: the wood climbs one front post, wobbles,
and thuds back on the beat. The riff is the mane: every note flicks a cream lock along the top rail and down
over the tail. The drop breaks the horse off its runners: the halves lie twitching on the floor while red
horses gallop round the top rail with their manes streaming and their hooves beating down the posts. Then
they rear up and gallop round the front of the frame, up one post and down the other, and the next drop has
it the other way about. In the quiet parts the empty rocker just creaks.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Rock It", "artist": "Ofenbach", "bpm": 122, "seconds": 146}
SWATCHES = {"cherry": "#f00820", "cream": "#ffe2a8", "wood": "#5c0010", "bridle": "#00a7b8"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    side = np.abs(x) > np.abs(z)
    # once round the top, 0-4, front rail 0-1 left to right; and once round the front face, the same way
    top = np.where(side, np.where(x > 0, 1 + (1 - z) / 2, 3 + (1 + z) / 2), np.where(z > 0, (1 + x) / 2, 2 + (1 - x) / 2))
    flat = np.abs(x) > np.abs(y)
    ring = np.where(flat, np.where(x > 0, 1 + (1 - y) / 2, 3 + (1 + y) / 2), np.where(y > 0, (1 + x) / 2, 2 + (1 - x) / 2))
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": at, "top": top % 4,
            "roads": [(i, w[i] % 4, 0.35 * np.sin(9 * y[i] + 5 * at.lane[i])) for w, i in
                      ((top, np.flatnonzero(y > 0.82)), (ring, np.flatnonzero(np.abs(z) > 0.82)))],
            "slats": (np.abs(z) > 0.8) | (y > -0.8) | (np.abs(z * 2.5 % 1 - 0.5) < 0.2),
            "front": np.where(z > 0.8, 1.0, 0.6).astype(np.float32), "roof": y > 0.82, "face": z > 0.82,
            "tilt": 0.0, "speed": 0.0, "way": 1, "count": 0, "thud": [0.0, 0.0], "locks": [], "run": 0.0,
            "hoof": [9.0, 9.0], "loose": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats = min(1.0, f.dt / s.span)
    if f.discontinuity:
        st["locks"], st["tilt"], st["speed"] = [], 0.0, 0.0
    x, y, front = g.x, g.y, st["front"]
    drive = s.drive
    power = 0.42 + 0.1 * drive
    power += (1 - power) * s.storm
    act = 1 + (s.drops + 1 + int(s.scene)) % 2          # round the top rail, or round the front
    broken = s.drops > 0 and s.storm > 0.7
    st["loose"] = 0.0 if s.drop else st["loose"] + beats

    # --- the seesaw: a sprung tilt that is thrown the other way on the beat, and overshoots
    if s.ear.beat or s.ear.kick and not drive > 0.5:
        st["count"] += 1
        if drive > 0.5 and s.storm > 0.4 or st["count"] % 2 == 0:
            st["way"] = -st["way"]
        low = 0 if st["tilt"] > 0 else 1
        st["thud"][low] = 1.0
        st["hoof"][st["count"] % 2] = 0.0
    if s.ear.snap:
        st["hoof"][(st["count"] + 1) % 2] = 0.0
    still = min(1.0, 0.25 + drive)
    goal = st["way"] * (0.34 + 0.42 * s.storm + 0.15 * drive) * still * (0.5 if broken else 1)
    if s.togo < 6:
        goal *= 0.35                                    # it nearly comes to rest, then goes
    for _ in range(2):
        st["speed"] += ((goal - st["tilt"]) * 34 - st["speed"] * 5.5) * beats / 2
        st["tilt"] += st["speed"] * beats / 2
    st["tilt"] = float(np.clip(st["tilt"], -1.3, 1.3))
    tilt = st["tilt"]
    st["thud"] = [v * np.exp(-beats / 0.35) for v in st["thud"]]

    # --- the runners: a curved, tilted plank standing on the floor rail, spotted like a toy
    thick = 0.26 + 0.12 * s.storm + 0.05 * s.ear.thump
    if broken:                                          # snapped in the middle, each half on its own
        lie = -1.0 + np.abs(x) * (0.18 + 0.5 * np.where(x > 0, st["hoof"][0] < 0.35, st["hoof"][1] < 0.35))
        plank = (np.abs(y - lie) < 0.24) & (np.abs(x) > 0.16)
    else:
        lie = -1.0 + 0.22 * x * x + tilt * x
        plank = (y < lie + thick) & ((y > lie - thick) | (y < -0.8)) & (tilt * x > -0.55 * max(0.4, abs(tilt)))
    plank &= st["slats"]                               # one runner in front, one behind, slats between
    u = np.where(np.abs(y) > 0.84, st["top"] * 4 + 0.8 * tilt, (y - lie) * 2.2)
    spot = np.abs(u % 1 - 0.5) < 0.17
    glow = plank * front * power * (0.72 if broken else 1.0)
    rgb += np.where(spot[:, None], c["cream"], c["cherry"]) * glow[:, None]
    # where the wood has just been
    rgb += c["wood"] * ((y < -0.8) & (g.z > 0.8) & ~plank)[:, None] * (0.45 * power)

    # --- its back: the same tilt, seen on the top rail as a saddle that slides and slams
    if not broken:
        slide = -tilt * 1.1
        reach = 0.22 + 0.42 * s.storm
        back = st["roof"] & (np.abs(x - slide) < reach)
        saddle = np.abs(x - slide) < reach * 0.35
        rgb += np.where(saddle[:, None], c["bridle"], c["cherry"]) * (back * front * power * (0.55 + 0.45 * s.storm))[:, None]
        for j, sign in enumerate((-1, 1)):              # the thud, in the corner it came down on
            hit = st["thud"][j] * drive
            if hit > 0.05:
                foot = (x * sign > 0.86) & (y < -1.0 + 0.95 * hit) & (g.z > 0)
                rgb[foot] = np.maximum(rgb[foot], c["cherry"] * hit) + c["cream"] * (0.35 * hit)

    # --- off its runners: red horses at a gallop, with legs
    st["run"] += beats * (0.42 if act == 2 else 0.5) * (1 if broken else 0)
    if broken:
        where, road, wild = st["roads"][act - 1]
        leap = 0.10 * np.sin(TAU * st["run"] * 2)
        for k in range(2):
            nose = st["run"] + 2 * k + 0.6
            behind = (nose - road) % 4
            shine = front[where]
            body = behind < 0.95 + leap
            mane = ~body & (behind < 1.75)
            dots = np.abs((behind * 5) % 1 - 0.5) < 0.17
            on = where[body]
            rgb[on] = np.where(dots[body, None], c["cream"], c["cherry"]) * shine[body, None]
            rgb[where[behind < 0.13]] = c["bridle"] * 0.4 + c["cream"] * 0.6
            strand = ((behind * 7 + 1.5 * st["run"] + wild) % 1) < 0.5
            on = mane & strand
            rgb[where[on]] += c["cream"] * ((1.75 - behind[on]) * (0.35 + 0.65 * h.level) * shine[on])[:, None]
        st["hoof"] = [p + beats for p in st["hoof"]]
        for j, sign in enumerate((-1, 1)):              # kick, one front leg; snare, the other
            p = st["hoof"][j]
            if p < 0.9 and act == 1:
                foot = 1.0 - 2.1 * min(1.0, p / 0.32)
                leg = g.post & (x * sign > 0) & (g.z > -0.2) & (y > foot) & (y < foot + 1.3)
                rgb[leg] = c["cherry"] * (1 - p / 0.95)
                hoofprint = leg & (y < foot + 0.35)
                rgb[hoofprint] = c["cream"] * (1 - p / 0.95)
            elif p < 0.7:
                clod = (y < -0.8) & (np.abs(np.abs(x - 0.1 * sign) - p * 1.3) < 0.16)
                rgb[clod] = c["cream"] * (1 - p / 0.75)
    else:
        st["hoof"] = [p + beats for p in st["hoof"]]

    # --- the hero: each note flicks a lock of the mane from the raised end, over the top and down
    if h.note:
        st["locks"].append([0.0, 1 if tilt > 0 else -1, 0.25 + 0.5 * h.pitch])
        st["locks"] = st["locks"][-7:]
    rgb *= max(0.0, s.light) * (1 - 0.25 * h.shine)
    keep = []
    for lock in st["locks"]:
        lock[0] += beats * 1.5
        p, way, size = lock
        if p < 2.2:
            keep.append(lock)
            path = np.where(st["roof"], (1 - x * way) / 2, np.where(x * way < -0.8, 1 + (1 - y) / 2, 9.0))
            path = path + 0.12 * (1 - g.z)
            tail = p - path
            lit = (tail > 0) & (tail < size + 0.25)
            rgb += c["cream"] * (lit * np.clip(1 - tail / (size + 0.3), 0, 1) * front)[:, None] * (min(1, 2.2 - p) * s.hero_light * (0.8 + 0.2 * h.level))
    st["locks"] = keep
    if h.on and not broken:                             # the neck, held as long as the note is
        way = 1 if tilt > 0 else -1
        neck = (x * way > 0.84) & (y > 0.35 - 0.6 * h.level) & (g.z > 0)
        rgb[neck] = c["cream"] * (h.level * s.hero_light)
    rgb *= min(1.0, 4 * f.energy)
