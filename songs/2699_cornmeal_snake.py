"""A snake drawn in cornmeal by someone in a hurry. In the intro pale grains trickle on to black and draw
crossed lines, stars and curls on the front, stroke by stroke. Bare heels stamp and the grains jump. The flute
charms it: each note is a white-hot spot on both front posts, as high as it sounds. Just before the drop two
red eyes open in the dark. Then the drawing gets up: a thick scaly gold body races round the frame head first,
shedding grit, and every eight bars it stops to coil up the front posts, as high as the flute tells it to.
From the second drop there are two of them, going opposite ways.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Voodoo People (Pendulum Mix)", "artist": "The Prodigy", "bpm": 174, "seconds": 307}
SWATCHES = {"meal": "#ffe07a", "gold": "#ffb000", "rust": "#b32400", "eye": "#ff0008", "hot": "#fffbe0"}

# Corners: 1 and 5 are front bottom left and right, 3 and 7 front top. A closed way round, mostly the front.
WAY = (1, 3, 7, 5, 1, 3, 2, 6, 7, 5, 1)
BACK = (5, 7, 3, 1, 5, 7, 6, 2, 3, 1, 5)
LEGS = len(WAY) - 1


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    x, y, z = (getattr(at, k).astype(np.float32) for k in ("x", "y", "z"))
    front = z > 0.7
    # Angle round each post, for coils
    turn = np.arctan2(p[:, 2] - 1.15 * np.sign(p[:, 2]), (p[:, 0] - 1.15 * np.sign(p[:, 0])) * np.sign(p[:, 0])) / (2 * np.pi)
    outer = np.sort(np.abs(p), axis=1)[:, 1] > 1.15
    # The drawing: when each light on the front gets its grains, in strokes 0 to 8, and 99 for never
    when = np.full(cube.n, 99.0, np.float32)
    rough = at.grain < 0.72
    curl = (turn + 1.7 * y) % 1.0 < 0.34
    rail = front & (np.abs(y) > 0.7) & ~at.corner
    post = at.post & front
    low, left = y < 0, x < 0
    along = (x + 1) / 2
    for mask, start, way in ((rail & low & outer, 0, along), (post & left & curl, 2, (y + 1) / 2),
                             (post & ~left & curl, 3, (1 - y) / 2), (rail & ~low & outer, 5, 1 - along)):
        when[mask & rough] = start + way[mask & rough]
    for k, start in ((1, 1), (3, 4), (7, 6), (5, 7)):
        idx = cube.corner[k]
        when[idx] = start + at.grain[idx]
    # Scales: checks that swap between the inner and outer strips
    legs = []
    for way in (WAY, BACK):
        legs.append([])
        for i, (a, b) in enumerate(zip(way, way[1:])):
            idx, go = cube.route(a, b)
            scale = np.sin(2 * np.pi * (4 * go + 0.5 * outer[idx])) > -0.1
            legs[-1].append((idx, (i + go).astype(np.float32), scale))
    return {"hero": Hero("lead", 380, 950), "score": Score(), "n": cube.n, "y": y, "z": z, "x": x, "turn": turn.astype(np.float32),
            "front": front, "post": at.post, "lane": at.lane.astype(np.float32), "grain": at.grain, "when": when, "legs": legs,
            "stars": [np.concatenate((cube.corner[1], cube.corner[7])), np.concatenate((cube.corner[5], cube.corner[3]))],
            "tops": np.concatenate((cube.corner[3], cube.corner[7])), "floor": (y < -0.7) & (at.grain < 0.5),
            "dust": np.zeros(cube.n, np.float32), "drawn": 0.0, "head": 0.0, "rear": 0.0, "climb": 0.0, "snake": 0.0,
            "stamp": 9.0, "heel": 0.0, "foot": 0, "notes": [], "eyes": 0.0, "coil": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    y, z, grain, lane, dust = st["y"], st["z"], st["grain"], st["lane"], st["dust"]
    if f.discontinuity:
        dust[:] = 0
        st["notes"], st["drawn"], st["stamp"] = [], 0.0, 9.0
    alive = min(1.0, 3 * f.energy)
    busy = max(s.storm, s.drive)

    def ease(name, to, up, down=None):      # in beats
        st[name] += (to - st[name]) * (1 - float(np.exp(-beats / (up if to > st[name] else down or up))))

    if s.drop:
        st["snake"], st["head"], st["coil"], st["drawn"] = 1.0, 1.2, 0.0, 0.0
        dust[st["front"] & (grain < 0.6)] = 1.0
    ease("snake", float(s.drops > 0 and busy > 0.45), 1.0, 4.0)
    snake = st["snake"]
    dust *= float(np.exp(-beats / 2.6))

    # --- the drawing, stroke by stroke, then swept away and begun again ---
    st["drawn"] = (st["drawn"] + beats * (0.12 + 0.13 * s.drive)) % 22 if alive > 0.1 else st["drawn"]
    d = st["drawn"]
    if snake < 0.98:
        ago = d - st["when"]
        line = (ago > 0) * (ago < 12) * (0.34 + 0.2 * h.level)
        fresh = np.clip(1.2 - np.abs(ago - 0.06) / 0.16, 0, 1)
        rgb += c["meal"] * ((line + fresh) * (1 - snake) * alive)[:, None]
        # grains still falling from the fist
        fall = (y * 0.8 + 0.45 * f.t / s.span + 5 * lane) % 1.0
        rain = (fall < 0.09) * st["front"] * st["post"] * (lane < 0.7)
        rgb += c["gold"] * (0.7 * rain * (1 - snake) * alive)[:, None]

    # --- bare heels ---
    st["stamp"] += beats
    st["heel"] *= float(np.exp(-beats / 0.45))
    if (ear.kick or s.drop) and st["stamp"] > 0.4 and alive > 0.2:
        st["stamp"] = 0.0
    if ear.snap and busy > 0.4 and st["heel"] < 0.35:
        st["heel"] = 1.0
        st["foot"] ^= 1
    t = st["stamp"]
    if t < 1.5:                              # every strip throws its grains to a height of its own
        up = -1 + (0.7 + 1.9 * lane) * 4 * (t / 1.5) * (1 - t / 1.5)
        leap = np.clip(1.5 - np.abs(y - up) / 0.10, 0, 1) * st["post"] * np.where(z > 0, 1.0, 0.6)
        rgb += c["meal"] * (leap * (0.35 + 0.65 * busy) * (1 - 0.4 * t) * alive)[:, None]
        rgb += c["gold"] * (st["floor"] * (0.35 + 0.65 * busy) * float(np.exp(-t / 0.4)) * alive)[:, None]
    rgb[st["stars"][st["foot"]]] += c["gold"] * (st["heel"] * busy)

    # --- the snake: it races round the frame, or coils up the front posts to the flute ---
    ease("coil", float(s.scene % 2 == 1 and s.storm > 0.4), 1.0)
    coil = st["coil"]
    st["head"] += beats * (0.5 + 0.25 * h.level + 1.6 * float(np.exp(-s.since / 1.2)))
    ease("rear", 0.35 + 0.65 * h.pitch if h.on else 0.55, 0.5, 1.2)
    st["climb"] += beats * 0.45
    if snake > 0.02:
        body, scales, eyes = (np.zeros(st["n"], np.float32) for _ in range(3))
        run = snake * (1 - coil)
        if run > 0.02:
            long = 3.3
            for legs in st["legs"][:1 + (s.drops >= 2)]:
                head = st["head"] % LEGS
                for idx, along, scale in legs:
                    if (head - along[-1]) % LEGS > long and (head - along[0]) % LEGS > long:
                        continue
                    behind = (head - along) % LEGS
                    on = (behind < long) * np.clip((long - behind) / 1.2, 0.0, 1)
                    look = (behind > 0.10) * (behind < 0.26)
                    body[idx] = np.maximum(body[idx], on * run)
                    scales[idx] = np.maximum(scales[idx], on * scale * run)
                    eyes[idx] = np.maximum(eyes[idx], look * run)
        if coil > 0.02:
            tip = -1 + 2.0 * st["rear"]
            wound = (st["turn"] + 1.1 * y - st["climb"]) % 1.0
            on = st["post"] * (wound < 0.62) * np.clip((tip - y) * 9, 0, 1) * np.where(z > 0, 1.0, 0.45) * coil * snake
            body = np.maximum(body, on)
            scales = np.maximum(scales, on * (wound % 0.31 < 0.19))
            eyes = np.maximum(eyes, st["post"] * st["front"] * (np.abs(y - tip) < 0.09) * coil * snake)
            tail = st["front"] * (np.abs(y) > 0.72) * ((st["x"] * 2.0 * np.sign(y) - 2 * st["climb"]) % 1.0 < 0.45) * coil * snake
            body = np.maximum(body, 0.8 * tail)
        np.maximum(dust, body * (grain < 0.3), out=dust)
        rgb *= (1 - 0.8 * body)[:, None]
        rgb += c["rust"] * (0.75 * body * (1 - scales))[:, None]
        rgb += c["gold"] * (scales * (0.72 + 0.4 * ear.rumble))[:, None]
        rgb *= (1 - np.minimum(eyes, 1))[:, None]
        rgb += c["eye"] * (1.2 * eyes)[:, None]
    # what it leaves behind
    rgb += c["meal"] * (0.55 * dust * (0.5 + 0.5 * np.sin(9 * f.t + 40 * grain)) * alive)[:, None]

    rgb *= s.light
    # --- two eyes in the dark before a drop ---
    ease("eyes", float(s.togo < 7 and s.since > 20), 1.5, 0.3)
    if st["eyes"] > 0.02:
        rgb *= 1 - 0.7 * st["eyes"]
        rgb[st["tops"]] = rgb[st["tops"]] * (1 - st["eyes"]) + c["eye"] * (0.75 * st["eyes"])

    # --- the flute ---
    if h.note and alive > 0.2:
        st["notes"] = st["notes"][-4:] + [[0.0, h.pitch]]
    keep = []
    for one in st["notes"]:
        one[0] += beats * (0.35 if h.on and one is st["notes"][-1] else 1)
        if one[0] < 1.6:
            keep.append(one)
            spot = np.clip(2.0 - np.abs(y - (-0.75 + 1.65 * one[1])) / 0.075, 0, 1) * st["front"]
            glow = float(np.exp(-one[0] / 0.5)) * s.hero_light * alive
            rgb *= (1 - spot * glow)[:, None]
            rgb += c["hot"] * (1.1 * spot * glow)[:, None]
    st["notes"] = keep
    np.clip(rgb, 0, 1, out=rgb)
