"""A dipstick pulled at midnight. A steel line is drawn up a front post, wiped and slid home, and each
time it comes out wetter: a blue-black gloss with a violet sheen, and the level in the frame climbs with it.
On the drop the stick is spat through the roof and thick glossy slabs heave up after it, a third of the
cube per kick, edged in acid violet. The growl swells the slabs, and every snare spits the sticks again.
The second drop comes as jaws, from the roof and the floor at once."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Level Midnight", "artist": "Eptic", "bpm": 128.0, "seconds": 232}
SWATCHES = {"oil": "#1a10b8", "acid": "#9a1cff", "sick": "#ff2be0", "steel": "#dfeaff"}


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.up, at.z))
    post = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    which = np.where(z > 0, np.where(x < 0, 0, 1), np.where(x > 0, 2, 3))
    sticks = [np.flatnonzero(post & (which == k)) for k in range(4)]
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "z": z, "sticks": sticks,
        "post": post.astype(np.float32), "front": np.where(z > 0.7, 1.0, np.where(z > -0.7, 0.34, 0.16)).astype(np.float32),
        "roof": np.flatnonzero((y > 0.88) & (z > 0.7)), "sin2": np.sin(2.4 * x), "cos2": np.cos(2.4 * x),
        "marks": (((np.abs(y - 0.40) < 0.035) | (np.abs(y - 0.72) < 0.035)) & post | (y > 0.88) & (z > 0.7)).astype(np.float32),
        "clock": 0.0, "heave": 0.0, "push": 0.0, "level": 0.1, "roll": 0.0, "slosh": 0.0, "wet": np.full(4, 0.1),
        "bolts": [], "mix": 0.0, "side": 0,
    }


def smooth(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, front = m["x"], m["y"], m["front"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["bolts"].clear()
        m["push"], m["mix"], m["level"] = 0.0, 0.0, 0.1
    m["clock"] += beats
    m["slosh"] += beats * (0.5 + ear.rumble)
    m["push"] = 1.0 if ear.kick else m["push"] * float(np.exp(-beats / 0.33))
    m["mix"] += (float(smooth((s.storm - 0.55) / 0.3)) - m["mix"]) * (1 - float(np.exp(-beats / 0.5)))
    if s.drop:
        m["mix"], m["clock"], m["heave"] = 1.0, 0.0, 0.0
        m["bolts"] = [[0.0, k, 1.6] for k in range(4)]
    big, calm = m["mix"], 1 - m["mix"]
    oil, acid, sick, steel = light = np.zeros((4, len(y)), np.float32)

    # Before the drop: the level rises, and a stick goes in and out of it
    if calm > 0.02:
        goal = (0.40 if s.drops else 0.14 + 0.26 * min(1.0, s.opened / 48)) + 0.22 * ear.lift
        m["level"] += (goal - m["level"]) * (1 - float(np.exp(-beats / 5)))
        busy, w = s.drive, 1.6 * m["slosh"]
        # The kick tips the whole pool, left and then right
        surface = m["level"] + 0.05 * float(np.cos(w)) * m["sin2"] + (0.05 * float(np.sin(w))) * m["cos2"]
        surface += (0.18 * ear.thump * busy * (1 if ear.beats % 2 else -1)) * x
        deep = surface - y
        body = np.clip(deep * 14, 0, 1) * front
        sheen = np.square(np.sin(9 * y + 2.2 * x - 0.9 * m["slosh"]))
        oil += body * ((0.24 + 0.22 * ear.rumble) * calm * alive)
        acid += body * sheen * ((0.10 + 0.35 * ear.rumble * busy) * calm * alive)
        acid += np.clip(1.6 - np.abs(deep) / 0.035, 0, 1) * front * ((0.55 + 0.4 * ear.thump) * calm * alive)
        # The low mark, the high mark and the roof flash on the snare
        sick += m["marks"] * front * (ear.crack * busy * calm * alive)

        pace = 8.0 if busy < 0.5 else 4.0
        for k in range(4 if busy > 0.5 else 2):
            if s.opened < 16 and k != 0 and not s.drops:
                continue
            turn = ((m["clock"] / pace + 0.5 * (k % 2)) % 1.0) * 8
            up = float(smooth(turn / 4) if turn < 6 else 1 - smooth((turn - 6) / 2))
            if turn < 1:
                m["wet"][k] = min(0.95, m["level"] + 0.22)
            idx = m["sticks"][k]
            high = y[idx]
            place = high + (1 - up)  # where on the stick this light is
            shown = (place <= 1.0).astype(np.float32)
            wiper = 1.0 - (turn - 4.6) / 1.4
            wet = place < m["wet"][k]
            if 4.6 < turn:
                wet = wet & (high < wiper)
            part = shown * ((1.0 if k < 2 else 0.14) * alive * calm)
            tip = np.clip(1.6 - np.abs(place - 1) / 0.035, 0, 1) * (up > 0.03)
            if 4.6 < turn < 6:
                tip = np.maximum(tip, np.clip(1.6 - np.abs(high - wiper) / 0.05, 0, 1))
            light[:, idx] *= 1 - 0.85 * shown
            steel[idx] += part * ~wet * 0.6 + tip * (alive * calm)
            acid[idx] += part * wet * (0.35 + 0.45 * np.sin(24 * place) ** 2)
            oil[idx] += part * wet * 0.35

    # The drop: slabs heave up, a third of the frame at a time
    if big > 0.02:
        m["heave"] += beats * (0.10 + 0.95 * m["push"] + 0.12 * h.level)
        m["roll"] += beats / 16
        second = s.drops >= 2
        scene = (s.scene + (2 if second else 0)) % 4
        if scene == 0:  # leaning a little, so one is always across the roof or the floor
            q = 1.5 * y + 0.38 * x
        elif scene == 1:  # tipping from side to side
            q = 1.4 * y + (0.25 + 0.45 * float(np.sin(2 * np.pi * m["roll"]))) * x
        elif scene == 2:  # jaws, from the roof and the floor
            q = 0.42 * np.abs(x) - 1.6 * np.abs(2 * y - 1)
        else:  # out of the middle, swallowing the posts whole
            q = 0.95 * np.abs(x) + 0.6 * y
        phase = (q - m["heave"]) % 1.0
        thick = 0.23 + 0.11 * h.level + 0.04 * m["push"]
        power = big * alive * front
        slab = (phase < thick) * power
        lip = np.clip(1.7 - np.minimum(np.minimum(phase, 1 - phase), np.abs(phase - thick)) / 0.036, 0, 1) * power
        gleam = np.clip(1.4 - np.abs(phase / thick - 0.5 - 0.35 * np.sin(5 * x + 0.8 * m["slosh"])) / 0.12, 0, 1) * slab
        oil += slab * (0.40 + 0.45 * h.level)
        hot = lip * (0.75 + 0.45 * h.level) + gleam * (0.55 * h.level)
        hue = 0.35 + 0.65 * h.pitch if second else 0.75 * h.pitch
        acid += hot * (1 - hue)
        sick += hot * hue
        if ear.snap and s.since > 0.7 and (not m["bolts"] or m["bolts"][-1][0] > 0.4):
            m["side"] ^= 1
            m["bolts"] += [[0.0, m["side"], 1.0], [0.0, 2 + m["side"], 0.3]]
            if second:
                m["bolts"].append([0.0, 1 - m["side"], 1.0])

    light *= s.light

    # The stick, spat out through the roof
    m["bolts"] = [b for b in m["bolts"] if b[0] < 1.3]
    for bolt in m["bolts"]:
        bolt[0] += beats
        head, post = bolt[0] * 3.4, bolt[1]
        behind = head - y[m["sticks"][post]]
        ray = np.clip(behind * 12, 0, 1) * np.clip((0.75 - behind) * 5, 0, 1)
        spots = [(m["sticks"][post], ray)]
        if head > 1 and post < 2:  # and what it knocks along the roof
            gap = np.abs(x[m["roof"]] - (2 * post - 1)) - (head - 1) * 1.1
            spots.append((m["roof"], np.clip(1.5 - np.abs(gap) / 0.16, 0, 1) * float(np.exp(1 - head))))
        for idx, ray in spots:
            light[:, idx] *= 1 - 0.8 * ray
            steel[idx] += ray * (bolt[2] * alive * s.hero_light)
    tint = np.stack([c["oil"], c["acid"], c["sick"], c["steel"]])
    np.minimum(light.T @ tint, 1.5, out=rgb)
