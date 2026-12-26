"""A liner leaving the quay. The left post is the quay and the right one the ship, with its brass portholes
rocking on the swell. Each phrase the singer starts throws a paper streamer across the front, rose or cream,
and each kick runs down the paper like a tug on a string. The further the ship gets the longer and thinner
they stretch, and before the drop they part one by one. At the drop the last one snaps: the ends whip back
and curl round both posts, and a lit row of portholes across the top shrinks away into navy while its wake
rolls out to the sides and down. The second time there are two decks of them, sailing off to opposite sides.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Last Goodbye (feat. Celestine)", "artist": "Break", "bpm": 172, "seconds": 319}
SWATCHES = {"rose": "#ff3f74", "cream": "#ffdfa6", "navy": "#1230b8", "brass": "#ffa42e"}


def _clear(s):
    s["paid"][:], s["cut"][:], s["whole"][:] = 0.0, 9.0, False
    s.update(threw=9.0, swell=0.0, far=0.0, tugs=[], wake=[], whip=99.0, wave=0.5, curl=0.0, twist=0.0,
             sail=0.0, wink=0, before=0)


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    s = {"score": Score(), "hero": Hero("voice", 280, 1100), "x": x, "y": y, "z": z}
    # Every strip that runs from the quay to the ship is one streamer
    lines = []
    for run in cube.runs:
        idx = np.arange(cube.n)[run]
        if cube.rails[idx].all() and np.ptp(x[idx]) > 1.0:
            idx = idx[np.argsort(x[idx])]
            u = (x[idx] - x[idx[0]]) / (x[idx[-1]] - x[idx[0]])
            lines.append((z[idx[0]] < 0, cube.rng.random(), idx, u))
    lines.sort(key=lambda one: one[:2])  # the front ones are thrown first
    s["lines"] = [(idx, u, 0.30 if back else 1.0) for back, _, idx, u in lines]
    many = len(lines)
    s["paid"], s["cut"], s["whole"] = np.zeros(many), np.full(many, 9.0), np.zeros(many, bool)
    s["break"] = 0.3 + 0.4 * cube.rng.random(many)
    s["phase"] = cube.rng.random(many)
    s["order"] = cube.rng.permutation(many)
    # The two front posts with their corners, and how far round each light sits, for the curls
    s["posts"] = []
    for side in (-1, 1):
        p = np.flatnonzero((x * side > 0.66) & (z > 0.66))
        s["posts"].append((p, y[p], np.arctan2(z[p] - 0.86, x[p] - 0.86 * side) / (2 * np.pi)))
    s["decks"] = [np.flatnonzero((z > 0.66) & (y > 0.66)), np.flatnonzero((z > 0.66) & (y < -0.66))]
    # The wake: out from the middle of the top edge, down both posts and in along the bottom
    p = np.flatnonzero(z > 0.66)
    way = np.where(y[p] > 0.70, np.abs(x[p]), np.where(np.abs(x[p]) > 0.70, 1.86 - y[p], 3.6 - np.abs(x[p])))
    s["path"] = (p, way.astype(np.float32))
    s["sea"] = np.flatnonzero((y < -0.66) | ((z < -0.66) & (y > 0.66)))
    _clear(s)
    return s


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    voice = s["hero"]
    score = s["score"].follow(f, voice)
    ear, storm, sails = score.ear, score.storm, score.drops
    if f.discontinuity:
        _clear(s)
    beats = dt / score.span
    alive = 0.18 + 0.82 * min(1.0, 3 * f.energy)
    s["swell"] = (s["swell"] + beats / 16) % 1000
    s["threw"] += beats
    s["whip"] += beats
    paid, cut, whole = s["paid"], s["cut"], s["whole"]
    many = len(paid)
    sailing = storm > 0.45 and score.since < 900

    # --- how far off the ship is: a little further with every bar, and further still before a drop
    away = min(0.55, score.opened / 400)
    parting = np.clip(1 - score.togo / 32, 0, 1) if score.togo < 32 else 0.0
    s["far"] += (max(away, parting) - s["far"]) * (1 - np.exp(-beats / 3))
    far = s["far"]

    if score.drop:
        cut[whole] = 0.0
        paid[:7], cut[:7] = 1.0, 0.0  # the last one takes its neighbours with it
        s["curl"] = 0.7
        whole[:] = False
        s["whip"], s["sail"], s["wake"] = 0.0, 0.0, [0.0]

    # --- thrown by the singer, or by the band when nobody sings
    loose = np.flatnonzero(~whole & (cut > 3))
    call = voice.note and s["threw"] > 1.0 or s["threw"] > 6.0
    if call and not sailing and parting < 0.4 and f.energy > 0.04 and len(loose) and whole.sum() < 11:
        k = loose[0]
        whole[k], paid[k], cut[k] = True, 0.0, 9.0
        s["threw"] = 0.0
    paid[whole] = np.minimum(1, paid[whole] + beats * 0.55)
    cut += beats
    if parting > 0.4:  # they go one by one until a single one is left
        left = max(1, int(np.ceil(11 * (1 - parting) / 0.6)))
        for k in s["order"][whole[s["order"]]][left:]:
            whole[k], cut[k] = False, 0.0

    # --- the paper
    if ear.beat:
        s["tugs"] = s["tugs"][-2:] + [0.0]
    s["tugs"] = [t + beats * 0.8 for t in s["tugs"] if t < 1.2]
    thin = -1.05 + 1.65 * far  # how much of the twist is seen edge on
    for k in np.flatnonzero(whole | (cut < 1.6)):
        idx, u, much = s["lines"][k]
        paper = np.sin(2 * np.pi * ((3.4 - 1.8 * far) * u + s["phase"][k] - 1.5 * s["swell"])) > thin
        light = paper * (0.42 + 0.35 * voice.shine * voice.level)
        if whole[k]:
            head = 1 - paid[k]  # it flies from the ship to the quay
            light = light * (u > head)
            if paid[k] < 1:
                light = light + 1.2 * np.clip(1.5 - np.abs(u - head) / 0.04, 0, 1)
            for t in s["tugs"]:
                light = light + 0.55 * score.drive * np.clip(1.5 - np.abs(u - t) / 0.05, 0, 1) * (u > head)
        else:  # snapped: both ends run home, hot at the tips
            gap = np.abs(u - s["break"][k]) - 0.75 * cut[k]
            light = np.maximum(light, 0.85 * np.exp(-cut[k] / 0.8)) * (gap > 0) + 1.3 * np.clip(1.6 - np.abs(gap) / 0.06, 0, 1) * (cut[k] < 1.2)
        rgb[idx] += (c["rose"] if k % 5 < 3 else c["cream"]) * (light * much * alive)[:, None]

    # --- the ship alongside: brass portholes up the right post, rocking, smaller as it leaves
    dock = (1 - storm) * alive
    quay, ship = s["posts"]
    if dock > 0.02:
        p, y, _ = ship
        rock = 0.09 * np.sin(2 * np.pi * s["swell"])
        row = (y + rock) / 0.40
        hole = np.abs(row - np.round(row)) * 0.40
        size = 0.085 - 0.045 * far
        lit = np.clip((size - hole) / 0.02, 0, 1) * (np.abs(y) < 0.98)
        lit = lit * np.where(np.round(row) == s["wink"] % 5 - 2, 1 - 0.8 * ear.crack, 1.0)
        rgb[p] += c["brass"] * (lit * (0.85 - 0.35 * far) * dock)[:, None]
        rgb[p] += c["navy"] * ((1 - lit) * 0.20 * (1 - 0.6 * far) * dock)[:, None]
        s["wink"] += ear.snap
    # the sea under it, only a little of it
    q = s["sea"]
    roll = np.sin(3.0 * s["x"][q] + 2.0 * s["z"][q] - 2 * np.pi * 2 * s["swell"]) > 0.72
    rgb[q] += c["navy"] * (roll * (0.35 + 0.25 * ear.rumble) * alive)[:, None]

    # --- sailing: the curls, the wake and the row of lights going away
    s["curl"] += ((1.0 if sailing else 0.0) - s["curl"]) * (1 - np.exp(-beats / (0.7 if sailing else 4)))
    if s["curl"] > 0.02:
        s["twist"] = (s["twist"] + beats * (0.22 + 0.5 * ear.crack)) % 1000
        reach = -1 + 2.2 * min(1.0, s["whip"] / 1.5)  # the ends come down the posts
        for (p, y, turn), tone, way in ((quay, c["rose"], 1), (ship, c["cream"], -1)):
            coil = (1.25 * y * (1 + 0.25 * ear.thump) + way * (turn + s["twist"])) % 1.0
            coil = (coil < 0.42) * (-y < reach)
            rgb[p] += tone * (coil * 1.10 * s["curl"] * alive)[:, None]
    if storm > 0.05 and score.since < 900:
        s["sail"] += beats
        if ear.beat and ear.beats % 2 == 0:
            s["wake"] = s["wake"][-3:] + [0.0]
        s["wake"] = [w + beats * 0.55 for w in s["wake"] if w < 3.6]
        p, way = s["path"]
        foam = np.zeros(len(p), np.float32)
        for w in s["wake"]:
            foam = np.maximum(foam, np.clip(1.5 - np.abs(way - w) / 0.09, 0, 1) * (1 - w / 4.2))
        rgb[p] = rgb[p] * (1 - 0.8 * foam)[:, None] + (0.75 * c["navy"] + 0.25) * (foam * 1.1 * storm * alive)[:, None]
        # The row starts as wide as the cube and is a speck 32 beats later. Then the next deck
        gone = (s["sail"] % 32) / 32
        wide = 1.0 - 0.90 * gone**0.8
        decks = s["decks"] if sails >= 2 else s["decks"][:1]
        for i, p in enumerate(decks):
            to = (0.75, -0.75)[i] if sails >= 2 else 0.0
            u = (s["x"][p] - to * (1 - wide)) / wide  # its own length is always -1 to 1
            row = u * 4.0
            hole = np.abs(row - np.round(row))
            lit = (hole < 0.27) * (np.abs(row) < 4.4)
            chase = np.round(row) % 2 == ear.beats % 2
            lit = lit * np.where(chase, 0.70 + 0.45 * ear.thump, 0.55) * storm * alive
            rgb[p] = rgb[p] * (1 - 0.9 * np.minimum(1, lit))[:, None] + c["brass"] * (1.25 * lit)[:, None]

    rgb *= score.light

    # --- the voice: a handkerchief waved from the quay, and from both sides once it's sailing
    s["wave"] += (voice.pitch - s["wave"]) * (1 - np.exp(-beats / 0.4))
    show = voice.shine * min(1.0, 1.2 * voice.level) * score.hero_light * alive
    if show > 0.03:
        place = -0.55 + 1.25 * s["wave"] + 0.16 * np.sin(2 * np.pi * 8 * s["swell"])
        for (p, y, turn), much in ((quay, 1.0), (ship, storm)):
            if much < 0.05:
                continue
            cloth = np.clip(1.5 - np.abs(y - place - 0.10 * np.sin(2 * np.pi * turn)) / 0.12, 0, 1) * show * much
            rgb[p] = rgb[p] * (1 - cloth)[:, None] + (0.6 * c["cream"] + 0.4) * cloth[:, None]
    # One last streamer still shows in the dark before the drop
    if parting > 0.75 and not score.drop:
        for k in np.flatnonzero(whole)[:1]:
            idx, u, _ = s["lines"][k]
            taut = np.sin(2 * np.pi * (1.6 * u - 3 * s["swell"])) > 0.2
            rgb[idx] = np.maximum(rgb[idx], c["cream"] * (taut * 0.8 * score.hero_light)[:, None])
