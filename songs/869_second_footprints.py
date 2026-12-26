"""A hermit in a dark cave, and the night he isn't alone. You never see anyone, only footprints: sole,
gap and heel, left then right, burning out behind each walker. One white pair goes round the front of the cave,
floor, wall, roof and wall, and every kick lights its old prints again while water drips down the walls. In the breakdown a violet pair starts far behind him and gains
on him, a little closer every few beats, until they fall in step side by side. At the drop dozens of pairs
pour down the walls and march round the floor, and the synth is the two of them, now giants, stamping
round the front. In the second drop the floor glows violet and the crowd crosses it as black prints.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I'm Not Alone (2019 Extended)", "artist": "Calvin Harris", "bpm": 128, "seconds": 251}
SWATCHES = {"white": "#fff6ea", "violet": "#7b1cff", "rose": "#ff1f8e", "deep": "#3200b4", "drip": "#1fb6ff"}
PER = 6  # prints to an edge


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    side = np.where(np.abs(x) >= np.abs(z), np.where(x < 0, 0, 2), np.where(z > 0, 1, 3))
    along = np.choose(side, [(z + 1) / 2, (x + 1) / 2, (1 - z) / 2, (1 - x) / 2])
    u = ((side + along) % 4).astype(np.float32)
    face = z > 0.6  # the side the crowd sees gets every strip, the rest only the outer ones
    floor, top = (y < -0.88) | face & (y < -0.6), (y > 0.88) | face & (y > 0.6)
    wall = ~floor & ~top
    # Left and right feet use the strips on either side of the middle of each edge
    lane = np.zeros(cube.n, bool)
    flat = np.maximum(np.abs(x), np.abs(z))
    for part in (floor, top):
        off = flat - np.abs(y)
        lane[part] = off[part] > np.median(off[part])
    lane[wall] = ((u[wall] + 0.5) % 1) > 0.5

    # A path round the front face: along the floor, up the right post, back over the top, down the left post
    ax, ay = np.abs(x), np.abs(y)
    v = np.choose(np.where(ay >= ax, np.where(y < 0, 0, 2), np.where(x > 0, 1, 3)),
                  [(x + 1) / 2, 1 + (y + 1) / 2, 2 + (1 - x) / 2, 3 + (1 - y) / 2]) % 4
    rim = np.maximum(ax, ay)
    outer = rim > np.median(rim[face])

    def prints(way, lane=lane):
        n = np.floor(way * PER).astype(int)
        part = way * PER - n
        sole = (np.abs(part - 0.40) < 0.27) | (np.abs(part - 0.86) < 0.075)
        return n, sole & (lane == (n % 2 == 0)), sole & (lane != (n % 2 == 0))

    ring, ring_on, ring_by = prints(u)
    down, down_on, down_by = prints((1 - y) / 2 * 0.999)
    path, path_on, path_by = prints(v, outer)
    big = v * 2  # a giant's stride is half an edge
    part = big % 1
    giant = (np.abs(part - 0.40) < 0.27) | (np.abs(part - 0.84) < 0.08)
    return {
        "hero": Hero("lead", 280, 1200), "score": Score(), "floor": floor, "top": top, "wall": wall,
        "ring": ring % (4 * PER), "ring_on": ring_on, "down": down, "down_on": down_on,
        "face": face, "path": path % (4 * PER), "path_on": path_on, "path_by": path_by, "ring_by": ring_by, "down_by": down_by, "h": (y + 1) / 2,
        "giant": np.where(face & giant, big.astype(int) % 8, -1), "lane": lane, "side": side,
        "reach": np.array([np.abs((u - k + 2) % 4 - 2) for k in range(4)]), "post": np.round(u).astype(int) % 4,
        "step": 0, "half": 0, "fresh": 0.0, "gap": 12.0, "company": 0.0, "leap": 0, "stamps": [], "drip": 9.0, "drip_at": 0, "since": 0.0,
    }


def render(f, rgb):
    g, c = f.state, f.colour
    h = g["hero"]
    s = g["score"].follow(f, h)
    ear, beats, storm = s.ear, f.dt / s.span, s.storm
    if not s.drops and (f.track or s.opened < 96):
        storm = 0.0  # nobody else yet, however loud it is
    if f.discontinuity:
        g["stamps"], g["gap"], g["company"] = [], 12.0, 0.0
    alive = min(1.0, 3 * f.energy)
    half = int(f.audio.beat * 2) % 2
    stepped = half != g["half"] and not f.freeze
    g["half"] = half
    g["fresh"] *= np.exp(-beats / 0.22)
    if stepped:
        g["step"] += -1 if f.reverse else 1
        g["fresh"] = 1.0
    step, laps = g["step"], 4 * PER
    press = 0.62 + 0.38 * g["fresh"]

    # --- the cave: a drop of water now and then ------------------------------------
    quiet = alive * (1 - storm)
    g["drip"] += beats
    if g["drip"] > 2.6 and stepped:
        g["drip"], g["drip_at"] = 0.0, 2 if g["drip_at"] == 1 else 1  # the two front walls take turns
    if quiet > 0.05 and g["drip"] < 2.4:
        here = g["post"] == g["drip_at"]
        fall = 1 - g["drip"] ** 2 / 1.6
        rgb += c["drip"] * ((g["wall"] & here & (np.abs(g["h"] - fall) < 0.08)) * quiet)[:, None]
        if fall < 0:  # it lands, and the puddle opens
            ripple = np.abs(g["reach"][g["drip_at"]] - 0.9 * (g["drip"] - 1.26)) < 0.045
            rgb += c["drip"] * ((g["floor"] & ripple) * quiet * (2.4 - g["drip"]) * 0.7)[:, None]

    # --- two walkers ------------------------------------------------------------------
    met = s.drops > 0
    calm = (1 - s.drive) * alive
    if calm > 0.5 and s.calm > 4:
        g["company"] += (1 - g["company"]) * (1 - np.exp(-beats / 3))
        g["gap"] = max(2.0, g["gap"] - beats / 4.5)
    if met:
        g["gap"] = 2.0
        g["company"] = max(g["company"], 0.9)
    pace = step // 2 if storm < 0.3 else step
    if storm < 0.98:
        # The path behind him goes cold slowly, slower with a beat under him, and each kick lights it all again
        far = 9 + int(round(7 * s.drive))
        lone = np.append(np.maximum(0.88 ** np.arange(far), 0.2 + 0.75 * ear.thump * s.drive), 0)
        lone[0] = 1.15
        wide = g["face"] & (g["path_on"] | g["path_by"])  # alone, a print is the whole width of the path
        walk = wide if g["gap"] > 3 else g["face"] & g["path_on"]
        old = (pace - g["path"]) % laps
        his = lone[np.minimum(old, far)] * walk
        old = (pace - int(round(g["gap"])) - g["path"]) % laps
        hers = lone[np.minimum(old, far)]
        if g["gap"] > 3:
            hers = hers * wide
        else:  # beside him now: the same steps on the other strips
            old = (pace - g["path"]) % laps
            hers = lone[np.minimum(old, far)] * (g["face"] & g["path_by"])
        glow = quiet * press * (0.95 + 0.4 * h.level) * s.hero_light
        rgb += c["white"] * (his * glow * 1.1)[:, None]
        rgb += (0.85 * c["violet"] + 0.15 * c["rose"]) * (hers * glow * g["company"] * 1.35)[:, None]

    # --- the crowd ----------------------------------------------------------------------
    if storm > 0.02:
        scene = s.scene % 4
        crew = np.stack((c["violet"], c["rose"], c["violet"], c["white"] * 0.8, c["deep"], c["rose"]))
        gone = np.array([1.0, 0.6, 0.0, 0.0])

        def march(n, on, by, now, every=3, trail=gone):
            """Pairs a few prints apart, two colours side by side. Each keeps its own as it goes."""
            old = (now - n) % every
            who = (n - now + old) // every
            return crew[(who + 3 * by) % 6] * (trail[np.minimum(old, 3)] * on)[:, None]

        poured = 1 + s.since * PER / 1.5  # how far down the walls the first of them are
        wall, wall_by = g["wall"] & (g["down_on"] | g["down_by"]), g["down_by"]
        ring, ring_by = g["ring_on"] | g["ring_by"], g["ring_by"]
        down = wall & (g["down"] <= poured)
        fall = g["down"] + 7 * g["post"]
        crowd = np.zeros_like(rgb)
        if s.drops > 1 and scene in (0, 3):
            # A lit floor, crossed by black prints
            wide = g["floor"] | g["top"] & (scene == 3)
            dark = ring & ((step - g["ring"]) % 4 < 2)
            crowd += c["violet"] * ((wide & ~dark) * (0.6 + 0.4 * ear.thump))[:, None]
            crowd += march(fall, down, wall_by, step)
        elif scene == 0:
            crowd += march(fall, down, wall_by, step)
            crowd += march(g["ring"], g["floor"] & ring, ring_by, step)
        elif scene == 1:  # two rings go opposite ways, and every other wall is climbed
            crowd += march(g["ring"], g["floor"] & ring, ring_by, step)
            crowd += march(laps - g["ring"], g["top"] & ring, ring_by, step, 4)
            crowd += march(PER - g["down"], wall & (g["post"] % 2 == (ear.beats // 8) % 2), wall_by, step)
        elif scene == 2:  # they crowd onto one side at a time, and stamp
            near = g["side"] == (1, 2, 1, 0)[(ear.beats // 4) % 4]  # the front every other bar
            now = (ring & (g["floor"] | g["top"]) | wall) & near
            crowd += crew[(g["ring"] + g["down"] + 3 * (ring_by | wall_by)) % 4] * (now * (0.35 + 0.75 * ear.thump))[:, None]
            crowd += march(g["ring"], g["floor"] & ring & ~near, ring_by, step, 4)
        else:  # out again, up the walls
            crowd += march(PER - g["down"] + 5 * g["post"], wall, wall_by, step)
            crowd += march(laps - g["ring"], g["floor"] & ring, ring_by, step)
        if s.since < 1.5:  # everyone lands at once
            land = ring & (g["floor"] | g["top"])
            crowd += (c["rose"] * 0.6 + c["violet"] * 0.6) * (land * np.exp(-s.since / 0.5))[:, None]
        rgb += crowd * (storm * (0.85 + 0.35 * g["fresh"]) * (1 - 0.25 * h.shine))
    rgb *= s.light

    # --- the synth: the two of them, stamping round the front ------------------------------
    if (h.note or s.drop) and storm > 0.3:
        g["leap"] += 1
        g["stamps"] = g["stamps"][-3:] + [[g["leap"] % 8, 0.0, g["leap"] % 2]]
    for one in g["stamps"]:
        one[1] += 0.0 if h.on and one is g["stamps"][-1] and one[1] > 0.12 else beats
        glow = np.exp(-one[1] / 0.4) * storm * s.hero_light * alive
        if glow < 0.03:
            continue
        foot = g["giant"] == one[0]
        pair = g["giant"] == (one[0] + 4) % 8
        rgb[foot] = np.maximum(rgb[foot], c["white"] * min(1.0, 1.25 * glow))
        rgb[pair] = np.maximum(rgb[pair], (0.8 * c["violet"] + 0.35 * c["rose"]) * min(1.0, 1.4 * glow))
    g["stamps"] = [one for one in g["stamps"] if one[1] < 1.6]
