"""The steamed-up window of a noodle bar at night. The frame is soft milky grey, and one fingertip, jumping and squiggling
with the wobbly bass, rubs it clear: hot pink and jade neon shows behind until the fog creeps back. In the breakdown
two fingertips draw towards each other. The drop is a whole forearm: a slanted wet edge wipes the front clean in one swoop,
then every backbeat wipes it again from another side while kicks make the neon surge and beads of water run
down the posts. Behind the glass the signs change every eight bars, and after the second drop two arms wipe at once."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Misty Digit (Original Mix)", "artist": "Opiuo", "bpm": 120.0, "seconds": 243}
SWATCHES = {"fog": "#aab6c4", "pink": "#ff1474", "jade": "#00e07a", "wet": "#e8f6ff"}
WAYS = np.array([(1, .35), (-.3, -1), (-1, .35), (.3, 1), (1, -.6), (-1, -.6)], np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z, grain = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z, at.grain))
    side = (z + 1) / 2                                     # depth: 1 at the front, 0 at the back
    # four sets of neon signs. True is pink, False is jade; the second mask is where there is a tube at all
    flat = np.abs(y) > 0.75
    signs = [(~flat, np.ones(at.n, bool)),
             ((np.floor((x + y + z) * 2.2) % 2 == 0), np.ones(at.n, bool)),
             (x < 0, (np.floor((np.where(flat, x, y) + 1) * 3.5) % 2 == 0)),
             (np.sin(5 * x + 4 * y) > 0, np.ones(at.n, bool))]
    milk = 0.6 + 0.4 * np.sin(2.1 * x + 1.3 * y) * np.sin(1.7 * y - 2.3 * z + 1)
    return {"hero": Hero("bass"), "score": Score(), "x": x, "y": y, "depth": side, "post": at.post,
            "front": (z > 0.7), "signs": [(a.astype(np.float32), b.astype(np.float32)) for a, b in signs],
            "milk": milk.astype(np.float32), "clear": np.zeros(at.n, np.float32), "lane": at.lane.astype(np.float32),
            "q": 0.10, "goal": 0.35, "dir": 1, "beat": 0, "wipes": [], "count": 0, "surge": 0.0, "drip": 0.0,
            "wobble": 0.0, "touch": 0.0, "bass": 0.0, "mist": 1.0}


def _spot(q, wiggle):
    """A place on the front window's frame, q laps round from the bottom left, pushed in and out by the squiggle."""
    side, u = divmod((q % 1.0) * 4, 1.0)
    u, v = 2 * u - 1, 0.88 + 0.12 * wiggle
    return ((u, -v), (v, u), (-u, v), (-v, -u))[int(side)]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, clear, front = s.ear, st["x"], st["y"], st["clear"], st["front"]
    beats = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * float(f.energy))
    if f.discontinuity:
        clear[:] = 0
        st["wipes"] = []
    full = float(max(s.storm, 0.85 * s.drive))
    st["bass"] += (h.level - st["bass"]) * (1 - np.exp(-beats / 0.12))
    bass = float(st["bass"])

    # --- the fog creeps back, quicker in the thick of it so there's always something to wipe
    clear *= float(np.exp(-beats / (4.5 - 2.4 * full)))

    # --- the fingertip: each bass note sends it off to a new place, squiggling as it goes
    if h.note:
        st["touch"] = 1.0
        st["count"] += 1
        if st["count"] % 5 == 0:
            st["dir"] *= -1
        st["goal"] = st["q"] + st["dir"] * (0.10 + 0.13 * float(h.pitch))
    elif ear.beat:
        st["goal"] += 0.06 * st["dir"]
    st["touch"] *= float(np.exp(-beats / 0.8))
    st["q"] += (st["goal"] - st["q"]) * float(1 - np.exp(-beats / 0.35)) + way * beats * 0.035 * st["dir"]
    st["wobble"] += beats * (0.9 + 1.1 * bass)
    wiggle = float(np.sin(TAU * st["wobble"]))
    tips = [st["q"]]
    if s.drive < 0.5 and s.drops or s.storm > 0.5 and s.scene % 4 == 2:
        tips.append(0.75 - st["q"])                        # its mirror image: two fingers meet and part
    size = 0.26 + 0.10 * bass + 0.05 * full
    tip = np.zeros_like(x)
    for q in tips:
        px, py = _spot(q + 0.02 * wiggle, wiggle)
        np.maximum(tip, np.clip((size - np.sqrt(np.square(x - px) + np.square(y - py))) * 9, 0, 1), out=tip)
    tip *= front
    np.maximum(clear, tip * min(1.0, 0.3 + alive), out=clear)

    # --- the forearm. Each backbeat wipes the whole window from another side.
    beat = ear.beats
    if s.drop:
        st["wipes"] = [[-0.05, 0, 1.0]]
        st["beat"] = 0
    elif ear.beat and full > 0.5 and s.since > 1.5:
        st["beat"] += 1
        if st["beat"] % 2 == 0:
            k = st["beat"] // 2
            st["wipes"] = st["wipes"][-2:] + [[0.0, k % len(WAYS), 1.0]]
            if s.drops >= 2 and s.scene % 2 == 0:           # both arms, crossing
                st["wipes"].append([0.0, (k + 2) % 4, 1.0])
    edge = np.zeros_like(x)
    for one in st["wipes"]:
        one[0] += beats
        wx, wy = WAYS[one[1]]
        place = (x * wx + y * wy) / (abs(wx) + abs(wy)) + 0.25 * (1 - st["depth"])   # the back follows a moment later
        head = -1.35 + 2.9 * (1 - (1 - min(1.0, one[0] / 1.1)) ** 1.7)
        gone = head - place
        np.maximum(clear, ((gone > 0) & (gone < 0.65 + 0.4 * (one[0] < 0.4))) * (0.35 + 0.65 * st["depth"]), out=clear)
        if one[0] < 1.3:
            np.maximum(edge, np.clip(1.5 - np.abs(gone) / 0.10, 0, 1) * (0.25 + 0.75 * st["depth"]), out=edge)
    st["wipes"] = [w for w in st["wipes"] if w[0] < 1.4]

    # --- behind the glass: the signs. Kicks make them surge, the bass leans on pink, the gaps on jade.
    st["surge"] = 1.0 if ear.kick else st["surge"] * float(np.exp(-beats / 0.4))
    pink, tube = st["signs"][s.scene % 4 if s.drops else 0]
    if s.drops % 2 == 0 and s.drops:
        pink = 1 - pink
    glow = (0.50 + 0.30 * st["surge"] * full + 0.25 * st["touch"]) * alive
    seen = np.square(clear) * tube * glow
    a, b = seen * pink * (0.7 + 0.6 * bass), seen * (1 - pink) * (1.15 - 0.45 * bass)

    # --- the fog itself, thinner when the window's being wiped, thickening through a build
    build = float(np.clip(1 - s.togo / 16, 0, 1)) if s.togo < 90 else 0.0
    st["mist"] += (0.115 - 0.055 * full + 0.10 * build - st["mist"]) * float(1 - np.exp(-beats / 2)) if st["mist"] < 1 else -0.88
    mist = np.clip(1 - 1.4 * clear, 0, 1) * st["milk"] * (st["mist"] * alive * (0.45 + 0.55 * st["depth"]))

    # --- beads of water, running down the wet posts
    st["drip"] += way * beats * (0.10 + 0.22 * full)
    lane = st["lane"]
    down = (y * 0.5 + st["drip"] * (0.7 + 0.8 * lane) + lane * 7) % 1.0
    bead = np.clip(1 - down / 0.075, 0, 1) * st["post"] * (0.2 + 0.8 * st["depth"])
    wet = edge * 0.95 + bead * (0.30 + 0.45 * full) * alive * (0.25 + 0.75 * clear)
    # the skin of the fingertip shines at its rim
    wet += np.clip(1 - np.abs(tip - 0.5) * 2, 0, 1) * (0.5 + 0.4 * st["touch"]) * alive

    colours = np.stack([c["fog"], c["wet"]]).astype(np.float32)
    rgb += np.stack([mist, wet], 1) @ colours
    rgb *= float(s.light)
    tones = np.stack([c["pink"], c["jade"]]).astype(np.float32)
    rgb += (np.stack([a, b], 1) @ tones) * float(s.hero_light)
