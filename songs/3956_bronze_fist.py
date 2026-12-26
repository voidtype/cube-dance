"""Detroit's bronze fist, slung on cables inside the frame: one long blunt forearm that fills the bottom half
of the cube and is seen wherever the frame cuts it. Four ice blue cables hold it up from the top corners.

It sways with the bass, and every bass note runs up the arm into the knuckles. Before a chorus the cables
haul it back, tight and humming. On the drop it swings like a ram and punches out through the front face,
which rings with the blow, and it's hauled back for the next. Then it comes from the side, then as an
uppercut. The second drop has two fists that meet in the middle and throw sparks along the rails.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Put Your Hands Up 4 Detroit (Club Mix)", "artist": "Fedde le Grand", "bpm": 128, "seconds": 399}
SWATCHES = {"bronze": "#d86a12", "shade": "#5c1c04", "hot": "#ffdc9a", "ice": "#58c4ff", "deep": "#0c3a78"}
KNOBS = {"cables": Knob(1.0, 0, 1.5), "metal": Knob(1.0, 0.3, 1.4)}
PADS = {"punch": Pad("fire", "hot"), "haul": Pad("hold", "ice")}

ARM = 1.75     # metres from knuckles to elbow
OUT = 1.62     # how far the knuckles go: clean through the face
BACK = -0.75   # hauled all the way back


def setup(cube):
    p = Place(cube)
    x, y, z = cube.xyz.T
    post = np.abs(x) + np.abs(z) > 1.85  # posts and the corner pieces above and below them
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": p,
            "x": x.copy(), "y": y.copy(), "z": z.copy(), "post": post,
            "low": np.flatnonzero(y < -0.45), "high": np.flatnonzero(y > 0.45),
            "beat": 0.0, "blow": -1, "swing": 0.0, "q": 0.0, "haul": 0.0, "storm": 0.0,
            "hits": [], "notes": [], "pluck": 0.0, "two": False, "manual": 9.0}


def swing(u):
    """Where the knuckles are through one blow: out at 0, hauled back, then thrown."""
    if u < 0.10:
        return OUT
    if u < 0.60:
        v = (u - 0.10) / 0.50
        return OUT + (BACK - OUT) * v * v * (3 - 2 * v)
    v = (u - 0.60) / 0.40
    return BACK + (OUT - BACK) * v ** 3


def arm(q, high, head, light, c, notes, wide=1.0):
    """Light and colour of one forearm. ``q`` runs along it, ``high`` is depth below its top."""
    behind = head - q
    solid = np.clip(behind / 0.03, 0, 1) * np.clip((ARM * wide - behind) / 0.03, 0, 1) * np.clip(high / 0.03, 0, 1)
    plate = 0.22 + 0.78 * ((behind % 0.42) > 0.05)      # cast in bands, with dark seams
    blunt = np.clip((0.30 - behind) / 0.04, 0, 1)
    run = np.zeros_like(q)
    for age, power in notes:                            # a bass note runs from the elbow to the knuckles
        spot = ARM * wide * (1 - age / 0.75)
        run = np.maximum(run, power * np.clip(1.4 - np.abs(behind - spot) / 0.16, 0, 1))
    glow = np.clip(1 - behind / (ARM * wide), 0, 1)
    tone = c["shade"] + (c["bronze"] - c["shade"]) * (0.25 + 0.75 * glow)[:, None]
    hot = np.clip(0.85 * blunt * light + run, 0, 1)[:, None]
    tone = tone + (c["hot"] - tone) * hot
    return tone * (solid * plate * (0.45 + 0.35 * light + 0.5 * blunt + 0.5 * run))[:, None]


def render(f, rgb):
    st, k, c, a, dt = f.state, f.knob, f.colour, f.audio, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, span = s.ear, s.span
    x, y, z = st["x"], st["y"], st["z"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["hits"], st["notes"], st["storm"], st["haul"] = [], [], 0.0, 0.0
    beats = dt / span

    # A steady count of beats that starts again on the drop
    st["beat"] += beats
    st["beat"] += 0.15 * ((a.beat - st["beat"] + 0.5) % 1.0 - 0.5)
    if s.drop:
        st["beat"], st["blow"], st["storm"] = 0.0, -1, 1.0
    beat = max(0.0, st["beat"])
    st["storm"] += ((s.storm > 0.5) - st["storm"]) * (1 - np.exp(-beats / 1.5))
    fighting = st["storm"] > 0.5

    if h.note and h.level > 0.3:
        st["notes"] = st["notes"][-3:] + [[0.0, min(1.0, 0.5 + 0.6 * h.level)]]
        st["pluck"] = 1.0
    for n in st["notes"]:
        n[0] += beats
    st["notes"] = [n for n in st["notes"] if n[0] < 0.9]
    st["pluck"] *= np.exp(-beats / 0.5)

    # What sort of blow: front, side, uppercut, or two fists. The second drop opens with two.
    song = f.track
    if s.drop:                                          # mixed in late, the first drop heard is the big one too
        late = s.drops == 1 and getattr(song, "duration", 0) and (song.elapsed or 0) > 0.35 * song.duration
        st["two"] = s.drops % 2 == 0 or bool(late)
    kind = (s.scene + 3 * st["two"]) % 4 if fighting else 0
    every = 2.0 if fighting and s.scene % 4 == 3 else 4.0

    # --- where the arm is ----------------------------------------------------------
    pull = max(float(np.clip(1 - s.togo / 16, 0, 1)), 0.75 * min(1.0, s.calm / 8), float(f.pad["haul"].held))
    st["haul"] += ((0.0 if fighting else pull) - st["haul"]) * (1 - np.exp(-beats / 1.0))
    haul = st["haul"]
    st["manual"] += beats
    if f.pad["punch"].pressed:
        st["manual"] = 0.0
        st["hits"] = st["hits"][-3:] + [[0.0, kind]]
    sway = 0.55 + 0.42 * np.sin(np.pi * beat / 4) + 0.10 * st["pluck"]
    if fighting:
        q = swing(beat / every % 1.0)
        blow = int(beat // every)
        if blow != st["blow"]:
            st["blow"] = blow
            st["hits"] = st["hits"][-3:] + [[0.0, kind]]
        st["q"] = q
    else:
        to = sway + (BACK - sway) * haul
        st["q"] += (to - st["q"]) * (1 - np.exp(-beats / 0.35))
        q = st["q"]
        if st["manual"] < 4:
            q = swing(st["manual"] / 4)

    along = x if kind == 1 else z
    top = -0.45
    depth = y - 0.45 if kind == 2 else top - y    # an uppercut takes the top half
    some = st["high" if kind == 2 else "low"]           # the only lights the arm can reach
    metal = k["metal"] * alive
    power = st["storm"]
    if kind == 3:                                       # two fists, one from the front and one from the back
        meet = (q - OUT) * 0.62                         # they touch in the middle as the blow lands
        body = arm(z[some], depth[some], meet - 0.02, power, c, st["notes"], 0.75)
        body += arm(-z[some], depth[some], meet - 0.02, power, c, st["notes"], 0.75)
    else:
        body = arm(along[some], depth[some], q, power, c, st["notes"])
    quiet = 0.85 if s.opened < 32 and not s.drops else 1.05
    rgb[some] += body * metal * (1.3 if fighting else quiet + 0.3 * ear.thump * s.drive)

    # --- the cables ------------------------------------------------------------------
    # Down the posts from the top corners to the arm, thin, with the hum running along them
    line = st["post"] & (y > top + 0.05) if kind != 2 else st["post"] & (y < 0.40)
    hum = np.square(np.sin(np.pi * (3 * y - (0.35 + 0.9 * haul) * f.t / span)))
    core = np.abs(np.abs(x) - np.abs(z)) > 0.24         # only the outer strands, so they stay thin
    tight = 0.14 + 0.25 * st["pluck"] * (1 - haul) + 0.75 * haul
    strand = line * core * (0.25 + 0.75 * hum ** 2) * tight * (1 - 0.45 * power)
    rgb += (c["deep"] + (c["ice"] - c["deep"]) * min(1.0, 0.35 + haul))[None] * (strand * k["cables"] * alive)[:, None]
    if haul > 0.02:                                     # and back along the top rails to the winch
        rail = (y > 1.2) & (np.abs(x) > 0.9) & ~st["post"]
        dash = ((z * 2.2 + 0.5 * f.t / span) % 1.0) < 0.35
        rgb += c["ice"] * (rail * dash * 0.55 * haul * k["cables"] * alive)[:, None]

    rgb *= s.light

    # --- the blow --------------------------------------------------------------------
    for hit in st["hits"]:
        hit[0] += beats
        age, how = hit
        if how == 3:                                    # sparks fly both ways along all four rails
            far = np.abs(z)
            face = np.abs(np.abs(x) - 1.15) < 0.3
            reach = 1.5 * (1 - np.exp(-age / 0.5))
            ring = np.clip(1.4 - np.abs(far - reach) / 0.13, 0, 1) * face
            ring = ring * (0.4 + 0.6 * (st["at"].grain > 0.35))
        else:                                           # the face it came through rings like a bell
            face = (x if how == 1 else z) > 0.90
            side = z if how == 1 else x
            floor = y - 1.15 if how == 2 else y + 1.15
            far = np.hypot(side, floor)
            reach = 0.25 + 2.7 * (1 - np.exp(-age / 0.8))
            ring = np.clip(1.4 - np.abs(far - reach) / 0.17, 0, 1) * face
            ring = np.maximum(ring, 0.45 * np.clip(1.4 - np.abs(far - reach + 0.62) / 0.10, 0, 1) * face)
        fade = np.exp(-age / 1.1) * alive
        tone = c["bronze"] + (c["hot"] - c["bronze"]) * np.exp(-age / 0.7)
        rgb += tone * (ring * fade * 1.4 * s.hero_light)[:, None]
    st["hits"] = [v for v in st["hits"] if v[0] < 3.6]

    # The knuckles stay on top, and are the last thing to go dark
    if kind != 3:
        behind = q - along
        fist = np.clip(behind / 0.03, 0, 1) * np.clip((0.30 - behind) / 0.03, 0, 1) * (depth > 0)
        rgb += c["hot"] * (fist * (0.10 + 0.75 * h.level * h.shine) * metal * s.hero_light)[:, None]
    f.light("punch", c["hot"], 0.3 + 0.7 * power)
