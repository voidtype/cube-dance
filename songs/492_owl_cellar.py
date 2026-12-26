"""A wrought-iron spiral stair down to a cellar club. Plum treads corkscrew round the frame and sink a step on every beat,
as if you were walking down for ever, with a thin iron handrail winding above them. Bass notes light the tread underfoot.
When the music is loud a second stair winds in between the first. On the drop the stair unwinds into one thick oxblood coil
that keeps turning, and a pair of owl-gold eyes opens on the floor in front of you. Their slit pupils follow the bass, they widen on
kicks and blink on snares. Later a second pair hangs from the ceiling, and then the whole front becomes one great eye. In the breakdown they watch you, half shut."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Lilith's Club", "artist": "Noisia", "bpm": 125.0, "seconds": 326}
SWATCHES = {"plum": "#a01884", "iron": "#7f86b8", "blood": "#c80014", "gold": "#ff8a00", "candle": "#ffa850"}
STEPS = 16


def setup(cube):
    at = Place(cube)
    x, y, z, around, up = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z, at.around, at.up))
    step = np.floor(around * STEPS)
    within = around * STEPS - step
    return {"hero": Hero("bass"), "score": Score(), "x": x, "y": y, "up": up, "around": around,
            "step": (step / STEPS).astype(np.float32), "gap": (np.abs(within - 0.5) < 0.43).astype(np.float32),
            "near": (0.16 + 0.84 * ((z + 1) / 2) ** 1.5).astype(np.float32), "front": (z > 0.72).astype(np.float32),
            "sink": 0.0, "goal": 0.0, "turn": 0.0, "stomp": 0.0, "bass": 0.0, "blink": 9.0, "look": 0.0, "open": 0.0,
            "unwind": 0.0, "foot": 0.0}


def eyes(x, dist, look, open_, wide=0.31, size=0.45):
    """Two eyes on a rail. dist is how far a light is from the rail, so tall lids need open_."""
    side = np.abs(x)
    lid = np.clip(1.0 - np.sqrt(np.square((side - 0.5) / wide) + np.square(dist / size)) / max(open_, 0.03), 0, 0.125) * 8
    slit = np.clip((np.abs(x - np.sign(x) * 0.5 - look) - 0.085) * 26, 0, 1)
    return lid, slit


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, up, around = s.ear, st["x"], st["y"], st["up"], st["around"]
    beats = 0.0 if f.freeze else float(f.dt / s.span)
    way = -1 if f.reverse else 1
    energy = float(f.energy)
    alive = min(1.0, 3 * energy)
    if f.discontinuity:
        st.update(stomp=0.0, blink=9.0)

    def ease(name, to, t):
        st[name] += (float(to) - st[name]) * float(1 - np.exp(-beats / t))
        return st[name]

    full = float(max(s.storm, 0.85 * s.drive * min(1.0, 0.45 + 0.9 * energy)))
    bass = ease("bass", h.level, 0.12)
    st["stomp"] = 1.0 if ear.kick else st["stomp"] * float(np.exp(-beats / 0.4))
    stomp = st["stomp"]
    st["foot"] = 1.0 if h.note else st["foot"] * float(np.exp(-beats / 0.6))
    if ear.snap and st["blink"] > 0.9:
        st["blink"] = 0.0
    st["blink"] += beats
    # --- walking down: a step a beat, eased like a footfall, and a slow slide when there's no beat
    if ear.beat and s.drive > 0.3:
        st["goal"] += way / STEPS
    else:
        st["goal"] += way * beats * (0.02 if s.drive > 0.3 else 0.04)
    ease("sink", st["goal"], 0.16)
    on_drop = s.storm if s.drops else 0.0
    coil = ease("unwind", 1.0 if on_drop > 0.4 else 0.0, 0.18 if on_drop > 0.4 else 3.0)

    # --- the stair
    stair = 1 - coil
    plum = np.zeros_like(x)
    iron = np.zeros_like(x)
    candle = np.zeros_like(x)
    if stair > 0.02:
        wind = 1.5
        place = (up * wind - st["step"] + st["sink"]) % 1.0
        deep = 0.14 + 0.05 * full + 0.05 * stomp * full
        tread = np.clip((deep - np.abs(place - 0.3)) * 30, 0, 1) * st["gap"]
        plum += tread * (0.45 + 0.25 * full + 0.45 * stomp * full)
        if full > 0.35:                                      # the second stair, wound in between
            other = (place + 0.5) % 1.0
            second = np.clip((0.12 + 0.05 * bass - np.abs(other - 0.3)) * 30, 0, 1) * st["gap"]
            plum += second * ((full - 0.35) * (0.65 + 0.7 * bass))
        # the tread underfoot: always one on the front, lit by each bass note
        foot = tread * st["front"] * (np.abs(st["step"] + 0.5 / STEPS - 0.25 - 0.09 * np.sin(TAU * st["sink"])) < 0.09)
        plum *= 1 - 0.85 * foot
        candle += foot * (0.35 + 0.65 * st["foot"])
        rail = (up * wind - around + st["sink"] + 0.02) % 1.0
        iron += np.clip(1.5 - np.abs(rail - 0.62) / 0.035, 0, 1) * (0.55 + 0.45 * float(np.exp(-st["blink"] / 0.4)) * full)
        plum *= stair
        iron *= stair
        candle *= stair

    # --- the coil it unwinds into: one thick band, slowly letting go, always turning
    blood = np.zeros_like(x)
    scene = (s.scene + s.drops - 1) % 4 if s.drops else 0
    st["turn"] += way * beats * (0.16 + 0.05 * bass) * (1 if scene % 2 == 0 else -1)
    if coil > 0.02:
        wind = 0.75 + 0.75 * (1 - coil) + (0.5 if scene == 2 else 0.0)
        band = (2 * around + (1 if scene % 2 == 0 else -1) * wind * up - st["turn"]) % 1.0
        thick = 0.17 + 0.06 * bass + 0.05 * stomp
        off = np.abs(band - 0.5)
        blood += np.clip((thick - off) * 16, 0, 1) * (coil * (0.80 + 0.30 * bass + 0.35 * stomp + 0.5 * float(np.exp(-s.since / 1.5))))
        # its two iron edges, which ring on the snare
        ring = float(np.exp(-st["blink"] / 0.35))
        iron += np.clip(1.4 - np.abs(off - thick - 0.035) / 0.018, 0, 1) * (coil * (0.12 + 0.75 * ring))

    # --- the eyes
    if st["blink"] < 0.8:
        lids = abs(st["blink"] / 0.4 - 0.25) if st["blink"] < 0.4 else 1.0
        lids = min(1.0, 0.15 + 1.1 * lids)
    else:
        lids = 1.0
    watching = 0.45 if s.drops and on_drop < 0.4 else 0.0    # half shut, in a breakdown
    start = min(1.0, s.since / 0.5) if s.drops else 0.0
    wide = (0.95 + 0.20 * stomp) * lids * start if on_drop > 0.4 else watching * (0.85 + 0.15 * float(np.sin(TAU * ear.beats / 32)))
    opened = ease("open", wide, 0.10 if on_drop > 0.4 else 1.0)
    look = ease("look", 0.10 * (2 * float(h.pitch) - 1) + 0.07 * float(np.sin(TAU * ear.beats / 8)), 0.35)
    if opened > 0.03:
        bright = min(1.0, 0.3 + opened) * (0.95 + 0.35 * stomp)
        if scene == 3 and on_drop > 0.4:                     # one great eye: lids along top and bottom, a pupil crossing
            lid = np.clip((1.12 * min(1.0, opened) - np.abs(x)) * 12, 0, 1) * (np.abs(y) > 0.72)
            slit = np.clip((np.abs(x - 4.5 * look) - 0.17) * 16, 0, 1)
            lid = np.maximum(lid, (np.abs(x) > 0.72) * np.clip((0.55 * opened - np.abs(y)) * 12, 0, 1))
        else:
            lid, slit = eyes(x, y + 1, look, opened)
            if scene in (1, 2) and on_drop > 0.4:            # another pair hangs from the ceiling, looking the other way
                a, b = eyes(x, 1 - y, -look, opened)
                slit = np.where(y > 0, b, slit)
                lid = np.maximum(lid, a)
        where = st["front"] + 0.25 * (1 - st["front"]) * (st["near"] < 0.45)
        # dark all round them, so nothing muddies the stare
        hush = 1 - np.minimum(1, lid * 3) * where
        hush *= 1 - 0.8 * min(1.0, opened) * st["front"] * (np.abs(y + 1) < 0.28) * (np.abs(x) < 0.86)
        plum *= hush
        blood *= hush
        iron *= hush
        candle *= hush
        gold = lid * slit * where * bright
    else:
        gold = np.zeros_like(x)

    near = st["near"] * alive
    world = np.stack([plum * near, iron * near, np.minimum(blood, 1.4) * near, candle * alive], 1)
    rgb += world @ np.stack([c["plum"], c["iron"], c["blood"], c["candle"]]).astype(np.float32)
    rgb *= float(s.light)
    rgb += (np.minimum(gold, 1.15) * (alive * float(s.hero_light)))[:, None] * c["gold"]
