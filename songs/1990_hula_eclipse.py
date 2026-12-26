"""A hula hoop eclipse. A black disc covers the sun, so the front is a dark hole with a few blood-red rays round
its rim and one gold diamond of light that jumps along it with the tune. A gold hoop circles the whole cube at
waist height, tipping and swinging as if somebody were inside it, and the bass drags it down to the knees.
Before a drop everything sinks into one thin hoop near the floor. On the drop it's kicked up overhead and comes
down as four, amber to blood orange, spinning at neck, waist, knee and floor, with a swing of the hips on every
kick. Later they lean into each other and cross, and the sun's rays come back in gold on the claps."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Sonnentanz - Sun Don't Shine / My Nu Leng Remix", "artist": "Klangkarussell, Will Heard, My Nu Leng", "bpm": 128, "seconds": 296}
SWATCHES = {"gold": "#ffb02e", "amber": "#ff8208", "orange": "#ff4a06", "blood": "#e01c06", "white": "#fff2cc"}
KNOBS = {"swing": Knob(1.0, 0.2, 1.8)}
PADS = {"kick up": Pad("fire", "gold"), "sun": Pad("hold", "amber")}
TONES = ("gold", "amber", "orange", "blood")
HOME = np.array([0.90, 0.62, 0.34, 0.07])  # neck, waist, knee, floor


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    rim = (np.arctan2(y, x) / TAU % 1).astype(np.float32)  # round the front, as the crowd sees it
    return {
        "tune": Hero("lead", 320, 900), "bass": Hero("bass"), "score": Score(),
        "x": x.astype(np.float32), "z": z.astype(np.float32), "h": ((y + 1) / 2).astype(np.float32),
        "around": g.around.astype(np.float32), "rim": rim, "front": (z > 0.68).astype(np.float32),
        # twelve rays, long and short by turns
        "ray": np.clip((0.20 - np.abs(rim * 12 % 1 - 0.5)) * 14, 0, 1).astype(np.float32),
        "which": np.floor(rim * 12).astype(int) % 2,
        "high": np.array([0.55, 0.55, 0.40, 0.40]), "show": np.array([0.0, 1.0, 0.0, 0.0]),
        "swing": 0.0, "spin": 0.0, "kick": 0.0, "clap": 0.0, "gem": 0.25, "gem_to": 0.25, "gem_lit": 0.0,
        "sink": 0.0, "claps": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    tune, bass = st["tune"], st["bass"]
    s = st["score"].follow(f, tune)
    ear, h = s.ear, st["h"]
    bass.hear(f.audio, ear, f.dt, s.span)
    beats = f.dt / s.span

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    if f.discontinuity:
        st.update(gem_lit=0.0, sink=0.0)
    alive = min(1.0, 3 * f.energy)
    drive = s.drive * alive
    storm = float(np.clip((s.storm - 0.62) / 0.25, 0, 1)) * alive
    hold = float(np.clip(1 - s.togo / 14, 0, 1)) if s.since > 4 else 0.0
    scene = s.scene % 4
    busy = max(drive, storm)

    # --- what the sounds do
    hit = ear.kick or s.drop
    st["kick"] = 1.0 if hit else st["kick"] * np.exp(-beats / 0.45)
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.45)
    st["claps"] += int(ear.snap)
    if tune.note:
        st["gem_to"] += (0.125 + 0.125 * (tune.pitch > 0.5)) * (1 if s.scene % 2 == 0 else -1)
        st["gem_lit"] = 1.0
    st["gem"] += (st["gem_to"] - st["gem"]) * (1 - np.exp(-beats / 0.12))
    st["gem_to"] += beats * 0.01
    ease("gem_lit", 0.45 * tune.level + 0.12, 0.3, 1.0)
    ease("sink", bass.level * busy, 0.15, 0.5)
    st["swing"] = (st["swing"] + beats * TAU * (0.22 + 0.10 * busy + 0.55 * st["kick"] * busy) * alive) % (TAU * 64)
    st["spin"] = (st["spin"] + beats * (0.12 + 0.20 * busy) * alive) % 64

    # --- where the hoops are
    high, show = st["high"], st["show"]
    if s.drop or f.pad["kick up"].pressed:
        high[:] = 1.02  # all of them overhead, then down one after another
        show[:] = 1.0
    if hold > 0:
        goal, want = np.full(4, 0.62 - 0.42 * hold), np.array([0.0, 1.0, 0.0, 0.0])
    elif storm > 0.5:
        goal, want = HOME.copy(), np.ones(4)
        if scene == 1:  # the two above and the two below change places
            goal = goal[[1, 0, 3, 2]] if ear.beats // 4 % 2 else goal
        elif scene == 2:  # drawn in to the waist by the bass, and let go
            goal = 0.5 + (goal - 0.5) * (1.05 - 0.55 * st["sink"])
        else:
            goal = goal - np.array([0.03, 0.10, 0.08, 0.0]) * st["sink"]
    elif drive > 0.5:
        goal, want = np.array([0.88, 0.60, 0.36, 0.08]) - np.array([0.0, 0.24, 0.16, 0.0]) * st["sink"], np.array([0.0, 1.0, 1.0, 0.0])
    else:
        goal, want = np.array([0.8, 0.55 + 0.10 * np.sin(0.4 * f.t), 0.36, 0.08]), np.array([0.0, 1.0, 0.0, 0.0])
    late = np.array([2.2, 1.3, 0.8, 0.5]) if s.since < 4 else np.full(4, 0.6)
    high += (goal - high) * (1 - np.exp(-beats / late))
    show += (want - show) * (1 - np.exp(-beats / 0.8))

    # --- the eclipse on the front: rays round a black disc
    rays = st["ray"] * st["front"]
    turn = st["which"] == st["claps"] % 2
    dark = (1 - storm) * (1 - 0.85 * hold)
    corona = rays * dark * (0.24 + 0.10 * np.sin(5 * TAU * st["rim"] + 0.5 * f.t) + 0.55 * st["kick"] * drive * turn)
    rgb += c["blood"] * (corona * alive)[:, None]
    late_sun = storm * st["clap"] * turn * (0.75 if s.drops >= 2 or scene == 3 else 0.0)
    late_sun = np.maximum(late_sun, float(f.pad["sun"].held))
    rgb += c["amber"] * (rays * late_sun * alive)[:, None]

    # --- the hoops
    lean = (0.07 + 0.05 * busy + 0.07 * st["kick"] * busy) * f.knob["swing"] * (1 - 0.6 * hold)
    if storm > 0.5 and scene == 3:
        lean *= 2.0
    thick = (0.036 + 0.026 * drive + 0.014 * storm) * (1 - 0.35 * hold)
    for i in range(4):
        if show[i] < 0.03:
            continue
        way = -1 if i % 2 and (scene in (1, 3) or s.drops >= 3) else 1
        at = way * st["swing"] + i * TAU / 4 * storm
        tip = lean * (0.5 if i in (0, 3) else 1.0)
        plane = high[i] + tip * (st["x"] * np.cos(at) + st["z"] * np.sin(at))
        off = np.abs(h - plane)
        # the ones at neck and floor lie along the rails, so they need to be deeper to show
        deep = thick + (0.030 if i in (0, 3) else 0.018) * storm
        ring = np.clip((deep - off) / 0.012 + 0.5, 0, 1)
        tail = (st["around"] * (2 if storm > 0.5 else 1) - way * st["spin"] - i * 0.27) % 1
        if way < 0:
            tail = 1 - tail
        bright = 0.30 + 0.85 * tail * tail + 0.30 * st["kick"] * busy
        if storm > 0.5 and i in (0, 3):
            bright = bright * (tail > 0.42)  # a hard gap in the neck and floor hoops shows them spin
        elif storm > 0.5:
            bright = bright + 0.40 * st["front"]  # waist and knee are always there on the front posts
        light = ring * bright * show[i] * alive * (0.75 + 0.45 * storm)
        rgb += c[TONES[i]] * np.minimum(light, 1.4)[:, None]
    rgb *= s.light

    # --- the diamond: the one place the sun gets past
    gap = np.abs((st["rim"] - st["gem"] + 0.5) % 1 - 0.5)
    size = 0.028 + 0.030 * st["gem_lit"]
    gem = np.clip((size - gap) * 60, 0, 1) * st["front"] * min(1.0, st["gem_lit"] * 1.3) * (1 - 0.35 * storm)
    flare = np.clip(1 - gap / (0.06 + 0.10 * st["gem_lit"]), 0, 1) ** 2 * st["front"] * st["gem_lit"] * 0.6
    show_gem = alive * s.hero_light * (1 - 0.5 * hold)
    rgb *= (1 - 0.9 * gem)[:, None]
    rgb += c["white"] * (gem * 1.2 * show_gem)[:, None] + c["gold"] * (flare * show_gem * (1 - 0.6 * storm))[:, None]
    f.light("kick up", c["gold"], 0.3 + 0.7 * st["kick"])
    f.light("sun", c["amber"], 0.3 + 0.7 * st["clap"])
