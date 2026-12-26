"""An answering machine in a dark flat. One red light in the middle of the front top rail blinks once, then
twice, then three times: another message every bar. Two big tape reels fill the left and right halves
of the front, and until he presses play they only twitch a notch with each kick. Every syllable she sings
leaves the red light as a dash of tape, runs out both ways along the rail and down the front posts. The drop
is the button: the reels spin up, a second message comes back the other way in another colour and they all
talk over one another in lipstick, fuchsia and hurt orange. Later the tape rewinds, then the reels disagree."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "2. Woman Trouble (Remix)", "artist": "", "bpm": 128.02, "seconds": 423}
SWATCHES = {"lamp": "#ff0a08", "lipstick": "#d8063c", "fuchsia": "#ff18b4", "orange": "#ff6414", "blush": "#ffb09a"}
STEPS = 16   # samples of her voice kept for each beat
KEEP = 160


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    ax = np.abs(x)
    hi, lo, near = y > 0.78, y < -0.78, z > 0.78
    # How far the tape has run from the lamp: out along the top, down the posts, back along the floor
    run = np.where(hi, 1 + (1 - z), np.where(lo, 3 + (1 - z), np.where(z > 0, 2 - y, 4 - y)))
    run = np.where(hi & near, ax, np.where(lo & near, 4 - ax, run))
    run = np.where(hi & (z < -0.78), 4 - ax, np.where(lo & (z < -0.78), 6 - ax, run))
    left = x < 0
    angle = np.arctan2(y, np.where(left, x + 0.5, 0.5 - x)) / TAU  # mirrored, so equal turns are opposite ways
    return {
        "hero": Hero("voice", 280, 1200), "score": Score(), "run": run.astype(np.float32),
        "angle": angle.astype(np.float32), "left": left, "ax": ax, "face": near,
        "lamp_row": hi & near, "floor": lo & (near | (ax > 0.78)),
        "depth": np.where(near, 1.0, np.where(z > -0.78, 0.55, 0.15)).astype(np.float32),
        "tape": np.zeros(KEEP, np.float32), "part": 0.0, "clock": 0.0,
        "turn": np.zeros(2), "notch": 0.0, "speed": 0.0, "pulse": 0.0, "flare": 0.0, "busy": 0.0, "low": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["tape"][:] = 0
    st["busy"] += (s.drive - st["busy"]) * (1 - np.exp(-beats / 0.7))
    st["low"] += (ear.rumble - st["low"]) * (1 - np.exp(-beats / 0.12))
    busy = st["busy"]
    build = float(np.clip(1.25 - s.togo / 8, 0, 1)) if s.togo < 10 else 0.0
    playing = float(np.clip((s.storm - 0.35) / 0.45, 0, 1)) * (1 - build) if s.drops else 0.0
    st["clock"] += beats
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-beats / 0.40)
    st["flare"] = 1.0 if ear.snap and st["flare"] < 0.35 else st["flare"] * np.exp(-beats / 0.45)

    # --- the reels: a notch for each kick, or spinning once play is pressed
    mode = s.scene % 3 if s.drops else 0
    way = np.array([(1, 1), (-1.5, -1.5), (1.2, -0.9)][mode])
    if ear.beat and build < 0.5:
        st["notch"] += 1 / 12
    step = st["notch"] * (1 - np.exp(-beats / 0.10))
    st["notch"] -= step
    st["speed"] += (playing - st["speed"]) * (1 - np.exp(-beats / (0.5 if playing > st["speed"] else 2.0)))
    st["turn"] += way * (step * (1 - 0.6 * st["speed"]) + beats * 0.26 * st["speed"])
    spokes = 3
    turn = np.where(st["left"], st["turn"][0], st["turn"][1])
    place = (st["angle"] - turn) * spokes % 1.0
    wide = 0.28 + 0.08 * st["speed"]
    spoke = np.clip((wide / 2 - np.abs(place - 0.5)) * 30, 0, 1)
    power = (0.18 + 0.30 * busy + (0.22 * busy + 0.25 * playing) * st["pulse"]) * (1 - 0.88 * build)
    swap = s.scene % 2
    one, two = (c["lipstick"], c["fuchsia"]) if not swap else (c["fuchsia"], c["orange"])
    light = (spoke * st["depth"] * power * alive)[:, None]
    rgb += np.where(st["left"][:, None], one, two) * light

    # --- the bass presses out from the middle of the floor
    reach = st["low"] * busy * 1.1
    bar = np.clip((reach - st["ax"]) * 14, 0, 1) * (st["floor"] & st["face"])
    sides = st["floor"] & ~st["face"]
    rgb += c["lipstick"] * ((bar + sides * np.clip((reach - 0.65) * 3, 0, 1)) * 0.75 * busy * (1 - build) * alive)[:, None]

    # --- her messages: the last few beats of her voice, running along the tape
    st["part"] += beats * STEPS
    new = min(KEEP, int(st["part"]))
    if new:
        st["part"] -= new
        st["tape"][new:] = st["tape"][:-new].copy()
        st["tape"][:new] = 1.0 if h.on and h.since < 0.21 * s.span else 0.0  # a dash for each syllable, never a solid line
    speed = 1.0 + 0.7 * playing
    behind = st["run"] / speed * STEPS
    told = st["tape"][np.minimum((behind + st["part"]).astype(int), KEEP - 1)]
    fade = np.exp(-st["run"] / (3.2 + 3 * playing)) * st["depth"]
    word = np.clip((told - 0.38) * 9, 0, 1) * fade
    rgb *= (1 - 0.45 * h.shine) * s.light
    word = word * alive * s.hero_light * (1 - 0.7 * build)
    rgb *= (1 - 0.92 * word)[:, None]
    rgb += (c["blush"] * 0.18 + c["orange"] * 0.85) * word[:, None]
    if playing > 0.02:  # and an older one comes back up from the floor
        back = (6.2 - st["run"]) / 1.4 * STEPS
        said = st["tape"][np.clip(back + st["part"], 0, KEEP - 1).astype(int)]
        old = np.clip((said - 0.45) * 9, 0, 1) * playing * alive * (1 - word) * st["face"]
        rgb *= (1 - 0.8 * old)[:, None]
        rgb += (two if swap else c["fuchsia"]) * (0.85 * old)[:, None]
        if s.drops > 1:  # by the second time round there are three of them
            third = st["tape"][np.clip((st["run"] + 2.5) / 0.8 * STEPS, 0, KEEP - 1).astype(int)]
            third = np.clip((third - 0.5) * 9, 0, 1) * playing * alive * (1 - word) * (1 - old) * st["face"]
            rgb += c["lipstick"] * (0.7 * third)[:, None]

    # --- the red light: one blink, then two, then three. The snare makes it glare along the rail
    phrase, inside = divmod(st["clock"], 4)
    blink = float(inside < phrase % 3 + 1 and inside % 1 < 0.55)
    if build > 0.2:
        blink = float(st["clock"] % 1 < 0.5)
    size = 0.20 + 0.10 * blink * (1 - busy) + 0.75 * st["flare"] * busy * (1 - 0.8 * build)
    lamp = st["lamp_row"] * np.clip((size - st["ax"]) * 25, 0, 1)
    core = st["lamp_row"] * (st["ax"] < 0.20)
    glare = lamp * (0.55 * st["flare"] * busy + 0.6 * blink * (1 - busy)) * (1 - 0.6 * word)
    on = max(blink, playing, 0.8 * st["flare"] * busy)
    rgb *= (1 - (st["lamp_row"] & (st["ax"] < 0.32)) * (1 - 0.6 * st["flare"] * busy))[:, None]  # dark either side, so it stands out
    rgb *= (1 - core)[:, None]
    rgb += c["lamp"] * (alive * np.maximum(glare, core * (0.25 + 0.9 * on)))[:, None]

    if s.since < 3:  # play: a hard click of light races out from the button
        gap = np.abs(st["run"] - 2.6 * s.since)
        click = np.clip(1.5 - gap / 0.25, 0, 1) * np.exp(-s.since / 2)
        rgb += c["blush"] * click[:, None]
        rgb += np.where(st["left"][:, None], one, two) * (0.35 * np.exp(-s.since / 1.2) * (st["run"] < 2.6 * s.since))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
