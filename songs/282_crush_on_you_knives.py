"""A schoolyard crush in knives and neon. A heart with sharp corners is folded round one post: from the
cleft at the top of the post, out along two rails, down the posts either side and in to the point.

Intro and verses: a felt-tip draws it, one line at a time, a pulse runs down it on each sung syllable, then
two scissor sheets cross it out and it's drawn again on another post. Breakdown: a hollow heart hangs in the
dark and turns, lit only where the frame cuts its skin. Drop: a knife (steel blade, gap, yellow handle) goes
down through the cleft and the heart splits in two halves that pull apart. Every bass note is another stab,
and each leaves a hole until the heart is redrawn. Later scenes: scissors that open with the bass, two hearts
back to back trading beats, a spinning blade. Later drops start further in, bruise violet, stabbed from both ends.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin, turned

API = 1
SONG = {"title": "Crush On You - Knife Party Remix", "artist": "NERO/Rob Swire/Gareth McGrillen", "bpm": 174.0,
        "seconds": 266}
SWATCHES = {"crush": "#ff0f78", "blood": "#ff1420", "bruise": "#6a14ff", "steel": "#c8f4ff", "grip": "#ffd800"}
POSTS = (5, 0, 1, 4)  # the corner under each heart's post, in the order they're drawn on


def setup(cube):
    hearts = {}
    for c in POSTS:
        halves = []
        for side in (4, 1):
            u = np.full(cube.n, 99.0, np.float32)  # edges along the half, from cleft (0) to point (3)
            walk = ((c | 2), (c | 2) ^ side, c ^ side, c)
            for i in range(3):
                idx, along = cube.route(walk[i], walk[i + 1])
                u[idx] = np.minimum(u[idx], i + along)
            halves.append(u)
        hearts[c] = halves
    return {"bass": Hero("bass"), "voice": Hero("voice"), "score": Score(), "at": Place(cube),
            "xyz": np.asarray(cube.xyz, np.float32), "hearts": hearts, "ink": 0.0, "turn": 0, "spin": 0.0,
            "knives": [], "holes": [], "pulses": [], "gap": 9.0, "beat": 9.0, "open": 0.3, "tap": 0, "last": 0}


def solid_heart(p, size):
    """Roughly metres to the skin of a heart pushed through the cube along z."""
    x, y = np.abs(p[:, 0]) / size, p[:, 1] / size + 0.12
    # two straight sides to the point and two flat-cut lobes: a heart cut out with a blade
    return size * np.maximum(np.maximum((x - y) * 0.7 - 0.62, (x + y) * 0.7 - 0.85), (y - x) * 0.7 - 0.28)


def stab(s, f, start, end, stop, hole=True):
    s["knives"] = s["knives"][-3:] + [[0.0, start, end, stop]]
    if hole:
        a, b = f.cube.corner_xyz[start], f.cube.corner_xyz[end]
        s["holes"] = s["holes"][-6:] + [a + (b - a) * stop]


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    bass, voice, g, xyz = st["bass"], st["voice"], st["at"], st["xyz"]
    s = st["score"].follow(f, bass)
    ear, step, rng = s.ear, f.dt / s.span, f.cube.rng
    voice.hear(a, ear, f.dt, s.span)
    if f.discontinuity:
        st["knives"], st["holes"], st["pulses"] = [], [], []
        st["ink"] = 0.0
    alive = min(1.0, 4 * f.energy)
    st["gap"] += step
    st["beat"] = 0.0 if ear.beat else st["beat"] + step
    thump = np.exp(-st["beat"] / 0.35)
    storm = s.storm > 0.5
    calm = s.drive < 0.5 and not storm and s.calm > 3
    act = (s.scene + 2 * (s.drops - 1)) % 4 if s.drops else 0
    late = s.drops > 1 and s.drops % 2 == 0
    # A drop lands on a whole, hot heart that then splits. Before the next one it holds its breath.
    land = float(np.clip((3.0 - s.since) / 1.5, 0, 1)) if storm else 0.0
    hush = 0.45 + 0.55 * float(np.clip((s.togo - 14) / 14, 0, 1)) if s.since > 8 else 1.0
    st["spin"] += step * (-1 if f.reverse else 1) * (0.05 if calm else 0.25)

    # --- which post, and how much of the heart is drawn -------------------------------
    st["ink"] += step * alive
    if s.drop:
        st["ink"], st["holes"] = 8.0, []
        st["turn"] = 0  # a drop always lands on the first post
    elif st["ink"] >= (16 if storm else 20):
        st["ink"], st["turn"], st["holes"] = 0.0, st["turn"] + 1, []
    ink = st["ink"]
    c0 = POSTS[st["turn"] % 4]
    left, right = st["hearts"][c0]
    tone_l = c["bruise"] if late else c["crush"]
    tone_r = c["blood"] if storm else c["crush"]
    if land > 0:
        tone_l = tone_l + (c["crush"] - tone_l) * land
        hot = 0.15 * land * np.exp(-s.since / 2.5)
        tone_l, tone_r = (t + (c["steel"] - t) * hot for t in (tone_l, tone_r))

    # --- knives: the drop's own, then one for each bass note ------------------------------
    if s.drop:
        st["knives"] = []
        stab(st, f, c0 | 2, c0, 0.93, False)
        st["gap"] = 0.0
    elif storm and (bass.note or bass.on and (ear.kick or ear.snap)) and st["gap"] > 0.45 and s.since > 1:
        st["gap"] = 0.0
        st["tap"] += 1
        if st["tap"] % 4 == 0:
            stab(st, f, c0 | 2, c0, 0.9, False)  # back in through the cleft
        else:
            side = (4, 1)[st["tap"] % 2]
            walk = ((c0 | 2), (c0 | 2) ^ side, c0 ^ side, c0)
            i = int(rng.integers(3))
            ends = (walk[i], walk[i + 1]) if st["tap"] % 3 else (walk[i + 1], walk[i])
            stab(st, f, *ends, float(rng.uniform(0.55, 0.9)))
        if late:  # and one from the other side of the cube
            far = c0 ^ 5
            stab(st, f, far, far | 2, 0.9, False)
    elif not storm and not calm and ear.beat and ear.beats % 4 == 0:
        stab(st, f, c0 | 2, c0, (0.45, 0.6, 0.75, 0.9)[ear.beats // 4 % 4], False)  # a threat, a bit deeper each bar

    if voice.note:
        st["pulses"] = st["pulses"][-3:] + [0.0]
    st["pulses"] = [p + step * 2.4 for p in st["pulses"] if p < 3.4]

    # --- the heart ---------------------------------------------------------------------------
    if calm:
        yaw = 2 * np.pi * st["spin"] * 0.5
        d = solid_heart(turned(xyz, yaw, 0.35 * np.sin(yaw * 0.7), 0.25), 1.15 + 0.35 * voice.level + 0.08 * thump)
        solid = skin(d, 0.24)
        rgb += c["bruise"] * (solid * alive * 0.55)[:, None]
        rgb += c["crush"] * (solid * alive * voice.level * 0.9)[:, None]
    reach = ink * (3.2 if storm else 0.375)
    halves = np.zeros((2, g.n), np.float32)
    for k, u in enumerate((left, right)):
        # one hand draws one side, then the other
        halves[k] = np.clip((min(3.1, reach * (1 if storm else 2) - (0 if storm else 3.1 * k)) - u) * 14, 0, 1) * (u < 9)
    body = np.zeros_like(halves)
    if storm:
        beat_l = 0.35 + 0.65 * thump
        lub = np.exp(-((st["beat"] - 0.5) % 1.0) / 0.35)
        if act == 3:  # two hearts, back to back, trade beats
            other = st["hearts"][c0 ^ 5]
            mine = ear.beats // 2 % 2 == 0
            for k in (0, 1):
                body[k] = (halves[k] if mine else (other[k] < 9)) * (0.4 + 0.6 * thump)
        else:
            body[0], body[1] = halves[0] * beat_l, halves[1] * (0.35 + 0.65 * lub)
        # split: the crack at the cleft and the point opens on every stab
        crack = (0.22 + 0.5 * np.exp(-st["gap"] / 0.6)) * (1 - land) + 0.5 * s.since / 3 * np.exp(1 - s.since / 3)
        body = np.maximum(body, halves * land)
        for k, u in enumerate((left, right)):
            if act == 3:
                u = u if mine else other[k]
            # it beats by shrinking: each half clenches towards its own post, one after the other
            squeeze = max(1.5 * land, 0.9 + 0.6 * (thump if k == 0 or act == 3 else lub))
            body[k] *= np.abs(u - 1.5) < min(1.5 - 0.6 * crack, squeeze)
        for at in st["holes"]:
            body *= np.square(xyz - at).sum(axis=1) > 0.05
    elif not calm:
        for k, u in enumerate((left, right)):
            run = sum((np.clip(1 - np.abs(u - p) / 0.22, 0, 1) for p in st["pulses"]), np.zeros(g.n, np.float32))
            body[k] = halves[k] * (0.22 + 0.15 * thump + 0.9 * np.minimum(run, 1))
            nib = reach * 2 - 3.1 * k
            if 0 < nib < 3.1:
                rgb += c["steel"] * (np.abs(u - nib) < 0.07)[:, None] * alive

    # --- scissors: they cross out a finished heart, or open and shut with the bass -----------------
    cross = np.clip((ink - 17) / 2.5, 0, 1) if not storm and not calm else 0.0
    if cross > 0 or storm and act == 2:
        goal = 0.15 + 1.0 * bass.level if storm else 0.15 + 0.75 * cross
        st["open"] += (goal - st["open"]) * (1 - np.exp(-step / 0.12))
        yaw = np.pi / 4 * (1 if c0 in (0, 5) else -1)
        p = turned(xyz, yaw + (st["spin"] * 0.8 if storm else 0), 0, 0)
        o = st["open"]
        one = np.abs(p[:, 0] * np.cos(o) - p[:, 1] * np.sin(o))
        two = np.abs(p[:, 0] * np.cos(o) + p[:, 1] * np.sin(o))
        near = np.minimum(one, two)
        body *= near > 0.24
        rgb += c["steel"] * (inside(near - 0.065) * alive * (0.95 if storm else 1.0))[:, None]
        if not storm:
            body *= 1 - np.clip((cross - 0.6) / 0.4, 0, 1)
    if storm and act == 1:  # a blade twirled between the fingers cuts whatever it passes
        p = turned(xyz, 2 * np.pi * st["spin"] * 0.5, 0.9, 0)
        body *= np.abs(p[:, 1]) > 0.22
        rgb += c["steel"] * (inside(np.abs(p[:, 1]) - 0.06) * (0.35 + 0.65 * bass.level) * alive)[:, None]
    rgb += tone_l * (body[0] * alive)[:, None]
    rgb += tone_r * (np.where(body[0] > 0.01, 0, body[1]) * alive)[:, None]
    rgb *= s.light * hush

    # --- the knives, on top of everything ---------------------------------------------------------------
    for one in st["knives"]:
        one[0] += step
        age, start, end, stop = one
        fade = np.clip((1.9 - age) * 1.6, 0, 1)
        if fade <= 0:
            continue
        idx, along = f.cube.route(start, end)
        tip = stop * (1 - np.exp(-age * 9)) + 0.03 * np.sin(age * 40) * np.exp(-age * 4)  # it quivers
        back = tip - along
        blade, grip = (back > 0) & (back < 0.42), (back > 0.47) & (back < 0.68)
        rgb[idx] *= ((back < -0.04) | (back > 0.72))[:, None]
        light = fade * alive * s.hero_light * (1.0 if storm else 0.8) * hush
        rgb[idx] += (c["steel"] * blade[:, None] + c["grip"] * grip[:, None]) * light
    if s.since < 1.5:  # the first cut throws sparks out of the point of the heart
        spark = (np.abs(g.gaps[:, c0] - 0.9 * s.since) < 0.07) * (1 - s.since / 1.5)
        rgb += c["steel"] * spark[:, None]
    np.clip(rgb, 0, 1, out=rgb)
