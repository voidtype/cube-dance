"""Two voices on the same string. Rose climbs both sides of the front arch, while
gold comes down to meet it. Opposite signs cut black notches through the waves.
Each sung attack moves the meeting point. The chorus snaps the crests together
into champagne, first in mirror image, then folded diagonally across the frame."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Music Sounds Better With You", "artist": "Lush Life", "bpm": 123.77, "seconds": 226}
SWATCHES = {"rose": "#ff074c", "honey": "#ffad2f", "kiss": "#fff1ad",
            "wine": "#c00955", "silk": "#ff81a3"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Unwrap both halves of the arch, including the truss lacing around the bend.
    u = (1 + y - abs(x)) * .5
    frame = (z > .74) & (g.post | (y > .74))
    arch = np.flatnonzero(frame)
    # The two sounding boards behind the singers.
    side = np.flatnonzero(cube.rails & (abs(z) < .75) & (y > 0))
    floor = np.flatnonzero((y < -.74) & ~frame)
    back = np.flatnonzero((z < -.74) & (g.post | (y > .74)))
    return dict(score=Score(), singer=Hero("voice", 315, 920), arch=arch, lace=cube.diagonals[arch],
                u=u[arch], hand=np.sign(x[arch]), side=side, depth=z[side],
                floor=floor, foot=np.minimum(abs(x[floor]), abs(z[floor])),
                lip=z[floor] > .7, rear=back, reflection=u[back],
                cross=cube.diagonals[back], beat=0., step=0, kick=9., clap=9.,
                note=9., pitch=.5, previous=.5, count=0, bass=0.)


def ink(rgb, i, a, colour):
    for j in range(3):
        rgb[i, j] += a * colour[j]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["singer"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(beat=0., step=0, kick=9., clap=9., note=9., count=0, bass=0.)
    st["beat"] += dt
    if s.drop:
        st["beat"], st["step"] = 0., 0
    elif e.beat:
        st["step"] += 1
        st["beat"] = float(st["step"])
    if h.note:
        st["previous"], st["pitch"] = st["pitch"], h.pitch
        st["count"] += 1
    for key, hit in (("note", h.note), ("kick", e.kick), ("clap", e.snap)):
        st[key] = 0. if hit else st[key] + dt
    st["bass"] += (e.rumble - st["bass"]) * min(1., 9 * dt)
    bass, t = st["bass"], st["beat"]
    bar = st["step"] // 8
    flip = 1 if bar % 2 else -1
    mode = (bar // 4 + (s.drops > 1) * 2) % 4
    lock = min(1., max(0., (12 - s.since) / 4))
    intro = bool(f.track and f.track.phrase and "intro" in f.track.phrase.kind.lower())
    drive = max(lock, s.drive * (.12 if intro else 1.))
    live = min(1., f.energy * 3.5)
    build = min(1., .28 + .09 * max(0., s.togo))
    power = (.42 + .45 * drive + .22 * lock) * live * build
    # Bass grips the ends of the floor string. The kick plucks the centre
    # and the disturbance runs under the grip, out along both sides.
    v, i = st["foot"], st["floor"]
    r = 1.8 * st["kick"]
    if bar % 4 >= 2:
        v = 1 - v
    edge = np.clip((v - .88 + .32 * bass + .09 * lock) * 21, 0, 1)
    ink(rgb, i, edge * (.48 + .54 * bass) * power * drive, c["wine"])
    pulse = np.clip((.24 - abs(v - r)) * 12, 0, 1)
    ink(rgb, i, pulse * power * (.42 + .58 * st["lip"]) * drive, c["honey"])
    # A snare opens a second arch behind the first, leaving just its crossed wires.
    q = st["reflection"]
    distance = abs(q - (.50 if mode % 2 else .20))
    shell = np.clip((.16 - abs(distance - .68 * st["clap"])) * 16, 0, 1)
    ink(rgb, st["rear"], (shell * .70 + st["cross"] * (.48 * e.crack + .36 * lock))
        * power * drive, c["rose"])
    ink(rgb, st["arch"], st["lace"] * e.crack * power * drive, c["rose"])
    # Paired cymbal ripples pinch to a point at the offbeat.
    d = st["depth"]
    ripple = abs(abs(d) - .65 * abs(2 * f.audio.beat - 1))
    ink(rgb, st["side"], (ripple < .10 + .11 * e.air) * (.22 + .75 * e.air)
        * drive * power, c["silk"])
    rgb *= s.light * (1 - .24 * h.level)

    # The vocal slides the node towards the pitch of the latest syllable.
    age = st["note"]
    note = st["pitch"] + (st["previous"] - st["pitch"]) * max(0., 1 - age * 6)
    u, side = st["u"], st["hand"]
    shear = (0., .085, .23, -.16)[mode] * side * flip
    if bar % 4 >= 2:
        shear += side * .10 * np.sin(t * np.pi / 4)
    # Half a wavelength offsets the returning wave in the break.
    centre = .24 + .57 * note + lock * .19 * np.sin(np.pi * t / 2)
    if intro:
        centre += .20 * np.cos(t * np.pi / 8)
    travel = .18 * np.sin(t * np.pi / (2 if drive > .5 else 8)) * flip
    freq = (2., 2.5, 1.5, 3.)[mode] if drive > .5 else 1.45
    angle = (u - centre + shear) * (2 * np.pi * freq)
    phase = (travel + .11 * (1 - drive)) * (1 - lock)
    rose = np.cos(angle - 6.283 * phase)
    gold = np.cos(angle + 6.283 * phase)
    # Only the positive lobes shine. A negative partner carves a dark gap.
    threshold = .64 - .10 * drive - .43 * lock
    a = np.clip((rose + .56 * np.minimum(gold, 0) - threshold) * 4, 0, 1)
    b = np.clip((gold + .56 * np.minimum(rose, 0) - threshold) * 4, 0, 1)
    together = np.minimum(a, b)
    hero = live * s.hero_light * (.54 + .46 * build)
    strength = hero * (.55 + .22 * drive + .25 * h.level + .18 * lock)
    ink(rgb, st["arch"], (a - together) * strength, c["rose"])
    ink(rgb, st["arch"], (b - together) * strength * .86, c["honey"])
    ink(rgb, st["arch"], together * strength, c["kiss"] if lock > .1 else c["honey"])
    # A pearl on each new note, doubled at the cadence. It holds through
    # cancellation, so even when the two strings cancel the singer is visible.
    where = abs(u - centre + shear)
    pair = np.where(side == (1 if st["count"] % 2 else -1), 1., .38 + .62 * lock)
    bead = np.clip((.085 + .08 * h.level - where) * 24, 0, 1)
    ink(rgb, st["arch"], bead * pair * hero * (.42 + .65 * h.level + .35 * np.exp(-age * 5)), c["silk"])
