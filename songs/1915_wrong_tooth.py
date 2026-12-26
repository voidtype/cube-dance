"""Conformity in black and white. The checks notch sideways to the kick, except
for one backwards tooth on the left that won't stay straight. The snare tries
to clamp it back into line. At the drop the fault goes acid green, infects the
adjoining teeth and splits the cloth. The second tear runs across the grain."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Conformity - InsideInfo", "artist": "Viper Recordings", "bpm": 173.0, "seconds": 274}
SWATCHES = {"linen": "#e7e8ff", "tooth": "#fcfff3", "venom": "#73ff00", "cut": "#04b22b"}


def setup(cube):
    # Use the separate rows of the truss as the warp. Each check has a
    # square shoulder on the outer row and a backwards barb on the inner.
    i = np.flatnonzero(cube.edges)
    p = cube.xyz[i].astype(np.float32)
    x, y, z = p.T
    axis = abs(p).argmin(1)
    u = p[np.arange(len(i)), axis]
    inner = np.where(axis == 1, abs(x), abs(y)) < 1.15
    front = z > .99
    hand = np.where(axis == 0, y > 0, x > 0)
    left = front & (axis == 1) & (x < 0)
    # The rip starts halfway up the left post and forks around both corners.
    rip = np.where(axis == 1, np.where(x < 0, abs(y), 6 - abs(y)),
                   2.85 + x) + np.maximum(0, 1 - z) * 1.6
    k = np.flatnonzero(cube.corners)
    a, b, d = cube.xyz[k].T
    # Separate the two strokes of each X by their actual winding.
    slash = np.zeros(cube.n, bool)
    for run in cube.runs:
        if cube.diagonals[run.start]:
            delta = cube.xyz[run.stop - 1] - cube.xyz[run.start]
            slash[run] = np.prod(delta[abs(delta) > .05]) > 0
    return dict(score=Score(), growl=Hero("bass", 52, 255), beam=i,
                u=u, bar=axis, front=front, left=left, hand=hand, inner=inner,
                grain=np.where(inner, -.19, .07).astype(np.float32), rip=rip,
                odd=(np.floor((u + 1) * 2).astype(int) % 2 == 0),
                knots=k, cross=cube.diagonals[k], slash=slash[k], close=d > 0,
                diagonal=(a * b > 0), outer=abs(d) > 1.25,
                kick=9., clap=9., n=0, step=0, tick=0., bite=9.,
                pitch=.5, low=0.)


def dye(rgb, idx, light, colour):
    for j in range(3):
        rgb[idx, j] += light * colour[j]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["growl"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity or s.drop:
        st.update(kick=9., clap=9., n=0, step=0, tick=0.,
                  bite=9., pitch=.5, low=0.)
    st["tick"] += dt
    if e.beat:
        st["step"] += 1
    if e.kick:
        st["n"] += 1
    if h.note:
        st["pitch"] = h.pitch
    for key, hit in (("kick", e.kick), ("clap", e.snap), ("bite", h.note)):
        st[key] = 0. if hit else st[key] + dt
    st["low"] += (e.rumble - st["low"]) * min(1., 8 * dt)
    block = st["step"] // 8
    flip = 1 if block % 2 else -1
    mode = (block // 4 + max(0, s.drops - 1)) % 3
    slam = min(1., max(0., (11 - s.since) / 3))
    drive = max(s.drive, slam)
    section = f.track.phrase.kind if f.track and f.track.phrase else None
    if section == "chorus" and s.drops:
        drive = max(drive, min(.92, .42 + .56 * max(e.rumble, h.level)))
    if section == "intro":
        drive *= .25
    live = min(1., f.energy * 3.3)
    build = min(1., .26 + .092 * max(s.togo, 0.))
    gain = live * (.42 + .35 * drive + .22 * slam) * build
    bass = .55 * st["low"] + .45 * h.level
    infected = s.drops > 0 and (drive > .44 or s.storm > .65)
    # Ratchet forward a quarter of a check per kick. In the torn fabric
    # the two halves keep grinding between hits, driven by the open bass.
    kick = st["kick"]
    notch = (st["n"] - max(0., 1 - kick * 8)) * .25
    if mode == 0:
        half = st["hand"]
    elif mode == 1:
        half = st["odd"] ^ st["hand"]
    else:
        half = st["inner"] ^ (st["bar"] == 1)
    if infected:
        notch += .16 * st["tick"] + .21 * h.pitch
    direction = np.where(half, flip, -flip).astype(np.float32) if infected else 1
    u = st["u"]
    field = u * ((2., 1.5, 2.5)[mode] if drive > .45 else 1.5)
    shift = direction * notch
    # Each bark flips one check. When the drums leave it is the last
    # moving piece, slowly trying the other way between two closing jaws.
    centre = -.48 + .96 * st["pitch"]
    if drive < .45:
        # A slow tug of war, independent of how many kicks survive the break.
        tug = np.sin(np.pi * st["tick"] / 4)
        centre = .45 * centre + .52 * tug
        shift += .22 * tug
        field *= .72 if int(st["tick"] // 8) % 2 else 1.
    radius = .22 + .21 * bass - .13 * e.crack
    rebel = st["left"] & (abs(u - centre) < radius)
    contagion = st["rip"] < (1.2 + 2.2 * s.since if s.since < 4 else 10)
    turned = rebel
    if infected:
        turned = rebel | (contagion & (half ^ bool((block // 2) % 2)))
    tooth = np.where(turned, -st["grain"], st["grain"])
    phase = field + tooth - shift
    phase -= np.floor(phase)
    width = .28 + .055 * drive + .11 * slam + .07 * bass + .06 * e.thump
    if drive < .45:
        width *= .75
    check = (phase < width) & (~st["inner"] | (phase > .095))
    active = st["front"] | (drive > .45) | ((st["bar"] == 0) & (st["hand"]))
    cloth = check * active * (.54 + .46 * st["front"])
    # A black wedge cuts across the teeth from each side on a snare.
    mouth = abs(u + .17 * tooth - centre * .6)
    jaw = abs(mouth - max(0., .90 - 1.9 * st["clap"]))
    cloth *= 1 - .92 * (jaw < .18) * min(1., 3 * e.crack)
    acid = turned & infected
    dye(rgb, st["beam"], cloth * ~acid * gain, c["linen"])
    dye(rgb, st["beam"], cloth * acid * gain * 1.16, c["venom"])
    # The corners are the selvage. A kick stitches one diagonal pair,
    # a snare slams the opposite diagonal through every front check.
    near, cross = st["close"], st["cross"]
    pair = st["diagonal"] ^ bool(st["n"] % 2)
    stitch = cross & (st["slash"] == pair)
    edge = ~cross & st["outer"] & pair & (near | (slam > .5))
    body = (.46 + .54 * near) * drive * gain
    dye(rgb, st["knots"], stitch * body * (.51 + .43 * e.thump), c["cut"] if infected else c["linen"])
    dye(rgb, st["knots"], edge * body * (.28 + .58 * e.thump + .28 * slam), c["venom"] if infected else c["linen"])
    snap = (cross & ~stitch) | (~cross & ~pair & near & st["outer"])
    dye(rgb, st["knots"], snap * body * (.23 * slam + e.crack * .76), c["tooth"])
    # Hats pick out the tips of the barbs independently of the snare.
    tips = (phase > .78) & (phase < .91) & st["hand"] & ~st["inner"]
    dye(rgb, st["beam"], tips * gain * e.air * drive, c["linen"])
    rgb *= s.light

    # The loose tooth and its spreading fault stay in front of the cloth.
    bark = np.exp(-4 * st["bite"])
    focus = rebel & (abs(u - centre - tooth * .58) < .16 + .13 * bass)
    hero = live * s.hero_light * (.55 + .45 * build)
    dye(rgb, st["beam"], focus * hero * (.68 + .38 * bark), c["venom"] if infected else c["tooth"])
    if infected:
        path = st["rip"] if s.drops % 2 else abs(3. - st["rip"])
        seam = abs(path + tooth - 3.8 * st["bite"])
        tear = (seam < .30 + .40 * bass) & st["front"]
        dye(rgb, st["beam"], tear * hero * (.58 + .31 * bass), c["venom"])
