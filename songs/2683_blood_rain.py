"""Desert dust turns the rain red. Thick drops crawl down one upright, leaving
oxblood grit. The synth shoves a row of cuts sideways across the roof, low
notes at the left and high at the right. The first cloudburst hammers the
floor, cutting channels of black through the rust. The second one drives a
reflection up from below and the two fronts close like jaws on the snare."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Blood Sugar - Original Mix", "artist": "Pendulum", "bpm": 176.0, "seconds": 315}
SWATCHES = {"blood": "#ff001c", "grit": "#9f2110", "clot": "#a80026",
            "pink": "#ff4269", "salt": "#ffccd3", "oxide": "#fb5019"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    lane = g.lane.astype(np.float32)
    posts = np.flatnonzero((abs(x) > .74) & (abs(z) > .74))
    # The front lintel and sill wrap around the two stiles. All three
    # pitch registers stay on the audience side of the box.
    lip = np.flatnonzero((abs(y) > .77) & (z > .16))
    bend = (x[lip] + np.sign(x[lip]) * (.97 - z[lip]))
    ledge = abs(x) + .75 * (1 - z) + .45 * (1 - abs(y))
    return dict(score=Score(), synth=Hero("lead", 350, 835), at=g,
                posts=posts, down=(1 - y[posts]) * .5, size=lane[posts],
                beat=0, clock=0., kick=9., snare=9., hammer=99., sub=0.,
                soot=g.grain * .73 + .27 * lane,
                lip=lip, bend=bend, upper=y[lip] > 0,
                roof=ledge, floor=(1 + y) + .83 * (1 - abs(x)) + .55 * (1 - abs(z)),
                wash=(g.lane > .52).astype(np.float32),
                close=(.35 + .65 * (z > .35)).astype(np.float32),
                curl=(.20 * (1 - z) + .05 * lane).astype(np.float32),
                fall=0., shard=9., reg=1, heading=0., gust=0., strokes=0,
                stain=np.zeros(len(posts), np.float32), cuts=np.zeros(3, np.float32),
                run=(.77 + .43 * lane[posts]), grit=g.grain[posts])


def paint(rgb, tone, level):
    for k in range(3):
        rgb[:, k] += tone[k] * level


def mark(rgb, idx, tone, level):
    used = np.flatnonzero(level > .004)
    if used.size:
        pixels, much = idx[used], level[used]
        for k in range(3):
            rgb[pixels, k] += tone[k] * much


def render(f, rgb):
    st, c = f.state, f.colour
    g, h = st["at"], st["synth"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(beat=0, clock=0., kick=9., snare=9., hammer=99., sub=0.,
                  fall=0., shard=9., reg=1, heading=0., gust=0., strokes=0)
        st["stain"].fill(0)
        st["cuts"].fill(0)
    if s.drop:
        st.update(beat=0, hammer=0., strokes=0, clock=0.)
    elif e.beat:
        st["beat"] += 1
    st["clock"] += dt
    n, t = st["beat"], st["clock"]
    act = s.scene % 4
    flip, answer = n // 16 % 2, n // 8 % 2
    fresh, twice = s.since < 9, s.drops > 1
    drive = max(s.drive, s.storm)
    live = min(1., .12 + 5 * f.energy)
    windup = min(1., .14 + .105 * max(0., s.togo)) if not fresh else 1.
    # During the spoken opening a low syllable can fool the kick detector.
    # Save the wide sheet for the return with the riff.
    opening = not s.drops and s.opened < 48
    power = live * windup * (1.12 if fresh else .69 if opening else .93)
    st["sub"] += (e.rumble - st["sub"]) * (1 - np.exp(-7 * dt))
    bass = st["sub"]
    st["kick"] += dt
    st["hammer"] += dt
    st["snare"] = 0. if e.snap else st["snare"] + dt
    if e.kick or s.drop:
        st["kick"] = 0.
        st["strokes"] += 1
    if drive > .48 and (s.drop or (s.drops and e.kick and st["hammer"] > (1.65 if fresh else 3.3))):
        st["hammer"] = 0.
    # Catch pitch changes even when notes are slurred together. A strike
    # leaves the last register as a red ghost while the new blade is hot.
    st["shard"] += dt
    st["cuts"] *= np.exp(-dt / .63)
    reg = 0 if h.pitch < .29 else 1 if h.pitch < .71 else 2
    if h.note or (h.on and reg != st["reg"] and st["shard"] > .33):
        st["reg"], st["shard"] = reg, 0.
        st["cuts"][reg] = 1.
        st["heading"] = (reg - 1) * .64 + (.13 if answer else -.13)
    st["gust"] += (st["heading"] - st["gust"]) * (1 - np.exp(-dt * 10))
    gust, age = st["gust"], st["shard"]
    slash = max(h.level, max(0., 1 - age / .51))
    x, y, z, near = g.x, g.y, g.z, st["close"]
    hand = -1 if (st["strokes"] % 2) ^ flip else 1
    # Vertical rivulets advance at different speeds. Each leaves its own
    # slowly drying track instead of repainting the post on every frame.
    p, v, lane = st["posts"], st["down"], st["size"]
    st["fall"] += dt * (.057 + .18 * drive + .11 * bass)
    creep = st["fall"] * st["run"] + .39 * x[p] + .61 * lane + .17 * gust * x[p]
    dist = creep - v * (1.24 + .61 * drive)
    dist -= np.floor(dist)
    length = .15 + .11 * bass + .08 * drive
    head = np.clip((length - dist) * 22, 0, 1)
    streak = head * (.43 + .57 * (dist < .11)) * near[p]
    if drive < .4 or opening:
        streak *= .29 + .71 * (x[p] * (1 if answer else -1) > 0)
    st["stain"] *= np.exp(-dt / (2.8 if drive < .5 else 1.25))
    np.maximum(st["stain"], head, out=st["stain"])
    dry = st["stain"] * (st["grit"] > .78) * near[p]
    mark(rgb, p, c["grit"], dry * power * .63)
    mark(rgb, p, c["blood"], streak * power)
    mark(rgb, p, c["pink"], streak * (dist < .049) * power * .81)

    # Sub pressure opens the baked deposits at the feet. The clap breaks
    # each crust in two and throws the fragments along both adjoining rails.
    floor = st["floor"]
    radius = .19 + .42 * bass + .1 * np.sin(t * .84 + x * 1.7)
    crust = (floor < radius) & (st["soot"] > .34) & (y < -.28)
    paint(rgb, c["clot"], crust * near * power * (.42 + .63 * drive))
    rim = np.clip(1 - 13 * abs(floor - radius), 0, 1) * (y < 0)
    paint(rgb, c["oxide"], rim * near * power * (.55 + .52 * bass))
    a = st["snare"]
    if a < 1.02:
        blast = abs(floor - (.23 + 1.78 * a))
        chips = (blast < .24) & (st["soot"] > .16 + .41 * a) & (y < .3)
        paint(rgb, c["pink"], chips * near * power * (.27 + .88 * drive) * (1 - a))
    # The kick hits a corrugated roof and punches a hole down its centre.
    k = st["kick"]
    if k < 1.14:
        punch = st["roof"] - 2.5 * k + x * .29 * gust
        roof = (abs(punch) < .44) & (y > .63)
        paint(rgb, c["blood"], roof * near * power * (.39 + drive) * (1 - .62 * k))
        paint(rgb, c["oxide"], roof * (punch > .24) * near * power * drive)
    hiss = min(1., 3 * e.air) * max(0., 1 - 5 * abs(f.audio.beat - .53))
    paint(rgb, c["salt"], (y > .8) * (abs(z) < .65) * (st["soot"] > .63) * power * hiss * .76)

    # The slab folds on the second impact. After its bright leading edge,
    # a clean stripe sweeps down through the residue, leaving the cuts alone.
    a = st["hammer"]
    if a < 2.35:
        shear = .19 * hand * x + .15 * gust * x
        if act == 1:
            shear = .36 * abs(x) - .17
        if twice and (fresh or act != 2):
            where = 1 - abs(y) + .59 * st["curl"] + .66 * shear
        else:
            where = (1 - y) * .5 + st["curl"] + shear
        trail = a * 1.21 - where + .14
        pane = np.clip((trail + .22) * 14, 0, 1) * np.clip((.41 - trail) * 9, 0, 1)
        wiped = (trail > .40) & (trail < 1.23) & (abs(x - gust) < .42 + .74 * st["wash"])
        rgb[wiped] *= .055
        st["stain"][wiped[p]] = 0.
        paint(rgb, c["blood"], pane * power * near * (1.12 if fresh else .94))
        paint(rgb, c["pink"], pane * (trail < .035) * power * near * .72)
    if fresh:
        salt = (abs(z - .18 * hand) < .38) & (abs(y) > .77)
        paint(rgb, c["oxide"], salt * power * (.49 + .44 * e.thump))
    rgb *= s.light * (1 - .17 * slash)

    # Three big notches on the crowd's side are a keyboard for the synth.
    # The bottom edge gives a mirrored reply every other eight beats.
    q, u, top = st["lip"], st["bend"], st["upper"]
    offset = np.where(top, u, -u if answer else u)
    centre = offset - gust
    gate = (top | (answer == 1) | twice | fresh)
    width = .18 + .13 * slash + .08 * fresh
    window = (abs(centre) < width + .10) & gate
    rgb[q[window]] *= .08
    bright = live * s.hero_light * (.53 + .47 * windup)
    for i, note in enumerate(st["cuts"]):
        if note > .04:
            echo = abs(offset - ((i - 1) * .64 + (.13 if answer else -.13)))
            mark(rgb, q, c["blood"], (echo < .22) * gate * note * bright)
    key = (abs(centre) < width) * gate * bright
    mark(rgb, q, c["pink"], key * (.42 + .71 * slash))
    mark(rgb, q, c["salt"], key * (abs(centre) < .095) * slash)
    # The register also cuts a step out of the rain. It jumps straight
    # to pitch, then dissolves back into the streaks as the note dies.
    if s.drops and slash > .18:
        gap = abs(v - (.77 - .27 * st["reg"]))
        step = (z[p] > 0) & ((x[p] * (1 if flip else -1) > 0) | fresh | twice)
        rgb[p[step & (gap < .146)]] *= .10
        mark(rgb, p, c["salt"], step * (gap < .072) * bright * slash)
