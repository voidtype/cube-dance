"""Jacks on a kitchen step. A cherry ball buys the hand just enough time
to steal one steel jack, then two, then three. A missed catch sets the little
crosses spinning on their points. At the drop the ball sticks in the top
corner and one swipe takes the lot. The next deal sticks to the ceiling."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Get It", "artist": "Ghostea, Sir Roscoe", "bpm": 129.0, "seconds": 420}
SWATCHES = {"rubber": "#ff0215", "glint": "#ff9388", "steel": "#878bce",
            "silver": "#d2ddff", "shadow": "#6013da", "plum": "#4210be"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T
    # Each corner jack gets the three crossed faces and a point along
    # each adjoining edge. On the straight steps use staggered twin forks.
    corners = np.flatnonzero(cube.corners)
    twist = np.zeros(cube.n, bool)
    for run in cube.runs:
        if cube.diagonals[run.start]:
            delta = cube.xyz[run.stop - 1] - cube.xyz[run.start]
            twist[run] = np.prod(delta[abs(delta) > .05]) > 0
    # Order the pieces as seen by a hand entering from the bottom left.
    ids = np.where(x > 0, 4, 0) + np.where(z < 0, 5, 0)
    i = np.flatnonzero(cube.rails)
    side = abs(z[i]) < 1.01
    a = np.where(side, z[i], x[i])
    at = np.where(side, 10 + (x[i] > 0).astype(int), 2 + np.rint(a * 1.72).astype(int) + 5 * (z[i] < 0))
    dist = np.where(side, abs(a), abs(a - np.rint(a * 1.72) * .58))
    lane = ((abs(y[i]) < 1.15).astype(int) + (abs(z[i]) < 1.15).astype(int)) % 2
    j = np.flatnonzero(cube.posts)
    return dict(score=Score(), call=Hero("lead", 750, 1340),
                corner=corners, cid=ids[corners], lace=cube.diagonals[corners],
                twist=twist[corners], rim=abs(z[corners]) > 1.25,
                top=y[corners] > 0, front=z[corners] > 0, right=x[corners] > 0,
                rail=i, rid=at, high=y[i] > 0, side=side, a=a, lane=lane, dist=dist,
                forward=z[i] > 1., post=j, up=g.up[j], near=z[j] > 0, rightleg=x[j] > 0,
                phase=9., kick=9., clap=9., note=9., turn=-1, n=0, hand=0, arc=2.,
                pitch=.5, bass=0., step=0, clock=0., spin=0, missed=False)


def paint(rgb, idx, amount, col):
    on = np.flatnonzero(amount > .006)
    pixels, light = idx[on], amount[on].astype(np.float32)
    for ch in range(3):
        rgb[pixels, ch] += light * col[ch]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["call"]
    s = st["score"].follow(f, h)
    dt, e = f.dt / s.span, s.ear
    if f.discontinuity or s.drop:
        st.update(phase=9., kick=9., clap=9., note=9., turn=-1, n=0,
                  hand=0, arc=2., step=0, clock=0., spin=0, missed=False)
    st["clock"] += dt
    st["step"] += int(e.beat)
    st["bass"] += (e.rumble - st["bass"]) * min(1., 9 * dt)
    st["phase"] += dt
    for name, hit in (("kick", e.kick), ("clap", e.snap), ("note", h.note)):
        st[name] = 0. if hit else st[name] + dt
    if h.note:
        st["pitch"] = h.pitch
        st["spin"] += 1
    block = st["step"] // 8
    scene = (block // 4 + s.drops) % 4
    slam = min(1., max(0., (12 - s.since) / 4))
    drive = max(s.drive, slam)
    bass = st["bass"]
    live = min(1., 3.5 * f.energy)
    build = min(1., .22 + .098 * max(s.togo, 0.))
    gain = live * build * (.52 + .34 * drive + .21 * slam)
    # Tosses start on heard kicks. A high call cues a catch even if the
    # drums have broken off. Give each larger handful more time in the air.
    if s.drop or ((e.kick or h.note and drive < .5) and st["phase"] >= st["arc"] - .16):
        st["turn"] += 1
        st["phase"] = 0.
        st["hand"] = (block + st["turn"] // 3 + s.drops) % 2
        st["n"] = 5 if s.drop else 1 + st["turn"] % 3
        st["arc"] = 4. if s.drop else 1.38 + .46 * st["n"]
        st["missed"] = not s.drop and st["turn"] % 6 == 5
    p = min(1., st["phase"] / st["arc"])
    huge = s.since < 4
    upside = s.drops > 0 and (s.drops + block // 2) % 2 == 0 and drive > .5 and not huge
    right = bool(st["hand"])
    height = min(.98, .33 + .15 * st["n"] + .20 * st["pitch"])
    if huge:
        height = min(1., 1. - max(0., abs(2*p-1) - .53)**2 / .22)
    else:
        height *= 4 * p * (1 - p)
    if upside:
        height = 1 - height
    # The gaps under the fingers stay black until the ball lands. The hand
    # rakes the centre first on alternate bars, then the edges.
    reach = np.clip((p - .15) * 1.9, 0, 1) * st["n"]
    release = np.clip((p - .84) * 6.25, 0, 1)
    def pieces(ids):
        rank = np.where(ids < 5, ids, ids - 5)
        if block % 4 >= 2 and not huge:
            rank = np.take([3, 1, 0, 2, 4, 5, 6], rank)
        elif right:
            rank = 4 - rank
        rank = np.where(ids >= 10, 2, rank)
        if st["missed"]:
            return np.ones_like(rank, dtype=np.float32)
        return np.maximum(release, np.clip(1 + rank - reach, 0, 1)).astype(np.float32)
    spin = (st["spin"] + int(st["clock"] * 3) * st["missed"]) % 2
    crack = np.exp(-st["clap"] * 3.8)
    ring = np.exp(-st["note"] * 4.5)
    # Six pointed pieces. At the catch, the shadow removes the X as well
    # as its points. At the drop each stolen piece reappears on the ceiling.
    high, front = st["top"] ^ upside, st["front"]
    show = pieces(st["cid"])
    cross = st["lace"]
    spoke = st["twist"] == spin
    lathe = np.where(spoke, 1., .29 + .61 * crack)
    steel = np.where(high, (1 - show) * slam, show)
    steel *= (front + .52 * (~front & (slam > .4))) * gain
    paint(rgb, st["corner"], cross * steel * lathe, c["silver"])
    paint(rgb, st["corner"], ~cross * steel * (.27 + .52 * e.thump) * st["rim"], c["steel"])
    # The snap fans open the opposite pair of jacks. A bass note grips
    # their outer edges, while a fine high onset spins the metal points.
    palm = (st["right"] != right) | (scene == 3) | (slam > .1)
    grip = high * palm * gain * drive * (front + .44 * (~front & (slam > .6)))
    paint(rgb, st["corner"], grip * cross * (.26 + .68 * crack + .21 * ring), c["silver"])
    paint(rgb, st["corner"], grip * ~cross * st["rim"] * (.19 + .64 * bass), c["shadow"])
    # Three tiny double ended jacks between the corners on each long rail.
    rail, raised = st["rail"], st["high"] ^ upside
    mask = pieces(st["rid"])
    fork = np.where(raised, (1 - mask) * slam, mask)
    point = st["dist"] + .079 * (st["lane"] == spin)
    teeth = np.clip((.20 + .07 * e.air - point) * 29, 0, 1)
    metal = fork * teeth * gain * (.19 + .81 * st["forward"] + .16 * st["side"])
    paint(rgb, rail, metal * (.64 + .38 * ring), c["steel"])
    paint(rgb, rail, metal * (point < .08) * (.55 + .39 * crack), c["silver"])
    # The kick dents the step. The bass brings down a violet thumb,
    # changing from two pincers to a single sliding grip every eight bars.
    x = st["a"]
    bend = abs(x) if scene % 2 == 0 else (1 + x * (1 if right else -1)) * .5
    thumb = np.clip((.18 + .17 * bass - abs(bend - .85 * bass)) * 15, 0, 1)
    paint(rgb, rail, raised * thumb * gain * drive * (.14 + .82 * st["forward"] + .20 * st["side"]), c["shadow"])
    dent = np.clip((.24 - abs(abs(x) - 1 + st["kick"] * 1.85)) * 13, 0, 1)
    paint(rgb, rail, ~raised * dent * gain * drive * mask * (st["side"] | st["forward"]), c["shadow"])
    # Short recoil up both uprights. The snare comes down in answer.
    y, near = st["up"], st["near"]
    v = 1 - y if upside else y
    recoil = np.clip((.12 - abs(v - .13 - .81 * st["kick"])) * 22, 0, 1)
    slash = np.clip((.101 - abs(1 - v - st["clap"] * 1.24)) * 27, 0, 1)
    post = st["post"]
    weight = drive * gain * (.34 + .66 * near)
    free = ~(near & (st["rightleg"] == right))
    paint(rgb, post, recoil * weight * free, c["plum"])
    paint(rgb, post, slash * weight * free * (.64 + .31 * crack), c["steel"])
    rgb *= s.light
    # A single red rubber ball with a bright specular edge, never mirrored.
    side = near & (st["rightleg"] == right)
    bright = live * s.hero_light * (.60 + .40 * build)
    dy = y - (.12 + .76 * height)
    spot = np.clip((.122 + .028 * ring - abs(dy)) * 42, 0, 1)
    paint(rgb, post, spot * side * bright, c["rubber"])
    paint(rgb, post, (abs(dy - .054) < .023) * side * bright, c["glint"])
    caught = (st["right"] == right) & front & (st["top"] == (height > .5))
    squash = np.clip((abs(height - .5) - .34) * 9, 0, 1)
    # Blacken the metal under the catch so the rubber holds its colour.
    cap = st["corner"][caught]
    rgb[cap] *= 1 - .87 * squash
    paint(rgb, st["corner"], caught * ~cross * squash * bright, c["rubber"])
