"""No Problem. A green road map with a lemon margin, folded confidently the wrong way.
The riff picks a blue motorway and punches a white junction through it. In the quiet,
one section of map keeps curling out again. The break slaps four folds into a corner
and they fly apart. The short second drop folds two maps face to face, the last one
turns them inside out, with blue on the outside and the roads running vertically."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No Problem (Original Mix)", "artist": "Chase & Status", "bpm": 175.0, "seconds": 250}
SWATCHES = {"park": "#16cd42", "trunk": "#ffd30b", "motorway": "#0851ff",
            "paper": "#fffee0", "ink": "#00bd96"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Number the folded corners clockwise starting at the top left.
    sector = np.where(y > 0, x > 0, 2 + (x < 0)).astype(int)
    arm = np.argmin(np.abs(cube.xyz), axis=1)
    reach = np.clip(1 - np.min(np.abs(cube.xyz), axis=1), 0, 1)
    # Along each free arm a crease can pass through the centre to the next panel.
    roads = []
    for start, end in ((3, 7), (7, 5), (5, 1), (1, 3)):
        idx, t = cube.route(start, end)
        take = ~g.corner[idx] | cube.diagonals[idx]
        roads.append((idx[take], t[take]))
    return dict(score=Score(), hero=Hero("lead", 335, 820), roads=roads,
                sector=sector, arm=arm, reach=reach, z=z,
                corner=g.corner, cross=cube.diagonals, rim=(abs(z) > .94),
                fold=0, kick=8., slap=8., page=0, notes=[], t=0., bass=0.)


def paint(rgb, colour, amount, idx=None):
    k = np.flatnonzero(amount > .009)
    to = k if idx is None else idx[k]
    a = amount[k].astype(np.float32)
    for j in range(3):
        rgb[to, j] += a * colour[j]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(notes=[], kick=8., slap=8., fold=0, bass=0., page=0, t=0.)
    alive = min(1., 3.4 * f.energy)
    hit = max(0., min(1., (11 - s.since) / 3))
    play = max(s.drive, hit)
    st["t"] += dt
    st["bass"] += (e.rumble - st["bass"]) * (1 - np.exp(-dt / .22))
    bass = st["bass"]
    if s.drop:
        st.update(fold=0, kick=0., slap=0., page=0)
    elif e.kick:
        st["fold"] += 1
        st["kick"] = 0.
    else:
        st["kick"] += dt
    if e.snap:
        st["slap"] = 0.
        st["page"] ^= 1
    else:
        st["slap"] += dt
    n = int(s.since + .07) if s.drops else e.beats
    flip = (n // 8) % 2
    # Recover the fold after a cue jump, counting contiguous chorus runs.
    act = s.drops
    if f.track and f.track.phrase:
        was, count = False, 0
        for phrase in getattr(f.track, "phrases", ()):
            if phrase.time > f.track.phrase.time:
                break
            now = phrase.kind == "chorus"
            count += now and not was
            was = now
        act = max(count, act)
    binding = (s.scene + n // 16 + st["fold"] // 4 + (act == 2)) % 4
    inside = act >= 2 or (s.scene % 4 == 2 and act == 1)
    q = (st["sector"] - binding) % 4
    primary = (q == 0)
    twin = (q == (1 if act == 2 else 2))
    axis, r = st["arm"], st["reach"]
    deep = st["z"] < 0
    corner = st["corner"]
    # Folding one dimension at a time leaves a long tab sticking out.
    step = st["fold"] % 4
    swing = np.clip(st["kick"] / .52, 0, 1)
    snap = min(1., st["slap"] / .77)
    press = (1 - swing)**2
    crease = np.cos(swing * np.pi) * .5 + .5
    tab = (axis == (flip ^ (step % 2)))
    width = (1.02, .75, .50, .20)[step] + .26 * crease
    if play < .4:
        width = .62 + .27 * np.sin(1.02 * st["t"] + 1.4 * h.pitch)
    if act >= 3:
        width = 1.22 - width + .18 * bass
        tab = ~tab
    lip = width + .22 * tab - .15 * (~tab) + .08 * bass
    open_map = (primary | (twin & ((play > .4) | (s.opened >= 8)))) & ~deep
    block = open_map & (r < lip) & (~corner | (~st["cross"] & (st["rim"] | (primary & (play < .4)))))
    paint(rgb, c["motorway" if inside else "park"], block * (.42 + .3 * play + .26 * press))
    line = open_map & ((abs(r - lip + .09) < .085) | st["cross"])
    paint(rgb, c["trunk"], line * (.66 + .29 * e.thump))
    # A kick stamps a double crease over the opposite loose ends.
    if play > .2:
        d = abs(r - (.12 + .95 * swing))
        stamp = (~deep & ~corner & ~open_map & (d < .25)) | (open_map & corner & st["cross"])
        paint(rgb, c["paper"], stamp * play * (1 - swing) * .83)
        # Bass extends the concertina into the depth of the frame, reversing every eight.
        tongue = np.where(deep, 2 - r, r)
        length = .40 + 1.08 * bass + .22 * hit
        if flip and not hit:
            tongue = 2 - tongue
        pleat = ((axis == 2) & ~corner | (corner & st["cross"] & ~deep)) & (primary | twin)
        paint(rgb, c["ink" if inside else "motorway"], (pleat & (tongue < length)) * (.34 + .61 * bass) * play)
        paint(rgb, c["trunk"], (pleat & (abs(tongue-length) < .13)) * play)
        # The snare wrenches one corner loose, opening a yellow L with a black hinge.
        loose = (q == (1 + 2 * st["page"] if act != 2 else 2 + st["page"])) & ~deep
        flap = loose & (r < 1.13 - .84 * snap) & (~corner | (st["rim"] & ~st["cross"]))
        paint(rgb, c["trunk"], flap * (1 - snap**2) * play)
        if hit > 0:
            # Spring open at the drop, holding the reverse folds up behind the front ones.
            back = deep & (primary | twin) & (st["cross"] | (~corner & (r < .74 + .24*press)))
            paint(rgb, c["park" if inside else "ink"], back * hit * .84)
    build = .34 + .66 * np.clip(s.togo / 8, 0, 1)
    rgb *= (1 - .29 * h.shine) * s.light * build * (.72 + .34 * play + .29 * hit)
    # Pitch chooses a motorway. Each new attack punches a junction and sends
    # a pair of cream stripes out along the blue cutting. Old signs hang briefly.
    if h.note:
        lane = min(3, int(h.pitch * 4))
        side = ((0, 3, 1, 2) if not inside else (3, 1, 3, 1))[lane]
        st["notes"] = st["notes"][-2:] + [[side, .22 + .56*h.pitch, 0.]]
    for note in st["notes"]:
        newest = note is st["notes"][-1]
        note[2] += dt
        age = note[2]
        amp = max(h.level if newest else 0., np.exp(-age/.55)) if newest else .42*np.exp(-age/.67)
        if amp < .035:
            continue
        idx, t = st["roads"][note[0]]
        dist = abs(t - note[1])
        sign = .10 + .36 * min(1., age*3) + .08 * h.level
        tone = amp * s.hero_light * (.6 + .4*build)
        paint(rgb, c["trunk" if inside else "motorway"], (dist < sign)*tone*1.5, idx)
        paint(rgb, c["paper"], ((dist < .088) | (abs(dist - sign) < .035)) * tone*1.4, idx)
    rgb *= alive
