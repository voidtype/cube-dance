"""The Next Chapter. The MC thumbs an ivory folio hinged at the rear left.
Each syllable turns another leaf and strikes a line of ink on a front margin.
The kick stamps an underline and the snare flicks loose corners. The covers
meet in darkness, opening onto scarlet. The next chapter folds from both ends,
then the whole book is read backwards."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Next Chapter", "artist": "Mat Zo/MC GQ", "bpm": 128.0, "seconds": 314}
SWATCHES = {"leaf": "#ffe4a8", "ink": "#1439bc", "rubric": "#ff1708",
            "gilt": "#ec8120", "paper": "#fff9db"}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # A page sweeps the two adjoining walls opposite its binding. Measure
    # the angle at the hinge, including the bend at the outer corner.
    sheets = []
    for hand in (1, -1):
        front = z > .746
        wall = (x*hand > .746) | front
        rail = np.flatnonzero(wall & ~cube.posts)
        theta = np.arctan2(.93+hand*x[rail], .93+z[rail]) * (4/np.pi)
        sheets.append((rail, theta, y[rail] > 0, front[rail]))
    post = np.flatnonzero(cube.posts & (z > 0))
    margin = np.flatnonzero((z > .74) & ~cube.posts)
    spine = np.flatnonzero(cube.posts & (z < 0) & (x < 0))
    # Broken lines of print, one layout per leaf. Ragged outer ends.
    words = []
    for j in range(8):
        pattern = cube.rng.random(14) > .37
        pattern[1:4] = True
        pattern[-1] = False
        words.append(pattern)
    return dict(score=Score(), mc=Hero("voice", 300, 1110), sheets=sheets,
                post=post, right=x[post] > 0, line=(y[post]+.77)/1.54,
                margin=margin, across=x[margin], heading=y[margin] > 0,
                spine=spine, thread=np.abs(np.sin(9*y[spine])) > .77,
                words=words, time=0., page=0, leaves=[], beat=0, kick=9., flick=9.,
                row=0, old=0, syllable=9., side=1, fold=0.)


def print_on(rgb, idx, colour, amount):
    lit = np.flatnonzero(amount > .012)
    strength, where = amount[lit].astype(np.float32), idx[lit]
    for i in range(3):
        rgb[where, i] += colour[i] * strength


def render(f, rgb):
    d, c = f.state, f.colour
    mc = d["mc"]
    s = d["score"].follow(f, mc)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        d.update(time=0., page=0, leaves=[], beat=0, kick=9., flick=9., row=0,
                 old=0, syllable=9., side=1, fold=0.)
    if s.drop:
        d.update(time=0., leaves=[], beat=0, page=0, side=1)
    d["time"] += db
    d["beat"] += int(e.beat)
    t, beat = d["time"], d["beat"]
    d["kick"] = 0. if e.kick else d["kick"] + db
    d["flick"] = 0. if e.snap else d["flick"] + db
    d["syllable"] += db
    if mc.note:
        d["old"], d["row"] = d["row"], (d["row"]+1+int(3*mc.pitch)) % 6
        d["syllable"] = 0.
        d["side"] *= -1
    impact = min(1., max(0., (11-s.since)/3))
    intro = getattr(getattr(f.track, 'phrase', None), 'kind', '') == 'intro'
    drive = max(impact, s.drive*(.38 if intro else 1.))
    bass = min(1., 1.3*e.rumble)
    d["fold"] += (bass-d["fold"])*(1-np.exp(-db/.22))
    alive = min(1., 3.6*f.energy)
    closing = min(1., max(0., (s.togo-.6)/9))
    reverse = bool(beat//8 % 2) ^ (s.drops >= 3)
    facing = int(beat//16 % 2)
    spread = s.drops >= 2 and (impact > 0 or s.scene % 2 == 0)
    red = max(impact, s.storm if s.drops else 0.)
    age = d["syllable"]
    # A sparse instrument turns one leaf every other beat. Syllables
    # interrupt that motion with much faster pages, including in the break.
    if mc.note or s.drop or (e.beat and beat % (2 if drive > .45 else 4) == 0 and age > .64):
        d["page"] += 1
        d["leaves"] = [[0., (.63+.26*drive if mc.note else .35+.17*drive),
                         d["page"] % 8, reverse]] + d["leaves"][:1]
    d["leaves"] = [a for a in d["leaves"] if a[0] < 1.25]
    for leaf in d["leaves"]:
        leaf[0] += db*leaf[1]
    for hand in ([facing, 1-facing] if spread else [facing]):
        rail, theta, top, front = d["sheets"][hand]
        # One edge curls in advance of the other. Ink moves with the paper.
        a = theta + np.where(top, .12, -.12)*np.sin(t*1.5)
        paper = np.zeros_like(theta)
        ink = np.zeros_like(theta)
        glint = np.zeros_like(theta)
        for k, (p, speed, number, backwards) in enumerate(d["leaves"]):
            pos = 1.97*(1-p)**2 if backwards else 1.9*(2*p-p*p)
            gap = (a-pos)*(-1 if backwards else 1)
            edge = np.clip((.092-np.abs(gap))*37, 0, 1)
            body = (gap < -.12) & (gap > -.47-.11*drive)
            mark = d["words"][number][np.clip((-gap*18).astype(int), 0, 13)]
            strength = (1., .49)[k]*min(1., (1.25-p)*4)
            np.maximum(paper, body * ~mark * strength, out=paper)
            np.maximum(ink, body * mark * strength, out=ink)
            np.maximum(glint, edge * strength, out=glint)
        scale = np.where(front, 1., .57)*(.63 if hand != facing else 1.)
        if intro:
            scale *= top | (beat >= 16)
        print_on(rgb, rail, c["leaf"], paper*scale*(.51-.29*red))
        print_on(rgb, rail, c["ink"], ink*scale*(.85-.48*impact))
        print_on(rgb, rail, c["paper"], glint*scale*(.69+.12*mc.level))
    # Gold stitches bind the back, while the front columns carry the text.
    print_on(rgb, d["spine"], c["gilt"], d["thread"]*(.11+.19*drive))
    a, top = d["across"], d["heading"]
    y, right = d["line"], d["right"]
    gutter = .48 + .20*np.sin(t*np.pi/4)
    # Scarlet flyleaf. The second book opens from the gutter outwards.
    if red > .15:
        page = np.abs(a) if spread else a*(1 if reverse else -1)
        end = (.28 + .49*impact + .18*d["fold"]) if spread else (-.24+1.05*impact+.35*d["fold"])
        spread_edge = np.where(top, page, -page if not spread else page)
        # Leave a cut in the red paper where the moving type will land.
        cut = np.abs(a - d["side"]*gutter) < .23+.27*mc.pitch
        print_on(rgb, d["margin"], c["rubric"], (spread_edge < end)*~(cut & top)*red*1.04)
        open_leaf = (right == bool(facing)) if not spread else (np.abs(y-.5) > .18)
        print_on(rgb, d["post"], c["rubric"], open_leaf*red*(.57+.42*impact))
    # Bass dog-ears fold down diagonally. The snare snaps them back over.
    depth = np.where(right ^ reverse, y, 1-y)
    dogear = depth < .07 + .25*d["fold"]
    print_on(rgb, d["post"], c["ink"], dogear*drive*(.49+.49*bass))
    loose = np.abs(depth - 1.33*d["flick"]) < .113
    print_on(rgb, d["post"], c["leaf"], loose*.78*drive*np.exp(-d["flick"]*1.65))
    # A kick draws a rule, held in the paper for the rest of that beat.
    stroke = a*(-1 if reverse else 1) + .95
    reach = min(1.97, 4*d["kick"])
    rule = (stroke < reach) & (stroke > reach-.72)
    print_on(rgb, d["margin"], c["gilt"], rule*~top*drive*(.33+.64*e.thump))
    # Hat catches the cut edge of the top leaves off the beat.
    off = max(0., 1 - abs(f.audio.beat-.5)*5)
    print_on(rgb, d["margin"], c["leaf"], top*(np.abs(a) > .71)*e.air*off)
    rgb *= alive*s.light*(.14+.86*closing)*(.96-.2*mc.level+.19*impact)*(.64 if intro else 1.)

    # A spoken line lights up against the opposite ink margin. Each
    # syllable indents a different length of the heading.
    line = np.abs(y - (d["row"]+.5)/6)
    prev = np.abs(y - (d["old"]+.5)/6)
    hit = np.exp(-age/.43)
    shine = alive*s.hero_light*(.27+.73*closing)
    print_on(rgb, d["post"], c["ink"], (prev < .056)*(right != (d["side"] > 0))*shine*(.48+.22*drive))
    print_on(rgb, d["post"], c["paper"], (line < .067+.052*hit)*shine*
             np.where(right == (d["side"] > 0), 1., .36)*(.45+.44*mc.level+.28*hit))
    typebar = np.abs(a - d["side"]*gutter) < .12+.27*mc.pitch
    print_on(rgb, d["margin"], c["paper"], typebar*top*shine*(.2+.81*hit))
