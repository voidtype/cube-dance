"""Mr. Brightside. A cheap silver-bordered print, a man on one post, two
figures sharing the other. The voice keeps picking out one face. Each
return to the verse squeezes the pair together as bottle green eats the print.
A chorus rips it from the top. Torn white edges fly apart and amber tape
drags them back. Later tears start at the foot, or tear the pair right out.
"""
import numpy as np
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "Mr. Brightside", "artist": "The Killers", "bpm": 147.93, "seconds": 223}
SWATCHES = {"paper": "#e7ece0", "skin": "#ffddab", "envy": "#009549",
            "stain": "#96ce1c", "tape": "#ff8d03", "fibre": "#fffdf6"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    # Use opposite strips of the same truss for the couple. Seen head on,
    # a tall setback silhouette and a shorter one in the foreground.
    people = []
    for mask in (g.edge == 2, (g.edge == 0) & (x < .95), (g.edge == 0) & (x >= .95)):
        j = np.flatnonzero(mask)
        people.append((j, y[j], x[j]))
    i = np.flatnonzero(np.isin(g.edge, [1, 10]))
    side = np.flatnonzero(np.isin(g.edge, [3, 7, 9, 11]) & ((z > .50) | (g.lane < .33)))
    posts = np.flatnonzero(g.post & ((z > .5) | (g.lane < .47)))
    return dict(h=Hero("voice", 475, 1160), score=Score(), people=people, lip=i,
                across=x[i], top=y[i] > .5, centre=np.abs(x[i]-.5),
                side=side, inward=1-z[side], right=x[side] > .5, high=y[side] > .5,
                teeth=(np.floor(17*(1-z[side]))%2 == 0), posts=posts,
                height=y[posts], front=z[posts] > .5, hand=x[posts] > .5,
                torn=(g.lane[posts]-.5)*.14+.06*np.sin(32*y[posts]),
                edge=(g.lane[i]-.5)*.12+.04*np.sin(45*x[i]),
                corners=np.flatnonzero(g.corner & (z > .5) & cube.diagonals),
                beat=0, time=0., snap=9., kick=9., which=0, age=9., glance=0,
                face=np.zeros(3), envy=0., bass=0., tape=0.)


def paint(rgb, where, colour, light):
    lit = np.flatnonzero(light > .01)
    rgb[where[lit]] += light[lit, None]*colour


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["h"]
    s = a["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(beat=0, time=0., snap=9., kick=9., which=0, age=9.,
                 glance=0, envy=0., bass=0., tape=0.)
        a["face"].fill(0)
    if s.drop:
        a.update(time=0., beat=0, tape=0.)
    elif e.beat:
        a["beat"] += 1
    a["time"] += db
    b = a["beat"]
    swap, pair, act = (b//8)%2, (b//16)%2, s.scene%3
    burst = max(0., min(1., (10-s.since)/2))
    go = max(burst, s.drive)
    first = not s.drops and b < 14
    if first:
        go *= min(1., b/14)
    alive = min(1., 3.8*f.energy)
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+db
    a["snap"] += db
    if e.snap or s.drop:
        a["snap"] = 0.
        a["which"] ^= 1
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-db/.135))
    bass = a["bass"]
    a["age"] += db
    if h.note:
        a["age"] = 0.
        a["glance"] = (a["glance"]+1+int(h.pitch > .63))%3
    a["face"] *= np.exp(-db/.7)
    a["face"][a["glance"]] = max(a["face"][a["glance"]], h.level, 1. if h.note else 0.)
    # Each eight beats a new tear or a repair. First comes a slow tear,
    # later two short rips in opposite directions.
    chorus = max(s.storm, burst)
    phase = (b%8+f.audio.beat)/8
    if s.since < 8:
        phase = s.since/8
    up = (s.drops % 2 == 0) ^ bool(pair)
    pull = min(1., 3.4*phase, 4*(1-phase)) if not swap else .45+.33*np.sin(phase*6.283)
    rip = max(0., (chorus-.56)/.44)
    apart = rip*pull
    a["envy"] += (min(1., .14+.20*s.drops+.005*b)-a["envy"])*(1-np.exp(-db/4))
    envy = a["envy"]
    # The front border splits. The inner edge is irregular along the strips.
    j, x, top = a["lip"], a["across"], a["top"]
    d = a["centre"]+a["edge"]
    lead = np.where(top == up, max(0., pull-.19), min(1., pull+.30))
    gap = d-.41*rip*lead
    margin = (gap > 0) & (d > .09) & ((d > .41) | (x*8 % 1 < .50))
    paint(rgb, j, c["paper"], margin*(.24+.18*(1-envy))*(1-.65*rip))
    paint(rgb, j, c["fibre"], (np.abs(gap) < .105)*rip*(.75+.38*burst))
    # Bass develops the green emulsion from both lower corners towards centre.
    stain = np.clip((d-.47+.30*bass+.062*envy)*24, 0, 1)
    paint(rgb, j, c["envy"], stain*(~top)*(gap > 0)*(.45+.64*bass)*go)
    u = a["kick"]
    if u < .95:
        notch = d if pair else .5-d
        kick = np.clip(1.3-5.6*np.abs(notch-.70*u), 0, 1)
        paint(rgb, j, c["stain"], kick*(~top)*go)
    # The flash catches only the creases and two corners at a time.
    v = a["snap"]
    if v < .86:
        torn = x if a["which"] else 1-x
        paint(rgb, j, c["paper"], (np.abs(torn-1.43*v) < .24)*top*go*(1-.55*v))
        rgb[a["corners"]] += c["paper"]*(.92*go*np.exp(-v/.36))

    # Torn halves fly backwards, adhesive on opposing diagonals pulls them home.
    i, z = a["side"], a["inward"]
    diag = a["right"] == a["high"]
    fly = np.where(diag == swap, .88, .56)*apart
    if rip > .02:
        paint(rgb, i, c["paper"], (np.abs(z-fly) < .12)*rip*(.55+.42*burst))
    a["tape"] += (float(s.drops > 0 and (swap or phase > .66 or rip < .25))-a["tape"])*(1-np.exp(-db/.37))
    length = a["tape"]*(.22+.25*bass)
    paint(rgb, i, c["tape"], (z < length)*(diag == pair)*(.50+.4*go))
    # The film moves by its perforations on the kick.
    paint(rgb, i, c["envy"], a["teeth"]*(~a["high"])*(z < .15+.7*e.thump)*go*.87)

    i, y, near = a["posts"], a["height"], a["front"]
    t = (y if up else 1-y)+a["torn"]
    if rip > .02:
        cut = (phase*2.6 if not swap else phase*3.8 % 1.55)
        if s.drops >= 3:
            cut = 2*phase % 1.35
            t = np.where(a["hand"], 1-t, t)
        seam = np.abs(t-cut)
        paint(rgb, i, c["fibre"], (seam < .17)*rip*(.42+.64*near))
        paint(rgb, i, c["tape"], (np.abs(t-(1.24-phase*1.5)) < .15)*a["tape"]*rip)
        paint(rgb, i, c["envy"], (~near)*(t < apart)*(.40+.42*bass)*rip)
    if v < 1:
        slash = np.where(a["hand"] == a["which"], t, 1-t)
        paint(rgb, i, c["tape"] if s.drops else c["stain"],
              (np.abs(slash-1.3*v) < .13)*go*(.46+.46*near))
    if u < .84:
        paint(rgb, i, c["envy"], (np.abs(y-1.45*u) < .11)*go*(near | (pair & a["hand"])))
    # Leave a black wedge, even through the kick and the snare. As the
    # halves return, two adhesive tabs overlap on opposite sides of the split.
    if rip > .03:
        rgb[j[gap < .015]] *= 1-rip
        tabs = np.abs(gap-.080-.06*(top == (x < .5))) < .066
        rgb[j[tabs]] *= 1-a["tape"]*rip
        paint(rgb, j, c["tape"], tabs*rip*a["tape"]*1.5)
    if s.drops and a["tape"] > .18:
        patch = np.abs(t-(.31 if act == 1 else .55)-.21*(a["hand"] == pair)) < .081
        patch &= near
        rgb[i[patch]] *= 1-a["tape"]
        paint(rgb, i, c["tape"], patch*a["tape"]*1.36)
    rgb *= s.light*min(1., .19+.103*s.togo)*(.87-.26*h.shine)
    # Heads, neck gaps, bodies. The voice displaces one whole face with
    # every syllable, and the print underneath pales in that exposure.
    for k, (i, y, x) in enumerate(a["people"]):
        focus = a["face"][k]
        height = (.72, .79, .45+.21*envy)[k]
        height += .13*focus*(2*h.pitch-1)+.028*np.sin(a["time"]*.53+2*k)
        if rip:
            height += apart*(.10 if k == 0 else -.20)
        if first and k > 0 and b < 4*k:
            continue
        head = np.abs(y-height) < .067+.041*focus
        body = (y < height-.134) & (y > height-.34-.078*bass)
        if rip:
            body &= np.abs(y-.46-.14*np.sin(6.28*phase)) > .17*apart
        tilt = 1. if k == 0 else .67+.24*envy
        paint(rgb, i, c["envy"], body*tilt*(.29+.39*envy))
        paint(rgb, i, c["paper"], body*tilt*(.18+.45*focus)*(1-.78*apart))
        rgb[i[head]] *= .14
        paint(rgb, i, c["skin"] if k else c["paper"], head*(.42+.88*focus))
    rgb *= alive*s.hero_light*min(1., .50+.11*s.togo)
