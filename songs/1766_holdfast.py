"""Hold Ya. In a kelp bed the four fists on the bottom never let go. The current
bends the straps from one side of each post to the other. Each sung note puts a
gold float on a front blade and the kick pulls a knot of light out of every grip.
In the lull the blades curl down. The breaker pins them to the roof, first in one
sheet of streaming gold and then in two opposing combs that meet above the DJ."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hold Ya feat. Whiney", "artist": "Keeno", "bpm": 175.0, "seconds": 307}
SWATCHES = {"kelp": "#97ad08", "sun": "#ffb412", "sea": "#00b680",
            "float": "#fff5ac", "foam": "#9dffda"}
KNOBS = {"swell": Knob(1., .4, 2.), "frond": Knob(1., .55, 1.45)}
PADS = {"breaker": Pad("fire", "foam"), "undertow": Pad("hold", "sea")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    p = np.flatnonzero(cube.posts)
    lane = np.sign(x[p]) * (np.abs(x[p]) - .91) * 9
    bed = np.flatnonzero(cube.corners & (y < 0))
    beams = []
    for sign in (-1, 1):
        i = np.flatnonzero((cube.rails | (cube.corners & (sign > 0))) & (sign*y > 0))
        across = np.abs(x[i]) < np.abs(z[i])
        u = np.where(across, x[i], z[i])
        beams.append((i, u, across, z[i], x[i], np.abs(y[i]) > .91))
    return dict(hero=Hero("voice", 300, 920), score=Score(), post=p, lane=lane,
                y=(y[p]+1)*.5, side=np.sign(x[p]), front=z[p]>0, bed=bed, near=z[bed]>0,
                lace=cube.diagonals[bed], beams=beams, clock=0., kick=10., slap=10.,
                breaker=20., note=0, floats=[], bass=0., tug=0., sway=0.)


def paint(rgb, i, a, colour):
    k = np.flatnonzero(a > .012)
    rgb[i[k]] += a[k, None] * colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=10., slap=10., breaker=20., floats=[], hero=Hero("voice",300,920))
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt / s.span
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["breaker"] = 0. if s.drop or f.pad["breaker"].pressed else v["breaker"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.24))
    v["tug"] += (float(f.pad["undertow"].held)-v["tug"])*(1-np.exp(-b/.38))
    v["clock"] += b
    t, age, low = v["clock"], v["breaker"], v["bass"]
    wave = min(1., max(0., (10-age)/2))
    go = max(wave, s.drive)
    part = (s.scene+s.drops) % 4
    second = s.drops >= 2
    if f.track and f.track.phrase and wave:
        second = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                     for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) >= 2
    v["sway"] += b*(.22+(.34+.1*(part==2))*go+.24*low)*f.knob["swell"]*(1-2*v["tug"])
    phase = v["sway"]
    lean = np.sin(phase)
    pull = abs(lean)*(.35+.65*go)
    # The lacing is the pale part of a clenched holdfast. It tightens first.
    knot = (.31+.29*pull+.36*low+.35*e.thump)*(.12+.88*v["near"])
    paint(rgb,v["bed"],knot*(~v["lace"]),c["kelp"])
    paint(rgb,v["bed"],v["lace"]*knot*(.04+.68*e.thump+.6*wave),c["foam"])

    # Sunlight refracted in broken caustics under the leaves. Bass widens the pools.
    i,u,across,z,x,outer = v["beams"][0]
    ray = u+.24*np.sin(phase+z*2.3)+.18*np.cos(3*x-.51*t)
    pool = np.abs(np.sin((3.8+1.5*(part==3))*ray+.35*t+outer*.43))
    paint(rgb,i,(pool < .14+.29*low+.06*go)*(.32+.39*low+.18*go)*(z>-.22),c["sea"])
    paint(rgb,i,(abs(abs(u)-.88+.92*v["kick"])<.17)*(z>0)*go*max(0.,1-v["kick"])*.67,c["foam"])

    # Each blade trails further behind its base as it grows. Its edge rolls
    # round the truss and the reverse side catches the green daylight.
    i,y,side,front = v["post"],v["y"],v["side"],v["front"]
    curl = np.sin(phase-y*(2.9+go)+side*.54+(~front)*1.8)
    length = (.33+.24*go+.12*low+.22*side*lean+.12*h.shine+.44*wave-.32*v["tug"])
    length = np.minimum(1.1,length*f.knob["frond"])
    gap = length-y+.072*curl*v["lane"]
    leaf = np.clip(gap*30,0,1)*(front | ((side*lean>0) & (wave+go>.45)))
    fold = np.abs(v["lane"]-.89*curl)
    lit = leaf*(fold < .78+.19*low)*(.48+.37*go+.22*low)*(.54+.46*front)
    ribs = np.sin(21*y-2.4*phase+side*2+1.6*curl)
    paint(rgb,i,lit*(.68+.32*ribs),c["kelp"])
    paint(rgb,i,lit*(ribs>.49)*(.58+.42*e.air),c["sun"])
    paint(rgb,i,leaf*(fold>1.32)*(ribs<-.52)*(.28+.43*go),c["sea"])
    jet = 1.04*v["kick"]-y
    paint(rgb,i,np.clip(1-abs(jet)/.19,0,1)*go*(front | (side*lean<0))*.83,c["foam"])
    paint(rgb,i,(abs(gap)<.042)*front*(.44+.45*h.level),c["sun"])

    # The breaker rolls over the front lintel, followed by a travelling
    # fringe. Snare rips the fringe apart from the middle out.
    i,u,across,z,x,outer = v["beams"][1]
    spread = max(wave,s.storm*.81)
    d = np.where(across,u,-z*np.sign(x))
    stream = abs(d) if (second and wave) or part==3 else d*(1 if part<2 else -1)
    comb = np.sin(stream*(10 if second else 6)-phase*3+outer*.88+x*.6)
    tip = (comb > .78-.67*spread)*(.09+.77*spread)*((z>.2) | ((wave>.5) & ~across))
    paint(rgb,i,tip,c["sun"])
    paint(rgb,i,tip*(comb>.64)*(.44+.5*low),c["kelp"])
    foam = np.abs(abs(u)-1.32*v["slap"])
    paint(rgb,i,(foam<.21)*max(0.,1-v["slap"])*go*(z>.1)*.85,c["foam"])
    if age < 2.5:
        lip = abs(stream-(1.1-age*.86 if second else age*1.12-.96))
        paint(rgb,i,np.clip((.42-lip)*6,0,1)*wave*(z>0),c["foam"])
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*(.94-.14*h.shine+.26*wave)

    # Floats catch the sung syllables at their own heights, then lift free.
    if h.note or f.pad["breaker"].pressed:
        v["note"] += 1
        v["floats"] = v["floats"][-3:]+[[0.,.17+.52*h.pitch,1 if v["note"]%2 else -1]]
    for a in v["floats"]:
        rise = a[1]+.17*a[0]**1.4
        d = np.abs(y-rise)
        mark = np.clip((.12-d)*28,0,1)*front*((side==a[2]) | (wave>.5 and second))
        paint(rgb,v["post"],mark*max(0.,1-a[0]/2.4)*s.hero_light*1.35,c["float"])
        a[0] += b
    v["floats"] = [a for a in v["floats"] if a[0]<2.4]
    rgb *= min(1.,.21+3.7*f.energy)
