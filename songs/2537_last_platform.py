"""Ghost Voices in a shuttered station. Each call lights a broken violet nameplate
and a figure in a passing carriage window. Cold door seals part on the drop,
wrap round the jambs and take the waiting figures with them. The next train opens
from its ends. On the third the two trains pass through each other."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Ghost Voices", "artist": "Virtual Self", "bpm": 120.0, "seconds": 266}
SWATCHES = {"tile": "#007658", "glass": "#00edcc", "neon": "#7b2eff", "ghost": "#e4dfff"}
KNOBS = {"timetable": Knob(1.,.35,2.), "door width": Knob(1.,.45,1.35)}
PADS = {"open": Pad("fire","neon"), "express": Pad("hold","glass")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Each pair of rails is a platform. The door track turns the corner at both ends.
    side = abs(z)<abs(x)
    rail = np.flatnonzero(cube.rails)
    post = np.flatnonzero(~cube.rails)
    u = np.where(side,-z*np.sign(x),x*np.sign(z))[rail]
    depth = np.where(z[rail]>.73,1.,np.where(side[rail],.51,.26)).astype(np.float32)
    up = (y[post]+1)*.5
    pier = (x[post]>0)*1 + (z[post]<0)*2
    return dict(hero=Hero("lead",360,1140), score=Score(), rail=rail, post=post,
                u=u, far=abs(u), depth=depth, top=y[rail]>0, side=side[rail], up=up,
                face=z[post]>0, pier=pier, edge=abs(x[post])>abs(z[post]),
                fronts=~side[rail]&(z[rail]>0), lace=cube.diagonals[post],
                grout=np.cos(28*u)>.06, panes=np.array([0.,.47,1.16,1.63],np.float32)[pier],
                sign=np.zeros(9,np.float32), cell=np.minimum(8,((u+1)*4.5).astype(int)),
                people=np.zeros(4,np.float32), height=np.full(4,.5,np.float32),
                time=0., train=0., speed=.18, open=99., chapter=0, start=0, beat=9.,
                clap=9., last=.5, note=9., low=0., count=0)


def paint(rgb,i,tone,a):
    on = np.flatnonzero(a>.01)
    rgb[i[on]] += tone*a[on,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",360,1140),open=99.,beat=9.,clap=9.,start=0,chapter=0,
                 count=0,note=9.,speed=.18,train=0.)
        v["sign"][:] = v["people"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,chapter=s.drops)
        if f.track and f.track.phrase:
            q = f.track.phrases
            v["chapter"] = max(1,sum(p.kind=="chorus" and (not j or q[j-1].kind!="chorus")
                                      for j,p in enumerate(q) if p.time<=f.track.phrase.time))
    v["open"] = 0. if s.drop or f.pad["open"].pressed else v["open"]+b
    v["beat"] = 0. if e.kick or s.drop else v["beat"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.084))
    v["time"] += b
    age,k,clap,low = v["open"],v["beat"],v["clap"],v["low"]
    n,chapter = e.beats-v["start"],v["chapter"]
    act = (s.scene+chapter)%3
    landing = np.clip((10-age)/2,0,1)
    go = max(s.drive,landing)
    v["note"] += b
    v["sign"] *= np.exp(-b/.84)
    v["people"] *= np.exp(-b/1.48)
    # Hold the last vowel in the station sign. Distinct pitches get their own pane.
    if h.note or (h.on and abs(h.pitch-v["last"])>.115 and v["note"]>.19):
        v["last"],v["note"] = h.pitch,0.
        v["count"] += 1
        cell = int(np.clip(round(1+6*h.pitch),1,7))
        if n//8%2:
            cell = 8-cell
        v["sign"][cell] = 1.
        v["sign"][cell+(-1 if v["count"]%2 else 1)] = .52
        p = v["count"]%2
        v["people"][p] = 1.
        v["height"][p] = .37+.4*h.pitch
        if go>.55:
            v["people"][3-p] = .78
            v["height"][3-p] = .84-.31*h.pitch
    if s.drop or f.pad["open"].pressed:
        v["people"][:] = 1.
    # The train brakes into the station, then two ranks of windows pull out.
    speed = (1.35 if f.pad["express"].held else .14+.44*go+.45*low)*(1.-landing)
    v["speed"] += (speed-v["speed"])*(1-np.exp(-b/.38))
    v["train"] += v["speed"]*b*f.knob["timetable"]*(-1 if n//16%2 else 1)
    train = v["train"]
    i,d,top,depth = v["rail"],v["u"],v["top"],v["depth"]
    window = d*(1.4 if act==1 else 1.97) - train + .21*v["side"]
    if act==0:
        window = np.where(top,window,-d*1.97-train)
    pane = abs(window-np.rint(window))
    lit = (pane<.135+.056*low)
    paint(rgb,i,c["tile"],v["grout"]*depth*(.53+.22*go)*(~lit)*(~v["side"] | ~top))
    paint(rgb,i,c["glass"],lit*depth*(.32+.34*go)*(1-.79*landing))
    # Kick shakes the sleepers inwards. Snare throws a reflection across the roof.
    track = abs(v["far"]-.92+1.42*k)
    paint(rgb,i,c["neon"],~top*(track<.25)*(.24+.76*go)*depth)
    direction = 1 if n//8%2 else -1
    arc = abs(d*direction+.86-2.7*clap)
    paint(rgb,i,c["ghost"],top*(arc<.27)*depth*max(0.,1-clap)*(.37+.48*go))
    hat = min(1.,3*e.air)*max(0.,1-abs(f.audio.beat-.5)*4.6)
    paint(rgb,i,c["glass"],top*v["side"]*(pane>.39)*hat*.8)
    # Doors. A single wide opening, a reversed pair, then split folding leaves.
    j,up,pier = v["post"],v["up"],v["pier"]
    front = v["face"]
    w = np.where(front,1.,.36).astype(np.float32)
    fold = np.minimum(up,1-up)*2
    if landing or go>.28:
        span = .25+.49*low+.28*e.thump
        if landing:
            span = .09+1.52*min(1.,age/1.72)**.72-.83*max(0.,min(1.,(age-5)/2))
            span += .12*np.sin(age*3.14)
        elif act==2:
            span += .47*(n%4==3)
        span = min(1.86,span*f.knob["door width"])
        if chapter%3==2:
            span = 1.82-span
        dist = v["far"]-span
        jamb = 1.+fold-span
        if chapter%3==0 and chapter:
            dist = np.where(top,v["far"]-(1.8-span),dist)
            jamb = np.where(up>.5,1.+fold-(1.8-span),jamb)
        # Black rubber seal, violet panel, luminous leading edge.
        bright = (.52+.48*landing)*go
        paint(rgb,i,c["neon"],(abs(dist+.17)<.24)*depth*bright)
        paint(rgb,i,c["ghost"],(abs(dist)<.061)*depth*bright)
        paint(rgb,j,c["neon"],(abs(jamb+.17)<.25)*w*bright)
        paint(rgb,j,c["ghost"],(abs(jamb)<.083)*w*bright)
    # Figures visible only in the light of a passing window, except when called.
    # The platform edge rises with the sub. A passenger boards in two movements.
    phase = v["panes"]-train+.18*up
    show = abs(phase-np.rint(phase))<.24
    base = .08+.28*low
    paint(rgb,j,c["tile"],(up<base)*w*(.68+.45*go)*(v["edge"] | v["lace"]))
    paint(rgb,j,c["glass"],(abs(up-base)<.062)*go*w*(.44+.36*low))
    board = np.clip((age-1.3-pier*.62)/2.,0,1)*landing
    height = v["height"][pier]+.18*board+.038*np.sin(v["time"]*.85+pier)
    presence = np.maximum(v["people"][pier],show*(.48+.28*go))
    presence = np.maximum(presence,landing*(1.-.78*board))
    reach = height-up
    body = (reach>.085)&(reach<.37)&(v["edge"] | (reach<.18))
    paint(rgb,j,c["neon"],body*presence*w*(.67+.42*go))
    paint(rgb,j,c["glass"],v["lace"]*show*w*(.31+.35*go)*(up>.5))
    rgb *= s.light*(1-.25*h.shine)
    # Letters break up, leaving a brighter echo on the passenger's face.
    sign = v["sign"][v["cell"]]
    paint(rgb,i,c["ghost"],top*v["fronts"]*sign*s.hero_light)
    paint(rgb,j,c["ghost"],(abs(reach)<.057)*presence*w*s.hero_light)
    paint(rgb,j,c["neon"],(abs(reach-.14)<.084)*front*v["people"][pier]*s.hero_light)
    rgb *= (.21+.79*np.clip(s.togo/8,0,1))*min(1.,.22+3*f.energy)
