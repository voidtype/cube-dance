"""Sweat test. A pink porcelain dummy, bolted upright in a silver testing rig.
The bass shifts its hips. Each squeak distorts one row of turquoise beads and
a clap wrings a silver sleeve down its arm. The kick pulls the rubber mat taut.
At release all the sweat falls together, stretches, hits the mat and springs
back. Next test, the ceiling is sticky too. Then each limb gets its own gravity.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sweat - SOPHIE Remix", "artist": "SONIKKU, LIZ, SOPHIE", "bpm": 127.0, "seconds": 258}
SWATCHES = {"vinyl": "#ff167f", "blush": "#ff91bb", "gel": "#00efdb", "silver": "#c4deff", "glint": "#e8fff8"}
KNOBS = {"elastic": Knob(1, .45, 1.6), "beads": Knob(1, .55, 1.45)}
PADS = {"release": Pad("fire", "gel"), "wring": Pad("hold", "silver")}


def setup(cube):
    x, y, z = cube.xyz.T
    posts = []
    for sx, sz in ((-1,1),(1,1),(1,-1),(-1,-1)):
        i = np.flatnonzero(cube.posts & (x*sx > 0) & (z*sz > 0))
        posts.append((i, y[i], (abs(x[i]) > 1.15), abs(z[i]) > 1.15))
    rails = np.flatnonzero(cube.rails)
    u = np.where(abs(x[rails]) < 1.01, x[rails], z[rails])
    return dict(score=Score(), hero=Hero("lead", 300, 710), posts=posts, rails=rails, u=u,
                top=y[rails]>0, front=z[rails]>.94, side=abs(x[rails])>1.01,
                corner=np.flatnonzero(cube.corners), x=x, y=y, z=z, diag=cube.diagonals,
                t=0., hit=9., snap=9., note=9., pour=99., row=1, flip=1, pitch=.5,
                start=0, test=0, bass=0., swing=0.)


def light(rgb, i, colour, amount):
    lit = np.flatnonzero(amount > .008)
    rgb[i[lit]] += amount[lit,None]*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hit=9., snap=9., note=9., pour=99., start=0, test=0, bass=0., hero=Hero("lead",300,710))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["t"] += dt
    v["pour"] += dt
    if s.drop:
        v.update(start=e.beats, test=s.drops)
        if f.track and f.track.phrase:
            v["test"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08))
    if s.drop or f.pad["release"].pressed:
        v["pour"] = 0.
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+dt
    v["snap"] = 0. if e.snap or f.pad["wring"].pressed else v["snap"]+dt
    if e.snap:
        v["flip"] *= -1
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.26):
        v.update(row=(v["row"]+1+int(2*h.pitch))%4, note=0., pitch=h.pitch)
    n, t, age = e.beats-v["start"], v["t"], v["pour"]
    act = (s.scene+max(0,v["test"]-1))%3
    hand = 1 if n//8%2 else -1
    bounce = age < 8 or (s.storm>.62 and age < 200)
    slam = max(0., min(1., (10-age)/2))
    go = max(s.drive, slam)
    tension = max(.14,min(1.,s.togo/8)) if s.since>12 else 1.
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.16))
    bass = min(1.,v["bass"])
    v["swing"] += dt*(.6 + go*(1.4+1.4*bass))
    hip = (.08+.33*bass)*np.sin(v["swing"])*(.48+.52*bounce)
    snap = v["snap"] if not f.pad["wring"].held else t%1
    k = v["hit"]
    note = max(np.exp(-v["note"]/.48), .6*h.level)
    jelly = np.sin(18*v["note"])*note*f.knob["elastic"]
    heat = .34+.23*(n//16%3)+.2*bass
    pink = c["vinyl"]*heat+c["blush"]*(1-heat)
    # The collision is common to the drops on the first test. On later
    # tests one side rebounds up to the lid as the other hits the floor.
    impact = 0.
    for j,(i,y,outer,face) in enumerate(v["posts"]):
        sx = (-1,1,1,-1)[j]
        front = j<2
        main = front and sx == hand
        scale = 1. if front else (.18+.12*go)*go
        if not front and (go < .5 or (not bounce and sx != hand)):
            continue
        waist = -.23+sx*hip
        # Porcelain shoulders, a pinched waist, then a pair of moving hip plates.
        body = (abs(y-waist)<.17+.16*bass) | (abs(y-.63+.3*hip*sx)<.16)
        limb = (abs(y-.03)<.81) & outer & ~face
        light(rgb,i,pink,(body*.72+limb*.22)*scale*(1 if main else .12+.18*go))
        centre = v["flip"]*sx*(.93-2.1*min(1.,snap*1.5))
        sleeve = np.clip((.24-abs(y-centre))*20,0,1)*max(0.,1-snap)
        light(rgb,i,c["silver"],sleeve*scale*(.42+.35*go)*front)
        # Four pores on each limb. The shiny spot sits above the centre
        # of the drop, so the spring changes length without losing its head.
        gel, fleck = np.zeros_like(y), np.zeros_like(y)
        for r in range(4):
            solo = r == v["row"]
            home = -.69+.46*r
            centre = home+.035*np.sin(t*1.7+r)+(.105*jelly if solo else 0.)
            stretch = 0.
            if bounce:
                reverse = (act==1 and sx<0) or (act==2 and (r+j)%2)
                period = (2., 1.5, 2. + .5*(j%2))[act]
                phase = (age + (.16*r if age>8 and n//8%2 else 0.))%period
                high = .85+.36*r
                if age < .65:
                    pos = home-(home+.93)*(age/.65)**2
                    stretch = age*.54
                else:
                    w = ((phase-.65)/period)%1
                    pos = -.93+high*4*w*(1-w)
                    stretch = (.07+.26*abs(1-2*w))*f.knob["elastic"]
                    impact = max(impact,1-min(1.,w*5))
                centre = (-pos if reverse else pos)+.05*jelly
            elif not main and not solo and (not front or go<.35 or (r+n//8)%2):
                continue
            d = y-centre
            size = (.063+.021*bass+.086*solo*note)*f.knob["beads"]
            gel = np.maximum(gel, np.clip((size-abs(d))*45+.5,0,1)*(.56+.42*solo+.24*slam))
            if stretch:
                gel = np.maximum(gel,(abs(d)<stretch)*outer*(.4+.26*slam))
            fleck = np.maximum(fleck,(abs(d-size*.48)<.013+.026*solo)*(.42+.6*solo*note))
        rgb[i] *= (1-.88*gel[:,None])
        light(rgb,i,c["gel"],gel*scale)
        light(rgb,i,c["glint"],fleck*scale)
    # Kick pulls the mat from the edges to the middle. Its shadow stays
    # stretched between the bolts. The roof carries the testing nozzles.
    i,u,top,front = v["rails"],v["u"],v["top"],v["front"]
    d = abs(u)
    mat = abs(d-max(.04,.92-1.45*k))<.22+.1*bass
    strength = np.where(front,1.,np.where(v["side"] & (v["x"][i]*hand>0),.54,.045)).astype(np.float32)
    light(rgb,i,c["vinyl"],(~top)*mat*strength*max(0.,1.3-k)*(.4+.65*go))
    nozzle = u*(2 if n//16%2 else 3)+.1*jelly
    teeth = abs(nozzle-np.rint(nozzle))<.12+.08*e.air
    light(rgb,i,c["silver"],top*teeth*strength*(.28+.35*e.air+.14*go))
    track = u*hand-(1.6*v["pitch"]-.8)
    light(rgb,i,c["gel"],top*front*(abs(track)<.14+.32*note)*(.5+.5*note))
    if bounce:
        spray = abs(d-(.13+.81*impact))<.25+.15*slam
        light(rgb,i,c["gel"],spray*strength*(~top | (act!=0))*(.64+.35*slam))
        light(rgb,i,c["vinyl"],top*~teeth*(d<.26+.52*e.thump)*strength*(.48+.35*slam))
    i = v["corner"]
    feet = v["y"][i]<0
    near = v["z"][i]>0
    cross = v["diag"][i]
    bolt = (v["x"][i]*hand>0) ^ feet
    light(rgb,i,c["vinyl"],(~cross)*near*bolt*(v["z"][i]>1.2)*(.42+.31*go+.28*e.thump))
    light(rgb,i,c["silver"],cross*near*~bolt*(.085+.73*e.crack)*(.5+.5*go))
    if bounce:
        light(rgb,i,c["gel"],(feet ^ bolt)*near*(~cross)*(.28+.42*impact+.24*slam))
    rgb *= (.18+.82*min(1.,f.energy*3))*s.light*tension*(.88+.24*slam)
