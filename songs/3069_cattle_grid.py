"""The Grid. Woolly heads peer down the left post at an electric blue cattle grid.
One hoof probes a bar with each clear tone. A clang runs through the steel and
the flock jumps back. On the drop one sheep rolls over, turning black feet over
cream fleece. Then whole rows follow, taking bites out of the green on the far
bank. Next time they roll both ways at once, even along the roof.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"The Grid", "artist":"Logistics", "bpm":174.0, "seconds":292}
SWATCHES = {"wool":"#ffdc92", "cream":"#fff5d9", "steel":"#1264ed",
            "ring":"#8fefff", "garden":"#00ed59", "leaf":"#9dff29"}
KNOBS = {"fleece":Knob(1.,.62,1.38), "tumble":Knob(1.,.45,1.8)}
PADS = {"roll":Pad("fire","cream"), "graze":Pad("hold","garden")}


def setup(cube):
    x,y,z = cube.xyz01.T
    # Unwrap the front: from the top left down across the grid and up
    # into the garden. Keep the corner lacing together at the bends.
    u = np.where(cube.posts,np.where(x<.5,-y,1+y),np.where(y<.5,x,3-x))
    u = np.where(cube.corners, np.rint(u),u)
    faces = np.flatnonzero((cube.posts|cube.corners|(abs(x-.5)<abs(z-.5))))
    r = np.flatnonzero(cube.rails)
    board = np.where(abs(x[r]-.5)<abs(z[r]-.5),x[r],z[r])
    bar = (board*11).astype(np.int16)
    return dict(score=Score(), hero=Hero("lead",286,565), faces=faces,
                path=u[faces].astype(np.float32),front=z[faces]>.5,
                rails=r,bar=bar,edge=abs(board*11-bar-.5).astype(np.float32),
                top=y[r]>.5,across=(abs(x[r]-.5)<abs(z[r]-.5)),
                near=z[r]>.5,grain=cube.rng.random(len(faces)).astype(np.float32),
                lane=cube.normals[faces,2].astype(np.float32),time=0.,start=0,advance=0.,foot=1,
                kick=9.,snap=9.,low=0.,run=99.,manual=99.,count=0,
                hits=np.zeros(11,np.float32),clang=1,step=0,wait=0.)


def add(rgb,i,c,a):
    j = np.flatnonzero(a>.015)
    rgb[i[j]] += c*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",286,565),time=0.,start=0,advance=0.,
                 kick=9.,snap=9.,low=0.,run=99.,manual=99.,count=0,wait=0.)
        v["hits"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,run=0.,advance=0.,count=s.drops)
    if f.pad["roll"].pressed:
        v["manual"] = 0.
    if e.kick or s.drop:
        v["kick"] = 0.
        v["foot"] *= -1
    if e.snap:
        v.update(snap=0.,clang=v["step"])
    for key in ("time","run","kick","snap","manual","wait"):
        v[key] += b
    n = e.beats-v["start"]
    turn = n//8%2
    hit = np.exp(-v["kick"]/.40)
    surge = np.clip((10-v["run"])/2,0,1)
    go = max(s.drive,surge)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    bass = v["low"]
    fast = bool(v["count"] and (go>.40 or v["run"]<16))
    twin = fast and (v["count"]+n//32)%2==0
    # The note is a particular bar, with a different hoof for a repeated pitch.
    v["hits"] *= np.exp(-b/.74)
    if h.note or (h.on and abs(h.pitch-v.get("pitch",.5))>.16 and v["wait"]>.31):
        step = 1+int(np.clip(h.pitch*9,0,8))
        if step==v["step"]:
            step += 1 if step<9 else -1
        v.update(step=step,wait=0.,pitch=h.pitch)
        v["hits"][step] = 1.
    v["advance"] += b*(.21+.16*bass+.16*hit)*f.knob["tumble"]*(1 if fast else .24)
    # The interval between rollers changes every four bars.
    gap = (.95,.72,1.27,.82)[n//16%4]
    lead = v["advance"]+.056
    if fast and v["manual"]<2:
        lead += gap*(1-np.exp(-v["manual"]*3))
    if not fast and v["manual"]<5:
        lead = v["manual"]*.4
    # Bars move down on the kick. The snare propagates in both directions.
    i,j,d = v["rails"],v["bar"],v["edge"]
    high,across,near = v["top"],v["across"],v["near"]
    span = .146+.069*bass+.055*hit
    close = np.clip((span-d)*26,0,1)
    weight = np.where(across & near,1.,np.where(across,.42*surge,.55*go*near))
    grid = close*weight*np.where(high,.81 if twin else .0,1.)
    wave = np.abs(abs(j-v["clang"])-v["snap"]*8)<1.22
    clang = wave*max(0.,1-v["snap"]*.66)*go
    roll = np.zeros_like(d)
    if fast or v["manual"]<5:
        phase = (np.where(high,1-(j+.5)/11,(j+.5)/11))
        if twin:
            phase = 1-phase
        lag = (lead-phase)/gap
        roll = np.clip(1-abs(lag-np.rint(lag))*5,0,1)*(phase<lead+.09)
    add(rgb,i,c["steel"],grid*(.56+.36*hit+.38*bass))
    add(rgb,i,c["ring"],grid*(.84*clang+roll))
    add(rgb,i,c["ring"],(d<.32)*v["hits"][j]*weight*(~high)*1.3*s.hero_light)
    # A hedge curls round the far upper corner. Its ragged edge swells with
    # the bass, then retreats one scallop at a time as the flock feeds.
    i,u,front = v["faces"],v["path"],v["front"]
    t = v["time"]
    mouth = (int(max(0,lead-1)/gap)%5)*.119 if fast else .0
    if f.pad["graze"].held:
        mouth = .67
    far = 1.04+mouth+.07*np.sin(t*1.57)-.16*bass
    bud = np.sin(34*u+.95*np.sin(t*.85)+.83*v["lane"])
    hedge = (u>far)&(u<2.20+.16*bass)&(bud>-.12+.25*turn)
    bank = np.where(front,1.,max(.44*surge,.34*go))
    hedge &= u > (1.65 if twin else far)
    add(rgb,i,c["garden"],hedge*bank*(.55+.28*bass+.23*hit))
    add(rgb,i,c["leaf"],(abs(u-far)<.083)*bank*(.62+.36*hit))
    # A kick makes the queue recoil. A snare strikes the far gate, rattling
    # a second set of bars down the post and out across the lintel.
    gate = abs(u-2.0)
    spring = abs(gate-(.05+v["snap"]*.68))<.135
    add(rgb,i,c["ring"],spring*bank*go*max(0.,1-v["snap"]*.69))
    # Distance to the nearest sheep. Its feet rotate through the fleece,
    # carving a pair of black cuts which travel with the rolling body.
    if fast:
        q = np.where(u>2,u-3,1-u) if twin else np.where(u>2.65,u-4,u)
        a = np.maximum(0,np.rint((lead-q)/gap))
        centre = lead-gap*a
        dist = q-centre
        showing = q < (1.72 if surge else 1.31)
        if twin:
            showing = (u<1.72)|(u>2.1)
        spin = centre*17
    else:
        recoil = .13*hit+.12*e.crack
        centre = -.132-recoil+.074*np.cos(t*.78)+.17*h.level
        a = np.maximum(0,np.rint((centre-u)/.394))
        dist = u-centre+a*.394
        showing = (u<.25)&(a<3)
        spin = t*.74+a+hit
        if v["manual"]<5:
            dist = np.where(u>-.18,u-lead,dist)
            showing = (u<1.7)
            spin = lead*17
    r = (.129+.036*go+.036*surge+.026*h.level)*f.knob["fleece"]
    if not fast:
        r *= .63 if v["manual"]>=5 else 1.
        showing &= a < (2 if s.opened<16 or go<.4 else 3)
    wool = np.clip((r+.041*(v["grain"]-.5)-abs(dist))*40,0,1)*showing
    feet = abs(abs(dist-.093*np.sin(spin+.4*v["lane"]))-.036)<.012
    light = wool*(~feet)*np.where(front,1.,max(.56*surge,.27*go))
    # Leave a clean dark gap behind each roller.
    if fast:
        rgb[i[(abs(dist)<r+.04)&showing&front]] *= .08
    add(rgb,i,c["wool"],light*(.69+.23*hit+.29*surge))
    add(rgb,i,c["cream"],light*(abs(dist)<.084)*(.24+.58*h.level))
    if not twin and (fast or go>.4):
        # Knots of fleece crowd the upper beam, then shear away in the drop.
        group = np.abs(np.sin(8*(u+.10*hit)+1.9*t))<.60
        add(rgb,i,c["wool"],group*(u>2.38)*front*go*(.66+.26*surge))
    if surge:
        # The grazed hedge peels away in a blue sheet of ringing bars.
        edge = (u-1.07 if not twin else -u)
        wake = (edge>=0)&(edge<.22+.93*min(1,v["run"]/3))&(np.cos(24*edge)>.0)
        add(rgb,i,c["steel"],wake*bank*surge)
    rgb *= s.light*(.22+.78*min(1.,max(0,s.togo/8)))
    # The latest bar rings longer than the steel underneath it.
    i = v["rails"]
    tap = (abs(j-v["step"])==0)&across&near&(~high)&(d<.39)
    add(rgb,i,c["cream"],tap*max(h.level,v["hits"][v["step"]])*s.hero_light)
    rgb *= min(1.,.13+3.4*f.energy)
