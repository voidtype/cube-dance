"""Pavlov's Dog. A brass bell rocks across the roof, its clapper striking
on the lead. A beat later a long string of lime drool falls into a purple
bowl. The dog learns to dribble sooner, then starts anticipating the bell.
On the drop both jowls let go and the bowl bounces up to catch them.
Next time the splash climbs all the way back and rings the bell itself."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pavlov's Dog", "artist": "Urbandawn", "bpm": 174.0, "seconds": 278}
SWATCHES = {"slime":"#a1ff00", "gleam":"#eeffbd", "dish":"#6605ff",
            "brass":"#ff9d00", "lip":"#c86fff"}
KNOBS = {"Swing":Knob(1.,.22,1.3), "Drool":Knob(1.,.4,1.7)}
PADS = {"Ding":Pad("fire","brass"), "Slobber":Pad("hold","slime")}


def setup(cube):
    x,y,z = cube.xyz.T
    front = z>.94
    top = np.flatnonzero(front & cube.rails & (y>0) & (abs(x)<=1.01))
    jowl = np.flatnonzero(front & cube.corners & (y>0))
    post = np.flatnonzero(cube.posts & front)
    dish = np.flatnonzero((y<0)&(cube.corners|cube.rails)&(z>-.42))
    # Unwrap the sides of the bowl, keeping its two ends joined at the front.
    u = np.where(abs(x)<1.01,abs(x),1.0+np.maximum(0,1.27-z))
    return dict(hero=Hero("lead",316,816),score=Score(),top=top,post=post,jowl=jowl,dish=dish,
                echo=np.flatnonzero(cube.rails & (y>0) & (abs(z)<1.01) & (abs(x)>.99)),
                x=x, y=y, z=z, side=(x[post]>0), down=(1-y[post])*.5,
                inner=abs(x[post])<1.15, u=u[dish], mesh=cube.diagonals[jowl],
                time=0., strikes=0, angle=0., speed=0., shine=0., pitch=.5,
                drops=[], wet=np.zeros(2), impact=np.zeros(2), kick=9., snap=9.,
                frombeat=0, flip=1, lesson=0, wave=0., low=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",316,816), time=0., strikes=0, angle=0., speed=0.,
                 shine=0., drops=[], kick=9., snap=9., lesson=0, frombeat=0)
        v["wet"].fill(0)
        v["impact"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop:
        v.update(frombeat=e.beats,lesson=v["lesson"]+1)
        if f.track and f.track.phrase:
            v["lesson"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.16)
    n = e.beats-v["frombeat"]
    swap, answer, act = n//8%2, n//16%2, (s.scene+v["lesson"])%3
    learned = v["lesson"]>=2
    big = max(0.,min(1.,(11-s.since)/3))
    go = max(s.drive,big)
    low = v["low"] = v["low"]+(e.rumble-v["low"])*(1-np.exp(-b/.125))
    v["wave"] += b*(.25+low*1.38)
    v["wet"] *= np.exp(-b/.83)
    v["impact"] *= np.exp(-b/.49)
    v["shine"] *= np.exp(-b/.57)
    if e.snap:
        v["flip"] *= -1

    # The reflex. Falling time is separate from reaction time. Fast
    # retriggers put a second drop on the same thread before the first lands.
    def spit(side, wait, fat):
        v["drops"].append([side,-wait,fat, .92-.39*go+.12*answer])
        v["drops"] = v["drops"][-8:]

    note = h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["shine"]<.56)
    if note or f.pad["Ding"].pressed or s.drop:
        v["pitch"],v["shine"] = h.pitch,1.
        v["strikes"] += 1
        side = (v["strikes"]+swap)%2
        v["speed"] = (2*side-1)*(3.2+2.5*h.pitch)
        delay = 0. if learned else max(.03,1.16-.041*v["strikes"])
        spit(side,delay,.84+.34*h.pitch)
    if s.drop or (e.beat and big) or (f.pad["Slobber"].held and e.beat):
        spit(0,0.,1.32)
        spit(1,0. if not learned else .19,1.32)
        v["wet"][:] = 1.
    elif e.kick and go>.35:
        spit((n+answer)%2,0.,1.)
    if learned and e.snap and go>.38:
        spit(int(v["flip"]>0),.04,.84)
    if f.pad["Slobber"].pressed:
        spit(0,0.,1.4)
        spit(1,0.,1.4)
    # A damped pendulum. The clapper keeps swinging in the quiet gaps.
    v["speed"] += b*(-9*v["angle"]-1.85*v["speed"])
    v["angle"] += b*v["speed"]
    swing = .64*np.tanh(v["angle"]*f.knob["Swing"]+.58*np.sin(v["time"]*1.32))
    hit = max(v["shine"],.74*h.level)
    k, snap = v["kick"],v["snap"]
    # Work out the edge of each hanging thread and the bulb on the end.
    i = v["post"]
    d, right = v["down"],v["side"]
    body, gloss = np.zeros_like(d), np.zeros_like(d)
    for drop in v["drops"]:
        side,age,fat,fall = drop
        drop[1] += b
        if age<0 or age>fall+.32:
            continue
        if age<fall:
            v["wet"][side] = max(v["wet"][side],fat)
        if age<fall<=drop[1]:
            v["impact"][side] = 1.
            if learned and big:
                v["speed"] += .9*(2*side-1)
        t = age/fall
        p = .06+.99*t*t
        radius = (.102+.068*t)*fat*f.knob["Drool"]
        dist = abs(d-p)
        bead = np.maximum(0.,np.minimum(1.,(radius-dist)*37))
        thin = (d<p)*(d>max(0.,p-.58-.33*big))*v["inner"]*.47
        mask = (right==side)
        body = np.maximum(body,mask*np.maximum(thin,bead))
        gloss = np.maximum(gloss,mask*(dist<radius*.41)*(~v["inner"]))
    v["drops"] = [a for a in v["drops"] if a[1]<a[3]+.32]
    # The kick kicks the dish up both posts. A clap scissors the streams,
    # spraying a comb of droplets that hangs just above the cut.
    foot = np.abs(1-d-.83*min(k,.93))
    spring = (foot<.19)*max(0.,1-k)*go
    slap = abs(d-(.12+1.23*snap))
    cut = (slap<.21)*max(0.,1-snap)*go
    if act==2:
        cut *= np.where(right==(v["flip"]>0),1.,.28)
    bounce = v["impact"][right.astype(int)]
    back = (d>1-(.28+.55*learned)*bounce)*bounce
    if learned and big:
        back = np.maximum(back,(abs(d-(1-(v["time"]%1)))<.19)*big)
    stem = (body*(1-cut)*.83)[:,None]*c["slime"]+gloss[:,None]*c["gleam"]*.62
    stem += (np.maximum(spring,back)*(1-body))[:,None]*c["dish"]
    stem += (cut*(.20+.54*(np.sin(39*d)>0)))[:,None]*c["lip"]
    rgb[i] = stem

    # Bass moves the bottom of the bowl, including the dark bite out of
    # its rim. The impact sends an asymmetric splash into the middle.
    i,u = v["dish"], v["u"]
    offset = .21*np.sin(v["wave"])*np.sign(v["x"][i])
    gap = u+offset*(1+swap)-(.44+.77*low)
    rim = (abs(gap)<.24+.16*go+.08*big)
    foot = (abs(u-.18)<.11+.19*low)
    heat = (.43+.47*low+.25*big)
    bowl = c["dish"]*(np.maximum(rim*.98,foot*.79)*heat)[:,None]
    bowl += c["lip"]*((abs(gap)<.095)*(.45+.53*e.thump))[:,None]
    impact = v["impact"][(v["x"][i]>0).astype(int)]
    spray = (abs(u-1.22*impact)<.27)*(impact>.12)
    bowl += c["lip"]*((u<.35+.77*big)*big*.43)[:,None]
    bowl *= (1-.86*spray*impact)[:,None]
    bowl += c["slime"]*(spray*impact*.57)[:,None]
    rgb[i] = bowl
    # The jowls twitch on alternate sides, then pull together.
    i = v["jowl"]
    wet = v["wet"][(v["x"][i]>0).astype(int)]
    tremble = (v["x"][i]*v["flip"]>0)
    hat = min(1.,3*e.air)*max(0.,1-5*abs(f.audio.beat-.52))
    jaws = c["slime"]*(wet*(~v["mesh"])*(.31+.23*go))[:,None]
    jaws += c["gleam"]*(v["mesh"]*hat*tremble*.74)[:,None]
    jaws += c["brass"]*(v["mesh"]*e.crack*(1-tremble)*go*.78)[:,None]
    rgb[i] = jaws
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))

    # A bell with a hollow mouth, flared rims and a free clapper.
    i = v["top"]
    x = v["x"][i]
    shoulder = abs(x-swing)
    width = .28+.18*hit+.15*big
    lip = abs(shoulder-width)
    delta = abs(x-swing-.22*np.tanh(v["speed"]))
    shell = (lip<.115+.09*big) | ((shoulder<width)&(v["y"][i]>1.14))
    bell = c["brass"]*(shell*(.53+.42*hit+.20*big))[:,None]
    bell += c["gleam"]*((delta<.085+.083*hit)*(.48+.51*hit))[:,None]
    rgb[i] = bell*s.hero_light
    # A damped second ring travels down both sides of the roof.
    q = v["z"][v["echo"]]
    crest = abs(q-(2.35*v["shine"]-1.24))
    rgb[v["echo"]] = c["brass"]*((crest<.24+.23*big)*hit*(.3+.47*go)*s.light)[:,None]
    # Limit hot overlaps when the returning splash meets the next downstroke.
    np.minimum(rgb, .74, out=rgb)
    rgb *= .85*min(1.,.19+3*f.energy)
