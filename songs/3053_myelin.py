"""Bad Brains seen through a microscope. Two strings of plump lilac sheaths
meet at the crown. Each growl prises open a fresh pair, exposing a live orange
core. Kicks buck the fibre downwards, snares peel the insulation up the sides.
Without drums it heals from the tips. When the weight comes back the split
runs the entire length and shorts out through the depth rails. On the next
rupture the loose sleeves walk back up the nerve against the current.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Bad Brains", "artist": "June Miller", "bpm": 172.0, "seconds": 245}
SWATCHES = {"sheath": "#ba83ff", "nerve": "#5311ff", "raw": "#ff4005", "salt": "#ffdc87"}
KNOBS = {"peel": Knob(1, .35, 1.55), "twitch": Knob(1, .2, 1.6)}
PADS = {"split": Pad("fire", "raw"), "suture": Pad("hold", "sheath")}


def reset(v):
    v.update(hero=Hero("bass", 76, 253), tear=np.zeros(16, np.float32),
             age=100., burst=0, start=0, hit=8., snap=8.,
             drift=0., focus=1, rest=0., ready=False, flip=1, fall=0.)


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    sides = cube.rails & (abs(z)<abs(x))
    i = np.flatnonzero(~sides)
    j = np.flatnonzero(sides)
    # A folded preparation. Equally spaced nodes on the two descending arms.
    u = np.where(abs(x)>abs(y), 1-.5*y, np.where(y>0, .5*abs(x), 2-.5*abs(x)))
    v = dict(score=Score(), i=i, j=j, u=u[i].astype(np.float32),
             right=(x[i]>0), front=z[i]>0, diag=cube.diagonals[i],
             lane=(abs(x[i])+abs(z[i])+abs(y[i])-np.minimum(abs(x[i]),abs(y[i]))>1.88),
             reach=(1-z[j])*.5, fork=(x[j]*y[j]>0), top=y[j]>0)
    reset(v)
    return v


def put(rgb, i, colour, power):
    k = np.flatnonzero(power>.012)
    led, a = i[k], power[k].astype(np.float32, copy=False)
    for ch in range(3):
        rgb[led,ch] += colour[ch]*a


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        reset(v)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["age"] += b
    # There are no labelled choruses. Listen for a sustained rest, then
    # the first heavy attack. Also catch a cut straight into a loud bridge.
    v["rest"] = v["rest"]+b if e.drive<.48 else 0.
    if v["rest"]>5:
        v["ready"] = True
    returning = (v["ready"] and e.drive>.72 and (e.kick or h.note or e.beat))
    if s.drop or ((returning or e.drop) and v["age"]>23):
        v.update(age=0., burst=v["burst"]+1, start=e.beats, ready=False)
    if f.pad["split"].pressed:
        v.update(age=0., start=e.beats)
    age = v["age"]
    surge = max(0., min(1., (11-age)/3))
    go = max(s.drive, surge, .68*e.drive)
    n = e.beats-v["start"]
    scene = (n//32 + v["burst"])%4
    mirror,paired = n//8%2,n//16%2
    v["hit"] = 0. if e.kick or age==0 else v["hit"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["flip"] *= -1
    v["fall"] += (e.rumble-v["fall"])*float(1-np.exp(-b/.23))
    low = v["fall"]
    v["drift"] += b*(.16+.55*go)*(.32+low)*f.knob["twitch"]
    v["tear"] *= np.exp(-b/(1.2+1.3*go))
    if h.note or f.pad["split"].pressed:
        # Open a new node with every rasp, including a repeated pitch.
        place = (int(5*h.pitch)+1+v["focus"])%8
        v["focus"] = place
        side = (place+mirror+n)%2
        v["tear"][place+8*side] = 1.
        v["tear"][place+8*(1-side)] = 1. if paired else .48
    i,u = v["i"], v["u"]
    right,front = v["right"],v["front"]
    side = np.where(right,1.,-1.).astype(np.float32)
    phase = v["drift"]
    # A snare prises the two halves apart, the kick sends a buckle down.
    buckle = np.clip(1-abs(u-2.55*v["hit"])/.51,0,1)
    shear = np.clip(1-abs(u-2+2.1*v["snap"])/.59,0,1)
    shift = .042*np.sin(u*5-phase*3+side*1.6)
    shift += (.14*buckle-.18*shear*side*v["flip"])*go*f.knob["twitch"]
    if scene==2 or (v["burst"]>=2 and age<16):
        shift += .18*np.sin(phase*2-u*4+side)
    elif scene==3:
        shift += .14*np.cos(phase*3+u*3)*side
    q = (u-shift)*4
    cell = np.clip(np.floor(q).astype(int),0,7)
    a = np.abs(q-cell.astype(np.float32)-.5)
    focus = (cell==v["focus"])
    wound = np.maximum(v["tear"][cell+8*right], focus*h.level*.9)
    # The break propagates down the fibre, then reverses on the next return.
    wave = 2-u if v["burst"]%2==0 else u
    rip = np.clip((age*2.6+.48-wave)*3,0,1)*surge
    split = np.clip((wound+.65*rip)*f.knob["peel"],0,1)
    if f.pad["suture"].held:
        split *= .06
    lip = .04+.29*split+.055*low
    jacket = (a>lip)&(a<.35)&(~v["diag"])
    live = (a<lip-.025)
    weight = np.where(front,1.,np.float32(.04+.46*go)*((cell+mirror)%4==0)*((buckle+shear+rip)>.28))
    # Let complete groups die away between lesions. The still-live patch
    # changes arms every eight beats and fills both on a rupture.
    flow = np.sin(4.8*u+phase*1.55*(1-2*mirror)+side*(1.6 if paired else .4))
    patch = (flow > .26-.33*go) | focus | (buckle>.46) | (shear>.63) | (rip>.2)
    weight *= (.4+.60*go)*patch
    # A denuded axon has a dark notch between each shrinking pair of cuffs.
    put(rgb,i,c["nerve"], jacket*weight*(.64+.31*low+.34*buckle))
    put(rgb,i,c["sheath"], jacket*weight*(.18+.52*shear+.35*buckle+.35*(a<lip+.075)))
    put(rgb,i,c["nerve"], v["lane"]*(a>.445)*(low>.57)*(.3+.54*low)*weight)
    put(rgb,i,c["raw"], (a<.36)*buckle*weight*.74)
    put(rgb,i,c["sheath"], shear*v["diag"]*weight)
    j,r = v["j"],v["reach"]
    # Short circuits. Top pair go out on the snare, bottom pair return on kick.
    bridge = np.where(v["top"],v["snap"]*1.45-r,v["hit"]*1.55-1+r)
    bolt = np.clip(1-abs(bridge)/.34,0,1)
    bands = abs(np.sin(10*r+phase*3+v["fork"]*1.55))>.56
    put(rgb,j,c["nerve"], bands*(v["fork"]==bool(mirror))*(r<.46*low)*go)
    put(rgb,j,c["sheath"], bolt*(.25+.68*go)*(v["fork"]==bool(mirror)))
    put(rgb,j,c["raw"], bands*surge*.85)
    rgb *= s.light*(1-.19*h.level)
    # Hot exposed core, brightest at the freshly opened node.
    put(rgb,i,c["raw"],live*np.maximum(split, .3*low)*weight*(1.23+.5*rip)*s.hero_light)
    put(rgb,i,c["salt"],live*front*focus*(.24+.85*max(h.level,np.exp(-h.since/s.span/.44)))*s.hero_light)
    rgb *= min(1.,.18+3.6*f.energy)
