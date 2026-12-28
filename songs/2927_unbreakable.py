"""Stronger. Aesop's bundle of sticks, one willow cane to each truss chord.
The snare snaps a lone cane and knocks the halves apart. The voice plants
a new shoot in the break. On the drop vermilion ties cinch the sticks into
one spring. Now they bend and recoil together, flinging chips out both ends.
The next bundle turns sideways and braces the posts from above and below."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "1411525_Stronger_Original_Mix", "artist": "", "bpm": 175.0, "seconds": 324}
SWATCHES = {"cane": "#89fa04", "leaf": "#10a132", "twine": "#ff3104", "pith": "#fff3a1"}
KNOBS = {"flex": Knob(1,.3,1.5), "binding": Knob(1,.5,1.75)}
PADS = {"bind": Pad("fire","twine"), "split": Pad("hold","pith")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Three families of parallel sticks, along the uprights, lintels and returns.
    rods = []
    for mask,u,side,depth in ((cube.posts,y,x,z),
            (cube.rails & (abs(x)<abs(z)),x,y,z),
            (cube.rails & (abs(x)>=abs(z)),z,x,y)):
        i = np.flatnonzero(mask)
        rank = ((abs(side[i])> .88).astype(int)+2*(abs(depth[i])>.88)).astype(np.float32)
        rods.append((i,u[i],np.sign(side[i]),depth[i]>0,rank))
    j = np.flatnonzero(g.corner)
    return dict(score=Score(),hero=Hero("voice",270,1250),rods=rods,j=j,
                face=z[j]>0,side=np.sign(x[j]),end=np.sign(y[j]),cross=cube.diagonals[j],
                grain=g.grain[j],near=g.arm[j],age=99.,bound=0.,kick=9.,snap=9.,
                call=9.,bud=0,turn=0.,slow=0.,fast=0.,low=0.,base=0,sets=0,work=0.,force=0.)


def paint(rgb,i,c,a):
    for j in range(3):
        rgb[i,j] += c[j]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",270,1250),age=99.,bound=0.,kick=9.,snap=9.,call=9.,
                 bud=0,slow=0.,fast=0.,low=0.,base=0,sets=0,work=0.,force=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    # On unmarked mixes listen for sustained new weight against the
    # previous eight bars. A single broken stick cannot tie the bundle.
    wave = f.audio.wave
    rms = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    v["fast"] += (rms-v["fast"])*(1-np.exp(-b/.64))
    if not v["slow"]:
        v["slow"] = rms
    v["slow"] += (rms-v["slow"])*(1-np.exp(-b/28))
    ratio = v["fast"]/max(.005,v["slow"])
    v["work"] += b
    v["age"] += b
    surge = v["work"]>24 and ratio>1.34 and e.rumble>.33 and v["age"]>32
    land = (s.drop or e.drop or (surge and (e.beat or e.kick))) and v["age"]>20
    if land or f.pad["bind"].pressed:
        v.update(age=0.,sets=v["sets"]+1,base=e.beats,bound=1.)
    age = v["age"]
    flare = min(1.,max(0.,(13-age)/4))
    bind = max(flare, float(age<96 and s.drive>.58))
    v["bound"] += (bind-v["bound"])*(1-np.exp(-b/2))
    tied = 0. if f.pad["split"].held else v["bound"]
    v["force"] += (min(1.,max(.0,(ratio-.59)*1.35))-v["force"])*(1-np.exp(-b/2))
    go = max(flare,s.drive*(.38+.62*v["force"]))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    low = v["low"]
    v["turn"] += b*(.37+.69*go)*(-1 if f.reverse else 1)
    kick = v["kick"] = 0. if e.kick or land else v["kick"]+b
    snap = v["snap"] = 0. if e.snap else v["snap"]+b
    v["call"] += b
    if h.note:
        v.update(call=0.,bud=v["bud"]+1,pitch=h.pitch)
    fresh = max(h.level,np.exp(-v["call"]/.45))
    count = e.beats-v["base"]
    mirror = 1-2*(count//8%2)
    across = (count//16+max(0,v["sets"]-1))%2
    mode = (count//32+v["sets"])%3
    # The crack opens fast, then the broken ends spring back slowly.
    bend = np.sin(8*snap)*np.exp(-snap*2.9)*f.knob["flex"]
    gap = (.075+.37*max(0.,bend)+.09*e.crack)*(1-tied)
    for a,(i,u,side,front,lane) in enumerate(v["rods"]):
        main = a==across
        if a==2:
            front = u>.06
        sideway = side if mode==2 or a==1 else 1.
        joint = .27*np.sin(v["turn"]*.71+a)*sideway
        joint += .18*bend*side
        # Staggered broken ends align as the cord takes the strain.
        d = u-joint-.072*(lane-1.5)*(1-tied)
        r = abs(d)
        green = (lane+v["bud"]+a)%4
        capacity = 1.25+go*.95+low*.56+tied*1.32
        live = (green<capacity)*(r>gap)*(r<.39+.24*low+.19*go+.19*tied)
        if a==2:
            live &= (lane<2) & (go>.5)
        depth = np.where(front,1.,.21 if main else .08).astype(np.float32)
        strength = depth*(.52+.39*go+.16*flare)*(1. if main else .75)
        paint(rgb,i,c["leaf"],live*strength)
        # Low growl swells the sap between joints. A kick sends a bright
        # compression from the outside in, mirrored in the second eight.
        sap = abs(d+.26*side*mirror)<.13+.25*low
        paint(rgb,i,c["cane"],live*sap*strength*(.36+.47*low))
        press = abs(r-(.78-1.18*kick))<.18
        paint(rgb,i,c["cane"],press*(r>gap)*go*depth*(.98 if a!=2 else .45))
        if a<2:
            width = .06+.055*tied+.04*flare
            rope = abs(r-(.40-.22*tied+.17*e.thump+.085*np.sin(v["turn"]*1.5)*side))
            bindings = (rope<width*f.knob["binding"])*(rope>.018)
            paint(rgb,i,c["twine"],bindings*depth*(.35+.68*tied+.22*low))
            split = (abs(r-gap)<.071)*(1-tied)
            chips = (abs(r-.22-1.28*snap)<.13)*max(0.,1-snap)
            paint(rgb,i,c["pith"],(split*.78+chips*.86)*depth*(.34+.66*go))
            if a==0 or (tied>.5 and across):
                # The new pale shoot starts exactly in the fracture.
                reach = (.24+.51*v.get("pitch",.4))*min(1.,.26+v["call"]*2)
                shoot = abs(d-side*mirror*reach)<.14+.10*fresh
                hero = (green<2) & front & (shoot | ((r<gap)&(green==0)))
                paint(rgb,i,c["pith"],hero*(.34+.77*fresh)*s.hero_light)
    # Butt ends on the corners. The ties cross in an X. On each snare
    # one diagonal throws out pale chips, exchanging ends after eight.
    i = v["j"]
    select = v["side"]*v["end"]==mirror*(1-2*(count//2%2))
    cross = v["cross"]
    face = v["face"]
    bark = (v["near"]<.21+.12*low)*face*(~cross)
    paint(rgb,i,c["leaf"],bark*(.24+.45*go)*(.52+.48*select))
    paint(rgb,i,c["twine"],cross*(select| (flare>.4))*face*(.32+.58*go+.22*tied))
    chips = (v["grain"]>.55)*(abs(v["near"]-.45*snap)<.13)
    paint(rgb,i,c["pith"],chips*(select| (flare>.5))*face*go)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(.16+.84*min(1.,3.4*f.energy))
