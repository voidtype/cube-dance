"""Oracle bone for 2051. A hot bronze poker touches an ivory tortoise shell
on the kick. The bass warps its plates, each snare forks a soot-black crack.
The poker pierces it at the drop. The year burns into the front one digit
at a time, a beat later on the back. On its return the cracks glow
red from within and the white rims move to the inside of the shell."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "2051", "artist": "Phace/Subtension", "bpm": 174.0, "seconds": 218}
SWATCHES = {"shell": "#ffe9ac", "amber": "#ff9b13", "coal": "#8c1e02",
            "heat": "#ff3003", "hot": "#fff8de"}
KNOBS = {"fissure": Knob(1., .42, 1.65), "dome": Knob(1., .45, 1.75)}
PADS = {"divine": Pad("fire","amber"), "brand": Pad("fire","heat")}

# Clockwise around the rim, starting across the top. The waist is open.
YEAR = np.array([[1,1,0,1,1,0], [1,1,1,1,1,1],
                 [1,0,1,1,0,1], [0,1,1,0,0,0]],np.float32)
MARKS = (0., 2.5, 1., 3.5, 2., .5, 3., 1.5)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    face = abs(z)>=np.minimum(abs(x),abs(y))
    # The ends of the posts meet the bars exactly at the corner lace.
    rail = abs(y)>=abs(x)
    seg = np.where(rail,np.where(y>0,0,3),np.where(x>0,1+(y<0),4+(y>0)))
    u = np.where(rail,np.where(y>0,.5+x*.5,2.5-x*.5),np.where(x>0,1.5-y*.5,3.5+y*.5))
    front = np.flatnonzero(face & (z>0))
    back = np.flatnonzero(face & (z<0))
    i = np.flatnonzero(~face)
    corner = np.where(y[i]>0,(x[i]>0)*1,3-(x[i]>0))
    # A crack goes down one rod, forking onto the inner two.
    branch = (np.maximum(abs(x),abs(y))<.935).astype(np.float32)
    return dict(hero=Hero("bass",48,230),score=Score(),front=front,back=back,side=i,
                u=u[front],line=branch[front],cross=cube.diagonals[front],
                seg=seg[front],rear=seg[back],outline=(branch[back]==0) & ~cube.diagonals[back],join=abs(y[front]),rail=rail[front],
                corner=corner,depth=.5-.5*z[i],time=0.,low=0.,kick=99.,snap=99.,
                poke=0.,number=0,hand=1,note=9.,burn=99.,start=0,second=False,
                events=[], target=0.,roll=0.,pitch=0.)


def wrap(d):
    return d-4*np.rint(.25*d)


def add(rgb,i,c,v):
    for channel in range(3):
        rgb[i,channel] += v*c[channel]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",48,230),time=0.,low=0.,kick=99.,snap=99.,
                 poke=0.,number=0,hand=1,note=9.,burn=99.,start=0,second=False,
                 events=[],target=0.,roll=0.,pitch=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["kick"] += dt
    v["snap"] += dt
    v["burn"] += dt
    v["note"] += dt
    if s.drop or f.pad["divine"].pressed:
        v.update(burn=0.,start=e.beats,second=s.drops>=2,events=[],number=0)
        if f.track and f.track.phrase:
            v["second"] = any(p.kind=="chorus" and p.time<(f.track.elapsed or 0)-24*s.span
                              for p in f.track.phrases)
    n = e.beats-v["start"]
    block = n//8
    age,t = v["burn"],v["time"]
    answer = age<8 or (age<96 and s.drive>.55 and block%4==3)
    go = max(s.drive,min(1.,max(0.,10-age)))
    lift = min(1.,max(0.,1-s.togo/10))
    if e.kick or s.drop or f.pad["brand"].pressed:
        at = MARKS[(v["number"]*(3 if block%2 else 1))%8]
        v.update(kick=0.,poke=at,number=v["number"]+1)
        v["events"] = v["events"][-3:]+[[at,0.,v["hand"]]]
    if e.snap:
        v.update(snap=0.,hand=-v["hand"])
        v["events"] = v["events"][-3:]+[[(v["poke"]+2)%4,0.,v["hand"]]]
    if h.note:
        v.update(note=0.,pitch=h.pitch)
        v["target"] += (.16+.23*h.pitch)*v["hand"]
    v["roll"] += (v["target"]-v["roll"])*(1-np.exp(-dt/.16))
    v["low"] += (max(e.rumble,h.level)-v["low"])*(1-np.exp(-dt/.09))
    low,k,r,poke = v["low"],v["kick"],v["snap"],v["poke"]
    note = max(np.exp(-v["note"]/.44),.65*h.level)
    i,u,rod = v["front"],v["u"],v["line"]
    # A curved highlight travels over the scutes. The bass flexes the
    # plate under it and the other plates slide aside to accommodate it.
    tilt = t*.24+v["roll"]+.48*np.sin(.13*t)
    hill = np.cos(u*1.571-tilt)
    bend = (u+.086*f.knob["dome"]*low*hill+.038*rod)* (3 if block//2%2 else 2)
    seam = abs(bend-np.rint(bend))
    plates = seam<(.216+.096*low+.05*go)
    dome = .34+.58*np.square(.5+.5*hill)
    shell = plates*dome*(.56+.16*low+.21*go)
    # Soot spreads from the impact like a Y. The branch splits off late
    # and leaves an ember on its leading lip.
    coal = np.zeros_like(u)
    ash = np.ones_like(u)
    for event in v["events"]:
        event[1] += dt
        at,old,hand = event
        stem = wrap(u-at)*hand
        fork = np.where((rod>0)&(old>.16),-stem-.07,stem)
        length = (.09+.66*min(1.,old*1.9))*(.7+.4*low)*f.knob["fissure"]
        gap = length-fork
        dry = max(0.,min(1.,(2.25-old)*.9))
        ash *= 1-.95*dry*((gap>0)&(fork>0))
        coal = np.maximum(coal,(abs(gap)<.05)*dry)
    v["events"] = [event for event in v["events"] if event[1]<2.25]
    mask = 1.
    if answer:
        # Each numeral holds two beats. The 2 and 5 break at the waist.
        digit = int(age*.5)%4
        glyph = YEAR[digit,v["seg"]]
        if digit in (0,2):
            glyph *= (v["join"]>.115)|v["rail"]
        mask = glyph
        edge = np.abs(wrap(u-2*age))
        if v["second"]:
            # Read the same cut from inside the shell. The white and red
            # lips exchange sides and black runs between them.
            add(rgb,i,c["heat"],glyph*(1.+.28*low))
            add(rgb,i,c["hot"],glyph*(.5+.44*note)*(rod>0))
        else:
            add(rgb,i,c["amber"],glyph*(.84+.21*low))
            add(rgb,i,c["hot"],glyph*(.32+.36*note)*(rod==0))
        add(rgb,i,c["hot"],glyph*(edge<.28)*.85)
        if age>1:
            echo = YEAR[int((age-1)*.5)%4,v["rear"]]*v["outline"]
            add(rgb,v["back"],c["heat"],echo*(.8 if v["second"] else .56))
    else:
        add(rgb,i,c["shell"],shell*ash)
        add(rgb,i,c["coal"],(seam>.47)*(.42+.4*low)*v["cross"])
        add(rgb,i,c["heat"],coal*(.52+.48*go))
        add(rgb,i,c["amber"],v["cross"]*(.3+.55*e.crack)*ash)
    # The poker continues through the frame. A new snare tears a crack
    # back towards the front on the opposing pair of joints.
    j,z,corner = v["side"],v["depth"],v["corner"]
    push = np.abs(wrap(corner-poke))<=.5
    root = ((corner+block)%2==0)
    trail = np.abs(z-(1-1.35*r))
    add(rgb,j,c["amber"],root*(trail<.16)*max(0.,1-r)*(.55+.42*go))
    point = .05+min(1.,k*1.8)
    add(rgb,j,c["heat"],push*(z<point)*(z>point-.4)*max(0.,1.25-k))
    if age<8:
        crack = age*.45-.25*corner-z
        add(rgb,j,c["hot"],(abs(crack)<.14)*.9)
        add(rgb,j,c["heat"],(abs(crack-.53)<.15)*.7)
    rgb *= s.light*(1-.78*lift)
    # The iron starts cherry red and is white hot at the contact. The
    # resonant bass strike throws a second bright scar across the dome.
    d = abs(wrap(u-poke))
    heat = min(1.,np.exp(-k/.64)+.19)
    add(rgb,i,c["heat"],(d<.16+.24*heat)*heat*s.hero_light*mask)
    add(rgb,i,c["hot"],(d<.055+.12*heat)*heat*s.hero_light*mask)
    far = abs(wrap(u-poke-2+.38*(v["pitch"]-.5)))
    add(rgb,i,c["amber"],(far<.10+.25*low)*note*s.hero_light*mask)
    rgb *= min(1.,.18+3.3*f.energy)
