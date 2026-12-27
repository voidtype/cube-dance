"""Climb High. Chestnut ibex with two curved ivory tips tiptoe up the face of a dam.
Each high call sends a goat to a new ledge. Hooves land on the kick and the snare
dislodges a pair of stones. At the drop the herd leaps up in unison into apricot light.
The second ascent goes in relays, the kids chasing the adults over the crest."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Climb High", "artist": "Brookes Brothers/Danny Byrd", "bpm": 174.0, "seconds": 309}
SWATCHES = {"hide": "#ff4516", "horn": "#fff2cd", "stone": "#94b5cc",
            "lake": "#008997", "sun": "#ff9237", "salt": "#7cffe1"}
KNOBS = {"leap": Knob(1., .35, 1.6), "waterline": Knob(0., -.24, .34)}
PADS = {"summit": Pad("fire","sun"), "loose rock": Pad("fire","salt")}


def setup(cube):
    x,y,z = xyz = (cube.xyz/1.3).astype(np.float32).T
    axis = np.abs(xyz).argmin(axis=0)
    # The two routes each start halfway along the bottom beam and meet on the roof.
    way = np.where(axis==1, (y+1)*.5, np.where(y>0,1.5-.5*np.abs(x),.5*np.abs(x)-.5))
    lanes = []
    for sign, near in ((-1,1),(1,1),(-1,-1),(1,-1)):
        i = np.flatnonzero((axis!=2)&(z*near>0)&(sign*x>0))
        lanes.append((i,way[i], (x[i]*sign+z[i]*near>1.89), near>0))
    i = np.flatnonzero(axis==2)
    return dict(score=Score(), hero=Hero("lead",300,780), lanes=lanes, sides=(i,z[i],y[i]>0,x[i]>0),
                at=np.array([.14,.35,.08,.56]), old=np.zeros(4), jump=np.ones(4),
                steps=np.zeros(4), hoof=np.zeros(4), clock=0., call=0, kick=9., fall=9., side=0,
                race=99., start=0, pitch=.5, age=99., low=0., waves=0.)


def paint(rgb, i, mask, colour):
    j = np.flatnonzero(mask>.025)
    rgb[i[j]] += mask[j,None]*colour


def render(f, rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,780),kick=9.,fall=9.,race=99.,age=99.,start=0,call=0)
        v["jump"].fill(1.)
        v["hoof"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["age"] += b
    v["race"] += b
    if s.drop or f.pad["summit"].pressed:
        v.update(race=0.,start=e.beats)
    t = v["race"]
    n = e.beats-v["start"]
    scene = (s.scene+s.drops)%4
    swapped = n//8%2
    double = n//16%2
    ray = min(1., max(0., (12.-t)/3))
    go = max(s.drive,ray)
    v["low"] += (min(1.,max(e.rumble,f.audio.bass))-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    v["waves"] += b*(.55+low*1.35)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["fall"] += b
    if e.snap or f.pad["loose rock"].pressed:
        v.update(fall=0.,side=1-v["side"])
    k, a = v["kick"],v["fall"]
    call = h.note or (h.on and v["age"]>.34 and abs(h.pitch-v["pitch"])>.18)
    if call:
        v.update(age=0.,call=v["call"]+1,pitch=h.pitch)
    leader = v["call"]%2
    v["hoof"] *= np.exp(-b/.44)
    v["jump"] = np.minimum(1.,v["jump"]+b*(1.2+.77*go))
    sky = np.clip((t-3.1)/2,0,1)*ray
    # One goat goes on the melody, its partner answers on the low drum.
    # Farther back the kids step in threes and fives until the herd agrees.
    for j,(i,u,outer,near) in enumerate(v["lanes"]):
        lead = j==leader
        step = (call and lead) or (e.kick and j==1-leader) if near else e.beat and n%(3 if j==2 else 5)==0
        if step or (double and e.snap and near and go>.6):
            v["old"][j] = v["at"][j]
            v["steps"][j] += 1
            stepno = int(v["steps"][j])
            if scene==0:
                rung = (stepno+(2 if j%2 else 0))%7
            elif scene==1:
                rung = (1,3,2,5,4,6,5,2)[stepno%8]
            elif scene==2:
                rung = int(round(6*v["pitch"])) if lead else (6-stepno)%7
            else:
                rung = (0,3,6,2,5,1,4)[stepno%7]
            v["at"][j] = .05+.145*rung
            v["jump"][j],v["hoof"][j] = 0.,1.
        phase = v["jump"][j]
        arc = 4*phase*(1-phase)*f.knob["leap"]
        pos = (1-phase)*v["old"][j]+phase*v["at"][j]+.14*arc
        if t<9:
            # Three long bounds followed by a short trot to the middle of the parapet.
            delay = .15*(j//2) if s.drops<2 else (0.,.91,1.65,2.41)[j]
            run = np.clip((t-delay)*(.76 if s.drops<2 else 1.),0.,4.)
            p = run%1.
            arc = 4*p*(1-p)*f.knob["leap"]
            pos = -.06+.335*run+.15*arc+.04*np.sin(4*t+j)
        elif s.togo<16:
            pos *= .23+.77*min(1.,s.togo/16)
        power = 1. if near else .16+.43*go
        if not near and not ray and (s.storm<.55 or (j%2!=swapped and not double)):
            continue
        pos = min(1.23,pos)
        reach = .112+.043*go+.025*arc
        zig = (outer == bool((int(v["steps"][j])+swapped)%2))
        delta = u-pos+.037*zig
        space = np.abs(delta)>reach+.079
        # Ledges are short horizontal courses. The small split between
        # inner and outer strips lets the animal zigzag on each landing.
        line = (u-.05)/.145
        shelf = (np.abs(line-np.rint(line))<.067)&(u>.06)&(u<.95)&space
        hit = np.abs(u-v["at"][j]) < .21
        paint(rgb,i,shelf*power*(.30+.31*hit+.18*v["hoof"][j]),c["stone"])
        # Pressure below the dam makes a moving turquoise scallop.
        water = .015+f.knob["waterline"]+.24*low+.083*np.sin(v["waves"]+j*2.3)
        lip = water-u
        lake = (lip>0)&(lip<.165+.12*go)&space
        paint(rgb,i,lake*power*(.37+.56*low)*(.44+.56*go),c["lake"])
        foot = np.abs(u+.45-.83*min(1.,k*1.45))
        paint(rgb,i,(foot<.135)*space*power*go*max(0.,1.-k),c["salt"])
        # Two pebbles break off, the second getting a head start on the next fall.
        if a<1.65 and (j%2==v["side"] or double):
            fall = .98-.77*a*a-u
            rocks = (np.abs(fall)<.09)|(np.abs(fall-.23)<.049)
            paint(rgb,i,rocks*space*power*(.47+.41*go),c["stone"])
        if t<3.5:
            # A broad sunbeam follows each jumper up the dam, just below its hooves.
            paint(rgb,i,space*(delta<0)*(delta>-.52)*power*.88,c["sun"])
        if sky:
            paint(rgb,i,(u>1.33-.56*sky)*space*sky*power*.8,c["sun"])
        body = (np.abs(delta)<reach)*(.59+.41*zig)
        horns = (np.abs(delta-reach)<.033)|(np.abs(delta-reach+.08)<.017)
        call_light = np.exp(-v["age"]/.51) if lead else 0.
        paint(rgb,i,body*power*(.73+.31*call_light+.32*ray),c["hide"])
        paint(rgb,i,horns*power*(.62+.43*call_light+.24*ray),c["horn"])
        if lead:
            paint(rgb,i,(np.abs(delta+.06)<.076)*call_light,c["sun"])
    # Water surges lengthwise into the spillways. On the snare the top
    # stones fracture from the front backwards, alternating sides.
    i,z,high,right = v["sides"]
    q = .5-.5*z
    wave = np.sin(q*9-v["waves"]*2+right*2.5)
    paint(rgb,i,(~high)*(wave>.33)*(.22+.74*low)*go,c["lake"])
    paint(rgb,i,(~high)*(np.abs(q-k)<.15)*go*max(0.,1.-k),c["salt"])
    chips = (np.abs(q-a*.86)<.155)&high
    paint(rgb,i,chips*(.38+.45*(right==v["side"]))*go,c["stone"])
    paint(rgb,i,high*(q<.1+.57*sky)*(.28*e.air+.75*sky),c["sun"])
    rgb *= min(1.,.19+f.energy*3.6)*s.light*min(1.,.17+.102*max(0.,s.togo))
