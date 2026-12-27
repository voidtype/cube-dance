"""The hippo bus idles in brown water. The bass rolls its wet back around
the quay, snorting at the stops. Egrets board in turn. Kicks bounce their
legs, claps throw their wings wide and the tune stretches one singing neck.
At the party stop the hippo dives and five birds keep walking on air.
On the return trip their reflections walk the other way under the water."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "To The Party", "artist": "Shabi", "bpm": 120.0, "seconds": 355}
SWATCHES = {"mud": "#b04913", "hide": "#ab61ca", "wet": "#e1b0ff",
            "snow": "#fffbea", "bill": "#ff9b09", "pool": "#66258f"}
KNOBS = {"stride": Knob(1, .35, 1.8), "neck": Knob(1, .55, 1.45)}
PADS = {"snort": Pad("fire", "wet"), "take flight": Pad("hold", "snow")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    # Distance around the quay in edges, zero at the middle of the front.
    u = np.where(abs(z) >= abs(x), np.where(z>0,x/2,2-x/2),
                 np.where(x>0,1-z/2,3+z/2)).astype(np.float32)
    banks = []
    for sign in (-1,1):
        i = np.flatnonzero((cube.rails | cube.corners) & (sign*y>0))
        banks.append((i, u[i], abs(y[i])>.92, np.where(z[i]>.58,1.,.56).astype(np.float32)))
    i = np.flatnonzero(cube.posts)
    return dict(score=Score(), hero=Hero("lead",305,850), banks=banks,
                post=i, y=y[i], right=x[i]>0, front=z[i]>0, outside=abs(x[i])>.92,
                door=np.where(z[i]>0, x[i]>0, 2+(x[i]<0).astype(int)),
                pace=0., bus=0., hop=5., wing=5., puff=5., call=5., side=False,
                pitch=.5, beat=0, order=0, lift=0., low=0.)


def ink(rgb, i, colour, level):
    j = np.flatnonzero(level>.018)
    rgb[i[j]] += level[j,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hop=5., wing=5., puff=5., call=5., lift=0., beat=0, order=0, low=0.,
                 hero=Hero("lead",305,850))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(beat=e.beats, pace=0., hop=0., wing=0., puff=0., order=s.drops)
        if f.track and f.track.phrase:
            v["order"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["beat"]
    second = v["order"]>=2
    mirror, stagger = n//8%2, n//16%2
    scene = (s.scene+second)%3
    dive = max(0.,min(1.,(11-s.since)/3))
    go = max(s.drive,dive)
    flying = max(float(f.pad["take flight"].held), dive, s.storm*(s.drops>0 and s.calm<4))
    v["lift"] += (flying-v["lift"])*(1-np.exp(-b/.48))
    lift = v["lift"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    v["hop"] = 0. if e.kick else v["hop"]+b
    v["wing"] = 0. if e.snap else v["wing"]+b
    v["puff"] += b
    if f.pad["snort"].pressed or e.beat and n%4==0:
        v["puff"] = 0.
    v["call"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["call"]>.24):
        v.update(call=0., side=not v["side"], pitch=h.pitch)
    sing = max(.72*h.level, np.exp(-v["call"]/.43))
    hop = max(0., 1-((v["hop"]-.33)/.36)**2)
    flap = max(0.,1-v["wing"]/.85)
    puff = max(0.,1-v["puff"]/1.18)
    step = f.knob["stride"] * b * (0 if f.freeze else -1 if f.reverse else 1)
    v["pace"] += step*(.075+.15*go+.21*hop)*(-1 if second else 1)
    # Idle for one beat out of four, accelerate away with the bass.
    v["bus"] += step*(.12+.23*low)*go*(n%4!=0)*(-1 if scene==2 else 1)
    (i,u,outer,depth),(j,w,top,far) = v["banks"]
    d = (u-v["bus"]+.5)%4-.5
    back = (d<.65+.52*low)&(d>-.36)
    face = (d>-.49)&(d<-.28)
    water = np.sin(14*u-4*v["pace"]+.6*np.sin(5*u+v["bus"]))
    ink(rgb,i,c["hide"], (abs(u)<.18+.25*low)*outer*(1-lift)*(.55+.44*low))
    ink(rgb,i,c["mud"], (~outer)*(water>.12)*depth*(.57+.48*low+.17*hop)*(1-.90*lift))
    ride = max(0.,1-1.65*lift)**2
    ink(rgb,i,c["hide"], (back|face)*depth*(.53+.41*low)*ride)
    ink(rgb,i,c["wet"], outer*back*(water>.15)*ride*(.26+.52*e.thump))
    ink(rgb,i,c["bill"], face*(abs(d+.36)<.045)*ride)
    # The diving wake splits at the centre of the quay and breaks into ripples.
    crest = abs((u+2)%4-2)
    wake = abs(crest-(s.since%4)*.53)
    ink(rgb,i,c["wet"], (wake<.135)*dive*depth*(.24+.50*outer))
    ink(rgb,i,c["pool"], (water<-.45)*lift*(outer | (u<.51))*(not second)*depth*(.44+.68*low))
    # Long legs, bodies with a dark collar, and bills. The two nearest birds
    # alternate the call. The back pair are always a step late.
    a,y,right,front = v["post"],v["y"],v["right"],v["front"]
    lead = right==v["side"]
    board = (v["door"] <= min(3,s.opened//8)) | (s.drops>0)
    jump = hop*np.where((right==bool(mirror))| (not stagger),1.,.32)
    swing = np.sin(v["pace"]*4+2.4*right+.95*front)
    base = -.60+.31*jump+.11*swing+lift*(.67+.23*swing)
    if second:
        base = base-.50*lift*(right==bool(stagger))
    length = (.38+.16*low+.24*sing*lead)*f.knob["neck"]
    neck = y-base
    power = board*np.where(front,1.,.24)*(front | (right==bool(mirror)))*(.41+.42*go+.16*dive)
    ink(rgb,a,c["bill"], (neck<-.10)*(neck>-.42-.22*hop)*v["outside"]*power)
    body = (abs(neck)<.121+.062*flap) | ((neck>.11)&(neck<length-.125)&~v["outside"])
    ink(rgb,a,c["snow"], body*power*(.60+.35*jump))
    ink(rgb,a,c["snow"], (abs(neck-length)<.060)*power)
    spray = (abs(y+.84-1.75*(1-puff))<.156)*puff*front
    ink(rgb,a,c["wet"], spray*(.45+.55*go))
    # Each clap unfolds a pair of white wings from the two front shoulders.
    gap = abs(abs(w)-.5)
    wing = (gap<.12+.53*(1-flap))*(gap>.29*(1-flap))*flap
    ink(rgb,j,c["snow"], wing*far*(.3+.69*go)*(1-.72*lift)*top)
    hat = min(1.,3*e.air)*max(0.,1-abs(f.audio.beat-.5)*5)
    ink(rgb,j,c["bill"], (abs(w*8-np.rint(w*8))<.12)*hat*go*far*(w<1.))
    # Five distinct birds. Leave black between the outstretched feet and
    # their bodies. In the second chorus two files cross on opposite banks.
    if lift>.04:
        for bank,(idx,q,rim,shade) in enumerate(v["banks"]):
            if not bank and not second:
                continue
            path = q if bank else -q
            if scene==2 or (second and stagger):
                path = abs((path+2)%4-2)
            t = (path-v["pace"]+.4)%.8-.4
            plumage = (abs(t)<.15+.06*low+.052*flap)
            feet = abs(t-.29+.045*hop)<.052
            amp = lift*shade*(.60+.36*dive+.23*hop)*((q<.65) | rim)*(.62 if not bank else 1.)
            ink(rgb,idx,c["snow" if bank else "wet"], plumage*amp*(.54+.46*rim))
            ink(rgb,idx,c["bill"], feet*amp)
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*(1-.22*sing)
    # A syllable pushes one bill up a front post, even while the bus is away.
    point = np.minimum(.68,base+length+.27*v["pitch"])
    bill = abs(y-point)
    shout = front*lead*(.36+.84*sing)*s.hero_light
    ink(rgb,a,c["bill"], (bill<.195)*shout)
    ink(rgb,a,c["snow"], (bill<.082)*shout)
    rgb *= min(1.,.22+3.1*f.energy)
