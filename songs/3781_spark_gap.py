"""E.L.F. Two copper arms of a folded aerial listen across a black gap.
Each tone strikes a blue arc and sends a hot pair of knots down the wire.
Kick pushes a wave through the sea, hats pick out the insulators and the clap
throws the charge backwards. The first transmission grounds the aerial,
the second wakes a blue aerial pointing up, the last drives both together.
In the break only the terminals keep searching for the right frequency.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "E.L.F", "artist": "Soulji", "bpm": 120.0, "seconds": 250}
SWATCHES = {"copper": "#ff5306", "sea": "#043bff", "arc": "#84edff", "live": "#ffbd45"}
KNOBS = {"tuning": Knob(1., .55, 1.8), "gap": Knob(1., .35, 2.)}
PADS = {"strike": Pad("fire", "arc"), "invert": Pad("toggle", "sea")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).astype(np.float32).T
    # Each half of the aerial is measured from the break in the centre,
    # along a half rail, one whole post, then back along the other rail.
    axis = np.abs([x,y,z]).argmin(0)
    loop = np.flatnonzero(axis != 2)
    side = np.flatnonzero(axis == 2)
    wire = np.where(axis == 1, 2-y, np.where(y>0, abs(x), 4-abs(x)))
    return dict(score=Score(), hero=Hero("lead",285,540), loop=loop, side=side,
                d=wire[loop], front=z[loop]>0, hand=np.sign(x[loop]),
                depth=1-z[side], high=y[side]>0, sign=np.sign(x[side]),
                diag=cube.diagonals[loop], post=cube.posts[loop],
                pitch=.5, t=0., k=8., clap=8., age=9., low=0., pulses=[], start=0, act=0)


def band(q,w):
    return np.clip(.5+32*(w-np.abs(q)),0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,540), k=8., clap=8., age=9., pulses=[], start=0, act=0,low=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,act=s.drops)
        if f.track and getattr(f.track,"phrases",None):
            v["act"]=max(1,sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                                for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.15*s.span))
    count=e.beats-v["start"]
    act=v["act"]
    invert=(act==2 or (act>=3 and count//8%2==1)) ^ f.pad["invert"].active
    pair=(act>=3 or s.scene%3==2) and s.storm>.46
    launch=min(1.,max(0.,(12-s.since)/3))
    drive=max(s.drive,launch)
    v["t"]+=b
    v["k"]=0. if e.kick or s.drop else v["k"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.12))
    low,t,k,clap=v["low"],v["t"],v["k"],v["clap"]
    v["age"]+=b
    v["pulses"]=[(a+b,p) for a,p in v["pulses"] if a<1.45]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["age"]>.24) or s.drop or f.pad["strike"].pressed:
        v.update(pitch=h.pitch,age=0.)
        v["pulses"]=v["pulses"][-2:]+[(0.,h.pitch)]
    arc=max(np.exp(-v["age"]/.145),h.level*.025)
    gap=(.28+.22*v["pitch"]+.075*np.sin(t*.86)) * f.knob["gap"] * (1-.64*e.lift)
    i=v["loop"]
    d=4-v["d"] if invert else v["d"]
    front,hand=v["front"],v["hand"]
    gain=np.where(front,1.,.24*v["post"]*((hand>0)==bool(count//8%2))*drive)
    hot,cold=(c["sea"],c["copper"]) if invert else (c["copper"],c["sea"])
    def ink(idx,col,a):
        j=np.flatnonzero(a>.015)
        rgb[idx[j]]+=col*a[j,None]

    # Standing current with a dark node between each two lobes. The
    # two halves slip a quarter cycle apart, then lock on transmission.
    mode=(s.scene+act)%3
    harmonic=(1.13,1.64,.78)[mode]*f.knob["tuning"]
    shift=hand*(.22*low if count//8%2 else .09*np.sin(.74*t))*(1-launch)
    q=(d-gap)*harmonic+shift+.32*low+.5*(~front)
    lobes=band(q-np.rint(q),.101+.077*low+.022*launch)
    length=1.32+1.18*drive+.65*low+.77*s.storm+.32*np.sin(t*.57)
    arm=(d>gap)*(d<length)*lobes
    ink(i,hot,arm*gain*(.51+.37*drive)*(1-.33*arc))
    # At full power the two feeds connect through the lacing.
    ink(i,hot,v["diag"]*front*(d<2. if count//16%2 else d>2.)*drive*(.44+.48*low))
    # A kick goes straight out of the opposite terminal and bends up
    # the posts. In the break the submerged ends float out of reach.
    sea=4-d
    crest=.24+min(3.,k*3.5)
    wave=band(sea-crest,.28+.16*low)*max(0.,min(1.,(1.-k)*3.))
    echo=band(sea-.68-.47*np.sin(.6*t+hand*.72)-.64*low,.149+.129*low)
    ink(i,cold,np.maximum(wave*drive,echo*(.4+.43*drive))*gain)
    if pair or launch:
        nodes=band(sea*1.23+.2*low-np.rint(sea*1.23+.2*low),.125)
        ink(i,cold,nodes*front*(sea>gap)*(sea<2.3)*gain*max(launch,.67*pair))
    # Four branches fire into depth on the clap. Their end caps blink
    # in the spaces between kicks, picked out by the high end alone.
    j,z=v["side"],v["depth"]
    line=np.where(v["high"]!=invert,1.,.42)
    skew=.25*v["sign"] if count//8%2 else 0.
    cut=band(z-.11-2.74*clap+skew,.29)*max(0.,1-clap)
    hat=max(0.,1-abs(f.audio.beat-.51)*4.7)*min(1.,3.*e.air)
    ins=band(z-.42,.074)+band(z-1.57,.074)
    ink(j,c["arc"],(cut+hat*ins)*(.22+.78*drive)*line)
    sub=band(z-.25-low*1.35,.094+.069*low)
    ink(j,cold,sub*drive*(1.28-line*.88))
    if launch:
        fork=band(z-.19-1.54*(s.since%2)/2,.22)
        ink(j,hot if act==1 else cold,fork*launch)
    dim=.23+.77*min(1.,max(0.,s.togo/8))
    rgb*=s.light*dim

    # Two solid jaws, a black slot and the discharge. The last note
    # leaves both jaws open at its pitch until another tone arrives.
    rim=band(d-gap,.105+.055*h.level)*front
    ink(i,c["live"],rim*(.77+.4*arc)*s.hero_light)
    ink(i,c["arc"],(d<gap)*front*arc*1.24*s.hero_light)
    for n,(a,pitch) in enumerate(reversed(v["pulses"])):
        pos=gap+a*(2.65+pitch)
        if pair and n%2:
            pos=4-pos
        pulse=band(d-pos,.153+.074*drive)*(d>gap*.9)
        ink(i,c["arc"],pulse*front*max(0.,1-a*.74)*s.hero_light*(1 if n==0 else .52))
    rgb*=min(1.,.13+3.6*f.energy)
