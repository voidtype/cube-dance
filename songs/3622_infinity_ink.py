"""Infinity Ink signs a folded figure eight. One loop lives on the front,
the other folds away at a post. The bass presses ink out, each syllable kicks
a split nib across the paper and the clap throws a spray off its point.
The first drop joins the loops, the next splits the nib into two pens writing
towards each other. Finally the nib cuts a black stroke through wet blue."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API=1
SONG={"title":"Infinity","artist":"Infinity Ink","bpm":123.99,"seconds":307}
SWATCHES={"ink":"#2820fb","wet":"#0076ff","nib":"#00f3f6","silver":"#b8fffe"}
KNOBS={"Pressure":Knob(1,.48,1.6),"Flourish":Knob(1,.25,1.75)}
PADS={"Blot":Pad("fire","wet"),"Negative":Pad("toggle","ink")}


def loop(a,y,plane,grain):
    # Distance in edges clockwise from the top left. The two lobes of the
    # signature meet where the front and side faces share a vertical truss.
    j=np.flatnonzero(plane>.74)
    u,v=a[j],y[j]
    vertical=abs(u)>abs(v)
    q=np.where(vertical,np.where(u>0,1.5-.5*v,3.5+.5*v),
               np.where(v>0,.5+.5*u,2.5-.5*u))
    tine=np.where(np.maximum(abs(u),abs(v))>.9,1.,-1.).astype(np.float32)
    return j,q.astype(np.float32),tine,grain[j]


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    g=cube.rng.random(cube.n).astype(np.float32)
    pages=[]
    for sign in (1,-1):
        pages.append((loop(sign*x,y,z,g),loop(-z,y,-sign*x,g)))
    base=np.flatnonzero(cube.rails & (y<0))
    top=np.flatnonzero(cube.rails & (y>0))
    corner=np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(),hero=Hero("voice",325,940),pages=pages,
                base=base,top=top,corner=corner,x=x,y=y,z=z,
                axis=np.where(abs(x)<abs(z),x,z),diag=cube.diagonals,
                phase=0.,start=0,jump=0.,tip=9.,beat=9.,snap=9.,spill=9.,
                pitch=.5,turn=1,chapter=0,low=0.,blot=0.,drift=0.)


def stroke(rgb,j,colour,a):
    m=np.flatnonzero(a>.008)
    rgb[j[m]]+=a[m,None]*colour


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",325,940),phase=0.,jump=0.,tip=9.,beat=9.,
                 snap=9.,spill=9.,chapter=0,start=0,low=0.,drift=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(phase=0.,jump=0.,start=e.beats,chapter=s.drops,spill=0.,blot=0.)
        if f.track and f.track.phrase:
            v["chapter"]=sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                             for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)) or s.drops
    chapter=v["chapter"]
    n=e.beats-v["start"]
    page=(n//16+int(chapter==2))%2
    act=(n//32+chapter)%4
    hand=-1 if n//8%2 else 1
    landing=np.clip((11-s.since)/3,0.,1.)
    go=max(landing,s.drive)
    chorus=s.storm>.56 and chapter>0
    twin=(chapter==2 and chorus) or act==3 and go>.5
    cut=((chapter==3 and chorus) or (act==0 and n>=32 and go>.5)) ^ f.pad["Negative"].active
    v["beat"]=0. if e.kick or s.drop else v["beat"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["tip"]+=b
    v["spill"]+=b
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.14))
    low=v["low"]
    # Let the signature coast between syllables. Every attack bends the
    # point forward, even if the vowel repeats on the same pitch.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["tip"]>.31):
        v.update(tip=0.,pitch=h.pitch,turn=-v["turn"])
        v["jump"]+=(.14+.26*h.pitch)*f.knob["Flourish"]
    impulse=v["jump"]*(1-np.exp(-b/.13))
    v["jump"]-=impulse
    v["phase"]=(v["phase"]+hand*(b*(.13+go*(.38+.28*low)+.26*landing)+impulse))%8
    v["drift"]+=b
    pos=v["phase"]
    if f.pad["Blot"].pressed:
        v.update(spill=0.,blot=pos%4)
    pressure=f.knob["Pressure"]
    attack=max(np.exp(-v["tip"]/.38),.65*h.level)
    shade=.24+.76*max(0.,min(1.,s.togo/8))
    # Kick spreads a puddle along the floor. Bass feeds it in from the sides.
    j=v["base"]
    u=v["axis"][j]
    d=abs(u-.23*np.sin(v["drift"]*.68)) if act!=2 else abs(abs(u)-.55)
    k=min(1.,v["beat"]*1.32)
    wave=abs(d-(.06+.89*(1-(1-k)**2)))
    fill=(d<(.09+.34*low)*pressure)
    w=go*np.where(v["z"][j]>.6,1.,.14)
    stroke(rgb,j,c["ink"],fill*w*(.47+.34*low))
    stroke(rgb,j,c["wet"],(wave<.155)*w*(1-k**3)*.86)
    # The clap throws two droplets across the cap. Hats catch their tails.
    j=v["top"]
    u=v["axis"][j]
    d=abs(u)-.79+1.69*v["snap"]
    glint=e.air*max(0.,1-abs(f.audio.beat-.5)*4)
    w=(.19+.81*go)*np.where(v["z"][j]>0,1.,.12)
    stroke(rgb,j,c["wet"],(abs(d)<.23)*w*.75)
    stroke(rgb,j,c["nib"],(abs(d-.23)<.07)*w*.47)
    stroke(rgb,j,c["nib"],(abs(abs(u)-.53)<.12)*glint*w*.7)
    j=v["corner"]
    corner=(v["x"][j]*v["y"][j]*hand>0)
    stroke(rgb,j,c["ink"],(corner & v["diag"][j])*go*(.4+.47*low))
    stroke(rgb,j,c["wet"],(~corner & v["diag"][j])*go*e.crack)
    rgb*=s.light*shade*(1-.32*attack)
    # A dark blue broad stroke, a cyan hairline, a gap and a fork of silver.
    # The front keeps the nib's carbon copy while the ink runs around the fold.
    for side,(j,q,tine,grain) in enumerate(v["pages"][page]):
        primary=(pos>=4)==bool(side)
        if side and not primary and not twin and not landing:
            continue
        direction=-hand if twin and side else hand
        pen=4-pos%4 if twin and side else pos%4
        lag=(direction*(pen-q)+.074*tine*v["turn"]+.34)%4-.34
        power=(1. if primary or twin else .74) if not side else (.48 if primary or twin else .29)
        power*=.77+.23*go+.19*landing
        length=(.37+.41*go+.38*low+.29*landing)*pressure
        if side:
            length*=.61
        if cut:
            length=(1.17 if side else 1.97)*pressure
        width=np.clip((length-lag)*9,0,1)*(lag>0)
        if act==2 and not landing:
            width*=np.where((lag>.53)&(lag<.83),.02,1.)
        wet=np.clip(1-lag/max(.2,length),0,1)*width
        if cut:
            gap=(lag<.76)&(lag>-.13)
            rgb[j[gap]]*=.04
            width*=~gap
            wet*=~gap
        ink=power*s.light*shade
        stroke(rgb,j,c["ink"],width*ink*(.55+.38*low))
        stroke(rgb,j,c["wet"],wet*ink*.83)
        if v["spill"]<2.5:
            r=abs((q-v["blot"]+2)%4-2)
            splash=abs(r-.67*v["spill"])<.25+.22*grain
            stroke(rgb,j,c["wet"],splash*ink*min(1.,2.5-v["spill"]))
        if twin and not side:
            other=abs((q+pen+2)%4-2)
            stroke(rgb,j,c["wet"],(other<.29)*ink)
            stroke(rgb,j,c["nib"],(other<.11)*ink*.66)
        head=abs(lag+.08*v["turn"]*tine)
        tip=power*(.64+.36*attack)*s.hero_light
        if not side:
            rgb[j[(head>.24)&(head<.37)]]*=.05
        stroke(rgb,j,c["nib"],(head<.145+.105*v["pitch"])*tip)
        stroke(rgb,j,c["silver"],(head<.062)*tip*attack*.68)
    rgb*=min(1.,.18+3*f.energy)
