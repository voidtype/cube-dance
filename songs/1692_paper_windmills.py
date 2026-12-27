"""Mainly Breeze. Eight folded paper windmills wait on the ends of striped
sticks. A note catches just one vane and the gust travels from pin to pin.
The bass unfurls the paper, kicks bounce the sticks and the snare unspools
their loose ribbons. At the drop the pins pull out and the discs tumble
round the stall. Next time the top and bottom pairs swing towards each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mainly Breeze", "artist": "Culprate", "bpm": 165.0, "seconds": 200}
SWATCHES = {"leaf": "#89ff41", "paper": "#fff9e3", "peel": "#ff4a03", "cane": "#129856"}
KNOBS = {"breeze": Knob(1., .15, 1.85), "vanes": Knob(1., .61, 1.38)}
PADS = {"gust": Pad("fire", "paper"), "pin": Pad("hold", "peel")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    side=cube.rails & (np.abs(z)<np.abs(x))
    idx=np.flatnonzero(~side)
    # Perimeter distance from upper left. Four vanes have an angular
    # coordinate in the face plane, with a little pitch through the truss.
    u=np.where(abs(x)>abs(y),np.where(x>0,3-y,7+y),np.where(y>0,1+x,5-x))
    j=np.flatnonzero(side)
    return dict(score=Score(),hero=Hero("lead",283,510),idx=idx, u=u[idx],
                x=x[idx], y=y[idx], front=z[idx]>0, tilt=abs(z[idx])-1,
                side=j, along=1-z[j], sign=np.sign(x[j]*y[j]),
                sticks=cube.posts[idx] & (abs(x[idx])>1.), t=0., k=5., r=5., age=5.,
                turn=np.arange(8,dtype=np.float32)*.71, wind=np.zeros(8,np.float32), call=np.zeros(8,np.float32),
                flutter=np.zeros(8), low=0., pin=0, pitch=.4, start=0, flight=99., lap=1)


def render(f,rgb):
    st,c=f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",283,510), k=5.,r=5.,age=5.,flight=99.,start=0,low=0.)
        st["wind"][:]=st["call"][:]=st["flutter"][:]=0.
    h=st["hero"]
    s=st["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    st["t"]+=b
    st["flight"]+=b
    if s.drop or f.pad["gust"].pressed:
        st.update(start=e.beats,flight=0.,lap=s.drops or 1)
        if f.track and getattr(f.track,"phrases",None):
            st["lap"]=max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
        st["wind"][:]=1.
    n=e.beats-st["start"]
    t,fly=st["t"],st["flight"]
    blast=np.clip((12-fly)/3,0,1)
    drive=max(blast,s.drive)
    second=st["lap"]%2==0
    mode=(s.scene+second)%3
    st["k"]=0. if e.kick or s.drop else st["k"]+b
    st["r"]=0. if e.snap else st["r"]+b
    st["age"]+=b
    st["low"]+=(e.rumble-st["low"])*(1-np.exp(-b/.18))
    k,r,low=st["k"],st["r"],st["low"]
    # A tug on one pin travels downwind, the rear row a beat later.
    q=np.arange(8)
    st["call"]*=np.exp(-b/.52)
    st["wind"]*=np.exp(-b/1.84)
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.19 and st["age"]>.29):
        pin=(int(h.pitch*3)+(2 if n//8%2 else 0))%4
        if pin==st["pin"]:
            pin=(pin+1)%4
        st.update(pin=pin,pitch=h.pitch,age=0.)
        st["call"][pin]=1.
        st["wind"][pin]=1.
    if e.kick or e.snap:
        first=(n//2+2*e.snap)%4
        st["flutter"][:]=.04+.23*((q-first)%4)+.59*(q//4)
    wake=(st["flutter"]>0)&(st["flutter"]<=b)
    st["flutter"]-=b
    st["wind"][wake]=np.maximum(st["wind"][wake],.43+.5*drive)
    wind=st["wind"]
    direction=np.where((q+n//16)%2,-1.,1.)
    st["turn"]+=b*direction*(.11+.08*np.sin(t*.8+q)+(.38+q*.033)*wind+.61*blast+.39*st["call"])*f.knob["breeze"]

    # Pins take off with a stagger. Once loose they can turn the
    # corners together, rock end to end or pair up across the booth.
    release=max(0.,min(1.,(fly-.42)*.55)) * max(blast,s.storm if s.drops else 0.)
    if f.pad["pin"].held:
        release=0.
    a=max(0.,fly-.4) if s.drops or blast else t
    if mode==0:
        offset=(a*.25+.18*np.sin(a*1.57))*np.where(q<4,1.,-1.)
    elif mode==1:
        offset=(.41-.40*np.cos(a*np.pi/6+q%2*.78))*direction
    else:
        offset=1.7*np.sin(a*np.pi/8+q//4*np.pi/2)
    # The pairs on opposite sides can share a corner but never a pin.
    shift=release*offset+(.064+.32*(1-drive))*np.sin(t*.52+q)*(wind+.4)
    front,u,i=st["front"],st["u"],st["idx"]
    row=(~front).astype(np.intp)*4
    track=u if mode==1 else u-shift.astype(np.float32)[row]
    wheel=(np.floor((track+1)/2).astype(np.intp)&3)+row
    pos=((2*(q%4)+shift)%8).astype(np.float32)
    cx=np.clip(2-abs(pos-3),-1,1)
    cy=np.clip(abs(pos-5)-2,-1,1)
    dx,dy=st["x"]-cx[wheel],st["y"]-cy[wheel]
    radius=np.sqrt(dx*dx+dy*dy)
    theta=np.arctan2(dy+.56*st["tilt"],dx-.41*st["tilt"])
    call=st["call"][wheel]
    size=(.275+.094*drive+.134*low+.075*wind[wheel]+.215*blast+.125*call)*f.knob["vanes"]
    fold=theta*.63662+st["turn"][wheel]+.48*radius/size
    fold-=np.floor(fold)
    disc=np.clip((size-radius)*26,0,1)
    blur=blast*max(0.,1-fly/4)
    vane=np.clip((.415+.11*drive+.45*blur-fold)*24,0,1)
    pin=np.clip((.082+.067*call-radius)*32,0,1)
    light=np.where(front,1.,.13+.13*drive)*(.53+.28*drive+.15*wind[wheel])
    light*=np.where((~front)&((wheel&1)!=n//8%2),.23,1.)
    def paint(idx,tone,value):
        j=np.flatnonzero(value>.013)
        on,weight=idx[j],value[j].astype(np.float32)
        for channel in range(3):
            rgb[on,channel]+=tone[channel]*weight
    # Bamboo stick and an elastic band that bounces almost to the pin.
    up=st["y"]*np.where(st["x"]>0,1.,-1.)
    hop=1.-(1.-min(1.,1.32*k))**2
    collar=(abs(up+.84-1.65*hop)<.25)*max(0.,1-k)*drive
    stick=st["sticks"]*(1-disc)
    paint(i,c["cane"],stick*front*(abs(up)<.52)*(.47+.34*drive))
    paint(i,c["peel"],(1-disc)*collar*light)
    j,z=st["side"],st["along"]
    ribbon=z-2.3*r+.19*st["sign"]
    curl=(np.abs(ribbon)<.32)*np.clip(1.-.86*r,0,1)
    split=np.abs(np.sin(5*z+.6*t+st["sign"]*low))<.28
    paint(j,c["peel"],curl*(.35+.6*drive))
    paint(j,c["leaf"],split*(.12+.6*drive)*(z<.54+1.15*low))
    paint(j,c["paper"],(abs(ribbon)<.078)*drive*e.air)
    # Each blade has an orange underside and a cream folded edge.
    cloth=disc*vane*light*(1-pin)
    reverse=(fold>.37+.14*blur)^(wheel%2==0)
    paint(i,c["peel"],cloth*reverse)
    paint(i,c["leaf"],cloth*(~reverse))
    paint(i,c["paper"],cloth*(fold<.08)*(.57+.41*e.air))
    rgb*=s.light*(.21+.79*np.clip(s.togo/8,0.,1.))
    paint(i,c["paper"],(pin+call*disc*(1-pin)*vane*.69)*(.7+.45*call)*np.where(front,1.,.08)*s.hero_light)
    rgb*=min(1.,.12+3.45*f.energy)
