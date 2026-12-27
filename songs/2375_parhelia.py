"""Resistance. Two apricot sundogs strain against a low pale sun in an
ice halo. Each attack of the high lead shoves them one interval farther
apart. The clouds clear on the drop and all three fuse at the foot of the
frame. Kicks tear off shells of gold. Later the false suns escape into
counter-orbit, then the whole halo rolls, dragging the true sun with it."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Resistance", "artist": "Knife Party", "bpm": 129.0, "seconds": 314}
SWATCHES = {"gold":"#ffb10b","apricot":"#ff5214","sun":"#fff6a6",
            "frost":"#8caaff","night":"#39228e"}
KNOBS = {"Orbit":Knob(1.,.53,1.47),"Corona":Knob(1.,.56,1.46)}
PADS = {"Conjunction":Pad("fire","sun"),"Reverse sky":Pad("toggle","frost")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    depth = cube.rails & (abs(z)<abs(x))
    front = np.flatnonzero(~depth & (z>0))
    back = np.flatnonzero(~depth & (z<0))
    ray = np.flatnonzero(depth)
    # Angular position in eighths of a revolution measured from the nadir.
    angle = (np.arctan2(x,-y)*(4/np.pi)).astype(np.float32)
    outer = np.maximum(abs(x),abs(y))>.96
    return dict(hero=Hero("lead",397,1090),score=Score(),front=front,back=back,
                ray=ray,u=angle[front],v=angle[back],z=z[ray],
                skin=(outer & (z>.96) | cube.diagonals)[front],
                high=y[ray]>0, sign=np.sign(x[ray]), start=0, t=0.,
                count=0, slew=0., bias=0., place=1.85, span=1.85, hit=9.,
                kick=9., crack=9., pitch=.5, side=1, join=99., act=0, low=0.)


def gap(u,mid):
    d = u-mid
    return np.abs(d-8*np.rint(d*.125))


def emit(rgb,i,c,a):
    keep = np.flatnonzero(a>.012)
    rgb[i[keep]] += c*a[keep,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",397,1090),start=0,t=0.,count=0,slew=0.,bias=0.,
                  place=1.85,span=1.85,hit=9.,kick=9.,crack=9.,side=1,join=99.,act=0,low=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["t"] += b
    t = st["t"]
    if s.drop:
        st.update(start=e.beats,count=0,act=s.drops,slew=0.,bias=0.)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            st["act"] = max(s.drops,sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                         for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+s.span*.2))
    st["join"] = 0. if s.drop or f.pad["Conjunction"].pressed else st["join"]+b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["crack"] = 0. if e.snap else st["crack"]+b
    st["hit"] += b
    st["low"] += (max(e.rumble,min(1.,f.audio.bass))-st["low"])*(1-np.exp(-b/.14))
    low = st["low"]
    n,act = e.beats-st["start"],st["act"]
    k,a,j = st["kick"],st["crack"],st["join"]
    burst = np.clip((11-j)/3,0,1)
    go = max(s.drive,burst)
    storm = max(burst,s.storm*go)
    beat = min(1.,e.air*2)*max(0.,1-abs(f.audio.beat-.5)*6)
    flip = (n//8%2==1) != f.pad["Reverse sky"].active
    way = -1 if flip else 1
    # A fast retrigger or a pitch step moves one false sun. The other
    # recoils through a smaller arc. In the quiet they barely separate.
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.2 and st["hit"]>.26):
        st.update(hit=0.,count=st["count"]+1,pitch=h.pitch,side=-st["side"])
        st["span"] = (1.33,2.02,2.72,1.69,2.4,3.15)[st["count"]%6]+.56*(h.pitch-.5)
        st["bias"] = st["side"]*(.22+.51*h.pitch)
    st["slew"] += (st["bias"]-st["slew"])*(1-np.exp(-b/.14))
    st["place"] += (st["span"]-st["place"])*(1-np.exp(-b/(.32-.21*go)))
    voice = max(h.level*.8,np.exp(-st["hit"]/.42))
    # The short opening drops clamp the suns to the floor. In the long
    # ones they break loose, and finally carry the horizon with them.
    free = np.clip((j-1.1)/2.5,0,1)
    free = free*free*(3-2*free)
    slide = .26*np.sin(t*.43)+.25*st["slew"]
    arc = st["place"]+.31*np.sin(t*.96)*go
    if act>=3 and storm>.51:
        if act>=4:
            slide += 1.64*np.sin(s.since*np.pi/4)+.67*np.sin(s.since*np.pi/2)
        if n//16%2 or act==4:
            arc = s.since*.625+.35*np.sin(s.since*np.pi/4)+st["place"]*.55
        elif s.scene%3==2:
            slide += 2.7*np.sin(s.since*np.pi/8)
    centre = slide*free
    arc *= free*f.knob["Orbit"]
    u,i = st["u"],st["front"]
    d = gap(u,centre)
    # A fractured thread of ice at the very outside of the front truss.
    # Claps drive paired cracks from the zenith towards the low sun.
    grain = np.cos(9.425*u+way*t*1.4)
    halo = st["skin"]*(grain>.06)*(.27+.27*beat+.12*go)
    split = abs(d-4+min(4.,a*4.2))
    shard = np.clip((.31-split)*8,0,1)*max(0.,1-a*.88)*go
    emit(rgb,i,c["frost"],halo+.83*shard)
    # Underneath the sky, an inverted arc of frost. A second shell breaks
    # off the first on alternate phrases, crossing it at the far corners.
    v = st["v"]
    rear = gap(v,-centre)
    echo = abs(rear-2.1-.82*np.sin(t*.69+v*.78))
    frost = (echo<.115+.075*low)*(.34+.32*go)*((v>0)==flip)
    emit(rgb,st["back"],c["night"],frost)
    rim = abs(rear-4.3*k)
    emit(rgb,st["back"],c["gold"],(rim<.22)*((v>0)!=flip)*max(0.,1.12-k)*go*.78)
    # The four shafts of the halo foreshorten into the distance.
    z,high = st["z"],st["high"]
    rake = st["sign"]*.32*np.sin(t*1.57)
    shaft = np.abs(z+rake-.85+np.minimum(2.25,2.62*np.where(high,a,k)))
    wave = (shaft<.149+.105*low)*go*np.where(high,max(0.,1-a),max(0.,1-k))
    emit(rgb,st["ray"],c["apricot"],wave)
    emit(rgb,st["ray"],c["frost"],(np.cos(z*14+rake*4)>.72)*beat*high)
    rgb *= s.light*(1-.24*voice)
    # Low disc, alternating flares and the dark Fraunhofer line at its rim.
    wide = (.32+.16*low+.15*go+.85*(1-free)+.22*burst)*f.knob["Corona"]
    body = np.clip((wide-d)*10,0,1)
    inner = np.clip((wide*.64-d)*12,0,1)
    ring = abs(d-wide-.14-.13*low)
    strength = (.62+.24*go+.25*burst)*s.hero_light
    emit(rgb,i,c["gold"],strength*(body+.82*(ring<.054)))
    emit(rgb,i,c["sun"],strength*inner*(.5+.5*voice))
    shock = abs(d-wide-3.31*k)
    emit(rgb,i,c["apricot"],(shock<.14+.086*storm)*go*max(0.,1-k*.84)*s.light)
    for side in (-1,1):
        lead = side==st["side"]*way
        pos = centre+side*arc+st["slew"]*free*(1 if lead else .36)
        away = gap(u,pos)
        r = .238+.079*go+.145*voice*lead+.065*storm
        core = np.clip((r-away)*13,0,1)
        edge = (away<r+.17)&(away>r+.085)&st["skin"]
        glow = (core+.49*edge)*free*s.hero_light
        emit(rgb,i,c["apricot"],glow*(.75+.4*go))
        emit(rgb,i,c["sun"],core*voice*(.07+.91*lead)*s.hero_light)
    rgb *= (.17+.83*min(1.,f.energy*3.7))*(.16+.84*min(1.,max(0.,s.togo/8)))
