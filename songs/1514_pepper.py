"""Revulsion. A yellow fingertip tests a plate of milk. Pepper rushes away
from every growl and drifts back while the hand hovers above it. The punch
through the plate at the drop throws its rim up both posts. Kicks keep it
bouncing and the snare flings droplets across the ceiling. A second hand
punches back from underneath, turning the last plate upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Revulsion", "artist": "Mefjus", "bpm": 172.0, "seconds": 340}
SWATCHES = {"milk": "#eef3c7", "pepper": "#662609", "sour": "#dbff00",
            "soap": "#88ae23", "nail": "#ffff82"}
KNOBS = {"pepper": Knob(1.,.2,1.5), "repel": Knob(1.,.2,1.65)}
PADS = {"poke": Pad("fire","sour"), "invert": Pad("toggle","milk")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Each side of the dish curls up into the posts. Grain is fixed in
    # the milk. Sample it at the old position of the displaced liquid.
    j = np.flatnonzero(cube.rails|cube.corners)
    u = np.where(abs(z)>abs(x),np.where(z>0,x,4-x),np.sign(x)*(2-z))
    lane = np.zeros(cube.n,np.int32)
    for r,part in enumerate(cube.runs):
        lane[part] = r%12
    dishes = []
    for side in (1,-1):
        i = j[y[j]*side<0]
        dishes.append((i,u[i],lane[i],z[i]>.68))
    i = np.flatnonzero(cube.posts)
    quarter = (x>0).astype(np.int32)*2+(y>0)
    return dict(quarter=quarter, size=np.bincount(quarter), glow=np.zeros(4),
                score=Score(),hero=Hero("bass",55,290),dishes=dishes,
                salt=cube.rng.random((12,512)).astype(np.float32),
                post=i,y=y[i],sign=np.sign(x[i]),front=z[i]>0,lanes=lane[i],
                grain=cube.rng.random(cube.n).astype(np.float32),
                verse=0,start=0,clock=0.,poke=9.,kick=9.,slap=9.,side=1.,point=.5,
                mass=0.,pitch=.3,manual=9.,count=0)


def add(rgb,i,col,w):
    j = np.flatnonzero(w>.008)
    rgb[i[j]] += w[j,None]*col


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st['glow'].fill(0.)
        st.update(hero=Hero("bass",55,290),verse=0,start=0,poke=9.,kick=9.,slap=9.,manual=9.,mass=0.,count=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["clock"] += b
    if s.drop:
        st.update(start=e.beats,verse=s.drops)
        if f.track and f.track.phrase:
            st["verse"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12) or s.drops
    n = e.beats-st["start"]
    turn = 1-2*(n//8%2)
    pair = n//16%2 or st["verse"]==2
    act = (s.scene+st["verse"])%4
    st["manual"] = 0. if f.pad["poke"].pressed else st["manual"]+b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap else st["slap"]+b
    st["poke"] += b
    if h.note or s.drop or f.pad["poke"].pressed or (h.on and abs(h.pitch-st["pitch"])>.19 and st["poke"]>.26):
        st.update(poke=0.,side=-st["side"],pitch=h.pitch,count=st["count"]+1)
        st["point"] = st["side"]*(.15+.66*h.pitch)
    st["mass"] += (h.level-st["mass"])*(1-np.exp(-b/.17))
    bass = st["mass"]
    age = min(s.since,st["manual"])
    smash = min(1.,max(0.,(10-s.since)/2))
    go = max(smash,s.drive)
    wild = bool(s.drops and s.storm>.54 or age<4)
    upside = bool(st["verse"]>=3 and wild) ^ f.pad["invert"].active
    t,k,a,p = st["clock"],st["kick"],st["slap"],st["poke"]
    # The leading edge of the clear patch outruns the finger. It takes
    # several beats for the suspended pepper to creep back across it.
    force = f.knob["repel"]*max(np.exp(-p/1.24),.88*smash)
    reach = (.14+1.36*force)*min(1.,.23+8*p) if age>.55 else 1.93
    i,u,lane,near = st["dishes"][int(upside)]
    point = st["point"]
    dist = abs(u-point)
    if pair and wild:
        dist = abs(abs(u)-abs(point))
    home = np.maximum(0.,dist-.86*reach)
    source = home+.15*np.sin(5*u+t*.64)+.035*e.thump
    speck = st["salt"][lane,(source*32).astype(np.int32)%512]
    free = dist<reach*.69
    jam = (dist>=reach*.69)&(dist<reach*1.08)
    dark = (speck<(.48+.28*jam)*f.knob["pepper"])&~free
    bowl = abs(u)<1.32+.62*bass+.22*np.sin(t*.76)
    if wild:
        bowl &= (dist>.29+.36*e.thump) | (abs(u)>.93)
    milk = (.30+.12*go+.14*e.thump+.19*smash)*np.where(near,1.,.52)
    add(rgb,i,c["milk"],(~dark)*bowl*milk)
    add(rgb,i,c["pepper"],dark*bowl*(speck>.25)*(.71+.27*go))
    add(rgb,i,c["soap"],(abs(dist-reach)<.12)*(.34+.63*force))
    # Parabolic rim flight. The first impact peels the whole lip off,
    # then kicks throw it from one side to the other, tilting with bass.
    j,side = st["post"],st["sign"]
    y = st["y"]*(-1 if upside else 1)
    front = st["front"]
    phase = min(1.,k/(1.62 if wild else 2.2))
    lift = 4*phase*(1-phase)
    lean = side*turn*(.09+.39*bass)
    high = -.84+lift*(.52+.54*go)+lean
    if age<3.8:
        flight = np.clip((age-.29*(side<0)*(st["verse"]==2))/3.5,0,1)
        high = -.85+1.78*4*flight*(1-flight)+.34*lean
    elif wild:
        high += (.31,.43,.52,.36)[act]*np.sin(1.67*t+lean*3)
        if act==3:
            high = high*side
    high = np.clip(high,-.82,.82)
    d = y-high
    fluid = abs(d)<.16+.25*bass+.17*smash
    dots = st["salt"][st["lanes"],((d+3.1)*48).astype(np.int32)%512]
    band = fluid & ((dots>.35*f.knob["pepper"])|(abs(d)<.09))
    weight = np.where(front,1.,.38*go)
    add(rgb,j,c["milk"],band*weight*(.38+.22*go+.16*smash))
    add(rgb,j,c["soap"],(abs(d+.16+.25*bass)<.085)*weight*(.37+.52*bass))
    # Separated drops leave the rim as the snare hits. The tallest
    # burst reaches the corners and breaks across the opposite rail.
    gap = y+1-2.72*a+.22*side+.24*st["grain"][j]
    add(rgb,j,c["sour"],np.clip((.43-abs(gap))*4,0,1)*weight*(st['grain'][j]>.41)*go*.52)
    r,v,_,close = st["dishes"][1-int(upside)]
    spray = abs(abs(v)-1+1.75*max(0.,a-.49))
    add(rgb,r,c["milk"],np.clip((.43-spray)*5,0,1)*min(1.,max(0.,min(a-.32,1.22-a)*4))*close*go*(st["grain"][r]>.32)*.57)
    rgb *= s.light*(.13+.87*min(1.,max(0.,s.togo/8)))

    # One opaque fingertip, its crescent nail and a clean hole in the
    # speckles. The knuckle follows a beat later in the loud passages.
    pulse = max(np.exp(-p/.59),np.exp(-age/.92))
    finger = 1.05-min(1.,pulse+.22*bass)*1.85
    if age<.9:
        finger = -.83+1.62*age**2
    hand = ((side==st["side"]) | bool(pair and wild)) & front
    tip = y-finger
    nail = (tip>-.075)&(tip<.09)
    pad = (tip>=.09)&(tip<.48+.33*bass)
    level = (.53+.34*pulse+.10*h.level)*s.hero_light
    add(rgb,j,c["sour"],hand*pad*level)
    add(rgb,j,c["nail"],hand*nail*level)
    touch = (dist<.16+.29*pulse)&near
    rgb[i[touch]] *= .11
    add(rgb,i,c["sour"],touch*level)
    add(rgb,i,c["nail"],(dist<.087)*near*level)
    if wild:
        strike = abs(v-st["side"]*(.45+.36*turn))
        add(rgb,r,c["soap"],(strike<.20+.58*bass)*close*go*.68)
    # Keep the rims pale even when spray overlaps a knuckle.
    np.minimum(rgb,.87,out=rgb)
    rgb *= min(1.,.14+3.5*f.energy)
    # Let new spray take light from the milk underneath it. Slow the
    # rise in power on each side without blurring the individual grains.
    q = st["quarter"]
    power = np.bincount(q, weights=rgb[:,1]**2)/st["size"]
    limit = st["glow"] + .097*b
    if s.since<.38:
        limit += .4*b
    st["glow"] = np.minimum(limit,power)
    rgb *= np.sqrt(st["glow"]/np.maximum(power,1.e-6))[q,None]
