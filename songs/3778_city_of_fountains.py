"""Four dancing fountains in Kansas City. Violet spillways advance a step for each
bass pulse. The voice tosses an aqua ball of water to pitch height. A clap breaks it
into silver drops. The chorus turns two separate jets into a great arch and its
reflection. Later the pools exchange places with the sky, one bay at a time."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Kansas City - Lifelike Remix", "artist": "Sneaky Sound System", "bpm": 129.98, "seconds": 405}
SWATCHES = {"basin":"#6020ff", "water":"#00eab6", "spray":"#acfff7", "lilac":"#c781ff"}
KNOBS = {"pressure":Knob(1,.5,1.45), "ripples":Knob(1,.55,1.7)}
PADS = {"crown":Pad("fire","spray"), "invert":Pad("toggle","basin")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    i = np.flatnonzero(cube.posts)
    # Each bank of pipes is staggered across the truss, inner to outer.
    offset = np.clip((abs(x[i])+abs(z[i])-1.68)*3.5,0,1)
    decks = []
    for sign in (-1,1):
        j = np.flatnonzero((~cube.posts)&(sign*y>0))
        u = np.where(abs(x[j])<abs(z[j]),x[j],z[j])
        decks.append((j,u,abs(u),z[j]>.76,abs(x[j])>.77,cube.diagonals[j]))
    return dict(score=Score(),hero=Hero("voice",300,1335), decks=decks, pipes=i, up=(y[i]+1)*.5,
                rank=offset, bank=((x[i]>0)+2*(z[i]<0)).astype(int), grain=cube.rng.random(len(i)).astype(np.float32),
                time=0., wave=0., step=0, kick=8., clap=8., song=9., arch=99., last=.5,
                count=0, start=0, balls=[], low=0., pulse=False)


def light(rgb,i,col,amount):
    j = np.flatnonzero(amount>.012)
    rgb[i[j]] += amount[j,None]*col


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",300,1335),time=0.,wave=0.,step=0,kick=8.,clap=8.,song=9.,
                  arch=99.,last=.5,count=0,start=0,balls=[],low=0.,pulse=False)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats,time=0.,wave=0.,step=0,balls=[])
    st["time"] += dt
    st["arch"] = 0 if s.drop or f.pad["crown"].pressed else st["arch"]+dt
    t,age = st["time"],st["arch"]
    fan = max(0.,min(1.,(10-age)*.5))
    go = max(fan,s.drive)
    n = e.beats-st["start"]
    act = s.scene%5
    mirror = n//8%2
    duet = n//16%2
    st["kick"] = 0 if e.kick or s.drop else st["kick"]+dt
    st["clap"] = 0 if e.snap else st["clap"]+dt
    k,snap = st["kick"],st["clap"]
    low = min(1.,max(e.rumble,f.audio.bass))
    if low>.48 and not st["pulse"]:
        st["step"] += -1 if mirror else 1
    st["pulse"] = low>(.32 if st["pulse"] else .48)
    st["low"] += (low-st["low"])*(1-np.exp(-dt/.12))
    st["wave"] += (st["step"]-st["wave"])*(1-np.exp(-dt/.16))
    bass = st["low"]
    # The plaza has five arrangements, including alternate jets, a canon
    # from front to back and the inverted fountains after the arch.
    inverted = bool(act==3 and s.drops) ^ f.pad["invert"].active
    st["song"] += dt
    if h.note or (h.on and st["song"]>.33 and abs(h.pitch-st["last"])>.20) or age==0:
        st.update(song=0.,last=h.pitch,count=st["count"]+1)
        st["balls"] = st["balls"][-2:]+[[0.,(st["count"]+mirror)%2,
                          min(.96,(.35+.61*h.pitch)*f.knob["pressure"]),bool(duet or fan)]]
    i,b = st["pipes"],st["bank"]
    y = 1-st["up"] if inverted else st["up"]
    if act==4 and not fan:
        y = np.where((b%2)==mirror,1-y,y)
    rank = st["rank"]
    # Gravity makes each water column hang at its apex. The bass operates
    # the secondary pumps while the kick drives the central pair.
    offset = np.array(((0,.5,.25,.75),(0,.25,.5,.75),(.5,0,0,.5),
                       (0,0,.5,.5),(0,.5,.5,0))[act])
    phase = (t/(4 if duet else 2)+offset)%1
    lift = 4*phase*(1-phase)
    heights = (.15+lift*(.24+.29*go)+.14*bass)*f.knob["pressure"]
    heights = heights*(1-fan)+fan*(.98+.055*np.cos(np.pi*t))
    edge = heights[b]-(1-rank)*(.12+.11*bass)
    strength = np.where(b<2,1.,.32 if fan else .16)
    spout = (y<edge)&(rank>.45)&(b<2)
    spout &= np.cos(12*y-3.14*t+rank*2) > -.50
    gap = abs(y-edge)
    light(rgb,i,c["water"],spout*strength*(.34+.36*go+.23*fan))
    light(rgb,i,c["spray"],(gap<.038)*strength*(.52+.34*e.air))
    light(rgb,i,c["basin"],(y<.12+.16*bass)*(rank<=.45)*strength*(.35+.53*bass))
    # Clap blows the mist away from the lips of the jets.
    mist = abs(y-edge+.55*snap**2-.23*st["grain"])
    light(rgb,i,c["lilac"],(mist<.14)*(st["grain"]>.36)*max(0.,1-snap)*strength)
    # Concentric stepped spillways in the lower basin. The high water
    # bridges the two front corners, folding back on the off beat.
    for level,(j,u,r,front,side,diag) in enumerate(st["decks"]):
        weight = np.where(front,1.,np.where(side,.39 if not fan else .54,.10))
        if level==inverted:
            rings = r*(2.1+.67*duet)*f.knob["ripples"]-.32*st["wave"]-.19*t
            steps = abs(rings-np.rint(rings))<.10+.038*bass
            light(rgb,j,c["basin"],steps*weight*(.46+.51*bass))
            kick = abs(r-1.5*k)
            light(rgb,j,c["water"],(kick<.213)*go*weight*max(0.,1.26-k))
            light(rgb,j,c["lilac"],diag*front*(.42+.51*e.thump))
        else:
            arch = max(fan,s.storm if s.drops else .0)
            reach = .23+.47*(1+np.cos(np.pi*t*.5)) if not fan else 1.1
            stream = (r>1-reach)&(front|(side & (u>.24)))&~diag
            braid = np.sin(10*u+4*t+side*2)>.03
            light(rgb,j,c["water"],stream*weight*arch*(.22+.68*braid))
            light(rgb,j,c["spray"],(abs(r-(1-1.76*snap))<.165)*weight*go*max(0.,1-snap))
            hat = max(0.,1-abs(f.audio.beat-.5)*6)*min(1.,2.8*e.air)
            light(rgb,j,c["lilac"],(abs(u*4-np.rint(4*u))<.1)*weight*hat)
            light(rgb,j,c["basin"],(abs(r-.65)<.105)*front*(.47+.46*h.shine)*(.4+.6*go))
    build = min(1.,.18+s.togo/10)
    rgb *= s.light*build*(1-.21*h.shine)
    # Each syllable launches a pearl. The newest one has a bright core,
    # the rest break into smaller beads on their way down.
    for ball in st["balls"]:
        ball[0] += dt
        a,hand,apex,both = ball
        p = a/(1.12+.76*apex)
        if p>=1:
            continue
        d = abs(y-(.095+4*p*(1-p)*(apex-.095)))
        selected = (b<2)&((b==hand)|both)
        gem = (d<.108-.044*p)*selected
        light(rgb,i,c["water"],gem*(1-p*.56)*s.hero_light*build**.5)
        light(rgb,i,c["spray"],(d<.061)*selected*(1-p*p)*s.hero_light*build**.5)
    st["balls"] = [v for v in st["balls"] if v[0]<1.12+.76*v[2]]
    rgb *= min(1.,.15+f.energy*3.3)
