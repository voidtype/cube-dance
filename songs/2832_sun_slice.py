"""Shine in. Natalie tips a slice of ruby grapefruit against the window.
A pip slips through a pink segment on each syllable. First there is only
the rind, then at the drop sunlight comes right through the flesh and
picks out the ivory spokes. The second slice comes apart into two rolling
halves. In the last chorus three slices eclipse one another in the light."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Shine in", "artist":"Nu:Tone, Natalie Williams", "bpm":176.0, "seconds":317}
SWATCHES = {"skin":"#a7da19","ruby":"#b40847","pink":"#ff307a",
            "pulp":"#ff825f","pith":"#fff0ae"}
KNOBS = {"tilt":Knob(1.,.25,1.7), "segments":Knob(1.,.72,1.35)}
PADS = {"pip":Pad("fire","pith"), "split":Pad("toggle","pink")}
TAU=2*np.pi


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    angle=np.arctan2(y,x)/TAU
    side=(z<.73) & (z>-.73)
    face=(z>.73) & ~side & (~cube.corners | (z>.95) | cube.diagonals)
    radius=np.hypot(x,y)
    skin=(np.maximum(abs(x),abs(y))>.97) & (z>.95)
    # Distances measured around the cut face. On the depth beams the
    # rind curls back, carrying the cut marks into the slice behind it.
    u=angle+.135*np.where(side,1-z,0.)*np.sign(x*y)
    grain=cube.rng.random(cube.n).astype(np.float32)
    return dict(score=Score(), hero=Hero("voice",285,810), x=x,y=y,z=z,
                front=np.flatnonzero(face), fold=np.flatnonzero(side & ((abs(x)>.97) | (y<0))),
                rear=np.flatnonzero((z<-.73)&cube.edges),
                a=u, skin=skin, r=radius, grain=grain,
                tint=(.76+.24*np.sin(49*radius+grain*4+u*86)).astype(np.float32),
                age=9., snap=9., kick=9., spin=0., tip=0., sun=0.,
                t=0., count=0, pitch=.5, pip=0., start=0, fruit=0, hand=1)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,810),age=9.,snap=9.,kick=9.,sun=0.,
                 count=0,start=0,fruit=0,tip=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,fruit=s.drops,sun=1.,spin=0.)
        if f.track and f.track.phrase:
            v["fruit"]=sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.16)
    n=e.beats-v["start"]
    act=s.scene%4
    v["t"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["hand"]*=-1
    v["age"]+=b
    launch=min(1.,max(0.,(11-s.since)/3))
    go=max(s.drive,launch)
    goal=max(launch,s.storm if v["fruit"] and s.calm<4 else 0.)
    v["sun"]+=(goal-v["sun"])*(1-np.exp(-b/1.4))
    sun=v["sun"]
    split=(v["fruit"]==2 and sun>.35) or f.pad["split"].active
    stack=v["fruit"]>=3 and sun>.35
    k,r,t=v["kick"],v["snap"],v["t"]
    if h.note or f.pad["pip"].pressed or (h.on and abs(h.pitch-v["pitch"])>.22 and v["age"]>.4):
        v.update(age=0.,count=v["count"]+1,pitch=h.pitch)
        # High syllables choose upper segments. Repeated tones skip
        # across the central membrane to the other half.
        angle=.39*(h.pitch-.5)
        v["pip"]=angle if v["count"]%2 else .5-angle
        v["tip"]+=.026*(1 if n//8%2 else -1)
    dt=v["tip"]*(1-np.exp(-b/.18))
    v["tip"]-=dt
    way=1 if n//16%2==0 else -1
    v["spin"]+=dt+b*way*(.003+.012*go+.015*sun+.014*e.rumble)
    turn=v["spin"]
    age=v["age"]
    note=max(np.exp(-age/.55),.6*h.level)
    width=(.145+.049*go+.071*sun+.05*e.rumble)*f.knob["segments"]
    beam=.1*np.sin(t*.22)+.22*turn
    count=(9,12,8,10)[act]
    dim=(.16+.84*min(1.,s.togo/9))*s.light

    # Each membrane is pale, followed by a band of dark red fibre and
    # then the translucent pink sacs. Leave alternate wedges in shadow.
    i=v["front"]
    a=v["a"][i]
    lean=v["x"][i]*(.043*np.sin(.34*t)+.034*e.crack*v["hand"])*f.knob["tilt"]
    phase=a+lean-turn
    if split:
        phase=np.where(v["x"][i]<0,phase,a-lean+turn+.05)
    q=count*phase
    d=abs(q-np.rint(q))
    gap=abs(a-beam-np.rint(a-beam))
    lit=.5+.5*np.cos(TAU*(gap*(2 if act==2 else 1)))
    if split:
        lit=np.maximum(lit,1-lit)
    open_area=lit>.65-.23*go-.41*sun
    if stack:
        # Sunlight only makes it through the moving gaps between two
        # slices. The third, further back, turns on the offbeat.
        other=abs((a+turn*.72)*7-np.rint((a+turn*.72)*7))
        open_area &= (other>.13) | (gap<.15)
    flesh=(d<width) & open_area
    rind=v["skin"][i] & (d>width+.05) & (lit>.35)
    strength=(.38+.24*go+.38*sun)*v["tint"][i]
    pink=(.15+.68*sun+.12*note)*lit
    out=c["ruby"]*(strength*flesh)[:,None]
    out+=c["pink"]*(pink*flesh*.8)[:,None]
    out+=c["skin"]*(rind*(.48+.33*e.rumble))[:,None]
    spoke=(d<.048+.03*sun) & open_area
    out+=c["pith"]*(spoke*(.24+.34*sun+.08*note))[:,None]

    # Kick squeezes the cut edge in from both sides. On the snare,
    # juice flicks off on tangents, with the two halves taking turns.
    dist=abs(v["x"][i]) if n//8%2 else abs(v["y"][i])
    dist=.73*dist+.27*(v["x"][i]-.83*v["y"][i])
    squeeze=abs(dist-.93+1.4*k)
    compress=(squeeze<.15)*max(0.,1-k)*go
    out+=c["pulp"]*compress[:,None]*.62
    arc=(a-.23*v["hand"]-r*.51)*2
    juice=(abs(arc-np.rint(arc))<.086)*(v["grain"][i]>.27)
    out+=c["pith"]*(juice*max(0.,1-r)*go*.48)[:,None]
    rgb[i]=out*dim

    # A fold of peel and a staggered echo of the cut face on the sides.
    j=v["fold"]
    depth=v["z"][j]
    peel=depth*.82+v["a"][j]*2.7+turn*2
    if split:
        peel+=v["x"][j]*turn*4
    strip=abs(peel-np.rint(peel))
    edge=(strip<.12+.08*e.rumble)*(.25+.47*go)
    syrup=(abs(depth-.74+1.9*k)<.24)*max(0.,1-k)*go
    rgb[j]=(c["skin"]*edge[:,None]+c["pink"]*syrup[:,None])*dim
    if stack:
        j=v["rear"]
        back=8*(v["a"][j]+turn*.52)
        rgb[j]=c["ruby"]*((abs(back-np.rint(back))<.19)*dim*.82)[:,None]

    # A single pale seed, with a coral halo, slips in the cut groove.
    # The last slice keeps its seed in silhouette inside a bright segment.
    centre=v["pip"]+.083*(1-np.exp(-age/.56))*v["hand"]
    delta=abs(a-centre-np.rint(a-centre))
    halo=np.clip((.059+.018*note-delta)*40,0,1)
    seed=(delta<.028+.009*note)
    glow=(.28+.72*note)*s.hero_light
    if stack:
        rgb[i]*=(1-seed*.87)[:,None]
        halo*=~seed
        rim=(delta>.027)&(delta<.041)
        rgb[i]+=c["pith"]*(rim*glow*.54)[:,None]
    rgb[i]+=c["pulp"]*(halo*glow*.56)[:,None]
    if not stack:
        rgb[i]+=c["pith"]*(seed*glow*.85)[:,None]
    rgb*=min(1.,.12+3*f.energy)*(.68+.32*sun)
