"""The triangle player counts out a long rest. A silver beater lifts and falls short
while the basses bow in oxblood and the violin bows slash back on each snare.
Little open triangles hang in the front braces. At the drop the instrument rings
right round three beams, shedding triangular wavefronts. The next strike rings
backwards and the last sets two instruments vibrating against each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Triangles", "artist": "Logistics", "bpm": 174.0, "seconds": 278}
SWATCHES = {"wood": "#cf441c", "wine": "#aa0a2e", "rosin": "#ffac56",
            "steel": "#80accc", "ping": "#d2faff", "ring": "#138aff"}
KNOBS = {"sustain": Knob(1., .45, 1.7), "bow length": Knob(1., .55, 1.45)}
PADS = {"ting": Pad("fire", "ping"), "tremolo": Pad("hold", "ring")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    ax, ay, az = abs(x), abs(y), abs(z)
    # A right triangle on each outward corner panel, including just one diagonal.
    wire = np.zeros(cube.n,bool)
    for run in cube.runs:
        if not cube.corners[run.start] or min(z[run])<.94:
            continue
        a,b=ax[run],ay[run]
        if ((a[-1]-a[0])*(b[-1]-b[0])<-.01 or min(a)>.94 or min(b)>.94):
            wire[run]=True
    wire &= ~((ay < .82) & (ax > .96))
    outside = ((ax > .98).astype(int)+(ay > .98)+(az > .98)) >= 2
    rod = (z > .75) & ((cube.posts & ((y < .58) | (x < 0))) |
                       (cube.rails & (y < 0) & (ax < .78)) | (wire & (y < 0)))
    along = np.where(cube.posts | (ax > .78), np.where(x<0, 1-y, 5+y), 3+x)
    # Four orientations of a triangular prism. The depth slope makes its
    # three surfaces cut the side rails at different points in the stroke.
    prisms = []
    for a,b in ((x,y),(-y,x),(-x,-y),(y,-x)):
        prisms.append(np.maximum(-b, .866*abs(a)+.5*b)+.49*(1-z))
    strings = np.flatnonzero(cube.edges & ((z>.7) | ((az<.76) & (outside | (y<0)))))
    rail = np.where(ax < az, x, z)
    return dict(score=Score(), hero=Hero("lead", 325, 490), x=x,y=y,z=z,wire=np.flatnonzero(wire),
                echo=np.where(cube.edges,np.where(z>0,.96,.56),0.).astype(np.float32),
                rod=np.flatnonzero(rod), along=along[rod], outer=outside[rod],
                sticks=np.flatnonzero(cube.posts & (x>0) & (z>.95)),
                strings=strings, u=np.where(cube.posts,y,rail)[strings],
                bank=np.sign(x*z)[strings], timber=(y[strings]<0),
                depth=np.where(z[strings]>.7,.95,.68).astype(np.float32), prisms=prisms,
                clock=0., bow=0., strike=99., snap=99., kick=99., note=99.,
                hit=0, side=1, turn=0, origin=0, pitch=.5)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,490),strike=99.,snap=99.,kick=99.,note=99.,origin=0,hit=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    if s.drop:
        v.update(origin=e.beats,turn=(s.drops-1)%4)
    n=e.beats-v["origin"]
    v["clock"]+=dt
    v["kick"]=0. if e.kick or s.drop else v["kick"]+dt
    v["snap"]=0. if e.snap else v["snap"]+dt
    if e.snap:
        v["side"]*=-1
    v["note"]+=dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.23 and v["note"]>.35):
        v.update(note=0.,hit=v["hit"]+1,pitch=h.pitch)
    repeat=f.pad["tremolo"].held and v["strike"]>.72
    if s.drop or f.pad["ting"].pressed or repeat:
        v["strike"]=0.
    else:
        v["strike"]+=dt
    t=v["strike"]
    ring=min(1.,max(0.,(11-t)/3))
    go=max(s.drive,ring)
    x,y,z=v["x"],v["y"],v["z"]
    k,r=v["kick"],v["snap"]
    level=min(1.,.13+3.5*f.energy)
    hold=.16+.84*min(1.,s.togo/8)
    act=(s.scene+s.drops)%4
    v["bow"]+=dt*(.52+go*.87)*(1 if n//8%2==0 else -1)
    # Bows move in opposing desks. The low strings take a wide downbow,
    # the snare reverses the upper ones and sends the rosin off their tips.
    i,u=v["strings"],v["u"]
    low=v["timber"]
    phase=v["bow"]+v["bank"]*(.6+act*.38)+z[i]*(.63 if n//16%2 else 0.)
    pos=.51*np.sin(phase)
    pos=np.where(low,pos-.35*e.thump, pos+.39*v["side"]*e.crack)
    gap=abs(u-pos)
    width=(.092+.057*go+.11*e.rumble*low)*f.knob["bow length"]
    body=(gap<width)*v["depth"]*(.36+.37*go)
    tone=body[:,None]*np.where(low[:,None],c["wine"],c["wood"])
    bowtip=(abs(gap-width)<.031)*(.38+.48*go)
    stroke=bowtip
    if k<1:
        d=abs(u) if act%2 else .8-abs(u)
        kick=(abs(d-.95*k)<.17)*low*(1-k)*go
        stroke=stroke+.85*kick
    if r<1:
        snap=(abs(v["side"]*u+.76-1.67*r)<.20)*(~low)*(1-r)*go
        stroke=stroke+.83*snap
    rgb[i]=tone+stroke[:,None]*c["rosin"]
    rgb*=s.light*hold*(1-.84*ring)

    # The ringing prism expands in three overtone bands. Later the opposing
    # triangle contracts through it. A note shakes one new corner free.
    sound=max(ring,go*max(0.,s.storm-.4)*.95)
    if sound>.08:
        q=(v["turn"]+s.scene)%4
        age=t if t<10 else v["clock"]
        a=v["prisms"][q]
        wave=abs((a-.55*age+.55)%1.1-.55)
        rim=np.clip((.08+.024*e.rumble-wave)*32,0,1)
        if s.drops>=3 or act==3:
            b=v["prisms"][(q+2)%4]
            rim=np.maximum(rim,.78*(abs((b+.37*age+.64)%1.28-.64)<.083))
        rgb+=(rim*sound*v["echo"]*s.light*hold)[:,None]*c["ring"]

    # Counting off. A hanging wire and a beater poised below the open end.
    note=max(h.level*.58,np.exp(-v["note"]/.52))
    pulse=1. if t<.24 else np.exp(-t/(3*f.knob["sustain"]))
    bells=v["wire"]
    choice=(x[bells]>0)==bool(v["hit"]%2)
    lit=.31+.19*go+.68*note*choice+.55*pulse
    rgb[bells]+=c["steel"]*lit[:,None]*s.hero_light
    i=v["sticks"]
    height=.55 if s.togo<2 or t<.22 else .05+.37*np.sin(v["clock"]*np.pi/4)+.16*note
    d=height-y[i]
    rgb[i]+=(((d>0)&(d<.48))*.52+(abs(d)<.075)*.85)[:,None]*c["ping"]*s.hero_light

    # Steel conducts the strike round the open bend. Every clear tone sends
    # a shorter reflection down it from one of the two ends.
    i,u=v["rod"],v["along"]
    d=u if s.drops%2==0 else 5.6-u
    front=4.5*t-d
    heat=np.clip(front*6+.9,0,1)*np.exp(-np.maximum(front,0)/(6*f.knob["sustain"]))
    if s.drops>=3:
        heat=np.maximum(heat,np.clip((4.5*t-5.6+d)*6+.9,0,1)*pulse)
    glint=abs((u if v["hit"]%2 else 5.6-u)-(.45+v["note"]*3.8))
    shine=(glint<.40)*np.exp(-v["note"]*.8)
    metal=v["outer"]*(.16+.06*h.level+.36*pulse)+heat*.77+ring*.48
    blue=metal[:,None]*(c["steel"]*(1-ring)+c["ring"]*ring)
    rgb[i]+=(blue+(.76*shine+.68*heat)[:,None]*c["ping"])*s.hero_light
    rgb*=level
