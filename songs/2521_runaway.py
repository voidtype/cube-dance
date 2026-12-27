"""1979. A loose tyre rolls out of town. A red reflector and three chalk marks go
round with the tread, catching each syllable, while the streetlights recede into dusk.
Every kick bumps it over a kerb, snare scuffs gravel horizontally out from the contact
patch. At the chorus it leaves the road, turns end over end, then lands still rolling."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"1979", "artist":"The Smashing Pumpkins", "bpm":126.87, "seconds":266}
SWATCHES = {"dust":"#de803d", "chalk":"#ffedbd", "lamp":"#ffb229",
            "reflector":"#ff2307", "slate":"#3a60a8"}
KNOBS = {"roll":Knob(1.,.45,1.65), "bounce":Knob(1.,0.,1.6)}
PADS = {"jump":Pad("fire","chalk"),"backspin":Pad("toggle","reflector")}
TAU = 2*np.pi


def setup(cube):
    at=Place(cube)
    x,y,z=(cube.xyz/1.30).T
    front=np.flatnonzero(z>.73)
    town=np.flatnonzero(z<-.73)
    road=np.flatnonzero(np.abs(z)<=.73)
    ground=np.flatnonzero((y<-.74)&(z>.72))
    # The four rods on an edge are the four rows of tread.
    offset=(np.maximum(np.abs(x),np.abs(y))>.91).astype(np.float32)*.14+(z>.91)*.18
    return dict(hero=Hero("voice",290,740),score=Score(),x=x,y=y,z=z,
                front=front, town=town, road=road, ground=ground,
                offset=offset.astype(np.float32),lane=at.lane.astype(np.float32),grain=at.grain,
                townpos=np.arctan2(x[town],y[town])/TAU, 
                t=0.,roll=.87, speed=.024, miles=0.,k=9.,a=9.,air=99.,side=1,flash=0.,
                marks=np.zeros(3),next=0,last=9.,pitch=.5,street=0.)


def add(rgb,i,tone,a):
    j=np.flatnonzero(a>.008)
    rgb[i[j]]+=a[j,None].astype(np.float32)*tone


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,740),k=9.,a=9.,air=99.,flash=0.,last=9.)
        v["marks"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    v["last"]+=b
    if e.snap:
        v["side"]*=-1
    v["k"]=0. if e.kick else v["k"]+b
    v["a"]=0. if e.snap else v["a"]+b
    v["air"]=0. if f.pad["jump"].pressed or s.drop else v["air"]+b
    age,t,k,a=v["air"],v["t"],v["k"],v["a"]
    flying=min(1.,max(0.,(12-age)/3))
    drive=max(flying,s.drive)
    day=f.track.progress if f.track else None
    dusk=min(1.,t/450) if day is None else day
    start=min(1.,t/13) if dusk<.05 else 1.
    scene=s.scene%4
    direction=-1 if f.pad["backspin"].active else 1
    # A heavier bass pulls the wheel downhill. Freewheel when the drums stop.
    pace=.035+.089*drive+.066*e.rumble+.064*flying
    v["speed"]+=(pace-v["speed"])*(1-np.exp(-b/.48))
    v["roll"]=(v["roll"]+direction*b*v["speed"]*f.knob["roll"])%1
    v["miles"]+=b*v["speed"]
    v["street"]+=b*(.09+.45*drive+.24*e.rumble)
    # Chalk three short sidewall marks one syllable at a time.
    v["marks"]*=np.exp(-b/1.14)
    if h.note or (h.on and v["last"]>.34 and abs(h.pitch-v["pitch"])>.18):
        j=(v["next"]+1)%3
        v["marks"][j]=1.
        v.update(next=j,pitch=h.pitch,flash=1.,last=0.)
    v["flash"]*=np.exp(-b/.38)
    flare=max(v["flash"],h.level*.78)
    # The road and its receding street lamps. Headlights echo the snare.
    i=v["road"]
    z,x,y=v["z"][i],v["x"][i],v["y"][i]
    dist=z*1.65+v["street"]+.32*np.sign(x)
    gaps=np.abs(dist-np.rint(dist))
    hot=(gaps<.105)&(y<0)
    colour=c["lamp"]*(1-dusk)+c["slate"]*dusk
    add(rgb,i,colour,hot*(.53+.4*drive))
    add(rgb,i,c["reflector"],(np.abs(z-.73+1.9*a)<.24)*(y<0)*drive)
    j=v["town"]
    windows=v["townpos"]*13+v["miles"]*.78
    keep=(np.abs(windows-np.rint(windows))<.108)&(v["y"][j]<.35+.24*np.sin(t*.29))
    add(rgb,j,colour,keep*(.50+.26*e.rumble)*(.28+.72*drive))
    # On the first turn it rolls along the sloping verge from the far corner.
    if start<1.:
        add(rgb,i,c["dust"],(x<0)*(y>0)*(np.abs(z+1-2*start)<.38))
    # The launch. A rim tipped away from us travels over the roof, down
    # the back and under the floor while the near tread keeps turning.
    if flying:
        for path in (i,j):
            y,z=v["y"][path],v["z"][path]
            phase=np.arctan2(y,z)/TAU-age/3.
            band=np.abs(phase-np.rint(phase))
            rim=(band<.125)&(np.abs(v["x"][path])>.74)
            track=phase*10+.22*v["lane"][path]
            add(rgb,path,c["slate"],rim*flying*1.17)
            add(rgb,path,c["chalk"],rim*(np.abs(track-np.rint(track))<.165)*flying*.84)
    # Kerbs deform the tyre. In the air the circle rolls over onto its
    # other side every turn. Keep the black rubber between the teeth.
    i=v["front"]
    x,y=v["x"][i],v["y"][i]
    hop=4*min(1.,k)*max(0.,1-k)*drive*f.knob["bounce"]
    climb=np.sin(np.pi*min(1.,age/10))*flying
    wobble=.11*np.sin(v["roll"]*TAU*2)*(1.7-start+.48*(scene==2))
    camber=flying*np.sin(TAU*age/3.)
    height=.21*hop+.53*climb-.11*e.thump
    dx=x-wobble-.23*camber
    dy=(y-height)*(1+.24*e.thump+1.32*abs(camber))
    angle=np.arctan2(dx,dy)/TAU
    r=angle-v["roll"]
    r-=np.floor(r)
    step=r*(10 if flying else 12)+v["offset"][i]*(1-2*(e.beats//16%2))
    tread=np.abs(step-np.rint(step))
    # Town lamps rake the rubber from alternating sides. In the build
    # the lit sector narrows down to the three marks by the valve.
    build=np.clip((10-s.togo)/9,0.,1.)
    low=(.035+.36*build)
    sector=(np.abs(r-.5)<(.46-low)*(.54+.46*start))|(flying>.1)
    shade=(.68+.26*drive+.25*flying)*(.82+.18*np.sign(x)*v["side"])
    if scene==1:
        shade*=np.where(y>.35,.46,1.)
    if scene==3:
        shade*=.7+.3*np.cos(2*TAU*angle+t*.7)
    stripe=(tread<.168+.067*e.rumble+.096*flying)&sector
    # The far shoulder disappears in shadow on every airborne turn.
    shadow=(y<-.72)&(np.abs(x)<.71)
    stripe&=~(shadow & (climb>.12))
    cool=max(.52*dusk,flying)
    under=c["dust"]*(1-cool)+c["slate"]*cool
    add(rgb,i,under,stripe*shade*(1+.3*flying))
    add(rgb,i,c["chalk"] if flying else c["lamp"],stripe*(tread<.068)*(.5+.37*e.thump))
    # The contact patch flattens and leaves a short chalk skid.
    j=v["ground"]
    xg=v["x"][j]
    patch=np.abs(xg-.33*v["side"])
    add(rgb,j,c["dust"],(patch<.145+.48*e.thump)*drive*(1-flying)*.85)
    gravel=np.abs(xg)-a*1.42+.21*v["lane"][j]
    add(rgb,j,c["lamp"],(np.abs(gravel)<.24)*drive*(1-flying))
    add(rgb,j,c["chalk"],(np.abs(gravel)<.18)*(v["grain"][j]>.57)*drive*(1-flying))
    if age<13.:
        # One bounce on landing, sending red dust into the two lower corners.
        landing=max(0.,1-abs(age-10.2)*.72)
        add(rgb,i,c["reflector"],(y<-.46)*landing)
    rgb*=s.light*(1-.75*build)
    # Follow the valve through the full revolution, even at the top of a jump.
    valve=np.minimum(r,1-r)
    add(rgb,i,c["reflector"],(valve<.049)*s.hero_light*(.84+.45*flare))
    add(rgb,i,c["chalk"],(valve<.012)*s.hero_light*flare)
    for n,mark in enumerate(v["marks"]):
        stripe=np.abs(r-.38-n*.081)<.015+.015*mark
        add(rgb,i,c["chalk"],stripe*(.22+mark+.24*flare)*s.hero_light)
    rgb*=min(1.,.18+3.2*f.energy)
