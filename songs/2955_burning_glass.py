"""A burning glass focuses a pale yellow disc on black paper at the foot of
the stage. Bright notes pull the focus sideways. A wisp curls up to the glass.
At the drop the spot eats a hole in the paper, showing a blood sun rolling
behind the ragged rim. Later two holes burn into one, then the paper catches
from above. A snare shakes flakes of hot paper off the rim."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "The Sun - Evol Intent Remix", "artist": "Black Sun Empire, Concord Dawn, Evol Intent", "bpm": 174.0, "seconds": 305}
SWATCHES = {"straw": "#ffdb38", "focus": "#fffce2", "ash": "#798dff",
            "sun": "#b80016", "fire": "#ff6700"}
KNOBS = {"lens": Knob(1., .5, 1.5), "curl": Knob(1., .25, 2.)}
PADS = {"ignite": Pad("fire", "fire"), "eclipse": Pad("hold", "sun")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T.astype(np.float32)
    # A tooth in the burnt edge spans a few centimetres, shared by nearby strips.
    rough=.06*np.sin(22*x-17*y+11*z)+.038*np.cos(42*y+27*z-34*x)
    smoke=np.flatnonzero(cube.posts)
    ceiling=np.flatnonzero(cube.rails & (y>0))
    return dict(score=Score(),hero=Hero("lead",335,1080),x=x,y=y,z=z,
                rough=rough,front=np.where(z>.71,1.,np.where(z>-.5,.30,.034)).astype(np.float32),
                lint=cube.rng.random(cube.n).astype(np.float32),
                smoke=smoke,ceiling=ceiling,phase=0.,fire=99.,note=9.,
                kick=9.,snap=9.,pitch=.5,spot=0.,act=0,first=0,wind=1)


def tint(rgb,tone,alpha,index=None):
    m=np.flatnonzero(alpha>.016)
    where=m if index is None else index[m]
    for j in range(3):
        rgb[where,j]+=tone[j]*alpha[m]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",335,1080),fire=99.,note=9.,kick=9.,snap=9.,
                 phase=0.,pitch=.5,spot=0.,act=0,first=0)
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    a["phase"]+=b
    a["fire"]+=b
    a["note"]+=b
    a["kick"]=0. if e.kick or s.drop else a["kick"]+b
    a["snap"]=0. if e.snap else a["snap"]+b
    if e.snap:
        a["wind"]*=-1
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.15 and a["note"]>.3):
        a.update(pitch=h.pitch,note=0.)
    if s.drop or f.pad["ignite"].pressed:
        a.update(fire=0.,first=e.beats,act=max(0,s.drops-1))
        if f.track and f.track.phrase:
            a["act"]=sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                         for k,p in enumerate(f.track.phrases) if p.time<f.track.phrase.time)
    t=a["phase"]
    age=a["fire"]
    n=e.beats-a["first"]
    act=((0,1,2,0,1)[a["act"]%5]+n//32)%3
    x,y,z=a["x"],a["y"],a["z"]
    front=a["front"]
    go=max(s.drive,min(1.,max(0.,10-age)))
    low=e.rumble
    accent=max(.75*h.level,np.exp(-a["note"]/.41))
    aim=(a["pitch"]-.46)*1.21
    a["spot"]+=(aim-a["spot"])*(1-np.exp(-b/.18))
    focus=a["spot"]+.15*np.sin(t*.4)
    squeeze=max(0.,1-s.togo/32)
    burning=age<10 or (s.drops and s.calm<5 and s.togo>14 and s.storm>.29)
    # The smoke breaks into curls at the snare. Each winds round a post
    # with a second, cooler strand moving up the opposite face.
    i=a["smoke"]
    drift=(y[i]*6.4-t*(.66+.73*go)+x[i]*2.6+z[i]*2)
    trail=np.clip(2.5*np.sin(drift+.75*np.sin(1.7*drift+t*.52)),0,1)
    shiver=abs(y[i]-(1-2.5*a["snap"])*a["wind"]*np.sign(x[i]))
    flake=np.clip(1.7-shiver*5,0,1)*max(0.,1-a["snap"])
    mist=trail*(.27+.31*(1-go))*(.72-.26*y[i])*(.48+.52*(x[i]>0))
    tint(rgb,c["ash"],(mist+flake*(.32+.42*go))*front[i]**.5,i)
    # The lens rocks overhead. The bass opens the two crescents apart.
    i=a["ceiling"]
    r=np.hypot(x[i]-.45*focus,z[i]-.84)
    gleam=np.clip(1.6-abs(r-(.33+.48*low+.16*np.sin(t*.31)))*10,0,1)
    tint(rgb,c["straw"],gleam*(.35+.28*low+.15*e.air),i)
    # An impact throws a flattened disc of reflected light along the floor.
    k=a["kick"]
    r2=(x-focus)**2+.86*(z-.95)**2
    dist=np.sqrt(r2+(y+.96)**2)
    skip=np.clip(1.5-abs(dist-(.21+k*1.86))*6.2,0,1)*max(0.,1-k*.92)
    tint(rgb,c["straw"],skip*(.26+.48*go)*front**.5)
    if not burning:
        radius=(.16+(.71+.23*np.sin(t*.16))*(1-squeeze)) * f.knob["lens"]
        d=dist-radius
        disc=np.clip(-d*7+.5,0,1)*(.42+.22*low)
        tint(rgb,c["straw"],disc*front)
        tint(rgb,c["fire"],np.clip(1.3-abs(d)*8,0,1)*.58*front**.5)
        pin=dist
    else:
        # The rim's first trip lasts eight beats. The exposed sun rises
        # behind it, then rolls against the tear in the sheet.
        lift=min(1.,age/8)
        sway=np.sin(.195*t)*(.23+.22*low)*lift
        high=1 if act==2 else -1
        dx=abs(x)-.88 if act==1 else x-sway
        dy=y-high*(.95-.42*lift)
        paper=np.sqrt(dx*dx+dy*dy+.61*(z-1)**2)
        spread=.58+1.56*(1-(1-lift)**2)
        if age>=8:
            spread=1.47+.44*np.cos((age-8)*np.pi/(4 if n//16%2 else 8))+.23*low
        tear=paper-spread+a["rough"]*f.knob["curl"]+.065*np.sin(11*y+7*x-t*2)
        rim=np.clip(1.4-abs(tear)*5.6,0,1)
        tint(rgb,c["fire"],rim*front**.5*(.81+.22*low))
        sparks=(abs(tear)<.46)*(a["lint"]>.82-.17*e.crack)
        tint(rgb,c["straw"],sparks*(.45+.43*e.crack)*front**.5)
        cx=.72*np.sin(.22*t)*lift
        cy=high*(.95-1.42*lift)+.33*np.sin(.37*t)
        sun=np.sqrt((x-cx)**2+(y-cy)**2+.51*(z-.56)**2)
        cut=np.clip((1.17+.39*low-sun)*12,0,1)*np.clip((-tear-.32)*14,0,1)*(sun>.53)
        if f.pad["eclipse"].held:
            cut*=sun>1.16
        tint(rgb,c["sun"],cut*front**.5*(.73+.29*low))
        # A note finds the two hottest points where the rim is tearing.
        pin=abs(tear+.06)+.17*abs(x-focus)
        pin=np.minimum(pin,abs(sun-1.07)+.28*abs(x-focus)+np.maximum(0,tear+.28))
    dim=.22+.78*min(1.,max(0.,s.togo/8))
    rgb*=s.light*dim*(1. if age<9 else .82)
    point=np.clip(1.55-pin/(.108+.11*accent),0,1)*front
    tint(rgb,c["focus"],point*(.45+.53*accent)*s.hero_light)
    # Let the filament retain heat through very short dips in the lead.
    rgb*=min(1.,.19+3*f.energy)
    if f.discontinuity or "embers" not in a or s.drop:
        a["embers"]=rgb.copy()
    a["embers"]+=(rgb-a["embers"])*(1-np.exp(-b/.14))
    rgb[:]=np.maximum(rgb*.89,a["embers"]*.88)
