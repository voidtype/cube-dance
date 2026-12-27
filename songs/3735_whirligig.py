"""Nanana. A peach coat button on two white strings, painted with the
drinking bird's turquoise hat, yellow beak and coral bulb. Every 'na'
dips the beak to a new position between the two black holes. Pull the
strings and it spins, release and it unwinds the other way. At the drop
the threads disappear and the button swells into a hot tangerine ball.
The next pull turns it edge on and the last splits its reflection off."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "(It Goes Like) Nanana - Edit", "artist": "Peggy Gou", "bpm": 130.0, "seconds": 231}
SWATCHES = {"peach": "#ff8148", "bulb": "#fc3040", "hat": "#02d6cb",
            "beak": "#ffe357", "juice": "#ff4704", "string": "#fff1df"}
KNOBS = {"twist": Knob(1.,.24,1.9), "holes": Knob(1.,.4,1.65)}
PADS = {"yank": Pad("fire","juice"), "unwind": Pad("hold","hat")}
PI = np.pi


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    ends=cube.rails & (abs(x)>abs(z))
    m=np.flatnonzero(~ends & (z>0))
    p=np.flatnonzero(ends)
    r=np.flatnonzero(~ends & (z<0))
    return dict(score=Score(),hero=Hero("lead",365,790),
                m=m,x=x[m],y=y[m],
                angle=np.arctan2(x[m],y[m]),p=p,along=(1-z[p])*.5,
                right=x[p]>0, upper=y[p]>0, outer=abs(y[p])>.92,
                r=r,back=np.arctan2(x[r],y[r]),
                t=0.,spin=0.,speed=0.,wind=0.,kick=9.,snap=9.,pitch=.5,
                start=0,round=0,side=1,low=0.,age=9.,na=0,throw=9.)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",365,790),spin=0.,wind=0.,speed=0.,
                 kick=9.,snap=9.,start=0,round=0,age=9.,throw=9.,na=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,round=s.drops,spin=0.,speed=0.,wind=0.,na=0)
        if f.track and getattr(f.track,"phrases",None) and f.track.elapsed is not None:
            v["round"]=max(1,sum(q.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,q in enumerate(f.track.phrases) if q.time<=f.track.elapsed+.2*s.span))
    tug=s.drop or f.pad["yank"].pressed
    v["throw"]=0. if tug else v["throw"]+b
    v["kick"]=0. if e.kick or tug else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["side"]*=-1
    v["t"]+=b
    v["age"]+=b
    count=e.beats-v["start"]
    left=(count//8)%2
    alt=(count//16)%2
    act=(s.scene+v["round"])%3
    t,age=v["t"],v["throw"]
    fly=np.clip((11-age)/3,0,1)
    free=np.clip((2.4-age)/.8,0,1)
    go=max(s.drive,fly)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.14))
    bass=v["low"]
    # Store energy in a twisted pair of strings. The note changes the
    # angle immediately. A long note keeps its highlight, even at a stop.
    way=(-1 if left else 1)*(-1 if f.pad["unwind"].held else 1)
    if h.note or (h.on and v["age"]>.245 and abs(v["pitch"]-h.pitch)>.125):
        v["na"]+=1
        v["pitch"]=h.pitch
        v["age"]=0.
        v["wind"]+=way*(.33+.35*h.pitch)
        v["spin"]+=way*.20
    if e.kick or tug:
        v["wind"]+=way*(.32+.38*go)
    v["wind"]=np.clip(v["wind"],-1.9,1.9)
    unwind=v["wind"]*(1-np.exp(-b/.30))
    v["wind"]-=unwind
    aim=way*(.17+.28*go+1.36*fly+.34*bass)
    v["speed"]+=(aim-v["speed"])*(1-np.exp(-b/.52))
    v["spin"]=(v["spin"]+f.knob["twist"]*(b*v["speed"]+unwind))%(2*PI)
    spin=v["spin"]
    note=max(np.exp(-v["age"]/.34),.77*h.level)
    strike=np.exp(-v["kick"]/.36)
    # The spinning disc intersects the front truss. A tilting face makes
    # two opposing arcs. Pulling hard brings the whole rim into view.
    x,y,m=v["x"],v["y"],v["m"]
    phase=v["angle"]-spin
    swing=.17*np.sin(.78*t)*(1-free)
    tilt=(.22+.29*alt+.11*act)*(1-free)
    if v["round"]==2 and age<8:
        tilt=.74*abs(np.sin(PI*age/3))
    long=x*np.cos(spin)+y*np.sin(spin)
    cross=y*np.cos(spin)-x*np.sin(spin)
    dist=np.sqrt((long-swing)**2+(cross*(1+tilt))**2)
    radius=.99+.13*bass+.11*strike+.05*go+.48*free+.12*fly
    disc=np.clip((radius-dist)*18,0,1)
    # Two punched holes, outlined by a rolled lip. Each na makes the
    # painted beak duck in, with an answering kick from the bulb.
    hole=abs(phase-PI*np.rint(phase/PI))
    width=(.37+.16*bass+.06*alt)*f.knob["holes"]*(1-free)
    cut=np.clip((hole-width)*25,0,1)
    lip=np.clip((.060-abs(hole-width))*25,0,1)*(1-free)
    shine=(.42+.45*np.cos(phase*2+.6))*cut
    body=disc*cut*(.35+.21*go+.47*fly+.14*strike)
    rim=np.clip((.07-abs(dist-radius+.05))*24,0,1)
    # Hat and bulb are painted half a turn apart. Their diameter follows
    # the melody. A short kick makes the bulb kick out past the moulding.
    dip=.42*note+.16*v["pitch"]
    theta=phase-1.48+dip
    delta=theta-2*PI*np.rint(theta/(2*PI))
    hat=np.clip((.285+.144*note-abs(delta))*20,0,1)
    beak=(delta<-.39)&(delta>-.60-.14*note)
    bulb=np.clip((.27+.38*strike-abs(PI-abs(delta)))*16,0,1)
    paint=1-free
    base=(body*(1-.8*hat*paint)+.34*rim*cut)*(1-.47*note*paint)
    pale=lip*disc*.46+shine*disc*.14*(1-free)
    # In the blur the two holes turn to curved highlights. On the last
    # pull only one survives and it runs the other way around the rim.
    glint=phase+dip if v["round"]!=3 else v["angle"]+spin-dip
    period=2*PI if v["round"]==3 else PI
    glint=abs(glint-period*np.rint(glint/period))
    pale+=free*np.clip((.32+.42*note-glint)*14,0,1)*(.38+.35*note)
    pale+=fly*disc*lip*.58
    fade=s.light*(.26+.74*np.clip(s.togo/8,0,1))
    hot=max(fly,.58*s.storm)
    pigment=c["peach"]*(1-hot)+c["juice"]*hot
    for j in range(3):
        enamel=base*pigment[j]+pale*c["string"][j]+bulb*paint*(.48+.55*strike)*c["bulb"][j]
        bird=hat*(.43+.73*note)*c["hat"][j]+beak*(.45+.69*note)*c["beak"][j]
        rgb[m,j]+=fade*enamel+s.hero_light*paint*bird
    # Thread two thin loops out towards the hands. A snare whips one
    # hand back, dragging a white knot along each of its strands.
    p,z=v["p"],v["along"]
    hand=v["right"]==(v["side"]>0)
    pitch=z*(1.45+1.74*bass)+spin/PI
    strand=v["outer"]==(np.sin(PI*pitch)>0)
    recoil=abs(z-1.53*v["snap"])
    knot=hand*np.clip((.185-recoil)*17,0,1)
    grip=np.clip((z-.90+.15*bass)*15,0,1)*strand
    hatbeat=max(0,1-abs(f.audio.beat-.52)*5)*min(1,e.air*3)
    thread=strand*(.14+.16*go)*(v["upper"]==bool(alt))*(v["right"]==bool(left))
    finger=(grip*(.36+.45*bass)+knot*.8+thread)*fade*paint
    rgb[p]+=(finger+paint*hatbeat*strand*(z<.21)*fade)[:,None]*c["string"]
    # A kick winds the far end. Each return of the hook detaches more
    # of the little bird's reflection, spinning against its parent.
    delta=v["back"]+(spin if act!=1 else -spin)+.9
    d=abs(delta-PI*np.rint(delta/PI))
    twin=v["round"]>=3 and s.storm>.56
    shadow=np.clip((.105+.29*strike+.13*twin+.14*fly-d)*18,0,1)
    rgb[v["r"]]+=(shadow*(.07+.21*go*(v["round"]>0)+.35*fly+.29*strike)*paint*fade)[:,None]*(c["hat"] if twin else c["bulb"])
    rgb*=min(1.,.17+f.energy*3)
