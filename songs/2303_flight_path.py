"""Megaloud. Living under the flight path. Porcelain walks along thin violet
shelves with each growl. Every high squeal shakes one cup free. The kicks
rattle the shelves and the snare knocks the stacks sideways. When the jet
passes, the china falls together, the roof disappears under a black fuselage
and four hollow wheels come down between acid wing lamps. The next planes
bank left, dive in nose first, then bank right with their wheels bouncing."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Megaloud - Original Mix", "artist":"Far Too Loud", "bpm":128.0, "seconds":346}
SWATCHES = {"ultraviolet":"#7220ff", "glaze":"#c6acff", "lime":"#9eff08", "china":"#f8fff0"}
KNOBS = {"rattle":Knob(1.,0.,2.), "struts":Knob(1.,.4,1.35)}
PADS = {"flyby":Pad("fire","lime"), "invert":Pad("toggle","glaze")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    r=np.flatnonzero(cube.rails)
    i=np.flatnonzero(cube.posts)
    j=np.flatnonzero(cube.corners)
    cross=abs(x[r])<abs(z[r])
    run=np.where(cross,x[r],z[r])
    # A single long strip supports the crockery. The other strips
    # have room for two ranks of crockery with a different glaze.
    outside=(abs(cube.xyz)>1.25).sum(axis=1)>=2
    lip=outside[r]
    return dict(score=Score(),lead=Hero("lead",335,1360),motor=Hero("bass",48,235),
                x=x,y=y,z=z,r=r,i=i,j=j,u=run,cross=cross,lip=lip,outer=outside,
                brace=cube.diagonals,front=np.where(z>.68,1.,.41).astype(np.float32),
                tick=0.,start=0,kick=9.,snare=9.,passage=99.,trip=0,note=9.,
                side=-1,pitch=.5,walk=0.,offset=0.,wobble=0.,crawl=0.,pressure=0.)


def add(rgb,i,col,amt):
    k=np.flatnonzero(amt>.012)
    rgb[i[k]]+=col*amt[k,None]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(lead=Hero("lead",335,1360),motor=Hero("bass",48,235),tick=0.,
                 start=0,kick=9.,snare=9.,passage=99.,trip=0,note=9.,side=-1,
                 walk=0.,offset=0.,wobble=0.,crawl=0.,pressure=0.)
    h,m=a["lead"],a["motor"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    m.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        a.update(start=e.beats,trip=s.drops,tick=0.)
        if f.track and f.track.phrase:
            seq=f.track.phrases
            a["trip"]=max(s.drops,sum(q.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                                     for k,q in enumerate(seq) if q.time<=(f.track.elapsed or 0)+.2*s.span))
    a["passage"]=0. if s.drop or f.pad["flyby"].pressed else a["passage"]+b
    a["kick"]=0. if e.kick or s.drop else a["kick"]+b
    a["snare"]=0. if e.snap else a["snare"]+b
    a["note"]+=b
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.20 and a["note"]>.29):
        a.update(note=0.,pitch=h.pitch,side=-a["side"])
    a["tick"]+=b
    t,age=a["tick"],a["passage"]
    n=e.beats-a["start"]
    act=(s.scene+a["trip"])%4
    plane=np.clip((12-age)/3,0,1)
    go=max(s.drive,plane)
    mirror=1 if n//8%2 else -1
    wing=(.36,0.,-.36,.15)[a["trip"]%4]
    if f.pad["invert"].active:
        wing=-wing
    x,y,z=a["x"],a["y"],a["z"]
    hot=c["lime"]
    uv=c["ultraviolet"]
    k=np.exp(-a["kick"]/.33)
    clap=np.exp(-a["snare"]/.36)
    ping=max(np.exp(-a["note"]/.36),.56*h.level)
    low=.65*m.level+.35*e.rumble
    a["pressure"]+=(low-a["pressure"])*(1-np.exp(-b/.16))
    bass=a["pressure"]
    if m.note:
        a["walk"]+=mirror*(.19+.46*m.pitch)
    a["offset"]+=(a["walk"]-a["offset"])*(1-np.exp(-b/.12))
    a["wobble"]+=b*(3+6*m.pitch)
    a["crawl"]+=b*(.07+.45*bass)*go
    jitter=(.044*bass*np.sin(a["wobble"])+.049*k*mirror)*f.knob["rattle"]
    # Lamps spaced down the shelves. Their rims run away towards
    # the edge on each new bass attack and collect under the wing.
    r,u=a["r"],a["u"]
    top=y[r]>0
    crowd=a["front"][r]
    shelf=a["lip"] & (z[r]>.53) & ((abs(u)>.17) | top)
    phase=u if act in (0,2) else abs(u)
    drift=a["offset"]+.22*a["crawl"]+jitter
    pattern=phase*(2.25 if n//16%2 else 1.7)+np.sign(y[r])*drift
    rim=abs(pattern-np.rint(pattern))
    # Shadow advances from the back, the opening in the roof
    # shifts with the bank angle. Its two lips are the wing lamps.
    mid=wing*np.sin(age*1.4)+.09*mirror*clap
    reach=.13+(.54+.12*bass)*plane
    distance=abs(x[r]-mid)
    shadow=top & (distance<reach) & (z[r]<-.84+age*2.8) & (plane>.05)
    keep=(~shadow)*(1-plane*top*.84)
    add(rgb,r,uv,shelf*keep*(.58+.29*go+.15*k))
    add(rgb,r,c["glaze"],(rim<.093+.048*bass)*(z[r]>-.42)*(~a["lip"])*crowd*keep*(.34+.48*go))
    # Kick: the bottom row of plates jumps off the shelf in two halves.
    impact=abs(abs(u)-.81*min(1.,a["kick"]*1.74))
    add(rgb,r,hot,(impact<.22)*(~top)*(z[r]>0)*crowd*go*max(0.,1-a["kick"])*.91)
    hat=max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    add(rgb,r,c["china"],top*(rim>.42)*hat*keep)
    if plane>0:
        wingtip=abs(distance-reach)
        add(rgb,r,hot,(wingtip<.21)*top*crowd*plane*.98)
        add(rgb,r,c["china"],(wingtip<.077)*top*crowd*plane*.86)
        add(rgb,r,uv,(~top)*(rim>.32)*(z[r]>0)*plane*.81)
    # Stacks of plates shake sideways. On the first downbeat all the
    # stacks fall under gravity. Their pieces bounce from the floor.
    i=a["i"]
    sign=np.sign(x[i])
    front=z[i]>0
    side=sign==a["side"]
    floor=y[i]
    level=(.27+.68*go)*a["front"][i]
    spacing=(.48,.62,.41,.53)[act]
    wob=sign*(jitter+.16*clap*mirror)+.11*bass*np.sin(2*t+sign)
    if n//16%2:
        wob+=sign*.22*np.sin(t*1.51)
    height=floor+wob+.23*k+.12*np.sin(t*.74)
    if age<2:
        height+=.91*age**2
    gap=abs(height-spacing*np.rint(height/spacing))
    stack=np.clip((.056+.05*bass-gap)*50,0,1)
    add(rgb,i,uv,stack*level*(1-plane)*(front | a["outer"][i]))
    add(rgb,i,c["glaze"],(gap<.035)*a["outer"][i]*level*(1-plane)*front)
    # Clap flings plates from both ends of the top shelf, then the lower one.
    j=a["j"]
    crack=abs(abs(u)-.84+min(.84,1.31*a["snare"]))
    trim=a["brace"][j]
    add(rgb,j,uv,(z[j]>0)*(~trim)*(y[j]<0)*(.28+.54*bass))
    add(rgb,r,hot,(crack<.19)*(z[r]>.7)*(y[r]*mirror>0)*np.sqrt(clap)*go)
    if plane>0:
        add(rgb,j,hot,(y[j]>0)*(z[j]>0)*plane*(.63+.26*k))
        # Four tyres: black middle and two hard shoulders. Under load
        # each strut sinks independently until the next kick.
        lower=min(1.,age/2)
        down=(1.13+.14*np.sin(age*2.7)+.19*k)*lower*f.knob["struts"]
        axle=.67-down+sign*wing*.64+.19*(~front)
        if a["trip"]%4==3:
            axle+=.22*np.cos(age*2.4+sign)
        delta=abs(floor-axle)
        add(rgb,i,c["glaze"],(floor>axle+.21)*a["outer"][i]*plane*.68)
        add(rgb,i,hot,(abs(delta-.135)<.078)*plane*(.78+.20*front))
        add(rgb,i,uv,(delta<.058)*plane*.43)
        if age<2:
            add(rgb,i,c["china"],stack*plane*(front | a["outer"][i])*(floor<.95-.91*age**2)*.83)
        skid=abs(floor+.74-.41*abs(np.sin(3*age))*max(0.,1-age/5))
        add(rgb,i,uv,(skid<.16)*plane*.85)
    rgb*=s.light*(.20+.80*np.clip(s.togo/8,0,1))*(1-.13*ping)
    # A new squeal tips out one porcelain cup. Its starting shelf is
    # selected by pitch. An extra lime handle catches the light in flight.
    clang=a["note"]
    cup=.08+.61*a["pitch"]-1.26*clang**2
    if cup<-.72:
        cup=-.72+.30*abs(np.sin((clang-np.sqrt((.8+.61*a["pitch"])/1.26))*5))*min(1.,np.exp(1-clang))
    d=abs(floor-cup)
    strength=(.50+.79*ping)*s.hero_light*max(0.,min(1.,2.2-clang))
    rgb[i]*=(1-.8*(side*front*(d<.34)*min(1.,strength))[:,None])
    add(rgb,i,c["china"],(d<.146)*side*front*strength)
    add(rgb,i,hot,(d>=.146)*(d<.23)*side*front*strength)
    # Held high notes ring the corresponding cup on the beam above.
    d=abs(u-.57*a["side"]*(1-a["pitch"]))
    add(rgb,r,c["china"],(d<.145)*top*(z[r]>.8)*ping*s.hero_light*(~shadow))
    rgb*=min(1.,.19+3.5*f.energy)
