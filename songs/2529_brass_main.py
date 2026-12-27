"""Digging up the funk. A road drill rattles across the front apron. Kick fractures
the road, bass forces a brass seam through and each horn stab flicks a slab
up the kerb, over the crew's heads and down the other side. The first break
blows two trumpets up through the street. The next turns them mouth to mouth
overhead and the last one plays the front and back in opposition."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Diggin' On James Brown", "artist": "Tower Of Power", "bpm": 122.89, "seconds": 278}
SWATCHES = {"drill":"#ff4100", "brass":"#ffb400", "lip":"#fff4aa",
            "street":"#657795", "stone":"#c0d4ee"}
KNOBS = {"pressure": Knob(1,.55,1.35), "throw": Knob(1,.5,1.65)}
PADS = {"shovel": Pad("fire","stone"), "blow": Pad("hold","brass")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    # Each bell follows half a doorway from the road to the middle of the roof.
    r = np.maximum(np.abs(x), np.abs(y))
    u,v = x/r.clip(.01), y/r.clip(.01)
    arc = np.where(np.abs(u)>np.abs(v), 1+.5*v, np.where(v<0,.5*np.abs(u),2-.5*np.abs(u)))
    face = np.flatnonzero(np.abs(z)>.74)
    side = np.flatnonzero(np.abs(z)<=.74)
    front = np.flatnonzero(z>.74)
    road = np.flatnonzero((y<-.75) & (z>.74))
    return dict(hero=Hero("stab",310,1060),score=Score(), face=face, side=side, road=road,
                front=front, x=x, y=y, z=z, arc=arc, path=np.where(x>0,arc,4-arc)[front],
                near=(z[face]>0), right=(x[face]>0), shell=(np.abs(z[face])>.91),
                sign=1, tap=9., snap=9., shots=[], clock=0., note=9., drill=0., goal=0.,
                low=0., start=0, chips=0, bell=0., verse=0)


def paint(rgb, ix, tone, power):
    j = np.flatnonzero(power>.012)
    rgb[ix[j]] += power[j,None]*tone


def render(f,rgb):
    st,c=f.state,f.colour
    h=st["hero"]
    s=st["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(shots=[], tap=9., snap=9., note=9., low=0., start=0, bell=0., chips=0, verse=0)
    if s.drop:
        st.update(start=e.beats,shots=[],chips=0,verse=s.drops)
        if f.track and f.track.phrase:
            st["verse"]=max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                       for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15))
    n=e.beats-st["start"]
    act, answer, flip = s.scene%4, n//8%2, n//16%2
    st["clock"]+=b
    st["tap"]=0. if e.kick or s.drop else st["tap"]+b
    st["snap"]=0. if e.snap else st["snap"]+b
    st["low"]+=(e.rumble-st["low"])*(1-np.exp(-b/.14))
    if e.kick:
        st["goal"]=(-.55,-.19,.19,.55)[((n+2*answer) if act%2 else (3*n+flip))%4]
    st["drill"]+=(st["goal"]-st["drill"])*(1-np.exp(-b/.11))
    st["note"]+=b
    if h.note or f.pad["shovel"].pressed or s.drop:
        st["note"]=0.
        st["sign"]*=-1
        st["chips"]+=1
        st["shots"]=st["shots"][-1:]+[[0.,st["sign"],.76+.34*h.pitch]]
    opening=max(0.,min(1.,(10-s.since)/2))
    chorus=max(opening,float(f.pad["blow"].held),s.storm if s.drops and s.storm>.58 else 0.)
    st["bell"]+=(chorus-st["bell"])*(1-np.exp(-b/.55))
    blast=max(st["bell"],opening)
    force=max(s.drive,opening)
    low=st["low"]
    kick,snap=st["tap"],st["snap"]
    push=np.exp(-kick/.39)
    note=max(np.exp(-st["note"]/.36),.55*h.level)
    wind=min(1.,s.togo/9)
    # Depth rails carry split paving. The kick dislodges a staggered pair,
    # the backbeat catches the pieces at the top, on alternate shoulders.
    i=st["side"]
    z,top,right=st["z"][i],st["y"][i]>0,st["x"][i]>0
    d=.5-.65*z
    offset=np.where(right==bool(answer),0.,.17)
    joint=(d*4+offset+low*.35)%1
    paint(rgb,i,c["street"],(~top)*(joint<.62)*(.36+.38*force)*(z>0)*(joint<.42))
    wave=np.where(top,snap*1.45,kick*1.26)
    dist=np.abs(d+offset-wave)
    paint(rgb,i,c["stone"],(dist<.115)*(.4+.44*force)*(1-.5*dist))
    paint(rgb,i,c["drill"],top*(joint<.17)*(.17+.52*e.air)*force)
    # Paving progressively uncovers the pipe. Each new section of pipe has
    # a dark valve collar and a flared, pale brass mouth.
    i=st["face"]
    a,near,right=st["arc"][i],st["near"],st["right"]
    shift=right==bool((n//2+answer)%2)
    outer=st["shell"]
    level=np.where(near,1.,.46*blast*(shift | outer)*(a>.62))
    early = not s.drops and s.opened<16
    head=(.09 if early else .29)+.17*min(1.,s.opened/64)+.06*min(3,s.drops)
    reach=head+(.32*low+.36*push)*np.where(shift,1.,.42)*f.knob["pressure"]
    reach+=.16*note*(1 if act==1 else shift)
    if st["verse"]%3==2:
        a=2-a
    elif s.drops and st["verse"]%3==0:
        a=np.where(near,a,2-a)
    full=1.01+.40*low+.20*note+.19*push-.42*(~shift)*(1-opening)
    if s.since<1:
        full=.58+1.27*(1-(1-s.since)**3)
    length=reach+(full-reach)*blast
    left=length-a
    pipe=(left>.15)&(a>.07)&(outer | (left<.29) | ((blast>.75)&shift))
    joint=(a*4+.4*flip)%1
    paint(rgb,i,c["brass"],pipe*(joint>.41)*level*(.4+.29*low+.29*blast))
    paint(rgb,i,c["drill"],pipe*(joint<.08)*level*(.33+.58*push))
    paint(rgb,i,c["brass"],(np.abs(left)<.108)*level*(.58+.48*force))
    paint(rgb,i,c["lip"],(np.abs(left)<.045)*level*(.4+.58*note))
    # A clap unseats the coping stones, from one high corner to the other.
    curb=np.abs(st["arc"][i]-1.55-.26*(2*shift.astype(float)-1)*np.sin(st["clock"]*1.6))
    block=(curb<.14+.17*e.crack)&(curb>.036)&shift&outer&(not early)
    paint(rgb,i,c["street"],block*level*(.36+.42*force)*(left<-.16))
    paint(rgb,i,c["stone"],(np.abs(curb-.69*snap)<.102)*level*max(0.,1-snap)*.9)
    # Orange tool with two black handle cuts and a short silver bit.
    i=st["road"]
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else st["clock"]
    x=st["x"][i]-st["drill"]-.049*np.sin(8*np.pi*phase)*(.25+e.air)
    case=(np.abs(x)<.29)&(np.abs(np.abs(x)-.16)>.029)
    rgb[i[case]]=c["drill"]*(.72+.4*push)
    paint(rgb,i,c["lip"],(np.abs(x)<.053)*(.52+.53*push))
    if early:
        rgb[st["y"]>0]*=.18
    rgb*=s.light*(.21+.79*wind)*(1-.14*note)*(1+.31*opening)
    rgb[st["z"]<-.74]*=.84
    # Shovel follows the contour of the front, slowing over the lintel.
    i=st["front"]
    for j,shot in enumerate(st["shots"]):
        shot[0]+=b*f.knob["throw"]*shot[2]
        age,way,_=shot
        if age>2.1:
            continue
        centre=.37+1.55*age+.22*np.sin(np.pi*age)
        gap=centre-(st["path"] if way==1 else 4-st["path"])
        strength=min(1.,(2.1-age)*2)*(.57+.43*(j==len(st["shots"])-1))*s.hero_light
        paint(rgb,i,c["street"],(gap>.1)*(gap<.31)*strength)
        paint(rgb,i,c["lip"],(np.abs(gap)<.101)*strength)
    rgb*=min(1.,.24+3*f.energy)
