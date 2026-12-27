"""Fragmented You. A portrait dyed into loose threads. Two bone eyes with
indigo pupils in the lintel, madder lips in the sill, broken cheek outlines
falling down the posts. Each syllable draws a different thread into place.
One beat of eye contact before the drop. The warp springs apart and the
shuttle beats the fragments back together. On the second release, the face
splits at the centre and its halves weave in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Fragmented You (feat. Milton)", "artist": "Tokyo Prose", "bpm": 174.0, "seconds": 310}
SWATCHES = {"madder":"#ec1539","indigo":"#3027b9","bone":"#ffdf9d","dye":"#8e0929"}
KNOBS = {"fray":Knob(1,.05,1.65),"loom":Knob(1,.4,1.8)}
PADS = {"portrait":Pad("hold","bone"),"unpick":Pad("fire","madder")}


def setup(cube):
    g=Place(cube)
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # Keep each physical strip independent. Dye bleeds slightly along a
    # thread, but cannot jump the dark spaces between threads.
    parts=[]
    for mask,u in ((cube.posts,y),(cube.rails&(y>0),x),(cube.rails&(y<0),x)):
        i=np.flatnonzero(mask)
        along=np.where(mask & (abs(x)>.78) & cube.rails,z,u)[i]
        strand=g.lane[i].astype(np.float32)
        parts.append((i,along,np.minimum(5,(6*strand).astype(int)),strand,
                      np.sign(x[i]),np.where(z[i]>.78,1.,.048).astype(np.float32),
                      .023*np.sin(87*along+34*strand)+.022*g.grain[i]))
    knots=np.flatnonzero(cube.corners)
    return dict(score=Score(fade=False),hero=Hero("voice",330,710),parts=parts,
                knots=knots,diag=cube.diagonals[knots],near=z[knots]>0,
                left=x[knots]<0,high=y[knots]>0,
                offset=np.array([-.37,.12,.31,-.19,.43,-.25],np.float32),
                lock=np.zeros(6,np.float32),voice=np.zeros(6,np.float32),
                clock=0.,snap=9.,kick=9.,age=999.,pick=0,way=1,
                start=0,count=0,low=0.,tension=0.,shift=0.)


def ink(rgb,i,tone,a):
    j=np.flatnonzero(a>.008)
    if j.size:
        p=i[j]
        value=a[j].astype(np.float32,copy=False)
        for k in range(3):
            rgb[p,k]+=tone[k]*value


def band(u,width):
    return np.clip((width-abs(u))*31+.45,0,1)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(age=999.,snap=9.,kick=9.,start=0,count=0,low=0.,pick=0,
                 hero=Hero("voice",330,710),tension=0.,shift=0.)
        v["lock"][:]=v["voice"][:]=0
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b*f.knob["loom"]
    t=v["clock"]
    v["age"]+=b
    if s.drop or f.pad["unpick"].pressed:
        v.update(age=0.,start=e.beats,count=s.drops)
        if f.track and f.track.phrase:
            v["count"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        v["lock"][:]=0
    age,n=v["age"],e.beats-v["start"]
    second=v["count"]>=2
    rip=min(1.,max(0.,(11-age)/3))
    go=max(s.drive,rip)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["way"]*=-1
    if e.kick:
        v["shift"]+=(-1 if n//8%2 else 1)*.33
    k,r=v["kick"],v["snap"]
    v["lock"]*=np.exp(-b/(2.3 if go>.5 else 8))
    v["voice"]*=np.exp(-b/.57)
    if h.note:
        v["pick"]=(v["pick"]+(1 if h.pitch>.39 else -1))%6
        v["lock"][v["pick"]]=1.
        v["voice"][v["pick"]]=1.
    v["low"]+=(min(1.,e.rumble*1.4)-v["low"])*(1-np.exp(-b/.16))
    bass=v["low"]
    # With the loom taut, the last loose threads settle in the same beat.
    drawn=min(1.,max(0.,(9-s.togo)/8))
    face=s.togo<=1.04 or f.pad["portrait"].held
    aim=1. if face else max(drawn*.88,h.held*.49)
    v["tension"]+=(aim-v["tension"])*(1-np.exp(-b/(.13 if face else .75)))
    strain=0. if face else (1-v["tension"])*(1-rip)+rip
    phase=np.arange(6,dtype=np.float32)*2.29
    # Tension is released at different rates on the six skeins.
    flutter=np.sin(phase+t*(.56+.32*go)+v["shift"])
    delta=v["offset"]*(1+.33*flutter)+.12*flutter
    if age<12:
        delta=v["offset"]*np.cos(phase*.19+age*(1.32+.19*phase))*(1.83-.063*age)
    elif n//16%2:
        delta=delta[::-1]
    delta=delta*(1-.95*v["lock"])*strain*f.knob["fray"]
    delta=np.clip(delta,-.71,.71)
    gain=(.50+.35*go+.27*rip)*(1-.68*drawn) if not face else 1.
    accent=max(h.level,float(v["voice"].max()))
    for part,(i,u,group,lane,side,front,bleed) in enumerate(v["parts"]):
        move=delta[group]
        if second:
            move=move*side
        if s.scene%3==2 and part==0:
            move=move+side*strain*(.28-.58*bass)
        # Fold wandering ends back into the woven area.
        q=u+move+bleed*strain+.032*strain*np.sin(t*4+13*lane+u*9)
        q=np.where(abs(q)>.84,np.sign(q)*1.68-q,q)
        close=front>.8
        amt=front*gain
        lit=v["voice"][group]
        if part==0:
            # Temple, cheek, jaw. The cheek opens with the bass.
            cheek=band(q+.085,.060+.165*bass)
            chin=band(q+.57,.058+.035*go)
            temple=band(q-.53,.075)
            beat=band(u+.82-k*2.1,.14+.082*go)*go
            ink(rgb,i,c["indigo"],(chin+temple)*(1-.46*lit)*amt)
            ink(rgb,i,c["madder"],cheek*amt*(.58+.48*bass))
            ink(rgb,i,c["madder"],beat*amt*strain)
            # The singer catches a length of pale thread and draws it true.
            pick=band(q-.66+.99*h.pitch,.12+.16*accent)
            ink(rgb,i,c["bone"],pick*close*(.12+.78*lit+.31*h.level)*gain*strain)
            ink(rgb,i,c["bone"],temple*close*(1-strain)*.89)
        elif part==1:
            # Ivory on either side of a dark pupil. The snare plucks
            # the brows outward, leaving the eye still for the last beat.
            gaze=.11*strain*np.sin(.63*t)
            pupil=abs(q)-.39
            eye=band(pupil,.186)
            iris=band(pupil-gaze,.091)
            lid=band(abs(u)-.08-1.28*r,.135)*go*strain
            ink(rgb,i,c["indigo"],np.maximum(eye*iris*.35,band(pupil,.209)*(1-eye))*amt)
            ink(rgb,i,c["bone"],eye*(1-iris)*amt*(.73+.31*accent))
            ink(rgb,i,c["madder"],lid*amt)
        else:
            # A mouth made of two sliding prints. The voice opens a
            # dark countershape between the lips and draws out the ends.
            lips=band(q,.34+.20*accent)
            hole=band(q,.046+.22*h.level*strain)
            teeth=band(abs(q)-.30,.05+.09*lit)*(lane>.45)
            ink(rgb,i,c["madder"],lips*(1-hole)*amt*(.72+.42*accent))
            ink(rgb,i,c["bone"],teeth*amt*accent)
            ink(rgb,i,c["indigo"],band(abs(u)-.72+.54*e.thump,.119)*go*amt*strain)
        # At the tear, the bare weft shows through, transverse to the face.
        if rip and not face:
            thread=band(u-v["way"]*(1.7*(age%2)-.89-part*.39),.21)
            ink(rgb,i,c["bone"],thread*rip*(~close)*.59)
        # Carry one dyed thread round the sides. On the snare the shuttle
        # turns back. The return stroke runs below the outward stroke.
        if part and not face:
            shuttle=.52*np.sin(.78*t+lane*2+part*2.7)+.16*v["way"]*e.crack
            weave=band(u-shuttle,.116+.061*go)*(~close)
            ink(rgb,i,c["indigo"] if part==1 else c["madder"],weave*gain*(.44+.22*go))
    # Corner lacing is the actual woven knot. One diagonal is pulled
    # tight, then the other, alternating by snare and by eight-beat phrase.
    i=v["knots"]
    selected=(v["left"]^v["high"])==bool((v["way"]>0)^(n//8%2))
    on=(v["diag"]==selected)
    power=np.where(v["near"],1.,.035+.026*go+.19*rip)*gain
    ink(rgb,i,c["indigo"],on*power*(.47+.52*go))
    ink(rgb,i,c["dye"],~on*selected*power*(.14+.76*e.thump)*strain)
    ink(rgb,i,c["madder"],selected*v["diag"]*power*e.crack*strain)
    if rip:
        ink(rgb,i,c["bone"],~on*power*rip*.39*strain)
    rgb*=min(1.,.15+3.6*f.energy)
