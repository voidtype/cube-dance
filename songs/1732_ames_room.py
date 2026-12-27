"""An impossible room. A cobalt figure takes tiny steps along the sill
and becomes a giant as she reaches the opposite jamb. The synth picks
out her head, the kick her feet, the snare the crooked lintel. At the
drop the sulphur perspective lines break loose and the room turns side
on. On the second drop the ceiling becomes the floor. The last room
has two occupants of opposite sizes walking through one another."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Distorted Reality", "artist": "F.O.O.L Music", "bpm": 170.0, "seconds": 273}
SWATCHES = {"dress":"#1034ff", "face":"#79caff", "line":"#dcff04", "plaster":"#898c9a"}
KNOBS = {"height": Knob(1,.5,1.42), "skew": Knob(1,0,1.45)}
PADS = {"giant": Pad("hold","dress"), "invert": Pad("toggle","line")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    depth=cube.rails & (abs(x)>abs(z))
    # Unfold the front and rear U's at the bottom corners. The left
    # post is negative and the right positive, in half-edge units.
    walk=[]
    for flip in (1,-1):
        p=np.where(cube.posts,np.sign(x)*(2+flip*y),x)
        p=np.where(cube.corners,np.sign(x),p)
        mask=(cube.posts | ((y*flip<0)&~depth))
        i=np.flatnonzero(mask & (z>.78))
        walk.append((i,p[i],np.where(abs(z[i])>.92,1.,.72)))
    return dict(score=Score(),h=Hero("lead",365,960),x=x,y=y,z=z,walk=walk,
                beam=np.flatnonzero(cube.rails&~depth),jamb=np.flatnonzero(cube.posts),
                side=np.flatnonzero(depth),trim=np.flatnonzero(cube.corners),
                time=0.,step=0.,pace=0.,pitch=.5,low=0.,note=9.,
                kick=9.,slap=9.,hand=1,turn=0,base=0,wall=0.,tilt=0.,age=999.)


def mark(rgb,idx,hue,a):
    j=np.flatnonzero(a>.01)
    rgb[idx[j]]+=a[j,None]*hue


def walker(rgb,c,view,at,size,hit,step,bob,power):
    # The soles are on different truss strips. As the body reaches
    # a corner the feet keep walking and the head climbs the jamb.
    i,u,lane=view
    at=min(at,2.81-(.68+bob+.07*hit)*size)
    along=at-u
    # Leave a dark margin around the silhouette, including the space
    # between the shoulders and the head when the note jumps.
    margin=(along>-(.80+bob)*size)&(along<.86*size)
    rgb[i[margin]]*=.065
    hem=(along>-.41*size)&(along<.19*size)
    waist=(along>.24*size)&(along<.49*size)
    head=abs(along+(.64+bob)*size)<(.095+.071*hit)*size
    shoes=abs(along-(.57+step*(lane-.84))*size)<.086*size
    mark(rgb,i,c["dress"],(hem | waist)*lane*power)
    mark(rgb,i,c["face"],shoes*power*(.57+.42*abs(step)))
    mark(rgb,i,c["face"],head*power*(.62+.68*hit))


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",365,960),step=0.,pace=0.,pitch=.5,low=0.,
                 note=9.,kick=9.,slap=9.,turn=0,base=0,wall=0.,tilt=0.,age=999.,time=0.)
    h=v["h"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    v["age"]+=b
    if s.drop:
        v.update(base=e.beats,turn=s.drops,age=0.,step=0.,pace=0.)
        if f.track and f.track.phrase:
            ph=f.track.phrases
            v["turn"]=max(1,sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                                for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.15))
    v["note"]+=b
    if h.note or (h.on and v["note"]>.26 and abs(h.pitch-v["pitch"])>.15):
        v.update(pitch=h.pitch,note=0.)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["slap"]=0. if e.snap or s.drop else v["slap"]+b
    if e.snap:
        v["hand"]*=-1
    age,t=v["age"],v["time"]
    count=e.beats-v["base"]
    full=min(1.,max(0.,(12-age)/3))
    drive=max(s.drive,full)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.19))
    low=v["low"]
    k,a=v["kick"],v["slap"]
    lean=v["hand"]*np.exp(-a/.48)
    beat=np.exp(-k/.34)
    hit=max(h.level,np.exp(-v["note"]/.36))
    invert=(v["turn"]==2) ^ f.pad["invert"].active
    flip=-1 if invert else 1
    twins=v["turn"]>=3
    # One view from the peephole, then the right wall swings away and
    # stays open. Later the entire trapezoid reverses every eight bars.
    reveal=min(1.,age*1.45) if v["turn"] else 0.
    v["wall"]+=((reveal if s.calm<5 else 0.)-v["wall"])*(1-np.exp(-b/.27))
    sign=1 if (count//32+v["turn"])%2 else -1
    v["tilt"]+=(sign-v["tilt"])*(1-np.exp(-b/.65))
    slant=v["tilt"]*(.11+.47*v["wall"]+.15*low)*f.knob["skew"]
    x,y,z=v["x"],v["y"],v["z"]
    # Skirting and cornice on each post, parallel only from one spot.
    # The nearer strip of each line comes unstuck on the bass.
    i=v["jamb"]
    outer=abs(z[i])>.92
    eye=x[i]*slant+z[i]*.17
    u=y[i]*flip
    floor=-.54+.57*eye+.27*beat+.19*low*outer
    ceiling=.54-.49*eye+.3*lean*x[i]-.17*low*outer
    back=np.where(z[i]>0,1.,.32+.34*v["wall"])
    foot=abs(u-floor)
    lid=abs(u-ceiling)
    weight=(.42+.3*drive+.21*full)*back
    mark(rgb,i,c["line"],(foot<.089+.08*low+.05*full)*weight)
    mark(rgb,i,c["plaster"],(lid<.09+.14*abs(lean))*weight)
    mark(rgb,i,c["line"],(abs(lid-.21)<.027)*drive*back)
    # Four perspective rulers. Equal boards get foreshortened by
    # different amounts along the left and right sides of the room.
    i=v["side"]
    dist=.5*(1-z[i])
    rake=np.clip(.65*x[i]*slant,-.8,.8)
    perspective=dist*(1+rake)/(1+dist*rake)
    plank=perspective*(4 if count//16%2 else 3)+.24*low
    nail=abs(plank-np.rint(plank))
    selected=((y[i]*flip>0)==(x[i]*v["hand"]>0))
    strength=(.14+.52*drive+.27*full)*np.where(selected,1.,.19+.56*v["wall"])
    mark(rgb,i,c["plaster"],(nail<.091)*strength)
    mark(rgb,i,c["line"],(nail<.053)*e.air*drive)
    if age<5:
        cut=abs(perspective-min(.88,.12+age*.29))
        mark(rgb,i,c["line"],(cut<.15)*min(1.,5-age))
    # Floorboards buckle outwards under each heel. On the backbeat
    # the low end of the lintel slides right through the opposite end.
    i=v["beam"]
    ground=y[i]*flip<0
    u=x[i]+.28*slant*z[i]
    reach=abs(u)-.1-.7*min(1.,k*1.39)
    slash=u*v["hand"]+.8-1.6*min(1.,a*1.26)
    near=np.where(z[i]>0,1.,.5*v["wall"])
    mark(rgb,i,c["line"],ground*(abs(reach)<.23+.14*low)*max(0.,1-k)*drive*near)
    mark(rgb,i,c["plaster"],(~ground)*(abs(slash)<.37)*max(0.,1-a)*drive*near)
    # The two halves of the door frame no longer line up.
    lintel=abs(u-1.03*slant)
    mark(rgb,i,c["line"],(~ground)*(lintel<.23+.24*low+.19*full)*near*(.45+.36*drive+.23*full))
    mark(rgb,i,c["dress"],(~ground)*(abs(lintel-.49)<.094)*near*hit)
    i=v["trim"]
    high=(x[i]*y[i]*flip*v["tilt"]>0)
    show=(z[i]>0)&(f.cube.diagonals[i]==high)
    mark(rgb,i,c["line"],show*(.18+.38*low+.32*full+.18*abs(lean))*drive)
    rgb*=s.light*(.18+.82*min(1.,s.togo/8))*(1-.22*hit)
    # Pitch lengthens the stride. A kick plants the foot, then the
    # dress catches up. The first giant holds the corner for one beat.
    if e.kick and age>1:
        v["step"]+=.25
    v["step"]+=b*(.28+.39*drive+.17*v["pitch"]) if age>1 else 0.
    v["pace"]+=(v["step"]-v["pace"])*(1-np.exp(-b/.19))
    stride=np.cos(v["pace"]*np.pi/6)
    if not v["turn"]:
        stride=-stride
    at=1.23*stride+.48*stride**3
    huge=f.pad["giant"].held
    size=min(1.64,(.36+1.06*((stride+1)/2)**2+.22*full+.14*hit)*f.knob["height"])
    if huge:
        size=1.58
    bob=.065*np.sin(v["pace"]*6.28)+.14*hit
    step=np.sin(t*np.pi)+beat*.5
    power=s.hero_light*(.89+.25*hit)
    walker(rgb,c,v["walk"][int(invert)],at,size,hit,step,bob,power)
    if twins and drive>.4:
        walker(rgb,c,v["walk"][int(not invert)],-at,1.88-size*.85,hit,-step,-bob*.5,power*.82)
    rgb*=min(1.,f.energy*3.5)
