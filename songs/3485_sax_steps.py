"""Two hot pink go-go boots tap out the sax hook. The note chooses the height
of the knee, a snap flicks the buckle, and the bass rolls each toe up off the floor.
The boots kick right up onto the ceiling on the first drop. At the second, a new
pair steps into the footprints below and the two dance against each other."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Mr Saxobeat (Radio Edit)","artist":"Alexandra Stan","bpm":127.0,"seconds":192}
SWATCHES = {"boot":"#ff006d","heel":"#a00055","glint":"#ffbada","ice":"#2deaff","blue":"#1450ef"}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    i=np.flatnonzero(cube.posts)
    j=np.flatnonzero(cube.rails)
    m=np.flatnonzero(cube.corners)
    return dict(score=Score(),sax=Hero("lead",335,910),i=i,j=j,m=m,
                height=y[i],left=(x[i]<0).astype(int),face=z[i]>0,shine=cube.normals[i,2]>.18,
                side=(x<0).astype(int),top=y>0,front=z>.74,back=z<-.74,
                toe=1-np.where(z[j]>.74,abs(x[j]),z[j]),lace=cube.diagonals,
                t=0.,beat=0,rounds=0,foot=0,steps=0,age=np.full(2,9.),note=9.,knee=np.zeros(2),
                hit=9.,snap=9.,low=0.,pitch=.5,heel=0,hand=0)


def add(rgb,i,c,amount):
    j=np.flatnonzero(amount>.01)
    k=i[j]
    w=amount[j]
    for m in range(3):
        rgb[k,m]+=w*c[m]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(sax=Hero("lead",335,910),t=0.,beat=0,rounds=0,foot=0,steps=0,note=9.,hit=9.,snap=9.,
                 low=0.,pitch=.5,heel=0,hand=0)
        a["age"][:]=9.
        a["knee"][:]=0.
    h=a["sax"]
    s=a["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    if s.drop:
        a.update(beat=e.beats,t=0.,steps=0,rounds=s.drops)
        # A cue into the final chorus should get its answering pair too.
        track=f.track
        if track and track.phrase and getattr(track,"phrases",None):
            a["rounds"]=max(s.drops,sum(p.kind=="chorus" and (not j or track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(track.phrases) if p.time<=(track.elapsed or 0)+s.span*.3))
    n=e.beats-a["beat"]
    a["t"]+=dt
    t=a["t"]
    act=(s.scene+s.drops)%4
    leap=max(0.,min(1.,(11-s.since)/3))
    go=max(leap,s.drive)
    a["low"]+=(min(1.,max(e.rumble,f.audio.bass))-a["low"])*(1-np.exp(-dt/.11))
    bass=a["low"]
    if e.kick or s.drop:
        a.update(hit=0.,heel=1-a["heel"])
    else:
        a["hit"]+=dt
    if e.snap:
        a.update(snap=0.,hand=1-a["hand"])
    else:
        a["snap"]+=dt
    k,b=a["hit"],a["snap"]
    a["age"]+=dt
    a["note"]+=dt
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.115 and a["note"]>.23):
        # The answering phrase starts with the other foot. A repeated note taps in place.
        if abs(h.pitch-a["pitch"])>.065 or a["steps"]%2:
            a["foot"]=1-a["foot"]
        if a["note"]>1.5:
            a["foot"]=n//8%2
        a.update(note=0.,pitch=h.pitch,steps=a["steps"]+1)
        a["age"][a["foot"]]=0.
        a["knee"][a["foot"]]=.34+.57*h.pitch
    hit=np.exp(-a["age"]/.51)
    lift=a["knee"]*np.sin(np.pi*np.minimum(1.,a["age"]/.88))**.75
    if act==3:
        lift=lift[::-1]
    # The actual leap is one uninterrupted movement between the two rails.
    upside=bool(s.drops and (s.since<12 or (n//16%2 and s.drive>.48)))
    twin=bool(a["rounds"]>=2 and (leap or (n//8%2 and go>.48)))
    i,y,side=a["i"],a["height"],a["left"]
    depth=np.where(a["face"],1.,.45*go*(side==a["heel"])*leap)
    flip=min(1.,s.since/.93)
    for other in range(1+int(twin)):
        inverted=upside!=bool(other)
        who=1-side if other else side
        v=-y if inverted else y
        foot=-.82+lift[who]*(.54 if twin else 1.)+.17*e.thump*(who==a["heel"])
        if inverted and flip<1:
            foot=foot+1.26*(1-flip)**2
        calf=v-foot
        length=(.42 if twin else .62)+.21*bass+.14*leap
        leather=(calf>0)&(calf<length)
        buckle=abs(calf-length+.15)<.076+.046*hit[who]
        gloss=(calf>.13)&(calf<length-.36)&a["shine"]
        hue=c["boot"] if not other else c["blue"]
        add(rgb,i,hue,leather*depth*(.62+.3*hit[who]+.16*leap))
        add(rgb,i,c["glint"],gloss*depth*(.16+.44*hit[who]))
        rgb[i[buckle]]*=.14
        add(rgb,i,c["ice"],buckle*depth*(.44+.52*hit[who]))
        # A quick silver zip runs through one entire boot on every clap.
        zipline=np.abs(calf-1.84*b)
        add(rgb,i,c["glint"],(zipline<.17)*(side==a["hand"])*depth*go*max(0.,1-b))

    # The toe curls inwards with the bass. A heel stamp sends a skid mark
    # along the rail. The front of the other shoe answers on the offbeat.
    j,r=a["j"],a["toe"]
    which=a["side"][j]
    active=(a["top"][j]==upside)
    sole=active|twin
    weight=np.where(a["front"][j],1.,go*.58*(~a["back"][j])*((which==a["heel"])| (leap>.1)))
    length=.19+.39*bass+.24*hit[which]-.22*lift[which]
    toe=(r<length)&sole
    add(rgb,j,c["boot"],toe*active*weight*.82)
    add(rgb,j,c["blue"],toe*(~active)*weight*.82)
    add(rgb,j,c["ice"],(abs(r-length)<.08)*sole*weight*(.47+.36*hit[which]))
    skid=abs(r-.12-1.88*k)<.23
    add(rgb,j,c["glint"],skid*go*weight*(which==a["heel"])*.74)
    spots=abs(np.sin(r*11.5-2*t))<.48
    add(rgb,j,c["heel"],spots*(~active)*weight*(.53+.35*go))
    add(rgb,j,c["ice"],(abs(r-.95+1.5*b)<.17)*(~active)*weight*go*.8)

    # Black heels with hot edges and an X of polished metal on the striking foot.
    m=a["m"]
    active=(a["top"][m]==upside)
    base=a["front"][m] & (active|twin)
    struck=a["side"][m]==a["heel"]
    add(rgb,m,c["boot"],base*(~a["lace"][m])*(.62+.29*e.thump))
    add(rgb,m,c["ice"],base*a["lace"][m]*(.23+.62*struck))
    if leap:
        # The first high kick leaves a line of blue studs from floor to ceiling.
        studs=abs(np.sin(y*11+3*t))<.41
        add(rgb,i,c["blue"],studs*leap*a["face"]*.87)
        add(rgb,m,c["blue"],(~active)*a["front"][m]*leap*.72)
    rgb*=s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    np.minimum(rgb,.87,out=rgb)
    rgb*=min(1.,.17+3*f.energy)
