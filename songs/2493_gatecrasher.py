"""A party blower interrupts the tune. Its magenta paper tongue unrolls in a
gap, buzzes on the end of the note and snaps back. The drums pump air into
striped mouthpieces. At the first drop all eight blowers collide in pairs.
The second time they fold over the next corner and nip one another's tails."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Unwanted Sound", "artist": "Spin Off", "bpm": 130.0, "seconds": 193}
SWATCHES = {"paper":"#ff0088","fold":"#af004f","lip":"#ffe15e","reed":"#ff6800"}
KNOBS = {"tongue": Knob(1.,.6,1.35), "buzz": Knob(1.,.0,2.)}
PADS = {"honk": Pad("fire","lip"), "hold open": Pad("hold","paper")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    # Unwrap the eight rails of the front and rear squares in one direction,
    # with a separate distance from each end for duelling blowers.
    straight=cube.posts | (cube.rails & (abs(z)>.75) & (abs(x)<.775))
    i=np.flatnonzero(straight)
    vertical=cube.posts[i]
    side=np.where(vertical,np.where(x[i]>0,1,3),np.where(y[i]>0,0,2))
    along=np.where(vertical,-y[i]*np.sign(x[i]),x[i]*np.sign(y[i]))
    q=side+4*(z[i]<0)
    other=(side+1)%4+4*(z[i]<0)
    line=np.where(vertical,abs(x[i]),abs(y[i]))>.88
    j=np.flatnonzero(cube.corners)
    root=np.where(y>0,np.where(x>0,1,0),np.where(x>0,2,3))
    k=np.flatnonzero(cube.rails & ~straight)
    return dict(hero=Hero("lead",305,1270),score=Score(),
                rail=i,along=(along+.77)/1.54,q=q,other=other,outer=line,
                j=j,coil=root[j]+4*(z[j]<0),cross=cube.diagonals[j],
                inlet=k,air=(z[k]+.77)/1.54,valve=root[k],
                ages=np.full(8,99.),way=np.ones(8),length=np.ones(8),power=np.zeros(8),
                t=0.,start=0,kick=9.,snap=9.,bass=0.,turn=0,count=0,wait=0.,
                mouth=0,last=9.,pitch=.5,blast=99.,flip=False)


def stamp(rgb,i,c,w):
    j=np.flatnonzero(w>.005)
    rgb[i[j]]+=c*w[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v["ages"].fill(99.)
        v.update(start=0,kick=9.,snap=9.,turn=0,last=9.,wait=0.,blast=99.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["ages"]+=b
    v["t"]+=b
    v["last"]+=b
    v["blast"]+=b
    if e.snap:
        v["flip"]=not v["flip"]
    v["snap"]=0. if e.snap else v["snap"]+b
    v["kick"]=0. if e.kick else v["kick"]+b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.125))
    bass,t=v["bass"],v["t"]
    if s.drop:
        v.update(start=e.beats,turn=v["turn"]+1,blast=0.,wait=0.,count=0)
    n=e.beats-v["start"]
    a=v["blast"]
    both=max(0.,min(1.,(10-a)/2))
    go=max(both,s.drive)
    second=v["turn"]%2==0 and v["turn"]>0
    scene=(n//32+int(second))%3
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else t%1
    gap=.19<phase<.89
    ids=np.arange(8)

    def blow(at,direction,length,power):
        v["ages"][at]=0.
        v["way"][at]=direction
        v["length"][at]=length
        v["power"][at]=power

    # One surprise in each gap. If the note lands on a kick it inflates
    # the cheek straight away and escapes on the far side of the kick.
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.22 and v["last"]>.35):
        v.update(wait=.58,last=0.,pitch=h.pitch)
    if e.snap and not h.on and v["last"]>1.1:
        v.update(wait=.48,pitch=.37)
    v["wait"]=max(0.,v["wait"]-b)
    manual=f.pad["honk"].pressed
    if manual or (gap and v["wait"] and not both):
        v["wait"]=0.
        v["count"]+=1
        m=(0,2,1,3)[(v["count"]+n//8)%4]
        if scene==1:
            m=(m+1)%4
        v["mouth"]=m
        sign=1 if (v["count"]//3+n//16)%2 else -1
        reach=.63+.37*v["pitch"]
        blow(m,sign,reach,1.)
        if go>.55 or manual:
            blow(m^2,sign if scene!=2 else -sign,.84,.77)
        if scene==2 and s.drive>.5:
            blow(m+4,-sign,1.,.51)

    # Pairs change partners each bar. The next drop goes round corners instead.
    if s.drop or (both and e.beat and a>.62) or f.pad["hold open"].pressed:
        pairing=1-2*((ids+n//2)%2)
        if second and a>1.5:
            pairing=np.where(ids<4,1,-1)*(1-2*(n//2%2))
        blow(slice(None),pairing,.57 if not second or a<1.5 else 1.17,np.where(ids<4,1.,.61))

    i,u=v["rail"],v["along"]
    q,r=v["q"],v["other"]
    # Tightly wound paper has alternate saffron and pink ridges.
    # Stretch the pitch of the ridges with the breath, curl the very tip back.
    age=v["ages"]
    dur=1.06 if both else 1.49-.39*go
    spring=np.clip(1.-((age-.42)/max(.32,dur-.42)).clip(0,1)**2,0,1)
    if f.pad["hold open"].held:
        age[:]=np.minimum(age,.38)
        spring[:]=1.
    size=np.minimum(1.,.14+age*2.95)*spring
    reach=size*v["length"]*f.knob["tongue"]
    power=v["power"]*(age<dur)
    bias=v["outer"]*2.-1.
    paper=np.zeros(len(i),np.float32)
    lip=np.zeros_like(paper)
    for start,dist,sign in ((q,u,1),(r,1-u,-1)):
        live=(v["way"][start]==sign)*power[start]
        curl=.045*np.sin(28*t+dist*9)*bias*f.knob["buzz"]
        to=reach[start]-dist+curl
        pleats=np.cos(to*33+2*bias)>-.22
        strip=(to>0)*np.where(pleats,1.,.12)*(1-.28*dist)
        np.maximum(paper,live*strip,out=paper)
        np.maximum(lip,live*(np.abs(to-.055)<.081),out=lip)
        if second and both:
            prev=(start-sign)%4+4*(start//4)
            extra=reach[prev]-1.-dist
            hook=(v["way"][prev]==sign)*power[prev]
            np.maximum(lip,(abs(extra)<.105)*hook,out=lip)
    # The kick squeezes a bellows on the floor. The clap fans the opposite
    # folds on the ceiling, leaving the vertical runs clear for the punchline.
    kick,snap=v["kick"],v["snap"]
    squeeze=np.abs(u-.5)
    pump=np.abs(squeeze-.46*min(1.,kick*2.25))<.14
    stamp(rgb,i,c["reed"],(q==2)*pump*go*max(0.,1.2-kick))
    clap=np.abs((u if v["flip"] else 1-u)-1.35*snap)
    stamp(rgb,i,c["lip"],(q==0)*(clap<.21)*go*max(0.,1.-snap))
    # Air is visible in the four tubes leading from the back corners.
    k,z=v["inlet"],v["air"]
    pair=(v["valve"]%2==n//8%2)
    throat=(z>.91-.46*bass-.15*pair)
    stripe=(z*4-.35*e.thump-.25*pair)%1<.49
    stamp(rgb,k,c["fold"],stripe*throat*(.3+.74*go))
    stamp(rgb,k,c["reed"],(np.abs(z-kick*1.65)<.17)*go*pair)
    # Corner curls spring open into diagonals. A sharp intake of breath
    # before the drop winds them all in the same direction.
    j,m=v["j"],v["coil"]
    front=m<4
    turn=(m+n//2)%2
    coil=np.where(v["cross"],turn==0,turn==1)
    full=np.where(front,.41+.36*bass,.02+.06*go+.15*both)
    air=(.44+.43*e.air)*max(0.,1-abs(phase-.5)*5)
    stamp(rgb,j,c["fold"],coil*full*(.65+.35*go)*(1-.72*size[m]))
    stamp(rgb,j,c["reed"],v["cross"]*(m%4==v["mouth"])*(.34+.63*h.shine))
    stamp(rgb,j,c["lip"],(~coil)*front*air*go*(m%2==int(v["flip"])))
    if both:
        stamp(rgb,j,c["paper"],(~coil)*both*(.42+.49*front))
    rgb*=s.light*(.22+.78*max(0.,min(1.,s.togo/8)))
    alive=s.hero_light*(.48+.52*max(0.,min(1.,s.togo/6)))
    stamp(rgb,i,c["paper"],paper*(1-.88*lip)*alive)
    stamp(rgb,i,c["lip"],lip*alive)
    stamp(rgb,j,c["paper"],v["cross"]*size[m]*power[m]*alive)
    rgb*=min(1.,.15+f.energy*3.)
