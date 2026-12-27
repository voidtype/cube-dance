"""Undertaker. A black hat, a tailor's tape and one very uncooperative customer.
Each growl jerks out another chalked length. His plum suit keeps bucking on the
snare, his boots spoiling the measurements. Six boards nail themselves together
on the drop. A pause, then two heels kick through the bottom and the box dances.
It goes in feet first the second time and comes apart from both ends the third."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Undertaker - Original","artist":"The Upbeats","bpm":174.0,"seconds":394}
SWATCHES = {"suit":"#bd11d2","velvet":"#6e088d","pine":"#ffa96b","tape":"#f6b009",
            "chalk":"#fff3dc","boot":"#f567e2"}
KNOBS = {"inseam":Knob(1,.48,1.45),"strut":Knob(1,.1,1.55)}
PADS = {"hammer":Pad("fire","chalk"),"escape":Pad("hold","suit")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    p=np.stack((x,y,z))
    # A plank occupies two opposite strips of its frame. Each pair has a
    # different grain, so adjoining boards leave a thin black seam.
    faces=[]
    for axis,sign in ((1,1),(1,-1),(0,-1),(0,1),(2,-1),(2,1)):
        a,b=p[(axis+1)%3],p[(axis+2)%3]
        along=np.where(abs(a)<abs(b),a,b)
        edge=np.maximum(abs(a),abs(b))
        board=(p[axis]*sign>.79)&(edge>.79)&(p[axis]*sign>edge-.032)
        faces.append((board,along))
    order=((3,1),(5,7),(3,7),(1,5),(7,5),(1,3),(7,3),(5,1))
    tapes=[]
    for start,end in order:
        i,u=cube.route(start,end)
        marks=(abs(u*9-np.rint(u*9))<.172)&((np.rint(u*9)%3==0)|(z[i]>.94))
        tapes.append((i,u,marks,(u*9%1>.21)&(u*9%1<.42)))
    return dict(hero=Hero("bass",72,252), score=Score(), x=x,y=y,z=z,faces=faces,
                front=z>.74, feet=(z>.74)&(y<-.78), side=abs(z)<.74, poles=abs(x)>.76,
                rear=z<-.74, diag=cube.diagonals, corner=cube.corners, grain=cube.rng.random(cube.n),
                tapes=tapes, tick=0.,leg=1,hips=0., kick=9., lid=9., nails=9.,
                step=0, start=0, lap=0, lengths=[], low=0., heel=1)


def cut(u,w):
    return np.clip(.5+(w-abs(u))*23,0,1)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",72,252),tick=0.,leg=1,hips=0.,kick=9.,lid=9.,nails=9.,
                 start=0,lap=0,step=0,lengths=[],low=0.,heel=1)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(lap=s.drops,start=e.beats,lengths=[],step=0,leg=1)
        if f.track and f.track.phrase:
            v["lap"]=max(s.drops,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                                     for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
    lap,n=v["lap"],e.beats-v["start"]
    act=(s.scene+lap)%4
    boxed=s.since<10
    dance=bool(lap and s.calm<6 and s.togo>20)
    go=max(s.drive,float(boxed))
    v["tick"]+=b
    t=v["tick"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["lid"]=0. if e.snap else v["lid"]+b
    v["nails"]=0. if f.pad["hammer"].pressed or s.drop else v["nails"]+b
    if e.kick:
        v["leg"]*=-1
    if e.snap:
        v["heel"]*=-1
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.13))
    low,k,slap=v["low"],v["kick"],v["lid"]
    v["hips"]+=(v["leg"]-v["hips"])*(1-np.exp(-b/.29))
    x,y,z=v["x"],v["y"],v["z"]
    front,side,poles=v["front"],v["side"],v["poles"]
    def add(key,amount):
        amount=amount.astype(np.float32,copy=False)
        i=np.flatnonzero(amount>.005)
        if i.size:
            power=amount[i]
            for j in range(3):
                rgb[i,j]+=power*c[key][j]

    # Empty hat edged in chalk. A single shoulder rises behind the client.
    if not dance:
        hat=v["rear"]*(x*v["heel"]>0)*(z<-.94)
        brim=hat*(y>.78)*(abs(x)>.34)
        add("pine",brim*(~v["diag"])*.29)
        add("chalk",hat*poles*cut(y-.48-.12*np.sin(t*.41),.063)*.6)
        add("velvet",hat*poles*(y<.32)*(y>-.64)*(.32+.48*low))
    # A sliding plum waistcoat with a gap for the belt. One leg kicks up,
    # the other bends. After the box closes the dancers exchange coats.
    swing=v["hips"]*f.knob["strut"]
    lift=min(1.,slap*3)*max(0.,1-slap*.96)
    hips=-.22+.19*swing*np.sign(x)+(.21+.18*go)*lift+.1*np.sin(t*1.7)
    if dance and act in (0,2):
        hips+=.27*np.sin(t*1.54+x*2.1)
    waist=y-hips
    coat=front*poles*cut(waist,.22+.23*low+.063*go)
    heavy=x*v["heel"]>0
    add("suit",coat*(abs(waist)>.079)*np.where(heavy,.96,.54)*(.51+.49*go))
    add("boot",coat*cut(waist-.16,.054)*(.39+.56*e.crack))
    # Snare slings the lid sideways. A second half snaps shut in reply.
    top=(y>.76)&front
    hinge=x*v["heel"] if n//8%2==0 else 2*abs(x)-1
    if slap<1.45:
        lid=cut(hinge+1.02-2.22*min(1.,slap*1.31),.52)
        add("pine",top*lid*(.46+.54*go)*min(1.,(1.45-slap)*2))
        add("boot",side*(y>0)*cut(z-.86+slap*1.46,.29)*go)
    # Crossbars of the bier slide fore and aft in a bass-driven shuffle.
    skip=np.sign(y)*(.34+.34*low)*swing
    add("velvet",side*(x*v["leg"]>0)*cut(z-skip,.19+.21*low)*(.41+.54*go))
    if dance and not boxed:
        rank=(np.sign(x)*np.sign(y) if act%2 else np.sign(y))
        shoe=rank*v["leg"]>0
        add("pine",v["corner"]*front*shoe*~v["diag"]*(.48+.5*e.thump))
        add("suit",side*shoe*cut(z+skip,.2)*go)
        board,u=v["faces"][(n//4+act)%6]
        add("pine",board*(abs(u+.34*swing)<.66)*.55*go)

    # Hammer the six faces on in three different orders. A black beat
    # breaks the sequence before the first heel comes through the lid.
    a=s.since
    if boxed:
        order=((5,0,2,3,4,1),(1,3,2,4,0,5),(2,3,0,1,5,4))[(lap-1)%3]
        for j,index in enumerate(order):
            board,u=v["faces"][index]
            age=a-.48*j
            if age<0:
                continue
            face=board*(abs(u)<.66+.32*min(1.,age*5))
            if a>4:
                offset=.39*np.sin((a-4)*2.22+j*(np.pi if lap==2 else 1.25))
                face=board*cut(u-offset,.42 if lap<3 else .29)*min(1.,10-a)
            add("pine",face*(.59+.54*np.exp(-age*1.55)))
        add("suit",front*v["diag"]*.9)
        add("pine",front*(abs(x)>.81)*(abs(y)<.76)*(z>.94)*(a<3.5)*.69)
        if a<3.65:
            v["nails"]=a%.48
        rgb*=.09+.91*min(1.,abs(a-3.75)*2.4)
    if v["nails"]<1.25:
        q=v["nails"]
        add("chalk",v["corner"]*(v["grain"]>.24+q*.52)*np.exp(-q*2.3)*np.where(front,1,.48))
    if f.pad["escape"].held:
        rgb*=.4
    # Boots stay a pair. Thick toes, a black welt and a narrow pink sole.
    if not boxed or a>3.8:
        shove=max(0.,1-k*1.13)**2
        mid=.31+.17*go+.19*shove+.14*x*swing
        if dance and act in (1,3):
            mid+=.15*np.sin(t*1.62)
        boot=abs(x)-mid
        feet=v["feet"]
        add("suit",feet*cut(boot,.149+.078*go)*(.65+.47*shove))
        add("boot",feet*cut(boot-.09,.068)*(.41+.58*shove))
        add("boot",front*poles*cut(y+.86-.59*shove,.17)*go*(x*v["leg"]>0))
    rgb*=s.light*(.14+.86*max(0.,min(1.,s.togo/8)))*(.93-.17*h.level)
    # Each growl pulls a fresh tape. Its brass end recoils with increasing speed.
    if h.note or f.pad["escape"].pressed:
        edge=(v["step"]*(3 if n//16%2 else 1)+2*act)%8
        v["lengths"]=[[edge,0.,min(1.,(.56+.5*h.pitch+.2*low)*f.knob["inseam"])]]
        v["step"]+=1
    for draw in v["lengths"]:
        j,age,length=draw
        draw[1]+=b
        extend=min(1.,.22+age*3.9,max(0.,1-((max(0.,age-.53))/.6)**2))
        end=length*extend
        i,u,marks,notch=v["tapes"][j]
        on=(u<end)&(u>.056)&(~notch|(u>end-.07))
        tip=marks|(u>end-.077)
        shown=s.hero_light*min(1.,.13+max(0.,s.togo)/5)*(.2 if boxed and a<4 else 1.)
        rgb[i[(u<end)&notch]]=0.
        rgb[i[on]]=np.where(tip[on,None],c["chalk"],c["tape"])*shown
    v["lengths"]=[d for d in v["lengths"] if d[1]<1.13]
    rgb*=min(1.,.2+3.2*f.energy)
