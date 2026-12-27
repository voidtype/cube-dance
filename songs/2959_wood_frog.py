"""A wood frog under the leaves, turning to ice. Frost creeps in from the
eight corners, one needle per note. Its little red double beat stops and
one bar turns entirely blue. The drop is a violent thaw. Plates fly up
the posts, the heart starts and the frog leaps with its back legs stretched
out. On the next thaw it sticks to the roof, then bounds down the sides."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Brainfreeze - Neonlight Remix V2", "artist": "Black Sun Empire, Neonlight", "bpm": 174.0, "seconds": 291}
SWATCHES = {"ice": "#46ccff", "deep": "#123dff", "glass": "#c0faff",
            "heart": "#ff0731", "bark": "#c4741b", "leaf": "#819829"}
KNOBS = {"stride": Knob(1.,.45,1.5), "frost": Knob(1.,.48,1.42)}
PADS = {"leap": Pad("fire","leaf"), "winter": Pad("hold","ice")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T.astype(np.float32)
    near=np.abs(cube.xyz[:,None,:]-cube.corner_xyz).sum(axis=2).argmin(axis=1)
    power=np.where(z>.76,1.,np.where(z<-.76,.065,.41)).astype(np.float32)
    flat=np.maximum(abs(x),abs(y))
    u,v=x/flat,y/flat
    path=np.where(abs(v)>=abs(u),np.where(v<0,u,4-u),np.where(u>0,2+v,6-v))
    i=np.flatnonzero(z>.76)
    # Each strip grows a different length of ice. The straight rods and
    # the cross braces refract at separate angles.
    facet=np.empty(cube.n,np.float32)
    for run in cube.runs:
        facet[run]=cube.rng.uniform(.56,1.17)
    return dict(score=Score(),hero=Hero("lead",320,955),power=power,near=near,
                d=1-np.minimum(abs(x),np.minimum(abs(y),abs(z))),facet=facet,
                lace=cube.diagonals,front=i,path=path[i],outside=flat[i]>.95,
                posts=np.flatnonzero(cube.posts),floor=np.flatnonzero(y<-.8),
                x=x,y=y,z=z,leaf=np.sin(17*x+12*z+21*y),clock=0.,start=0,
                pulse=9.,crack=9.,jump=9.,kick=9.,thaw=99.,step=0,turn=1,
                here=0.,there=0.,needles=np.zeros(8,np.float32),pitch=.4,call=9.,act=0)


def paint(rgb,tone,w,ix=None):
    k=np.flatnonzero(w>.01)
    if k.size:
        j=k if ix is None else ix[k]
        value=w[k].astype(np.float32)
        for chan in range(3):
            rgb[j,chan]+=value*tone[chan]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",320,955),pulse=9.,crack=9.,jump=9.,kick=9.,
                 thaw=99.,step=0,here=0.,there=0.,call=9.,start=0,act=0)
        a["needles"][:]=0
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("clock","jump","thaw","pulse","call","crack","kick"):
        a[key]+=b
    if s.drop:
        a.update(thaw=0.,here=0.,there=0.,jump=9.,step=0,start=e.beats,act=s.drops-1)
        if f.track and f.track.phrase:
            a["act"]=sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                         for k,p in enumerate(f.track.phrases) if p.time<f.track.phrase.time)
    n=e.beats-a["start"]
    t=a["clock"]
    age=a["thaw"]
    rush=min(1.,max(0.,10-age))
    go=max(s.drive,rush)
    warm=age<12 or (s.drops>0 and s.calm<4 and s.togo>20)
    frozen=f.pad["winter"].held or s.togo<=4
    cold=1. if frozen else max(0.,1-s.togo/28)
    if e.kick or s.drop:
        a["kick"]=0.
    if (e.kick and go>.4) or s.drop or (e.beat and e.beats%4==0):
        a["pulse"]=0.
    if e.snap:
        a.update(crack=0.,turn=-a["turn"])
    # Each pitched stab drives one spear across the animal, then chips
    # it free again once the song is running.
    a["needles"]*=np.exp(-b/(.86 if warm else 3.4))
    note=h.note or (h.on and abs(h.pitch-a["pitch"])>.16 and a["call"]>.32)
    if note:
        a.update(pitch=h.pitch,call=0.)
        j=(1,7,3,5)[min(3,int(h.pitch*4))]
        a["needles"][j]=1.
        a["needles"][j^5]=.78
    p=a["pulse"]
    heart=max(np.exp(-p/.37),.73*np.exp(-abs(p-.47)/.15))
    call=max(h.level*.69,np.exp(-a["call"]/.36))
    k=a["kick"]
    if not frozen:
        # Dry leaves skitter out from the landing. They bunch on the
        # downwind side, then blow back the other way every eight beats.
        i=a["floor"]
        gust=(1-2*(n//8%2))*min(1.,k*1.35)
        litter=np.sin(12*a["x"][i]+9*a["z"][i]+4*gust+.6*t+a["leaf"][i])
        leaf=np.clip((litter-.12)*2,0,1)*(.28+.39*e.rumble+.18*heart)
        paint(rgb,c["leaf"],leaf*(1-cold)*(.11+.89*a["power"][i]),i)
    # Frozen seam round the corner pieces, a dark fracture, then the
    # long bright slivers. In the build the gaps slowly close.
    d=a["d"]
    tip=a["needles"][a["near"]]
    length=(.11+.52*cold+.095*go+.59*tip)*a["facet"]*f.knob["frost"]
    dist=length-d
    awake=.5+.5*np.sin(t*.49+a["near"]*2.57)
    strength=a["power"]*(.60+.29*go+.22*rush)*np.clip(.12+.95*awake+tip+cold+.4*rush,0,1)
    body=(dist>0)*(dist<.18+.067*e.rumble)*(~a["lace"])
    paint(rgb,c["deep"],body*strength)
    paint(rgb,c["ice"],(abs(dist)<.054+.055*tip)*strength*(.57+.54*tip))
    paint(rgb,c["glass"],a["lace"]*strength*(.12+.51*cold+.59*tip))
    # A crack on the snare travels in opposite directions on either side.
    i=a["posts"]
    y=a["y"][i]
    side=np.sign(a["x"][i])
    shear=a["crack"]
    split=abs(y-side*a["turn"]*(.88-2.3*shear))
    shard=np.clip((.38-split)*12,0,1)*max(0.,1-shear)
    paint(rgb,c["ice"],shard*a["power"][i]*(.36+.61*go),i)
    if not warm and not frozen:
        landing=abs(a["x"][a["floor"]])-.98*min(1.,k*1.52)
        paint(rgb,c["bark"],(abs(landing)<.22)*max(0.,1-k)*a["power"][a["floor"]]*go,a["floor"])
    if warm and not frozen:
        # First the whole sheet leaves the floor. Smaller pieces follow
        # on the kicks, trapping a bubble of black between the layers.
        act=(s.scene+a["act"])%3
        up=1 if act==0 else -1 if act==1 else side
        slide=age/2 if age<2 else k
        edge=slide*2.44-1.1+.17*a["facet"][i]-y*up
        plate=((edge>-.21)&(edge<.24+.32*e.rumble)) | (abs(edge-.81)<.105)
        paint(rgb,c["deep"],plate*(.06+.94*a["power"][i])*go,i)
        paint(rgb,c["glass"],(abs(edge+.1)<.11)*a["power"][i]*go,i)
        if age<9:
            ripple=abs(d-(.49+.38*np.cos(2.7*age)))
            paint(rgb,c["ice"],(ripple<.145)*(.04+.77*a["power"])*rush)
    # The frog occupies one connected length of the audience's frame.
    # Hold the feet on takeoff, snap them in only as it lands.
    step=min(1.,a["jump"]/.84)
    pos=a["here"]+(a["there"]-a["here"])*(step*step*(3-2*step))
    if not warm and a["jump"]>1:
        pos=a["here"]=a["there"]=((pos+4)%8-4)*np.exp(-b/.68)
    leap=(warm and age>.6 and a["jump"]>.88 and (e.kick or (e.beat and n%2==0)))
    if (leap or f.pad["leap"].pressed) and not frozen:
        route=((1.,-1.,-3.,-1.,1.,3.,1.,-1.),(-3.,3.,1.,3.,-3.,-1.),
               (-1.,-3.,3.,1.,3.,-3.))[(a["act"]+n//16)%3]
        target=route[a["step"]%len(route)]
        delta=(target-pos+4)%8-4
        a.update(here=pos,there=pos+delta,jump=0.,step=a["step"]+1)
        step=0.
    rgb*=s.light*(.29+.71*min(1.,max(0.,s.togo/8)))
    i=a["front"]
    dx=(a["path"]-pos+4)%8-4
    reach=np.sin(np.pi*step)*f.knob["stride"]
    chest=abs(dx)<.37+.21*e.rumble+.09*heart
    leg=abs(abs(dx)-(.59+.38*reach))<.124+.19*reach
    eye=abs(abs(dx)-.31)<.058
    toe=leg & a["outside"]
    # The animal casts a dark shadow on the ice. Its two feet fold
    # right under it at rest, then the hind one trails the jump.
    rgb[i[abs(dx)<.74+.42*reach]]*=.17
    foot=abs(dx+np.sign(a["there"]-a["here"])*(.78+.58*reach))<.093
    if frozen:
        paint(rgb,c["ice"],(chest|leg)*(.36+.22*call),i)
        paint(rgb,c["glass"],eye*.73,i)
    else:
        paint(rgb,c["bark"],chest*(.53+.28*e.rumble)*(1-cold),i)
        paint(rgb,c["leaf"],toe*(.78+.31*go),i)
        paint(rgb,c["bark"],foot*reach*.85,i)
        paint(rgb,c["glass"],eye*(.61+.44*call),i)
        blood=abs(dx)<(.105+.21*heart+.074*rush)
        rgb[i[blood]]=c["heart"]*(.48+.71*heart+.39*rush)*(1-cold)
    rgb*=min(1.,.16+3*f.energy)
