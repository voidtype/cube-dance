"""Milkshake. Bass tilts a pool of mint cream with a single scarlet cherry.
Every squeal bounces it off the foam. Kick dents the pool, snare sprays the
glass. Gravity flips at the drop. At the second drop, two cherries on two
different tides argue about which side is down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Milkshake - Black Sun Empire VIP", "artist": "Black Sun Empire, Eye-D", "bpm": 174.0, "seconds": 315}
SWATCHES = {"mint":"#00efab","syrup":"#008779","foam":"#e2fff1","fruit":"#ff0034","stem":"#bfff30"}
KNOBS = {"slosh":Knob(1,.3,1.65),"bounce":Knob(1,.25,1.45)}
PADS = {"cherry":Pad("fire","fruit"),"upend":Pad("toggle","mint")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    front=(z>0)&~(cube.rails&(abs(z)<abs(x)))
    i=np.flatnonzero(front)
    j=np.flatnonzero(~front)
    lane=np.zeros(cube.n,np.float32)
    for part in cube.runs:
        lane[part]=cube.rng.uniform(-1.,1.)
    grain=cube.rng.random(cube.n).astype(np.float32)
    # Unroll only the lip of the glass. The liquid below it is in 3-D.
    angle=np.arctan2(x[i],-y[i])
    return dict(hero=Hero("lead",365,885),score=Score(),i=i,j=j,x=x,y=y,z=z,
                angle=angle,lane=lane,speck=grain,
                wave=4.6*x+2.5*z+1.9*y,clock=0.,start=0,drop=0,kick=9.,spray=9.,
                toss=9.,aim=.5,side=1,tilt=0.,speed=0.,mass=0.,spin=0.,snap=1)


def tint(rgb,idx,col,alpha):
    a=np.flatnonzero(alpha>.018)
    if a.size:
        ids=a if idx is None else idx[a]
        w=alpha[a].astype(np.float32)
        for channel in range(3):
            rgb[ids,channel]+=w*col[channel]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(start=0,drop=0,kick=9.,spray=9.,toss=9.,tilt=0.,speed=0.,mass=0.,
                 spin=0.,clock=0.,hero=Hero("lead",365,885))
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,spin=0.)
        if f.track and f.track.phrase:
            v["drop"]=sum(p.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                          for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)
    n=e.beats-v["start"]
    v["clock"]+=b
    t=v["clock"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["spray"]=0. if e.snap or s.drop else v["spray"]+b
    if e.snap:
        v["snap"]*=-1
    v["toss"]+=b
    if h.note or s.drop or f.pad["cherry"].pressed:
        v.update(toss=0.,aim=h.pitch,side=-v["side"])
    boom=min(1.,max(0.,(12-s.since)/4))
    go=max(boom,s.drive)
    wild=max(boom,s.storm if s.drops and s.drive>.36 else 0.)
    twin=wild>.54 and v["drop"]>1
    act=s.scene%4
    v["mass"]+=(min(1.,e.rumble)-v["mass"])*(1-np.exp(-b/.13))
    low=v["mass"]
    # A damped pendulum. Kicks push against whichever way the glass leans.
    if e.kick:
        v["speed"]+=(1 if v["tilt"]<0 else -1)*(.44+.72*go)
    target=(.22+.46*low)*np.sin(.72*t)
    v["speed"]+=b*(target-v["tilt"])*2.5
    v["speed"]*=np.exp(-1.27*b)
    v["tilt"]+=v["speed"]*b
    turn=v["tilt"]*f.knob["slosh"]
    if wild>.53:
        # First splash up the walls. Then rock, tumble end over end, stick
        # against one side for two bars, or make a half turn on each snare.
        v["spin"]+=b*(.56+.78*low)
        if s.since<3:
            turn+=np.pi*(1-np.exp(-s.since*2.9))+.27*np.sin(4*s.since)
        elif act==0:
            turn+=np.pi+(.49 if n//8%2 else -.49)
        elif act==1:
            turn+=v["spin"]
        elif act==2:
            turn+=(1 if n//8%2 else -1)*1.57
        else:
            turn+=v["snap"]*np.pi*.5+.4*np.sin(v["spin"])
    if f.pad["upend"].active:
        turn+=np.pi
    x,y,z=v["x"],v["y"],v["z"]
    i,j=v["i"],v["j"]
    a,beta=np.sin(turn),np.cos(turn)
    depth=x*a-y*beta
    along=x*beta+y*a
    # Mint with a scalloped, white meniscus. The back wall stays clear
    # except for liquid kicked up above the surface.
    wave=.115*np.sin(v["wave"]+t*1.28)+.067*v["lane"]
    hit=v["kick"]
    dent=np.maximum(0.,1-abs(abs(along)-hit*1.95)*2.1)
    level=.61-.16*low-.12*boom+.16*dent
    surface=(abs(depth) if twin else depth)-level+wave+.19*z
    pool=(surface>0)&(surface<.89+.14*low)
    if twin:
        pool &= (abs(along)<.6)|(surface<.23)
    front=.08+.92*(z>.18)
    body=(.46+.15*go+.055*boom)*front
    mint=pool*(.67+.29*np.sin(6*surface+v["lane"]+t*.98))
    tint(rgb,None,c["mint"],mint*body)
    tint(rgb,None,c["syrup"],pool*(surface>.34)*front*(.34+.45*go))
    foam=abs(surface)<(.103+.06*low)
    tint(rgb,None,c["foam"],foam*(.37+.25*go+.07*boom)*front)
    tint(rgb,None,c["mint"],dent*pool*(.35+.25*go)*(.27+.73*(z>0)))
    # Snare flings little curds free of the pool. They accelerate back,
    # with a longer flight on the outside of the tilted glass.
    flight=v["spray"]
    if flight<1.8:
        arc=flight*(1.8-flight)
        gap=surface+arc*(1.38+.47*v["lane"]+.27*v["snap"]*along)
        splash=(abs(gap)<.185)&(v["speck"]>.52)
        tint(rgb,None,c["foam"],splash*(.27+.26*go)*(.51+.49*(z>0)))
    if boom:
        # A rolling crown of froth around the mouth on the flip.
        ring=np.sin(8*v["angle"]-3.4*t+.7*v["lane"][i])
        tint(rgb,i,c["mint"],(ring>.55)*boom*.52)
        tint(rgb,j,c["mint"],(abs(z[j]-.6*np.sin(2.43*t))<.19)*boom*.53)
    # Bound the bright area as foam, spray and the crown overlap.
    # The cherry and its tiny highlights stay clear of the moving liquid.
    np.minimum(rgb,.48,out=rgb)
    rgb*=s.light*(.2+.8*min(1.,max(0.,s.togo/8)))
    # The cherry rides the lip. On a high note it jumps almost half a
    # circumference. Leave a black outline and a single glint on the skin.
    age=min(1.,v["toss"]/1.55)
    jump=4*age*(1-age)
    for other in range(1+int(twin)):
        bounce=(1.09+1.16*v["aim"])*jump*f.knob["bounce"]
        centre=turn+v["side"]*(.72+bounce)+other*(np.pi+.48*np.sin(t*1.3))
        da=v["angle"]-centre
        da-=np.rint(da/(2*np.pi))*(2*np.pi)
        size=.21+.092*h.level+.085*(1-jump)+.026*boom
        fruit=abs(da)<size
        rgb[i[abs(da)<size+.082]]*=.05
        tint(rgb,i,c["fruit"],fruit*(.82+.31*h.level)*s.hero_light)
        glint=abs(da+.46*size)<.046
        tint(rgb,i,c["foam"],glint*(v["lane"][i]>.05)*s.hero_light)
        stem=da*v["side"]-size
        tint(rgb,i,c["stem"],((stem>0)&(stem<.32)&(v["lane"][i]<-.08))*s.hero_light)
    rgb*=min(.92,.21+3.1*f.energy)
