"""A red ship on the front of a very regular slate sea. The bass rocks
the water, the clap throws spindrift and the hook kicks up the bow. One
wave is missing. The ship slides into the hole and a black-green breaker
rolls over the roof, hooks round the front corners and falls. Now the
voice only has foam to throw. Later seas break diagonally and in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Freak", "artist":"Biscits", "bpm":128.0, "seconds":406}
SWATCHES = {"sea":"#1252b9", "deep":"#00876d", "crest":"#00edb7",
            "foam":"#e4f9cb", "hull":"#ff1005"}
KNOBS = {"swell":Knob(1.,.52,1.5), "curl":Knob(1.,.62,1.6)}
PADS = {"breaker":Pad("fire","crest"), "rescue":Pad("hold","hull")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    # Round the waterline, one unit from the centre to either corner.
    u=np.where(abs(z)>abs(x),np.where(z>0,x,4-x),np.sign(x)*(2-z))
    deck=np.flatnonzero(~cube.posts & (y<0))
    post=np.flatnonzero(cube.posts)
    bow=np.flatnonzero((z>.78)&(cube.posts | ((y<0)&(cube.corners | (abs(x)<.83)))))
    ship=np.where(y[bow]<-abs(x[bow]), x[bow],np.sign(x[bow])*(2+y[bow]))
    # The lip unfolds over the back wall, ceiling, front and floor.
    over=np.where(abs(z)>abs(y),np.where(z<0,y+1,5-y),np.where(y>0,z+3,7-z))
    return dict(score=Score(),hero=Hero("voice",300,960), floor=deck,post=post,
                u=u[deck],y=y[post],side=np.sign(x[post]),near=z[post]>0,
                face=np.where(z[deck]>.7,1.,.61).astype('f'),
                ship=ship,bow=bow,water=over,x=x,grain=cube.rng.random(cube.n).astype('f'),
                high=np.flatnonzero((y>.82)&(z>.78)),
                fall=9.,clock=0.,kick=9.,snap=9.,call=9.,pitch=.4,heel=1,age=99.,tack=0,
                start=0,storm=0,low=0.,rock=0.,wreck=False)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,960),clock=0.,kick=9.,snap=9.,call=9.,
                 heel=1,age=99.,tack=0,start=0,storm=0,low=0.,rock=0.,wreck=False)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    if e.beat:
        v["clock"]=round(v["clock"])
    t=v["clock"]
    if s.drop:
        v.update(start=e.beats,storm=s.drops,wreck=True,tack=0)
        if f.track and f.track.phrase:
            v["storm"]=max(s.drops,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                       for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.35*s.span))
    if s.calm>7 and s.since>20:
        v["wreck"]=False
    n=e.beats-v["start"]
    act=(s.scene+v["storm"])%4
    way=1-2*((n//8+act)%2)
    v["age"]+=b
    if s.drop or f.pad["breaker"].pressed or (s.storm>.62 and e.kick and n%16==0 and v["age"]>12):
        v["age"]=0.
        v["tack"]=(v["storm"]-1+n//16)%4
    age=v["age"]
    first=min(1.,max(0.,(10-age)/2))
    drive=max(s.drive,first)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["call"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.23 and v["call"]>.32):
        v.update(call=0.,pitch=h.pitch,heel=-v["heel"])
    v["low"]+=(min(1.,1.53*e.rumble)-v["low"])*(1-np.exp(-b/.11))
    k,a,low=v["kick"],v["snap"],v["low"]
    jab=max(h.level*.69,np.exp(-v["call"]/.52))
    punch=np.exp(-k/.33)
    v["rock"]+=(jab*v["heel"]-v["rock"])*(1-np.exp(-b/.19))
    hole=min(1.,max(0.,1-s.togo/7)) if s.since>10 else 0.
    # One swell per beat, stepped across each side. Later a cross-sea
    # cuts through it, leaving sharp islands of blue between the crests.
    i,u=v["floor"],v["u"]
    wave=u if n//16%2==0 else abs(u-2)
    phase=wave*(1.5 if act==3 else 1.)-way*t
    dist=abs(phase-np.rint(phase))
    depth=.135+.123*low+.054*punch
    blue=np.clip((depth-dist)*22,0,1)
    if act==2:
        blue*=.27+.73*(np.cos(u*4.71+t*3.14)>.0)
    cut=1-hole*np.clip((1.3-abs(u))*3,0,1)
    blue*=v["face"]*cut*(.44+.55*drive)
    if age<8:
        blue*=v["face"]>.68
    rgb[i]+=blue[:,None]*c["sea"]
    crest=(dist<.061)*blue
    rgb[i]+=crest[:,None]*c["foam"]*(.32+.55*punch)
    # A kick lifts the forward wave, the bass fattens it from underneath.
    j,y,side,near=v["post"],v["y"],v["side"],v["near"]
    swell=.5+.5*np.cos(6.283*t-.72*side*way+1.9*(~near))
    level=-.82+(.13+.31*low+.36*punch+.32*swell*drive)*f.knob["swell"]
    level+=.24*v["rock"]*side-.52*hole
    lip=level-y
    face=np.where(near,1.,.49)
    water=np.clip(lip*13,0,1)*np.clip((.57+.21*low-lip)*7,0,1)*face
    rgb[j]+=c["sea"]*(water*(.46+.56*drive)*np.where(near | (age>=8),1.,.14))[:,None]
    rgb[j]+=c["crest"]*((abs(lip)<.082)*face*(.44+.46*low))[:,None]
    # The clap tears a line of spray away from the crest.
    spume=abs(lip+min(1.4,a*1.94))
    spray=(spume<.17)*(v["grain"][j]<.72)*max(0.,1-a)*face
    rgb[j]+=c["foam"]*(spray*(.49+.56*drive))[:,None]
    # The breaker has a trailing dark hollow. It hangs overhead until
    # the kick, then curls out and lands at the feet of the crowd.
    if age<8:
        tack=v["tack"]
        cycle=age%4
        if cycle<1.42:
            v["fall"]=9.
        elif v["fall"]>=9 and (e.kick or cycle>=1.97):
            v["fall"]=0.
        elif v["fall"]<9:
            v["fall"]+=b
        if cycle<.91:
            head=1.58+1.69*cycle
        elif v["fall"]>=9:
            head=3.13+.84*(cycle-.91)
        else:
            head=3.95+min(3.88,v['fall']*2.14*f.knob['curl'])
        skew=(0.,.66,-.72,.96)[tack]
        slope=v["x"] if tack!=3 else abs(v["x"])*2-1
        lag=head-v["water"]+skew*slope*(1 if age<4 else -1)
        if tack==1 or tack==3:
            lag=np.where(lag>2.3,(lag-3.35)*2.55,lag)
        force=min(1.,max(0.,(8.-age)*2))
        back=np.clip((1.29-lag)*2,0,1)*np.clip((lag+.1)*8,0,1)
        foam=np.clip((.23-abs(lag))*10,0,1)*(.64+.36*(v["grain"]>.37))
        curl=np.clip((.55-abs(lag-.24))*4,0,1)
        for l in range(3):
            rgb[:,l]+=force*(back*c["deep"][l]+curl*c["crest"][l]*.7+foam*c["foam"][l])
        # White water outruns the wave along the front.
        i=v["high"]
        rush=abs(v["x"][i])-min(1.,cycle*.93)
        rgb[i]+=c["crest"]*((abs(rush)<.38)*force*(cycle<2.7))[:,None]
    rgb*=s.light*(1-.78*hole)
    if not v["wreck"] or f.pad["rescue"].held:
        # A red keel, black bridge and one masthead light. Pitching first,
        # then sliding into the empty trough beneath it.
        pos=(.95*np.sin(t*.63)+.42*v["rock"])*(1-hole)
        d=(v["ship"]-pos)*way
        hull=(abs(d)<.27+.08*jab)&(abs(d+.09)>.038)
        lantern=abs(d-.21)<.037
        i=v["bow"]
        rgb[i[hull]]=c["hull"]*(.84+.43*jab)*s.hero_light
        rgb[i[lantern]]=c["foam"]*s.hero_light
    else:
        # The same call marks the empty space with a high flying comb.
        height=-.48+1.08*v["pitch"]+.52*min(1.,v["call"]*2)
        hit=(abs(y-height)<.13+.14*jab)&near
        answer=np.where(side==v["heel"],1.,.29)
        rgb[j]+=c["foam"]*(hit*answer*jab*s.hero_light)[:,None]
    rgb*=min(1.,.32+f.energy*3)
