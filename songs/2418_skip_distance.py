"""Shortwave over open water. The kick fires one lime transmission between sea and
ionosphere. The bass rolls the sea under it. Each word rekeys the carrier and the
snare sends its echo back along the opposite rail. At sunrise the violet layer
descends, trapping the signal in a rattling slot. The second sunrise brings up the
sea too, with a second transmitter answering in the opposite direction."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Bounce (feat. N.O.R.E.) [Radio Version]", "artist": "MSTRKRFT, N.O.R.E.", "bpm": 128.98, "seconds": 171}
SWATCHES = {"signal": "#7dff00", "tip": "#e5ff9b", "sky": "#7109ee", "sea": "#0741d9", "dawn": "#ad75ff"}
KNOBS = {"altitude": Knob(1, .55, 1.24), "echo": Knob(1, .2, 1.6)}
PADS = {"send": Pad("fire", "signal"), "trap": Pad("hold", "sky")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    mast=np.flatnonzero(cube.posts)
    # Distance from front centre to the sides and then aft, around both horizons.
    d=np.where(abs(x)<abs(z),np.where(z>0,abs(x),4-abs(x)),2-z)
    horizon=[]
    for side in (1,-1):
        i=np.flatnonzero(cube.rails & (y*side>0))
        horizon.append((i,d[i],x[i],np.where(z[i]>.76,1.,.23*(z[i]>-.66)).astype(np.float32)))
    j=np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(),hero=Hero("voice",360,1090), rails=horizon, mast=mast,
                y=y[mast], right=x[mast]>0, front=z[mast]>0,
                corner=j, upper=y[j]>0, cross=cube.diagonals[j], west=x[j]<0,
                clock=0., launch=4., slap=4., low=0., legs=1, up=True, rightward=False, number=0,
                passage=0, start=0, height=0., key=3., freq=3, word=0, side=1., twang=0., wave=0.)


def stripe(d,w):
    a=(w-abs(d))*32+.5
    return np.clip(a,0,1,out=a)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",360,1090), clock=0., launch=4., slap=4., low=0.,
                 legs=1, up=True, rightward=False, number=0, passage=0, start=0, height=0.,
                 key=3., freq=3, word=0, side=1., twang=0., wave=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(passage=s.drops, start=e.beats, number=0, height=0., wave=0.)
        if f.track and f.track.phrase:
            ph=f.track.phrases
            v["passage"]=sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                             for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.2*s.span) or s.drops
    n=e.beats-v["start"]
    t=v["clock"]=v["clock"]+b
    swap,reply,act=n//8%2,n//16%2,s.scene%3
    second=v["passage"]>0 and v["passage"]%2==0
    dawn=min(1.,max(0.,(11-s.since)/3))
    go=max(s.drive,dawn)
    if e.kick or s.drop or f.pad["send"].pressed:
        v["launch"]=0.
        v["legs"]=3 if v["height"]>.67 else 1
        v["number"]+=1
        v["up"]=bool(v["number"]%2)
        v["rightward"]=bool((v["number"]//2+swap)%2)
    else:
        v["launch"]+=b
    v["slap"]=0. if e.snap else v["slap"]+b
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.18))
    k,slap,low=v["launch"],v["slap"],v["low"]
    v["key"]+=b
    if h.note:
        v.update(key=0.,freq=2+round(h.pitch*3),word=v["word"]+1,side=-v["side"])
    voice=max(h.level,np.exp(-v["key"]/.46))
    v["wave"]+=b*(.24+.61*low+.14*go)
    # A new height every eight kicks after the initial collapse. Later cycles
    # rebound like a sprung aerial. Even at full compression a clear gap remains.
    crush=0.
    if s.drops and s.storm>.52:
        if s.since<8:
            crush=.22+.78*(1-(1-s.since/8)**2)
        elif act==0:
            crush=(.6,1.,.34,.87)[n//8%4]
        elif act==1:
            crush=.54+.4*np.cos(s.since*np.pi/4)
        else:
            crush=.82 if reply else .21
    if f.pad["trap"].held:
        crush=1.
    v["height"]+=(crush-v["height"])*(1-np.exp(-b/(.16 if s.since<1 else .53)))
    tight=v["height"]
    bottom=-.77+(.61 if second else .09)*tight
    top=bottom+min(.79-bottom,max(.49,(1.54-1.01*tight)*f.knob["altitude"]))
    # The dart bears three progressively narrower dashes. Each kick buys a
    # single leg at night, then three shorter legs in the sunlit slot.
    legs=v["legs"]
    trip=min(legs,k*legs/(.84 if legs==3 else .71))
    frac=trip%2
    progress=min(frac,2-frac)
    rising=v["up"] ^ bool(int(min(trip,legs-.0001))%2)
    pos=bottom+(top-bottom)*(progress if v["up"] else 1-progress)
    end=top if v["up"] else bottom
    v["twang"]+=b
    if (abs(pos-end)<.095 and v["twang"]>.44 and k<.89) or s.drop:
        v["twang"]=0.
    bounce=v["twang"]
    i,y=v["mast"],v["y"]
    active=v["right"]==v["rightward"]
    # The rear echo is a thin delayed trace. The front partner becomes a
    # complete counter-transmission in the second drop.
    mirror=second and tight>.12 or (reply and act==1)
    if mirror:
        gap=np.where(active,pos-y,y-(top+bottom-pos))
    else:
        gap=pos-y+np.where(active,0.,-.18 if rising else .18)
    if not rising:
        gap=-gap
    bright=np.where(active,1.,.92 if mirror else .28+.24*go)
    bright*=np.where(v["front"],1.,.085*go)
    scale=1-.4*tight
    tip=stripe(gap,.115*scale+.036*voice)
    tail=stripe(gap-.225*scale,.082*scale)+.64*stripe(gap-.46*scale,.058*scale)
    after=stripe(gap-.68*scale,.04)*(.3+.56*e.air)
    strength=bright*(.78+.34*go+.14*dawn)*(.68+.32*max(0.,1-k))
    roof=stripe(y-top,.075+.09*low+.068*dawn)
    water=stripe(y-bottom,.064+.115*low)
    edge=np.where(v["front"],1.,.18*go)
    violet=roof*edge*(.68+.29*go+.19*e.crack)
    sea=water*edge*(.31+.46*low+.16*go)
    # Leave a black guard interval in the receiving layer around the dart.
    clear = 1-.9*stripe(gap,.16*scale+.04*voice)
    sea*=clear
    violet*=clear
    for channel in range(3):
        rgb[i,channel]=(c["sky"][channel]*violet+c["sea"][channel]*sea+
                        (.36*c["tip"][channel]+.64*c["signal"][channel])*tip*strength+
                        c["signal"][channel]*(tail+after)*strength)
    # Clap reflections fan out from the point of contact. The carrier changes
    # spacing on every word, with a hard green cursor marking the keyed cell.
    for j,(ix,d,x,depth) in enumerate(v["rails"]):
        sky=j==0
        near=sky==v["up"]
        w=x*v["side"]
        if sky:
            code=(w+.79)*v["freq"]*.67
            codebar=stripe(code-np.rint(code),.12+.046*voice)
            window=stripe(w-.29,.51+.16*voice)
            cursor=stripe(w-.55+.19*(v["freq"]-2),.115+.08*voice)
            base=codebar*(.31+.4*go+.18*dawn)
            key=(window*codebar*.58+cursor)*voice
        else:
            swell=d*(1.48+.48*swap)-v["wave"]
            base=stripe(swell-np.rint(swell),.083+.102*low)*(.36+.52*low+.15*go)
            key=stripe(d-.88+1.18*k,.17)*max(0.,1.05-k)*go
        contact=stripe(d-.87+1.96*bounce,.23+.12*dawn)*float(near)*max(0.,1-bounce)
        reflected=stripe(d-2.62*slap,.21)*(.21+.48*go)*(.36 if near else 1.)
        weight=depth*(1+.15*dawn)
        rgb[ix]=(c["sky" if sky else "sea"]*(base*weight)[:,None]
                 +c["signal"]*((key+.63*contact)*weight)[:,None]
                 +c["dawn"]*(reflected*weight*f.knob["echo"])[:,None])
    # Crossed antennae and their vertical feed wires light independently.
    i=v["corner"]
    pair=v["upper"]==v["up"]
    mark=v["west"]!=v["rightward"]
    spark=pair*(.36+.64*mark)*np.exp(-bounce/.41)
    aerial=v["cross"]*(.18+.54*go)*(mark | (dawn>.5))
    rgb[i]=(c["signal"]*spark[:,None]+c["sky"]*aerial[:,None]+
            c["dawn"]*((~v["cross"])*pair*(.7*dawn+.32*e.crack))[:,None])
    rgb*=s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*(.87+.34*dawn)*min(1.,.16+3.1*f.energy)
