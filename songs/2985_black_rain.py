"""Dark Rain eats the light. The front tubes go first, a hole with a bruised violet
tail for each cut in the lead. Low drums ram water out of the bottom gutter and the
snare splits the upper tubes. The break leaves just their hissing ends. The whole
gutter falls on the drop, then jagged white splinters fly back up against the rain.
Later downpours fall in halves, in slanting sheets and finally from both ends."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Dark Rain","artist":"Current Value","bpm":177.0,"seconds":364}
SWATCHES = {"tube":"#c0d9ff","bruise":"#6013da","arc":"#f4faff","uv":"#8824ff"}
KNOBS = {"rain":Knob(1,.45,1.7), "erosion":Knob(1,.55,1.42)}
PADS = {"gutter":Pad("fire","arc"),"updraft":Pad("toggle","uv")}


def setup(cube):
    g=Place(cube)
    x,y,z=(cube.xyz/1.3).T
    # Unroll each side from the middle of the lintel to the drain.
    front=np.flatnonzero(z>.73)
    back=np.flatnonzero(z<-.73)
    side=np.flatnonzero(np.abs(z)<=.73)
    u=np.where(cube.posts,2-y,np.where(y>0,np.abs(x),4-np.abs(x)))
    u=np.where(cube.corners, np.where(y>0,1.,3.)+.12*(1-np.abs(y)),u)
    return dict(score=Score(), hero=Hero("lead",340,1080), u=u.astype(np.float32),
                x=x,y=y,z=z,front=front,back=back,side=side,lane=g.lane.astype(np.float32),
                wire=cube.diagonals, grain=g.grain, post=cube.posts,
                fall=0., split=0., bass=0., drip=[], k=9., a=9., sign=1, cut=99.,
                start=0, drop=0, t=0., pitch=.5, last=9., hit=1, weight=0.)


def put(rgb,i,tone,power):
    j=np.flatnonzero(power>.008)
    rgb[i[j]]+=tone*power[j,None].astype(np.float32)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",340,1080),drip=[], k=9.,a=9.,cut=99.,
                 start=0,drop=0,bass=0.,weight=0.,last=9.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,fall=0.,split=0.,drip=[])
        if f.track and f.track.phrases:
            v["drop"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1) or s.drops
    count=e.beats-v["start"]
    act=(s.scene+max(0,v["drop"]-1))%4
    v["cut"]=0. if s.drop or f.pad["gutter"].pressed else v["cut"]+b
    v["k"]=0. if e.kick or s.drop else v["k"]+b
    v["a"]=0. if e.snap else v["a"]+b
    if e.snap:
        v["sign"]*=-1
    k,a,age=v["k"],v["a"],v["cut"]
    burst=np.clip((10-age)*.5,0.,1.)
    v["weight"]+=(s.drive-v["weight"])*(1-np.exp(-b/1.2))
    go=max(burst,v["weight"])
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.25))
    bass=v["bass"]
    v["t"]+=b
    speed=f.knob["rain"]*(.16+go*(.34+.29*bass))
    v["fall"]+=b*speed
    v["split"]+=b*speed*(1.38 if count//8%2 else .67)
    v["last"]+=b
    if h.note or (h.on and v["last"]>.29 and abs(h.pitch-v["pitch"])>.18):
        v["hit"]*=-1
        v["last"],v["pitch"]=0.,h.pitch
        v["drip"]=v["drip"][-4:]+[[v["hit"],.35+1.7*(1-h.pitch),.13+.19*h.pitch,0.]]
    for drop in v["drip"]:
        drop[3]+=b
        drop[1]+=b*speed*(1.05+drop[3])
    v["drip"]=[r for r in v["drip"] if r[1]<4.6]
    # The cold tube is continuous underneath. Intersect two streams of
    # black drops to make the irregular surviving lengths between holes.
    build=max(0.,min(1.,(20-s.togo)/16))
    reach=(1.26+2.98*go+.46*h.shine)*(1-.75*build)
    for i,near in ((v["front"],True),(v["back"],False)):
        if not near and go<.32:
            continue
        x,y,lane=v["x"][i],v["y"][i],v["lane"][i]
        sign=np.sign(x)
        u=v["u"][i]
        if f.pad["updraft"].active:
            u=4-u
        if act==1 and count//16%2:
            u=np.where(x>0,4-u,u)
        elif act==2:
            u=u+.26*sign*np.sin(.8*v["t"])
        elif act==3:
            u=2.-np.abs(2.-u)
        lean=lane*(.07+.15*bass)
        p=u-v["fall"]+sign*.37+lean
        q=u-v["split"]-sign*.21-lean
        pitch=1.32 if act in (0,2) else 1.06
        gap=(p/pitch)%1.
        other=(q/1.87)%1.
        width=(.20+.17*bass)*f.knob["erosion"]
        tube=(gap>width)&(other>.29)&(u<reach)
        if age<1.42:
            # The moving shadow needs a solid length of tube to cut through.
            tube|=v['post'][i] if near else (v['post'][i] & (lane<.45))
        stain=((gap<width+.21)|(other<.42))
        # The wet rim clings to the top of a hole while the tail forks.
        hole=np.zeros(len(i),bool)
        rim=np.zeros(len(i),bool)
        if near:
            for side,head,r,dt in v["drip"]:
                off=u-head+np.maximum(0.,dt-.32)*(.52-lane)*.48
                hit=sign==side
                hole|=hit&(np.abs(off)<r)
                rim|=hit&(off>=r)&(off<r+.105)
                stain|=hit&(off< -r)&(off> -r-.28)
        # Snare unzips one shoulder and its opposite echo.
        slash=u-(.08+2.4*a)
        slit=(sign==v["sign"]*(1 if near else -1))&(a<1.06)
        hole|=slit&(np.abs(slash)<.25)
        rim|=slit&(slash>.25)&(slash<.43)
        # The collapse is one black slab edged with two white fractures.
        if age<2.4:
            lag=(.40*(x>0) if act==1 else .23*x if act==2 else 0.)
            pos=1.04-1.6*(age-lag)**2
            delta=np.abs(y)-pos if act==3 else y-pos
            hole|=np.abs(delta)<.36
            rim|=(np.abs(delta)<.51)&(age<1.45)
        gain=(.5+.23*go+.24*burst) if near else .33*go
        if not near:
            tube&=(sign==(1 if count//8%2 else -1))&(lane<.65)
        left=tube&~hole
        put(rgb,i,c["tube"],left*~stain*gain)
        put(rgb,i,c["bruise"],left*stain*gain*1.2)
        put(rgb,i,c["arc"],rim*~hole*(1. if near else .25)*(.58+.42*go))
        # Kick sends a violet bulge along the drain and up the tubes.
        lift=4.-u-k*2.8
        put(rgb,i,c["uv"],(np.abs(lift)<.38)*~hole*go*(.86 if near else .34)*(k<1.1))
        if burst:
            # Independent velocities for the rods make the return splinter.
            time=(age-1.04-.32*lane)%2.35
            tip=-1.+(3.05+lane)*time-1.44*time*time
            shard=(tip-y>.0)&(tip-y<.23+.53*lane)&(v["post"][i])&(age>1.)
            put(rgb,i,c['arc'],shard*burst*(.88 if near else .48))
            if near:
                put(rgb,i,c['uv'],v['wire'][i]*~hole*burst*(.38+.36*e.thump))
        hiss=(v["grain"][i]<.11*e.air)&(u<reach)&(u>reach-.35)
        put(rgb,i,c['arc'],hiss*~hole*.62)
        if near and reach<2.:
            stub=(u<.18+.085*np.sin(2*v['t']))
            put(rgb,i,c['tube'],stub*(.48+.27*e.air))
    # Overflow along the side gutters. Roof answers the snare, floor the kick.
    i=v["side"]
    z,roof=v["z"][i],v["y"][i]>0
    track=np.where(roof,a,k)
    jet=np.abs(.76-z-1.76*track)
    put(rgb,i,c["uv"],(jet<.31)*go*.88)
    put(rgb,i,c["tube"],(jet<.095)*go*.68)
    put(rgb,i,c["bruise"],(np.sin(7*z+3*v["fall"])>.52)*go*.54*(roof==(count//16%2==1)))
    rgb*=s.light*(1-.72*build)*min(1.,.22+3.2*f.energy)
