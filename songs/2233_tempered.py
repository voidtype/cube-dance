"""Daddy Cool is a Prince Rupert's drop. The low call rolls through a big aqua
bead on the left, the high answer runs back down its hair-thin curl on the right.
The disco kicks swing orange hammers at the glass but can't budge it. A snip
at the far end unzips the tail on the chorus, throwing a cloud of tiny mirror
tiles out of the bead. The glass gathers again, then both tears go together."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Daddy Cool", "artist": "Boney M.", "bpm": 124.33, "seconds": 207}
SWATCHES = {"glass": "#00e6ce", "deep": "#027ca5", "glint": "#d5fffa",
            "mallet": "#ff6305", "brass": "#ffbb37"}
KNOBS = {"bead": Knob(1., .65, 1.38), "scatter": Knob(1., .3, 1.85)}
PADS = {"snip": Pad("fire", "glint"), "duet": Pad("hold", "glass")}


def setup(cube):
    xyz = cube.xyz.astype(np.float32)/1.3
    x,y,z = xyz.T
    tears = []
    for side in (-1,1):
        r = np.linalg.norm(xyz-np.array([side,-1,1],np.float32),axis=1)
        head = np.flatnonzero(r<1.02)
        stem = cube.posts & (side*x>0) & (z>0)
        curl = cube.rails & (z>.78) & (y>0) & (side*x>-.05)
        knot = cube.corners & (side*x>0) & (y>0) & (z>0)
        idx = np.flatnonzero(stem | curl | knot)
        # Each successive turn of the filament crosses to the next truss chord.
        along = np.where(stem,y+1,np.where(knot,2,3-side*x))[idx]
        lane = np.arctan2(z[idx]-.89,np.where(stem[idx],side*x[idx],y[idx])-.89)
        tears.append((head,r[head],idx,along,lane,r))
    hammer = np.flatnonzero(cube.rails & (y<0) & (z>.02))
    roof = np.flatnonzero(cube.rails & (y>0) & (z>-.16))
    # Keep neighbouring fragments together in chips, even on the corner lacing.
    run = np.zeros(cube.n,int)
    for j,part in enumerate(cube.runs):
        run[part]=j
    cells = run*40+(14*(x+y+z+3)).astype(int)
    shard = cube.rng.random((3,cells.max()+1)).astype(np.float32)[:,cells]
    return dict(score=Score(), high=Hero("voice",320,1050), low=Hero("voice",145,305),
                tears=tears, shard=shard, hammer=hammer, roof=roof, x=x,y=y,z=z,
                bar=np.where(abs(x)<abs(z),x,z), kick=9., clap=9., t=0., age=99.,
                hit=np.full(2,8.), last=0, cracks=0, start=0, pair=False)


def add(rgb,i,col,w):
    k=np.flatnonzero(w>.008)
    rgb[i[k]] += col*w[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(high=Hero("voice",320,1050),low=Hero("voice",145,305),age=99.,
                 kick=9.,clap=9.,start=0,cracks=0,pair=False)
        v["hit"][:]=8.
    hi,lo = v["high"],v["low"]
    s=v["score"].follow(f,hi)
    e,dt=s.ear,f.dt/s.span
    lo.hear(f.audio,e,f.dt,s.span)
    v["t"]+=dt
    v["kick"]=0. if e.kick or s.drop else v["kick"]+dt
    v["clap"]=0. if e.snap else v["clap"]+dt
    if s.drop:
        v.update(start=e.beats,cracks=s.drops)
        if f.track and f.track.phrase:
            v["cracks"]=max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    n=e.beats-v["start"]
    solo = (n//8)%2
    duet = f.pad["duet"].held or (s.opened>12 and n//16%2) or (s.storm>.6 and s.drops>0)
    v["age"]+=dt
    if s.drop or f.pad["snip"].pressed or (e.beat and n%16==0 and s.storm>.65 and v["age"]>12):
        v.update(age=0.,last=(v["cracks"]+n//16+1)%2,pair=v["cracks"]>=2 or f.pad["duet"].held)
    age=v["age"]
    v["hit"]+=dt
    if hi.note:
        v["hit"][1]=0.
    if lo.note:
        v["hit"][0]=0.
    go=max(s.drive,min(1.,max(0.,9-age)))
    pull=min(1.,max(0.,(9-s.togo)/8))
    t=v["t"]
    # Orange heads come together at the centre on the backswing, strike
    # outwards, and spring back. The shaft is a single strip of brass.
    i=v["hammer"]
    u=v["bar"][i]
    k=v["kick"]
    contact=.7-.61*min(1.,k*1.33)**.6
    both=duet or s.scene%3==2
    offset=abs(u) if both else (1 if solo else -1)*u
    mallet=np.clip((.16-abs(offset-contact))*30,0,1)
    strength=(.27+.73*go)*(.4+.6*max(0.,1-k))
    add(rgb,i,c["mallet"],mallet*strength)
    add(rgb,i,c["brass"],(offset<contact-.2)*(offset>contact-.53)*(v["y"][i]<-.96)*strength)
    # Backbeat shears bite in from the roof. A row of hat glints along their jaws.
    i=v["roof"]
    d=abs(v["bar"][i])
    jaw=abs(d-.68*min(1.,v["clap"]*2))
    add(rgb,i,c["mallet"],(jaw<.112)*max(0.,1-v["clap"])*(.34+.66*go))
    add(rgb,i,c["brass"],(abs(d*5-np.rint(d*5))<.1)*e.air*max(0.,1-abs(f.audio.beat-.5)*5))
    rgb *= s.light*(1-.85*pull)*(.22 if 1.<age<5.6 else 1.)

    for j,(head,r,thread,u,lane,far) in enumerate(v["tears"]):
        selected=v["pair"] or j==v["last"]
        a=age if selected else 99.
        # First the severed curl burns back to the bulb. Glass condenses
        # out of the dust again, from the centre to the skin.
        fill=min(1.,max(0.,(a-5.6)/3)) if a>.94 else 1.
        wet=1. if duet or j==solo or (selected and age<9) else .055
        size=(.46+.12*e.rumble+.055*go)*f.knob["bead"]*wet**.46*(1-.38*pull)
        hit=v["hit"][j]
        sing=max(np.exp(-hit/.42),.63*(hi if j else lo).level)
        light=wet*s.hero_light*(1-.67*pull)
        # A trapped blue core under a curved reflecting surface.
        edge=r/(size*max(.01,fill))
        add(rgb,head,c["deep"],(edge<.92)*(.55+.5*e.rumble)*light)
        add(rgb,head,c["glass"],(edge<1)*(edge>.53)*(.71+.25*sing)*light)
        add(rgb,head,c["glint"],(abs(edge-.82)<.075)*light*(.32+.54*sing))
        add(rgb,head,c["brass"],(abs(r-size+.07-k*.6)<.115)*max(0.,1-2*k)*go*light)
        spiral=np.cos(lane+u*5-t*.82)
        thread_on=(u>size*.78)&(spiral>.52)
        back=3.18-a*3.35
        shown=(u<back) if a<1 else (u<fill*3.2)
        add(rgb,thread,c["glass"],thread_on*shown*light*(.6+.34*sing))
        note=(3.15-u if j else u)-hit*2.72
        add(rgb,thread,c["glint"],(abs(note)<.205)*shown*max(light,.67*s.hero_light*(1-pull)))
        if a<1.22:
            add(rgb,thread,c["glint"],(abs(u-back)<.48)*1.18)
            add(rgb,thread,c["glass"],(abs(u-back-.72)<.26)*.82)

    if age<9:
        # Gravity sorts the shards by height. Successive volleys follow the
        # two registers of the call and response, with a pause on the upbeat.
        one=v["tears"][v["last"]][-1]
        dist=np.minimum(one,v["tears"][1-v["last"]][-1]) if v["pair"] else one
        grain,spin,phase=v["shard"]
        wave=age*1.75+.4-dist
        spread=np.clip(wave*2,0,1)*min(1.,(9-age)/2.5)
        front=v["z"]>0
        falling=age*f.knob["scatter"]*(1.1+spin*.64)+v["y"]*4+phase*6.28
        shine=np.cos(falling+e.air*.65)
        cut=(grain<.17+.19*front+.055*e.thump)
        dust=spread*cut*(.52+.44*shine**2)*np.where(front,1.,.65)
        rgb += c["glass"]*dust[:,None]
        rgb += c["glint"]*(dust*(shine>.66)+.54*(abs(wave-.3)<.18)*cut)[:,None]
        rgb += c["brass"]*((grain>.94)*(shine<-.45)*spread*go)[:,None]
    rgb *= min(1.,.16+3.6*f.energy)
