"""Diplodocus at low tide. The original giant prints sink into black
estuary silt. Cold water fills each hollow in three little terraces.
The bass cuts another print, the kick shakes loose its rim. A white tail
uncurls in stop motion on the snare, the crack echoing half a beat later.
One hook sweeps the tracks away, then two tails trade blows across the
front. The tide goes out. They return in canon and finally tie a knot."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Diplodocus - Skeptical Remix", "artist": "Noisia/Skeptical", "bpm": 172.0, "seconds": 234}
SWATCHES = {"silt": "#126447", "tide": "#009acb", "algae": "#99cf14", "bone": "#e7ffef"}
KNOBS = {"stride": Knob(1.,.62,1.35), "vertebrae": Knob(1.,.4,1.65)}
PADS = {"whip": Pad("fire","bone"), "flood": Pad("hold","tide")}

# The last turn is a hook back onto the audience's side.
HOOKS = ((1,3,7,6,4,5,7), (5,7,3,2,0,1,3),
         (3,1,5,4,6,7,3), (7,5,1,0,2,3,7))
WALKS = ((1,7,5,3), (5,1,3,7), (3,5,7,1), (7,3,1,5))


def setup(cube):
    p = (cube.xyz/1.3).astype(np.float32)
    x,y,z=p.T
    tracks = {}
    for foot,centre in enumerate(cube.corner_xyz/1.3):
        r = np.linalg.norm(p-centre,axis=1)
        j = np.flatnonzero(r<1.58)
        tracks[foot] = j,r[j]
    # Measure distance along every possible tail. Thin bone on one rod,
    # wide joints on every rod. The tip has a very short dark cleft.
    outer = (np.abs(p)> .943).sum(axis=1)>=2
    paths=[]
    for chain in HOOKS:
        path=[]
        for step,(a,b) in enumerate(zip(chain,chain[1:])):
            i,u = cube.route(a,b)
            path.append((i,step+u,outer[i]))
        paths.append(path)
    cells = np.floor(9*p).astype(int)+12
    clods = cube.rng.random((25,25,25)).astype(np.float32)[tuple(cells.T)]
    low = np.flatnonzero((y<-.28)&(z>-.57))
    return dict(score=Score(),hero=Hero("bass",45,240), tracks=tracks, paths=paths,
                low=low, bank=y[low]+.14*x[low], clods=clods[low], shore=2*x[low]+3*z[low],
                depth=np.clip(.73+.38*z,.29,1), age=0., step=0, kick=9., last=9., snap=9.,
                prints=[], tails=[], drop=0, start=0, side=0, bass=0., roll=0., echo=0.)


def wash(rgb,i,tone,v):
    q=np.flatnonzero(v>.01)
    if q.size:
        rgb[i[q]] += v[q,None].astype(np.float32)*tone


def lash(d,mask,route,head,length,power):
    for m,(i,u,ridge) in enumerate(d["paths"][route]):
        if head<m or head-length>m+1:
            continue
        lag=head-u
        skin = np.clip((length-lag)*2,0,1)*(lag>=0)
        notch = lag*6
        joint = notch-np.floor(notch)<.26
        bone = np.where(lag<.22,1.,ridge*.63+joint*.23)
        mask[i] = np.maximum(mask[i],skin*bone*power)


def render(f,rgb):
    d,c = f.state,f.colour
    if f.discontinuity:
        d.update(step=0,kick=9.,last=9.,snap=9.,prints=[],tails=[],drop=0,start=0,
                 bass=0.,side=0,echo=0.,hero=Hero("bass",45,240))
    h=d["hero"]
    s=d["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("age","kick","last","snap"):
        d[key]+=b
    if s.drop:
        d.update(drop=s.drops,start=e.beats,step=0,tails=[],prints=[],side=0)
        if f.track and f.track.phrase:
            d["drop"]=max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.09))
    n=e.beats-d["start"]
    act=(d["drop"]+n//32)%4
    pair=(n//8)%2
    flip=(n//16)%2
    flood=max(float(f.pad["flood"].held),min(1.,max(0.,(10-s.since)/2)))
    go=max(s.drive,flood)
    d["bass"] += (e.rumble-d["bass"])*(1-np.exp(-b/.10))
    low=float(d["bass"])
    d["roll"]+=b*(.39+.65*low)
    if e.kick or s.drop:
        d["kick"]=0.
    # Low notes leave a sequence of pits. A kick between notes drives
    # existing water out in a second ring, away from the contact.
    stamp = h.note or (e.kick and d["last"]>.71)
    if s.drop or (stamp and d["last"]>.34):
        foot=WALKS[act][(d["step"]+2*flip)%4]
        r=(.46+.25*go+.16*low+.15*h.pitch)*f.knob["stride"]
        d["prints"]=d["prints"][-2:]+[[0.,foot,r]]
        if s.drop or (flood and pair):
            d["prints"].append([0.,foot^6,r*1.12])
        d["last"]=0.
        d["step"]+=1
    # Snare response changes from a little twitch to the full lash.
    # On the last return both tips end on the same rail.
    if s.drop or f.pad["whip"].pressed or (e.snap and d["snap"]>.84):
        route=2*flip+(d["side"]^pair)
        full=bool(s.drop or f.pad["whip"].pressed or (d["drop"] and go>.44))
        d["tails"]=d["tails"][-1:]+[[0.,route,full]]
        if full and (d["drop"]>=3 or (d["drop"]==2 and pair)):
            d["tails"].append([-.38 if d["drop"]==3 else -.12, route^1,True])
        d["snap"]=0.
        d["side"]^=1
    i=d["low"]
    surface=-.81+.34*low+.19*np.sin(d["shore"]-d["roll"])+.19*flood
    mud=surface-d["bank"]
    wash(rgb,i,c["silt"],(mud>0)*(d["clods"]<.64)*(.61+.46*go))
    wash(rgb,i,c["algae"],(np.abs(mud)<.064)*(.38+.38*low))
    # New pits displace old ones. Each has a void, a green lip, then
    # three rings of water progressing inward with a slight hesitation.
    duration=3.1+1.75*(1-go)
    for mark in d["prints"]:
        mark[0]+=b
        a,foot,size=mark
        if a>=duration:
            continue
        i,r=d["tracks"][foot]
        radius=size*(1-.61*np.exp(-a*7))+.13*low
        inside=radius-r
        level=min(1.,(duration-a)/1.34)*d["depth"][i]
        wet=min(1.,max(0.,(a-.14)*(.67+.55*go)))
        edge=np.abs(inside)<.101
        rgb[i[inside>0]] *= .14
        ring=inside/radius*3-.36*wet
        water=(inside>0)&(inside<radius*wet)&(ring-np.floor(ring)<.58)
        wash(rgb,i,c["tide"],water*level*(.50+.20*low+.12*flood))
        wash(rgb,i,c["algae"],edge*level*(.36+.48*np.exp(-a*.96)))
        if d["kick"]<.85:
            shock=np.abs(inside+1.18*d["kick"])
            wash(rgb,i,c["tide"],(shock<.135)*level*(.84-d["kick"])*go)
    d["prints"]=[p for p in d["prints"] if p[0]<duration]
    # In the lull only the end of the tail is moving. It winds up
    # one joint at a time as the next chorus approaches.
    line=np.zeros(len(rgb),np.float32)
    if s.calm>3 or s.togo<12:
        end=1.4+.49*np.sin(d["roll"])+.54*e.lift
        lash(d,line,2,end,.86+.35*e.lift,.54)
    for tail in d["tails"]:
        tail[0]+=b
        a,route,full=tail
        if a<0:
            continue
        length=f.knob["vertebrae"]
        if not full:
            lash(d,line,route,.25+1.47*min(1.,a*1.74),.94*length,max(0.,.64-a*.61))
            continue
        # Cock, snap round the outside, recoil two vertebrae. The
        # delayed pressure wave comes from the actual landing corner.
        step=.5*(np.floor(a*7)/7+a)
        head=.62+5.38*min(1.,step/1.04)**.85
        if a>1.04:
            head=6.-.35*np.sin(min(3.14,(a-1.04)*5))
        lash(d,line,route,head,(1.42+.36*flood)*length,min(1.,max(0.,(1.76-a)*1.55)))
        if a>1.19:
            i,r=d["tracks"][HOOKS[route][-1]]
            wave=np.abs(r-1.84*(a-1.19))
            wash(rgb,i,c["algae"],(wave<.17)*max(0.,1.92-a))
    d["tails"]=[q for q in d["tails"] if q[0]<2.02]
    dim=.18+.82*min(1.,max(0.,s.togo/8))
    rgb *= s.light*dim*(.86+.17*flood)
    i=np.flatnonzero(line>.01)
    rgb[i] *= (1-.91*line[i,None])
    rgb[i] += c["bone"]*line[i,None]*(.62+.055*flood)*s.hero_light
    np.minimum(rgb,.67,out=rgb)
    rgb *= min(1.,.24+3*f.energy)
