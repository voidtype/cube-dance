"""Beneath The Skies. A coral transmission climbs a mast, skips off a
lilac ionosphere and lands at the opposite foot of the frame. The higher
the layer, the longer the skip. A second voice answers from the far shore.
On the drop all eight receivers catch the call. The sky undulates in
concentric rings. Next time the two rays cross overhead and the rings
collapse towards the receivers, leaving a violet tide in their wake."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Beneath The Skies", "artist": "Technimatic", "bpm": 175.0, "seconds": 312}
SWATCHES = {"ray":"#ff3854","lilac":"#b279ff","night":"#4b17db","pearl":"#ffdbcd"}
KNOBS = {"skip":Knob(1,.45,1.8), "tide":Knob(1,.2,1.65)}
PADS = {"send":Pad("fire","ray"), "echo":Pad("toggle","lilac")}


def setup(cube):
    g=Place(cube)
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # Unroll the front arch. Ease the corners using the angular coordinate
    # so a ray traverses the lacing as well as the straight strips.
    arch=np.flatnonzero((z>.79)&(cube.posts|cube.corners|(y>.81)))
    u=(2.3562-np.arctan2(y[arch],x[arch]))*(2/np.pi)
    u=np.where(u>3.5,u-4,u)
    # Lower left is -135 degrees, upper left 135 degrees.
    u=(u+1)%4
    u[u>3.5]-=4
    posts=np.flatnonzero(cube.posts)
    roof=np.flatnonzero((y>.78)&~cube.posts)
    sea=np.flatnonzero((y<-.78)&~cube.posts)
    return dict(score=Score(),hero=Hero("voice",295,1210),arch=arch,u=u,
                posts=posts, up=g.up[posts], bank=np.sign(x[posts]), outer=z[posts]>.78,
                roof=roof, radius=np.hypot(x[roof]+.21,z[roof]-1), wind=x[roof]*2+z[roof],
                sky=np.where(z[roof]>.78,1.,.22).astype(np.float32),
                sea=sea,d=np.hypot(x[sea],z[sea]-1), near=z[sea]>.72,
                range=g.gaps.min(axis=1).astype(np.float32), which=g.near,
                cross=cube.diagonals, clock=0., height=.31, age=8., snap=8., pitch=.4,
                direction=1, notes=[], rings=np.full(8,10.), kick=8., bass=0., start=0, count=0)


def tint(rgb,i,c,a):
    j=np.flatnonzero(a>.012)
    if j.size:
        p=i[j]
        v=a[j].astype(np.float32,copy=False)
        for k in range(3):
            rgb[p,k]+=v*c[k]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(notes=[],age=8.,snap=8.,kick=8.,start=0,count=0,bass=0.,height=.31,
                 hero=Hero("voice",295,1210))
        v["rings"][:]=10
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,count=s.drops,notes=[])
        if f.track and f.track.phrase:
            v["count"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                         for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n=e.beats-v["start"]
    second=v["count"]>=2
    flood=min(1.,max(0.,(11-s.since)/2))
    go=max(s.drive,flood)
    v["clock"]+=b
    t=v["clock"]
    v["age"]+=b
    v["snap"]=0. if e.snap or s.drop else v["snap"]+b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    k,r=v["kick"],v["snap"]
    v["bass"]+=(min(1.,1.5*e.rumble)-v["bass"])*(1-np.exp(-b/.26))
    bass=v["bass"]
    hgt=.43+.36*h.held+.16*np.sin(.112*t)
    if s.togo<48:
        hgt=.98-.51*s.togo/48
    if flood:
        hgt=.9
    v["height"]+=(hgt-v["height"])*(1-np.exp(-b/2))
    night=v["height"]
    v["rings"]+=b
    if e.snap:
        v["rings"][[3,5] if v["direction"]==1 else [7,1]]=0
    if s.drop:
        v["rings"][:]=0
    elif flood and e.beat and n%2==0:
        v["rings"][(np.arange(8)+n//2)%2==0]=0
    # The call and its reply. Once a note leaves the aerial it travels
    # independently, at the speed and pitch it had at launch.
    if h.note or s.drop or f.pad["send"].pressed or (h.on and abs(h.pitch-v["pitch"])>.19 and v["age"]>.34):
        v.update(direction=-v["direction"],age=0.,pitch=h.pitch)
        v["notes"].append([v["direction"],-.035,1.12+.84*night+.41*h.pitch,False])
        if second and flood or f.pad["echo"].active or (go>.55 and n//16%2):
            v["notes"].append([-v["direction"],-.08,1.54+.63*night,False])
        v["notes"]=v["notes"][-4:]
    # The sea at night. Every kick parts the reflection in two. The
    # reflected sky reaches further across the water on deep notes.
    i,d=v["sea"],v["d"]
    depth=np.where(v["near"],1.,.08+.16*go)
    swell=.37+.31*np.sin(4*d-.92*t)+.73*bass
    ripple=np.clip(1.35-abs(d-1.72*k)*3.5,0,1)
    if s.scene%3==1:
        ripple=np.clip(1.35-abs(d-1.37+1.67*k)*3.5,0,1)
    tint(rgb,i,c["night"],np.clip(1.3-abs(swell-d)*3.7,0,1)*depth*(.28+.55*go))
    tint(rgb,i,c["ray"],ripple*depth*(.25+.77*go))
    # Bass bends the reflecting layer. The line doubles back between
    # receivers, alternately in phase and half a wave apart.
    i,y=v["posts"],v["up"]
    bend=v["bank"]*(.11 if n//8%2 else .24)
    curve=night+.11*np.sin(t*.56+bend*5)-.27*bass*f.knob["tide"]
    wave=y-curve+bend*np.sin(.85*t)
    shore=np.where(v["outer"],1.,.10+.25*go)
    glow=np.clip(1-abs(wave)/(.11+.14*bass),0,1)
    tint(rgb,i,c["night"],glow*shore*(.6+.44*go))
    tint(rgb,i,c["lilac"],np.clip(1-abs(wave)*12,0,1)*shore*(.44+.5*go))
    # A snare excites the sky. The drop sends ripples the full width
    # of the roof, curling back from the far side on the second pass.
    i,d=v["roof"],v["radius"]
    radius=d+.17*np.sin(v["wind"]*2+.82*t)
    if second:
        radius=2.25-radius
    shock=np.clip(1.22-abs(radius-1.96*r)*3.15,0,1)
    phase=radius*5.4-t*(1.7+go*.9)
    cloud=np.maximum(0,np.sin(phase))**2
    tint(rgb,i,c["night"],cloud*v["sky"]*(.28+.41*go))
    tint(rgb,i,c["lilac"],np.maximum(shock,cloud*flood)*v["sky"]*(.22+.47*go))
    # Eight receivers. A scarlet point of contact and a spreading halo
    # with a hole in its centre, along all three arms of the corner.
    a=v["rings"][v["which"]]
    d=v["range"]
    radius=.09+.39*a
    if second:
        radius=np.where(a<1.2,.49-.34*a,radius)
    halo=np.clip(1.24-abs(d-radius)*13,0,1)*np.clip(1.48-a,0,1)
    rgb+=(halo*(.17+.23*go+.13*flood))[:,None]*c["lilac"]
    pin=(a<.89)&v["cross"]
    rgb[pin]+=c["ray"]*(.36+.45*go)
    rgb*=s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*(1-.24*h.shine)
    # A thin hot core with a much longer coral tail. Crossing signals
    # share a single peak so the whites stay local to the heads.
    i,u=v["arch"],v["u"]
    hot=np.zeros_like(u)
    trail=np.zeros_like(u)
    for ray in v["notes"]:
        sign,old,span,done=ray
        x=ray[1]=old+b*3*f.knob["skip"]/span
        if x>=2.90 and not done:
            v["rings"][5 if sign>0 else 1]=0.
            ray[3]=True
        dist=x-(u if sign>0 else 3-u)
        np.maximum(hot,np.clip(1.4-abs(dist)*15,0,1),out=hot)
        np.maximum(trail,np.clip(1-dist/(.31+.22*go),0,1)*(dist>=0),out=trail)
    v["notes"]=[ray for ray in v["notes"] if ray[1]<3.9]
    mast=np.clip(1.1-abs(u-.19-.34*h.level)*3.8,0,1)
    # Carve a dark gap ahead of the pulse to separate it from the sky.
    window=np.maximum(hot,trail)
    rgb[i]*=(1-.85*window[:,None])
    tint(rgb,i,c["ray"],np.maximum(mast*.82,trail)*s.hero_light)
    tint(rgb,i,c["pearl"],hot*s.hero_light*(.66+.27*h.level))
    rgb*=min(1.,.21+4*f.energy)
