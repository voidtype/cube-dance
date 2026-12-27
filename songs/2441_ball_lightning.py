"""Tango Del Fuego. Scarlet and tangerine ball lightning dance across the shutters.
Each accordion attack freezes a step and strikes an arc between the partners.
They glide apart in the quiet, then clasp at the top on the drop, dip down one
post and squeeze through a scorched keyhole. Next time the reflection leads
them back out of the floor. The kick stamps, the bass pumps the bellows and
the backbeat snaps the shutters open."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Tango Del Fuego", "artist": "Parov Stelar, Georgia Gibbs", "bpm": 124.0, "seconds": 183}
SWATCHES = {"scarlet": "#ff0312", "tangerine": "#ff7506", "arc": "#fff0b2",
            "lacquer": "#c00627", "coal": "#ff3000"}
KNOBS = {"stride": Knob(1., .45, 1.45), "voltage": Knob(1., .25, 1.65)}
PADS = {"dip": Pad("fire", "tangerine"), "swap": Pad("toggle", "scarlet")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Distance in half-edges, clockwise from the floor through the right post.
    u = np.where(abs(x)>abs(y), np.where(x>0,2+y,6-y),np.where(y>0,4-x,x))
    front = np.flatnonzero(z>.78)
    return dict(hero=Hero("stab",330,1030), score=Score(), x=x,y=y,z=z,
                front=front, u=u[front], grain=cube.rng.random(len(front)).astype(np.float32),
                thread=(z[front]>.97) | cube.diagonals[front], tick=0., fire=10., dip=20.,
                left=1, step=0., kick=8., snap=8., count=0, low=0., note=0, turn=0.,
                depth=np.where(z>.75,1.,np.where(z<-.8,.34,.68)).astype(np.float32),
                side=np.flatnonzero(cube.rails & (abs(x)>.8)),
                posts=np.flatnonzero(cube.posts), rail=np.flatnonzero(cube.rails & (abs(z)>.8)),
                corner=np.flatnonzero(cube.corners), diag=cube.diagonals)


def light(rgb,i,mask,tone):
    j=np.flatnonzero(mask>.012)
    if j.size:
        rgb[i[j]] += mask[j,None]*tone


def smooth(t):
    t=min(1.,max(0.,t))
    return t*t*(3-2*t)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",330,1030), tick=0., fire=10., dip=20., step=0.,
                 kick=8., snap=8., count=0, low=0., note=0, turn=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["tick"]+=b
    if s.drop or f.pad["dip"].pressed:
        v["dip"]=0.
        v["left"]=1 if s.drops%2 else -1
        v["count"]=0
    else:
        v["dip"]+=b
        if e.beat:
            v["count"]+=1
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["fire"]+=b
    if h.note:
        v["fire"]=0.
        v["note"]+=1
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.13))
    n,t,k,a,d=v["count"],v["tick"],v["kick"],v["snap"],v["dip"]
    big=smooth((10-d)/2)
    go=max(big,s.drive)
    low=v["low"]
    flare=np.exp(-v["fire"]/.38)
    # Quick-quick-slow with a hard stop on each chord. The pair changes
    # leader every two bars and trades places in a turn every fourth bar.
    sign=(-1 if n//8%2 else 1)*(-1 if f.reverse else 1)
    if not f.freeze:
        v["step"]+=b*(.23+go*(.72+.64*(n%4<2)))*smooth(v["fire"]/.25)*f.knob["stride"]
    v["turn"]+=(sign-v["turn"])*(1-np.exp(-b/.55))
    q=v["step"]
    centre=(2+2*(s.scene%3)+1.74*np.sin(q*.74)) if n//16%2 else 4+2.55*np.sin(q*.51)
    sep=(1.28+.82*np.cos(q*1.48)+.36*h.pitch)*v["turn"]
    if s.calm>4:
        centre=4+1.45*np.sin(q)
        sep=2.25+.7*np.cos(t*.34)
    if d<8:
        # Close, fall in one sweep, disappear through the lock, rebound.
        side=v["left"]
        pivot=4-side*(.90+2.1*smooth((d-.65)/1.8))
        pivot+=side*2.95*smooth((d-3.1)/2.2)
        if side<0:
            pivot=-1.-2.0*smooth((d-.3)/1.45)+2.0*smooth((d-1.8)/1.3)+1.65*smooth((d-3.1)/2.2)
        opening=smooth((d-5.25)/2.75)
        centre=pivot+((centre-pivot+4)%8-4)*opening
        sep=side*(.27+.35*np.sin(np.pi*d)*min(1.,d/3))*(1-opening)+sep*opening
    x,y,z,depth=v["x"],v["y"],v["z"],v["depth"]
    # An accordion on both posts. Folds stretch apart from the waist
    # under bass pressure. The back row folds in the opposite direction.
    i=v["posts"]
    pleat=(y[i]-.22*x[i]*np.sin(.82*t))*(3.3-1.62*low)+.22*z[i]*np.cos(q)
    gap=abs(pleat-np.rint(pleat))
    weight=(.20+.44*go+.36*big)*np.where(z[i]>0,1.,.2*go)
    light(rgb,i,(gap<.10+.12*low)*weight,c["lacquer"])
    light(rgb,i,(gap<.052)*weight*(.46+.60*low),c["tangerine"])
    # A shoe stamps and slides across the floor. The opposite shutter
    # slams back across the lintel on the snare.
    i=v["rail"]
    shoe=abs(x[i]-(1 if n%2 else -1)*(.68-1.32*min(1.,k*1.65)))
    cut=abs(x[i]*sign+.7-1.4*min(1.,a*1.65))
    power=depth[i]*(.15+.52*go+.20*big)
    light(rgb,i,(y[i]<0)*(shoe<.32)*power*max(0.,1-k),c["tangerine"])
    light(rgb,i,(y[i]>0)*(cut<.32)*power*max(0.,1-a),c["arc"])
    i=v["side"]
    fan=np.where(y[i]>0,a,k)
    blade=abs(z[i]-.83+1.9*np.minimum(1.,fan*1.32))
    light(rgb,i,(blade<.30)*np.clip(1.23-fan,0,1)*(.27+.75*go),c["coal"])
    slat=abs(z[i]*3.1+.24*np.sin(q)-np.rint(z[i]*3.1+.24*np.sin(q)))
    light(rgb,i,(slat<.10+.04*low)*(x[i]*sign>0)*(.06+.36*go+.43*big),c["scarlet"])
    i=v["corner"]
    hit=np.where(y[i]>0,e.crack,e.thump)
    lit=v["diag"][i] & ((x[i]*y[i]*sign>0) | (hit>.4))
    light(rgb,i,lit*depth[i]*(.06+.26*go+.4*hit+.42*big),c["scarlet"])
    # The singe spreads from one exit in all three directions.
    if d<11:
        dist=np.sqrt((x-v["left"])**2+(y+1)**2+(z-1)**2)
        r=.32+.85*smooth((d-2.2)/2.8)
        j=np.flatnonzero((dist<r)&(dist>.16)&(d>1.6))
        light(rgb,j,(.45+.45*np.cos(17*dist[j]-4*d)**2)*smooth((11-d)/5),c["coal"])
    rgb*=s.light*(.25+.75*smooth(s.togo/8))*(1-.23*flare)
    i,u=v["front"],v["u"]
    dist=(u-centre+4)%8-4
    spark=(.15+.85*v["grain"])*v["thread"]*(v["grain"]>.45)
    volts=(.19+.84*flare+.19*h.level+.35*big)*f.knob["voltage"]
    light(rgb,i,(abs(dist)<abs(sep))*spark*volts*s.hero_light,c["arc"])
    if big:
        # Brass afterimage on the perimeter, with two black breaks.
        border=abs((dist+2)%4-2)
        light(rgb,i,(border<.98)*big*(.40+.19*e.thump),c["coal"])
    # Cut black around each ball so even a lit shutter cannot swallow it.
    isolation=np.abs(abs(dist)-abs(sep))
    rgb[i]*=np.clip((isolation-.54)*10,0,1)[:,None]
    for leader,tone in ((1,"scarlet"),(-1,"tangerine")):
        delta=(dist-leader*sep+4)%8-4
        size=(.21+.11*flare+.06*h.level+.075*big)*f.size
        hot=np.clip((size-abs(delta))*19,0,1)
        halo=np.clip(1-abs(delta)/(.5+.15*go+.10*big),0,1)
        colour=c[tone] if not f.pad["swap"].active else c["tangerine" if leader==1 else "scarlet"]
        light(rgb,i,(.49*halo+.79*hot)*s.hero_light,colour)
        light(rgb,i,(abs(delta)<size*.48)*(.46+.51*flare+.22*big)*s.hero_light,
              c["arc"] if leader<0 else c["scarlet"])
    rgb*=min(1.,.20+3*f.energy)
