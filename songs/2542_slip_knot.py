"""Dirty Love in half steps. The two leopard slugs trade places on either
side of a pearl cord, tightening into a knot as Talay sings. Each syllable
tugs a bead along the silk. The knot comes undone in blue petals, first
from the floor, then hanging from the roof, then in crossing pairs. On the
house beat the petals cup and spill and the spots run backwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Dirty Love - DJ S.K.T Remix", "artist":"Wilkinson, Talay Riley, DJ S.K.T",
        "bpm":125.0, "seconds":309}
SWATCHES = {"silk":"#eedaff","skin":"#ff296d","belly":"#ff8274",
            "petal":"#072dff","dew":"#06c5ff","vein":"#5120c8"}
KNOBS = {"coil":Knob(1,.35,1.7), "spread":Knob(1,.6,1.45)}
PADS = {"tug":Pad("fire","silk"), "unfurl":Pad("hold","dew")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front=np.flatnonzero(z>.75)
    post=np.flatnonzero(cube.posts & (z>0))
    # Each truss rod has a different angle round the cord.
    theta=np.arctan2(z[post]-.91, np.abs(x[post])-.91)
    roof=np.flatnonzero(cube.rails & (y>0) & (z>.75))
    floor=np.flatnonzero(cube.rails & (y<0) & (z>.75))
    wings=np.flatnonzero(np.abs(z)<=.75)
    gap=np.stack((1-np.abs(x),1-np.abs(y),1-np.abs(z)))
    axis=gap.argmax(0)
    r=gap.max(0)
    return dict(hero=Hero("lead",350,940),score=Score(), x=x, y=y, z=z,
                post=post, theta=theta, roof=roof, floor=floor, wings=wings,
                front=front, r=r, axis=axis, diag=cube.diagonals,
                rim=np.flatnonzero((z>.75)|((z>-.68)&(axis==2))|cube.posts),
                clock=0., turn=0., start=0, hit=9., clap=9., calls=[], swap=1,
                flower=0., low=0., height=.54, knot=0., tug=0., show=0)


def tint(rgb,i,col,a):
    j=np.flatnonzero(a>.01)
    rgb[i[j]]+=a[j,None]*col


def render(f,rgb):
    v,c=f.state,f.colour
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if f.discontinuity:
        v.update(clock=0.,turn=0.,calls=[],hit=9.,clap=9.,low=0.,flower=0.,tug=0.,start=0,show=0)
    if s.drop:
        v.update(start=e.beats,turn=0.,flower=1.,show=s.drops)
        if f.track and f.track.phrase:
            v["show"]=max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                     for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15))
    n=e.beats-v["start"]
    act=(s.scene+v["show"])%4
    side=1-2*(n//8%2)
    duet=n//16%2
    v["clock"]+=b
    t=v["clock"]
    v["hit"]=0. if e.kick or s.drop else v["hit"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    k,cl=v["hit"],v["clap"]
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.085))
    low=v["low"]
    burst=min(1.,max(0.,(10-s.since)/2))
    opened=max(burst,float(f.pad["unfurl"].held),
               min(1.,max(0.,(s.storm-.44)*2.1)) if s.drops else 0.)
    v["flower"]+=(opened-v["flower"])*(1-np.exp(-b/.85))
    flower=v["flower"]
    go=max(burst,s.drive)
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else t%1
    hat=max(0.,1-5*abs(phase-.5))*min(1.,e.air*3)
    if h.note or f.pad["tug"].pressed:
        v["swap"]*=-1
        v["calls"]=v["calls"][-1:]+[[0.,v["swap"],.82+.45*h.pitch]]
        v["tug"]=1.
    v["tug"]*=np.exp(-b/.48)
    tug=v["tug"]
    tighten=max(e.lift,h.held)
    v["knot"]+=(tighten-v["knot"])*(1-np.exp(-b/1.7))
    coil=v["knot"]
    v["turn"]+=b*(.45+go*.85+low*1.3+2.7*tug)*v["swap"] if duet else b*(.48+1.43*go+2.2*low)
    target=(.48*np.cos(.19635*t)-.03)*(1-coil)-.37*coil+.19*tug
    v["height"]+=(target-v["height"])*(1-np.exp(-b/.35))

    # Two spotted backs actually wrap the rods. A bass note stretches
    # the foot while the other end holds fast. The cord stays on one rod.
    i=v["post"]
    y=v["y"][i]
    hand=np.sign(v["x"][i])
    twist=(y-v["height"])*(6+5*coil)*f.knob["coil"]+hand*v["turn"]+v["theta"]
    face=np.cos(twist)
    centre=v["height"]+.27*hand*np.sin(.79*t)*(1-coil)
    dy=y-centre
    foot=.38+.34*low+.14*tug
    body=(dy<.35)&(dy>-foot)
    spots=np.cos(24*dy+2*v["theta"]+hand*v["turn"]*.5)>.56
    power=(1-.58*flower)*(.76+.22*go)
    tint(rgb,i,c["skin"],body*(face>-.23)*(~spots)*power)
    tint(rgb,i,c["belly"],body*(face<-.36)*(~spots)*power*.88)
    tint(rgb,i,c["silk"],(dy>.21)*(v["z"][i]>.94)*(.33+.19*np.sin(9*y-2*t)+.14*h.level))
    tint(rgb,i,c["silk"],(abs(dy+foot)<.057)*(face>0)*(.5+.55*tug))
    # Draw the cord in from each corner on the clap. Two pools of
    # reflected pink skid apart on the kick, leaving broken silver rims.
    i=v["roof"]
    x=v["x"][i]
    d=np.abs(x)
    bend=np.abs(d-.87+1.52*min(.62,cl))
    tint(rgb,i,c["silk"],(bend<.22)*max(0.,1-cl)*(.6+.35*go))
    tint(rgb,i,c["vein"],(d>.24+.17*np.cos(t))*(v["y"][i]>.91)*(.58+.32*h.level))
    i=v["floor"]
    d=np.abs(v["x"][i]-.15*np.sin(t*.77))
    pool=np.abs(d-.12-.67*min(1.,k*1.5))
    tint(rgb,i,c["skin"],(pool<.17+.22*low)*(.35+.65*go))
    tint(rgb,i,c["silk"],(np.abs(pool-.18)<.048)*e.thump)
    i=v["wings"]
    z=v["z"][i]
    beads=np.cos(14*z+v["turn"]+np.sign(v["x"][i])*2)>.35
    tint(rgb,i,c["dew"],beads*hat*.84)
    tint(rgb,i,c["vein"],(v["y"][i]<0)*(np.abs(z-.67+1.72*k)<.29)*go)

    # The knot splits at the corners. Each petal has three lobes with
    # a clear blue blade, a black throat and a thin turquoise outer lip.
    if flower>.035:
        rgb*=1-.64*flower
        i=v["rim"]
        r,axis=v["r"][i],v["axis"][i]
        u,w=np.sign(v["x"][i]),np.sign(v["y"][i])
        if v["show"]==1:
            first=w<0
        elif v["show"]==2:
            first=w>0
        else:
            first=u*w==side
        if n>=8:
            first=(u*w==side) if act in (0,2) else (w==side)
            if duet:
                first=u==side
        roll=v["turn"]*.59*(u if act%2 else w)+axis*2.094
        length=(.47+.23*np.cos(roll)+.24*low+.2*e.thump)*f.knob["spread"]
        length*=np.where(first,1.,.28 if burst else .21)
        if s.since<1.3:
            length*=.55+.75*min(1.,s.since*1.55)
        far=v["z"][i]<-.72
        petal=(r<length)&(r>.13)&(~far | first)
        power=flower*np.where(far,.36,1.1)*(.74+.26*burst)
        rgb[i[petal]]*=.21
        tint(rgb,i,c["petal"],petal*power)
        tint(rgb,i,c["dew"],(np.abs(r-length)<.06)*(r>.155)*power)
        tint(rgb,i,c["vein"],v["diag"][i]*first*power)
    rgb*=s.light*(.19+.81*min(1.,s.togo/8))*(1+.20*burst)
    # Voice beads pull opposite strands in turn, crossing the crown
    # before descending. They leave a short violet track in the silk.
    for bead in v["calls"]:
        bead[0]+=b*bead[2]
        age,hand,_=bead
        if age>1.7:
            continue
        i=v["front"]
        x,y=v["x"][i]*hand,v["y"][i]
        trail=1.93*age-np.where(y>.78,.87-x,1.74+.82-y)
        lit=(x<-.69)|(y>.78)
        rgb[i[lit & (np.abs(trail)<.235)]]*=.13
        tint(rgb,i,c["vein"],(trail>.14)*(trail<.53)*lit*s.hero_light)
        tint(rgb,i,c["silk"],(np.abs(trail)<.128)*lit*s.hero_light*(.8+.4*h.level))
    rgb*=min(1.,.19+3*f.energy)
