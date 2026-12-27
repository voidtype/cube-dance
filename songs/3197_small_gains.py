"""Small Gains. Seven plugs of steel in a slab of salt-and-pepper granite.
Each piano note seats another one. A black seam eats down the front posts a
sliver at a time. Kicks knock chunks loose beneath it, snares send a blue
shiver through the grain. On the next little tap the whole seam unzips,
exposing rose quartz. The two faces rock apart on the sub. Next time the
crystal cleaves upwards instead, then both fractures meet in the middle."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Small Gains", "artist": "Tokyo Prose", "bpm": 172.0, "seconds": 311}
SWATCHES = {"granite": "#778599", "steel": "#287dff", "ping": "#bcfaff",
            "quartz": "#ff327a", "facet": "#ffb8be"}
KNOBS = {"cleft": Knob(1., .45, 1.45), "grain": Knob(.37, .15, .75)}
PADS = {"tap": Pad("fire", "ping"), "split": Pad("fire", "quartz")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = cube.posts
    across = cube.rails & (abs(z)>abs(x))
    row = np.flatnonzero(across & (z>0) & (y>0))
    u = np.clip((x[row]+.83)*7/1.66, 0, 6.999)
    lane = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        lane[part] = cube.rng.uniform(-1,1)
    axis = np.where(post,y,np.where(across,x,z))
    return dict(score=Score(), hero=Hero("lead",295,535), row=row, plug=u.astype(int),
                taper=abs(u%1-.5)+.075*lane[row], x=x,y=y,z=z, post=post, axis=axis,
                stone=cube.rng.random(cube.n).astype(np.float32), lane=lane,
                tooth=(np.sin(axis*24+lane*1.6)+1)*.5,
                face=np.where(z>.72,1.,np.where(z<-.72,.38,.66)).astype(np.float32),
                blows=np.zeros(7,np.float32), step=-1, cut=0., age=99., tick=0.,
                kick=9., snap=9., hand=1, bass=0., pitch=.4, origin=0, fracture=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(step=-1,cut=0.,age=99.,tick=0.,kick=9.,snap=9.,bass=0.,origin=0,fracture=0,
                 hero=Hero("lead",295,535))
        v["blows"].fill(0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["tick"]+=b
    v["age"]+=b
    v["kick"]=0. if e.kick else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["hand"]*=-1
    if s.drop or f.pad["split"].pressed:
        v.update(age=0.,cut=0.,origin=e.beats,step=-1)
        v["fracture"]=s.drops
        if s.drop and f.track and f.track.phrase:
            parts=f.track.phrases
            v["fracture"]=sum(p.kind=="chorus" and (i==0 or parts[i-1].kind!="chorus")
                              for i,p in enumerate(parts) if p.time<=(f.track.elapsed or 0)+.2*s.span)
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.19))
    age=v["age"]
    fan=np.clip((12-age)/4,0,1)
    go=max(fan,s.drive)
    n=e.beats-v["origin"]
    act=(n//32+s.drops)%4
    reverse=n//16%2
    v["blows"]*=np.exp(-b/.62)
    if h.note or f.pad["tap"].pressed or age==0.:
        v["step"]=(v["step"]+1)%7
        v["pitch"]=h.pitch
        k=6-v["step"] if reverse else v["step"]
        v["blows"][k]=1.
        v["cut"]=min(.87,v["cut"]+.023+.014*h.pitch)
    if s.calm>6 and s.togo>24:
        v["cut"]*=np.exp(-b/24)
    x,y,z,post,u=(v[key] for key in ("x","y","z","post","axis"))
    front,lane,grain=v["face"],v["lane"],v["stone"]
    bass=v["bass"]
    # The crack grows across individual rods. A second fault changes the
    # direction of propagation, a third has two tips.
    down=(1-y)*.5
    if v["fracture"]%3==2:
        down=1-down
    elif s.drops and v["fracture"]%3==0:
        down=1-abs(y)
    edge=down+.035*lane+.02*v["tooth"]
    reveal=max(fan,go*min(1.,s.storm*1.5)) if age<96 else 0.
    opened=min(1.,age*1.42)*reveal
    cut=max(v["cut"],.85*e.lift)
    tip=opened if reveal>.4 else cut
    split=(edge<tip)&post
    # A bed of rock with coarse, stationary mineral flecks. The bass
    # shifts the weight onto alternating shoulders of the block.
    lean=np.sin(v["tick"]*np.pi/4)*(.15+.34*bass)
    if act==2:
        lean*=np.sign(z)
    rock=abs(u+lean*.46)<(.37+.18*bass+.07*go)
    stone=rock & (z>-.56) & (grain<f.knob["grain"]) & ~(split & (lane<.38))
    strength=(.36+.39*go+.14*bass)*(.5+.5*grain)*front
    body=stone*strength
    blue=np.zeros_like(x)
    rose=np.zeros_like(x)
    pale=np.zeros_like(x)
    # A kick opens two black gaps at the foot of the rock, with a bright
    # lip on each moving edge. The snare chips out a layer from one side.
    distance=abs(u)
    k=v["kick"]
    toe=.12+.63*min(1.,k*1.13)
    if n//8%2:
        toe=.87-toe
    foot=(y<-.78)&~post
    strike=(abs(distance-toe)<.13+.085*bass)*foot*max(0.,1-k/1.28)
    blue+=strike*(.42+.84*go)
    body*=1-.85*strike
    snap=v["snap"]
    if snap<1.32:
        plane=.72*y+.41*x*v["hand"]+.24*z
        chip=abs(plane-1.28+2.26*snap)
        blue+=(chip<.155)*(.3+.64*go)*min(1.,(1.32-snap)*3)
        pale+=(chip<.072)*go*.58
    # Negative space between the halves widens from the centre of each
    # rail. On the posts the newly cut faces hinge in opposite directions.
    gap=(.10+.49*bass+.08*np.sin(v["tick"]*1.57))*f.knob["cleft"]
    lip=abs(distance-gap-.08*lane)
    inside=(abs(y-x*lean)<.27+.18*bass+.06*fan)&split
    if act==3:
        inside=(abs(abs(y)-gap)<.24+.09*bass)&split
    if reveal>.02:
        jewel=inside | ((lip<.13+.045*fan)&~post)
        jewel &= (z>-.55)|(x*y>0)
        rose+=jewel*reveal*(.56+.44*v["tooth"]+.28*fan)
        pale+=jewel*(v["tooth"]>.79)*reveal*.56
        body*=1-.85*reveal*(distance<gap)
        rose+=((abs(edge-tip)<.128)&post)*fan
    else:
        blue+=((abs(edge-tip)<.082)&post)*(.66+.28*h.level)
    # Side lacing takes the stress in diagonal pairs.
    stressed=((x*y>0)==bool(n//8%2))&f.cube.diagonals
    blue+=stressed*(.28+.61*bass)*go
    rose+=(~stressed & f.cube.diagonals & (z>0))*fan*.76
    blue*=(z>-.7)|(x*y<0)
    for channel in range(3):
        rgb[:,channel]+=body*c["granite"][channel]+front*(
            blue*c["steel"][channel]+rose*c["quartz"][channel]+pale*c["facet"][channel])
    rgb*=s.light*(.27+.73*min(1.,max(0.,s.togo/8)))
    # Seven broad heads taper to a narrow bit. The struck one stays
    # nearly white while the previous tap cools to cobalt.
    i=v["row"]
    lit=v["blows"][v["plug"]]
    plug=v["taper"]<.215+.29*lit
    rgb[i]=plug[:,None]*(c["steel"]*(.32+.56*lit[:,None])
                         +c["ping"]*(lit[:,None]*(1.+.54*v["pitch"])))*s.hero_light
    rgb*=min(1.,.24+3.6*f.energy)
