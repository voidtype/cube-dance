"""Transform, with the lid off. A kick moves a slug of copper through three
heavy turns. The other side of the iron square spits it back as narrow violet
needles, with each synth attack changing the turns ratio. Bass pulls the core
apart. The windings swap live on the drop and the clap arcs across the break.
The coils then split, wind in opposition and short out in pairs down the sides."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Pad, Knob

API = 1
SONG = {"title": "Transform", "artist": "G Jones", "bpm": 124.0, "seconds": 177}
SWATCHES = {"iron":"#56617a", "copper":"#ff5500", "amber":"#ffb820",
            "ion":"#6005ff", "arc":"#eac5ff"}
KNOBS = {"ratio":Knob(1.,.48,1.6), "current":Knob(1.,.35,1.65)}
PADS = {"invert":Pad("toggle","copper"), "short":Pad("fire","arc")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    # Phase of a strip around the four rods of its beam.
    turn=np.arctan2(abs(z)-.90,abs(x)-.90)/(2*np.pi)
    leads=np.flatnonzero(cube.rails & (z>.8))
    jacks=np.flatnonzero(cube.corners & (z>0))
    side=np.flatnonzero(cube.rails & (abs(x)>.78))
    # Ordered distances for a discharge from either end of the input coil.
    frame=np.flatnonzero(z>.78)
    a,b=x[frame],y[frame]
    u=np.where(abs(b)>abs(a),np.where(b>0,2+a,6-a),np.where(a>0,4-b,b))
    posts=np.flatnonzero(cube.posts)
    return dict(score=Score(),hero=Hero("lead",330,1020),x=x,y=y,z=z,
                post=posts,phase=turn[posts],leads=leads,jacks=jacks,side=side,
                frame=frame,u=u,outer=(z[frame]>.96),grain=cube.rng.random(cube.n).astype(np.float32),
                pulse=9.,snap=9.,tone=9.,freq=11.,heat=0.,t=0.,surge=99.,start=0,
                count=0,polarity=1,spin=0.,pitch=.5)


def line(rgb,i,col,w):
    ids=np.flatnonzero(w>.006)
    rgb[i[ids]] += col*w[ids,None]


def winding(u,width):
    return np.clip((width-abs(u-np.rint(u)))*26+.45,0,1)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",330,1020),pulse=9.,snap=9.,tone=9.,heat=0.,
                 surge=99.,start=0,count=0,spin=0.,polarity=1)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    v["t"]+=dt
    v["tone"]+=dt
    v["surge"]+=dt
    if s.drop:
        v.update(start=e.beats,count=0)
    if s.drop or f.pad["short"].pressed:
        v["surge"]=0.
    v["pulse"]=0. if e.kick or s.drop else v["pulse"]+dt
    v["snap"]=0. if e.snap or s.drop else v["snap"]+dt
    if e.snap:
        v["polarity"]*=-1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["tone"]>.28):
        v.update(tone=0.,freq=8+round(10*h.pitch),pitch=h.pitch,count=v["count"]+1)
    v["heat"]+=(e.rumble-v["heat"])*(1-np.exp(-dt/.11))
    heat=v["heat"]
    n=e.beats-v["start"]
    act=s.scene%4
    swap=bool(s.drops) ^ bool(n//16%2 and s.drops) ^ f.pad["invert"].active
    sense=-1 if swap else 1
    flow=1 if n//8%2==0 else -1
    split=act in (1,3) and s.drops
    age=v["surge"]
    hot=min(1.,max(0.,(10-age)/2))
    drive=max(s.drive,hot)
    pressure=f.knob["current"]
    quiet=min(1.,max(0.,(10-s.togo)/9))
    k,snap,tone=v["pulse"],v["snap"],v["tone"]
    music=max(.65*h.level,np.exp(-tone/.4))
    v["spin"]+=flow*dt*(.14+.66*heat+.36*drive)
    # The outer iron square bends in steps. The faster the bass moves,
    # the further the gaps between its plates lurch out of line.
    i=v["frame"]
    u=v["u"]
    hum=winding(u*(1.5 if act!=2 else 2.5)+v["spin"]*.3,.32)
    line(rgb,i,c["iron"],hum*v["outer"]*(.45+.28*heat))
    i=v["post"]
    y,x,z=v["y"][i],v["x"][i],v["z"][i]
    front=z>0
    primary=x*sense<0
    if split:
        primary=primary^(y>0)
    along=flow*y
    if act==2:
        along=2*abs(y)-.78
    angle=v["phase"]
    # Wide input turns tighten on the kick, with an amber slug going up
    # inside them. The back coil becomes live on sustained bass.
    cable=along*(1.95+.26*heat)+angle-.22*v["spin"]-.13*e.thump
    copper=winding(cable,.235+.062*heat)
    back=(.06+.34*drive*(act in (1,2))+.47*hot)
    weight=np.where(front,1.,back)*(.61+.39*drive)
    line(rgb,i,c["copper"],primary*copper*weight*(.7+.45*heat))
    gap=along+.82-1.68*min(1.,k/.82)**.73
    slug=np.clip((.255*pressure-abs(gap))*19,0,1)*max(0.,1-k*.93)
    line(rgb,i,c["amber"],primary*slug*weight*1.2)
    # Discrete output turns. Every pitched attack jumps the tap to another
    # turn and ejects a group of short needles in the opposite direction.
    turns=v["freq"]*f.knob["ratio"]
    fine=(along+.84)*turns*.59-angle+v["spin"]*.5
    thread=winding(fine,.143+.04*drive)
    line(rgb,i,c["ion"],(~primary)*thread*weight*(.76+.39*music))
    tap=1.32*v["pitch"]-.66
    direction=(-1 if v["count"]%2 else 1)
    distance=direction*(along-tap)+tone*2.15
    train=winding(distance*2.65,.17)*(abs(distance)<.51)
    answer=winding((along+k*3.6)*1.75,.14)*(k<.9)
    needle=np.maximum(train*music,answer*.59*drive)
    line(rgb,i,c["arc"],(~primary)*needle*weight*pressure*.82)
    # Bass opens a gap in the yoke. High hats pick out the taps inside it.
    i=v["leads"]
    a=v["x"][i]*sense
    b=v["y"][i]
    jaw=.14+.49*heat*pressure
    # An asymmetric air gap. Bass pushes one long tongue through the
    # lower rail. The return across the roof is a stack of fine plates.
    notch=abs(a+.5-jaw*1.28)
    if act==2:
        b=-b
    pegs=winding(a*5,.105)
    hat=min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*4.5)
    tongue=(b<0)*(notch<.16+.24*heat)
    line(rgb,i,c["copper"],tongue*(.42+.53*drive))
    line(rgb,i,c["amber"],(b<0)*(notch<.056)*e.thump)
    iron=winding(a*(3.2+2.8*heat)+.25,.22)
    line(rgb,i,c["iron"],(b>0)*iron*(.52+.34*drive))
    line(rgb,i,c["ion"],(b>0)*iron*(a>jaw-.37)*(.48+.46*music))
    line(rgb,i,c["arc"],pegs*(notch>.16)*hat)
    # Laminations at the terminals take the kick and clap in opposition.
    i=v["jacks"]
    wound=(v["x"][i]*sense<0)
    terminal=(v["y"][i]*flow>0)^f.cube.diagonals[i]
    line(rgb,i,c["copper"],wound*terminal*(.08+.71*e.thump+.27*hot))
    line(rgb,i,c["ion"],(~wound)*(~terminal)*(.08+.74*e.crack+.35*hot))
    # A discharge jumps the gap from the high-voltage side. Its two
    # forks follow different rods until they meet the opposite winding.
    i=v["frame"]
    origin=0 if swap else 4
    d=abs((v["u"]-origin+4)%8-4)
    if act==3:
        d=4-d
    if snap<1.08:
        gap=d-3.98*min(1.,snap/.91)**.82
        fork=abs(gap+.17*v["outer"]+.09*np.sin(v["u"]*15))
        bright=max(0.,1-snap*.9)*(.42+.56*drive)
        line(rgb,i,c["ion"],(fork<.36)*bright)
        line(rgb,i,c["arc"],(fork<.13)*(v["y"][i]*v["polarity"]>0)*bright)

    if hot or (drive>.45 and s.drops and act!=0):
        i=v["side"]
        z=v["z"][i]
        folding=abs(z-.66*np.sin(v["spin"]*1.96+v["x"][i]*flow))
        line(rgb,i,c["ion"],(folding<.19)*(.42*drive+.52*hot))
        line(rgb,i,c["arc"],(folding<.061)*max(hot,music)*drive)
    if hot:
        i=v["frame"]
        # The old core tears at two opposite corners. Each half rebounds
        # down a side and knots up into a zigzag on the next kick.
        buckle=abs(d-2)+.19*np.sin(12*v["u"]+age*3)
        rim=abs(buckle-1.86*abs(np.cos(np.pi*age*.5)))
        line(rgb,i,c["ion"],(rim<.46)*hot)
        line(rgb,i,c["arc"],(rim<.18)*hot*(.27+.64*(v["grain"][i]>.52)))
    rgb *= s.light*(1-.86*quiet)
    i=v["post"]
    contact=(abs(along-tap)<.082+.065*h.level)&(~primary)&front
    line(rgb,i,c["arc"],contact*(.48+.69*music)*s.hero_light)
    rgb *= min(1.,.16+3.7*f.energy)
