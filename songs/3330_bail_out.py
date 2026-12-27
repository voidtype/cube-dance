"""Needed To Go. A pair of yellow and black ejection handles rattles in a cockpit.
Each pitched stab tugs one against its spring. The kick rams the seat from below,
bass winds up the belts and the clap blows canopy bolts out to either side.
The drop fires the seat up both front runners, trailing blue shock diamonds.
Next time the navigator goes first. In freefall the belts whip loose, then wind
back onto their drums in the break, leaving two handles swinging in the dark."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Needed To Go", "artist": "Cyberpunkers", "bpm": 130.0, "seconds": 302}
SWATCHES = {"grip":"#ffbc00", "belt":"#ff5100", "jet":"#007bff", "gas":"#4bdfff", "tip":"#fff5b0"}
KNOBS = {"pull": Knob(1,.4,1.5), "thrust": Knob(1,.35,1.6)}
PADS = {"eject": Pad("fire","gas"), "tandem": Pad("toggle","grip")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    side = np.abs(x) > np.abs(z)
    # Continue up the post from a short foot on the front sill, then bend
    # over the lintel. A handle can travel right around each of those bends.
    r = np.abs(x)
    u = np.where(cube.rails & ~side, np.sign(y)*(1.85-r), y)
    arm = np.flatnonzero((z>.76) & (np.abs(u)<1.68))
    return dict(score=Score(), hero=Hero("lead",480,960), u=u[arm], arm=arm,
                right=(x[arm]>0).astype(int), lane=(z[arm]>.92),
                roof=np.flatnonzero(cube.rails & (y>0)), feet=np.flatnonzero(cube.rails & (y<0)),
                post=np.flatnonzero(cube.posts), corner=np.flatnonzero(cube.corners),
                d=np.where(side,z,x), x=x, y=y, z=z, side=side, diag=cube.diagonals,
                grip=np.zeros(2), pitch=.5, hand=0, note=9., flight=99., tick=0.,
                kick=9., snap=9., turn=1, wind=0., origin=0, stage=0)


def put(rgb,i,tone,power):
    lit=np.flatnonzero(power>.008)
    rgb[i[lit]] += power[lit,None]*tone


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(note=9.,flight=99.,kick=9.,snap=9.,wind=0.,origin=0,stage=0,hero=Hero("lead",480,960))
        v["grip"][:]=0
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop or f.pad["eject"].pressed:
        v.update(flight=0.,origin=e.beats,stage=v["stage"]+1)
    else:
        v["flight"]+=b
    age=v["flight"]
    n=e.beats-v["origin"]
    stagger=(v["stage"]%2==0) ^ f.pad["tandem"].active
    act=(s.scene+max(0,v["stage"]-1))%3
    flip=n//8%2
    double=n//16%2
    blast=min(1.,max(0.,10-age))
    drive=max(s.drive,blast)
    flying=age<10 or (s.storm>.65 and s.drops>0)
    v["tick"]+=b
    t=v["tick"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["turn"]*=-1
    k,a=v["kick"],v["snap"]
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.26):
        v.update(note=0.,hand=1-v["hand"],pitch=h.pitch)
    v["grip"]*=np.exp(-b/.42)
    v["grip"][v["hand"]]=max(v["grip"][v["hand"]],np.exp(-v["note"]/.37),.65*h.level)
    v["wind"]+=b*(.16+drive*(.38+1.35*e.rumble))*f.knob["thrust"]
    # The little roof charges split apart. The side rails take the bolts
    # backwards as the lid comes off, in pairs on the second pass.
    i=v["roof"]
    d=v["d"][i]
    far=v["side"][i]
    dist=np.where(far,1-d,np.abs(d) if not double else .95-d*v["turn"])
    pop=np.clip(1-a/1.05,0,1)*(np.abs(dist-2.15*a)<.32)
    lids=(np.abs(d)<.29+.35*blast)*(1-far*.56)
    hat=max(0,1-abs(f.audio.beat-.5)*6)*min(1.,e.air*4)
    put(rgb,i,c["grip"],pop*(.42+.55*drive)*(1-lids*.93)*(v["z"][i]>-.35))
    put(rgb,i,c["jet"],lids*(.19+.32*drive+.49*blast)*(.45+.55*(v["z"][i]>0)))
    put(rgb,i,c["gas"],(np.cos(15*d)>.38)*hat*drive*far)
    # Twin kick cartridges. Compress from outside to in on alternate eights.
    i=v["feet"]
    d=np.abs(v["d"][i])
    ram=abs(d-(.87 if flip else .04)-(1 if not flip else -1)*min(.83,k*1.6))
    force=(.21+.79*drive)*(.08+.92*(v["z"][i]>-.14))
    put(rgb,i,c["belt"],(ram<.21)*force*max(.15,1-k))
    put(rgb,i,c["gas"],(ram<.105)*force*max(0,1-1.6*k))
    put(rgb,i,c["jet"],(d<.10+.36*e.rumble)*(~v["side"][i])*force*(.58+.4*e.rumble))
    # Crossed harnesses pull against the corner buckles. They release in
    # diagonal pairs in flight, swapping hands on the backbeat.
    i=v["corner"]
    front=v["z"][i]>0
    pair=(v["x"][i]*v["y"][i]*v["turn"]>0)
    caught=v["diag"][i] & front
    put(rgb,i,c["belt"],caught*(.21+.6*e.rumble+.16*e.crack)*np.where(front,1.,.48))
    put(rgb,i,c["gas"],(~v["diag"][i])*pair*(.62*blast+.56*e.crack*drive)*front)
    # The seat clears the sill, accelerates, hangs overhead and tumbles.
    hand=np.arange(2)
    delay=(hand if v["stage"]!=4 else 1-hand)*float(stagger)
    dt=np.maximum(age-delay,0)
    lift=np.minimum(1.,(dt/1.45)**1.6)
    travel=np.clip((dt-3)/2,0,1)
    reach=-.86+2.14*lift-1.26*travel
    if flying:
        tumble=(.98*np.sin((age-delay)*(1.57 if act==1 else .785)+hand*(np.pi if flip else 0)))
        if act==2:
            tumble=np.sign(tumble)*np.square(tumble)*1.25
        reach+=travel*tumble
    else:
        reach=-.66+.16*np.sin(.52*t+hand*np.pi)+.35*e.lift
    reach+=f.knob["pull"]*(.42+.45*v["pitch"])*v["grip"]*(1-.75*blast)
    reach=np.clip(reach,-1.18,1.29)
    i=v["post"]
    y=v["y"][i]
    front=v["z"][i]>0
    rhs=(v["x"][i]>0).astype(int)
    belt=(y+1)*(.94+.7*e.rumble)+.35*v["wind"]
    web=(np.abs(belt-np.rint(belt))<.14+.072*e.rumble)
    put(rgb,i,c["belt"],web*(.22+.58*e.rumble)*(.38+.62*drive)*(.06+.94*front)*(1-.76*blast))
    if flying:
        lag=reach[rhs]-y
        plume=(lag>.23)&(lag<.77+e.rumble+1.8*blast)
        shock=(y*(1.25+.45*double)+v["wind"]+.3*rhs)
        diamond=np.abs(shock-np.rint(shock))
        jet=(.055+.945*front)*drive*(.73+.27*e.thump)
        put(rgb,i,c["jet"],plume*(diamond<.30)*jet)
        put(rgb,i,c["gas"],plume*(diamond<.13)*jet)
    rgb*=s.light*(.22+.78*np.clip(s.togo/8,0,1))*(1-.16*h.shine)
    # The pull rings are drawn last, with black slots cut all the way
    # through the harness. Their pale stops pick out each distinct note.
    i=v["arm"]
    r=v["right"]
    d=v["u"]-reach[r]
    gap=abs(d)
    ring=(gap<.36)
    rgb[i[ring]]*=.06
    stripes=np.cos(26*d+.86*v["lane"])>-.31
    strong=v["grip"][r]
    put(rgb,i,c["grip"],ring*stripes*(.61+.39*strong)*s.hero_light)
    put(rgb,i,c["tip"],(gap<.103)*np.maximum(strong,blast)*s.hero_light)
    rgb*=min(1.,.12+3*f.energy)
