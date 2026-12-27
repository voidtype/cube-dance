"""Three egg whites and a wire whisk. The kick cranks two steel loops through
a blue puddle and the clap flings bubbles up the glass. The little low hook
keeps lifting the whisk out, leaving a peak which slowly folds back in.
On the drop the entire bowl tips over and the peaks stay put, pink and glossy
on the ceiling. The last batch rolls the other way and holds two horns."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Beat", "artist": "Dubdogz", "bpm": 128.0, "seconds": 185}
SWATCHES = {"glass": "#3898c4", "steel": "#92e6fa", "foam": "#fff2eb",
            "berry": "#ff217c", "blush": "#ff83ae"}
KNOBS = {"whisk": Knob(1.,.25,2.), "peaks": Knob(1.,.35,1.5)}
PADS = {"tip": Pad("fire","berry"), "whip": Pad("hold","steel")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    # Two lobes of a balloon whisk. The strips nearer the centre catch
    # the return stroke slightly later than the outside of the wire.
    r=np.hypot(x,z)
    angle=np.arctan2(x,z)
    near=np.flatnonzero(cube.posts & (z>.69))
    return dict(hero=Hero("lead",295,560),score=Score(),x=x,y=y,z=z,
                angle=angle,r=r,post=cube.posts,near=near,face=z>.71,
                stripes=(abs(x)>.92),cross=cube.diagonals,
                grain=cube.rng.random(cube.n).astype(np.float32),
                t=0.,spin=0.,impulse=0.,whipped=.07,flip=0.,age=99.,
                start=0,batch=0,side=-1,clap=9.,lift=9.,pitch=.5,
                low=0.,rise=np.zeros(2),target=np.zeros(2),hand=0)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",295,560),t=0.,spin=0.,impulse=0.,whipped=.07,
                 flip=0.,age=99.,start=0,batch=0,clap=9.,lift=9.,pitch=.5,low=0.,hand=0)
        v["rise"][:]=v["target"][:]=0.
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,db=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,batch=s.drops)
        if f.track and f.track.phrase:
            v["batch"]=max(s.drops,sum(p.kind=="chorus" and
                (not i or f.track.phrases[i-1].kind!="chorus")
                for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    if s.drop or f.pad["tip"].pressed:
        v.update(age=0.,whipped=1.)
        v["target"][:]=[.85,.57] if v["batch"]<3 else [.95,.95]
    else:
        v["age"]+=db
    n=e.beats-v["start"]
    age,batch=v["age"],v["batch"]
    second=batch>=3
    alt=(n//8)%2
    act=(n//16+batch)%3
    slam=min(1.,max(0.,(10-age)/2))
    go=max(s.drive,slam)
    v["t"]+=db
    v["lift"]+=db
    v["clap"]=0. if e.snap else v["clap"]+db
    if e.snap:
        v["side"]*=-1
    if e.kick:
        v["impulse"]+=2.46 if act!=1 else 3.36
        v["whipped"]=min(1.,v["whipped"]+.04)
    if s.calm>3 and not slam:
        v["whipped"]=max(.07,v["whipped"]-.048*db)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-db/.10))
    stiff,low,t=v["whipped"],float(v["low"]),v["t"]
    step=v["impulse"]*(1-np.exp(-db/.225))
    v["impulse"]-=step
    v["spin"]+=(step+db*(.27+.5*low+3*f.pad["whip"].held))*f.knob["whisk"]*(1-2*alt)
    spin=float(v["spin"])
    # Turn through a real half-circle. The batter settles against a side
    # during the turn. It is still stuck up there when the whisk resumes.
    want=age<9 or (s.storm>.62 and age<96 and s.togo>8)
    if want:
        v["flip"]=min(1.,v["flip"]+db/(1.18 if second else 1.65))
    else:
        v["flip"]=max(0.,v["flip"]-db/3.25)
    flip=v["flip"]
    roll=np.pi*flip*flip*(3-2*flip)*(-1 if second else 1)
    x,y,z=v["x"],v["y"],v["z"]
    a,b=float(np.cos(roll)),float(np.sin(roll))
    up=a*y+b*x
    across=a*x-b*y
    face=v["face"]
    grain=v["grain"]
    # Every low stab tugs a different peak out of the mixture. While it
    # is still runny the two sides collapse at slightly different rates.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["lift"]>.25):
        v.update(hand=1-v["hand"],pitch=h.pitch,lift=0.)
        v["target"][v["hand"]]=.46+.45*h.pitch
    v["target"]*=np.exp(-db/(.44+1.35*stiff+1.7*flip))
    v["rise"]+=(v["target"]-v["rise"])*(1-np.exp(-db/.083))
    ridge=np.where(x>0,v["rise"][1],v["rise"][0]).astype(np.float32)
    peak=(.034+.14*stiff+ridge*.86)*f.knob["peaks"]
    if second and flip>.5:
        peak*=np.where(v["stripes"],1.18,.66).astype(np.float32)
    wave=.088*np.sin(4.1*across+2.7*z-spin*.58)+.047*np.cos(8*z+t*1.3)
    height=-.97+.19*stiff+.14*low+.065*e.thump+wave
    crest=height+peak*(v["post"] & face)-up
    # Separate the clear liquid, pink inside and rolled pearly edge.
    wet=(crest>0) & (face | (z>-.31) | (v["post"] & (across*v["side"]>0)))
    froth=wet & (grain<.30+.24*stiff+.12*slam)
    glass=wet & ~froth & (grain>.92)
    rim=(abs(crest)<.052) & (face | (z>-.31))
    def add(mask,tone,power):
        if power>.012:
            j=np.flatnonzero(mask)
            rgb[j]+=tone*power
    body=c["glass"]*(1-stiff)+stiff*(c["blush"]*(1-flip)+c["berry"]*flip)
    add(froth,body,.41+.31*go+.16*slam)
    add(glass,c["steel"],.29+.38*low)
    add(rim,c["foam"],.37+.22*low)
    # A fold of colour in each glossy peak. Only the tip is white.
    j=v["near"]
    d=crest[j]
    band=(d>.08)&(d<.28+ridge[j]*.16)
    rgb[j[band]]+=c["berry"]*(.44+.45*go)
    shine=max(h.level,np.exp(-v["lift"]/.38))
    rgb[j[abs(d)<.097]]+=c["foam"]*(.36+.47*shine)
    # Whisk has long bowed wires: every kick scoops them across the
    # liquid and down the far side. The two loops share the same handle.
    angle=v["angle"]+b*y*.83
    bend=angle-spin+.92*(v["r"]-1)+.92*up*up
    wire=abs(np.sin(bend))<.17+.11*e.thump
    wire2=abs(np.sin(bend-.55-.55*up))<.14
    sweep=(up<-.41+.36*e.thump) & (face | (z>-.50) | (act==2))
    add(wire & sweep,c["steel"],.37+.27*go)
    add(wire2 & sweep,c["foam"],.32+.29*go)
    # A sharp clap flings a fan of droplets off one edge of the whisk.
    snap=v["clap"]
    if snap<1.55:
        travel=-.66+2.34*snap-.98*snap*snap
        spray=up-travel+.16*x*v["side"]+.27*(grain-.5)
        bubbles=(abs(spray)<.23) & (grain<.43) & v["post"] & (face | (x*v["side"]>0))
        add(bubbles,c["steel"],(.47+.53*go)*min(1.,1.55-snap))
        add(v["post"] & face & (x*v["side"]>0) & (abs(up-travel)<.14),
            c["foam"],(.37+.33*go)*min(1.,1.55-snap))
    air=min(1.,e.air*2.7)*max(0.,1-5*abs(f.audio.beat-.5))
    add(v["cross"] & (up>0) & face,c["blush"],air*.89)
    # An inverted bowl leaves pointed drips, even on the quiet note
    # between kicks. In the final chorus they cleave in the middle.
    if flip>.67:
        point=np.where(v["stripes"],.21,.09) if second else .125
        horn=(abs(crest-.14)<point) & v["post"] & face
        add(horn,c["blush"],.29+.28*slam)
    if slam:
        add(v["cross"] & face & (up<0),c["foam"],.67*slam)
        add((z<-.71) & (up<-.73) & (grain<.39),c["berry"],slam*.81)
    rgb*=s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    # Steel handle lifts out towards the voice. When the bowl tips the
    # handle swaps to the lower beam, clear of the pink ceiling.
    handle=across-.48*np.sin(spin*.53)-.28*(v["pitch"]-.5)
    grip=face & (up>.71) & (abs(handle)<.22+.14*shine)
    add(grip,c["berry"],s.hero_light*(.51+.32*shine))
    add(grip & (abs(handle)<.065),c["foam"],s.hero_light*(.41+.32*shine))
    rgb*=min(1.,.14+3.7*f.energy)
