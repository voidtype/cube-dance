"""Head South. Four ice stars and the shy fifth wheel across the front truss.
Verbz picks out one star per syllable. Two amber pointers measure down a post,
a notch a bar, until a plumb bob falls. Where it strikes, a burnt orange highway
runs under the crowd, then forks into two lanes and banks into the sky."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Head South", "artist": "Mitekiss;Verbz", "bpm": 170.0, "seconds": 177}
SWATCHES = {"night": "#123fcf", "star": "#75caff", "ice": "#efffff",
            "road": "#ff5007", "pin": "#ffb132"}
KNOBS = {"tilt": Knob(0., -.48, .48), "miles": Knob(1., .3, 2.)}
PADS = {"fall": Pad("fire", "pin"), "fork": Pad("toggle", "road")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Clockwise in edge lengths, zero at the zenith. The stars keep their
    # angular separations as they travel over the mitres.
    sky = np.flatnonzero(z>.79)
    a = np.arctan2(x[sky], y[sky])*(2/np.pi)
    ground = np.flatnonzero((y<-.79) & ((z>-.76) | (np.abs(x)>.78)))
    mast = np.flatnonzero(cube.posts | (cube.corners & (z>0)))
    return dict(score=Score(), hero=Hero("voice",270,900), sky=sky, a=a,
                ground=ground, mast=mast, x=x, y=y, z=z, 
                rail=np.flatnonzero((y>.78)&(np.abs(x)>.78)&(z<.79)),
                turn=.19, t=0., miles=0., pick=0, flare=np.zeros(4,np.float32),
                kick=8., clap=8., bob=99., origin=0, side=1, last=-1)


def paint(rgb,i,tone,amount):
    k = np.flatnonzero(amount>.008)
    at, light = i[k],amount[k].astype(np.float32)
    for j in range(3):
        rgb[at,j] += tone[j]*light


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=8.,clap=8.,bob=99.,origin=0,hero=Hero("voice",270,900))
        v["flare"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(origin=e.beats,bob=1.,miles=0.)
    if f.pad["fall"].pressed:
        v["bob"] = 0.
    n = e.beats-v["origin"]
    act = (n//32 + max(0,s.drops-1))%4
    v["t"] += b
    t = v["t"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["bob"] += b
    launch = max(0.,min(1.,(11-s.since)/3))
    drive = max(s.drive,launch)
    run = max(launch, min(1.,max(0.,(11-v["bob"])/2))*float(v["bob"]>=1),
              drive*float(s.drops>0))
    fork = (act in (1,3) or s.drops>1) != f.pad["fork"].active
    alive = min(1.,.12+3.6*f.energy)
    build = max(0.,min(1.,(8-s.togo)/8))
    throb = min(1.,e.rumble)
    # Every two bars the long axis takes a fresh bearing. Hold it in the build.
    if s.togo>8 and n//8 != v["last"]:
        v["last"] = n//8
        v["side"] = 1 if (n//16)%2==0 else -1
    side = v["side"]
    v["turn"] += b*(.021+drive*(.044,.10,.064,.14)[act])*(1-build)*side
    tilt = v["turn"]+f.knob["tilt"]+.065*np.sin(t*.6)
    v["flare"] *= np.exp(-b/.64)
    if h.note:
        v["pick"] = (v["pick"]+(1 if h.pitch>.32 else 3))%4
        v["flare"][v["pick"]] = 1.
    v["miles"] += b*f.knob["miles"]*(.27+.44*throb+.62*e.thump)
    travel = v["miles"]
    x,y,z = v["x"],v["y"],v["z"]

    # A perspective road turns the corner onto the apron. A kick travels
    # towards the audience, dust spreads out on either side with the sub.
    i = v["ground"]
    along = np.where(np.abs(x[i])<z[i], (1-side*x[i])*.5, 1.5-z[i]*.5)
    lane = (side*x[i]>0)|(z[i]>.79)|fork
    if fork:
        along = np.where(np.abs(x[i])<z[i],.5-.5*np.abs(x[i]),along)
    road = run
    opening = np.clip((s.since*3+.65-along)*6,0,1) if launch else 1.
    dash = (along*(4.5 if act==2 else 3)-travel)%1
    tread = .24+.62*(dash<.29+.32*throb)
    edge = (.52+.48*(z[i]>.7))*lane*opening
    paint(rgb,i,c["road"],edge*tread*road*(1+.6*launch))
    beam = np.clip((.34-np.abs(along-2.35*v["kick"]))*10,0,1)
    paint(rgb,i,c["pin"],beam*drive*(.25+.68*lane))
    paint(rgb,i,c["pin"],(dash<.10)*road*edge)

    # The star distance is stepped off in four sections, then the bob
    # detaches from the last tick. Later the milestones climb the posts.
    i = v["mast"]
    down = .5*(1-y[i])
    right = x[i]*side>0
    front = z[i]>0
    count = (n%16)//4
    length = .21+.185*count if not build else .86
    fall = min(1.,max(0.,1.-s.togo),v["bob"]) if s.togo<1 else min(1.,v["bob"])
    bob = fall if v["bob"]<1 or s.togo<1 else length
    measure = np.maximum(.16,.53-.32*run)*(down<length)*right*front
    paint(rgb,i,c["pin"],measure*(.45+.55*((down*6)%1<.36)))
    paint(rgb,i,c["ice"],(np.abs(down-bob)<.049)*right*front*.92)
    # Blue parallax on the far posts, gold banks up the near ones.
    q = down if act!=2 else np.abs(down-.5)
    wave = (q*(2+act%2)+travel*np.where(right,1.,-1.))%1
    paint(rgb,i,c["night"],(wave<.10+.20*throb)*drive*(.45+.44*throb)*(~front|~right))
    paint(rgb,i,c["road"],(wave>.78-.1*throb)*run*front*(.53+.42*throb))
    kick = np.clip((.18-np.abs(1-down-1.18*v["kick"]))*13,0,1)
    paint(rgb,i,c["star"],kick*drive*np.where(front,.59,.22))
    i = v["rail"]
    u = .5*(z[i]+1)
    pointer = np.abs(u-.56-.12*np.sin(.64*t))
    paint(rgb,i,c["pin"],((pointer<.047)|((pointer>.18)&(pointer<.24)))*(.4+.6*e.air)*(side*x[i]>0))
    paint(rgb,i,c["star"],(np.abs(u-.94+v["clap"])<.21)*drive*.85)
    rgb *= s.light*(1-.78*build)*(1-.21*h.shine)

    # Four rays of unequal size. The snare throws the blue corona off
    # each star, leaving black between the departing shell and the core.
    i,a = v["sky"],v["a"]-tilt
    which = np.rint(a).astype(np.int32)%4
    gap = np.abs(a-np.rint(a))
    hot = v["flare"][which]
    r = .047+.026*(which==2)+.075*hot+.012*drive
    shell = np.clip((.075-np.abs(gap-.09-.53*v["clap"]))*22,0,1)
    paint(rgb,i,c["night"],shell*drive*s.light*.91)
    halo = np.clip((r+.063+.012*launch-gap)*14,0,1)
    paint(rgb,i,c["star"],halo*(.49+.17*drive+.12*launch)*s.hero_light)
    core = np.clip((r-gap)*32,0,1)
    paint(rgb,i,c["ice"],core*(.30+.87*hot+.12*h.level)*s.hero_light)
    paint(rgb,i,c["star"],(np.abs((a+1.57)%4-2)<.047)*.56*s.hero_light)
    # At the landing, displace the southern star with a hot vanishing
    # point. The centre stripes stream out while the shoulders stay solid.
    if run>.02:
        i = v["ground"]
        stripe = (dash<.17) & (y[i]>-.94)
        cut = np.clip((z[i]-.74)*8,0,1)*run*opening
        rgb[i] *= (1-.96*cut[:,None])
        paint(rgb,i,c["road"],cut*(.42+.51*launch+.39*(dash<.56)))
        paint(rgb,i,c["pin"],cut*(stripe+.48*beam))
    rgb *= alive*(1-.41*build)
