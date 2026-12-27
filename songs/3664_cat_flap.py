"""Close the door! A cat stalls halfway through the flap, two green eyes
in the dark. The bass lets kitchen light out onto the step. Every vocal
jab sends a striped tail back through the opening, the hat swings it shut.
The catch slides across on the drop. Two cats now hammer on opposite sides,
rattling the brass letterbox and chain. Later they swap ends of the door."""
from math import exp, sin, pi
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Close The Door (Original Mix) - TR417", "artist": "Klangkuenstler", "bpm": 123.0, "seconds": 220}
SWATCHES = {"brick":"#ff3815", "brass":"#ffab32", "fur":"#b6b3d9",
            "eyes":"#88ff12", "yard":"#1946ea"}
KNOBS = {"tail": Knob(1,.45,1.7), "gap": Knob(1,.4,1.45)}
PADS = {"let out": Pad("fire","eyes"), "bolt": Pad("hold","brass")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    def edges(*numbers):
        return np.concatenate([cube.paths[k] for k in numbers])
    # The two sides of the frame have a continuous path from the middle
    # of the sill to the middle of the lintel, with a pause at each hinge.
    i = edges(1,5,7,3)
    route = np.where(cube.posts[i], 2+y[i], np.where(y[i]<0,abs(x[i]),4-abs(x[i])))
    j = np.flatnonzero(cube.corners)
    return dict(score=Score(), voice=Hero("voice",380,860), x=x, y=y, z=z,
                jamb=edges(5,7,4,6), step=edges(8,10,0), chain=edges(9,11,2),
                corners=j, cross=cube.diagonals[j], walk=i, dist=route,
                sill=cube.paths[1], slot=cube.paths[3], age=9., clap=9., side=1,
                cats=[], latch=99., start=0, swing=0., bass=0., time=0., verse=0)


def paint(rgb, i, colour, strength):
    k = np.flatnonzero(strength>.008)
    if k.size:
        rgb[i[k]] += colour*strength[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(age=9., clap=9., latch=99., cats=[], start=0, side=1, verse=0,
                 voice=Hero("voice",380,860), swing=0., bass=0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["age"] = 0. if e.kick or s.drop else v["age"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["latch"] += dt
    if s.drop:
        v.update(latch=0., start=e.beats, cats=[], verse=s.drops)
        if f.track and f.track.phrase:
            v["verse"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)
    n = e.beats-v["start"]
    turn = (n//8)%2
    act = (n//32+v["verse"])%3
    latch = v["latch"]
    locked = f.pad["bolt"].held
    slam = max(float(locked), min(1.,max(0.,(10-latch)*.5)))
    go = max(s.drive,slam)
    double = slam or (s.storm>.52 and n//16%2==0)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["age"]%1
    hat = max(0.,1-abs(phase-.52)*5.6)*min(1.,3.1*e.air)
    v["bass"] += (e.rumble-v["bass"])*(1-exp(-dt/.14))
    low = v["bass"]
    k,clap = v["age"],v["clap"]
    # Swings inward with the kick, springs back under its own weight.
    angle = sin(pi*min(1.,k*1.72))*(.42+.58*low)
    v["swing"] += (angle*(1-hat)-v["swing"])*(1-exp(-dt/.065))
    gap = min(1.,(.13+.46*low+.54*v["swing"])*f.knob["gap"])*(1-.75*slam)
    x,y,z = v["x"],v["y"],v["z"]
    t = v["time"]
    # Blue door jambs with three brass hinge leaves. The kick knocks a
    # dark rectangular hole in the paint, moving up from the step.
    i = v["jamb"]
    high = y[i]
    near = z[i]>0
    side = np.sign(x[i])
    outer = abs(x[i])>1.15
    target = -1+min(1.,k*1.7)*2
    if act==0:
        target = target*side
    elif act==2:
        target = 1-abs(target)*2
    cut = abs(high-target)
    reach = .18+.12*low+.08*slam
    jamb = (cut>reach)*(outer & near & ((side*high<.24) | (slam>.1)))
    paint(rgb,i,c["yard"],jamb*(.18+.42*go+.23*slam))
    hammer = (cut<reach)*(k<.86)*min(1.,max(0.,(.86-k)*4))
    paint(rgb,i,c["brick"],hammer*(.25+.75*go)*np.where(near,1.,.07+.38*slam))
    hinge = (abs(abs(high)-.67)<.11) & (outer | (slam>.1))
    paint(rgb,i,c["brass"],hinge*near*((side==v["side"]) | (slam>.1))*(.24+.52*e.thump+.28*slam))
    # The kitchen is seen through a moving aperture on the bottom two
    # rails. Staggered bricks on adjacent strips slide into the yard.
    i = v["step"]
    d = np.where(z[i]<-1.,x[i],z[i])
    bricks = abs((d*1.7+.5*(y[i]<-1.15)+.25*turn)%1-.5)<.34
    spill = (d<gap*2-1)*(d>gap*2-1.86)*bricks
    paint(rgb,i,c["brick"],spill*(.25+.75*low)*(.4+.6*go))
    paint(rgb,i,c["brass"],(abs(d-gap*2+1)<.075)*go)
    i = v["sill"]
    r = abs(x[i])
    flap = (r<.32+.48*gap)
    paint(rgb,i,c["brick"],flap*(y[i]<-1.15)*(.48+.48*low))
    paint(rgb,i,c["brass"],(abs(r-.32-.48*gap)<.087)*(.68+.32*hat))
    paint(rgb,i,c["yard"],(~flap)*(y[i]>-1.15)*(slam>.1)*(.29+.45*go))
    # Chain links skip half a link on the hat. The clap slams the
    # letterbox and the catch shoots across it on alternate drops.
    i = v["chain"]
    u = np.where(z[i]<-1.,x[i],z[i])
    links = abs((u*(3+turn)+.32*hat+.25*(y[i]>1.15))%1-.5)<.15
    paint(rgb,i,c["brass"],links*(.07+.78*hat+.28*slam)*go*(u>-.4-.6*slam))
    i = v["slot"]
    u = x[i]
    slit = abs(u)<(.24+.52*max(0.,1-1.6*clap))
    paint(rgb,i,c["brass"],slit*(.17+.76*e.crack+.4*slam)*(.44+.56*go))
    paint(rgb,i,c["yard"],(~slit)*(y[i]>1.15)*go*.55*slam)
    if slam:
        stop = min(1.,latch*2.6)
        bolt = u*(1 if v["verse"]%2 else -1)
        paint(rgb,i,c["brick"],(bolt<stop*1.45-.64)*(bolt>stop*1.45-1.42)*slam)
    i = v["corners"]
    facing = z[i]>0
    hit = np.where(y[i]>0,e.crack,e.thump)
    shake = ((x[i]*y[i]>0)==bool((n//2)%2))
    paint(rgb,i,c["yard"],facing*(~v["cross"])*shake*(slam>.1)*(.25+.55*hit+.22*slam)*go)
    paint(rgb,i,c["brass"],v["cross"]*facing*(shake | (slam>.1))*(.16+.74*hit+.43*slam)*go)
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))*(1-.25*h.shine)

    # A syllable changes the cat's mind. Nose, silver body, black bands,
    # then an independently curling tail. The other cat comes from above.
    if (h.note and (not v['cats'] or v['cats'][-1][0]>.43)) or f.pad["let out"].pressed or s.drop or (double and e.kick and h.since>s.span*.65):
        v["side"] *= -1
        reverse = bool(turn) ^ (v["verse"]==3)
        v["cats"].append([0.,v["side"],reverse,.86+.82*h.pitch])
        if double:
            v["cats"].append([0.,-v["side"],reverse ^ (v["verse"]!=1),1.25])
    i,d = v["walk"],v["dist"]
    for cat in v["cats"]:
        age,hand,back,speed = cat
        cat[0] += dt
        pos = .58 + speed*age*1.82
        l = pos-(4-d if back else d)
        tail = (l-.6)/f.knob["tail"]
        fur = (l>0)&(l<.40+.12*slam)
        stripes = (tail>0)&(tail<1.15)&((tail*3.4+.2*sin(5*age))%1<.6)
        power = min(1.,max(0.,(1.86-age)*1.5))*s.hero_light
        which = (x[i]*hand>0)
        paint(rgb,i,c["fur"],which*(fur*.94+stripes*.57)*power)
        paint(rgb,i,c["eyes"],which*(abs(l)<.086)*power)
    v["cats"] = [q for q in v["cats"][-4 if double else -2:] if q[0]<1.86]
    # A long blink, then both eyes peer through the crack.
    i = v["sill"]
    stare = .18*sin(t*.74)+.06*v["side"]
    eye = abs(abs(x[i]-stare)-.275)
    lid = min(1.,max(0.,(t%8-.22)*5))
    visible = (eye<.146)&(eye>.03)
    rgb[i[eye<.21]] *= 1-lid
    paint(rgb,i,c["eyes"],visible*lid*(.68+.32*h.level)*s.hero_light)
    rgb *= min(1.,.15+3*f.energy)
