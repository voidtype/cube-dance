"""Bass Drum Dealer. A black case with two sliding brass clasps. Each syllable
shows a sliver of cream between the jaws, first to one buyer, then the other.
The drop throws the lid over the back. There's a live drum in the tangerine
velvet. The bass bunches up the lining and every kick knocks a hoop through
the lid. Later the dealer tips the drum towards us and fires it straight out."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Bass Drum Dealer", "artist":"Anna Lunoe", "bpm":127.0, "seconds":234}
SWATCHES = {"lining":"#ff3903", "fold":"#a60800", "brass":"#ff9c09", "skin":"#fff2af"}
KNOBS = {"diameter":Knob(1.,.65,1.4), "velvet":Knob(1.,.5,1.6)}
PADS = {"knock":Pad("fire","skin"), "show goods":Pad("hold","lining")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = z>.74
    base = cube.rails & (y<0)
    roof = cube.rails & (y>0)
    return dict(hero=Hero("voice",330,1140),score=Score(),x=x,y=y,z=z,
                leg=cube.posts,base=base,roof=roof,corner=cube.corners,lace=cube.diagonals,
                front=front, flank=(abs(z)<.74), gain=np.where(front,1.,.52).astype(np.float32),
                along=np.where(abs(x)<abs(z),x,z), radius=np.hypot(x,z),
                wheel=np.hypot(x,y), grain=cube.rng.random(cube.n).astype(np.float32),
                clock=0.,kick=9.,clack=9.,show=99.,note=9.,hand=1,lock=-1,
                open=0.,bass=0.,twist=0.,start=0,sale=0,tilt=0.)


def cut(d,w):
    return np.clip(.5+(w-np.abs(d))*32,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",330,1140),clock=0.,kick=9.,clack=9.,show=99.,note=9.,
                 open=0.,bass=0.,twist=0.,start=0,sale=0,tilt=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,show=0.,sale=s.drops,twist=0.)
        if f.track and f.track.phrase:
            v["sale"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases)
                            if p.time<=(f.track.elapsed or 0)+.25*s.span)
    count = e.beats-v["start"]
    sale = v["sale"]
    flip = -1 if count//8%2 else 1
    act = (s.scene+max(0,sale-1))%3
    knock = f.pad["knock"].pressed
    held = f.pad["show goods"].held
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop or knock else v["kick"]+b
    v["clack"] += b
    if e.snap or (e.beat and s.togo<8):
        v["clack"],v["lock"] = 0.,-v["lock"]
    v["note"] += b
    if h.note:
        v["hand"],v["note"] = -v["hand"],0.
    v["show"] += b
    t,k,j = v["clock"],v["kick"],v["clack"]
    snap = float(np.exp(-j/.46))
    hit = float(np.exp(-k/.42))
    word = float(max(np.exp(-v["note"]/.3),h.level))
    reveal = min(1.,max(0.,(11-v["show"])/3))
    go = max(s.drive,reveal)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.125))
    bass = float(v["bass"])
    v["twist"] += b*(.14+go*(.6+1.3*bass))*flip
    build = min(1.,max(0.,s.togo/9))
    goal = max(float(held),reveal,float(sale>0)*min(1.,s.storm*1.65)*go*build)
    v["open"] += (goal-v["open"])*(1-np.exp(-b/(.32 if goal>v["open"] else 1.25)))
    v["twist"],v["bass"],v["open"] = float(v["twist"]),float(v["bass"]),float(v["open"])
    lid = v["open"]
    v["tilt"] += (float(act==1 or act==2 and count//8%2)-v["tilt"])*(1-np.exp(-b/.65))
    tilt = float(v["tilt"]*lid)
    x,y,z = v["x"],v["y"],v["z"]
    front,base,roof = v["front"],v["base"],v["roof"]
    u = v["along"]
    leg = v["leg"]
    side = np.sign(x)
    # On the posts a horizontal section through the case. A voice opens
    # the near lip on just one side. The rear stays fixed at the hinge.
    buyer = side==v["hand"]
    peek = (.06+.42*word)*(.3+.7*buyer)
    lower = -.34-.33*lid-.09*bass
    upper = lower+.12+(z+1)*.5*(peek*(1-lid)+1.5*lid)
    seam = cut(y-upper,.051+.025*word)*leg
    jaw = cut(y-lower,.063+.044*bass)*leg
    gap = (y>lower+.075)&(y<upper-.055)&leg
    cloth = np.sin(12*y+v["twist"]*3*side+z*2)
    velvet = gap*(cloth>.36)*lid*(.69+.33*bass+.25*reveal)
    ivory = gap*(1-lid)*front*(.24+.50*word)*(.18+.82*buyer)
    metal = jaw*(.52+.35*hit)+seam*(.55+.43*word)
    # Two clasps on the front. The handle between them contracts in the build.
    bolt = abs(x)-(.48-.17*(1-build)+.15*snap*v["lock"]*side)
    catches = cut(bolt,.081+.034*word)*front*(roof|(base & (lid<.5)))
    metal += catches*(.78+.22*snap)
    ivory += catches*(side==v["hand"])*word*.74
    metal += (roof & front & (abs(x)<.19*build))*(.28+.32*e.air)*(1-lid)
    # The snare flips the corner guards back in diagonal pairs. After the
    # flip the hat picks out just the stitches in the leather.
    select = (x*y*v["lock"]>0)
    guard = v["corner"] & select & front
    metal += guard*(~v["lace"])*(.12+.58*snap+.22*reveal)
    ivory += guard*v["lace"]*snap*.68
    velvet += v["corner"]*(~select)*v["lace"]*front*(.07+.62*max(hit,reveal))
    teeth = np.cos(23*u+v["twist"]*2)
    hat = e.air*max(0.,1-abs(f.audio.beat-.5)*4.5)
    metal += roof*(teeth>.63)*hat*.92

    # Pile catches the light on one side of each fold. Low end pulls the
    # folds tight around a circular opening in the lining.
    radius = v["radius"]*(1-tilt)+v["wheel"]*tilt
    rim = (.88+.27*bass+.09*hit)*f.knob["diameter"]
    fold = np.sin((8+5*bass)*u+v["twist"]*2.3+y*3)
    lining = (base & (z>-.72)) | (roof & (lid>.6) & v["flank"] & (x*flip>0))
    velvet += lining*(fold>.32)*(.25+.48*go+.35*reveal)
    red = lining*(fold<-.85)*(.14+.52*lid)*reveal
    velvet *= (.78+.22*v["grain"])*f.knob["velvet"]
    drum = ((base & front) | (front & leg & (tilt>.4))) & ~v["corner"]
    metal += cut(radius-rim,.055)*drum*lid*(.42+.46*bass)
    # The kick throws a hoop up the posts, then outward along the lid.
    # Tipped up, its expanding circumference crosses all four front edges.
    p = min(1.,k*1.32)
    arc = 1-(1-p)**1.25
    high = lower+1.85*arc+.14*x*flip*(count//16%2)
    hoop = cut(y-high,.11+.07*go)*leg
    splash = cut(abs(u)-(.04+2.6*(k-.51)),.17)*roof
    blast = cut(v["wheel"]-(.78+.86*p),.058+.025*go)*front
    skin = (hoop+splash)*(1-tilt)+blast*tilt*.70
    ivory += skin*max(0.,min(1.,(1.02-k)*3))*(.52+.39*max(go,float(knock)))
    if v["show"]<2.5:
        # The lid goes right over. Its two runners peel towards the rear.
        path = np.where(leg, y+.75,2.75-z)
        ivory += (leg | roof)*cut(path-v["show"]*2.1,.31)*(.45+.32*front)
    # Leave one side of the case entirely in silhouette, then swap it.
    seen = front | (v["flank"] & ((side==flip) | (reveal>.1))) | (leg & (side==-flip))
    gain = seen*v["gain"]*s.light*(.22+.78*build)*(1-.14*word)
    cold = seen*v["gain"]*s.hero_light*(.52+.48*build)
    for n in range(3):
        rgb[:,n] += (velvet*c["lining"][n]+red*c["fold"][n]+metal*c["brass"][n])*gain+ivory*c["skin"][n]*cold
    rgb *= min(1.,.17+f.energy*3)
