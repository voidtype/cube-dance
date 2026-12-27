"""My Vibe. A bow rubs the lip of a black Chladni plate. The voice moves the
contact point, pitching a little heap of salt into the air with each syllable.
At the first drop all the scattered grains freeze into lime knots on the silent
parts of the plate. Bass bends the pattern, kick shakes the knots off their
seats, snare sends the excess skidding down the sides. During the break the
salt slides to the floor. Next time every knot splits around a dark centre."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "My Vibe", "artist": "Hutcher", "bpm": 128.0, "seconds": 161}
SWATCHES = {"salt": "#cbff15", "bow": "#faffc8", "plate": "#7314ff", "dust": "#b342ff"}
KNOBS = {"resonance": Knob(1., .55, 1.55), "scatter": Knob(1., .08, 2.4)}
PADS = {"strike": Pad("fire", "salt"), "twins": Pad("toggle", "dust")}


def setup(cube):
    g = Place(cube)
    x,y,z = (2*cube.xyz01-1).T
    depth = cube.rails & (abs(z)<abs(x))
    front = ~depth & (z>0)
    # One continuous coordinate along the crowd-facing rim, in edge lengths.
    u = np.where(cube.posts, y, np.where(depth,z,x))
    rim = np.where(abs(x)>abs(y), np.where(x>0,1-y,5+y),
                   np.where(y>0,7+x,3-x))*.5 % 4
    return dict(hero=Hero("voice",290,640), score=Score(), u=u, y=y,
                post=cube.posts, corner=cube.corners, rail=cube.rails,
                depth=depth, front=front, kickmask=front & ~cube.corners, rim=rim, side=np.sign(x),
                delay=(1-z)*.5, weight=np.where(front,1.,np.where(depth,.48,.125)).astype('f'),
                grain=g.grain, jitter=(g.lane-.5).astype('f'), diag=cube.diagonals,
                t=0., hit=9., slap=9., note=9., pos=0., count=0, low=0., start=0,
                ringing=0., swing=1, wave=9., pitch=.5)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,640), hit=9.,slap=9.,note=9.,wave=9.,
                 count=0,low=0.,start=0,ringing=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,ringing=1.,wave=0.)
    v["t"]+=b
    t=v["t"]
    n=e.beats-v["start"]
    swap=(n//8)%2
    shear=(n//16)%2
    mode=(s.scene+s.drops)%4
    twin=(s.drops>=2) != f.pad["twins"].active
    if e.snap:
        v["swing"]*=-1
    v["hit"]=0. if e.kick or s.drop else v["hit"]+b
    v["slap"]=0. if e.snap else v["slap"]+b
    v["wave"]=0. if f.pad["strike"].pressed else v["wave"]+b
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.28):
        v["count"]+=1
        v["pitch"]=h.pitch
        # Rub opposite posts in reply, then the upper and lower lips.
        lip=(0,2,3,1) if not shear else (3,0,3,2)
        v["pos"]=lip[v["count"]%4]+.17+.66*h.pitch
        v["note"]=0.
    v["low"]+=(min(1.,max(f.audio.bass,e.rumble))-v["low"])*(1-np.exp(-b/.11))
    burst=np.clip((11-s.since)/3,0,1)
    go=max(s.drive,burst)
    v["ringing"]+=(go-v["ringing"])*(1-np.exp(-b/1.35))
    ring=v["ringing"]
    bass=v["low"]
    hit,slap=v["hit"],v["slap"]
    grain,front,u,post=v["grain"],v["front"],v["u"],v["post"]
    # A standing wave along each free span. A different harmonic on the
    # perpendicular span. Bass moves the zero crossings in opposing pairs.
    order=np.where(post,(3,2,4,3)[mode],(2,3,2,4)[mode]).astype('f')
    lean=(v["side"] if shear else 1.)*(1-2*swap)
    bend=(.13+.57*bass)*np.cos(.78*t+.9*post)*lean
    drift=.23*np.sin(t*1.57+v["delay"]*4)*(1-ring)
    scatter=f.knob["scatter"]*(.12+.42*(1-ring)+.34*e.thump)
    shake=scatter*(v["jitter"]*.6+grain-.5)
    angle=order*(u+1)*1.571+drift+shake
    distance=np.abs(np.sin(angle)-bend)
    if twin:
        distance=np.abs(distance-(.32+.12*e.thump))*1.75
    width=(.29+.11*ring+.09*burst)*f.knob["resonance"]
    knots=np.clip((width-distance)*9,0,1)
    crust=(.21+.79*(grain>.19))*(~v["corner"])
    # When the bass goes away the grains on the two posts sink into a
    # broken heap, with a bare violet gap underneath the bow.
    rest=(1-ring)*np.clip((.55-v["y"]+.15*np.cos(t+u*5))*2,0,1)
    bed=(.22+.78*ring)*v["weight"]*(1-.35*h.shine)
    bright=knots*crust*bed*(.78+.27*bass+.28*burst)
    bright+=rest*(grain>.51)*front*(.24+.19*h.level)
    # Combine the four pigments once, below.
    # The kick knocks two thick lobes clear of the plate. Offbeat grit
    # rattles on whichever set of diagonal corner wires is under tension.
    kick=np.clip((.185-np.abs(abs(u)-.86*min(1,hit*1.67)))*14,0,1)*max(0,1-hit)
    beat=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else hit%1
    hat=max(0,1-abs(beat-.53)*5)*min(1,3*e.air)
    trim=front & v["corner"] & (v["diag"] == bool(swap))
    edge=trim*(.18+.55*bass+.36*hat)*(.24+.76*go)
    purple=(edge+kick*v["kickmask"]*(1.23-knots)*go)*v["weight"]
    # Clap shears the grains along all four depth rails from alternate ends.
    skid=v["delay"] if v["swing"]>0 else 1-v["delay"]
    scrape=np.clip((.18-abs(skid-1.36*slap))*16,0,1)*v["depth"]
    dust=scrape*(.4+.6*go)*(.45+.55*(grain>.23))
    # Impact propagates from the front edge through the plate.
    if v["wave"]<2:
        ridge=abs(v["delay"]+.28*abs(u)-.88*v["wave"])
        bright+=(ridge<.148)*(.45+.55*(grain>.34))
    fade=s.light*(.27+.73*np.clip(s.togo/8,0,1))
    # Each sung attack has a hard chalk-white contact and two travelling
    # skirts. Silence leaves the bow moving slowly along the front.
    r=v["rim"]-v["pos"]-.11*np.sin(t*1.4)
    d=abs(r-4*np.rint(r*.25))
    if twin:
        d=np.minimum(d,2-d)
    a=v["note"]
    hot=max(h.level,np.exp(-a/.46))
    echo=(abs(d-.74*a)<.125)*(grain>.17)*max(0,1-a)
    contact=np.clip((.091+.119*hot-d)*28,0,1)
    chalk=front*s.hero_light*(contact*(.49+.76*hot)+echo*.75)
    for j in range(3):
        rgb[:,j]+=fade*(bright*c["salt"][j]+purple*c["plate"][j]+dust*c["dust"][j])+chalk*c["bow"][j]
    rgb*=min(1.,.12+f.energy*3)
