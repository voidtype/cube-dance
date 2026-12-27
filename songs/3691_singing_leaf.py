"""A cricket tunes a leaf. Little straw wings saw at the edge of a
bottle-green leaf and each kick bites a wider hole between its veins.
When it fits, the whole leaf sings in rolling primrose rings. A distant
cricket turns to listen. At the second drop the two sing back and forth,
their calls crossing in bright pools of pollen."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Love Songs", "artist":"Mat Zo", "bpm":125., "seconds":238}
SWATCHES = {"leaf":"#00be58","vein":"#93fb14","straw":"#fff5b4",
            "song":"#ffcf26","dew":"#05e4ae"}
KNOBS = {"bite":Knob(1.,.62,1.26),"echo":Knob(1.,.45,1.68)}
PADS = {"chirp":Pad("fire","song"),"duet":Pad("hold","dew")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).T
    i = np.flatnonzero(z>.736)
    # A folded leaf with a diagonal midrib and paired branching veins.
    mid = .76*x[i]+.65*y[i]
    off = .76*y[i]-.65*x[i]
    blade = np.hypot(.65*mid,off)
    # The two sounding boards are at opposite ends of the garden.
    distance = [np.sqrt((x+.91*side)**2+(y+.14*side)**2+(z-.92*side)**2)
                for side in (1,-1)]
    return dict(score=Score(),hero=Hero("voice",385,950),face=i,x=x,y=y,z=z,
                mid=mid,off=off,blade=blade,dist=distance,
                left=np.flatnonzero(cube.posts & (x<0)&(z>0)),
                right=np.flatnonzero(cube.posts & (x>0)&(z<0)),
                dew=cube.rng.random(cube.n).astype(np.float32),
                lace=cube.diagonals[i],time=0.,holes=0,chew=0.,kick=9.,snap=9.,note=9.,
                pitch=.5,fly=0.,flip=1,bass=0.,start=0,verse=0,waves=[],answer=9.)


def paint(rgb,colour,a,i=None):
    j = np.flatnonzero(a>.012)
    rgb[j if i is None else i[j]] += a[j,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",385,950),time=0.,holes=0,chew=0.,kick=9.,snap=9.,
                 note=9.,pitch=.5,fly=0.,flip=1,bass=0.,start=0,verse=0,waves=[],answer=9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,verse=s.drops,waves=[],holes=8,chew=1.)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["verse"] = max(s.drops,sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                                         for j,p in enumerate(ps) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    n = e.beats-v["start"]
    t = v["time"] = v["time"]+b
    bloom = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,bloom)
    sing = max(bloom,s.storm if v["verse"] else 0.)
    duet = v["verse"]>1 or f.pad["duet"].held
    if e.kick:
        if not s.drop and sing<.65:
            v["holes"] = (v["holes"]+1)%17
        v["kick"] = 0.
    else:
        v["kick"] += b
    v["snap"] += b
    if e.snap:
        v["snap"],v["flip"] = 0.,-v["flip"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.12))
    bass = v["bass"]
    # Nibble towards the centre, then try a fresh part of the leaf.
    size = max(sing,1-abs(v["holes"]-8)/8, e.lift)
    v["chew"] += (size-v["chew"])*(1-np.exp(-b/.22))
    v["note"] += b
    call = h.note or f.pad["chirp"].pressed or s.drop
    if call:
        v.update(note=0.,pitch=h.pitch)
    chirp = max(h.level,np.exp(-v["note"]/.42))
    v["fly"] += (.78*(v["pitch"]-.5)+.12*np.sin(t*.85)-v["fly"])*(1-np.exp(-b/.19))
    i = v["face"]
    mid,off = v["mid"],v["off"]
    x,y,z = v["x"],v["y"],v["z"]
    # Bass bows the blade. The black bite is a true circular cut
    # through the truss, with a serrated edge until the tuning is done.
    bow = .21*np.sin(2.3*mid-1.3*t)+.32*bass
    width = .94+bow+.095*go
    leaf = v["blade"]<width
    radius = np.hypot(x[i]+.17*np.sin(.42*t),y[i]-.16*np.cos(t*.68))
    radius += .038*np.sin(29*mid)*(1-sing)
    hole = radius-(.69+.41*v["chew"]*f.knob["bite"])
    skin = leaf & (hole>0)
    vein = (mid-.54*abs(off)+.24*np.sin(3*off+t*.47))*(2.1+.4*(n//16%2))
    line = abs(vein-np.rint(vein))
    green = (.4+.46*go+.17*bass)*(1-.36*sing)
    grain = .52+.48*np.cos(mid*3.6-2.5*bow)**2
    paint(rgb,c["leaf"],skin*(line>.26)*grain*green,i)
    paint(rgb,c["vein"],skin*(line<.078)*(.36+.46*bass)*(.64+.36*go),i)
    paint(rgb,c["dew"],(abs(hole)<.053)*leaf*(.46+.5*e.thump),i)
    # The kick bites down in a pair of broad crescents. On the snare
    # the underside turns up, first one half of the leaf then the other.
    k = v["kick"]
    notch = abs(hole+.13-.72*k)
    paint(rgb,c["vein"],(notch<.088)*(.25+.62*go)*max(0.,1-k),i)
    snap = abs(off*v["flip"]+1.1-2.9*v["snap"])
    paint(rgb,c["dew"],(snap<.25)*(.23+.63*go)*(.55+.45*skin),i)
    paint(rgb,c["straw"],v["lace"]*(off*v["flip"]>0)*e.air*(.24+.65*go),i)
    build = .16+.84*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.32*chirp)

    # Each little song has its own expanding wavefront. The tuned leaf
    # can send one over the whole frame. The other singer replies late.
    v["answer"] += b
    if call or (e.beat and n%2==0 and sing>.48):
        loud = max(sing,float(f.pad["chirp"].pressed))
        v["waves"].append([0.,0,loud, .86+.32*v["pitch"]])
        if duet and (loud>.4 or f.pad["duet"].held) and v["answer"]>.94:
            v["waves"].append([-.46,1,max(.64,loud),1.24])
            v["answer"] = 0.
    if s.drop:
        v["waves"].append([1.32,0,1.,1.])
    # Give each singer a turn. Only the strongest early echoes
    # travel into the rear corners, leaving clear air between rings.
    v["waves"] = v["waves"][-(3 if duet else 2):]
    gold = np.zeros_like(x)
    reply = np.zeros_like(x)
    for wave in v["waves"]:
        age,side,loud,speed = wave
        wave[0] += b
        if age<0:
            continue
        end = .63+2.55*loud
        r = .19+age*speed*f.knob["echo"]
        if r>end+.42:
            continue
        dist = v["dist"][side]
        shell = abs(dist-r)
        width = .088+.092*loud+.014*bloom
        pulse = np.clip((width-shell)*15,0,1)*min(1.,(end+.42-r)*2)*(.67+.24*loud)
        target = reply if side else gold
        np.maximum(target,pulse*(.55+.4*loud),out=target)
    v["waves"] = [w for w in v["waves"] if w[0]*w[3]*f.knob["echo"]<3.5]
    front = np.where(z>.7,1.,np.where(z<-.72,.08+.32*bloom,.48+.14*bloom))
    power = front*build*s.light
    paint(rgb,c["song"],gold*power)
    paint(rgb,c["dew"],reply*power*(.78-.55*gold))
    paint(rgb,c["straw"],gold*reply*power*.46)
    if sing>.34:
        paint(rgb,c["song"],(v["dew"]>.975)*sing*e.air*(.56+.44*np.sin(t*4+x*11)))
    np.minimum(rgb,.51+.18*rgb,out=rgb)
    # A speck, two wings and air between. A pitched note makes it
    # jump on the front post and open its wings against the cut.
    for side in range(2):
        if side and not (duet or v["verse"]):
            continue
        i = v["right"] if side else v["left"]
        centre = v["fly"] if not side else .38*np.cos(t*.43)
        away = abs(y[i]-centre)
        saw = chirp if not side else np.exp(-v["answer"]/.64)
        span = .12+.18*saw+.05*np.sin(t*9)*saw
        edge = abs(away-span)<.058
        bright = (1. if not side else .51)*s.hero_light
        rgb[i[away<span+.148]] *= .14
        paint(rgb,c["vein"],edge*bright*(.41+.67*saw),i)
        paint(rgb,c["straw"],(away<.082)*bright*(.76+.54*saw),i)
    rgb *= min(1.,.18+3.5*f.energy)
