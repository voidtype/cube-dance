"""A lemon in a grey room. The knife passes diagonally through the cube,
leaving a six-sided slice. Each lead attack lights a separate wedge with
a line of white pith. The presses close and the drop squirts juice from
all six points. A second cut splits the peel into two turning halves."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lemon Tree (Vasting Rework)", "artist": "Marcel Woods", "bpm": 138.0, "seconds": 392}
SWATCHES = {"knife": "#a3a3a2", "rind": "#d58500", "lemon": "#ffe600", "pith": "#fffed6"}
KNOBS = {"slice": Knob(1., .48, 1.45), "pressure": Knob(1., .45, 1.6)}
PADS = {"squeeze": Pad("fire","lemon"), "second cut": Pad("toggle","pith")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Sections normal to the four body diagonals. Two opposite front
    # edges always carry a point of the section, even at rest.
    front = np.flatnonzero(z>.81)
    u = np.where(abs(x)>abs(y), np.where(x>0,1-y*.5,3+y*.5),
                 np.where(y>0,x*.5,2-x*.5))
    side = cube.rails & (abs(x)>abs(z))
    return dict(hero=Hero("lead",365,1040), score=Score(),
                x=x,y=y,z=z, front=front, u=u[front],
                post=np.flatnonzero(cube.posts & (z>0)), top=np.flatnonzero(cube.rails & (y>0) & ~side),
                floor=np.flatnonzero(cube.rails & (y<0) & (z>-.45)), side=np.flatnonzero(side & (y>0)),
                corners=np.flatnonzero(cube.corners & (z>0)),
                axis=np.where(abs(x)<abs(z),x,z), lace=cube.diagonals,
                weight=np.where(z>.67,1.,np.where(z<-.67,.32,.65)).astype(np.float32),
                start=0, time=0., k=5., snap=5., jet=50., note=5., pitch=.5,
                wedge=0, last=3, flip=1, low=0., seeds=0., slot=-1, press=0., angle=0.)


def ink(rgb, i, col, w):
    j = np.flatnonzero(w>.009)
    pos, a = i[j], w[j].astype(np.float32)
    for k in range(3):
        rgb[pos,k] += col[k]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",365,1040), start=0, time=0., k=5., snap=5.,
                 jet=50., note=5., low=0., seeds=0., slot=-1, press=0., angle=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    for name in ("time","k","snap","jet","note"):
        v[name] += dt
    if e.kick or s.drop:
        v["k"] = 0.
    if e.snap:
        v["snap"],v["flip"] = 0.,-v["flip"]
    if s.drop or f.pad["squeeze"].pressed:
        v.update(start=e.beats, jet=0., angle=0., seeds=0.)
    n = e.beats-v["start"]
    mirror, cross = n//8%2, n//16%2
    act = (s.scene+s.drops)%4
    fan = min(1.,max(0.,(10-v["jet"])/2))
    go = max(s.drive,fan)
    two = f.pad["second cut"].active or (s.drops>=2 and s.storm>.55)
    k, snap = v["k"],v["snap"]
    beat = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    low = min(1., max(e.rumble,f.audio.bass))
    v["low"] += (low-v["low"])*(1-np.exp(-dt/.105))
    # The bass moves the pips, one measured push for each sounding subdivision.
    slot = int(beat*4)
    if slot!=v["slot"]:
        v["slot"] = slot
        if slot and low>.14:
            v["seeds"] += (1-2*mirror)*(.055+.15*low)
    v["press"] += (v["seeds"]-v["press"])*(1-np.exp(-dt/.06))
    # The lead picks a wedge by pitch. Repeated notes at the same
    # pitch alternate between the two cut ends instead of blurring.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.15 and v["note"]>.19):
        pick = min(5,int(6*h.pitch))
        if pick==v["wedge"]:
            pick = (pick+3)%6
        v.update(last=v["wedge"], wedge=pick, note=0., pitch=h.pitch)
    v["angle"] += dt*(.15+.44*go+.23*fan)*(1-2*cross)
    ang = v["angle"]
    # Knife skims a six-sided section. It tilts round the body diagonal
    # and the cut travels from one pair of front edges to the other.
    sign = 1-2*(act%2)
    x,y,z = v["x"],v["y"],v["z"]
    blade = (1+.24*np.sin(ang))*x*sign+(1+.23*np.cos(ang))*y+z
    off = .15+.37*np.sin(ang*.7)+.14*e.crack
    if fan:
        off *= 1-fan
    gap = abs(blade-off)
    if two:
        gap = abs(gap-.33-.19*np.sin(ang))
    half = (.11+.105*go+.07*v["low"]+.105*fan)*f.knob["slice"]
    if two:
        half *= .64
    i = np.flatnonzero(gap<half)
    w = v["weight"][i]*(.51+.26*go+.16*fan)
    ink(rgb,i,c["rind"],w)
    ink(rgb,i,c["lemon"],(gap[i]<half*.67)*w*.52)
    ink(rgb,i,c["knife"],(gap[i]<.048)*w)
    # Kick drives the two jaws in from above and below. Later they
    # bite diagonally. The dark slit between them is the press closing.
    i = v["post"]
    fold = abs(y[i]) if not cross else (1+y[i]*np.sign(x[i]))*.5
    jaw = .83-.71*min(1.,k*2.6)**.65+.56*min(1.,max(0.,k-.42)*1.9)
    d = abs(fold-jaw)
    force = (.18+.52*go)*v["weight"][i]*max(0.,min(1.,(1.23-k)*2.5))
    ink(rgb,i,c["lemon"], (d<.116*f.knob["pressure"])*force)
    ink(rgb,i,c["pith"], (d<.048)*force*.67)
    # A crack strips the top edge. Offbeat hats nick short cuts into
    # the two trailing ends of peel.
    i = v["top"]
    reach = x[i]*v["flip"] if not mirror else 2*abs(x[i])-1
    peel = reach+.75-1.72*min(1.,snap*1.4)
    ink(rgb,i,c["knife"], (abs(peel)<.38)*max(0.,1-snap)*v["weight"][i])
    ink(rgb,i,c["lemon"], (abs(peel+.26)<.09)*max(0.,1-snap)*go)
    i = v["side"]
    hat = min(1.,3*e.air)*max(0.,1-abs(beat-.52)*5)
    teeth = z[i]*(2+mirror)+.25*cross
    ink(rgb,i,c["pith"], (abs(teeth-np.rint(teeth))<.135)*hat)
    i = v["floor"]
    pips = (abs(v["axis"][i]) if act<2 else v["axis"][i])*(2+cross)-v["press"]
    seed = abs(pips-np.rint(pips))
    ink(rgb,i,c["rind"], (seed<.115+.115*v["low"])*(.17+.83*go)*v["weight"][i])
    ink(rgb,i,c["lemon"], (seed<.065)*v["low"]*go)
    # Juice leaves all six points along their edges. The first squeeze
    # throws one stream each way, then pairs pulse out on actual kicks.
    if fan or two:
        t = v["jet"] if v["jet"]<1 else k
        delta = abs(abs(blade)-min(1.,1.34*t))
        spray = (.49*fan if fan else .31)*max(0.,min(1.,(1.2-t)*2.5))
        i = np.flatnonzero((delta<.15)&(abs(blade)<1.14))
        ink(rgb,i,c["lemon"], v["weight"][i]*spray)
        i = v["corners"]
        ink(rgb,i,c["pith"], (v["lace"][i]==bool(mirror))*(.60+.08*e.thump)*fan)
    build = .17+.83*min(1.,max(0.,s.togo/8))
    # Compress overlapping knife, jaw and juice highlights. Keep the
    # white of the lead separate even when all three strike together.
    np.minimum(rgb, .76, out=rgb)
    rgb *= s.light*build*(1-.16*h.shine)
    # Six fat wedges round the front, with a fine line of pith at the
    # mouth. One opens on every note. In the break only the knife and
    # a held segment remain in the empty room.
    i = v["front"]
    u = v["u"]
    age = v["note"]
    flare = max(np.exp(-age/.44),h.level)
    pos = (v["wedge"]+.5)*4/6+(.33 if cross else 0)
    d = abs((u-pos+2)%4-2)
    width = .16+.115*flare
    key = s.hero_light*(.46+.54*build)*(.49+.52*flare)
    rgb[i[(d>width+.046)&(d<width+.14)]] *= .09
    ink(rgb,i,c["lemon"], (d<width)*key)
    ink(rgb,i,c["pith"], (abs(d-width)<.046)*key)
    tail = abs((u-(v["last"]+.5)*4/6-(.33 if cross else 0)+2)%4-2)
    ink(rgb,i,c["rind"], (tail<.17)*max(0.,.58-age)*s.hero_light)
    np.minimum(rgb, 1., out=rgb)
    rgb *= min(1.,.15+3.7*f.energy)
