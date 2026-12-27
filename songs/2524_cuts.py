"""Corporate Butcher. Office lights come on floor by floor. A voice moves
the red marks on the butcher's chart, then eight floors are hoisted up,
slid out on the overhead rail and left rocking on a hook. The lift keeps
working. At the drop all the cuts open together. Look through the gaps
and the other half of the building is still clocking on behind them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Corporate Butcher - Solomun Remix", "artist":"Tiefschwarz, Mama", "bpm":124.0, "seconds":440}
SWATCHES = {"tube":"#d7ffe8", "glass":"#559887", "cut":"#b8000c", "stamp":"#ff190a", "steel":"#ffffff"}
KNOBS = {"swing":Knob(1.,.1,1.55), "vacancy":Knob(.46,.15,.83)}
PADS = {"hoist":Pad("fire","cut"), "overtime":Pad("hold","tube")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    upper = np.flatnonzero(cube.rails & (y>0) & (z>-.68))
    lower = np.flatnonzero(cube.rails & (y<0) & (z>-.68))
    corners = np.flatnonzero(cube.corners & (z>.7))
    # Twenty-four floors. Banks of eight share a switch and a cut mark.
    floor = (y[post]+.77)*24/1.54
    return dict(voice=Hero("voice",300,805), score=Score(), upper=upper, lower=lower, post=post,
                corners=corners, x=x, y=y, z=z, floor=floor, storey=np.floor(floor).astype(int),
                outer=abs(x[post])>.93, front=z[post]>0, right=x[post]>0,
                rail=np.where(abs(x)<abs(z),x,z), cross=cube.diagonals[corners],
                windows=cube.rng.random((4,26)).astype(np.float32),
                bank=(x[post]>0)*1+2*(z[post]<0), clock=0., count=0, mark=0, ink=9.,
                k=9.,snare=9., hoist=99., cut=99., hook=1., unit=1, pitch=.4, low=0.,
                latch=False)


def print_on(rgb,i,tone,value):
    pos = np.flatnonzero(value>.009)
    j = i[pos]
    w = value[pos].astype(np.float32)
    for k in range(3):
        rgb[j,k] += tone[k]*w


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",300,805),clock=0.,count=0,mark=0,ink=9.,k=9.,snare=9.,
                 hoist=99.,cut=99.,hook=1.,unit=1,low=0.,latch=False)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["count"] += e.beat
    v["clock"] += b
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["snare"] = 0. if e.snap else v["snare"]+b
    v["ink"] += b
    v["cut"] += b
    v["hoist"] += b
    v["low"] += (e.rumble-v["low"])*(1.-np.exp(-b/.17))
    if s.drop:
        v.update(cut=0.,count=0,hoist=99.,mark=1,latch=False)
    t,n = v["clock"],v["count"]
    k,slap,bass = v["k"],v["snare"],v["low"]
    phase,section,act = n%8,n//8%2,n//32%4
    after = v["cut"]
    cut = min(1.,max(0.,(16-after)*.25))
    late = f.pad["overtime"].held
    # Let the first tower come on in stages before the second shift arrives.
    intro = min(1.,.33+t/48) if not s.drops else 1.
    go = max(s.drive*intro,cut,.9*late)
    # A syllable stamps the next dotted line. A long sound books the
    # next load for the gantry, released on the bar line.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["ink"]>.43):
        v.update(ink=0.,pitch=h.pitch,mark=(v["mark"]+1+int(h.pitch>.57))%3)
    if h.held>.19 or (h.on and phase>=5):
        v["latch"] = True
    if f.pad["hoist"].pressed or (e.beat and n%16==0 and after>12 and (v["latch"] or go>.6)):
        v.update(hoist=0.,unit=v["mark"],hook=-v["hook"],latch=False)
    hook,age = v["hook"],v["hoist"]
    # Rise, traverse and hang. Transfer between adjacent chords of the
    # truss so the load really leaves a hole in the street-facing wall.
    pick = min(1.,age*.54)
    roll = max(0.,min(1.,(age-1.85)/1.7))
    swing = np.sin(3.25*max(0.,age-3.55))*np.exp(-max(0.,age-3.55)/4)*f.knob["swing"]
    hang = max(0.,min(1.,(age-3.55)*1.35,11-age))
    gap = min(1.,age*2,max(0.,12-age))*(1-cut)
    stamp = max(0.,1-v["ink"]/.68)
    z,x,y = v["z"],v["x"],v["y"]
    i = v["post"]
    u,level,front,right = v["floor"],v["storey"],v["front"],v["right"]
    outward = v["outer"]
    block = level//8
    local = u-8*block
    selected = (right==(hook>0)) & front
    missing = selected & (block==v["unit"])
    # Each bank clocks in from a different end. The kick sends the
    # express lift eight floors, the bass lights the windows behind it.
    start = (n%8)*3
    if section:
        start = 21-start
    car = (start+min(1.,k*1.7)*7*(1-2*section))%24
    track = np.where(right ^ bool(act%2),u,24-u)
    elevator = np.abs(track-car)<(1.1+.98*e.thump)
    panes = v["windows"][v["bank"],(level+n//8)%26]
    occupied = (panes>f.knob["vacancy"]-.12*bass) | late
    # The chorus separates the wall into eight-storey joints. The
    # displaced back offices are visible between the foreground blocks.
    offset = cut*(1.35+1.1*np.sin(2.4*after))*(1-2*right)
    q = u+offset
    open_floor = (q-np.floor(q)<.55) & ((q%8)<(7.1-2.55*cut))
    mask = open_floor & (occupied | (cut>.1))
    second = (right==bool(section)) & (t>18)
    depth = np.where(front,1.,.06+.44*go*second+.60*cut)
    if t<24 and not s.drops:
        depth *= np.where((right==bool(section)) | (block==v["mark"]),1.,.14)
    office = mask*depth*(.27+.36*go+.24*cut)*np.where(outward,1.,.63)
    office *= 1-gap*missing
    if act==2 and cut<.1:
        office *= np.where((block==v["mark"]) | (front & outward),1.,.32)
    print_on(rgb,i,c["tube"],office)
    print_on(rgb,i,c["glass"],elevator*depth*go*(.41+.7*e.thump)*(1-cut*.7))
    # Red dashed cutting line advances independently of the lift.
    row = (local<1.12) & (outward | (local<.72))
    target = block==v["mark"]
    red = row*(target | (go>.5))*depth*(.63+.38*stamp)
    print_on(rgb,i,c["stamp"],red*(1-cut))
    blade = abs(local-(7.75-12*slap))<.86
    print_on(rgb,i,c["stamp"],blade*front*max(0.,1-slap)*go)
    if cut:
        slit = ((q%8)>5.52) & ((q%8)<7.14)
        print_on(rgb,i,c["stamp"],slit*front*cut*(outward | ((q%8)>6.95)))
    if gap:
        load = (u>(8*v["unit"]+(16-8*v["unit"])*pick)) & (u<8*(v["unit"]+1)+(16-8*v["unit"])*pick)
        print_on(rgb,i,c["cut"],load*selected*gap*(1-roll))
        bottom = 13.3+3.4*swing
        joint = (u>bottom) & (u<bottom+7.6)
        strand = (u>bottom+7.6) & outward
        bundle = joint*front*(~selected)*hang
        print_on(rgb,i,c["stamp"],bundle*(outward | (swing>0)))
        print_on(rgb,i,c["tube"],bundle*(abs(u-bottom-.65)<.52))
        print_on(rgb,i,c["steel"],strand*front*(~selected)*hang)

    # Overhead meat rail, punched into dashes. A swipe on each clap
    # throws a white blade across the building.
    i = v["upper"]
    u = v["rail"][i]
    face = z[i]>.72
    d = u*(1-2*section)
    teeth = np.cos(30*u)>.31
    ink = (.42+.4*h.shine+.26*e.air)*np.where(face,1.,go*.08+.45*cut)
    print_on(rgb,i,c["cut"],teeth*ink*(1-.75*cut))
    swipe = abs(d+.81-2.64*slap)<.23
    print_on(rgb,i,c["steel"],swipe*face*max(0.,1-slap)*go)
    spot = abs(u-(v["mark"]-1)*.51)
    print_on(rgb,i,c["stamp"],face*(spot<.12+.14*stamp)*(.45+.8*stamp))
    if hang:
        # Shackle sliding on the overhead beam, rocking back towards
        # the empty storeys. A second glint runs down the side return.
        glint = abs(u+hook*(.67-.26*abs(swing)))
        print_on(rgb,i,c["tube"],face*(glint<.115)*hang)
        print_on(rgb,i,c["stamp"],(~face)*(x[i]*hook<0)*(abs(u-.31*swing)<.3)*hang)
    if 1.4<age<4.3:
        cart = abs(u-hook*(.92-1.84*roll))
        print_on(rgb,i,c["stamp"],face*(cart<.39))
        print_on(rgb,i,c["tube"],face*(cart<.065))
    if cut:
        print_on(rgb,i,c["tube"],(~teeth)*cut*(.61+.32*e.air))

    # The loading dock. Two shutters driven apart by sub-bass, with the
    # kick showing the ragged edges left where the building was cut.
    i = v["lower"]
    r = abs(v["rail"][i])
    depth = np.where(z[i]>.7,1.,.08+.42*cut)
    door = abs(r-.56*bass)<.17+.085*go
    print_on(rgb,i,c["cut"],door*go*depth)
    print_on(rgb,i,c["tube"],(abs(r-.74*min(1.,k*1.9))<.14)*depth*go*max(0.,1-1.4*k))
    # A loaded pallet travels down a side rail in the loud verses.
    side = (z[i]<.7) & (x[i]*hook<0)
    pallet = abs(z[i]-.62+.33*((t+.5*bass)%4))
    print_on(rgb,i,c["cut"],side*(pallet<.34)*go)
    if cut:
        print_on(rgb,i,c["stamp"],(np.cos(r*26)>.05)*depth*cut)

    # Corner inspection stamps. Only the diagonals are crossed in ink.
    i = v["corners"]
    cross = v["cross"]
    seal = ((x[i]>0) ^ (y[i]>0))==bool(section)
    print_on(rgb,i,c["stamp"],cross*(seal | (cut>.1))*(.38+.55*go+.28*stamp))
    print_on(rgb,i,c["tube"],(~cross)*(~seal)*(.09+.42*e.thump+.45*cut)*go*(y[i]>0))
    rgb *= min(1.,.21+3.1*f.energy)*s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
