"""Natural Blues. Sunlight exposes a pressed fern on the front of the cube.
Each breath of the singer pins another pair of leaves to the sensitised paper.
Olive goes bronze, then bruises purple. A bucket of water hits the roof on
the drop and washes the fern out in white on Prussian blue. The print dries,
curling in from both ends in the break. A final bath rises from the roots.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Natural Blues", "artist": "Moby, BLOND:ISH, Kiko Franco", "bpm": 126.0, "seconds": 155}
SWATCHES = {"salt": "#abbb32", "bronze": "#db6424", "bruise": "#661263",
            "blue": "#0824ef", "water": "#10acff", "paper": "#e1f7ff"}
KNOBS = {"fronds": Knob(1, .45, 1.55), "rinse speed": Knob(1, .48, 2.1)}
PADS = {"rinse": Pad("fire", "water"), "negative": Pad("toggle", "paper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Two stems start at the foot of the print and curl towards each
    # other at twelve o'clock. The exposed ends have smaller leaves.
    side = cube.rails & (abs(x)>abs(z))
    i = np.flatnonzero(~side & (z>.7))
    a,b,w = abs(x[i]),y[i],z[i]
    r = np.maximum(a,abs(b))
    along = np.where(a>abs(b),1+b/(2*r),np.where(b>0,2-a/(2*r),a/(2*r)))
    tip = np.clip((w-.81)*6,0,1)
    ribs = (r>.94) & (w>.94)
    # An alternating double row of leaflets. Opposite rods meet at
    # the midrib but end a little way apart, like the barbs of a feather.
    bend = (r-w)*1.55
    teeth = along*3.5+1.62*along*along
    j = np.flatnonzero(side)
    return dict(hero=Hero("voice", 315,825), score=Score(), i=i, j=j,
                u=along, sign=np.sign(x[i]),  tip=tip, ribs=ribs, bend=bend,
                cell=np.floor(teeth).astype(int).clip(0,16), teeth=teeth,
                braces=cube.diagonals[i], grain=cube.rng.random(i.size).astype(np.float32),
                top=y[j]>0,  depth=.5-z[j]*.64,
                time=0., age=99., kick=9., snap=9., syllable=9., speech=0,
                leaf=np.zeros((2,17),np.float32), light=0., growth=.18,
                wet=0., lifted=False, count=0, start=0, )


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(age=99.,kick=9.,snap=9.,syllable=9.,light=0.,growth=.18,wet=0.,
                  lifted=False,count=0,start=0)
        st["leaf"].fill(0)
    song = f.track if f.track and f.track.phrase else None
    kind = song.phrase.kind if song else ""
    # The last loud passage is marked outro. Wait for its first low hit.
    final = kind=="outro" and not st["lifted"] and (e.kick or e.beat and e.rumble>.31)
    if final:
        st["lifted"] = True
    if s.drop or final or f.pad["rinse"].pressed:
        st.update(age=0., start=e.beats, growth=1., count=2 if final else st["count"]+1)
    st["time"] += b
    st["age"] += b*f.knob["rinse speed"]
    n,t,age = e.beats-st["start"],st["time"],st["age"]
    reverse = st["count"]>0 and st["count"]%2==0
    burst = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,burst)
    st["kick"] = 0. if e.kick or s.drop or final else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    st["syllable"] += b
    st["leaf"] *= np.exp(-b/1.12)
    if h.note:
        st.update(syllable=0.,speech=st["speech"]+1)
        root = int(2+9*h.pitch)
        hand = st["speech"]%2
        st["leaf"][hand,root-1:root+2] = (1.,1.,.74)
        st["leaf"][1-hand,12-root:15-root] = (.34,.56,.36)
        st["growth"] = min(1.,st["growth"]+.095)
    k,sn = st["kick"],st["snap"]
    call = np.exp(-st["syllable"]/.57)
    # An exposed sheet slowly dries to a ghost, the next negative
    # taking shape over the old one when the voice returns.
    printing = kind in ("chorus","outro") if song else s.storm>.48
    target = 1. if printing or burst else (.28 if kind=="down" else 0.)
    st["wet"] += (target-st["wet"])*(1-np.exp(-b/(.32 if printing else 6)))
    st["light"] = min(1.,st["light"]+b*(.019+.032*h.shine))
    if burst:
        st["light"] = 0.
    if s.calm>4:
        st["growth"] += (.38-st["growth"])*(1-np.exp(-b/5))
    else:
        st["growth"] = min(1.,st["growth"]+b*.026)
    lift = s.togo
    if song and song.next_phrase and song.next_phrase.kind=="outro" and not st["lifted"]:
        lift = min(lift, song.next_phrase_in/s.span if song.next_phrase_in is not None else 99.)
    exposure = max(st["light"], max(0.,1-lift/30))
    stain = c["salt"]+(c["bronze"]-c["salt"])*min(1.,exposure*2)
    stain += (c["bruise"]-c["bronze"])*max(0.,2*exposure-1)
    hold = .19+.81*min(1.,max(0.,lift/8))
    i,u,sign = st["i"],st["u"],st["sign"]
    bend,tip = st["bend"],st["tip"]
    # Individual leaves bow out on syllables. Each has a shadow of
    # bare unprinted paper between the two edges of the leaf.
    accent = st["leaf"][(sign>0).astype(int),st["cell"]]
    wind = np.sin(3*u+1.6*t+sign)*(.065+.18*h.level)
    if n//8%2:
        wind *= sign
    tooth = st["teeth"]+bend*(1.1+.82*accent)+wind
    gap = abs(tooth-np.rint(tooth))
    width = (.158+.045*tip+.077*accent)*f.knob["fronds"]
    leaflet = np.clip((width-gap)*20,0,1)
    grown = np.clip((2*st["growth"]+.16*sign*np.sin(.84*t)-u)*15,0,1)
    # Leave a broken silhouette between leaf pairs. A travelling shadow
    # lifts off the paper during the wash, then folds over one stem.
    shadow = np.sin(6.8*u-.86*t+sign*(1.2 if n//8%2 else .32))
    reveal = (shadow>-.46-.45*burst) | (accent>.21)
    rib = st["ribs"]*(shadow>.33)*.52
    fern = np.maximum(np.maximum(leaflet,rib),st["braces"]*.31)*grown*reveal
    # Sun passes from top to bottom. Water travels across the trusses
    # at the ends too, rather than catching a whole rail at one time.
    distance = u if reverse else 2-u
    distance = distance+.09*bend+.07*sign
    behind = age*1.24-distance
    rinse = np.clip((behind+.09)*8,0,1)
    edge = np.clip((.23-abs(behind))*8,0,1)
    wet = rinse if age<2.4 else st["wet"]
    if f.pad["negative"].active:
        wet = 1-wet
    light = np.clip(.4+.56*np.cos(3.14*(2-u-exposure*2))+.17*sign,0,1)
    sun = ((light>.38) | (tip>.74) | (accent>.24)) & reveal
    # Bass pools under the plant. Kicks push the tide up from the bottom,
    # claps shake a line of droplets off the opposite end.
    bass = e.rumble
    pool = (u<.12+.47*bass)*(tip<.55)
    wave = np.clip((.21-abs(u-1.61*k))*13,0,1)
    fall = np.clip((.18-abs(2-u-sn*1.8))*15,0,1)
    spray = fall*(.38+.62*(st["grain"]>.48))
    dry = sun*(.27+.31*light+.14*go)*(1-.97*fern)
    blue = (.34+.47*go+.26*burst)*((tip<.47) | (gap>.4))*(1-.85*fern)*reveal
    white = fern*(.43+.18*go+.26*burst+.24*accent)
    vein = (accent*(.55+.44*call)+h.level*rib*.31)*(.19+.79*fern)
    if n//16%2 and not burst:
        blue *= np.where(sign>0,.5+e.thump*.5,1.)
        white *= np.where(sign<0,.46+.52*h.shine,1.)
    # Side rails carry the runoff, two unequal streams between drum hits.
    j,d,roof = st["j"],st["depth"],st["top"]
    run = np.where(roof,sn,k)
    water = np.clip((.147-abs(d-run*1.25))*15,0,1)
    bath = (d<.09+.32*bass)*(~roof)
    for ch in range(3):
        pigment = stain[ch]*(dry+.28*pool+.54*wave*go+.43*spray)
        print_ink = c["blue"][ch]*(blue+.58*pool)+c["paper"][ch]*white
        print_ink += c["water"][ch]*(wave*.62*go+.49*spray)
        surface = pigment*(1-wet)+print_ink*wet
        foam = edge*(.56+.43*st["grain"])
        border = (foam+max(0.,1-age)*.59*(distance<.65))*c["water"][ch]
        rgb[i,ch] += (surface+border)*s.light+c["paper"][ch]*vein*s.hero_light
        dye = stain[ch]*(1-st["wet"])+c["blue"][ch]*st["wet"]
        rgb[j,ch] += (water*(.71*dye+.19*c["paper"][ch])+bath*.53*dye)*go*s.light
    rgb *= hold*min(1.,.25+3*f.energy)
