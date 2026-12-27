"""Maneater's kiss lock. Bass notes roll a coin under a pair of clacking gold knobs.
The voice and sax pull a chain down the cherry patent leather, link by link.
The purse bares ivory teeth on the chorus and swallows the lot. Next time the
lining turns inside out and the teeth bite upwards, then both jaws work together."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Maneater", "artist": "Daryl Hall & John Oates", "bpm": 177.62, "seconds": 272}
SWATCHES = {"cherry": "#ec003c", "wine": "#86002c", "gold": "#ff9b16", "ivory": "#ffebae"}
KNOBS = {"gape": Knob(1, .45, 1.4), "links": Knob(1, .65, 1.6)}
PADS = {"bite": Pad("fire", "ivory"), "invert": Pad("toggle", "cherry")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    return dict(score=Score(), hero=Hero("voice", 293, 820), low=Hero("bass", 48, 155),
                x=x, y=y, z=z, side=np.sign(x), post=np.flatnonzero(cube.posts),
                rail=np.flatnonzero(cube.rails), corner=np.flatnonzero(cube.corners),
                along=np.where(abs(z)>abs(x), x, z), depth=np.where(z>.7, 1., .44).astype('f'),
                time=0., stride=0, coin=0., note=9., link=0, punch=9., click=9.,
                bite=99., start=0, pitch=.5, tug=0., kick=9., flip=1, verse=0)


def put(rgb, i, tone, a):
    j = np.flatnonzero(a>.012)
    if len(j):
        rgb[i[j]] += a[j,None]*tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",293,820), low=Hero("bass",48,155), time=0.,
                 note=9., punch=9., click=9., bite=99., kick=9., start=0, tug=0., link=0, verse=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    bass = v["low"].hear(f.audio,e,f.dt,s.span)
    v["time"] += dt
    if s.drop or f.pad["bite"].pressed:
        v.update(bite=0., start=e.beats, link=0)
    else:
        v["bite"] += dt
    if s.drop:
        v["verse"] = s.drops
        if f.track and f.track.phrase and f.track.elapsed is not None:
            ps = f.track.phrases
            v["verse"] = sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                             for j,p in enumerate(ps) if p.time<=f.track.elapsed+.15*s.span)
    age = v["bite"]
    n = e.beats-v["start"]
    act, swing = s.scene%4, n//8%2
    inverted = (v["verse"]==2 or (s.drops>0 and act==2)) ^ f.pad["invert"].active
    orient = -1 if inverted else 1
    snap = v["click"] = 0. if e.snap else v["click"]+dt
    k = v["kick"] = 0. if e.kick else v["kick"]+dt
    if e.snap:
        v["flip"] *= -1
    if bass.note:
        v["stride"] += 1
        v["punch"] = 0.
    v["punch"] += dt
    # Long and short strides, locked to the attacks in the walking bass.
    aim = (-.64,-.31,-.48,.08,.41,.64,.29,-.09)[v["stride"]%8]
    v["coin"] += (aim-v["coin"])*(1-np.exp(-dt/.11))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.32):
        v.update(note=0., link=v["link"]+1, pitch=h.pitch)
    v["note"] += dt
    v["tug"] += (v["link"]-v["tug"])*(1-np.exp(-dt/.16))
    glint = max(h.level, np.exp(-v["note"]/.55))
    feast = max(min(1., max(0.,(14-age)/4)), max(0.,1.6*s.storm-.85) if s.drops else 0.)
    drive = max(s.drive, feast)
    weight = .39+.61*drive
    wind = np.clip(s.togo/8,0,1)
    # The two brass studs of the kiss lock spring apart and snap back together.
    gape = .115+(.44*np.sin(np.pi*min(1.,snap/.93))+.13*h.level)*f.knob["gape"]
    gape = min(.72, gape*wind + .42*feast)
    i = v["rail"]
    u, top, z = v["along"][i], v["y"][i]*orient>0, v["z"][i]
    face = z>.78
    seam = np.abs(u)
    side = np.abs(v["x"][i])>.8
    purse = (seam < .19+.21*e.rumble+.18*e.thump) & ~top & face
    put(rgb,i,c["cherry"],purse*weight*(.44+.42*e.thump)*v["depth"][i])
    # Deep gussets fold on a kick. Side rails echo the snap with little rivets.
    fold = np.abs(seam-(.73-.72*min(1.,k*1.25)))
    put(rgb,i,c["cherry"],side*(fold<.16)*(z>0)*max(0.,1.-k)*drive)
    put(rgb,i,c["gold"],side*top*(z>.1)*(np.cos(20*u)>.4)*e.air*(.4+.5*e.crack))
    lip = top & face & (seam>gape+.14) & (seam<gape+.31+.17*e.crack)
    put(rgb,i,c["cherry"],lip*(.47+.46*e.crack))
    knob = abs(seam-gape)
    put(rgb,i,c["gold"],top*face*(knob<.119)*(.81+.19*e.crack))
    put(rgb,i,c["ivory"],top*face*(abs(knob-.07)<.023)*(.56+.38*glint))
    coin = abs(u-v["coin"])
    put(rgb,i,c["gold"],(~top)*face*(coin<.113+.11*bass.level)*(.62+.38*bass.level))
    put(rgb,i,c["ivory"],(~top)*face*(coin<.061)*np.exp(-v["punch"]/.48))

    # Leather pleats bulge from the heel on every footfall. The clasps at
    # the corners are solid on the diagonals, empty in the middle.
    i = v["corner"]
    upper = v["y"][i]*orient>0
    studs = (v["side"][i]==v["flip"]) ^ upper
    put(rgb,i,c["wine"],(~upper)*studs*(v['z'][i]>.8)*f.cube.diagonals[i]*weight*(.72+.57*e.rumble))
    put(rgb,i,c["gold"],upper*studs*f.cube.diagonals[i]*(v['z'][i]>.8)*(.34+.61*e.crack))
    put(rgb,i,c["cherry"],upper*(~studs)*(v['z'][i]>.8)*feast*(.4+.55*feast))
    i = v["post"]
    y, side, near = v["y"][i]*orient, v["side"][i], v["z"][i]>0
    reach = -.7+.77*e.rumble+.44*bass.level
    edge = reach+.22*np.sin(v["time"]*.79)*side
    active_rear = (side==v["flip"]) & (act%2==1)
    crease = abs(y+.85-1.75*min(1.,k))
    put(rgb,i,c["wine"],(abs(y-edge)<.19)*near*weight*v["depth"][i]*(.65+.35*bass.level))
    put(rgb,i,c["cherry"],(crease<.21)*(near | active_rear)*max(0.,1-k)*drive)
    # On the chorus the clasp disappears down the throat. Rows of teeth
    # cross the top rail, then chase the coin down alternating sides.
    if feast>.05:
        phase = age%4 if age<14 else v["time"]%4
        jaw = 1.-1.86*min(1.,phase/.98)**1.5 + 1.86*min(1.,max(0.,(phase-1.)/2.9))
        tooth = abs(y-jaw) if v["verse"]<3 else abs(abs(y)-abs(jaw))
        put(rgb,i,c["cherry"],(tooth<.31)*near*feast)
        put(rgb,i,c["ivory"],(tooth<.154)*feast*v["depth"][i])
        j = v["rail"]
        teeth = np.cos(25*u+np.pi*(~top))>-.07
        put(rgb,j,c["gold"],teeth*(top | (v["verse"]>=3))*(z>.2)*feast*v["depth"][j])
        put(rgb,j,c["ivory"],teeth*top*face*feast*.65)
    rgb *= s.light*(.21+.79*wind)*(1-.19*glint)
    # The gold chain is pulled one link per syllable. A bright travelling
    # buckle stays with a sustained note and switches posts on the next.
    active = side == (1 if (v["link"]+swing)%2 else -1)
    links = (y*3.75*f.knob["links"] + .5*v["tug"] + .5*side + .24*np.sin(v["time"]*.95))
    ring = np.abs(links-np.rint(links))
    chain = (ring<.148) & (y>-.46-.34*drive)
    power = (.45+.43*glint)*s.hero_light*(.56+.44*wind)
    put(rgb,i,c["gold"],chain*near*power*(.65+.35*active))
    spot = .64-1.25*v["pitch"]-.37*np.sin(min(v["note"],1.5)*2)*(1 if act%2 else -1)
    lock = abs(y-np.clip(spot,-.64,.64))
    put(rgb,i,c["ivory"],(lock<.18+.13*glint)*active*near*(.35+.88*glint)*s.hero_light)
    rgb *= min(1., .17+3*f.energy)
