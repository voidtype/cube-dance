"""A two-kilowatt film light pushed well past its rating. The harmonica
clicks the lamp hotter on each attack. Bass spreads its beam through smoke,
kick sends a pool skidding across the floor and snare chops it with a shutter.
First chorus blows a single bulb, second splits the beam, last swings both
halves together. A violet arc, a cooling coil and a fresh bulb slides home."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "90 - 01 - Suicide blonde", "artist": "", "bpm": 119.96, "seconds": 232}
SWATCHES = {"wire": "#ff4800", "butter": "#ffae0b", "cream": "#ffe59a",
            "arc": "#bdefff", "pop": "#8022ff"}
KNOBS = {"focus": Knob(1.,.52,1.4), "pan": Knob(0.,-.68,.68)}
PADS = {"blow": Pad("fire","pop"), "split": Pad("toggle","arc")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    top = np.flatnonzero((y>.73)&(z>.71))
    # The filament winds round the four chords of the top beam.
    phase = np.arctan2(y[top]-.88,z[top]-.88)
    return dict(score=Score(), lead=Hero("lead",320,1080), top=top, x=x,y=y,z=z,
                coil=phase-24*x[top], rails=np.flatnonzero((y<-.74)&(z>-.79)),
                sides=np.flatnonzero((np.abs(x)>.74)&(z>.68)),
                depth=np.flatnonzero((z<.71)&(np.abs(x)>.72)&(y>.74)),
                pan=0., target=0., heat=0., pressure=0., count=0, start=0, act=0,
                note=9., pitch=.4, chop=9., pool=9., after=99., hand=1, clock=0.)


def paint(rgb, i, colour, strength):
    j = np.flatnonzero(strength>.006)
    rgb[i[j]] += colour*strength[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",320,1080), heat=0., count=0, start=0, act=0,
                 note=9., chop=9., pool=9., after=99., pan=0., target=0., pressure=0.)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        # Count distinct chorus entrances even if the deck cues into the finale.
        act = s.drops
        if f.track and f.track.phrase:
            act = max(act,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
        v.update(start=e.beats, act=act, after=0., heat=1., count=0)
    else:
        v["after"] += b
    if f.pad["blow"].pressed:
        v["after"] = 8.
    age,act = v["after"],v["act"]
    n = e.beats-v["start"]
    left = 1 if n//8%2==0 else -1
    scene = (s.scene+act)%3
    twin = f.pad["split"].active or (act==2 and age<8) or (n//16%2 and scene==2)
    glare = min(1., max(0.,(8-age)*2))
    arc = max(0.,1-(age-8)/1.1) if age>=8 else 0.
    bulb = np.clip((age-11)/2,0,1) if age>=8 else 1.
    go = max(glare,s.drive)
    alive = min(1.,.19+3*f.energy)
    v["clock"] += b*(-1 if f.reverse else 1)
    v["note"] += b
    v["pool"] = 0. if e.kick or s.drop else v["pool"]+b
    v["chop"] = 0. if e.snap else v["chop"]+b
    if e.snap:
        v["hand"] *= -1
    if h.note or (h.on and v["note"]>.27 and abs(h.pitch-v["pitch"])>.17):
        v.update(note=0., pitch=h.pitch, count=v["count"]+1)
        v["heat"] = min(1.,v["heat"]+.29+.32*h.pitch)
        # The operator follows each bent note to a new mark on the floor.
        v["target"] = left*(.42+.4*h.pitch)*(-1 if v["count"]%2 else 1)
    v["heat"] *= np.exp(-b/(3.8 if h.on else 1.55))
    v["pressure"] += (min(1.,e.rumble)-v["pressure"])*(1-np.exp(-b/.18))
    v["pan"] += (v["target"]-v["pan"])*(1-np.exp(-b/.27))
    heat = max(glare,v["heat"])
    hit = np.exp(-v["note"]/.36)
    kick = max(0.,1-v["pool"]/.98)
    chop = max(0.,1-v["chop"]/.81)
    bass = v["pressure"]
    lamp = c["butter"]+(c["cream"]-c["butter"])*min(1.,heat*1.6)
    lamp = lamp+(c["arc"]-lamp)*max(0.,2.8*heat-1.8)
    # Four barn doors. Opposite shutters trade places after eight beats.
    lean = .56*left*np.sin(v["clock"]*.77) if scene==1 else v["pan"]*.65
    if glare:
        lean = (.43*np.sin(age*1.57) if act<3 else .83*np.cos(age*.785))
    lean += f.knob["pan"]
    source = .32*lean+.19*left*np.sin(.43*v["clock"])
    reach = (.57+.48*bass+.27*glare+.19*hit)*f.knob["focus"]
    power = (.34+.44*go+.19*glare)*bulb
    build = min(1.,max(.08,s.togo/8))
    # The kick knocks the bottom shutter open. A dark central shutter
    # separates the two pools, leaving bright copper at the cut.
    i = v["rails"]
    u,z = v["x"][i],v["z"][i]
    mid = lean+.24*kick*v["hand"]
    d = np.abs(u-mid)
    if twin:
        d = np.abs(d-.61)*2.05
    slit = reach+.33*kick-d
    front = z>.43-.94*kick-.43*glare+.21*u*left
    pool = (slit>0)*front
    if twin:
        pool &= np.abs(u-mid)>.17+.09*chop
    paint(rgb,i,c["butter"],pool*power*(.55+.39*bass))
    paint(rgb,i,lamp,pool*(slit<.16+.42*kick)*power*(.38+.56*kick))
    paint(rgb,i,c["wire"],(np.abs(slit)<.083)*front*power)
    # The beam crosses the front posts. Its two hard diagonal cuts slide
    # independently and the snare shears off the top of one of them.
    i = v["sides"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    side = np.sign(x)
    aim = side*lean if not twin else .26+.18*side*np.sin(v["clock"]*1.57)
    elevation = -.41+.59*aim+.27*bass+.36*kick+.26*glare
    if n//16%2:
        elevation += .25*side*left
    upper = elevation+.47*reach-.60*chop*(side==v["hand"])
    lower = elevation-.56*reach-.31*glare
    cut = y+.31*(z-.84)*left
    lit = (cut>lower)&(cut<upper)
    smoke = .54+.26*np.cos(9*cut-2.3*v["clock"]+3*x)+.18*np.sin(17*cut+v["clock"])
    beam = c["butter"] if not glare or act==1 else .65*c["arc"]+.35*c["butter"]
    paint(rgb,i,beam,lit*smoke*power)
    if act>=3 and glare:
        # A blade of blue-white light passes from one post to the other.
        stripe = np.abs(y-.85*np.sin(age*1.57)*side)<.28
        paint(rgb,i,c["arc"],stripe*power*.86)
    paint(rgb,i,lamp,lit*(cut>upper-.12-.35*chop)*power*(.57+.38*chop))
    paint(rgb,i,c["wire"],(np.abs(cut-lower)<.093)*power)
    # A hinged reflector throws a second cut backwards through the haze.
    i = v["depth"]
    d = v["z"][i]-.54+.94*chop+.25*left*np.sign(v["x"][i])
    paint(rgb,i,c["butter"],(np.abs(d)<.13+.35*glare)*power*(.43+.48*chop))
    if arc:
        # The socket arcs out across the uprights as the filament breaks.
        i = v["sides"]
        dist = 1-v["y"][i]+np.abs(v["x"][i]-source)*.25
        paint(rgb,i,c["pop"],(np.abs(dist-2.65*(1-arc))<.58)*min(1.,arc*2))
    rgb *= s.light*build*(1-.22*hit)
    # A black surround makes the source read as a single bright panel.
    i = v["top"]
    x = v["x"][i]
    u = x-source-left*(1-bulb)*1.65
    width = .19+.11*bass+.15*hit+.23*glare
    edge = np.abs(u)
    if twin:
        edge = np.abs(np.abs(x-.49*source-left*(1-bulb)*1.65)-.44)
        width = min(.31,.59*width)
    housing = edge<width+.13
    rgb[i[housing]] *= .06
    punch = (.53+.53*hit+.25*h.level+.39*glare)*bulb
    paint(rgb,i,lamp,(edge<width)*punch*s.hero_light*(.48+.52*build))
    paint(rgb,i,c["wire"],(np.abs(edge-width-.06)<.035)*bulb*s.hero_light)
    coil = np.cos(v["coil"]+1.7*v["clock"])>-.17
    wire = (np.abs(x-source)<.64)*coil
    paint(rgb,i,c["wire"],wire*(1-bulb)*(.9-.48*min(1.,max(0.,age-8)/3)))
    paint(rgb,i,c["pop"],(np.abs(x-source)<.86)*arc)
    rgb *= alive
