"""A cast iron orange press. Bass turns crank the handle down the left
post, squeezing open segments on the beam above the crowd. The kick drives
the cone up, the snare spits juice out of the other side. When the lever
hits the stop the rind splits, a luminous pip comes loose and a shower
fills the trough. The second time the press is tipped upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Orange", "artist": "Ivy Lab/Two Fingers/Amon Tobin", "bpm": 173.0, "seconds": 235}
SWATCHES = {"peel": "#ff4300", "flesh": "#ff9100", "iron": "#922004",
            "sour": "#dfff16", "pip": "#fff8b4"}
KNOBS = {"squeeze": Knob(1, .35, 1.45), "spray": Knob(1, .25, 1.6)}
PADS = {"pip": Pad("fire", "pip"), "crush": Pad("hold", "sour")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Each of the two possible orientations has a crown, a moving arm,
    # a drip rail and a trough. Distances run down from the lid.
    press = []
    for sign in (1,-1):
        up = sign*y
        lid = np.flatnonzero((up>.74)&(z>-.70)&~cube.posts)
        pit = np.flatnonzero((up<-.74)&(z>-.70)&~cube.posts)
        col = np.flatnonzero(cube.posts)
        a = np.where(abs(x[lid])>.77, 1.86-z[lid], abs(x[lid]))
        b = np.where(abs(x[pit])>.77, 1.86-z[pit], abs(x[pit]))
        press.append(dict(lid=lid, radius=a, axis=x[lid], rim=up[lid]>.88,
                          pit=pit, pan=b, surface=up[pit]>-.9, outlet=sign*x[pit]>0,
                          col=col, fall=(1-up[col])*.5, arm=(sign*x[col]<0),
                          face=z[col]>0, shaft=abs(x[col])>.88,
                          angle=np.arctan2(up,x).astype(np.float32)))
    return dict(score=Score(), hero=Hero("bass",45,235), press=press,
                front=np.flatnonzero(z>.74), teeth=0, depth=0., turn=0.,
                kick=8., spit=8., bite=8., pip=99., clock=0., invert=False,
                origin=0, spring=0., nozzle=1, low=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(teeth=0, depth=0., turn=0., kick=8., spit=8., bite=8., pip=99.,
                 clock=0., invert=False, origin=0, spring=0., low=0., hero=Hero("bass",45,235))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    if s.drop:
        num = s.drops
        if f.track and f.track.phrase:
            num = max(num,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.20))
        v.update(invert=num%2==0, teeth=7, depth=1., origin=e.beats, pip=0., spring=1.)
    if s.calm>14 and s.togo>8 and s.since>24:
        v["invert"] = False
    p = v["press"][int(v["invert"])]
    n = e.beats-v["origin"]
    act, counter = s.scene%3, n//8%2
    v["clock"] += dt*(0 if f.freeze else -1 if f.reverse else 1)
    t = v["clock"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.18))
    low = v["low"]
    slam = max(float(f.pad["crush"].held),np.clip((11-s.since)/3,0,1))
    intro = bool(f.track and f.track.phrase and f.track.phrase.kind=="intro")
    go = max(s.drive*(.48 if intro else 1), slam)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["spit"] = 0. if e.snap or s.drop else v["spit"]+dt
    v["bite"] += dt
    if e.snap:
        v["nozzle"] *= -1
    if h.note or (h.on and abs(h.pitch-v["spring"])>.14 and v["bite"]>.28):
        v.update(bite=0., teeth=(v["teeth"]+1)%8, spring=h.pitch)
    if s.calm>6 and not h.on and e.beat:
        v["teeth"] = max(0,v["teeth"]-1)
    bite = np.exp(-v["bite"]/.42)
    target = min(1., max(slam, .76*e.lift, v["teeth"]/7)*f.knob["squeeze"])
    v["depth"] += (target-v["depth"])*(1-np.exp(-dt/(.11 if target>v["depth"] else .46)))
    push = v["depth"]
    v["turn"] += (.18+low*.35)*dt*(1-2*counter)
    # Segments separate at the pith. Each bass attack forces a new
    # bright wedge through to the outside of the fruit.
    i,r = p["lid"],p["radius"]
    spread = .48+.47*push+.23*low+.75*slam
    wedges = r*(3.1+act*.6)+v["turn"]+.15*np.sign(p["axis"])
    seam = abs(wedges-np.rint(wedges))
    peel = (r<spread)&p["rim"]&(seam>.114)
    flesh = (r<spread)&~p["rim"]&(seam>.21)
    rgb[i[peel]] += c["peel"]*(.53+.25*go+.22*bite)
    rgb[i[flesh]] += c["flesh"]*(.44+.35*push+.18*go)
    tooth = (r<spread)&(seam<.074)&(p["axis"]*v["nozzle"]>0)
    rgb[i[tooth]] += c["pip"]*(.31+.59*bite)
    # A descending iron handle and a bright collar round the ram.
    j,d = p["col"],p["fall"]
    front,arm = p["face"],p["arm"]
    stop = .21+.48*push+.064*bite
    rod = arm & front & p["shaft"] & (d<stop-.075)
    rgb[j[rod]] += c["iron"]*(.72+.43*go)
    handle = arm & front & (abs(d-stop)<.085+.047*h.level)
    rgb[j[handle]] = c["peel"]*(.75+.27*bite)
    rgb[j[handle & (abs(d-stop)<.032)]] = c["pip"]*(.59+.38*bite)
    k = min(1.,v["kick"])
    lift = .77-.43*(1-k)**2
    cone = (abs(d-lift)<.075+.063*low) & (front | (go>.6))
    rgb[j[cone]] += c["flesh"]*(.10+.71*(1-k))*(.35+.65*go)
    # Jets separate under gravity. A second nozzle opens in the chorus.
    age = v["spit"]
    stream = ((~arm)&front) | (arm & ~front & (go>.55))
    if n//16%2 or slam:
        stream |= (~front & ~arm)
    fall = .15+.69*min(1.,age/.94)**2
    speed = np.sqrt(d)*3.6-t*(.43+.15*act)+p["shaft"]*.19
    drops = (abs(speed-np.rint(speed))<(.052+.080*low)*f.knob["spray"]) & stream
    rgb[j[drops]] += c["peel"]*(.34+.54*go)
    jet = (abs(d-fall)<.12*f.knob["spray"])&stream
    rgb[j[jet]] += c["sour"]*(max(0.,1-age)*(.33+.46*go))
    # At the stop juice fans across the other side, then runs into a
    # rippled catch tray. The jets break into bands one beat apart.
    if slam:
        wave = d*1.9-s.since*.82+arm*.34+p["shaft"]*.13
        cut = abs(wave-np.rint(wave))
        rgb[j[cut<.165]] += c["flesh"]*(.75*slam)
        rgb[j[(cut<.085)&front]] = c["sour"]*slam
    i,r = p["pit"],p["pan"]
    surface = p["surface"]
    ripple = np.sin(10*r-2.4*t+.36*np.cos(t))
    reach = .34+.55*low+.33*go+.21*push+.63*slam
    # Catch the stream under the spout first. Leave a dry gap between
    # the leading wave and the little splash on the far lip.
    wet = (p["outlet"] | (r<.45) | (slam>.4)) & (r<reach)
    pool = wet & ((surface & (ripple>-.69)) | (ripple>.68))
    rgb[i[pool]] += c["iron"]*(.45+.68*low)
    crest = (abs(r-.32-1.14*k)<.22)&surface&(k<1)
    rgb[i[crest]] += c["flesh"]*((1-k)*.84*go)
    splash = (abs(r-1.1+.94*min(1.,age))<.26)&(~surface)
    rgb[i[splash]] += c["sour"]*(.58*max(0.,1-age)*go)
    if slam:
        rgb[i[(ripple>.0)&surface]] += c["sour"]*(.65*slam)
    rgb *= s.light*(.22+.78*np.clip(s.togo/8,0,1))
    # A single pip bounces across the doorway with diminishing speed.
    v["pip"] += dt
    if f.pad["pip"].pressed or (e.snap and go>.74 and v["pip"]>13 and s.drops):
        v["pip"] = 0.
    age = v["pip"]
    if age<12:
        angle = 1.57+(-1 if v["invert"] else 1)*(2.6*age-.08*age**2)
        i = v["front"]
        dist = np.cos(p["angle"][i]-angle)
        rgb[i[dist>.993]] = c["pip"]*(s.hero_light*min(1.,12-age))
    rgb *= min(1.,.17+f.energy*3.6)
