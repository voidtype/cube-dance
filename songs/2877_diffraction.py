"""Diffused. Two cold slits at the front of an optical bench rock into focus on the lead.
Kicks drive the light forward through the bench. Snares send two orange orders flying
out of each slit, and the growl pulls their spacing open. The build squeezes down to
a hairline. On impact the grating splits the image into a whole ladder of doublets.
The later exposures turn it sideways and leave a black null where the source was."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Diffused - Original", "artist": "The Upbeats", "bpm": 175.0, "seconds": 318}
SWATCHES = {"beam": "#a5fcff", "gas": "#00baff", "blue": "#1546dd", "order": "#ff590d"}
KNOBS = {"spacing": Knob(1., .6, 1.5), "focus": Knob(1., .55, 1.65)}
PADS = {"scatter": Pad("fire", "order"), "rotate": Pad("toggle", "gas")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    # Unwrap the two halves of the image from bottom centre to top centre.
    def halves(u,v):
        return np.where(abs(u)>abs(v), v, np.sign(v)*(2-abs(u))).astype(np.float32)
    face = np.flatnonzero((abs(z)>.77) & (cube.posts | cube.corners | (abs(x)<abs(z))))
    side = np.flatnonzero(cube.rails & (abs(x)>=abs(z)))
    return dict(score=Score(), hero=Hero("lead",350,880), face=face, side=side,
                glass=[(halves(u[face],v[face]), np.sign(u[face])) for u,v in ((x,y),(y,x))],
                rear=z[face]<0, grain=cube.rng.random(len(face)).astype(np.float32),
                along=(1-z[side])*.5, top=y[side]>0, clock=0., target=0., centre=0.,
                shot=9., kick=9., note=9., scatter=99., n=0, pitch=.5, bass=0., start=0, plate=0)


def band(d,half):
    return np.clip((half-abs(d))*38+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",350,880), shot=9.,kick=9.,note=9.,scatter=99.,
                 target=0.,centre=0.,n=0,bass=0.,start=0,plate=0,clock=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,centre=0.,target=0.,n=0,plate=s.drops)
        if f.track and f.track.phrase:
            v["plate"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases)
                             if p.time <= (f.track.elapsed or 0)+.25*s.span)
    count = e.beats-v["start"]
    act = (s.scene+max(0,v["plate"]-1))%4
    turn = (act in (1,3)) ^ f.pad["rotate"].active
    flip = -1 if count//8%2 else 1
    shear = count//16%2 or act==3
    v["clock"] += b
    v["shot"] = 0. if e.snap or s.drop else v["shot"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["scatter"] = 0. if f.pad["scatter"].pressed or s.drop else v["scatter"]+b
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.24):
        v["pitch"],v["note"] = h.pitch,0.
        v["n"] += 1
        v["target"] = flip*(1.26*(h.pitch-.5)+.23*(-1)**v["n"])
    v["centre"] += (v["target"]-v["centre"])*(1-np.exp(-b/.08))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    low = v["bass"]
    t = v["clock"]
    release = min(1.,max(0.,(11-v["scatter"])/3))
    drive = max(s.drive,release)
    chorus = max(release,s.storm*drive)
    open_ = min(1.,max(0.,s.togo/12))
    # Kick pumps a packet from the mirrors to the slits. Upper and lower
    # paths exchange the returning beam every two bars.
    i = v["side"]
    d = v["along"]
    travel = np.where(v["top"]==(flip>0),d,1-d)
    packet = travel-1.06+min(1.25,v["kick"]*1.65)
    lit = band(packet,.12+.055*low)*max(0.,1-v["kick"]*.92)
    echo = (d*(2+int(shear))+.37*t*flip)
    glass = band(echo-np.rint(echo),.045+.05*low)
    rgb[i] += c["gas"]*(lit*(.34+.9*drive))[:,None]
    rgb[i] += c["blue"]*(glass*(.15+.63*drive))[:,None]
    rgb[i] += c["beam"]*(glass*v["top"]*e.air*.64)[:,None]

    i = v["face"]
    u,sign = v["glass"][int(turn)]
    rear = v["rear"]
    weight = np.where(rear,(.18+.38*drive)*((sign==flip) | (release>.1)),1.).astype(np.float32)
    drift = .68*np.sin(.31*t)*(1-drive)+.22*np.sin(.78*t)
    source = (v["centre"]+drift)*open_
    a = u - (source*sign if shear else source)
    a += rear*(.55*np.sin(.48*t)-source*.6)
    # A dark node between each blue and burnt orange pair. The first
    # pair can be seen even in the quiet introduction, out of focus.
    spread = (.68+.27*low+.14*np.sin(t*.36))*f.knob["spacing"]
    spread *= (.58+.42*open_)*(1-.54*max(0.,1-v["scatter"]/.85))
    gap = abs(a)
    order = np.maximum(1,np.rint(gap/spread))
    delta = gap-order*spread
    num = 1+int(drive>.46 and (s.drops or s.opened>32))+int(chorus>.58)
    bright = weight*(order<=num)*(.42+.36*drive+.26*release)
    width = (.078+.027*drive+.026*release)*f.knob["focus"]
    fuzz = (1-drive)*(.35+.65*v["grain"])
    blue = band(delta+.069,width)*bright
    blur = np.clip(1-abs(delta)*4.5,0,1)*fuzz*.55*weight
    gas = band(delta+.095,width*.5)*bright*(.42+.55*low)
    red = band(delta-.165,width*.58)*bright*(.48+.55*chorus)
    # The snare peels the hot half of each doublet away from the source.
    shock = band(gap-.16-v["shot"]*2.9,.105+.06*drive)*max(0.,1-v["shot"]*.76)
    red = np.maximum(red,shock*weight*(.5+.9*drive))
    dim = s.light*(.17+.83*open_)*(1-.2*h.shine)
    rgb *= dim
    # Negative exposure on the return. Light moves onto both lips of the null.
    null = act>=2 and drive>.45
    pos = .24+.35*low if null else 0.
    strike = max(np.exp(-v["note"]/.32),h.level)
    size = (.092+.07*strike+.04*release)*f.knob["focus"]*(.34+.66*open_)
    pin = band(gap-pos,size)
    if null:
        dim = dim*(gap>pos-size)
    power = weight*s.hero_light*(.46+.54*open_)
    gas = gas*dim + band(gap-pos,size*1.48)*power*.62
    white = pin*power*(.36+.85*strike+.25*release)
    blue = (blue+blur)*dim
    red *= dim
    for j in range(3):
        rgb[i,j] = c["gas"][j]*gas+c["beam"][j]*white+c["blue"][j]*blue+c["order"][j]*red
    rgb *= min(1.,.16+3*f.energy)
