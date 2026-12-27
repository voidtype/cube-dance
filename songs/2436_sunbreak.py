"""Sometimes the sun finds a hole. Slate cloud banks drift over a tilted
wheat field. A note punches a skylight whose bright footprint jumps along
the facing slope. For eight bars after the drop the front furrow stays
in full sun. Later breaks in the clouds climb a bank, then divide in two."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sometimes", "artist": "Olivier Verhaeghe", "bpm": 120.0, "seconds": 322}
SWATCHES = {"wheat": "#ff8c04", "sun": "#fff693", "slate": "#4546b7",
            "silver": "#b3caff"}
KNOBS = {"breeze": Knob(1., .15, 2.3), "skylight": Knob(1., .55, 1.7)}
PADS = {"part clouds": Pad("fire", "sun"), "west wind": Pad("hold", "slate")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # The front furrow bends up both banks. Height above the field is
    # also the parallax between a hole overhead and the patch it casts.
    region = np.flatnonzero((z>-.74) | ((y<-.76)&(abs(x)<.63)))
    x,y,z = x[region],y[region],z[region]
    post = cube.posts[region]
    bank = np.where(post,np.sign(x)*(2+y),x).astype(np.float32)
    front = (z>.78)
    foot = front & (y<-.78)
    hill = np.flatnonzero(front & ((y<-.78)|post))
    heads = np.flatnonzero(((y<-.8)|post)&(z>.12))
    height = y+.36*x+.29*z
    w = np.where(post, y, np.where(abs(z)>abs(x),x,z))
    return dict(score=Score(), hero=Hero("lead", 307, 575),
                region=region, buf=np.zeros((len(x),3),np.float32), x=x, y=y, z=z, height=height, hill=hill, foot=foot,
                bank=bank[hill], heads=heads, seed=w[heads]*4.6,
                roll=(x+.74*z+.48*y)[heads], ridge=(y<-.76)&(z<-.72)&(abs(x)<.63),
                focus=np.where(front,1.,np.where(z>-.74,.39,0.)).astype(np.float32),
                time=0., air=0., tilt=.38, start=0, verse=0, kick=9.,
                slash=9., side=1, bass=0., window=99., note=9., center=0.,
                previous=0., light=0., pitch=.4)


def band(d, radius, feather=.08):
    return np.clip((radius-abs(d))/feather+.5,0,1)


def tint(rgb, amount, colour):
    for ch in range(3):
        rgb[:,ch] += amount*colour[ch]


def render(f,out):
    v,c = f.state,f.colour
    rgb = v["buf"]
    rgb.fill(0)
    if f.discontinuity:
        v.update(hero=Hero("lead",307,575),kick=9.,slash=9.,note=9.,window=99.,
                 time=0.,air=0.,start=0,verse=0,light=0.,bass=0.,center=0.,previous=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,verse=s.drops,air=0.)
        if f.track and f.track.phrase:
            v["verse"] = max(s.drops, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.11))
    v["window"] = 0. if f.pad["part clouds"].pressed else v["window"]+b
    n = e.beats-v["start"]
    twin = v["verse"]>=3
    high = v["verse"]==2
    gap = min(1.,max(0.,(33-s.since), (5-v["window"])))
    impact = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,impact)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slash"] = 0. if e.snap else v["slash"]+b
    if e.snap:
        v["side"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.21))
    low = float(v["bass"])
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.34):
        v["previous"] = v["center"]
        v["pitch"] = h.pitch
        v["center"] = (round(h.pitch*6)-3)*.71
        v["note"],v["light"] = 0.,1.
    v["light"] = max(v["light"]*np.exp(-b/.66),h.level*.84)
    v["time"] += b
    wind = -1 if (f.pad["west wind"].held or f.reverse) else 1
    v["air"] += wind*b*(.095+.058*go)*f.knob["breeze"]*(not f.freeze)
    t,u = float(v["time"]), float(v["air"])
    x,y,z = v["x"],v["y"],v["z"]
    # Three broad fronts turn from a slope to a crosswind. Parallel
    # cuts through the truss move at different speeds at different heights.
    target = (.56,-.61,1.27,-1.14)[(s.scene+v["verse"])%4]
    v["tilt"] += (target-v["tilt"])*(1-np.exp(-b/5))
    angle = v["tilt"]+.16*np.sin(.54*u)
    d = x*float(np.cos(angle))+y*float(np.sin(angle))+z*float(.53+.15*np.cos(.66*u))
    phase = (d-u+.09*np.sin(4*v["height"]+u))/2.32
    cloud = (phase-np.rint(phase))*2.32
    width = .159+.129*low+.05*go
    shape = band(cloud,width,.102)
    # A clear lane opens in the bank. The second break slopes upwards,
    # the third exposes the same contour on both sides of the valley.
    slope = v["height"]+float(.16*np.cos(u*1.5))
    if high:
        slope = y-.54*x+.28*z+float(.24*np.sin(.44*t))
    if twin:
        slope = y+.72*abs(x)-.39*z+float(.24*np.sin(.4*t))
    clearing = band(slope+.27,.19+.095*impact,.09)*(z>.1)
    sun = np.maximum(v["foot"]*np.float32(gap), clearing*gap)
    shade = shape*(1-sun)
    power = (.49+.36*go+.18*impact)*v["focus"]
    tint(rgb, shade*power, c["slate"])
    # A silver lining slides off one boundary on a clap. The other rim
    # is the broken silhouette of a far field under the clouds.
    if v["slash"]<1.1:
        rim = band(cloud-v["side"]*(width+.39*v["slash"]),.062,.049)
        tint(rgb, rim*power*(1-v["slash"]/1.1)*(1-sun)*.79, c["silver"])
    tint(rgb, v["ridge"]*shape*(.32+.21*low), c["wheat"])
    tint(rgb, sun*(.84+.18*impact+.16*low), c["wheat"])
    # Bass rolls strips of standing wheat downhill. A kick flattens a
    # fan of stalks from its root to its tip. Hats pick out the awns.
    j = v["heads"]
    rip = v["roll"]+.43*u
    gust = np.cos(5*rip-1.43*t)
    grain = v["seed"]+.19*gust+.29*low
    tips = band(grain-np.rint(grain),.09+.054*low,.048)
    patches = tips*np.clip(gust+.23+.53*low,0,1)*(1-shape[j])
    rgb[j] += (patches*v["focus"][j]*(.41+.58*go+.22*e.air))[:,None]*c["wheat"]
    k = v["kick"]
    if k<1.06:
        fan = abs(v["roll"]-.45*((n//8)%3-1)) if n//16%2 else abs(v["roll"])
        rake = band(fan-.12-2.11*k,.18,.10)
        rgb[j] += (rake*(.7+.19*gap)*go*v["focus"][j]*min(1.,(1.06-k)*3))[:,None]*c["sun"]
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(1-.21*v["light"])
    # One warm pool always remains on the near slope. A new tone makes
    # a fresh opening immediately, leaving a smaller pool to close behind.
    i = v["hill"]
    q = v["bank"]
    at = v["center"]+float(.31*np.sin(u*1.63))
    r = (.28+.20*v["light"]+.14*gap)*f.knob["skylight"]
    hole = band(q-at,r,.14)
    if twin and gap:
        hole = np.maximum(hole,band(q+at,r*.81,.14))
    if v["note"]<.77:
        hole = np.maximum(hole,band(q-v["previous"],r*.68,.19)*(.77-v["note"]))
    white = (.32+.56*v["light"]+.17*gap)*s.hero_light
    rgb[i] *= (1-.84*hole)[:,None]
    rgb[i] += (hole*white)[:,None]*(c["sun"]*(.62+.38*gap)+c["wheat"]*(.38-.38*gap))
    out[v["region"]] = rgb*min(1.,.26+3*f.energy)
