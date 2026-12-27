"""Amongst the Crowd. The front row wears lilac wristbands, one pair peach
with pearl clasps. It rises on the melody and the other wrists copy it a few
at a time. First drop, a stadium wave rolls away from those two hands. Second
drop, all the hands clap together then two halves of the crowd trade claps."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Amongst the Crowd", "artist": "Etherwood", "bpm": 165.0, "seconds": 312}
SWATCHES = {"lilac": "#702bff", "plum": "#681bba", "peach": "#ff491a", "pearl": "#ffead0"}
KNOBS = {"sway": Knob(1,.15,1.45), "cuffs": Knob(1,.6,1.4)}
PADS = {"clap": Pad("fire","pearl"), "encore": Pad("fire","peach")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Each spectator has a seat on one of two square balconies or a side aisle.
    scale = np.maximum(abs(x),abs(y))
    u,v = x/scale,y/scale
    arc = np.where(v>=abs(u),1+u,np.where(u>=abs(v),3-v,np.where(-v>=abs(u),5-u,7+v)))
    aisle = cube.rails & (abs(z)<abs(x))
    pos = np.where(aisle,(1+z)*1.35+24+3*(x>0)+6*(y>0),
                   1.5*arc+12*(z<0))
    # Seats 0-11 face the audience. Keep the black spaces between neighbours.
    seat = np.floor(pos).astype(int)%36
    j = np.arange(36)
    return dict(score=Score(), hero=Hero("lead",315,645), seat=seat,
                local=(pos-np.floor(pos)-.5).astype(np.float32), j=j,
                tilt=cube.rng.uniform(0,6.28,36), speed=cube.rng.uniform(.43,.91,36),
                front=j<12, aisle=j>=24, row=j%12,
                clock=0., phase=0., start=0, clap=9., kick=9., wave=99.,
                leader=1, age=9., pitch=.4, bass=0., count=0,
                shine=np.zeros(36), strength=np.zeros(36), origin=1)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",315,645),start=0,clap=9.,kick=9.,wave=99.,
                 age=9.,count=0,leader=1,bass=0.,phase=0.)
        a["shine"].fill(0)
        a["strength"].fill(0)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["clock"] += b
    a["phase"] += b*(.43+.35*s.drive)
    a["age"] += b
    a["wave"] += b
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["clap"] = 0. if e.snap or f.pad["clap"].pressed or s.drop else a["clap"]+b
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.23))
    if s.drop:
        a["start"] = e.beats
        a["count"] += 1
        if f.track and f.track.phrases:
            a["count"] = max(a["count"],sum(p.kind=="chorus" and
                (k==0 or f.track.phrases[k-1].kind!="chorus")
                for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    n = e.beats-a["start"]
    second = a["count"]>=2
    act = (n//32+2*second)%4
    # A change of pitch within a held line can pass the solo to the next pair.
    if h.note or (h.on and abs(a["pitch"]-h.pitch)>.19 and a["age"]>.4) or s.drop:
        a["pitch"] = h.pitch
        row = (10,11,0,1,2,3,4,5,6,7,8,9) if act%2 else (7,8,9,10,11,0,1,2,3,4,5,6)
        dest = row[int(11*h.pitch)]
        a["leader"] = dest if dest!=a["leader"] else (dest+1)%12
        a["age"] = 0.
        a["shine"][a["leader"]] = 1.
    if s.drop or f.pad["encore"].pressed or (e.beat and n%8==0 and s.drive>.6):
        a["wave"], a["origin"] = 0., a["leader"]
    a["shine"] *= np.exp(-b/1.6)
    j,row,front = a["j"],a["row"],a["front"]
    standing = np.clip((10-s.since)/2,0,1)
    drive = max(s.drive,standing)
    full = max(s.storm,standing)
    # The first wave travels round the two stands in the same direction, then
    # splits left and right. The other stand is always a few seats late.
    away = (row-a["origin"])%12
    if act in (1,2):
        away = np.minimum(away,12-away)*2
    elif n//8%2:
        away = (-away)%12
    lag = a["wave"]-away*.46-(~front)*1.06
    crest = np.exp(-((lag-.65)/1.12)**2)
    wave = crest*(.53+.47*drive)
    lead = j==a["leader"]
    voice = np.maximum(a["shine"],lead*(.53+.47*h.level))
    # The hands sway independently until the crowd catches the tune.
    agree = max(standing, .73*full, e.lift)
    t = a["phase"]
    own = np.sin(a["tilt"]+a["speed"]*a["clock"])
    mass = np.sin(t+.45*row*(act!=2))*(np.where(row<6,1.,-1.) if second else 1.)
    tilt = ((1-agree)*own+agree*mass)*.126*f.knob["sway"]
    # The kick lifts the pairs from the floor. The snare folds them in,
    # starting in front and reaching the far row a quarter beat later.
    height = np.abs(row-7)%12
    height = np.minimum(height,12-height)/6
    rise = np.maximum(0,1-abs(a["kick"]-.54*height)*2.05)
    delay = (~front)*.23
    clap = np.clip(1-abs(a["clap"]-delay-.10)*2.4,0,1)
    if second and s.since>8 and n//16%2:
        clap *= np.where((row<6)==bool(n//2%2),1.,.16)
    clap = np.maximum(clap,.8*standing*second*np.exp(-s.since/.65))
    low = a["bass"]
    # First night, open arms passing a broad flare. On the return, hold
    # the first clap and let it echo between the two stands.
    if standing and not second:
        clap *= .38
    if standing and second:
        clap = np.maximum(clap,np.clip(2.1-s.since,0,1))
    gap = (.186+.035*own+.05*wave)*(1-.87*clap)
    tilt += .084*rise*drive+.065*voice*np.sin(2*t)
    radius = (.046+.021*low+.018*drive+.058*wave+.014*standing)*f.knob["cuffs"]
    radius += .058*voice+.021*clap+.062*clap*standing*second
    rel = (a["local"]-tilt[a["seat"]]).astype(np.float32)
    dist = abs(abs(rel)-gap[a["seat"]])
    band = np.clip((radius[a["seat"]]-dist)*52+.5,0,1)
    # The aisles fill only as people join in. Leave the lead pair and its
    # two neighbours moving during the quiet middle verse.
    want = np.where(front,1.,np.where(a["aisle"],.72,.56)*drive)
    want *= np.where(front | (j%2==n//8%2) | (full>.6),1.,.14)
    if full<.6:
        want *= np.where(front, np.where((row+n//8)%3==0,.09,1.), .74)
    if s.calm>4:
        want *= np.where(front & (abs((row-a["leader"]+6)%12-6)<3),1.,.16)
    want = np.maximum(want,voice)
    a["strength"] += (want-a["strength"])*(1-np.exp(-b/(.14 if standing else .65)))
    power = (.43+.17*low+.24*rise+.19*clap+.23*standing)*a["strength"]
    warm = np.maximum(wave,voice)
    if second:
        warm = np.maximum(voice, (.94-.85*wave)*full*np.where(front,1.,.53))
        warm = np.where(lead,.08,warm)
    cloth = c["plum"]+(c["lilac"]-c["plum"])*(.24+.76*drive)
    tone = cloth+(c["peach"]-cloth)*warm[:,None]
    power *= s.light*(.29+.71*np.clip(s.togo/8,0,1))
    power = np.maximum(power,voice*s.hero_light)
    rgb += (power[:,None]*tone)[a["seat"]]*band[:,None]
    # A pearl clasp on the inner edge. The two clasps meet on the clap.
    seam = abs(abs(rel)-np.maximum(0,gap-.55*radius)[a["seat"]])
    clasp = np.clip((.034+.031*lead)[a["seat"]]*42-seam*42+.5,0,1)
    hot = np.maximum(voice*1.32, .25*clap+.50*wave)*power
    rgb += c["pearl"]*(clasp*hot[a["seat"]])[:,None]
    rgb *= min(1.,.28+3*f.energy)
