"""Basserwiser. Each low jab flicks a stack of beer mats off the bar.
The bass leans the stack and the little nasal lead picks out one cream edge.
A clap catches the cards between four fingers. The hats leave wet rings.
The first big throw fans them out from the bar to the roof. On the next
they turn sideways as well. One escapes and rolls off down the skirting.
In the break the stack balances on one corner above its own reflection.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Basserwiser", "artist": "Maksim Dark", "bpm": 125.0, "seconds": 421}
SWATCHES = {"bottle": "#ad3103", "beer": "#ff8706", "head": "#ffebba"}
KNOBS = {"gap": Knob(1., .72, 1.42), "elbow": Knob(1., 0., 1.8)}
PADS = {"throw": Pad("fire", "head"), "spill": Pad("fire", "beer")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Project the tilted pack onto both end frames, and into the returns.
    rim = np.flatnonzero(cube.posts | cube.corners | (cube.rails & (abs(z) > abs(x))))
    bar = np.flatnonzero(cube.rails & (y < 0))
    hand = np.flatnonzero(cube.rails & (y > 0))
    edge = np.where(abs(x) < abs(z), x, z)
    roll = np.where(abs(x) < abs(z), np.where(z>0, x, 4-x),
                    np.where(x>0, 2-z, 6+z))
    return dict(hero=Hero("lead", 320, 690), low=Hero("bass", 55, 210), score=Score(),
                frame=rim, x=x[rim], y=y[rim], back=z[rim]<0, post=cube.posts[rim],
                bar=bar, wet=edge[bar], along=roll[bar], near=z[bar]>.72,
                hand=hand, reach=edge[hand], palm=z[hand]>.72, face=z[rim]>.72,
                t=0., kick=9., catch=9., spill=99., throw=99., lift=.5, tilt=0.,
                first=0, side=1, note=9., card=0, lean=0., last=.5, deck=0)


def paint(rgb, i, hue, gain):
    j = np.flatnonzero(gain>.009)
    rgb[i[j]] += gain[j,None]*hue


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(t=0., kick=9., catch=9., spill=99., throw=99., first=0, lean=0.,
                 note=9., tilt=0., deck=0, hero=Hero("lead",320,690), low=Hero("bass",55,210))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    bass = v["low"].hear(f.audio, e, f.dt, s.span)
    for key in ("t","kick","catch","spill","throw","note"):
        v[key] += b
    if s.drop or f.pad["throw"].pressed:
        v.update(throw=0., first=e.beats, spill=99., deck=s.drops)
        if s.drop and f.track and f.track.phrase:
            v["deck"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1)
    if v["throw"]-b < 5 <= v["throw"] or f.pad["spill"].pressed:
        v["spill"]=0.
    n = e.beats-v["first"]
    act, switch, extra = (n//32+v["deck"])%4, n//8%2, n//16%2
    if e.kick or s.drop:
        v.update(kick=0., lift=.65+.26*e.rumble+.12*switch)
    if e.snap:
        v.update(catch=0., side=-v["side"])
    if bass.note:
        v["lean"] = (1 if switch else -1)*(.16+.39*bass.pitch)
    v["lean"] *= np.exp(-b/.48)
    v["tilt"] += (v["lean"]-v["tilt"])*(1-np.exp(-b/.1))
    if h.note or (h.on and abs(v["last"]-h.pitch)>.2 and v["note"]>.22):
        v.update(note=0., card=v["card"]+1, last=h.pitch)

    t, k, a = v["t"], v["kick"], v["throw"]
    wide = min(1., max(0., (12-a)/3))
    drive = max(s.drive, wide)
    build = min(1., max(0.,1-s.togo/10))
    power = (.24+.53*drive+.23*wide)*(1-.73*build)
    # A quick flip about the long edge. The far side lags behind the hand.
    u = min(1.,k*(1.32 if extra else 1.06))
    hop = 4*u*(1-u)
    x, y, back = v["x"], v["y"], v["back"]
    height = -.46+.16*np.sin(t*.62)+drive*hop*v["lift"]
    tilt = v["tilt"]*f.knob["elbow"]+.14*np.sin(t*.81)
    angle = tilt + (1-2*switch)*np.pi*drive*hop*(.47 if act in (0,3) else .21)
    if a<8:
        # The whole pack turns over, then hangs edge-on before the catch.
        angle = np.pi*min(2.,a/1.86)*(1 if v["deck"]%2 else -1.5)+tilt*.55
        height = .17*np.sin(a*1.57)
    axis = (x*np.sin(angle) + y*np.cos(angle))
    if act==2 and a>=8:
        axis = y + abs(x)*tilt + x*(hop-.5)*.74
    if act==3 and a>=8:
        axis = abs(y+.23*np.sin(t))-.50 + x*tilt
        height *= .58
    d = axis - height + back*(.2+.20*bass.level)
    gap = (.325-.049*extra+.045*(act==2))*f.knob["gap"]
    count = 1+min(2, n%16//5) if drive>.4 else 1
    count = max(count, 4 if wide else 1)
    cell = np.rint(d/gap)
    offset = (d-cell*gap)/gap
    visible = (abs(cell)<=count) & (v["post"] | (abs(d)<.89) | (wide>0))
    weight = np.where(back, .32*drive*(.4+.6*extra), 1.)*power
    # Leave the horizontal rails to the prints and fingers until the throw.
    visible &= v["post"] | (abs(x)>.79) | (wide>0) | (abs(np.sin(angle))>.53)
    body = visible & (abs(offset)<.206+.052*bass.level)
    lip = body & (offset>.088)
    i = v["frame"]
    paint(rgb,i,c["bottle"],body*weight*(.8+.32*e.thump))
    paint(rgb,i,c["beer"],lip*weight*(.74+.32*wide))
    # A hand closes in from alternate sides, four separated fingers.
    q = v["reach"]*v["side"]
    sweep = min(1.,v["catch"]*3.3)
    if extra:
        q = abs(q)*2-1
    fingers = (abs(q-.72+.97*sweep)<.62) & (np.sin(20*q-4*sweep)>.03)
    grip = max(.0,1-v["catch"]/1.18)
    paint(rgb,v["hand"],c["beer"],fingers*(.14+.95*grip)*power*(.36+.64*v["palm"]))
    # Amber prints on the bar. Sub pushes the two rims apart. Hats catch their edges.
    r = abs(v["wet"]-.23*np.sin(.4*t)) if not switch else abs(v["wet"])
    rim = abs(r-.18-.41*bass.level)
    light = (.26+.74*v["near"])*power
    paint(rgb,v["bar"],c["beer"],(rim<.136+.06*e.rumble)*light)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = min(1.,3*e.air)*max(0.,1-abs(phase-.52)*4.9)
    paint(rgb,v["bar"],c["head"],(abs(rim-.21)<.065)*light*hat)
    if v["spill"]<7:
        p = v["spill"]
        dist = abs((v["along"]+1-2.5*p+.13*p*p+4)%8-4)
        paint(rgb,v["bar"],c["head"],(abs(dist-.17)<.084)*min(1.,7-p))
    rgb *= s.light
    # A single raised cream card jumps up and down the pack with the lead.
    pick = int(round((2*v["last"]-1)*count))
    if v["card"]%2:
        pick = min(count,pick+1) if pick<count else pick-1
    accent = max(h.level,.98*np.exp(-v["note"]/.48))
    mark = (cell==pick)&(abs(offset)<.34)&v["face"]
    if np.count_nonzero(mark)<94:
        # When the card is edge-on, its foreshortened tip is still visible.
        tip = .55*np.sin(t*.8)+.22*(2*v["last"]-1)
        mark |= v["face"] & v["post"] & (abs(y-tip*np.sign(x))<.105)
    paint(rgb,i,c["head"],mark*(.52+.56*accent)*s.hero_light*(1-.48*build))
    if wide:
        paint(rgb,i,c["head"],lip*wide*v["face"]*.75*s.hero_light)
    rgb *= min(1.,.14+3.4*f.energy)
