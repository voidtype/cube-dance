"""HYPNOSIS. Chatoyance in a slab of tiger's eye. Tilt the stone on the bass
and a silky gold slit follows a little late across two cut faces. Syllables
pinch it to a hairline, the clap blinks one lid, the kick spreads the rings
in the cut. In a break only a sleepy eye and its blue reflection remain.
At the drop the slit dilates into a huge oval with a second sideways pupil.
The second opening splits the pupils and they look in opposite directions.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "HYPNOSIS", "artist": "AYYBO, ero808", "bpm": 125.0, "seconds": 158}
SWATCHES = {"ochre": "#bc5804", "gold": "#ffce30", "silk": "#fffbd4",
            "stone": "#006871", "glint": "#13e5cf"}
KNOBS = {"gaze": Knob(1,0,1.45), "cut": Knob(1,.48,1.52)}
PADS = {"blink": Pad("fire","silk"), "double": Pad("hold","glint")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T.copy()
    sides = cube.rails & (abs(x)>abs(z))
    face = (z>0)&~sides
    i = np.flatnonzero(face)
    # Wavy mineral laminae continue from the face round each cheek.
    grain = 2.6*y+.63*x+.47*z+.28*np.sin(5*x-2*y+z)+.08*np.sin(11*y+3*x)
    return dict(hero=Hero("voice",260,575), score=Score(), grain=grain,
                x=x,y=y,z=z,face=i,post=cube.posts[i],rim=cube.corners,
                front=face,layer=np.where(face,1.,np.where(sides,.69,.08)).astype(np.float32),
                depth=.38*(1-z)**2+y*y,drop=0,rail=np.flatnonzero(sides),tick=0.,low=0.,
                kick=9.,snap=9.,word=9.,lid=1,look=0.,catch=0.,start=0,pitch=.5)


def light(rgb, tone, amount, i=None):
    j = np.flatnonzero(amount>.012)
    rgb[j if i is None else i[j]] += tone*amount[j,None]


def band(d,half):
    return np.clip(.5+22*(half-abs(d)),0,1)


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("voice",260,575),kick=9.,snap=9.,word=9.,look=0.,
                 catch=0.,low=0.,start=0,drop=0,tick=0.,pitch=.5)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    w["tick"] += b
    w["word"] += b
    w["snap"] += b
    w["kick"] += b
    if s.drop:
        w.update(start=e.beats,kick=0.,look=0.,catch=0.,drop=s.drops)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            w["drop"] = max(s.drops,sum(p.kind=="chorus" and
                            (not j or phrases[j-1].kind!="chorus")
                            for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    if e.kick:
        w["kick"] = 0.
    if e.snap or f.pad["blink"].pressed:
        w.update(snap=0.,lid=-w["lid"])
    if h.note or (h.on and abs(h.pitch-w["pitch"])>.19 and w["word"]>.24):
        w.update(word=0.,pitch=h.pitch)
    n = e.beats-w["start"]
    k, clap, t = w["kick"],w["snap"],w["tick"]
    skew = 1 if n//8%2 else -1
    twice = (w["drop"]>=2 and s.storm>.5) or f.pad["double"].held
    burst = max(0.,min(1.,(10-s.since)/2))
    openeye = max(burst, .69*s.storm if s.drops else 0.,float(f.pad["double"].held))
    go = max(burst,s.drive)
    build = min(1.,max(0.,s.togo/8))
    word = max(np.exp(-w["word"]/.26),h.level*.83)
    w["low"] += (e.rumble-w["low"])*(1-np.exp(-b/.18))
    low = w["low"]
    look = (.44*np.sin(t*np.pi/(4 if go>.5 else 9))+.45*(w["pitch"]-.4))*skew
    w["look"] += (look-w["look"])*(1-np.exp(-b/.22))
    w["catch"] += (w["look"]-w["catch"])*(1-np.exp(-b/.55))
    gaze = w["catch"]*f.knob["gaze"]*(1-.7*burst)*build
    # The planes shear apart as the sub moves. Their fine bright edges
    # catch the offbeat separately on the short sides of the stone.
    x,y,z = w["x"],w["y"],w["z"]
    strata = w["grain"]+(1.12*low+.64*w["look"])*x+.31*np.sin(t*.73+z*3)
    if n//16%2:
        strata += .55*np.sin(3*x+2*y+t*.52)
    strata *= f.knob["cut"]
    vein = abs(strata-np.rint(strata))
    width = .032+.054*low+.012*go
    strength = w["layer"]*(.51+.43*go)
    light(rgb,c["stone"], (vein<width)*strength*(1.26+.42*low))
    light(rgb,c["ochre"], (abs(vein-width)<.022)*strength*(.65+.45*low))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else t%1
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,3*e.air)
    i = w["rail"]
    light(rgb,c["glint"], (abs(vein[i]-.36)<.084)*hat*(.26+.6*go),i)
    # Kick makes a new growth ring in the polished surface, starting on
    # the flats and reaching the eight corners just before the next beat.
    radius = np.sqrt((x-.17*gaze)**2+w["depth"])
    shell = radius-(.92+.77*min(1.,k))
    light(rgb,c["gold"],band(shell,.059)*max(0.,1-k)*(.29+.56*go)*w["layer"])
    # Upper and lower lids alternate. A clap pulls the lid over the eye
    # then it rebounds leaving a bluish rim at the side of the cut.
    i = w["face"]
    u,v = x[i],y[i]
    blink = max(0.,1-clap/.73)
    lid = w["lid"]*v-.22*skew*u*u
    edge = lid-(.93-1.57*blink)
    light(rgb,c["glint"],band(edge,.115)*blink*(.52+.55*go),i)
    light(rgb,c["gold"],(w["rim"]&(y*w["lid"]>0)&(z>0))*blink*.66)
    rgb *= s.light*(.16+.84*build)*(1-.36*word)

    # Outer ellipse traced by four arcs. Its major axis changes sides
    # with the second opening. The split pupil is reflected in the posts.
    a = u-gaze
    height = .36*np.sin(.86*t)+.33*(low-.44)
    r = v-height*.37
    iris = np.sqrt((a/(1.1+.17*e.thump))**2+(r/(1.16+.08*low))**2)
    if twice:
        iris = np.sqrt(((u+gaze*.42)/1.19)**2+(r/1.09)**2)
    lip = band(iris-1.,.032+.025*burst)
    shine = (.11+.89*openeye)*(.62+.32*go)
    light(rgb,c["gold"],lip*shine*build*s.light,i)
    # Pupil across the two horizontal rails, seen end-on as a brilliant
    # pair of cuts in the grain. Voice closes it and strikes a pale core.
    off = abs(a)
    if twice:
        off = abs(off-.31-.16*e.thump)
    wide = .078+.161*(1-word)+.082*openeye
    if twice:
        wide *= .62
    slit = band(off,wide)*(~w["post"])
    core = band(off,.044+.024*word)*(~w["post"])
    mask = (1-.77*blink*(lid>0))*(.5+.5*build)*s.hero_light
    surround = (~w["post"]) & (off<wide+.15)
    rgb[i[surround]] *= .035
    light(rgb,c["gold"],slit*mask*(.62+.27*h.level),i)
    light(rgb,c["silk"],core*mask*(.63+.61*word),i)
    across = v-height*np.where(u>0,skew,1.)
    if twice:
        across = abs(across)-.24
    inner = band(across,.08+.125*(1-word))*w["post"]
    if openeye>.4:
        rgb[i[w["post"] & (abs(across)<.26)]] *= .04
    light(rgb,c["glint"],inner*openeye*s.hero_light,i)
    light(rgb,c["silk"],band(across,.05)*w["post"]*openeye*(.53+.52*word)*s.hero_light,i)
    rgb *= min(1.,.22+3*f.energy)
