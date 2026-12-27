"""Ghost Train. Nothing on the rusty tracks except a dent coming towards you on
each kick. The signal drops to green, the whistle draws a frost line up the
platform arch and the snare blows ochre leaves off the sleepers. The missing
train arrives as black windows punched through the frost, first from behind,
then on both tracks in opposite directions. Only the red lamp stays behind.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ghost Train - Original", "artist": "DJ Zinc, Dave Spoon", "bpm": 128.0, "seconds": 254}
SWATCHES = {"rail":"#af3916", "leaf":"#ff991b", "frost":"#44c4cb", "mist":"#abfff5",
            "stop":"#ff1007", "clear":"#04f357"}
KNOBS = {"wheelbase": Knob(1,.65,1.65), "draught": Knob(1,.35,1.75)}
PADS = {"whistle":Pad("fire","mist"), "signal":Pad("hold","clear")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    rail = np.flatnonzero(cube.rails & (np.abs(x)>np.abs(z)))
    lintel = np.flatnonzero(cube.rails & (np.abs(x)<=np.abs(z)))
    joint = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("lead",300,845), x=x,y=y,z=z,post=post,
                rail=rail,lintel=lintel,joint=joint,
                lane=(abs(x[post])+abs(z[post])>1.86).astype(np.float32),
                leaf=cube.rng.random(cube.n).astype(np.float32),
                clock=0., wheel=0., kick=9., gust=9., breath=9., arrive=99.,
                passage=0, last=None, ready=False, pitch=.5, side=1, bass=0.)


def paint(rgb,i,colour,value):
    a = np.flatnonzero(value>.01)
    rgb[i[a]] += colour*value[a,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,gust=9.,breath=9.,arrive=99.,last=None,ready=False,
                 passage=0,bass=0.,hero=Hero("lead",300,845))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    # The deck labels all three arrivals as bridges or verses.
    t = f.track
    name = t.phrase.name if t and t.phrase else None
    waiting = ("Verse 1","Verse 3","Verse 5")
    if name != v["last"]:
        v["ready"] = v["last"] in waiting and name in ("Bridge","Verse 2")
        v["last"] = name
    togo = (t.next_phrase_in/s.span if name in waiting and t.next_phrase_in is not None else 99.)
    v["arrive"] += b
    if s.drop or (v["ready"] and (e.kick or e.beat) and e.rumble>.17) or (e.drop and v["arrive"]>24):
        v.update(ready=False,arrive=0.,passage=v["passage"]+1,wheel=0.)
    age = v["arrive"]
    rush = min(1.,max(0.,(13-age)/4))
    go = max(s.drive,rush)
    n = int(age) if age<96 else e.beats
    back = (n//8)%2
    double = v["passage"]%2==0 and v["passage"]>0
    v["clock"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    low = v["bass"]
    v["kick"] = 0. if e.kick or age==0 else v["kick"]+b
    v["gust"] = 0. if e.snap else v["gust"]+b
    v["wheel"] += b*(.12+.48*go+.38*low+.27*rush)*(1 if not back else -1)
    v["breath"] += b
    if h.note or f.pad["whistle"].pressed or age==0:
        v.update(breath=0.,pitch=h.pitch,side=-v["side"])
    blow = v["breath"]
    signal = max(float(f.pad["signal"].held),min(1.,max(0.,(16-togo)/2)),
                 min(1.,max(0.,6-age)))
    # Two rails seen in perspective. A missing joint rolls forward with
    # a bright lip on either side. The roof catches the same dent late.
    i = v["rail"]
    z,y,x = v["z"][i],v["y"][i],v["x"][i]
    floor = y<0
    way = np.where((x>0)&double,-1.,1.)
    gap = abs(.5+.5*z*way-1.35*v["kick"]+.15*(~floor))
    sleepers = np.sin(18*z+v["wheel"]*2)>.12
    paint(rgb,i,c["rail"],(gap>.13)*floor*(.43+.57*low)*(.11+.89*sleepers))
    paint(rgb,i,c["leaf"],(abs(gap-.19)<.097)*(.48+.52*go)*(floor| (go>.5)))
    windows = np.sin(8*z*f.knob["wheelbase"]-way*5*v["wheel"])>.53
    paint(rgb,i,c["frost"],(~floor)*windows*(.25+.35*go+.34*rush)*(.14+.86*(z>0)))
    # A pressure wave pushes the carriage outlines from inner rods to outer.
    i = v["post"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    near = z>0
    shift = (x>0)*(n//16%2)*.43
    bend = np.sin(3.14*(v["wheel"]+.32*z)+.9*y+shift)
    rod = np.where((bend>0)==(v["lane"]>0),1.,.36)
    track = y*(np.sign(x) if double or n//32%2 else 1.)
    if n//16%2:
        track = abs(y)*1.45
    u = (1.38+.42*back)*track*f.knob["wheelbase"]-.83*v["wheel"]+.24*z+shift
    sill = abs(u-np.rint(u))
    width = .076+.083*low+.044*rush
    force = np.where(near,1.,.20)*(.19+.48*go+.33*rush)
    paint(rgb,i,c["frost"],(sill<width)*rod*force)
    paint(rgb,i,c["mist"],(sill<.048)*force*(.23+.39*rush))
    # The gust lifts discrete leaves at different speeds, then drops them.
    a = v["gust"]*f.knob["draught"]
    leaf = v["leaf"][i]
    drift = abs(y+.89-(1.7+.55*leaf)*np.sin(min(np.pi,a*2.8))**2)
    paint(rgb,i,c["leaf"],(drift<.28)*(leaf>.32)*max(0,1-a*.84)*(.3+.75*go))
    # Semaphore on the rear left and a red reflection shivering under it.
    lamp = .59-.82*signal
    tone = c["stop"]*(1-signal)+c["clear"]*signal
    mask = (~near)&(x<0)
    rgb[i[mask]] *= .15
    paint(rgb,i,tone,mask*(abs(y-lamp)<.19)*1.)
    paint(rgb,i,c["rail"],mask*(y<lamp-.2)*.13)
    i = v["lintel"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    puddle = abs(x+.48*np.cos(1.2*v["clock"])+.12*np.sin(28*x+v["wheel"]*9))
    paint(rgb,i,tone,(puddle<.21)*(y<0)*(.24+.31*e.thump))
    foam = abs(abs(x)-(.16+.59*low))
    paint(rgb,i,c["frost"],(foam<.10+.07*go)*(y<0)*(.32+.63*low))
    clap = abs(abs(x)-min(.85,1.64*v["gust"]))
    paint(rgb,i,c["leaf"],(clap<.20)*(y>0)*max(0.,1-v["gust"])*(.35+.65*go))
    paint(rgb,i,c["rail"],(y>0)*(np.cos(26*x)>.51)*(.28+.72*e.air))
    i = v["joint"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    select = ((x*y>0)==bool((n//2)%2))&(z>0)
    paint(rgb,i,c["leaf"],select*(~f.cube.diagonals[i])*(.34+.55*e.thump)*(.37+.63*go))
    paint(rgb,i,c["frost"],(~select)*f.cube.diagonals[i]*(.09*go+.66*rush))
    # Keep the far gantry in shadow until the carriages come through.
    rgb[(v["z"]<-.74)&~((v["x"]<0)&f.cube.posts)] *= .28+.48*rush
    rgb *= (.73+.27*rush)*(1-.28*h.shine)*s.light
    # A whistle bends up a front upright and echoes across the canopy.
    pitch = v["pitch"]
    crest = -.72+.84*pitch+1.26*min(1.,blow*1.7)
    i = v["post"]
    y,x,z = v["y"][i],v["x"][i],v["z"][i]
    shout = max(np.exp(-blow/.79),h.level*.84)
    arc = abs(y-np.minimum(.77,crest-.35*(x*v["side"]<0)))
    paint(rgb,i,c["mist"],(arc<.17+.14*shout)*(z>0)*(.25+.75*shout)*np.where(x*v["side"]>0,1.,.15+.60*rush)*s.hero_light)
    i = v["lintel"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    echo = abs(x*v["side"]-.79+1.68*max(0.,blow-.3))
    paint(rgb,i,c["mist"],(echo<.25)*(y>0)*(z>0)*max(0.,1.21-blow))
    rgb *= (.24+.76*min(1.,max(0.,togo/8)))*(.32+.68*min(1.,f.energy*3))
