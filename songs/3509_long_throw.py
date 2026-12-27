"""Sub Bass Excursion on the bench. A short copper winding slides between two
vernier marks. Each low note throws it, leaving a mint witness to the furthest
travel. The kick rams the pole pieces together and the snare jars the stops.
At overload the winding comes right off the former, spilling over the corners
in opposite directions. It winds back across the rails for the return test."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sub Bass Excursion", "artist": "Bassotronics, Bass Mekanik", "bpm": 130.0, "seconds": 231}
SWATCHES = {"enamel": "#d92c03", "copper": "#ff8219", "wire": "#ffe4a2", "gauge": "#00edba"}
KNOBS = {"throw": Knob(1, .25, 1.6), "turns": Knob(5, 2, 9)}
PADS = {"overload": Pad("fire", "copper"), "invert": Pad("toggle", "gauge")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    # Unwrap each post and both of its returns into one continuous length.
    side = np.where(np.abs(x)<np.abs(z), np.abs(x), np.abs(z))
    out = np.maximum(np.abs(x), np.abs(z))
    end = np.sign(y)*(2-side)
    u = np.where(cube.posts, y, np.where(cube.corners, np.sign(y)*.92, end))
    scale = np.maximum(np.abs(x),np.abs(z))>.97
    return dict(score=Score(), sub=Hero("bass", 22, 100), u=u.astype('f'),
                y=y,z=z, boost=np.where(z>.68,0.,np.where(z<-.68,.035,.11)).astype("f"), front=np.where(z>.7,1.,np.where(z<-.7,.28,.49)).astype('f'),
                flank=np.sign(x), diag=cube.diagonals, scale=scale,
                rails=cube.rails, stops=cube.corners, axis=np.where(np.abs(x)<np.abs(z), x,z),
                phase=0., cast=99., kick=9., clap=9., bass=0., travel=0., peak=.32,
                 sign=1, pulse=0., start=0, count=0)


def band(d,w):
    return np.clip((w-np.abs(d))*48+.5,0,1)


def paint(rgb,c,a):
    for ch in range(3):
        rgb[:,ch] += c[ch]*a


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(sub=Hero("bass",22,100),phase=0.,cast=99.,kick=9.,clap=9.,bass=0.,
                 travel=0.,peak=.32,sign=1,pulse=0.,start=0,count=0)
    h=v["sub"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,count=s.drops)
        if f.track and f.track.phrase:
            v["count"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    n=e.beats-v["start"]
    v["cast"]=0. if s.drop or f.pad["overload"].pressed else v["cast"]+b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    age=v["cast"]
    fly=max(0.,min(1.,(10-age)/2))
    go=max(fly,s.drive)
    alive=min(1.,.18+3*f.energy)
    # One change of polarity per bass attack. Long sub tones keep the
    # bobbin in motion, the bass level sets how far it travels.
    if h.note or s.drop:
        v["sign"]*=-1
        v["pulse"]=1.
    v["pulse"]*=np.exp(-b/.46)
    v["bass"]+=(h.level-v["bass"])*(1-np.exp(-b/.15))
    low=v["bass"]
    v["phase"]+=b*(.63+1.33*go+1.9*low)
    mode=(n//32+v["count"])%3
    swing=np.sin(v["phase"])
    drive=v["sign"]*(.29+.38*v["pulse"])+.44*swing
    goal=drive*(.24+.79*low)*f.knob["throw"]
    v["travel"]+=(goal-v["travel"])*(1-np.exp(-b/.10))
    v["peak"]=max(abs(v["travel"])+.20,v["peak"]-b*.073)
    throw=min(.69,max(-.69,v["travel"]))
    flip=(n//8%2==1) ^ f.pad["invert"].active
    if fly:
        # First overload climbs the two sides. The last throws both ways
        # across the roof and floor before the copper recoils.
        throw=fly*(.91+.48*np.sin(age*np.pi*.76))+(1-fly)*throw
        flip=v["count"]%2==1
    u=v["u"]
    bank=v["flank"] if flip else 1.
    throw=float(throw)
    low=float(low)
    d=u*bank-throw
    if mode==2 and not fly:
        d=np.abs(u)-.48-.49*throw*bank
    front=v["front"]
    front=front+v['boost']*np.float32(fly)
    intro=min(1.,s.opened/25) if not v["count"] else 1.
    lift=max(0.,1-s.togo/8)
    power=s.light*(1-.73*lift)*alive
    width=(.2+.135*go+.125*low+.21*fly)*(.66 if mode==2 and not fly else 1)*(.74+.26*intro)
    wind=d*f.knob["turns"]+.17*v["scale"]
    ridges=band(wind-np.rint(wind),.275)
    coil=band(d,width)*ridges
    paint(rgb,c["enamel"],coil*front*(.67+.24*go)*power)
    paint(rgb,c["copper"],coil*front*power*(.34+.58*low+.26*fly))
    # Sliding vernier marks stay behind at maximum excursion.
    edge=np.abs(u)
    ticks=band(edge*6-np.rint(edge*6),.145)*v["scale"]*(edge<.82)
    mark=band(edge-min(.78,v["peak"]),.044+.036*e.air)
    paint(rgb,c["gauge"],(mark*.74+ticks*.38)*front*power*(1-.76*coil))
    # Two jaws on the bottom rail close on impact. The snare springs
    # the upper stops outwards, twice along the sides in alternate bars.
    ax=v["axis"]
    q=np.abs(ax)
    if n//16%2:
        q=np.abs(ax+.23*np.sign(v["z"]))
    k,a=v["kick"],v["clap"]
    floor=(v["y"]<0)&v["rails"]
    roof=(v["y"]>0)&v["rails"]
    jaws=band(q-.06-.69*min(1.,k*1.6),.155+.08*low)*floor
    snap=band(q-.74*min(1.,a*1.9),.23)*roof
    gain=front*power*(.24+.76*go)
    paint(rgb,c["copper"],jaws*gain*(.29+.76*np.exp(-k/.52)))
    paint(rgb,c["gauge"],snap*gain*max(0.,1-a))
    # Mechanical stops, then loose wire running away along all four returns.
    stop=v["stops"] & ((u*bank>0)==(v['sign']>0)) & (v["diag"] if n//8%2 else ~v["diag"])
    paint(rgb,c["enamel"],stop*gain*((.25+.55*e.thump)*intro))
    if fly:
        loose=(2-edge)*3.5+age*1.7*np.sign(u)*bank
        tail=band(loose-np.rint(loose),.18)*v["rails"]
        paint(rgb,c["copper"],tail*front*fly*power)
        paint(rgb,c["gauge"],v["diag"]*front*fly*power*.85)
    # The brightest winding is a single unbroken turn.
    head=band(d,.068+.070*v["pulse"]+.05*fly)
    paint(rgb,c["wire"],head*front*s.hero_light*alive*(.52+.53*h.level+.27*fly))
