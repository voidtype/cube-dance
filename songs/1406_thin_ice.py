"""A bull walrus hooks two tusks over the lip of an ice floe. With each bass
attack it hauls another armful of cinnamon hide onto the ice. The kick rocks
the slab and the snare cracks its high edge. At the flop one end sinks and
the little ones toboggan down onto him, the next time from both directions."""
import numpy as np
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "Bass By The Tonne", "artist": "TC feat. Jakes, TC, Jakes", "bpm": 173.0, "seconds": 228}
SWATCHES = {"hide": "#c33507", "cinnamon": "#ff8121", "ivory": "#fff3bc",
            "pack": "#2aadcf", "water": "#006688", "snow": "#8be6ff"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # From the belly of the animal to either flipper. The unrolled
    # coordinate continues up the posts if the bull gets to a corner.
    chin = np.flatnonzero((z>.72) & (g.post | ((y<0) & (abs(x)<.77) & cube.rails)))
    curve = np.where(g.post, np.sign(x)*(2.+1.30*y), x*1.30)
    poles = np.flatnonzero(g.post)
    roof = np.flatnonzero(cube.rails & (y>0) & (z>-.78))
    shore = np.flatnonzero(cube.rails & (y<0) & (z<.74))
    # Two downhill runs, over the top from the opposite corner, down
    # the post, then onto the bottom edge. Leave air between the lumps.
    slopes = []
    for sign in (-1,1):
        slide = np.flatnonzero((z>.74) & ((g.post & (sign*x>0)) | (cube.rails & (abs(x)<.77))))
        path = np.where(g.post, 3.-1.3*y, np.where(y>0, 1.+1.3*x*sign, 5.-1.3*x*sign))
        slopes.append((slide,path[slide]))
    return dict(score=Score(),hero=Hero("bass",45,210),chin=chin,curve=curve[chin],
                face=z[chin]>.92, outer=np.where(g.post[chin],abs(x[chin])>.9,abs(y[chin])>.9),
                poles=poles,y=y[poles],x=x[poles],z=z[poles],near=z[poles]>0,
                roof=roof,crack=(x+.53*z)[roof], ridge=z[roof]>.74,
                shore=shore,wake=(z-.39*x)[shore], slopes=slopes, right=x>0,
                cap=g.corner & (z>.95) & (y>0), foot=g.corner & (z>.95) & (y<0),
                cross=cube.diagonals, t=0., sub=0., k=9., sn=9., pull=9., reach=0., step=0,
                start=0, turn=0, load=0., roll=0., rate=0., herd=[], landed=np.zeros(2))


def put(rgb, ids, strength, colour):
    j = np.flatnonzero(strength > .009)
    if j.size:
        rgb[ids[j]] += colour*strength[j,None]


def render(f, rgb):
    d, c = f.state,f.colour
    h = d["hero"]
    s = d["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        d.update(t=0., sub=0., k=9., sn=9., pull=9., reach=0., step=0, start=0,
                 turn=0, load=0., roll=0., rate=0., herd=[], landed=np.zeros(2))
    d["t"] += db
    if s.drop:
        d.update(start=e.beats, turn=s.drops%2, step=0, herd=[], load=1.)
    n = e.beats-d["start"]
    flip = (n//8+d["turn"])%2
    side = 2*flip-1
    mode = (s.scene+s.drops)%4
    hard = np.clip((11.-s.since)/3,0,1)
    go = max(s.drive, hard)
    live = .28+.72*min(1.,3*f.energy)
    d["sub"] += (min(1.,e.rumble)-d["sub"])*(1-np.exp(-db*8))
    sub,t = d["sub"],d["t"]
    d["pull"] += db
    d["k"] = 0. if e.kick or s.drop else d["k"]+db
    d["sn"] = 0. if e.snap else d["sn"]+db
    if h.note or s.drop:
        d["pull"] = 0.
        d["step"] = (d["step"]+1)%8
    tug = np.exp(-3.1*d["pull"])
    d["load"] += (sub-d["load"])*(1-np.exp(-db*3))
    # Haul, pause, slip back a little. Each eighth bass hit resets
    # the grip and the animal draws itself up the other way.
    progress = (0,.25,.44,.60,.81,1.,.76,.38)[d["step"]]
    goal = side*(.12+progress*.85+.21*sub+.29*hard)
    d["reach"] += (goal-d["reach"])*(1-np.exp(-db*(5.+5*tug)))
    centre = d["reach"]
    # A damped rocking motion driven by impacts on opposite sides.
    if s.drop:
        d["rate"] = -side*2.65
    elif e.kick:
        d["rate"] -= side*(.75+1.28*go)
    if e.snap:
        d["rate"] += side*(.37+.52*go)
    bias = -.24*centre-.26*side*hard
    step = min(db,.14)
    d["rate"] += ((bias-d["roll"])*12.-3.6*d["rate"])*step
    d["roll"] = np.clip(d["roll"]+d["rate"]*step,-.73,.73)
    slope = d["roll"]
    level = -.22+.11*np.sin(t*.41)+.22*go
    water = level+slope*d["x"]+(.08+.13*hard)*d["z"]
    deep = water-d["y"]
    loaded = d["near"] & (d["x"]*side>0)
    ice = np.clip((.14+.11*sub+.15*hard-abs(deep))*20,0,1)
    ice *= ~loaded
    lip = np.clip((.045-abs(deep+.12+.11*sub+.15*hard))*33,0,1)*(~loaded)
    put(rgb,d["poles"],ice*(.46+.28*go),c["pack"])
    put(rgb,d["poles"],lip*(.44+.16*e.thump),c["snow"])
    # A kick punches the surface out from under the floe.
    if d["k"]<1.15:
        foam = abs(deep-.31+1.12*d["k"]-.13*d["z"])
        put(rgb,d["poles"],np.clip((.18-foam)*13,0,1)*go*(1.-.77*d["k"]),c["water"])
    wave = np.sin(6*d["wake"]-2.1*t+4*slope)
    put(rgb,d["shore"],np.clip((wave-.44+.24*sub)*3,0,1)*(.48+.43*go),c["water"])
    # The snare opens a jagged fault on the high side. Fractures
    # alternate between a split in the middle and a shear across one end.
    if d["sn"] < 1.3:
        q = d["crack"]*side
        if n//16%2:
            q = abs(q)-.51
        fracture = abs(q+1.19-d["sn"]*2.58)
        fault = np.clip((.41-fracture)*10,0,1)
        put(rgb,d["roof"],fault*(.26+.45*go),c["pack"])
        put(rgb,d["roof"],fault*(fracture<.14)*go*.58,c["snow"])
    corner = d["cap"] & (d["right"] != bool(flip))
    rgb[corner & d["cross"]] += c["snow"]*e.air*(.51+.49*go)
    rgb[corner & ~d["cross"]] += c["pack"]*(.15+.77*max(e.crack,hard))
    # The herd starts sliding on the flop. Gravity accelerates each
    # arrival, which compresses the pile and tips the ice once again.
    d["landed"] *= np.exp(-db*1.55)
    if s.drop or (e.beat and (hard or (go>.55 and n%(2 if mode==3 else 4)==0 and s.drops))):
        downhill = flip if s.drops==1 or n%2==0 else 1-flip
        d["herd"].append([downhill,0.,.32+.18*sub])
        if s.drops>=2 and (s.drop or n%4==0):
            d["herd"].append([1-downhill,0.,.28])
    for one in d["herd"]:
        i,a,w = one
        one[1] += db
        dist = .39+.61*a+1.12*a*a
        ids, path = d["slopes"][i]
        blob = np.clip((w-abs(path-dist))*13,0,1)
        put(rgb,ids,blob*(.73+.23*hard),c["hide"])
        put(rgb,ids,blob*(path>dist+.09)*.85,c["cinnamon"])
        if dist > 4.31:
            d["landed"][i] = 1.
            d["rate"] -= (i*2-1)*.62
    d["herd"] = [one for one in d["herd"] if one[1]<1.65]
    for i in (0,1):
        foot = d["foot"] & (d["right"]==bool(i))
        rgb[foot] += c["cinnamon"]*max(d["landed"][i],(.42+.49*sub)*(i==flip))
    # The bull takes the whole low corner. Its belly rolls on the
    # kick and the long pale tusks bite into separate rails on each pull.
    u = d["curve"]-centre
    width = .50+.31*d["load"]+.17*go+.46*hard+.28*e.thump
    body = np.clip((width-abs(u))*17,0,1)
    put(rgb,d["chin"],body*(.74+.34*sub),c["hide"])
    put(rgb,d["chin"],body*d["outer"]*(.25+.47*e.thump+.33*hard),c["cinnamon"])
    if hard:
        put(rgb,d["roof"],(d["ridge"] & (np.sin(6*d["crack"]+t*3)>.08))*hard*.84,c["pack"])
    entry = .53+.47*min(1.,t/24) if not s.drops else 1.
    rgb *= .88*live*entry*s.light*(.24+.76*np.clip(s.togo/10,0,1))*(1-.19*h.level)
    grip = centre+side*(.13+.20*tug+.14*h.pitch)
    span = .25+.12*h.level
    tusk = abs(abs(d["curve"]-grip)-span)
    rgb[d["chin"][(tusk < .215+.036*tug) & d["face"]]] *= .10
    cut = np.clip((.12+.049*tug-tusk)*28,0,1)*d["face"]
    put(rgb,d["chin"],cut*(.62+.29*h.level+.26*tug)*live*s.hero_light,c["ivory"])
