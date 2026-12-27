"""An amber meter ticks up beside a taxi juddering at the kerb. Someone
keeps walking past the upstairs window, pulling the blind on each sung note.
When the door opens, rose light pours down the stairs to two headlamps.
The fare unwinds and the street starts moving instead of the cab. On the
next getaway the cab banks the other way and the streetlights double."""
import numpy as np
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "Don't Make Me Wait", "artist": "geods sorèd", "bpm": 124.0, "seconds": 266}
SWATCHES = {"fare": "#ff9900", "late": "#ff3102", "room": "#ff284c",
            "glass": "#ffad82", "lamp": "#fff5db", "paint": "#ffb615"}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz / 1.3).T
    # Two parallel streets running away from the crowd, ending in the rear posts.
    side = np.flatnonzero((abs(x)>.78) & (z<.81))
    street = np.where(a.post[side], 1+.5*(1+y[side]),
                      np.where(y[side]<0, .5*(1-z[side]), 2+.5*(1+z[side])))
    left = np.flatnonzero((z>.81) & (x<0) & a.post)
    stair = np.flatnonzero((z>.81) & (x>0) & a.post)
    window = np.flatnonzero((z>.81) & (y>0) & ~a.post)
    taxi = np.flatnonzero((z>.81) & (y<0) & ~a.post)
    return dict(score=Score(), singer=Hero("voice",285,770), side=side, street=street,
                lr=np.sign(x[side]), left=left, bar=(y[left]+.8)*7.5,
                stair=stair, down=(.8-y[stair])/1.6, window=window,
                pane=x[window], taxi=taxi, bumper=x[taxi], step=0, tick=2.,
                hats=0., time=0., kick=3., clap=3., cab=0., pedal=0., lane=0.,
                meter=3., blind=.26, shade=.32, syllable=3., direction=1)


def render(f,rgb):
    v,c = f.state, f.colour
    h = v["singer"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        v.update(step=0, tick=2., hats=0., kick=3., clap=3., cab=0., pedal=0.,
                 meter=3., blind=.26, shade=.32, time=0., lane=0., syllable=3., direction=1)
    v["time"] += db
    v["tick"] += db
    v["kick"] = 0. if e.kick else v["kick"]+db
    v["clap"] = 0. if e.snap else v["clap"]+db
    v["syllable"] += db
    if h.note:
        v["direction"] *= -1
        v["shade"] = .35 + v["direction"]*(.24+.33*h.pitch)
        v["syllable"] = 0.
    v["blind"] += (v["shade"]-v["blind"])*(1-np.exp(-db/.21))
    # Catch the lighter in-between hats as well as the sharp claps.
    hat = e.air > v["hats"]*1.24+.028 and v["tick"] > .29
    v["hats"] += (e.air-v["hats"])*(1-np.exp(-db/.32))
    if hat or (e.snap and v["tick"]>.35):
        v["step"] += 1
        v["tick"] = 0.
    if s.drop:
        v.update(lane=0., meter=12., step=0)
    run = s.since<12 or (s.drops>0 and s.storm>.52 and s.calm<3 and s.togo>12)
    v["cab"] += (float(run)-v["cab"])*(1-np.exp(-db/(.24 if run else 1.3)))
    v["pedal"] += (e.rumble-v["pedal"])*(1-np.exp(-db/.17))
    bass, speed = v["pedal"], v["cab"]
    turn = -1 if s.drops and s.drops%2==0 else 1
    go = max(s.drive, speed*.88)
    first = np.clip((10-s.since)/2,0,1)
    block = int(s.since/8)%4 if run else e.beats//8%4
    t = v["time"]
    live = .35+.65*min(1.,3.5*f.energy)
    power = s.light*live*(.36+.64*np.clip(s.togo/8,0,1) if s.since>12 else 1.)
    tap = np.exp(-v["tick"]/.32)
    sing = max(np.exp(-v["syllable"]/.42),h.level*.71)
    thud = np.exp(-v["kick"]/.43)
    snap = np.exp(-v["clap"]/.4)
    v["lane"] += db*(.08+speed*(.62+.68*bass)+.24*go*thud)
    # A full meter rolls over to a hotter tariff. On the drop it runs backwards.
    target = 3+v["step"]%10
    if s.since<4:
        target = max(0,12-3.6*s.since)
    elif run:
        target = 4+7*bass
    v["meter"] += (target-v["meter"])*(1-np.exp(-db/.09))
    r = v["bar"]
    fare = c["late"] if v["step"]//10%2 else c["fare"]
    stripes = ((r%1)<(.57+.16*thud)) & (r<v["meter"])
    top = (abs(r-v["meter"]+.6)<.48) & (r<v["meter"])
    rgb[v["left"]] += (stripes[:,None]*fare*(.73+.24*tap) +
                       top[:,None]*c["lamp"]*(.37+.59*tap))*power

    # The window is cut out by a moving silhouette. Syllables flick its
    # leading edge open and light successive landings down the right post.
    x = v["pane"]
    centre = v["blind"]+.19*np.sin(t*.86)
    shade = abs(x-centre)
    extent = .60+.15*sing+.09*go
    window = (abs(x-.29)<extent) & (shade>.225) & (abs(x-.28)>.037)
    lit = (.44+.29*h.level+.17*snap)*(1-.66*speed)
    rgb[v["window"]] += window[:,None]*c["room"]*lit*power
    rgb[v["window"]] += ((abs(shade-.265)<.048+.046*sing)[:,None]*c["glass"]
                         *sing*s.hero_light*live)
    d = v["down"]
    landing = (abs(d-(.19+.56*h.pitch))<.11+.09*sing) & (d*7%1<.8)
    rgb[v["stair"]] += landing[:,None]*c["glass"]*sing*live*s.hero_light
    # The door, a single uninterrupted shaft that reaches the pavement.
    # Later the clap sends it tumbling downstairs again, in seven steps.
    reach = min(1.18,.18+s.since*1.26) if s.since<2 else 1.75*v["clap"]
    fall = (d<reach) & (d>reach-(1.4 if s.since<2 else .51))
    glow = np.where(s.since<2,1.,.5+.5*(d*7%1<.79))
    rgb[v["stair"]] += (fall*glow*go*power)[:,None]*c["room"]
    if run:
        trail = abs(d-(.5+.35*turn*np.sin(2.8*v["lane"])))
        rgb[v["stair"]] += ((trail<.11+.22*bass)[:,None]*c["late"]*power*.68)

    # Negative space between the headlamps is the bonnet. The kick rocks
    # the roof sign on its springs. The bass steers both beams together.
    u = v["bumper"]
    bank = turn*(.14*np.sin(v["lane"]*(1 if block<2 else 1.7))+.13*(bass-.5))
    sway = .13*thud*np.sin(12*v["kick"]+.8)*go
    off = u - speed*bank - sway
    sign = abs(off)<.175+.045*thud
    lamps = abs(abs(off)-(.66-.07*thud*go))
    rgb[v["taxi"]] += sign[:,None]*c["paint"]*power*(.75+.32*thud)
    rgb[v["taxi"]] += (lamps<.11+.06*speed+.026*thud)[:,None]*power*(
        c["late"]*(.61+.36*thud)*(1-speed)+c["lamp"]*(.67+.28*first+.16*snap)*speed)
    # The street goes by. Amber pools of lamplight accelerate up the
    # flanks and sharp reflections in the road kick out from the tyres.
    d, lr = v["street"], v["lr"]
    # Take the bend in the second eight bars, staggering the two kerbs.
    phase = d-v["lane"]+lr*turn*(.15+.30*(s.scene%2)*np.sin(v["lane"]*1.6))
    gap = 1.24 if turn>0 else .86
    pool = abs((phase+gap*.5)%gap-gap*.5)
    lamp = (pool < gap*(.05+.049*bass+.042*first))
    street = lamp[:,None]*c["fare"]*(.095+.55*speed+.19*go)
    beam = abs(d-(1.7*v["kick"]-.12) - .13*lr)
    street += (beam<.17+.11*bass)[:,None]*c["paint"]*go*.91
    echo = abs(d-(2.8-1.65*v["clap"]))
    street += (echo<.16+.065*(block%2))[:,None]*c["room"]*go*.87
    rgb[v["side"]] += street*power
