"""A line of amber taxi signs at the front door. Every syllable hails one to the left,
its sign goes out and the twin lamps turn down the post. The others ease into the gap.
The drums open turquoise doors and kick reflections across the wet road. The bridge
leaves just the waiting cars. At the chorus the whole rank peels away, three cars
abreast on every street, then the traffic splits and streams back from the far side."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Irreplaceable", "artist": "Beyoncé", "bpm": 176.0, "seconds": 228}
SWATCHES = {"hire": "#ff9904", "lamp": "#fff0b0", "tail": "#ff2910", "door": "#00bba9"}
KNOBS = {"fare": Knob(1., .6, 1.55), "traffic": Knob(1., .45, 1.6)}
PADS = {"hail": Pad("fire", "lamp"), "convoy": Pad("hold", "hire")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # A continuous road from the queue at the top right, turning left twice.
    side = np.maximum(np.maximum(abs(x), abs(y)), .01)
    a, b = x / side, y / side
    road = .5 * np.where(b >= abs(a), 1-a, np.where(-a >= abs(b), 3-b,
                          np.where(-b >= abs(a), 5+a, 7+b)))
    cross = cube.rails & (abs(z) < abs(x))
    front = (z > 0) & ~cross
    lane = np.where(cross, (1-z)*.5, road)
    i = np.flatnonzero(front)
    return dict(score=Score(), hero=Hero("voice", 320, 1100), road=road[i], face=i,
                lane=lane, front=front, cross=cross, x=x, y=y, z=z,
                bottom=(y < 0) & cube.rails, posts=cube.posts, trim=cube.diagonals,
                outside=abs(x)+abs(y)+abs(z)-np.minimum(np.minimum(abs(x),abs(y)),abs(z))>1.91, time=0., trips=[], shift=0., roll=0.,
                kick=9., door=9., flip=1., start=0, note=9., low=0.)


def light(rgb, tone, w, where=None):
    i = np.flatnonzero(w > .012)
    j = i if where is None else where[i]
    power = w[i].astype(np.float32, copy=False)
    for k in range(3):
        rgb[j, k] += tone[k]*power


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",320,1100), trips=[], shift=0., roll=0., time=0.,
                 kick=9., door=9., start=0, note=9., low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, shift=0., roll=0., trips=[])
    n = e.beats-v["start"]
    turn, block = n//8%2, n//16%2
    act = (s.scene+s.drops)%4
    rush = max(min(1., max(0., (12-s.since)/3)), float(f.pad["convoy"].held))
    go = max(rush, s.drive)
    v["time"] += dt
    t = v["time"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.23))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["door"] = 0. if e.snap or s.drop else v["door"]+dt
    if e.snap:
        v["flip"] *= -1.
    v["note"] += dt
    hail = h.note or f.pad["hail"].pressed
    if hail or s.drop:
        v["note"] = 0.
        v["trips"] = v["trips"][-3:] + [[0., 1.03+.53*h.pitch, f.pad["hail"].pressed]]
        v["shift"] = min(.34, v["shift"]+.25)
    v["shift"] *= np.exp(-dt/.46)
    v["roll"] += dt*f.knob["traffic"]*(.08+.22*low+.19*e.thump)*max(rush, s.storm if s.drops else 0.)
    x,y,z,d = v["x"],v["y"],v["z"],v["lane"]
    front, cross = v["front"],v["cross"]
    # Three big signs in service, four while parked. Each has a tail light
    # and a dark gap behind the roof. The front cab leaves the line first.
    moving = max(rush, s.storm if s.drops else 0.)
    split = (act == 2 or block) and moving>.4
    street = np.where((z<0) & ~cross, -d, d).astype(np.float32)
    if split:
        street = np.where(y<0, -street, street)
    pitch = 3 if moving>.55 else 4
    place = street*pitch + .47 + v["shift"]*pitch - v["roll"]*pitch
    cell = place - np.floor(place)
    top = front & (d<.985)
    side = (cross & (y>0)) | ((z<0) & ~cross & (d<1))
    traffic = np.where(top, 1., np.where(side, (.27+.43*go)*(.64+.36*block), 0.))
    traffic = np.maximum(traffic, moving*np.where(front, 1., .69))
    if s.opened<8 and not s.drops:
        traffic *= top
    traffic *= front | v["outside"] | (cross & (y>0) & ((rush>.4) | (x*(1-2*turn)>0)))
    # After the first verse another rank pulls up across the far kerb.
    if s.opened>=32 and act in (1,3) and moving<.4:
        traffic[(z<0) & ~cross & (d>2) & (d<3)] = .53*go
    roof = (abs(cell-.53)<.126+.024*e.thump+.018*rush)
    tail = (cell<.042+.102*low)
    tick = .75+.18*np.cos(3*t+2*np.floor(place))
    light(rgb,c["hire"],roof*traffic*tick*(1+.28*rush))
    light(rgb,c["tail"],tail*traffic*(.48+.45*low))
    light(rgb,c["lamp"],(abs(cell-.59)<.055)*traffic*(.32+.62*rush))
    # A bass note leaves a pair of lengthening brake marks on the posts.
    u = y*np.where((x>0) & bool(turn),-1.,1.)
    stop = .4*np.sin(.61*t) if act in (0,3) else .44*np.sign(x)
    marks = abs(u-stop)
    weight = (.25+.75*go)*np.where(z>0,1.,.39*go*v["outside"])*(1-.52*moving)
    light(rgb,c["tail"], v["posts"]*(marks<.10+.39*low)*weight*(.45+.5*low))
    # A snare opens a cab door at the pavement. Its bright edge folds back.
    age = v["door"]
    hinge = np.where(x*v["flip"]>0,1.,.54)
    reach = .22+.91*np.sin(np.pi*min(1.,age/1.55))**.65
    flap = (y+.75<reach) & (y>-.75) & v["posts"]
    light(rgb,c["door"],flap*hinge*weight*max(0.,1-age/1.55))
    light(rgb,c["door"],v["trim"]*weight*(.32+e.crack*.55)*(x*v["flip"]>0))
    # Reflections stretch from the kerb on kick, reversing every two bars.
    r = np.where(cross,z,x)
    run = abs(r) if block else .5+.5*r*(1-2*turn)
    k = min(1.,v["kick"])
    trail = np.clip(1-abs(run-(1-k)**2)/.36,0,1)
    wet = v["bottom"]*(.21+.79*go)*np.where(front,1.,.56*(v["outside"] | (cross & (x*(1-2*turn)<0))))*(1-.47*moving)
    light(rgb,c["door"], wet*(.31+.43*low)*(np.sin(13*r-2*t)>.28))
    light(rgb,c["lamp"],wet*trail*(1-k)*1.25)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.16*h.shine)
    # The fare. Twin headlamps, then a long ribbon of red round the bend.
    i, road = v["face"],v["road"]
    power = s.hero_light*(.5+.5*min(1.,max(0.,s.togo/6)))
    for cab in v["trips"]:
        cab[0] += dt
        age, pace, pad = cab
        head = .86+pace*(age-.29*(1-np.exp(-age/.29)))*f.knob["fare"]
        gap = head-road
        life = min(1.,max(0.,(3.6-head)/.8))*power
        light(rgb,c["tail"],np.clip(1-(gap-.12)/(.17+.21*low),0,1)*(gap>.12)*life,i)
        light(rgb,c["lamp"],(abs(abs(gap)-.055)<.038)*life*(1.28 if pad else 1.05),i)
        cab[0] = 9. if head>3.6 else age
    v["trips"] = [cab for cab in v["trips"] if cab[0]<8.]
    # The raised hand stays visible on the opposite kerb during a long line.
    hand = abs(road-(3.2+.55*h.pitch))
    light(rgb,c["hire"],(hand<.074+.13*h.level)*(.35+.65*h.shine)*power,i)
    light(rgb,c["lamp"],(hand<.064)*max(h.level,np.exp(-v["note"]/.42))*power,i)
    rgb *= min(1.,.14+3*f.energy)
