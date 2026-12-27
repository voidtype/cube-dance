"""Mental. Four little white roundabouts in the corners and a fifth in
the approach lane feed a lime car into a huge ring going the wrong way.
Bass stabs yank the steering. Kicks throw the give-way lines under the
wheels, claps fling the car's skid marks down an exit. The junction tips
upright at the drop. Next time the car doubles back on itself and on the
last pass a second driver comes straight at it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mental", "artist": "Wax Motif, RICCI", "bpm": 124.0, "seconds": 295}
SWATCHES = {"paint":"#dae7df","asphalt":"#44636b","lime":"#adff00","skid":"#30c600"}
KNOBS = {"throttle":Knob(1,.35,2.),"skid":Knob(1,.35,1.65)}
PADS = {"wrong way":Pad("toggle","lime"),"overtake":Pad("fire","paint")}


def track(a,b):
    # arc length on a square with four unit sides, zero on the approach
    u = np.where(abs(a)>abs(b),np.where(a>0,2+b,6-b),np.where(b>0,4-a,a))
    return (u*.5 % 4).astype(np.float32)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    face = (z>.73)
    road = track(x,y)
    floor = track(x,-z)
    k = np.flatnonzero(cube.corners)
    # Local angles of the individual white arrows on the corner braces.
    a = x[k]-.857*np.sign(x[k])
    b = y[k]-.857*np.sign(y[k])
    d = z[k]-.857*np.sign(z[k])
    angle = np.arctan2(b+.41*d,a+.33*d)/(2*np.pi)
    lane = np.where(cube.posts,abs(x)+z,abs(y)+z)
    depth = cube.rails & (abs(z)<.76)
    return dict(hero=Hero("bass",68,255),score=Score(),x=x,y=y,z=z,face=face,
                road=road,floor=floor,depth=depth,k=k,angle=angle,
                curb=(lane>1.86).astype(np.float32), wheel=0., car=.06, speed=0.,
                jerk=0., note=9.,pitch=.35, turn=1, kick=9.,snap=9.,start=0,
                exit=1, lift=0., low=0.,cross=99., count=0, spin=0.,boost=9.,lap=0)


def ink(rgb,tone,amount):
    m = amount.astype(np.float32,copy=False)
    for j in range(3):
        rgb[:,j] += m*tone[j]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",68,255),jerk=0.,note=9.,kick=9.,snap=9.,
                 start=0,lift=0.,low=0.,cross=99.,count=0,boost=9.,turn=1,lap=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    x,y,z,r = v["x"],v["y"],v["z"],v["road"]
    face,depth = v["face"],v["depth"]
    if s.drop:
        v.update(start=e.beats,car=0.,turn=1,jerk=.7,cross=0.,count=0)
        v["lap"] = s.drops
        if f.track and f.track.phrase:
            v["lap"] = max(s.drops,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                                      for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
    lap = v["lap"]
    n = e.beats-v["start"]
    act = (s.scene+lap)%4
    swap = n//8%2
    opening = np.clip((10-s.since)*.5,0,1)
    go = max(s.drive,opening)
    live = min(1.,.16+3.7*f.energy)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["exit"] = (v["exit"]+(3 if swap else 1))%4
    v["boost"] = 0. if f.pad["overtake"].pressed else v["boost"]+b
    v["note"] += b
    v["low"] += (max(e.rumble,h.level*.8)-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.29):
        v.update(pitch=h.pitch,note=0.,count=v["count"]+1)
        v["jerk"] += .17+.32*h.pitch
        if (v["count"]%5==0 and lap==2) or (act==3 and v["count"]%7==0):
            v["turn"] *= -1
    speed = (.11+.40*go+.37*low+.38*opening+.76*max(0.,1-v["boost"]/2))
    v["speed"] += (speed-v["speed"])*(1-np.exp(-b/.21))
    impulse = v["jerk"]*(1-np.exp(-b/.16))
    v["jerk"] -= impulse
    way = v["turn"]*(-1 if f.pad["wrong way"].active else 1)
    v["car"] = (v["car"]+way*(b*v["speed"]*f.knob["throttle"]+impulse))%4
    v["wheel"] += b*(.14+.16*go+.22*low)+impulse*.36
    v["spin"] += b*(.24+.43*go)+impulse
    v["cross"] += b
    vertical = s.storm>.56 or opening>0
    v["lift"] += (vertical-v["lift"])*(1-np.exp(-b/(.37 if vertical else 2)))
    lift = v["lift"]
    # A broad white point, two smaller dashes, then a car-length of black.
    # The outer strip arrives first, making the arrowhead.
    strip = v["curb"]
    freq = 3 if n//16%2 else 2
    phase = (r+v["wheel"])*freq+.105*strip
    u = phase-np.floor(phase)
    stripe = ((u<.19) | ((u>.39)&(u<.46)&(strip>0))) & face & ~f.cube.corners
    ink(rgb,c["paint"],stripe*(.22+.22*lift+.09*e.thump))
    # The horizontal roundabout recedes as its front lip swings upwards.
    q = (v["floor"]+v["wheel"])*3
    foot = (y<-.76)&(~face)&(q-np.floor(q)<.21)&(z>-.78)
    ink(rgb,c["asphalt"],foot*(1-lift)*(.6+.5*low))
    if v["cross"]<2:
        tilt = min(1.,v["cross"]*.80)*np.pi/2
        plane = abs(z*np.sin(tilt)-y*np.cos(tilt)-.93)
        ink(rgb,c["lime"],(plane<.18)*(u<.64)*(1-v["cross"]/2))
    # Roundabouts. Every fourth turn the fifth one sends traffic back.
    k = v["k"]
    sign = np.where((x[k]>0) ^ (y[k]>0),1.,-1.)
    local = (v["angle"]+v["spin"]+sign*.18*swap)%1
    active = np.where(z[k]>0,1.,0.)
    arrow = (local<.25+.115*low) | (local>.83)&f.cube.diagonals[k]
    rgb[k] += (arrow*active*(.36+.24*go))[:,None]*c["paint"]
    at = (x*2.7+strip*.28-v["spin"]*(1-2*swap))%1
    ink(rgb,c["skid"],face*(y<-.76)*(abs(x)<.40)*(at<.60)*(.63+low*.35))
    # Kick: give-way markings fan out up the columns, then fold back
    # to the curb. Clap: a pair of black tyre marks between green lines.
    kick = v["kick"]
    a = np.abs(y+ .75-1.63*min(1.,kick*1.6))
    drive = go*(.52+.48*low)
    ink(rgb,c["lime"],f.cube.posts*(a<.21)*face*drive*max(0.,1-kick))
    t = v["snap"]
    gap = abs(z-.75+min(1.9,t*2.8))
    side = (x>0) if v["exit"]%2 else (x<0)
    ink(rgb,c["paint"],depth*side*(gap<.37)*max(0.,1-t)*go)
    ink(rgb,c["skid"],face*side*(y>.74)*(abs(x)<.67)*max(0.,1-1.7*t))
    hat = min(1.,3*e.air)*max(0.,1-abs(f.audio.beat-.51)*5)
    ink(rgb,c["paint"],depth*(y>0)*((z*4)%1<.19)*hat)
    # The weight of the bass stretches the arrows down the exits.
    exitlane = depth & ((y>0)==bool((n//16+act)%2))
    ink(rgb,c["skid"],exitlane*(abs(z-.34*np.sin(3*v["wheel"]))<.10+.29*low)*drive)
    ink(rgb,c["lime"],opening*depth*((z*2.4-v["spin"])%1<.44)*.77)
    if opening:
        # The two front curbs fold up at once and stop at the roof.
        fold = min(1.,s.since/1.15)
        reach = abs(y+.89-1.78*fold)
        ink(rgb,c["paint"],face*(reach<.32)*opening*max(0.,1-s.since/1.6))
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    # The lost driver has a dark gap, a lime bonnet, twin headlights and
    # a long rubber streak. Each bass attack pushes it a new distance.
    hit = np.exp(-v["note"]/.35)
    drivers = [(v["car"],way,1.)]
    if v["boost"]<2 or (lap>=3 and vertical) or (act==2 and swap and vertical):
        drivers.append((((2.5 if lap<3 else 2.)-v["car"])%4,-way,.76))
    for car,direction,strength in drivers:
        delta = (car-r)*direction+.096
        lag = delta-np.floor(delta*.25)*4
        tail = (.34+.46*low+.23*hit+.24*opening)*f.knob["skid"]
        rgb[face & ((lag<.30) | (lag>3.94))] *= .06
        glow = strength*s.hero_light*(.70+.36*hit)*(.52+.48*min(1.,max(0.,s.togo/6)))
        ink(rgb,c["skid"],face*np.clip(1-lag/tail,0,1)*glow)
        ink(rgb,c['lime' if strength==1. else 'paint'],face*(lag<.18+.08*hit)*glow*1.04)
        ink(rgb,c["paint"],face*(lag<.066)*(strip>0)*glow)
    np.minimum(rgb, .88, out=rgb)
    rgb *= live
