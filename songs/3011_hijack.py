"""Four propellers framed in a night vision feed. They bank with the sub and
a bass attack yanks the twin measuring bars to a new bearing. The kick fires
the downwash down the signal lines, the snare tears the scan sideways.
At the drop the feed is hijacked. Red comes through all four motors together,
the sights turn on the viewer and the picture starts breaking into packets."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Drone Warfare", "artist": "Eprom", "bpm": 170.0, "seconds": 265}
SWATCHES = {"video":"#08ad36", "scan":"#007943", "fault":"#ff1009", "lock":"#a3edce"}
KNOBS = {"rotors": Knob(1,.22,1.9), "yaw": Knob(1,0,1.55)}
PADS = {"jam": Pad("fire","fault"), "lock on": Pad("hold","lock")}


def setup(cube):
    at = Place(cube)
    x,y,z = at.x,at.y,at.z
    # Seen end-on, each motor sits in a truss joint. Use the actual crossed laces.
    joint = np.flatnonzero(cube.corners & (z>0))
    arm = np.flatnonzero(cube.edges & (z>.76))
    wire = np.flatnonzero(cube.rails & (np.abs(z)<.76))
    rear = np.flatnonzero(cube.edges & (z<-.76))
    m = (x>0)*2+(y>0).astype(int)
    def flat(i):
        return np.where(at.post[i],y[i],x[i])
    return dict(score=Score(), hero=Hero("bass",49,215),
                joint=joint, motor=m[joint], lace=cube.diagonals[joint],
                arm=arm, blade=m[arm], u=flat(arm), axis=at.post[arm],
                polarity=np.where(at.post[arm],np.sign(x[arm]),np.sign(y[arm])),
                wire=wire, z=z[wire], port=m[wire], rear=rear, line=flat(rear),
                rail=at.post[rear], t=0., hit=9., cut=9., jam=99., target=0.,
                thrust=0., yaw=0., snap=1, attacks=0, origin=0,
                rotor=np.array([0.,.3,.74,.42]), steer=0., move=0., latch=9.)


def draw(rgb, i, colour, a):
    j = np.flatnonzero(a>.005)
    rgb[i[j]] += colour*a[j,None]


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",49,215), hit=9., cut=9., jam=99., latch=9.,
                 thrust=0., attacks=0, origin=0, target=0., steer=0., move=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    if s.drop:
        v["origin"] = e.beats
    n = e.beats-v["origin"]
    alternate, cross = n//8%2, n//16%2
    mode = (s.scene+s.drops)%4
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["cut"] = 0. if e.snap else v["cut"]+b
    v["jam"] = 0. if s.drop or f.pad["jam"].pressed else v["jam"]+b
    v["latch"] += b
    t,k,a,jam = v["t"],v["hit"],v["cut"],v["jam"]
    if e.snap:
        v["snap"] *= -1
    seize = min(1.,max(0.,(12-jam)/3))
    go = max(seize,s.drive)
    hacked = jam<12 or (s.drops and s.storm>.56 and not alternate)
    main,warning = (c["fault"],c["video"]) if hacked else (c["video"],c["fault"])
    # Each attack changes bearing even when the growl sits on a single pitch.
    if h.note or s.drop or f.pad["lock on"].pressed:
        v["attacks"] += 1
        v["target"] = (-1 if v["attacks"]%2 else 1)*(.24+.38*h.pitch)
        v["latch"] = 0.
    lock = f.pad["lock on"].held
    v["steer"] += ((0. if lock else v["target"])-v["steer"])*(1-np.exp(-b/.088))
    v["thrust"] += (max(e.rumble,h.level)-v["thrust"])*(1-np.exp(-b/.11))
    pressure = v["thrust"]
    v["move"] += b*(.29+.8*pressure)
    bearing = v["steer"]
    yaw = (.17*np.sin(v["move"])+bearing*.58)*f.knob["yaw"]
    v["yaw"] += (yaw-v["yaw"])*(1-np.exp(-b/.28))
    # Counter-rotating diagonals with differential thrust. Synchronise at takeover.
    sign = np.array([1.,-1.,-1.,1.])
    lean = np.array([-1.,-1.,1.,1.])*v["yaw"]
    if jam==0.:
        v["rotor"][:] = 0.
    v["rotor"] += b*f.knob["rotors"]*sign*(-1 if hacked else 1)*(
        .12+.31*go+.34*pressure+(lean*.31+np.array([.06,-.04,.03,-.08]))*(1-seize))
    turn = np.cos(6.283*v["rotor"])
    active = np.clip(.63+.36*go+lean*.6+sign*(.27 if alternate else -.24),.18,1.)
    if s.calm>5 and not seize:
        active *= np.where(sign==v["snap"],.88,.2)
    i,m = v["joint"],v["motor"]
    lace = v["lace"]
    draw(rgb,i,main,active[m]*np.where(lace,.56+.37*turn[m],.30-.18*turn[m])*(1+.56*seize))
    draw(rgb,i,warning,(~lace)*(m==(v["attacks"]%4))*.48)
    # Four depth rails. Kick drives overlapping blades of air back from the motors.
    i,z = v["wire"],v["z"]
    direction = -1 if hacked else 1
    lag = (.77-z*direction)-2.42*k
    jet = np.clip((.38-np.abs(lag))*9,0,1)
    trail = np.clip((.17-np.abs(lag+.84))*13,0,1)
    draw(rgb,i,main,(jet+.44*trail)*(.18+.56*go))
    port = v["port"]
    packet = (np.sin(10*z+3*t+port*1.8)>.27)
    draw(rgb,i,main,packet*seize*.77)
    draw(rgb,i,c["scan"],(np.abs(z+.52*turn[port])<.09)*go*.61)
    # Rear telemetry jumps a row on each snap, then breaks into missing samples.
    i,u = v["rear"],v["line"]
    parity = v["rail"]==bool(cross)
    data = np.sin(16*u+v["move"]*2.6+v["snap"]*1.2)>.63
    draw(rgb,i,main,(parity & data)*(.13+.29*go))
    draw(rgb,i,warning,(~parity & (np.abs(u)<.22*pressure))*go*.38)
    # Front rotors alternate vertical and horizontal reach. Pitch the vehicle
    # by shortening one pair and extending the other into the gap.
    i,m,u = v["arm"],v["blade"],v["u"]
    axis,polarity = v["axis"],v["polarity"]
    blade = np.where(axis,turn[m],-turn[m])
    length = .115+.106*go+.138*blade+.18*lean[m]+.16*seize
    edge = .77-np.abs(u)
    body = np.clip((length-edge)*28,0,1)
    if mode==2 or jam<5:
        body *= np.where(np.cos(34*edge-4*v["move"])>0,1.,.17)
    draw(rgb,i,main,body*active[m]*(.52+.32*pressure+.3*seize))
    draw(rgb,i,main,(np.abs(edge-length)<.042)*(.39+.47*go))
    # Horizontal tearing goes in opposite directions across the upper/lower lines.
    scan = u*v["snap"]*(polarity if not alternate else 1)+.72-2.15*a
    draw(rgb,i,warning,(~axis)*(np.abs(scan)<.32)*max(0.,1.12-a)*(.36+.61*go))
    draw(rgb,i,main,axis*(np.abs(u)<.44*max(0.,1-k*1.45))*(.17+.41*go))
    build = .16+.84*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build
    # Twin tracking bars with a narrow black gutter and a detached tick.
    where = bearing*(polarity if cross else 1.)
    if mode==3 or hacked:
        where = (.6-abs(bearing))*polarity
    if seize:
        where = (.54*np.cos(jam*np.pi/2)*np.where(axis,1.,-1.)+.22*bearing)*polarity
    if lock:
        where = 0.
    d = np.abs(u-where)
    focus = axis if mode!=2 else ~axis
    if seize or lock:
        focus = np.ones_like(axis)
    reach = .075+.088*pressure+.045*seize
    j = i[(d<reach+.067)&focus]
    rgb[j] *= .09
    bright = max(h.level,np.exp(-v["latch"]/.48),float(lock))
    power = (.45+.28*bright+.10*seize)*s.hero_light*build**.55
    draw(rgb,i,c["lock"],(d<reach)*focus*power)
    draw(rgb,i,main,(np.abs(d-reach-.107)<.038)*focus*power)
    rgb *= min(1.,.18+3.2*f.energy)
