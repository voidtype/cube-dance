"""Gears. Cold steel racks lock together one kick at a time. Opposite teeth
push in opposite directions. The synth stamps a single blue-white driving tooth
into the front, the snare throws the clutch and bass loads the teeth behind it.
When the low end returns a bearing strips, spraying white chips from the corner.
The freed racks overrun at double speed. Next time two gears shear in opposition."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Gears", "artist": "Culture Shock", "bpm": 173.72, "seconds": 296}
SWATCHES = {"cobalt":"#0831ff", "steel":"#63aaff", "chip":"#e2faff", "heat":"#ff310b"}
KNOBS = {"ratio": Knob(1.,.5,1.75), "bite": Knob(1.,.55,1.5)}
PADS = {"strip": Pad("fire","chip"), "reverse": Pad("toggle","cobalt")}


def setup(cube):
    p = cube.xyz.astype(np.float32)
    i,k = np.flatnonzero(cube.edges),np.flatnonzero(cube.corners)
    r = p[i]
    x,y,z = r.T
    a = abs(r).argmin(1)
    u = r[np.arange(i.size),a]
    out = (abs(r)>1.16).sum(1)==2
    # Four meshed racks on the front, with the drive shafts between faces.
    post,shaft = a==1,a==2
    face = (~shaft)&(z>0)
    wheel = np.where(post,np.where(x<0,0,2),np.where(y>0,1,3))
    way = np.where(post,np.sign(x),np.where(shaft,np.sign(x*y),np.sign(y)))
    corner = p[k]
    X,Y,Z = corner.T
    angle = np.arctan2(Y-np.sign(Y)*1.15,X-np.sign(X)*1.15)
    gaps = [np.linalg.norm(r-q,axis=1) for q in cube.corner_xyz[[3,7,5,1]]]
    return dict(hero=Hero("lead",265,1230),score=Score(),edge=i,joint=k,u=u,shaft=shaft,
                post=post,face=face,rack=wheel,outer=out,direction=way.astype(np.float32),
                side=x>0,angle=angle,front=Z>0,lace=cube.diagonals[k],
                hub=np.where(Y>0,np.where(X>0,1,0),np.where(X>0,2,3)),
                gaps=gaps,t=0.,since=999.,start=0,breaks=0,long_rest=False,gap=0.,peak=.001,
                low=0.,fast=0.,slow=0.,tick=0.,spring=0.,free=0.,kick=9.,snap=9.,
                stamp=0,spot=.5,note=9.,chips=99.,broken=0,clutch=0,drive=0.)


def motor(f,v,s,dt):
    # No phrase grid. Hear the return of the fundamental independently
    # of the treble build. Keep the motor coasting between syncopated kicks.
    wave = f.audio.wave
    sub = .25*f.audio.bass
    if wave is not None and len(wave)>=64:
        samples = np.asarray(wave).mean(axis=1)
        spectrum = abs(np.fft.rfft(samples*np.hanning(len(samples)),256))
        sub = float(np.linalg.norm(spectrum[2:6]))/len(samples)
    v["peak"] = max(.001,sub,v["peak"]*np.exp(-dt/180))
    v["fast"] += (sub-v["fast"])*(1-np.exp(-dt/.45))
    v["slow"] += (sub-v["slow"])*(1-np.exp(-dt/6))
    v["since"] += dt
    v["t"] += dt
    hard = sub > .51*v["peak"]
    # After a real gap engage on the attack. Without that gap wait
    # for a sustained change, so little kick fills cannot strip a gear.
    return_hit = hard and v["gap"]>3.55 and sub>4.1*max(.005,v["slow"])
    if return_hit:
        v["long_rest"] = v["gap"]>5
    v["gap"] = 0. if hard else v["gap"]+dt
    heavy = v["fast"] > max(.022, 1.87*v["slow"], .53*v["peak"])
    rising = (return_hit or heavy) and v["t"]>20 and v["since"]>30
    slam = rising or (f.track is not None and s.drop and v["since"]>24)
    if slam:
        v["since"],v["start"],v["breaks"] = 0.,s.ear.beats,v["breaks"]+1
    strength = min(1.,v["fast"]/(.38*v["peak"]))
    v["drive"] += (strength-v["drive"])*(1-np.exp(-dt/(.24 if strength>v["drive"] else 2)))
    s.drop = slam
    return slam


def paint(out,tone,value):
    v = value.astype(np.float32,copy=False)
    for a in range(3):
        out[:,a] += v*tone[a]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",265,1230),t=0.,since=999.,start=0,breaks=0,long_rest=False,gap=0.,
                 peak=.001,fast=0.,slow=0.,tick=0.,spring=0.,free=0.,kick=9.,snap=9.,
                 note=9.,chips=99.,low=0.,drive=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    dt,e = f.dt/s.span,s.ear
    slam = motor(f,v,s,dt)
    n = e.beats-v["start"]
    back = bool(n//16%2) != f.pad["reverse"].active
    scene = (n//32+v["breaks"])%4
    if slam:
        v["pair"] = v["breaks"]%2==0 or v["long_rest"]
        v["long_rest"] = False
    double = v["breaks"]>0 and v.get("pair",False)
    if slam or f.pad["strip"].pressed:
        v.update(chips=0.,broken=1 if double else 0)
    else:
        v["chips"] += dt
    age = v["chips"]
    open_gear = min(1.,max(0.,(14-age)/5))
    go = max(open_gear,.52*s.drive+.48*v["drive"])
    idle = min(1.,max(0.,(v["gap"]-2)/2.2))*(1-open_gear)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.115))
    low = v["low"]
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["kick"] = 0. if e.kick or slam else v["kick"]+dt
    if e.snap:
        v["clutch"] = (v["clutch"]+1)%4
    sign = -1 if back else 1
    if e.kick or slam:
        v["spring"] += sign*f.knob["ratio"]
    # Advance one tooth. Show the passage through half mesh, then
    # recoil into the recess. A stripped wheel spins between kicks.
    take = v["spring"]*(1-np.exp(-dt/.16))
    v["spring"] -= take
    v["tick"] += take
    v["free"] += sign*dt*open_gear*f.knob["ratio"]*2.
    phase = v["tick"]+.16*np.sin(10*v["kick"])*np.exp(-v["kick"]/.42)
    v["note"] += dt
    if h.note or (h.on and v["note"]>.32 and abs(h.pitch-v["spot"])>.20):
        v.update(stamp=(v["stamp"]+sign)%4,note=0.,spot=h.pitch)
    stamp = max(np.exp(-v["note"]/.39),.69*h.level)
    i,k = v["edge"],v["joint"]
    u,front,rack = v["u"],v["face"],v["rack"]
    edge = np.zeros((len(i),3),np.float32)
    joint = np.zeros((len(k),3),np.float32)
    # Double row racks. Bass brings the inner row into mesh. Alternate
    # straight and helical cuts, and split into two gear ratios every 32.
    count = (5,6,4,7)[scene]
    turns = phase+v["free"]*(np.where(v["side"],1,-1) if double else 1)
    cut = .19 if n//8%2 else -.09
    pos = .5*(1+u)*count+turns*v["direction"]+v["outer"]*cut
    if scene==2:
        pos += (1-abs(u))*.47
    if scene==3:
        pos += v["shaft"]*u*2
    gap = abs(pos-np.rint(pos))
    width = (.105+.084*low+.026*open_gear)*f.knob["bite"]
    teeth = gap<width
    high = np.exp(-v["kick"]/.39)
    depth = np.where(front,1.,np.where(v["shaft"],.59*go,.08*go))
    # In the hush a single pair of racks remains, slowly decoupling.
    alive = np.where(front | (go>.41),1.,0.)
    on = (rack%2==n//8%2)
    depth *= alive*np.where(on,1.,.36+.64*go)
    depth *= np.where(v["shaft"] & ~on,.08+.92*open_gear,1.)
    if idle:
        depth *= 1-idle*np.where(on,.18,.92)
    paint(edge,c["cobalt"],teeth*depth*(.70+.27*low))
    paint(edge,c["steel"],(gap<.079)*depth*(.29+.29*high+.17*open_gear))
    # Kick punches an oversize shoulder into the moving teeth on each
    # front rack. Snare shoves a steel dog across the other two.
    stroke = abs(u-.82*v["direction"]*(1-2.6*v["kick"]))
    paint(edge,c["cobalt"],(stroke<.29)*front*go*.94)
    paint(edge,c["steel"],(stroke<.115)*front*go*.68)
    clutch = (rack%2==v["clutch"]%2)&front
    jaw = abs(abs(u)-.88+1.57*v["snap"])
    paint(edge,c["steel"],(jaw<.195)*clutch*go*.6)
    paint(edge,c["chip"],(jaw<.057)*clutch*go*.56)
    # A bearing turns in each front corner. A local black gap strips the
    # nearest teeth, then the shards bounce off all three adjoining racks.
    bearing = v["front"]
    boss = (v["hub"]%2==n//8%2)
    spin = np.cos(2*v["angle"]+np.pi*(phase+v["free"]))
    paint(joint,c["cobalt"],bearing*(spin>.24)*(.55+.43*go))
    paint(joint,c["steel"],v["lace"]*bearing*boss*(.25+.74*low))
    paint(joint,c["heat"],bearing*(~v["lace"])*(v["hub"]==v["clutch"])*(.33+.66*e.crack))
    if open_gear:
        broken = v["broken"]
        stripped = v["hub"]==broken
        d = v["gaps"][broken]
        if double:
            stripped |= v["hub"]==(broken^2)
            d = np.minimum(d,v["gaps"][broken^2])
        joint[stripped&bearing] = c["heat"]*(.56+.41*high)
        edge[d<.54] *= .1
        # White shards fall out of step with the red-hot wound.
        trail = (age*1.75-d*.92)
        flying = (trail>=0)&(trail<5)
        bits = abs(trail-np.rint(trail))
        paint(edge,c["chip"],flying*(bits<.071)*open_gear*(d<2.52)*.89)
        paint(edge,c["heat"],flying*(bits>.071)*(bits<.17)*open_gear*(d<2.52))
        paint(edge,c["steel"],teeth*open_gear*(front | v["shaft"])*.29)
    dim = s.light*(1-.65*idle)*(1-.17*h.shine)
    edge *= dim
    joint *= dim
    # Mark one driving tooth with white enamel and cut out its neighbours.
    # Each note picks the next rack, the pitch selects the tooth on it.
    pick = (rack==v["stamp"])&front
    seat = .5+round((v["spot"]-.5)*(count-2))/count
    tooth = abs((u+1)*.5-seat)*count
    edge[pick & (tooth<.91)] *= 1-.95*stamp
    paint(edge,c["chip"],pick*(tooth<.52)*stamp*1.24*s.hero_light)
    paint(edge,c["heat"],pick*(tooth>.52)*(tooth<.71)*stamp*s.hero_light)
    rgb[i],rgb[k] = edge,joint
    rgb *= (.28+.72*min(1.,3.5*f.energy))*(1+.14*open_gear)
