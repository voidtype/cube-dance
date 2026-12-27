"""A canvas mailbag swings from a steel hook, its green lamp talking
in the little high synth stabs. Crimson mail cars rattle past behind it.
A sorting arm whips out and snatches the bag over the lintel. Next express
the exchange goes underfoot. On the last, two bags pass in opposite directions.
Kicks turn the wheels, snare throws the points, the bass tows the carriages.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Beans Baxter", "artist": "Feed Me", "bpm": 128.0, "seconds": 333}
SWATCHES = {"mail": "#ed0029", "coach": "#930015", "canvas": "#e47b22",
            "iron": "#a2b7cf", "lamp": "#5bff0a", "bulb": "#dcff9d"}
KNOBS = {"freight": Knob(1.,.45,2.), "swing": Knob(1.,0.,1.9)}
PADS = {"snatch": Pad("fire","canvas"), "signal": Pad("hold","lamp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Map the front rim in edge lengths, zero at the left post's midpoint.
    side = np.abs(x)>np.abs(y)
    path = np.where(side,np.where(x<0,y/2,2-y/2),np.where(y>0,1+x/2,3-x/2))
    rim = np.flatnonzero((z>.72) & (cube.posts | cube.corners | (abs(x)<.78)))
    rails = np.flatnonzero(cube.rails)
    # The train takes the long route around the back of the platform.
    track = np.where(abs(z)>abs(x),np.where(z>0,x,4-x),np.where(x>0,2-z,6+z))
    return dict(score=Score(), hero=Hero("lead",307,695), x=x,y=y,z=z,
                rim=rim, path=path[rim].astype(np.float32), outer=z[rim]>.9,
                rail=rails, track=track[rails].astype(np.float32),
                point=np.flatnonzero(cube.corners & (z>0)), diag=cube.diagonals,
                axle=np.flatnonzero(cube.posts), time=0., travel=0., pull=0.,
                start=0, trip=0, age=99., from_side=0, way=1, lamp=9., pitch=.3,
                snap=9., kick=9., signal=1, last=-1)


def add(rgb,i,tone,w):
    j = np.flatnonzero(w>.008)
    rgb[i[j]] += tone*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(age=99., lamp=9., snap=9., kick=9., start=0, trip=0, from_side=0,
                 pull=0., travel=0., last=-1, hero=Hero("lead",307,695))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["signal"] *= -1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["lamp"]>.28):
        v.update(lamp=0.,pitch=h.pitch)
    else:
        v["lamp"] += b
    if s.drop:
        v.update(start=e.beats,trip=s.drops)
        if f.track and f.track.phrase:
            v["trip"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)
    n = e.beats-v["start"]
    act = (s.scene+v["trip"])%4
    fan = min(1.,max(0.,(11-s.since)/3))
    drive = max(s.drive,fan)
    distant = f.track and f.track.phrase and f.track.phrase.kind in ("intro","down","outro")
    quiet = bool(distant or (not v["trip"] and f.track and f.track.phrase and f.track.phrase.kind=="up"))
    if quiet:
        drive *= .48
    # When the train returns the waiting station has changed sides.
    repeat = (8 if act in (2,3) else 16) if drive>.45 else 32
    collect = e.beat and n%repeat==0 and n!=v["last"] and v["age"]>5 and s.opened>16 and s.togo>12
    if s.drop or collect or (f.pad["snatch"].pressed and v["age"]>2.8):
        v["from_side"] = 2-v["from_side"]
        v.update(age=0.,last=n)
        v["way"] = -1 if (v["trip"]==2) ^ (n//16%2==1) else 1
    age,t = v["age"],v["time"]
    k,a = v["kick"],v["snap"]
    v["pull"] += (e.rumble-v["pull"])*(1-np.exp(-b/.19))
    low = v["pull"]
    v["travel"] += b*f.knob["freight"]*(.14+drive*(.38+low*.73)+.24*fan)*(-1 if n//16%2 else 1)
    x,y,z = v["x"],v["y"],v["z"]
    # Cars are long solid blocks with dark couplers and two punched
    # windows on the upper rods. The far track passes between their gaps.
    i = v["rail"]
    track = v["track"]
    coach = track*(1.25 if act in (0,1) else 1.75)-v["travel"]
    if n//8%2:
        coach = np.where(y[i]>0,coach,coach+2*v["travel"]+.5)
    u = coach-np.floor(coach)
    up = y[i]>0
    outside = abs(y[i])>.9
    near = z[i]>.7
    power = np.where(near,.81,.36+.33*drive)*(.37+.56*drive+.19*fan)
    body = (u>.08)&(u<.33+.24*low)
    windows = (abs(abs(u-.32)-.115)<.051)
    add(rgb,i,c["mail"],body*outside*power*(near | (not quiet)))
    add(rgb,i,c["coach"],(~outside)*windows*(.36+.41*drive)*(z[i]>-.35))
    hat = min(1.,e.air*2.8)*max(0.,1-abs(f.audio.beat-.5)*4.4)
    add(rgb,i,c["iron"],up*windows*(~outside)*(.12+.53*hat)*power)
    # A pair of connecting rods makes one revolution per kick.
    crank = np.cos(2*np.pi*min(k,1.))
    wheel = abs(abs(x[i])-.4-.27*crank)
    add(rgb,i,c["iron"],(~up)*near*(wheel<.14)*(.15+.58*max(0.,1-k))*drive)
    i = v["axle"]
    root = y[i]+.68
    piston = abs(root-(.12+.54*low)*(1-crank)*.5)
    add(rgb,i,c["mail"], (piston<.135)*(k<.96)*drive*(.78+.16*fan))
    add(rgb,i,c["coach"], (root>0)*(root<.08+.31*low)*(z[i]>0)*(.26+.54*drive))
    # Station points switch diagonal on a snare and the steel blade
    # cuts right through the front from the newly selected corner.
    i = v["point"]
    select = x[i]*y[i]*v["signal"]>0
    add(rgb,i,c["mail"], (select==v["diag"][i])*(.25+.44*drive)*(select | (fan>.1)))
    i,p = v["rim"],v["path"]
    cut = abs((p-.5-(v["signal"]<0)-min(a,1.)*1.8+1)%2-1)
    add(rgb,i,c["iron"], (cut<.145)*max(0.,1-a)*(.26+.47*drive))
    # The hook reaches for the satchel, then tows it around two corners.
    # A shorter arm recoils with a damped swing after the handoff.
    progress = np.clip((age-.19)/2.18,0,1)
    travel = 1-np.cos(np.pi*progress)
    swing = (.071*np.sin(t*1.34)+.17*np.sin(7*age)*np.exp(-max(0.,age-2.4)*1.45))*f.knob["swing"]
    transit = age<2.4
    waiting = .087+swing+.065*h.level
    bags = 2 if v["trip"]>=3 and (drive>.48 or age<4) else 1
    lamp = max(np.exp(-v["lamp"]/.54),h.level*.82,float(f.pad["signal"].held))
    rgb *= s.light*(.13+.87*np.clip(s.togo/8,0,1))*(1-.18*lamp)
    for j in range(bags):
        start = (v["from_side"]+2*j)%4
        direction = v["way"]*(1 if start==0 else -1)
        if j:
            direction *= -1
        pos = start+direction*travel + .11*np.sin(age*6)*transit
        pos += (1 if start==0 else -1)*waiting*np.cos(np.pi*progress)
        d = ((p-pos)*direction+2)%4-2
        arm = .29+.51*min(1.,max(0.,(3-age)*1.5))
        hook = d if transit else (p-pos)*(1 if start==2 else -1)
        strap = ((hook>.17)&(hook<arm)&v["outer"]) | (abs(hook-arm)<.034)
        glow = .57+.27*fan
        add(rgb,i,c["iron"], strap*glow*s.light)
        half = .218+.056*low+.04*transit
        # Two leather seams turn over with the bag. Each note moves the
        # lamp to a new pocket and opens the canvas around it.
        seam = abs(abs(d)-half*.71)<.024
        sack = abs(d)<half
        rgb[i[sack]] *= .11
        add(rgb,i,c["canvas"],sack*(~seam)*(.58+.23*v["outer"]+.16*fan)*s.hero_light)
        dot = abs(d-(v["pitch"]-.5)*.23)
        light = (dot<.065+.074*lamp)*s.hero_light
        rgb[i[light>.1]] *= .08
        add(rgb,i,c["lamp"],light*(.64+.65*lamp))
        add(rgb,i,c["bulb"],(dot<.04)*lamp*.52*s.hero_light)
    rgb *= min(.88,.2+3*f.energy)
