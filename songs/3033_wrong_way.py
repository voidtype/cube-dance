"""Maniac. One pair of cherry tail lamps weaving the wrong way through
a motorway full of paired xenon lights. The low riff steers, snares scrape
sodium down the barriers. The tail lamps go out at the drop. A car-shaped
hole tears across the carriageway and traffic swerves up both walls. Next
time it runs on the ceiling, then the two streams close like a pair of jaws."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Maniac - Original Mix", "artist": "Halogenix", "bpm": 174.0, "seconds": 299}
SWATCHES = {"brake": "#ff0900", "lamp": "#d9faff", "beam": "#5374a2",
            "sodium": "#ff8d00", "paint": "#ffdb54"}
KNOBS = {"speed": Knob(1.,.32,1.8), "swerve": Knob(1.,.2,1.42)}
PADS = {"overtake": Pad("fire","sodium"), "lights out": Pad("hold","beam")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    motorway = np.flatnonzero(cube.rails & (abs(z)<1.01))
    face = np.flatnonzero(cube.rails & (z>1.01))
    posts = np.flatnonzero(cube.posts & (z>0))
    signs = np.flatnonzero(cube.corners & (z>0))
    # Opposite lanes are offset in depth. A car grows from two close
    # points to a broad pair the instant it reaches the front.
    return dict(score=Score(),hero=Hero("lead",278,735),road=motorway,
                d=.5+.5*z[motorway],lane=(x[motorway]>0),roof=y[motorway]>0,
                face=face,x=x[face],up=y[face]>0,post=posts,height=.5+.5*y[posts],
                side=np.sign(x[posts]),signs=signs,right=x[signs]>0,top=y[signs]>0,
                diag=cube.diagonals[signs],cars=0.,brakes=0.,wheel=0.,aim=0.,gear=0,
                note=9.,k=9.,r=9.,passage=9.,clock=0.,low=0.,start=0,turn=1,act=0)


def stripe(x,w):
    return np.clip((w-abs(x))*55+.5,0,1)


def pair(x,g,w):
    return stripe(abs(x)-g,w)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",278,735),k=9.,r=9.,note=9.,passage=9.,act=0,
                 aim=0.,wheel=0.,last=.5,start=0,gear=0,cars=0.,clock=0.,low=0.,brakes=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(act=s.drops,start=e.beats,cars=.87,brakes=0.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.11)
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["r"] = 0. if e.snap else v["r"]+b
    v["passage"] += b
    v["note"] += b
    v["clock"] += b
    if e.snap:
        v["turn"] = -v["turn"]
    if h.note or (h.on and abs(h.pitch-v.get("last",.5))>.18 and v["note"]>.29) or f.pad["overtake"].pressed:
        # A new note changes lane immediately. The sliding skid follows.
        v["gear"] += 1
        direction = 1 if v["gear"]%2 else -1
        v.update(aim=direction*(.23+.44*h.pitch),last=h.pitch,note=0.)
        if f.pad["overtake"].pressed:
            v.update(passage=0.,aim=direction*.82)
    v["wheel"] += (v["aim"]-v["wheel"])*(1-np.exp(-b/.18))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    rush = min(1.,max(0.,(11-s.since)/3))
    go = max(rush,s.drive)
    n = e.beats-v["start"]
    act = (v["act"]-1)%3
    upside = (act==1 and s.drops>0) ^ bool(n//16%2 and s.since>10)
    dark = s.since<12 or f.pad["lights out"].held
    squeeze = min(1.,max(0.,(16-s.togo)/14))
    t,low,k,r = v["clock"],v["low"],v["k"],v["r"]
    attack = np.exp(-v["note"]/.48)
    car = np.clip((v["wheel"]+.13*np.sin(t*1.46))*f.knob["swerve"],-.73,.73)*(1-.94*squeeze)
    pace = (.16+.19*go+.19*low+.12*e.thump)*f.knob["speed"]
    v["cars"] += b*pace
    v["brakes"] += b*(.2+.24*go+.39*attack)*f.knob["speed"]
    # Headlamps in perspective with tapering blue beams aimed towards us.
    j,d,lane,roof = v["road"],v["d"],v["lane"],v["roof"]
    offset = lane*.48*(1-rush)+roof*(.26 if n//8%2 else .61)
    where = (v["cars"]+offset)%1
    delta = d-where
    width = .017+.021*d
    head = pair(delta,.042+.064*d,width)
    beams = np.clip(1-(delta-.105)/(.2+.24*low),0,1)*(delta>.105)
    allowed = np.where(roof==upside,1.,.35+.51*go)*(1-squeeze*lane)
    rgb[j] = (allowed*head*(.41+.47*d))[:,None]*c["lamp"]
    rgb[j] += (allowed*beams*(.55+.37*go))[:,None]*c["beam"]
    if not dark:
        brake = pair(d-1+v["brakes"]%1,.074,.041)*(lane==(car>0))*(roof==upside)
        rgb[j] += brake[:,None]*c["brake"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["k"]%1.
    hat = max(0.,1-abs(phase-.52)*5)*e.air
    if hat>.02:
        rgb[j] += ((abs(d*5-np.rint(d*5))<.10)*hat)[:,None]*c["paint"]

    # The front carriageway. Approaching pairs split around the driver.
    # At the third drop the roof and floor bear down on him together.
    i,x,up = v["face"],v["x"],v["up"]
    main = up==upside
    lean = np.where(main,car,-car if act==2 else car*.55)
    if dark:
        # Keep both cutouts in register until the third drop. Now they
        # shear apart and cross through dead centre on every other beat.
        lean = car*.77 if act!=2 else np.where(main,1.,-1.)*.52*np.cos(s.since*np.pi/2)
    gap = x-lean
    size = .18+.065*low+.046*attack
    across = np.abs(gap)-size
    fly = (v["cars"]+.5*(~main))%1
    pos = .12+.76*fly**2
    bulb = pair(across-pos,.087+.05*go,.052+.042*fly)
    tail = np.clip(1-(pos-across)/(.18+.25*go),0,1)*(across<pos-.1)
    shown = np.where(main,1.,.53+.4*go)*(across>0)
    rgb[i] = (bulb*shown*(.68+.24*attack))[:,None]*c["lamp"]
    rgb[i] += (tail*shown)[:,None]*c["beam"]
    if not dark:
        lamps = pair(gap,.15,.078+.024*h.level)*main
        rgb[i] *= (1-.94*(abs(gap)<.30)*main)[:,None]
        rgb[i] += (lamps*(.8+.59*attack))[:,None]*c["brake"]
        rgb[i] += (stripe(gap,.033)*main*e.thump*.48)[:,None]*c["brake"]
    else:
        # A hard dark silhouette cut out of two headlight fans.
        edge = stripe(across-.126,.124)
        flank = np.clip((across-.26)*7,0,1)
        rgb[i] += (flank*(.52+.34*low))[:,None]*c["beam"]
        rgb[i] += (edge*(.61+.28*attack))[:,None]*c["lamp"]
        rgb[i] += (stripe(across-.29,.08)*(.63+.37*h.level))[:,None]*c["sodium"]
    # Each kick widens the road from the centre to both verges.
    if k<1:
        flare = stripe(abs(x)-.12-1.04*k,.19+.08*low)*(across>0)
        rgb[i] += (flare*(.29+.71*go)*min(1.,(1-k)*3))[:,None]*c["paint"]
    # Up the walls, headlights in double file. The lowest bass opens
    # long beams behind the cars. Snare blades scrape down one guard rail.
    i,y,side = v["post"],v["height"],v["side"]
    if upside:
        y = 1-y
    pos = (v["cars"]*(1 if s.scene%2 else .75)+.31*(side>0)*(1-rush))%1.
    if rush:
        pos = (s.since*(.43 if act==0 else .56)+.11*side)%1.
    if act==2 and rush:
        pos = .5+.39*np.cos(s.since*np.pi/2)
    if act==2 and s.drops and (rush or n//8%2):
        y = abs(y-.5)*2
    lead = y-pos
    beam = np.clip(1+lead/(.23+.42*low),0,1)*(lead<-.09)
    rgb[i] = (beam*(.68+.49*go))[:,None]*c["beam"]
    rgb[i] += (pair(lead,.086,.043+.015*go)*(.52+.43*go))[:,None]*c["lamp"]
    if rush:
        if act==2:
            rgb[i] += ((y>pos+.14)*rush*(.68+.27*low))[:,None]*c["sodium"]
        else:
            rgb[i] += (stripe(y-(pos+.5)%1,.124)*rush)[:,None]*c["sodium"]
    hit = min(r,v["passage"])
    skid = (side==v["turn"]) | (v["passage"]<1) | (rush>.4)
    if hit<1.2:
        scrape = stripe(y-(1-hit),.21+.15*low)*skid
        rgb[i] += (scrape*min(1.,(1.2-hit)*2)*(.46+.64*go))[:,None]*c["sodium"]
    if v["note"]<.85:
        cut = stripe(y-.18-.64*v["last"],.07+.095*attack)*(side==np.sign(v["aim"]))
        rgb[i] += (cut*(.5+.56*attack))[:,None]*c["paint"]
    # Reflectors mark the corner about to be hit.
    i = v["signs"]
    verge = (v["right"]==(car>0))^(v["top"]==upside)
    hot = np.where(v["diag"],e.crack,low)
    rgb[i] = (hot*(verge | (rush>.1))*(.22+.62*go))[:,None]*c["sodium"]
    rgb *= s.light*(1-.8*squeeze)*min(1.,.24+3*f.energy)
