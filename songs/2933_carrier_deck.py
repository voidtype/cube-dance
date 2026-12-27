"""Full Send from a carrier deck. Kick raises the blast shields, sub loads
the ram and each lead attack jerks the nose gear forward one detent.
At release a jet leaps off the bow in a double plume of steam. Wingtip
lights bank up the two front posts, then the next pair cross inverted."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Full Send", "artist": "1991", "bpm": 174.0, "seconds": 229}
SWATCHES = {"deck": "#6914fc", "signal": "#a1ff00", "steam": "#dbfff1",
            "gauge": "#2cdf16", "shield": "#ae2aff"}
KNOBS = {"bank": Knob(1,.2,1.65), "steam": Knob(1,.2,1.6)}
PADS = {"scramble": Pad("fire","signal"), "invert": Pad("toggle","shield")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    banks = []
    for sign in (-1,1):
        i = np.flatnonzero(cube.rails & (abs(x)>.76) & (sign*y>0))
        banks.append((i,.5+.64*z[i],x[i]>0,abs(x[i])>.92))
    posts = np.flatnonzero(cube.posts)
    bow = np.flatnonzero((cube.rails|cube.corners)&(z>.74)&(abs(z)>=abs(x)-.24)&(abs(y)>.75))
    return dict(score=Score(),hero=Hero("lead",310,635),banks=banks,
                posts=posts,y=y[posts],front=z[posts]>0,side=np.sign(x[posts]),
                outside=abs(x[posts])>.91, bow=bow,x=x[bow],top=y[bow]>0,
                grit=cube.rng.random(cube.n).astype(np.float32),
                beat=0, flight=30., volley=0, count=0, strike=8., clap=8., gate=8.,
                note=8., pitch=.5, low=0., roll=0., calls=0)


def mark(rgb,i,tone,a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(beat=0, flight=30., volley=0, count=0, strike=8., clap=8., gate=8.,
                 note=8., low=0., calls=0, hero=Hero("lead",310,635))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(beat=e.beats,volley=s.drops,count=0,flight=0.,strike=0.,clap=0.)
        if f.track and f.track.phrase:
            v["volley"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["beat"]
    mirror = n//8%2
    double = (v["volley"] in (2,4)) ^ bool(n//16%2)
    inverted = bool(v["volley"]>=3) ^ f.pad["invert"].active
    act = (s.scene+v["volley"])%3
    surge = max(0.,min(1.,(12-s.since)/4))
    drive = max(s.drive,surge)
    v["roll"] += (0 if f.freeze else -1 if f.reverse else 1)*b*(.29+.78*drive)
    v["note"] += b
    hit = h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.23)
    if hit:
        v.update(note=0., pitch=h.pitch, calls=v["calls"]+1)
    call = max(.73*h.level,np.exp(-v["note"]/.46))
    v["strike"] = 0. if e.kick else v["strike"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["gate"] = 0. if e.beat else v["gate"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    low,k,t = v["low"],v["strike"],v["clap"]
    # In the fast sections dispatch a fresh flight on the first real
    # attack after the rails are clear. Each pair banks the opposite way.
    v["flight"] += b
    interval = (7.6,5.6,3.65)[act] if s.storm>.55 else 7.65
    if f.pad["scramble"].pressed or (drive>.47 and v["flight"]>interval and (hit or e.kick)):
        v.update(flight=0.,count=v["count"]+1)
    age = v["flight"]
    run = min(1.,age/1.42)
    plane = .06+.94*(1-(1-run)**2)
    steam = max(0.,min(1.,(2.6-age)/1.35))
    tension = min(1.,max(0.,1-s.togo/16))
    motor = (.23+.77*drive)*(1-.82*tension)
    opening = max(0.,min(1.,(24-s.opened)/24)) if not s.drops else 0.
    launch = min(1.,max(0.,(3.5-age)/1.7))*surge
    # Two depth rails lead straight to the front. The steam leaves separated
    # knots behind the shuttle. Bass pushes the green pressure reading out.
    for j,(i,q,right,outer) in enumerate(v["banks"]):
        main = j==int(inverted)
        selected = (right==bool(mirror)) | double
        dash = abs(np.sin(q*14.14))>.71
        fill = (q<.19+.74*low)&(q>.08)
        pressure = fill*dash*(.4+.58*low)*motor
        if main:
            mark(rgb,i,c["gauge"], pressure*(.12+.88*selected))
            mark(rgb,i,c["deck"], outer*(~dash)*motor*(selected | (surge>.1))*(.4+.50*low))
        else:
            hat = min(1.,e.air*4)*max(0.,1-abs(v["gate"]-.51)*5)
            mark(rgb,i,c["signal"], dash*hat*motor*selected)
        if steam and (main or double):
            dist = plane-q
            mist = np.clip((.62-dist)*2.4,0,1)*(dist>0)*(.25+.7*(v["grit"][i]>.46))
            mark(rgb,i,c["steam"], mist*steam*f.knob["steam"]*(.45+.47*surge))
            mark(rgb,i,c["signal"], (abs(dist)<.145)*steam*(1. if main else .65))
    # The front blast shields pivot from the bottom (or top) corners.
    # A clap throws an opposed pair of shutters back across the bow.
    i,x,top = v["bow"],v["x"],v["top"]
    deck = top==inverted
    r = abs(x)
    piston = .13+.79*min(1.,k*1.6)
    shield = (abs(r-piston)<.25)*max(0.,1-k/1.1)
    stripe = abs(np.sin(x*12.56))>.58
    mark(rgb,i,c["shield"], deck*shield*motor)
    mark(rgb,i,c["deck"], deck*stripe*(r>.21)*(r<.81)*(.25+.58*low)*motor)
    split = abs(r-1.19+1.31*t)
    shut = (split<.30)*max(0.,1-t/1.05)
    mark(rgb,i,c["signal"], ~deck*shut*motor)
    mark(rgb,i,c["deck"], ~deck*stripe*(r>.42)*(.3+.64*surge)*motor*(1-.94*opening))
    # Wingtip lamps. A short steep climb, level out, roll. During the
    # second sortie two aircraft exchange heights in a scissors manoeuvre.
    a,y,side,front = v["posts"],v["y"],v["side"],v["front"]
    if inverted:
        y = -y
    tilt = side*(-1 if (mirror+v["count"])%2 else 1)
    climb = min(1.,max(0.,(age-.59)/1.50))
    bank = np.sin(v["roll"]+v["pitch"]*1.42)*f.knob["bank"]
    cruise = .27*np.sin(.7*v["roll"])+.46*bank*tilt
    centre = -.77+(cruise+.77)*(1-(1-climb)**2)
    if act==0:
        centre = centre+.16*tilt*e.thump
    diff = centre-y
    escort = front | (((side>0)==bool(mirror)) & (surge>.05))
    live = np.where(front,1.,.35)*escort*motor
    tail = (diff>.105)&(diff<.34+.52*low+.29*surge)
    mark(rgb,a,c["deck"], tail*live*(.55+.42*low)*(1-launch))
    mark(rgb,a,c["signal"], (abs(diff)<.115+.083*call)*live)
    if double:
        mark(rgb,a,c["shield"], (abs(y+centre)<.124+.055*low)*live)
    # Shield recoil and the snare's backwash, seen even between launches.
    punch = abs(y+.82-2.25*k)
    recoil = (punch<.32)*max(0.,1-k)*live
    mark(rgb,a,c["shield"], recoil)
    vent = abs(y-.91+2.12*t)
    mark(rgb,a,c["steam"], (vent<.27)*max(0.,1-t)*live*v["outside"]*.72)
    if launch:
        # White vapour spreads from two slots at the lip of the deck.
        plume = np.clip((.32+.72*age-y)*4,0,1)*np.clip((y+1.12-.48*age)*5,0,1)
        flecks = np.where(v["outside"],.83,.51*(v["grit"][a]>.48))
        mark(rgb,a,c["steam"], plume*front*launch*flecks*f.knob["steam"])
        mark(rgb,i,c["signal"], deck*(r>.44)*launch*.82)
    if surge:
        mark(rgb,a,c["signal"], (abs(y+centre)<.29)*front*surge*.57)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.2*call)
    # Each attack latches a new pair of bright jaws one tooth closer to
    # centre. They spring apart on firing, then grab the next nose wheel.
    latch = .74-.135*(v["calls"]%5)
    if age<1.42:
        latch = (.10+.78*run)*min(1.,v["note"]*4)+latch*max(0.,1-v["note"]*4)
    gap = abs(r-latch)
    mark(rgb,i,c["signal"], deck*(gap<.185+.09*h.level)*(.57+.49*call)*s.hero_light)
    mark(rgb,i,c["steam"], deck*(gap<.084)*call*s.hero_light)
    mark(rgb,a,c["steam"], (abs(diff)<.083)*front*call*s.hero_light)
    rgb *= min(1.,.22+3*f.energy)
