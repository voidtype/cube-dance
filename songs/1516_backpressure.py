"""Fatso VIP. A sewer flap makes a terrible seesaw. Two head torches track
the same lopsided fatberg as the original, now purple with a buttery crust.
The growl slaps more on. Every landing pumps mint bubbles up the other pipe.
The drop reverses the pressure and fires the whole plug at the ceiling.
It rebounds, splits between the stacks, then runs back along the roof.
After the break, the pumps work in reverse and the last hit blows both lids."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fatso - VIP", "artist": "Metrik", "bpm": 174.0, "seconds": 298}
SWATCHES = {"sludge": "#6e027e", "crust": "#ffba09", "torch": "#fff2ad",
            "water": "#00b881", "mint": "#81ffce", "brick": "#b13235"}
KNOBS = {"bulk": Knob(1.,.6,1.36), "rebound": Knob(1.,.45,1.3)}
PADS = {"blow lid": Pad("fire","crust"), "jam": Pad("hold","sludge")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    side = cube.rails & (np.abs(x)>np.abs(z))
    face = ~side & (z>0)
    # Distance from the fulcrum measured along the two halves of the front.
    u = np.where(cube.posts,2.3+y,np.where(y<0,np.abs(x),4.6-np.abs(x)))
    u[cube.corners] = np.where(y[cube.corners]>0,3.45,1.15)+.47*(
        np.abs(x[cube.corners])-np.abs(y[cube.corners]))*np.sign(-y[cube.corners])
    # Mottled surfaces cling differently to the four rows of each truss.
    lumps = .11*np.sin(9*x+5*y)+.08*np.sin(12*y-8*z)+.045*np.sin(17*x-9*y)
    p = np.flatnonzero(cube.posts)
    rim = np.flatnonzero(face)
    walls = np.flatnonzero(side)
    return dict(hero=Hero("bass",160,420), score=Score(), rim=rim, u=u[rim],
                sign=np.sign(x[rim]), lumps=lumps[rim], side=walls, z=z[walls],
                top=y[walls]>0, right=x[walls]>0, post=p, height=y[p],
                bank=np.sign(x[p]), front=z[p]>0, hinge=np.flatnonzero(cube.rails & ~side & (y<0) & (z>0)),
                x=x, diag=cube.diagonals[rim], clock=0., flow=0., growl=0., hit=0.,
                bang=99., act=0, start=0, kick=9., clap=9., mass=.22, lean=.85,
                target=1., knock=0, slaps=[], eyes=np.array([3.86,4.25]))


def show(rgb,i,tone,power):
    j = np.flatnonzero(power>.008)
    amps = power[j].astype(np.float32)
    idx = i[j]
    for k in range(3):
        rgb[idx,k] += amps*tone[k]


def render(f,rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",160,420), clock=0., flow=0., growl=0., hit=0., bang=99.,
                 act=0, start=0, kick=9., clap=9., mass=.22, lean=.85, target=1., knock=0, slaps=[])
        v["eyes"][:] = (3.86,4.25)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["clock"] += b
    v["bang"] += b
    if s.drop or f.pad["blow lid"].pressed:
        v.update(bang=0., start=e.beats, act=v["act"]%6+1, mass=1., slaps=[])
        if s.drop and f.track and f.track.phrase:
            seq = f.track.phrases
            v["act"] = max(1,sum(q.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                                for j,q in enumerate(seq) if q.time<=(f.track.elapsed or 0)+.35*s.span))
        v["target"] = -1. if v["act"]%2==0 else 1.
        v["lean"] = v["target"]
    a, t, act = v["bang"], v["clock"], v["act"]
    n = e.beats-v["start"]
    swap, reply, scene = n//8%2, n//16%2, s.scene%3
    burst = min(1.,max(0.,(12-a)/4))
    go = max(s.drive,burst)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    k, clap = v["kick"], v["clap"]
    v["growl"] += (h.level-v["growl"])*(1-np.exp(-b/.13))
    growl = v["growl"]
    v["flow"] += b*(.53+.67*e.rumble+.58*burst)
    v["hit"] *= np.exp(-b/.43)
    if h.note:
        v["hit"] = 1.
        v["mass"] = min(1.,v["mass"]+.105)
        v["slaps"] = v["slaps"][-3:]+[[0.,v["target"],.42+1.1*h.pitch]]
    if e.kick and a>7 and not f.pad["jam"].held:
        v["knock"] += 1
        if v["knock"]%(2 if not swap else 3)==0:
            v["target"] *= -1
    v["mass"] += (.25+.44*go-v["mass"])*(1-np.exp(-b/9))
    v["lean"] += (v["target"]-v["lean"])*(1-np.exp(-b/(.23 if go>.5 else .63)))
    lean = v["lean"]
    build = np.clip(1-s.togo/12,0,1)
    reverse = act>=4 and a<24
    # Brickwork shows through the jets. On the kick the flap bangs open
    # at the heavy end, kicking packets of water back along the side pipes.
    i,z = v["side"],v["z"]
    seam = np.cos(12*z+1.7*v["right"]+.62*growl)>-.24
    course = v["top"] ^ (v["right"]==bool(reply))
    show(rgb,i,c["brick"],seam*course*(z>-.27)*(.08+.32*go)*(1-burst))
    jet = np.abs(z-.92+2.35*k)<.29+.18*go
    show(rgb,i,c["water"],jet*(v["top"]==reverse)*max(0.,1-k)*(.32+.7*go))
    spray = np.cos(z*9-v["flow"]*4+2*v["right"])>.54-.32*e.rumble
    show(rgb,i,c["water"],spray*(z>-.47)*(v["top"]!=reverse)*(.15+.47*go+.34*burst))
    i = v["hinge"]
    x = v["x"][i]
    plank = (np.abs(x)<.19) | ((x*lean<0) & (np.abs(x)>.34))
    show(rgb,i,c["water"],plank*(.39+.38*go+.28*e.thump))
    show(rgb,i,c["mint"],(np.abs(x+.84*lean)<.16+.28*e.thump)*(.48+.44*go))
    # Bubbles on the light end. A clap throws a whole string of them,
    # a staggered second row sinks back down when the valve reverses.
    i,y = v["post"],v["height"]
    bank = v["bank"]
    other = bank*lean<0
    high = -y if reverse else y
    slope = high-.42*lean*bank
    d = slope+1.25-2.04*clap
    air = np.maximum(0.,1-clap*.61)
    dots = (np.cos(18*d)>-.27) & (d<.27) & (d>-.95)
    waterline = -.62+.23*e.rumble+.64*burst+.12*np.sin(t+bank)
    wave = np.abs(slope-waterline)<.115+.21*e.rumble
    gain = np.where(v["front"],1.,.44).astype(np.float32)
    show(rgb,i,c["water"],wave*gain*(.49+.41*go+.29*burst))
    show(rgb,i,c["mint"],dots*(other | (burst>.2))*air*gain*(.41+.65*go))
    if burst or scene==2:
        backwash = np.cos(8*y+bank*3*v["flow"])>.48
        show(rgb,i,c["water"],backwash*(~v["front"])*(bank*lean<0)*(.37*go+.45*burst))
    rgb *= s.light*(1-.76*build)

    # Wrapped round the edge so the plug stays in view through a bounce.
    i,u,side = v["rim"],v["u"],v["sign"]
    pos = .98*lean+.24*np.sin(t*.84)*(1-go)
    if a<12 and not f.pad["jam"].held:
        # A hard launch, a ceiling splat, then shorter elastic rebounds.
        j = min(2,int(a/4))
        p = (a%4)/4
        arc = 4*p*(1-p)
        throw = min(3.43,(3.18-.69*j)*arc*f.knob["rebound"])
        if act in (3,6):
            throw = min(3.48,(3.18-.4*j)*abs(np.sin(a*np.pi/2))*f.knob["rebound"])
        if act in (4,5):
            throw = 3.26-throw
        pos = v["target"]*(1.05+throw)
    elif go>.3 and not f.pad["jam"].held:
        pos += lean*(.35+.69*e.thump+.17*scene)*(1-build)
    elif f.pad["jam"].held:
        pos = 1.28*v["target"]
    pos *= 1-.48*build
    volume = (.44+.43*v["mass"]+.17*growl+.13*v["hit"]+.38*burst)*f.knob["bulk"]
    distance = np.abs(side*u-pos)
    distance = np.minimum(distance,9.2-distance)
    if act in (2,5,6) and a<16:
        distance = np.minimum(distance,np.abs(u-abs(pos))+.13)
    if act in (3,4) and a<12:
        distance = np.minimum(distance,np.abs(u-4.6+abs(pos))+.34)
    skin = volume+v["lumps"]-distance
    body = np.clip(18*skin,0,1)
    rind = np.clip(1.35-np.abs(skin-.09)*7,0,1)
    fat = .35+.24*np.sin(11*u+5*v["lumps"]-t)+.24*growl+.26*burst
    fresh = np.zeros_like(u)
    for slap in v["slaps"]:
        age,hand,at = slap
        slap[0] += b
        cut = np.abs(u-at-.85*age) < .17+.08*age
        np.maximum(fresh,cut*(side==hand)*np.exp(-age/.86),out=fresh)
    v["slaps"] = [slap for slap in v["slaps"] if slap[0]<2.65]
    bright = s.hero_light*(1-.67*build)
    rgb[i] *= (1-body*.96)[:,None]
    show(rgb,i,c["sludge"],body*(.61+fat)*(1-.82*rind)*bright)
    show(rgb,i,c["crust"],(rind*1.24+.12*body*fat+fresh*1.22)*bright)
    if burst:
        # Hydraulic hammer. A fork of water follows the cork along the
        # ceiling and breaks into beads at the far lip.
        gap = 4.6-u
        jump = np.abs(gap-1.65*abs(np.sin(a*np.pi/4)))
        fork = (u>3.47) & (jump<.29) & (body<.1)
        show(rgb,i,c["mint"],fork*burst*.85)
        plug = (u<1.43) & (u>.81) & (side*lean>0) & v["diag"]
        show(rgb,i,c["crust"],plug*burst*.8)
    # The men recoil from the growl. On impact their torch beams fly
    # apart and the crossed bars of the two manhole covers spring open.
    aim = np.array([3.21+.65*np.sin(.57*t),3.18+.51*np.cos(.68*t)])
    aim += .51*v["hit"]-.54*build
    v["eyes"] += (aim-v["eyes"])*(1-np.exp(-b/.22))
    beam = np.abs(u-np.where(side<0,*v["eyes"]))<.103+.045*go
    show(rgb,i,c["torch"],beam*bright*(.89-.42*burst))
    lid = v["diag"] & (u>3) & ((side*lean>0) | (burst>.1))
    show(rgb,i,c["mint"],lid*(.25+.72*e.crack+.64*burst)*bright)
    rgb *= min(1.,.22+3.6*f.energy)
