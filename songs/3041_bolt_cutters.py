"""A galvanised fence under a swinging lime lamp. Each snare cuts another
link, leaving two copper ends. The cutters freeze in the searchlight.
On the drop a black opening rolls up the fence, punching through four
more fences in depth. Later cuts start from the roof or tear diagonally."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Transgressor", "artist": "Hybris", "bpm": 172.0, "seconds": 382}
SWATCHES = {"zinc": "#7998ae", "lamp": "#a2ff12", "wire": "#ff5106", "edge": "#efffa8"}
KNOBS = {"swing": Knob(1., .35, 1.75), "coil": Knob(1., .55, 1.55)}
PADS = {"snip": Pad("fire","wire"), "breach": Pad("fire","lamp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Follow each half from ground centre, up the post and back in
    # to roof centre. Stagger adjacent rods half a link apart.
    cross = cube.rails & (abs(x)<abs(z))
    front = np.flatnonzero((z>0)&(cross|cube.posts|cube.corners))
    rear = np.flatnonzero((z<0)&(cross|cube.posts|cube.corners))
    side = np.flatnonzero(cube.rails & ~cross)
    u = np.where(cube.posts,1+.62*y,
                 np.where(cube.corners,1+.5*np.sign(y),
                          np.where(y<0,.62*abs(x),2-.62*abs(x))))
    stripe = (np.maximum(abs(x),abs(y))>.9)
    net = []
    for i in (front,rear):
        # The X panels are real diagonals. Glow on alternating ribs
        # lets the mesh turn over without blanking the entire post.
        link = u[i]*7+.47*(z[i]**2>.86)+.37*stripe[i]
        net.append((i,u[i],np.sign(x[i]),link.astype(np.float32),cube.corners[i],cube.diagonals[i]))
    depth = (1-z[side]*1.26)*.5
    return dict(score=Score(), hero=Hero("stab",300,1100), net=net,
                x=x[front], y=y[front], side=side, depth=depth, rail=np.sign(x[side]*y[side]),
                sheet=np.floor(4*depth), t=0., step=0, sidecut=-1, cut=9., drop=99.,
                kick=9., bass=0., start=0, act=0, swing=0., hit=9., tilt=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(step=0, cut=9., drop=99., kick=9., start=0, act=0, hit=9.,
                 hero=Hero("stab",300,1100), bass=0., tilt=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v["act"] = s.drops
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        v["start"] = e.beats
    v["drop"] = 0. if s.drop or f.pad["breach"].pressed else v["drop"]+b
    age = v["drop"]
    opened = max(0.,min(1.,(11-age)/3))
    drive = max(s.drive, opened)
    n = e.beats-v["start"]
    dawn = 1. if v["act"] else min(1.,v["t"]/32)
    flip = n//8%2
    scene = (n//32+v["act"])%3
    v["t"] += b
    v["swing"] += b*f.knob["swing"]*(.22+.24*drive+.08*scene)
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["hit"] = 0. if h.note else v["hit"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    bass = v["bass"]
    lamp = 1.03*np.sin(v["swing"])
    caught = abs(lamp-v["sidecut"])<.21 and age>10
    if h.note:
        v["tilt"] = .65*(h.pitch-.5)
    if (e.snap and not caught) or f.pad["snip"].pressed:
        v["step"] += 1
        if v["step"]>13:
            v["sidecut"] *= -1
            v["step"] = 1
        v["cut"] = 0.
    elif not caught:
        v["cut"] += b
    hot = np.exp(-v["cut"]/.72)
    bright = max(np.exp(-v["hit"]/.46), h.level*.78)
    # On the drop a roll with bright coiled turns leaves a void behind.
    # The second opens top first, the third unzips one half a beat late.
    reverse = (v["act"]%3==2) if age<11 else bool(n//16%2)
    rip = (v["act"]%3==0) if age<11 else scene==2
    pull = min(1.,max(0.,(12-s.togo)/12))
    gain = s.light*(1-.65*min(1.,pull*1.5))*(.44+.56*dawn)
    for layer,(i,u,side,link,corner,diag) in enumerate(v["net"]):
        if layer and (drive<.22 or dawn<.8):
            continue
        line = 2-u if reverse else u
        near = side==v["sidecut"]
        tooth = line*7-v["step"]
        spread = .14+.34*bass+.48*hot
        gap = near & (tooth < .2) & (tooth > -3.4-spread)
        # Bass bends the wire between the knots in opposite directions.
        bend = side*(bass-.3)*(.42+.34*np.sin(3.14*u))
        mesh = link+bend*(1-2*flip)+.24*layer
        metal = (abs(mesh-np.rint(mesh))<(.118+.069*drive+.045*bass))&~corner
        metal |= diag | (corner & (side==(1 if flip else -1)) & (scene==1))
        if layer:
            metal &= (side*(u-1)>.27) & (drive>.4)
        if dawn<1:
            metal &= (side==v["sidecut"]) | (line>1.95-1.95*dawn) | diag
        # Kicks tug two heavy reinforced hems towards the snip.
        wave = line-.14-1.8*v["kick"]
        hem = (abs(wave)<.21+.12*bass)&(v["kick"]<1.18)
        edge = (abs(tooth+.14)<.57)|(abs(tooth+3.48+spread)<.39)
        roll = line-(.31+1.21*((age-layer*.64)%1.95)/1.95)
        if rip:
            roll += .27*side
        if age<2.5:
            roll = line-(.54+.65*(age-.62*layer))+.20*side*rip
        size = (.31+.09*bass)*f.knob["coil"]
        coil = abs(roll)<size
        void = (roll < -size)&(opened>.2)
        metal &= ~gap & ~void
        if layer:
            rgb[i[metal]] = c["zinc"]*(.35*drive*gain)
            if opened:
                rgb[i[coil & (diag | metal)]] = c["lamp"]*(.46*opened*gain)
            continue
        # Bright orange sheared ends stay on when the light swings away.
        face = (metal*(.42+.36*drive+.13*bass))[:,None]*c["zinc"]
        face[hem & ~void] = c["lamp"]*(.22+.55*drive)
        face[near & edge & ~void] = c["wire"]*(.64+.36*hot)
        if hot>.045:
            sparks = abs(abs(tooth)-3.2*v["cut"])<.76
            face[sparks & (near | (drive>.6))] = c["wire"]*hot
        if opened:
            turns = .5+.5*np.cos(roll*35/f.knob["coil"]+.8*side)
            face[coil] = (c["lamp"]*(.32+.49*turns[coil,None])+
                          c["wire"]*(turns[coil,None]<.18)*.74)*opened
            face[abs(roll+size)<.057] = c["edge"]*.85*opened
        face *= gain
        # A stab kicks the lamp sideways. The cone gets wider as it falls.
        dx = abs(v["x"]-lamp-(1-v["y"])*v["tilt"])
        beam = (dx<.18+.18*(1-v["y"])+.17*bright)&(~void)&(metal|diag|(v["y"]>.77))
        face[beam] = c["lamp"]*(.44+.38*bright)*s.hero_light*(1-.55*pull)
        bulb = (v["y"]>.76)&(dx<.12+.16*bright)
        face[bulb] = c["edge"]*(.64+.23*bright)*s.hero_light
        rgb[i] = face
    # The four separate fence planes are clearest on the depth rails.
    j,z,plane = v["side"],v["depth"],v["sheet"]
    wire = abs(4*z-plane-.5)
    alarm = (v["rail"]==1-2*flip)
    rgb[j[(wire<.084+.095*bass)&alarm]] = c["zinc"]*gain*(.24+.51*drive)
    if opened:
        shock = (age-.47*plane)%2.
        rgb[j[(wire<.24)&(shock<.94)]] = c["lamp"]*gain*.65*opened
        rgb[j[(wire<.23)&(shock>=.94)&(shock<1.4)]] = c["wire"]*gain*.96*opened
    elif hot>.08:
        rgb[j[(abs(z-v["cut"])<.15)&~alarm]] = c["wire"]*hot*gain
    rgb *= min(1.,.33+3*f.energy)
