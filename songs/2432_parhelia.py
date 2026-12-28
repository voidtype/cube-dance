"""Sun dogs. A butter-white sun rocks between two ice crystals on the front lintel.
Each vocal chop refracts into two peach copies which move in perfect sympathy. The
kick breaks the reflection on the ice below them. At the drop a mint halo joins all
three, then the sun rolls over the roof and leaves its copies dancing alone.
The second halo opens from below and the two copies trade heights."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sun Models feat. Madelyn Grant", "artist": "Odesza", "bpm": 119.99, "seconds": 159}
SWATCHES = {"butter": "#fff5b7", "peach": "#ff6254", "ice": "#00ceab", "glint": "#9effe4"}
KNOBS = {"refraction": Knob(1, .2, 1.42), "sway": Knob(1, .25, 1.35)}
PADS = {"halo": Pad("fire", "glint"), "invert": Pad("toggle", "peach")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = z>.78
    pole = np.flatnonzero(cube.posts)
    lintel = np.flatnonzero(cube.rails & (y>0))
    ice = np.flatnonzero(cube.rails & (y<0))
    flat = np.where(abs(x)>abs(z),z,x)
    # Map the two roof corners into the floor and up again around the outside.
    rail = np.abs(y)>np.abs(x)
    loop = np.where(rail,np.where(y>0,abs(x),4-abs(x)),2-y)
    wire = (np.maximum(abs(x),abs(y))>.96) & (z>.96) & ~cube.diagonals
    return dict(hero=Hero("voice",395,1010), score=Score(), x=x, y=y, z=z, u=flat,
                front=front, pole=pole, top=lintel, ice=ice, loop=loop, rim=np.flatnonzero(wire),
                facets=np.flatnonzero(cube.diagonals & front), grain=cube.rng.random(cube.n).astype(np.float32),
                time=0., key=0., last=.5, hit=0., age=9., step=0, kick=9.,
                snap=9., low=0., ring=99., start=0, passage=0, swing=0., split=0.)


def mark(d, w):
    return np.clip(.5+(w-np.abs(d))*38,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",395,1010), time=0., key=0., last=.5, hit=0., age=9.,
                 step=0, kick=9., snap=9., low=0., ring=99., start=0, passage=0, swing=0., split=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(passage=s.drops, start=e.beats, step=0)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["passage"] = sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                               for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)) or s.drops
    v["ring"] = 0. if s.drop or f.pad["halo"].pressed else v["ring"]+b
    v["time"] += b
    v["age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.21))
    t,kick,snap,low = v["time"],v["kick"],v["snap"],v["low"]
    count = e.beats-v["start"]
    reply = count//8%2
    act = s.scene%3
    second = v["passage"]%2==0 and v["passage"]>0
    flip = bool(second) ^ f.pad["invert"].active
    ring = v["ring"]
    noon = min(1.,max(0.,(11-ring)/3))
    go = max(s.drive,noon)
    # Each new syllable steps the pair to a fresh altitude, with a small overshoot.
    if h.note or (h.on and abs(h.pitch-v["last"])>.21 and v["age"]>.27):
        v["step"] += 1
        v.update(age=0., last=h.pitch, hit=1.)
        v["key"] = (round(5*h.pitch)-2.5)*.145 + (.14 if v["step"]%2 else -.14)
    v["hit"] *= np.exp(-b/.45)
    v["swing"] += (v["key"]-v["swing"])*(1-np.exp(-b/.097))
    dark = .26+.74*min(1.,max(0.,s.togo/7))
    power = min(1.,.21+3.3*f.energy)*dark
    voice = max(v["hit"],h.level*.85)
    v["split"] += (float(flip ^ bool(count//16%2 and act==1))-v["split"])*(1-np.exp(-b/.45))
    rock = np.sin(.78*t+.31*np.sin(.5*t))
    centre = np.clip(v["swing"]+.16*rock*f.knob["sway"],-.56,.56)
    # Bass refracts the reflection into successively shorter slivers across the floor.
    # A kick drives the two ice floes out from the centre, dark water between them.
    i=v["ice"]
    u = abs(v["u"][i])
    moving = .08*np.sin(1.57*t)+.27*low
    ripple = u*(2.4+reply*.9)-moving
    cut = mark(ripple-np.rint(ripple),.067+.084*low)
    kickline = mark(u-.06-1.18*kick,.166)*max(0.,min(1.,(1-kick)*4))
    weight = np.where(v["front"][i],1.,.24*go*(abs(v["x"][i])>.78))
    rgb[i] = c["ice"]*(cut*weight*(.32+.53*low+.12*go))[:,None]
    rgb[i] += c["glint"]*(kickline*weight*(.26+.64*go))[:,None]
    # Clap scatters a comb of facets backwards along the roof.
    i=v["top"]
    u = v["u"][i]
    side = np.abs(v["x"][i])>.76
    trail = np.where(side,1-u,1-abs(u))
    shard = mark(trail-2.6*snap,.29)*(.38+.62*(v["grain"][i]>.48))
    rgb[i] += c["glint"]*(shard*(.26+.48*go)*(v["z"][i]>-.69))[:,None]
    i=v["facets"]
    crystals = (v["y"][i]>0)==bool(reply)
    rgb[i] = c["peach"]*(crystals*(.14+.55*e.crack+.18*low))[:,None]
    # Single-strand halo. Light bends in from the opposite direction the second time.
    if ring<11:
        i=v["rim"]
        d = 4-v["loop"][i] if second else v["loop"][i]
        connect = np.clip((1.4+3.5*ring-d)*9,0,1)*np.clip((d-max(0.,ring-6))*10,0,1)
        rgb[i] += c["glint"]*(connect*(.73+.24*e.thump))[:,None]
    rgb *= s.light*power
    # The models stay when the real sun travels over the top. A displaced
    # secondary image flares on the snare, running away from the main one.
    i=v["pole"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    pos = centre*np.where(x>0,1-2*v["split"],1.)
    if act==2:
        pos = pos+.17*np.sign(x)*np.sin(t*1.57)
    if noon:
        # They spring away from the bottom two corners on the return.
        launch = max(0.,1-ring/1.6)**2
        pos = pos*(1-launch) + (-.59 if second else .59)*launch
    d = y-pos
    size = (.123+.09*voice+.063*low+.09*noon)*f.knob["refraction"]
    inner = np.where(np.abs(x)<.94,1.,.29)
    main = mark(d,size)
    glint = mark(d,.041+.048*voice)
    image = mark(abs(d)-size-.15-.62*min(snap,1.),.062+.03*go)
    depth = np.where(z>0,1.,.24*go*(np.abs(x)>.95))
    show = power*s.hero_light
    rgb[i] += c["peach"]*(main*(.68+.29*voice+.23*noon)*depth*show)[:,None]
    rgb[i] += c["butter"]*(glint*(.35+.72*voice)*inner*depth*show)[:,None]
    rgb[i] += c["ice"]*(image*(.37+.54*go)*depth*show)[:,None]
    # Thin spectral fringes stay behind the departing image.
    fringe = mark(abs(d)-size-.09,.028+.05*low)
    rgb[i] += c["glint"]*(fringe*(.45+.32*low)*depth*show)[:,None]
    i=v["ice"] if second and ring<10 else v["top"]
    away = np.clip((ring-1.5)/3,0,1) if ring<10 else 0.
    absent = s.drops and s.storm>.62 and (ring>=10 or ring>4.5)
    if absent and (count//8%2==0 or ring<10):
        return
    drift = .42*rock*f.knob["sway"]+.41*centre
    if away>=1.:
        return
    if away>0.:
        # Turn the corner and contract to a pin point in the distance.
        side = -1 if second else 1
        path = np.where(abs(v["x"][i])>.78,2-v["z"][i],side*v["x"][i])
        q = path-drift*side*(1-away)-2.8*away
        rgb[i] += c["butter"]*(mark(q,.23-.12*away)*((side*v["x"][i]>0) | v["front"][i])*show)[:,None]
        return
    q = v["x"][i]-drift
    core = mark(q,.17+.13*voice+.09*noon)*v["front"][i]
    rays = mark(abs(q)-.43-.17*voice,.066)*v["front"][i]
    rgb[i] += c["butter"]*(core*(.69+.53*voice)*show)[:,None]
    rgb[i] += c["peach"]*(rays*(.62+.28*go)*show)[:,None]
