"""Buried. A luminous alarm clock ticks in the bottom left of a coal bunker.
Loads of coal tip in from alternate sides, hiding the dial until only a rim
shows. The alarm throws the heap into the air. Every high stab strikes its
bell and sends another green ring out between the lumps. At the second alarm
there are two bells and the cracks run towards each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Buried", "artist": "IMANU/HYPRESSION", "bpm": 126.0, "seconds": 253}
SWATCHES = {"coal": "#396064", "dust": "#91bda7", "radium": "#85ff09",
            "crack": "#00be52", "bell": "#e3ffb3"}
KNOBS = {"rubble": Knob(1., .55, 1.6), "bounce": Knob(1., .25, 1.65)}
PADS = {"ring": Pad("fire", "bell"), "twins": Pad("toggle", "radium")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # A broken seam across each edge. Skew it through the truss so the
    # faces of adjacent chunks don't line up like steps on a ladder.
    rock = (np.minimum(abs(x),abs(z)) + .37*y + .19*x - .31*z)
    rock = (rock*2.54 + .13*np.sin(rock*11) + .21*a.lane).astype('f')
    heap = (y+.49*abs(x+.46)+.22*(1-z)).astype('f')
    return dict(score=Score(), hero=Hero("lead",355,840), x=x, y=y, z=z, rock=rock,
                heap=heap, lane=a.lane.astype('f'), grain=a.grain, diag=cube.diagonals,
                near=np.where(z>.7, 1., np.where(z<-.7,.085,.52)).astype('f'),
                dist=[(a.gaps[:,i]*2).astype('f') for i in (1,5)],
                post=cube.posts, roof=cube.rails & (y>0), floor=cube.rails & (y<0),
                t=0., rings=[], last=9., pitch=.4, bell=0, kick=9., clap=9.,
                slide=0., load=0., drop=0, start=0, strike=0., flip=1)


def paint(rgb, ink, power):
    i = np.flatnonzero(power>.014)
    w = power[i].astype('f')
    for j in range(3):
        rgb[i,j] += ink[j]*w


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(rings=[], last=9., kick=9., clap=9., load=0., slide=0., start=0,
                 drop=0, strike=0., bell=0, hero=Hero("lead",355,840))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["flip"] *= -1
    if s.drop:
        v.update(start=e.beats, load=0., drop=s.drops, rings=[])
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    count = e.beats-v["start"]
    act = s.scene%3
    reverse = count//8%2
    twin = f.pad["twins"].active or v["drop"]>=2
    boom = np.clip((12-s.since)/4,0,1)
    alarm = max(boom, s.storm if s.drops and s.calm<5 else 0.)
    drive = max(s.drive,boom)
    if e.beat and alarm<.55:
        v["load"] = min(1.,v["load"]+.019)
    load = max(v["load"],e.lift)
    v["last"] += b
    v["strike"] *= np.exp(-b/.37)
    if (h.note or (h.on and v["last"]>.29 and abs(h.pitch-v["pitch"])>.19)
            or f.pad["ring"].pressed or s.drop):
        v.update(bell=1-v["bell"] if twin else 0, last=0., pitch=h.pitch, strike=1.)
        force = 1. if f.pad["ring"].pressed else max(.23,alarm)
        v["rings"] = v["rings"][-1:]+[[0.,v["bell"],.82+.54*h.pitch,force]]
        if twin and s.drop:
            v["rings"].append([0.,1-v["bell"],1.12,1.])
    x,y,z,near = v["x"],v["y"],v["z"],v["near"]
    # Each load accelerates down the posts. A snare tips the chute and
    # the bottom of the old heap springs clear of the floor on a kick.
    fall = (v["t"]*.47 + .23*(x>0)+.31*(z<0)+.04*v["lane"])%1
    lip = 1.06-2.22*fall**2
    chute = (x>0)==bool(reverse)
    kick = min(1.,v["kick"]*1.33)
    jump = 4*kick*(1-kick)*f.knob["bounce"]*drive
    shock = (.56*jump+.28*v["strike"]*alarm)
    level = -.79+1.14*load+.37*e.rumble+alarm*(.48+.22*np.sin(v["t"]*1.57))
    pile = v["heap"]-shock*(1-.28*x*v["flip"]) < level
    falling = v["post"] & (abs(y-lip)<.19+.11*drive) & (~pile) & (chute | (drive>.5))
    v["slide"] += b*(.08+.4*e.rumble)*(-1 if count//16%2 else 1)
    seam = v["rock"] - .71*shock - v["slide"]*(.25+.75*alarm)
    if act==1:
        seam = seam + .48*x*v["strike"]
    elif act==2:
        seam = seam + .36*abs(x)*np.sin(2.3*v["t"])
    gap = abs(seam-np.rint(seam))
    width = (.055+.059*e.rumble+.024*alarm)*f.knob["rubble"]
    # The black chunks are seen only by their edges.
    paint(rgb,c["coal"],falling*near*.94)
    paint(rgb,c["dust"],falling*near*(abs(y-lip+.12)<.06)*(.44+.4*e.air))
    paint(rgb,c["coal"],pile*(z>-.45)*(gap>width)*(gap<width+.093)*near*.81)
    paint(rgb,c["crack"],pile*(z>-.45)*(gap<width)*near*(.46+.43*e.rumble+.18*alarm))
    # The kick opens a fault along the floor, then knocks it up the legs.
    foot = abs(x+(.5 if not reverse else -.5))
    if twin or act==1:
        foot = abs(abs(x)-.48)
    fault = (v["floor"] & (abs(foot-1.5*kick)<.265)) | (v["post"] & (abs(y+1-1.7*kick)<.215))
    paint(rgb,c["radium"],fault*(v["kick"]<.75)*near*(.20+.57*drive)*(1-.57*kick))
    # The top trapdoor hinges open. Hat grains cling to its broken edge.
    door = v["roof"] & (z>.3)
    hinge = abs(x*v["flip"]+.67-1.56*min(1.,v["clap"]*1.6))
    paint(rgb,c["dust"],door*(hinge<.30)*near*(.36+.44*drive)*max(0.,1-v["clap"]))
    paint(rgb,c["coal"],door*(gap<.104)*near*(.53+.41*drive))
    paint(rgb,c["bell"],door*(v["grain"]>.88)*min(1.,2*e.air)*(.4+.36*e.crack))
    if boom:
        vent = (v["post"] | v["roof"]) & (gap<.176) & (z>0)
        paint(rgb,c["radium"],vent*boom*.83)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # The luminous bezel. The hour mark alternates between the two arms
    # of the corner. Its ticking remains visible under the last load.
    for i in range(2 if twin else 1):
        d = v["dist"][i]
        live = v["strike"]*(i==v["bell"])
        rim = .46-.21*load+.11*h.level+.18*live
        ring = (abs(d-rim)<.102+.037*alarm) & (z>.34)
        tick = (d<rim+.094) & (v["post"] if (e.beats+i)%2 else v["floor"])
        paint(rgb,c["radium"],ring*(.86-.38*load+.36*live)*s.hero_light)
        paint(rgb,c["bell"],tick*(.25+.51*live+.23*e.thump)*s.hero_light)
        dial = (d<.285) & f.cube.corners
        rgb[dial] *= .1
        paint(rgb,c["radium"],dial*(~v["diag"])*(.91-.51*load+.36*live)*s.hero_light)
        paint(rgb,c["bell"],dial*v["diag"]*live*s.hero_light)
    for r in v["rings"]:
        r[0] += b
        age, i, speed, force = r
        delta = v["dist"][i]-.39-speed*age
        wave = np.clip((.142+.052*force-abs(delta))*16,0,1)*near*max(0.,1-age/2.65)
        wave *= s.hero_light*force
        paint(rgb,c["radium"],wave)
        paint(rgb,c["bell"],wave*(abs(delta)<.078)*.81)
    v["rings"] = [r for r in v["rings"] if r[0]<2.65]
    rgb *= min(1.,.17+3*f.energy)
