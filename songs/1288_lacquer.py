"""A record cutting lathe seen edge-on. A ruby travels diagonally across the
front beam, engraving the wobble as a violet groove. A shaving coils up
the right spindle. The break exposes the needle and fine cuts. First drop
cuts through to silver, the second cuts a matching groove from underneath.
On the return the two heads work towards each other and exchange places."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "High Groove - Original Mix", "artist": "Chords", "bpm": 174.0, "seconds": 353}
SWATCHES = {"ruby": "#ff0031", "vinyl": "#6a16dc", "foil": "#ddd9ff",
            "edge": "#ff74ad", "cut": "#a20ad8"}


def setup(cube):
    a = Place(cube)
    x, y, z = a.x, a.y, a.z
    # The space between front and back chords of a beam is the depth of
    # the cut. Stagger the contact point across them for an oblique nib.
    top = cube.rails & (y > 0)
    cross = np.abs(x) < np.abs(z)
    inset = np.where(cross, np.abs(z), np.abs(x)) < .88
    u = np.where(cross, x, z) + .14*(inset.astype(np.float32)-.5)
    reach = np.where(z>0, 1., .53).astype(np.float32)
    return dict(score=Score(), bass=Hero("bass", 60, 250), a=a, reach=reach, u=u,
                front=top & cross & (z>0), lid=top, base=cube.rails & ~top,
                thread=(a.up*3.4 + .25*(x>0) + .5*inset + .22*(np.abs(x)>.88)).astype(np.float32),
                left=x<0, near=z>0, rim=4*a.around, inside=inset,
                impact=np.minimum(a.gaps[:,1], a.gaps[:,5])*2,
                split=np.minimum(a.gaps[:,3], a.gaps[:,7])*2,
                spin=0., rev=0., screw=0., kick=8., snap=8., bite=8., pitch=.4,
                wobble=.3, feed=0., takes=0)


def ink(rgb, c, power):
    for j in range(3):
        rgb[:, j] += c[j]*power


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(bass=Hero("bass", 60, 250), spin=0., rev=0., screw=0.,
                 kick=8., snap=8., bite=8., feed=0., takes=0)
    a, h = w["a"], w["bass"]
    s = w["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        w.update(rev=0., feed=0., takes=w["takes"]+1)
    for k, hit in (("kick", e.kick), ("snap", e.snap), ("bite", h.note)):
        w[k] = 0. if hit else w[k] + db
    if h.note:
        w["pitch"] = h.pitch
    w["wobble"] += (h.level-w["wobble"])*(1-np.exp(-db*9))
    b = w["wobble"]
    slam = np.clip((12-s.since)*.25, 0., 1.)
    drive = max(s.drive, float(slam))
    kind = f.track.phrase.kind if f.track and f.track.phrase else ""
    if kind in ("down", "outro"):
        drive *= .22
    elif not w["takes"]:
        drive *= .73
    live = min(1., 3*f.energy)
    w["rev"] += db
    block = int(w["rev"]//8)
    mode = (block//4 + w["takes"])%4
    pair = w["takes"]%2 == 0 and w["takes"] > 0
    reverse = -1 if block//2%2 else 1
    w["spin"] += db*(.07+.21*drive+.12*b)*reverse
    w["screw"] += db*(.24+.56*drive+.28*e.air)
    w["feed"] += db*(.38+.62*drive+.28*b)/16
    spin = w["spin"]
    travel = 1-2*abs(w["feed"]%2-1)
    pos = .59*travel*(-1 if w["takes"]>=3 else 1)
    bite = np.exp(-4*w["bite"])
    nick = pos + (.08+.12*b)*(w["pitch"]-.45) + .053*bite*reverse
    gap = w["u"] - nick
    other = w["u"] + nick
    # Oblique groove walls with a black space between. Each new bass
    # attack widens the cut, with a sharper specular rim on the outside.
    spread = .17+.26*b+.12*bite
    v = np.abs(gap if mode != 3 else other)
    if pair:
        v = np.minimum(np.abs(gap), np.abs(other))
    groove = np.abs(v-spread)
    metal = max(slam, min(1., s.storm*1.6)*drive)
    rails = w["lid"] & (w["front"] | ((drive>.76) & (w["near"] | (mode==1))))
    ink(rgb, c["vinyl"], rails*(groove < .068+.11*drive)*(.54+.36*b)*w["reach"])
    ink(rgb, c["foil"], rails*(groove < .023+.053*metal)*(.21+.68*metal+.16*bite)*w["reach"])
    # The shaving is continuous but winds onto successive chords. It
    # reverses handedness on alternate posts in the wider cuts.
    helix = w["thread"] - w["screw"]
    if mode in (1, 3):
        helix = np.where(w["left"], w["thread"]+w["screw"], helix)
    curl = np.abs(helix-np.rint(helix))
    posts = a.post & ((w["near"] & (~w["left"] | (drive>.35))) | ((drive>.82) & (w["left"] == (block%2==1))))
    ribbon = posts & (curl < .102+.06*drive+.02*b)
    ink(rgb, c["cut"], ribbon*w["reach"]*(.4+.37*drive))
    ink(rgb, c["foil"], (posts & (curl < .028+.032*metal))*w["reach"]*(.55+.37*e.air))
    # Stroboscope marks on the platter, a different spacing every 32
    # beats. A low hit throws the platter against the two front bearings.
    tooth = (w["rim"]-spin)*(3, 5, 2, 4)[mode]
    tooth = np.abs(tooth-np.rint(tooth))
    turn = w["base"] & (w["near"] | (drive>.85)) & (tooth < .095+.068*b+.038*e.thump)
    ink(rgb, c["ruby"], turn*(.26+.62*drive)*w["reach"])
    if drive > .25:
        if w["kick"] < 1.12:
            k = w["kick"]
            blow = np.abs(w["impact"]-.12-1.52*k)
            ink(rgb, c["ruby"], (blow < .21)*drive*(1-.6*k))
            ink(rgb, c["edge"], (blow < .115)*drive*(1-.8*k))
        if w["snap"] < .94:
            k = w["snap"]
            # Shear a chip off at the bevel, changing jaws every eight.
            bevel = w["split"] if block%2 == 0 else w["impact"]
            chip = np.abs(bevel-.14-2*k)
            ink(rgb, c["foil"], (chip < .16)*drive*(1-k)*(.5+.5*~w["inside"]))
        # Buffed facets move apart on the bass. One turn in four
        # presses them back into a solid black centre.
        lip = np.abs(a.y) if mode != 2 else np.abs(a.y-.19*w["left"])
        land = np.abs(lip-(.12+.47*b))
        ink(rgb, c["vinyl"], (a.post & w["near"] & (land < .11+.045*b))*drive*w["reach"]*.83)
        ink(rgb, c["foil"], (a.post & w["near"] & (land < .045))*metal*(.39+.58*b))
    if slam > 0:
        chrome = a.corner & w["near"] & ((a.y>0) if not pair else (a.x*a.y<0))
        ink(rgb, c["foil"], chrome*slam*(.52+.33*b)*(.12+.88*f.cube.diagonals))
    if drive < .46:
        # The lacquer catches a stretched reflection of the ruby and
        # folds it around the left bearing as the needle approaches.
        reflection = np.abs(a.y+nick*.93)
        mirror = a.post & w["left"] & w["near"]
        ink(rgb, c["vinyl"], (mirror & (reflection < .27+.13*b))*.64)
        ink(rgb, c["edge"], (mirror & (reflection < .042+.085*bite))*.66)
    rgb *= s.light*live*(.21+.79*np.clip(s.togo/8,0,1))*(.81+.17*slam)
    # Carve out space for the ruby. In the answering passage a second
    # stylus working from below scores the other side of the disc.
    mask = w["front"]
    d = np.abs(gap)
    if pair and drive > .3:
        second = w["base"] & w["near"] & (np.abs(a.x)<np.abs(a.z))
        mask = mask | second
        d = np.where(second, np.abs(other), d)
    width = .092+.09*b+.06*bite
    rgb[mask & (d < width+.095)] = 0
    ink(rgb, c["ruby"], (mask & (d<width))*live*s.hero_light*1.24)
    ink(rgb, c["edge"], (mask & (d<.035+.03*bite))*live*s.hero_light*(.5+.5*bite))
