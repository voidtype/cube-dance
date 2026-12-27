"""Sector 9. A silver disk spins edge-on between the uprights. Its directory
fills around the front one blue sector at a time, until the head snags on
the ninth and starts sawing a rust scar. The first crash flips the disk
upright and cuts a bright groove. At the second the two skins spin apart,
shedding curls of orange swarf in opposite directions."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Sector 9 - Original Mix", "artist": "Audio", "bpm": 176.0, "seconds": 353}
SWATCHES = {"mirror": "#8194b0", "ice": "#009dff", "cut": "#e3fcff",
            "rust": "#b53305", "edge": "#ff7206"}
KNOBS = {"RPM": Knob(1., .35, 2.), "Tilt": Knob(1., 0., 1.75)}
PADS = {"Retry": Pad("hold", "rust"), "Crash": Pad("fire", "cut")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Square perimeter in nine equal lengths, including the corner joins.
    scale = np.maximum(abs(x),abs(y))
    u,v = x/scale,y/scale
    pos = np.where(y>=abs(x),1+u,np.where(x>=abs(y),3-v,np.where(-y>=abs(x),5-u,7+v)))
    face = np.flatnonzero(z>.755)
    posts = np.flatnonzero(cube.posts)
    rim = np.flatnonzero((abs(x)>.75) & (abs(y)>.75))
    return dict(score=Score(), hero=Hero("lead",315,582), face=face, dial=pos[face]*1.125,
                outside=np.maximum(abs(x),abs(y))[face]>.9, diag=cube.diagonals[face],
                posts=posts, x=x[posts], y=y[posts], z=z[posts], rim=rim, depth=z[rim],
                hand=np.sign(x[rim]*y[rim]), upper=y[rim]>0, back=np.flatnonzero(z<-.755),
                rear=pos[z<-.755]*1.125, spin=0., clock=0., tone=.5, reads=0,
                kick=9., snare=9., seek=9., crash=99., origin=0, low=0., side=0, disc=0)


def mark(rgb,i,c,a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += c*a[j,None]


def dist(x):
    return abs((x+4.5)%9-4.5)


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("lead",315,582), clock=0., spin=0., reads=0, origin=0,
                 low=0., kick=9., snare=9., seek=9., crash=99., disc=0)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        w.update(origin=e.beats,spin=0.,reads=8,seek=0.,disc=s.drops)
        if f.track and f.track.phrase:
            w["disc"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span) or s.drops
    w["crash"] = 0. if s.drop or f.pad["Crash"].pressed else w["crash"]+b
    age = w["crash"]
    impact = np.clip((12-age)/4,0,1)
    n = e.beats-w["origin"]
    act = (s.scene+2*(w["disc"]>=2))%5
    flip = n//8%2
    twin = w["disc"]>=2 or act==3
    go = max(s.drive,impact)
    cut = max(impact,s.storm if w["disc"] else 0.)
    w["clock"] += b
    t = w["clock"]
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+b
    w["snare"] = 0. if e.snap else w["snare"]+b
    if e.snap:
        w["side"] ^= 1
    k,slap = w["kick"],w["snare"]
    w["low"] += (e.rumble-w["low"])*(1-np.exp(-b/.115))
    bass = w["low"]
    w["seek"] += b
    # During a sparse intro the first kick in a gap also advances the head.
    if h.note or (h.on and abs(w["tone"]-h.pitch)>.19 and w["seek"]>.27) or (e.kick and w["seek"]>1.1):
        w.update(seek=0.,tone=h.pitch,reads=(w["reads"]+1)%11)
    sector = min(8,w["reads"])
    jam = sector==8 or s.togo<6 or f.pad["Retry"].held
    if jam:
        sector = 8
    way = (-1 if (n//16%2) ^ f.reverse else 1)
    speed = (.16+go*(.73,.98,1.23,.58,.86)[act])*f.knob["RPM"]
    w["spin"] += way*b*speed*(.05 if jam and not impact else 1.)
    spin = w["spin"]
    seek = w["seek"]
    click = max(np.exp(-seek/.43),h.level)
    # The kick clamps the disk to the spindle. Bass bends its plane.
    i,x,y,z = w["posts"],w["x"],w["y"],w["z"]
    theta = spin*.698
    tilt = (.08+.24*bass+.11*cut)*f.knob["Tilt"]
    height = tilt*(x*np.sin(theta)+z*np.cos(theta))+.17*np.sin(.53*t)
    if act==2:
        height *= np.sign(z)
    off = y-height
    lateral = np.where(z>0,1.,.56)
    width = .105+.12*bass
    mark(rgb,i,c["mirror"],(abs(off)<width)*lateral*(.38+.36*go))
    mark(rgb,i,c["ice"],(abs(off+width)<.046)*lateral*(.5+.47*bass))
    jaw = abs(abs(off)-max(.04,.91-1.62*k))
    mark(rgb,i,c["ice"],(jaw<.095)*lateral*go*max(0.,1-k))
    mark(rgb,i,c["cut"],(jaw<.036)*lateral*go*max(0.,1-1.2*k))
    # Sharp hits eject curled shavings along the depth rails. Their hollow
    # centres stay dark. Alternate diagonals take the snare, hats nick the rest.
    i,z = w["rim"],w["depth"]
    through = (1.-z)*.5
    select = (w["hand"]>0)==bool(w["side"])
    coil = through*(3+flip)+w["hand"]*spin*.45
    lip = abs(coil-np.rint(coil))
    flying = abs(through-.76*slap)
    mark(rgb,i,c["edge"],(flying<.136)*select*go*max(0.,1.25-slap))
    mark(rgb,i,c["ice"],(lip<.065)*(~select)*e.air*go)
    mark(rgb,i,c["rust"],(lip<.16)*(through>.14)*cut*(.46+.44*bass))
    if impact or cut>.5 and act in (1,4):
        j = w["back"]
        arc = dist(w["rear"]+(spin if twin else -spin)-1.2)
        mark(rgb,j,c["edge"],((arc<1.12) & (arc>.33))*cut*.64)
    rgb *= s.light*(1-.34*click)

    # The index of the disk is always legible from out front.
    i,d,outer = w["face"],w["dial"],w["outside"]
    q = (d-spin)%9
    cell = q.astype(int)
    inside = abs(q-cell-.5)
    lit = (cell<sector) & (inside<.34)
    bad = (cell==8) & (inside<.18+.25*jam)
    gain = (.47+.38*go)*(1-.66*max(0.,1-s.togo/9))
    mark(rgb,i,c["ice"],lit*(outer | (cut>.6))*gain)
    mark(rgb,i,c["mirror"],(inside>.44)*~outer*gain)
    mark(rgb,i,c["rust"],bad*(.54+.4*jam))
    if jam:
        stain = dist(q-8.5)
        mark(rgb,i,c["edge"],(stain<.42+.72*min(1.,seek))*(~outer)*(.53+.42*e.crack))
    if cut>.1:
        # Crash one ploughs a single groove, crash two cuts from both ends.
        track = d - 2.25 - way*age*2.25
        behind = (-way*track)%9
        if twin:
            behind = np.minimum(behind,(way*(d-6.75)+age*2.25)%9)
        groove = (behind<1.88+.64*bass) & (outer | (behind<.54))
        mark(rgb,i,c["cut"],groove*cut*(.58+.42*impact))
        mark(rgb,i,c["edge"],(behind<3.46)*(~outer)*(behind>.64)*cut*.87)
        mark(rgb,i,c["edge"],w["diag"]*(w["dial"]//2.25==n%4)*cut)
    # The front edge peels down in two curls from the corner where
    # the snare has chipped the platter. Leave a black slit behind each.
    if slap<1.18 and go>.22:
        chip = (d if w["side"] else 9.-d)-2.25
        peel = abs(chip)-1.43*slap
        a = max(0.,min(1.,(1.18-slap)*3))*go
        rgb[i[abs(peel)<.39]] *= 1-.96*a
        mark(rgb,i,c["edge"],(abs(abs(peel)-.26)<.096)*a)
    rgb *= .28+.72*min(1.,max(0.,s.togo/8))
    # The needle jumps to a new address on each pitched attack and
    # springs back twice in the damaged wedge.
    head = sector+.21+.55*w["tone"]
    if jam:
        head = 8.16+.65*((seek*2.15)%1)
    gap = dist(q-head)
    arm = (gap<.16+.47*click) & (~outer | (gap<.16))
    rgb[i[gap<.31+.48*click]] *= .12
    rgb[i[arm]] = c["cut"]*(.68+.53*click)
    rgb *= s.hero_light*min(1.,.28+3*f.energy)
