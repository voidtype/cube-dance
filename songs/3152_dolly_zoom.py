"""Front to Back. The salmon viewfinder stays put as a petrol-blue wall hurtles
towards it. The bass stretches the corners, kick pulls focus and the snare
slams the shutter. Each call relocates a cream silhouette with a long shadow.
At the drop the two frames pass through each other and the figure turns.
In the quiet it walks the empty aperture. Next time the room folds diagonally."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Front to Back", "artist": "Sigma", "bpm": 175.0, "seconds": 268}
SWATCHES = {"near": "#ff493d", "far": "#009dc3", "figure": "#ffedbb", "glass": "#65edff"}
KNOBS = {"zoom": Knob(1, .45, 1.6), "aperture": Knob(1, .6, 1.45)}
PADS = {"invert": Pad("toggle", "far"), "shutter": Pad("fire", "figure")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).astype(np.float32).T
    rails = cube.rails & (abs(x) > abs(z))
    panes = []
    for side in (1,-1):
        i = np.flatnonzero((z*side > 0) & ~rails)
        u = np.where(cube.posts[i], y[i], x[i])
        edge = np.where(abs(x[i]) > abs(y[i]), np.where(x[i]>0,1,3), np.where(y[i]>0,0,2))
        panes.append((i, u, edge, (x[i]*y[i]>0), cube.corners[i], cube.diagonals[i]))
    i = np.flatnonzero(rails)
    return dict(score=Score(), hero=Hero("lead",330,1070), panes=panes,
                rails=(i,z[i],y[i]>0,x[i]*y[i]>0), time=0., k=9., snap=9.,
                start=0, note=9., place=2, pitch=.5, steps=0, low=0., take=0)


def paint(rgb, idx, colour, alpha):
    j = np.flatnonzero(alpha>.008)
    rgb[idx[j]] += colour * alpha[j,None]


def render(f,rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(k=9.,snap=9.,start=0,note=9.,time=0.,steps=0,take=0,hero=Hero("lead",330,1070))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(start=e.beats,take=s.drops)
        if f.track and getattr(f.track,"phrases",None):
            v["take"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2) or s.drops
    n = e.beats-v["start"]
    flip,split,scene = n//8%2,n//16%2,(n//32+v["take"])%4
    wide = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,wide)
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["snap"] = 0. if e.snap or f.pad["shutter"].pressed else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low,k,a = min(1.,v["low"]),v["k"],v["snap"]
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and v["note"]>.33) or s.drop:
        v["steps"] += 1
        v.update(pitch=h.pitch, note=0., place=((2,1,0,3) if not flip else (3,0,1,2))[v["steps"]%4])
    # The back passes the camera. With the decks reversed the shutter and
    # the focus pull still travel in opposite directions.
    second = v["take"]>=2
    switched = bool(v["take"]%2) ^ f.pad["invert"].active
    front,back = (c["far"],c["near"]) if switched else (c["near"],c["far"])
    t = v["time"]
    breath = .5+.5*np.sin(t*(.38 if go<.5 else .76))
    impact = max(0.,1-k/.78)
    crack = max(0.,1-a/.85)
    squeeze = .23+.77*min(1.,max(0.,s.togo/8))
    # Corner brackets on the two walls. In the long breakdown the corners
    # detach, leaving just two L's and a small reflection in the far glass.
    for side,(i,u,edge,diag,joint,cross) in enumerate(v["panes"]):
        tone = back if side else front
        d = abs(u)
        pair = diag == bool(flip ^ side)
        horizontal = (edge%2==0)
        reach = (.255+.078*breath + go*(.20*low+.21*impact) + .04*wide)
        if side:
            reach *= .65+.13*low
        if wide or scene in (1,3):
            advance = pair ^ bool(int(s.since*2)%2) if wide else pair
            reach = reach*np.where(advance,1.2,.28)
        if scene==2:
            d = np.where(horizontal,1-d,d)
        # Corner lacing is the camera's four alignment marks.
        arm = np.clip((d-1+reach*f.knob["aperture"])*32,0,1)
        bracket = np.where(joint, (cross if side else ~cross) | ((wide>.4)&pair&bool(side==0)), arm)
        frame = bracket*(.27+.40*go+.28*wide+.16*impact)
        frame *= np.where(pair | (go>.42) | (wide>.2),1.,.13)
        if side:
            frame *= np.where(pair,.52+.24*go,.12)
        paint(rgb,i,tone,frame)
        # Snare exposes two blades sweeping in from the ends of the gate.
        gate = horizontal if not split else ~horizontal
        cut = (abs(abs(u)-max(0.,.85-1.65*a))<.20+.036*wide) & gate & ~joint
        paint(rgb,i,front if side else back,cut*crack*(.55+.65*go)*(.54 if side else 1.))
        if wide and not side:
            # Receding vanishing point, then the wall reappears inside out.
            off = .22*np.where(diag,1.,-1.) if second else 0.
            seam = np.abs(abs(u)-(.44+.34*np.cos(s.since*np.pi/2+side*np.pi)+off))
            paint(rgb,i,tone,(seam<.14)*wide*(~joint)*.94)
    # Tracks between the two walls. Kick drives a block from deep to near,
    # with a narrow leading edge. Snare kicks a second one straight back.
    i,z,up,diag = v["rails"]
    rush = f.knob["zoom"]*(1.95 if scene==2 else 1.44)
    depth = z if not split else np.where(up,z,-z)
    focus = -1.04 + rush*k + (diag*.36 if second else 0.)
    gap = focus-depth
    trail = np.clip((.42+.23*low-gap)*4,0,1)*np.clip(9*gap+1,0,1)
    paint(rgb,i,back,trail*(.14+.76*go))
    paint(rgb,i,c["glass"],(abs(gap)<.092)*go*.87)
    paint(rgb,i,front,(abs(depth-1+2.25*a)<.21)*(.26+.68*go))
    if wide:
        slide = np.where(diag,1.,-1.) if second else 1.
        q = slide*z-np.sin(s.since*np.pi/2)
        paint(rgb,i,front,(abs(q)<.25)*wide)
        paint(rgb,i,back,(abs(q-2*slide*z)<.25)*wide)
    rgb *= squeeze*s.light*(1-.21*h.shine)
    # A head, a gap and a long coat, always the same size. On each new
    # note it steps into a different edge, casting a shadow across the gate.
    i,u,edge,diag,joint,cross = v["panes"][0]
    direction = -1 if switched ^ bool(flip) else 1
    centre = (.32*(v["pitch"]-.5) + .14*np.sin(t*(.59+go)))
    p = direction*(u-centre)
    figure = (edge==v["place"]) & ~joint & (abs(p)<.44)
    rgb[i[figure]] *= .07
    call = max(h.level,np.exp(-v["note"]/.51))
    shape = (abs(p-.21)<.074) | ((p<.06)&(p>-.28))
    paint(rgb,i,c["figure"],shape*figure*(.51+.69*call)*s.hero_light)
    rgb *= min(1.,.24+3*f.energy)
