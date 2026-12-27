"""The Bomb! Each horn hit drops a gold 45 onto one of two front spindles.
The stack bounces on the kick. The handclap flicks the changer across the
top, and the bass spins the label on the platter. In the break the last
disc hangs in the air. On the drop the records erupt and unwind in long
grooves around the audience's window. The second time they split in stereo.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Bomb! (These Sounds Fall Into My Mind)", "artist": "The Bucketheads", "bpm": 125.89, "seconds": 891}
SWATCHES = {"brass": "#ff9406", "label": "#ff1752", "rim": "#fff7ad", "groove": "#c3004c"}
KNOBS = {"gravity": Knob(1, .4, 2), "rpm": Knob(1, .35, 2.4)}
PADS = {"drop 45": Pad("fire", "rim"), "eject": Pad("fire", "label")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    j = np.flatnonzero(cube.corners)
    # One turn, measured in edges, on the front and back faces
    u = np.where(cube.posts, np.where(x > 0, 1.5-y*.5, 3.5+y*.5),
                 np.where(y > 0, .5+.5*x, 2.5-.5*x))
    face = np.flatnonzero((np.abs(z) > .76) & (cube.posts | (np.abs(x) < .79) | cube.corners))
    return dict(score=Score(), hero=Hero("lead", 560, 1190), p=p, r=r, j=j,
                front=(z[p]>0), side=(x[p]>0).astype(int), y=(.5+.5*y[p]),
                top=y[r]>0, d=np.where(np.abs(x[r])<np.abs(z[r]), x[r], z[r]),
                depth=np.where(z[r]>.76, 1., np.where(z[r]>-.18, .51, .09)).astype(np.float32),
                face=face, u=u[face], near=z[face]>0, press=0,
                foot=y[j]<0, lace=cube.diagonals[j], corner=z[j]>0, bank=x[j]>0,
                stack=np.zeros(2, int), discs=[], kick=8., clap=8., spin=0.,
                note=9., pitch=.5, serial=0, out=99., start=0, flip=1, clock=0.)


def ink(rgb, i, colour, amount):
    k = np.flatnonzero(amount > .012)
    rgb[i[k]] += colour * amount[k,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(press=0, hero=Hero("lead", 560, 1190), discs=[], kick=8., clap=8.,
                 note=9., out=99., start=0, serial=0, clock=0., spin=0.)
        v["stack"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["flip"] *= -1
    if s.drop:
        v["press"] = s.drops
        if f.track and f.track.phrase:
            v["press"] = sum(q.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                             for i,q in enumerate(f.track.phrases) if q.time <= (f.track.elapsed or 0))
    if s.drop or f.pad["eject"].pressed:
        v.update(out=0., start=e.beats, spin=0.)
        v["stack"][:] = 0
        v["discs"].clear()
    age = v["out"]
    v["out"] += b
    eject = min(1., max(0., (11-age)/3))
    n = e.beats-v["start"]
    act, cross, pair = (n//32+v["press"])%5, n//8%2, n//16%2
    go = max(s.drive, eject)
    low = min(1., e.rumble)
    spin = (.12 + .21*go + .19*low)*f.knob["rpm"]
    v["spin"] += b*spin*(-1 if pair else 1)
    t, turn = v["clock"], v["spin"]
    # Record changer. On some phrases one side collects two at a time.
    v["note"] += b
    manual = f.pad["drop 45"].pressed
    if h.note or (h.on and v["note"]>.24 and abs(h.pitch-v["pitch"])>.16) or manual or s.drop:
        v.update(note=0., pitch=h.pitch, serial=v["serial"]+1)
        side = (v["serial"]//(2 if act==2 else 1)+cross)%2
        both = s.drop or manual or (act==4 and pair) or eject>.5
        for a in ([0,1] if both else [side]):
            if v["stack"][a] >= 5:
                v["stack"][a] = 0
            v["discs"].append([a, 0., .83+.44*h.pitch])
    kick, clap = v["kick"], v["clap"]
    hop = max(0., 1.-kick*1.6)
    bounce = .16*go*hop*np.sin(min(1.,kick*2.5)*np.pi)
    # Lower and upper rails. Opposed wedges on the label, the changer arm
    # reversing on every snap, and the little dots on a turntable rim.
    r, d, top = v["r"], v["d"], v["top"]
    gain = v["depth"]*(.31+.69*go+.31*eject)
    platter = np.abs(d-.22*np.sin(3.14*turn))
    edge = np.abs(platter-(.17+.53*low))
    ink(rgb,r,c["label"], (~top)*(edge<.12+.07*go)*gain*(.63+.36*low))
    ink(rgb,r,c["brass"], (~top)*(np.abs(np.abs(d)-.84*hop)<.14)*gain*(.3+.7*hop))
    arm = d*v["flip"] if not pair else 2*np.abs(d)-1
    blade = arm+.76-1.6*min(1.,clap*1.5)
    ink(rgb,r,c["rim"], top*(np.abs(blade)<.30)*max(0.,1-clap)*gain)
    dots = (d*(4 if cross else 3)+turn)%1 < .25
    hat = min(1., 2.2*e.air)*max(0.,1-4*abs(f.audio.beat-.5))
    ink(rgb,r,c["brass"], top*dots*gain*(.35+.65*hat))
    # Alternating laced corner bearings. At high pressure they turn gold.
    j = v["j"]
    bearing = (v["foot"] | (v["bank"] == (v["serial"]%2))) & v["corner"]
    active = v["lace"] == ((n//2+act)%2)
    ink(rgb,j,c["label"], bearing*active*(.39+.58*low)*(.32+.68*go))
    # Stacks, with the back pair playing the reflected rhythm in the chorus.
    p, y, a, front = v["p"], v["y"], v["side"], v["front"]
    q = np.where((~front & bool(pair)) | ((a==cross) & (act==3)), 1-y, y)
    step = (q-.085-bounce)/.119
    height = v["stack"][a]
    cut = (step>0) & (step < height) & (step%1<.61)
    gain = np.where(front, 1., .37+.12*eject)*(.42+.58*go)
    ink(rgb,p,c["brass"], cut*gain*(.55+.4*hop))
    ink(rgb,p,c["label"], cut*gain*(step%1<.26)*.88)
    # With the beat down there is one record slowly tipping on its axis.
    tilt = .48+.24*np.sin(.41*t)+(.5-a)*.2*np.cos(t*.24)
    ink(rgb,p,c["brass"], (np.abs(y-tilt)<.065)*front*(1-go)*.74)
    # The groove leaves the platter and curls around the front. On the
    # second explosion the left and right halves peel away in opposition.
    i, u = v["face"], v["u"]
    stereo = v["press"]>=2 or act==3
    arc = np.minimum(np.abs(u-2.5),4-np.abs(u-2.5)) if stereo else u
    sectors = 4 if stereo and eject else (2, 3, 1, 2, 4)[act]
    loop = (arc*sectors/4-turn+.5*(~v["near"]))%1
    strength = max(eject, s.storm*.83, go*(.70 if act in (0,2,4) else .38))
    wet = np.where(v["near"], 1., .30+.30*eject)*strength
    ink(rgb,i,c["label"] if eject else c["groove"], (loop<.14+.14*eject+.06*low)*wet)
    ink(rgb,i,c["rim"], (loop<.032+.045*eject)*wet)
    if age < 4:
        launch = np.abs(y-(.1+.8*(1-(1-min(age/2,1))**2)))
        ink(rgb,p,c["brass"], (launch<.20)*min(1., (4-age)/2))
    dim = .19+.81*min(1.,max(0.,s.togo/8))
    rgb *= s.light*dim*(1-.19*h.shine)
    # Horn notes stay distinct even when a previous 45 is still falling.
    for disc in v["discs"][-8:]:
        bank, phase, speed = disc
        disc[1] += b*speed*f.knob["gravity"]*(.54+.58*go)
        stop = .145+.119*v["stack"][bank]
        centre = .80-(.80-stop)*min(1.,phase)**2
        gap = np.abs(q-centre)
        shown = (a==bank)*front*(gap<.088)*s.hero_light*(.54+.46*dim)
        ink(rgb,p,c["brass"], shown)
        ink(rgb,p,c["rim"], shown*(gap<.040))
        if disc[1]>=1:
            v["stack"][bank] = min(5,v["stack"][bank]+1)
    v["discs"] = [d for d in v["discs"][-8:] if d[1]<1]
    rgb *= min(1.,f.energy*4)
