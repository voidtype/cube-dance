"""A grey dialog with a cobalt title bar and an X in the corner. Dragging it
leaves copies stuck on the screen. Each click of the lead tries another X,
the kick restarts a progress bar, and the bass opens three copies at once.
At the crash the screen tears into misaligned strips, drops to a blinking
prompt and reboots with the windows maximised and the mouse inverted."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "System Error", "artist": "Hedj, Neon Light", "bpm": 174.0, "seconds": 383}
SWATCHES = {"title":"#113cff", "grey":"#959eb5", "cursor":"#f1ffff", "fault":"#428eff"}
KNOBS = {"copies":Knob(1,.4,1.6), "tear":Knob(1,.25,1.75)}
PADS = {"crash":Pad("fire","fault"), "maximise":Pad("hold","title")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Each front X has three arms. Split the front and side runs by their
    # actual truss chords so a stuck window can sit behind a moving one.
    arms = []
    for a in (7,3,1,5):
        group = []
        for axis,bit in enumerate((4,2,1)):
            ix,u = cube.route(a,a^bit)
            keep = ~cube.corners[ix]
            i = ix[keep]
            d = np.clip((u[keep]-.115)/.77,0,1)
            inner = (abs(y[i])<1.15 if axis==0 else abs(x[i])<1.15)
            lane = inner.astype(np.float32) + (abs(z[i])<1.15)*(axis!=2)*2
            group.append((i,d,lane))
        arms.append(group)
    return dict(hero=Hero("lead",415,1230), score=Score(), arms=arms,
                frame=[i[~cube.diagonals[i]] for i in cube.corner],
                cross=[i[cube.diagonals[i]] for i in cube.corner],
                keys=(7,3,1,5), t=0., beat=0, focus=0, click=9., kick=9., snap=9.,
                crash=99., copies=[], pitch=.4, pull=.2, mass=0., age=9.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",415,1230), t=0., beat=0, focus=0, click=9., kick=9.,
                 snap=9., crash=99., copies=[], pitch=.4, pull=.2, mass=0., age=9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["crash"].pressed:
        v.update(crash=0., copies=[], focus=0, beat=e.beats, click=0.)
    age = v["crash"]
    n = e.beats-v["beat"]
    act = (n//32+s.drops)%4
    turn = -1 if (n//8%2)^bool(s.drops) else 1
    go = max(s.drive, float(age<12))
    if e.kick:
        v["kick"] = 0.
    if e.snap:
        v["snap"] = 0.
    low = min(1.,e.rumble)
    v["mass"] += (low-v["mass"])*(1-np.exp(-b/.15))
    # If a close request arrives before the queue drains it spawns more
    # dialogs. Keep their dimensions frozen until the next repaint.
    if h.note or (e.beat and v["click"]>2):
        v["copies"].append([v["focus"], v["pull"], 0.])
        v["focus"] = (v["focus"]+turn*(1+(h.pitch>.59)))%4
        v.update(click=0., pitch=h.pitch)
    if low>v["mass"]+.105 and v["age"]>.72 and go>.38:
        for j in range(3):
            v["copies"].append([(v["focus"]+turn*(j+1))%4, .22+.19*j, -.12*j])
        v["age"] = 0.
    v["copies"] = [q for q in v["copies"] if q[2]<4.5][-6:]
    k, snap = v["kick"],v["snap"]
    fault = max(0.,1-snap/.76)
    hit = max(h.level, np.exp(-v["click"]/.55))
    large = f.pad["maximise"].held or age<16 or (s.drops and n//16%2)
    target = .34+.32*v["pitch"]+.17*np.sin(2.2*v["t"])+.12*v["mass"]
    v["pull"] += ((.94 if large else target)-v["pull"])*(1-np.exp(-b/.37))
    focus = v["focus"]
    arm = v["arms"]
    # Ghost borders, shifted one chord inward and refusing to move.
    limit = min(5, int(v["t"]/7)) if not s.drops else 5
    if s.calm>5:
        limit = min(limit,2)
    for j,width,old in v["copies"][max(0,len(v["copies"])-limit):]:
        if old<0:
            continue
        power = (.25+.34*go)*(1-old/5)
        for axis,(i,d,lane) in enumerate(arm[j]):
            keep = (d<width*f.knob["copies"]) & (lane==1)
            if axis==2:
                keep = (abs(d-width)<.09) & (lane!=1)
            rgb[i[keep]] = (c["title"] if axis!=1 else c["grey"])*power
        rgb[v["frame"][v["keys"][j]]] = c["grey"]*power
    for copy in v["copies"]:
        copy[2] += b
    # The bass pulls the duplicate down the other jamb one line at a
    # time. A snare shears its title away and across the opposite rail.
    photo = (focus+(2 if act in (0,2) else turn))%4
    mass = round(v["mass"]*9)/9
    for axis,(i,d,lane) in enumerate(arm[photo]):
        u = d+.074*lane
        span = (.10+.49*mass)*f.knob["copies"]
        if axis==0:
            u = d - .6*fault
        band = (u>=0)&(u<span)&(lane!=1)
        if axis==2:
            band = (abs(d-.65*mass)<.14)
        rgb[i[band]] = c["fault"]*(.11+.64*go)*min(1.,limit*.45)
        if axis!=2 and fault>.07 and limit:
            cut = abs(d-(1-fault))<.18
            rgb[i[cut]] = c["cursor"]*(.12+.73*go)*fault
    # The kick tries to finish the download. A block always goes missing.
    i,d,lane = arm[2 if n//16%2 else 3][0]
    progress = min(1.,.09+k*1.55)
    chunks = ((d*9)%1<.68) & (lane!=2)
    rgb[i[chunks & (d<progress)]] = c["title"]*(.14+.63*go)*min(1.,limit*.5)
    if k<.8:
        rgb[i[abs(d-progress)<.09]] = c["fault"]*(.36+.61*go)
    # The foremost window, grabbed at its title. A separate silver edge
    # drops down from it and the lower border sticks to the depth rail.
    for axis,(i,d,lane) in enumerate(arm[focus]):
        extent = (v["pull"],.32+.5*v["pull"]+.15*fault,.22+.42*mass)[axis]
        if act==2 and axis==1:
            extent = .33+.55*hit
        if act==3 and axis==0:
            extent = .28+.59*e.thump
        lim = extent-.065*lane
        ink = c["title"] if axis==0 else c["grey"]
        inside = (d<lim)&((lane<2) | (go>.5))
        rgb[i[inside]] = ink*(.65+.28*go)
        rgb[i[abs(d-lim)<.038]] = c["fault"]*(.54+.4*hit)
    a = v["keys"][focus]
    rgb[v["frame"][a]] = c["title"]
    rgb[v["cross"][a]] = c["cursor"]*(.55+.45*hit)
    # Strips of the desktop tear free in opposite directions.
    if age<8 or (go>.45 and act==1 and n%8>=6):
        strength = 1. if age<8 else .55
        tm = age if age<8 else v["t"]
        for j in (0,2):
            for axis,(i,d,lane) in enumerate(arm[j]):
                q = d*(2.3+axis*.47)+round(tm*6)*.185*(1 if j else -1)
                q += lane*(.11+.12*fault)*f.knob["tear"]
                on = q%1 < .67
                rgb[i] *= .2
                rgb[i[on]] = c["title"]*strength
                rgb[i[q%1<.24]] = c["fault"]*strength
        if age<8:
            for j in (0,1,2,3):
                rgb[v["cross"][v["keys"][j]]] = c["cursor"]
                if j%2:
                    i,d,lane = arm[j][2]
                    rgb[i[(d*2-age*.72)%1<.48]] = c["fault"]
    if 3.25<age<4.55:
        rgb.fill(0)
        i,d,lane = arm[2][0]
        rgb[i[(d<.33)&(d>.06)]] = c["cursor"]*(.22 if 3.84<age<4.17 else 1.)
    rgb *= min(1.,.23+3*f.energy)*s.light*(.14+.86*np.clip(s.togo/8,0,1))
    for key in ("t","click","kick","snap","age","crash"):
        v[key] += b
