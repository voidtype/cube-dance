"""Death Tax. A death's-head moth hangs over twelve combs. The black eye
sockets and ivory teeth move along the front beam as the growl takes bites
from the honey. The guards move just beyond its reach. A kick shakes the
combs loose and a snare snaps the violet edges of the wings taut. At the
drop the moth takes a third of every comb at once and unfolds right down
both front posts. It returns upside down, then with a second pair of wings.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Death Tax", "artist": "Emperor", "bpm": 175.0, "seconds": 232}
SWATCHES = {"honey": "#ff8400", "wax": "#ffd029", "bone": "#ffefbf",
            "wing": "#8039ff", "dust": "#d29aff"}
KNOBS = {"Bite": Knob(1,.3,1.8), "Wingspan": Knob(1,.45,1.4)}
PADS = {"Collect": Pad("fire","wax"), "Invert": Pad("toggle","wing")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(cube.edges)
    # A comb has its own store, direction of filling and two bee sentries.
    edge = np.zeros(cube.n,int)
    u = np.zeros(cube.n,np.float32)
    for j,ids in enumerate(cube.paths):
        edge[ids] = j
        a = cube.xyz[ids].T
        d = a[np.argmax(np.ptp(a,axis=1))]
        u[ids] = (d-d.min())/(d.max()-d.min())
    front = cube.rails & (z>abs(x))
    perch = [np.flatnonzero(front & (y*sign>0)) for sign in (1,-1)]
    p = np.flatnonzero(cube.posts & (z>0))
    k = np.flatnonzero(cube.corners & (z>0))
    # Only the outward rows store honey away from the audience.
    i = i[(z[i]>.74) | ((abs(x[i])>.94) & (y[i]<.9)) | ((abs(y[i])>.94) & (z[i]<-.94))]
    wings = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    return dict(wings=wings,z=z[wings],score=Score(),hero=Hero("bass",105,330),i=i,u=u[i],edge=edge[i],
                weight=np.where(z[i]>.72,1.,.60).astype(np.float32),perch=perch,
                x=x,y=y,p=p,k=k,diag=cube.diagonals[k],outer=abs(x[p])>.9,
                stores=np.full(12,.26,np.float32),order=cube.rng.permutation(12),
                step=0,clock=0.,snap=9.,kick=9.,feed=9.,phase=0.,tax=99.,
                start=0,drop=0,head=0.,target=0.,flutter=0.,direction=1)


def slit(x,w):
    return np.clip((w-abs(x))*52+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",105,330),step=0,clock=0.,snap=9.,kick=9.,feed=9.,
                 phase=0.,tax=99.,start=0,drop=0,head=0.,target=0.,flutter=0.,direction=1)
        v["stores"][:] = .26
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,phase=0.,target=0.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    charge = s.drop or f.pad["Collect"].pressed
    if charge:
        v["stores"] *= 2/3
    v["tax"] = 0. if charge else v["tax"]+b
    age = v["tax"]
    spread = min(1.,max(0.,(10-age)/2))
    go = max(spread,s.drive)
    v["clock"] += b
    v["kick"] = 0. if e.kick or charge else v["kick"]+b
    v["snap"] = 0. if e.snap or charge else v["snap"]+b
    v["feed"] += b
    flip = (v["drop"]==2) ^ f.pad["Invert"].active
    up = -1 if flip else 1
    bar = n//8%2
    cross = n//16%2
    act = (s.scene+v["drop"])%3
    # The bass growl changes vowel even without a gap in its envelope.
    if h.note or (h.on and abs(h.pitch-v["phase"])>.16 and v["feed"]>.29):
        v.update(feed=0.,phase=h.pitch,step=v["step"]+1)
        v["target"] = (-1)**v["step"]*(.09+.34*h.pitch)
        j = v["order"][v["step"]%12]
        take = (.065+.08*h.level)*f.knob["Bite"]
        v["stores"][j] = max(.04,v["stores"][j]-take)
        if go>.45:
            v["stores"][(j+6)%12] = max(.04,v["stores"][(j+6)%12]-take)
    if e.snap:
        v["direction"] *= -1
    v["stores"] += ((.21+.115*go+.076*e.rumble)-v["stores"])*(1-np.exp(-b/7))
    bite = np.exp(-v["feed"]/.54)
    v["head"] += (v["target"]-v["head"])*(1-np.exp(-b/.18))
    head = v["head"]*(1-.88*spread)
    kick = max(0.,1-v["kick"]/.87)
    clap = max(0.,1-v["snap"]/.85)
    v["flutter"] += b*(.58+.94*go+1.3*h.level)
    # Wax breaks loose from the edge ends as a single block per comb.
    i,j = v["i"],v["edge"]
    u = np.where((j+cross)%2==0,v["u"],1-v["u"])
    start = (.055+.10*np.sin(v["clock"]*.6+np.arange(12)*1.84)**2).astype(np.float32)[j]
    start += (.36+.08*bar)*kick**2*go
    end = start+v["stores"][j]
    honey = (u>start)&(u<end)
    lip = slit(u-end,.023+.034*spread)
    guard = slit(u-end-.069-.10*bite,.018+.012*e.air)
    level = (.42+.35*go+.23*e.rumble)*v["weight"]
    rgb[i] = c["honey"]*(honey*level)[:,None]+c["wax"]*((lip+guard)*(.48+.4*go))[:,None]
    # The moth casts triangular shadows. The two rows of each post meet
    # the leading edge at different heights. A violet scallop rims the cut.
    p = v["p"]
    side = np.sign(v["x"][p])
    y = v["y"][p]*up
    depth = .5-.64*y
    swing = v["flutter"]+side*(.88*bar+.6*(act==2))
    flap = .5+.5*np.cos(swing)
    out = (.08+.12*go+(.23+.22*go)*flap+.35*clap+.19*spread)*f.knob["Wingspan"]
    out += side*(.14*v["direction"]*cross+.28*head)
    tip = np.clip(out,.08,1.08)-(.10+.14*flap)*v["outer"]
    cut = depth-tip
    if v["drop"]>=3 or (act==2 and cross):
        cut = np.minimum(cut,1-depth-(.66-.37*flap)*go+.07)
    wing = (cut<0)
    rim = slit(cut,.083+.044*spread)
    eye = slit(abs(cut+.24)-.068,.025+.019*clap)*wing
    scales = (np.cos(26*cut)>.76)*wing*(cut<-.33)
    rgb[p] *= (~wing)[:,None]
    rgb[p] += (rim*(.54+.46*go)+scales*(.18+.25*go))[:,None]*c["wing"]
    rgb[p] += (eye*(.31+.42*clap+.20*spread))[:,None]*c["dust"]
    # Hinges light down the two diagonals on each snare. At full stretch
    # the slashes continue into the opposite corners.
    k = v["k"]
    high = v["y"][k]*up>0
    hinge = np.where(high,.4+.45*clap+.15*go,.7*spread+.65*kick*go)
    rgb[k] = (hinge*v["diag"])[:,None]*c["wing"]
    if spread:
        # The swept tips run back into the hive on the depth rails.
        w = v["wings"]
        reach = .16+.50*flap.mean()+.41*clap
        if v["drop"]>=3:
            reach = 1.18-reach*np.sign(v["y"][w])*.58
        fade = slit(1-v["z"]-reach,.24)*spread
        rgb[w] = rgb[w]*(1-fade[:,None])+fade[:,None]*c["wing"]
        rgb[k] += ((~v["diag"])*spread*(high | (v["drop"]>=3))*.64)[:,None]*c["wax"]
        i = v["perch"][1-int(flip)]
        r = abs(v["x"][i])
        rgb[i] += (slit(r-.16-.46*kick,.14)*spread)[:,None]*c["wing"]
    dim = min(1.,max(0.,s.togo/8))
    rgb *= s.light*(.23+.77*dim)
    # Hard ivory brow with two black sockets. Teeth close over the black
    # gap on each growl. Antennae recoil with the high end of the break.
    i = v["perch"][int(flip)]
    r = abs(v["x"][i]-head)
    w = .30+.08*h.level+.12*spread
    bone = (r<w)&(abs(r-.5*w)>.078)
    teeth = (np.cos(58*r)>.20)&(r<.7*w)&(v["y"][i]*up<.9)
    jaw = (r<w+.1+.12*bite)
    rgb[i] *= (~jaw)[:,None]
    rgb[i] += ((bone | teeth)*(.52+.24*h.level+.35*bite)*s.hero_light)[:,None]*c["bone"]
    rgb[i] += (slit(r-w-.12-.12*e.air,.033)*s.hero_light)[:,None]*c["dust"]
    rgb *= min(1.,.20+3*f.energy)
