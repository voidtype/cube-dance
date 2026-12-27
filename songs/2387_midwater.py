"""Midfield. Four sleeping sperm whales stand on their tails. A calf sleeps beside
the nearest one and answers each call with a little silver breach. The sub flexes
their flukes, a kick stamps the seabed, the clap blows spray and hats scatter bubbles.
On each drop the pod pitches over the upper joints in a different formation. Two
glide across the crowd, two through the sides, with silver air streaming behind."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Midfield", "artist": "Luigi Madonna/Roberto Capuano", "bpm": 125.0, "seconds": 449}
SWATCHES = {"midnight": "#251197", "slate": "#5346df", "moon": "#b8caff", "air": "#ebf5ff"}
KNOBS = {"glide": Knob(1,.45,1.65), "flukes": Knob(1,.5,1.5)}
PADS = {"wake": Pad("fire","slate"), "call": Pad("fire","moon")}


def circuit(cube, corners):
    # One unit per beam. Bend continuously through the cage at each joint.
    parts, lengths = [], []
    for j,a in enumerate(corners):
        b = corners[(j+1)%4]
        ii, u = cube.route(a,b)
        edge = ~cube.corners[ii]
        parts.append(ii[edge])
        lengths.append(j+u[edge])
        join = cube.corner[a]
        prev = corners[j-1]
        entering = cube.xyz01[join,(4,2,1).index(a^prev)]
        leaving = cube.xyz01[join,(4,2,1).index(a^b)]
        parts.append(join)
        lengths.append(j+.84*((leaving if b>a else 1-leaving)-(entering if prev>a else 1-entering)))
    i = np.concatenate(parts)
    q = np.concatenate(lengths).astype(np.float32)
    lane = (np.max(abs(cube.xyz[i]),axis=1)>1.274)
    return i,q,lane


def setup(cube):
    routes = [(1,3,7,5),(5,7,3,1),(0,2,3,1),(4,6,7,5)]
    x,y,z = (cube.xyz/1.3).T
    floor = np.flatnonzero((y<0)&(cube.rails | cube.corners))
    sky = np.flatnonzero((y>0)&(cube.rails | cube.corners))
    return dict(score=Score(), hero=Hero("lead",290,625), paths=[circuit(cube,p) for p in routes],
                x=x, y=y, z=z, floor=floor, sky=sky, grain=cube.rng.random(cube.n).astype(np.float32),
                base=np.minimum(abs(x[floor]),abs(z[floor])), roof=np.where(abs(x[sky])<abs(z[sky]), x[sky], z[sky]),
                pace=np.array([11.,15.,19.,23.]), phase=np.array([0.,2.4,3.7,5.1]),
                pos=np.zeros(4), tail=np.zeros(4), time=0., swim=0., kick=9., jet=9., hand=1,
                call=9., pitch=.5, calf=0, start=0, lap=0, slot=-1, breath=99., low=0.)


def add(rgb,i,c,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += a[j,None]*c


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(time=0., swim=0., kick=9., jet=9., call=9., start=0, lap=0, slot=-1,
                 breath=99., low=0., hero=Hero("lead",290,625))
        w["pos"].fill(0)
        w["tail"].fill(0)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    w["time"] += b
    w["breath"] += b
    if s.drop or f.pad["wake"].pressed:
        w.update(start=e.beats,lap=w["lap"]+1,breath=0.,swim=1.)
        if s.drop and f.track and getattr(f.track,"phrases",None):
            w["lap"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
        w["pos"][:] = .09
        w["tail"][:] = 1
    r = w["breath"]
    swell = max(0.,min(1.,(10-r)*.5))
    go = max(s.drive,swell)
    n = e.beats-w["start"]
    lead, fold = (n//8)%2, (n//16)%2
    mode = (s.scene+w["lap"])%4
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+b
    w["jet"] = 0. if e.snap else w["jet"]+b
    if e.snap:
        w["hand"] *= -1
    w["call"] += b
    if h.note or f.pad["call"].pressed or (h.on and abs(h.pitch-w["pitch"])>.17 and w["call"]>.29):
        w.update(call=0., pitch=h.pitch, calf=1-w["calf"])
    w["low"] += (e.rumble-w["low"])*(1-np.exp(-b/.16))
    low = w["low"]
    # The spaces between kicks work different flukes. Only sound in a slot
    # pushes the pod forward. The distant pair answer the near one.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else w["kick"]%1
    slot = int(phase*4)
    w["tail"] *= np.exp(-b/.28)
    if slot!=w["slot"] and low>.18:
        w["tail"][(slot+lead)%4] = low
        w["tail"][(slot+lead+2)%4] = low*.82
    w["slot"] = slot
    target = float(r<12 or (w["lap"] and s.storm>.49 and s.drive>.4 and s.togo>12))
    w["swim"] += (target-w["swim"])*(1-np.exp(-b/1.3))
    swim = w["swim"]
    w["phase"] += 2*np.pi*b/w["pace"]
    concord = min(1.,max(0.,1-s.togo/16))
    idle = .78 + (.105+.052*h.level)*np.sin(w["phase"])*(1-concord)+.09*concord
    # The first pair share a face. One sounds as the other surfaces, with
    # the side pairs breaking away in canon, then diving back in unison.
    speed = (.22,.30,.39,.25)[mode]*f.knob["glide"]
    for j,(i,q,lane) in enumerate(w["paths"]):
        beat = w["tail"][j]
        direction = -1 if (j==1 and r>2) or (j>1 and fold) else 1
        if mode==3 and r>8 and j<2:
            direction *= -1
        wait = ((j+lead)%2)*.72 if w["lap"]%2==0 else .24*j
        if r>=wait:
            w["pos"][j] += b*speed*(.74+.44*low+.85*beat)*direction*swim
        w["pos"][j] -= 4*round(w["pos"][j]/4)
        if not target:
            w["pos"][j] *= np.exp(-b/1.35)
        # A bass stroke raises one sleeper just over the joint, then the
        # other. A pair of answering dives gives way to stillness in the build.
        buoy = 0.
        if j<2 and s.opened>=8 and swim<1.:
            cycle = (n+phase)%8
            dive = np.sin(np.pi*cycle/4)*(1-2*j)
            if mode==1:
                dive = (1 if j==lead else -1)*(.34+.66*beat)
            elif mode==2:
                dive = abs(dive)*(1 if fold else -1)
            elif mode==3:
                dive = np.cos(np.pi*cycle/2+j*1.57)
            buoy = dive*(.24+.23*low)*(1-swim)*go*(1-concord)
        head = idle[j]+w["pos"][j]+buoy
        d = head-q
        d -= 4*np.rint((d-.4)/4)
        size = .48+.09*low+.12*swell+.08*beat
        body = d/size
        # A square forehead, long slate back, tapering to a two-strip tail.
        lit = (.38+.31*go+.20*swell)*(1 if j<2 else .36+.28*swell)
        if j>=2 and s.opened<8 and not w["lap"]:
            lit *= .24
        trunk = (body>0)&(body<.82)&((body<.35)|lane)
        eye = (body>.17)&(body<.27)
        tail = (body>.85)&(body<.94+(.09+.13*beat)*f.knob["flukes"])
        hide = (trunk & ~eye)*lit*(1-.48*body)
        glint = (body>=0)*(body<.096+.045*h.level)*lit*(.54+.30*beat)
        glint += tail*(lane==bool((j+lead)%2))*beat*go*.58
        if swim>.12:
            bubbles = (body>1.16)&(body<1.34+.38*swell)&(w["grain"][i]>.81-.14*swell)
            glint += bubbles*swim*lit*.68
        add(rgb,i,c["slate"],hide+tail*(.32+.49*beat+.31*low)*lit)
        add(rgb,i,c["moon"],glint)
    # Kick folds the seabed up under the tails. Offbeats prick the roof.
    i = w["floor"]
    k = w["kick"]
    u = w["base"]
    rib = abs(u-(min(1.,1.35*k) if not fold else max(0.,1-1.35*k)))
    tide = (abs(u-.5)<.045+.15*low)*(w["z"][i]>.3)
    add(rgb,i,c["midnight"],tide*(.36+.74*low)*go)
    add(rgb,i,c["slate"],(rib<.18)*max(0.,1-k)*go*(.10+.83*(w["z"][i]>0)))
    add(rgb,i,c["moon"],(rib<.048)*max(0.,1-k)*go*.75)
    i,u = w["sky"],w["roof"]
    off = max(0.,1-abs(phase-.52)*5)*min(1.,e.air*3)
    bubbles = (w["grain"][i]>.71)&(np.cos(15*u+np.pi*lead)>.0)
    add(rgb,i,c["moon"],bubbles*off*go)
    spray = abs(u*w["hand"]+.87-w["jet"]*2.3)<.26
    add(rgb,i,c["air"],spray*max(0.,1-w["jet"])*go*(w["z"][i]>-.25)*.86)
    if swell:
        # On surfacing the whole school breathes out together.
        jet = abs(u-.62*np.cos(2.2*r+w["z"][i]))<.25
        add(rgb,i,c["moon"],jet*swell*.64)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # Calf on the outer chord of a front post, following the pitch of the call.
    # When the adults leave the front it breaches right over the top beam.
    i,q,lane = w["paths"][w["calf"]]
    a = w["call"]
    arc = min(1.,a/1.48)
    head = .36+.42*w["pitch"]+(.12+.56*swim)*4*arc*(1-arc)+.07*np.sin(w["time"])
    d = head-q
    call = max(h.level,np.exp(-a/.55))
    nose = (d>=0)&(d<.105)
    back = (d>=.105)&(d<.33)&lane
    fin = (d>.36)&(d<.44)
    rgb[i[(d>-.055)&(d<.49)]] *= .025
    add(rgb,i,c["air"],(nose|fin)*(.55+.44*call)*s.hero_light)
    add(rgb,i,c["moon"],back*(.4+.38*call)*s.hero_light)
    rgb *= min(1.,.21+3*f.energy)
