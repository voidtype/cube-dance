"""Light Cycles. Two helmets sprint round square bends leaving unbroken
blue and tangerine walls. The pitched lead punches the throttle of one
or the other. Kicks throw long exhaust plumes and snares cut expansion
joints across the track. In the break the riders coast, almost tail-less.
Blue closes the last exit. On the drop orange explodes into heavy blocks
which cascade down the uprights and skip along the floor. Blue owns the
front until the other rider reassembles from the rubble."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Light Cycles", "artist": "ShockOne", "bpm": 175.0, "seconds": 414}
SWATCHES = {"ion": "#00caff", "blue": "#005bff", "orange": "#ff5200",
            "hot": "#ffb025", "ice": "#d6ffff"}
KNOBS = {"throttle": Knob(1., .36, 1.8), "wall": Knob(1., .54, 1.38)}
PADS = {"wreck": Pad("fire", "orange"), "overtake": Pad("hold", "ion")}


def circuit(cube, corners):
    # One coordinate per LED. Each turn belongs to both adjoining rails.
    u = np.full(cube.n, -20., np.float32)
    for j, start in enumerate(corners):
        i, along = cube.route(start, corners[(j+1)%len(corners)])
        u[i] = j+along
        u[cube.corner[start]] = j
    u[cube.corner[corners[0]]] = 0
    i = np.flatnonzero(u>=0)
    return i, u[i], len(corners)


def setup(cube):
    g = Place(cube)
    tracks = []
    # A gate on the roof, a hairpin on each flank, then a low tunnel.
    for path in ((1,3,7,6,4,5), (1,3,2,6,7,5), (1,0,2,3,7,5), (1,3,7,5,4,0)):
        tracks.append((circuit(cube,path), circuit(cube,[v^6 for v in path])))
    floor = np.flatnonzero(cube.rails & (g.y<0))
    return dict(score=Score(), hero=Hero("lead",380,1120), g=g, tracks=tracks,
                ring=(circuit(cube,(1,3,7,5)),circuit(cube,(7,5,1,3))),
                route=[-1,-1], post=np.flatnonzero(cube.posts),
                floor=floor, road=np.where(abs(g.x)<abs(g.z),g.x,g.z)[floor],
                pos=np.array([.3,1.66]), thrust=np.zeros(2), hit=np.zeros(2),
                time=0., kick=9., seam=9., wreck=99., lap=0, pitch=.5, rider=0, note=9.)


def render(f, rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",380,1120), time=0., kick=9., seam=9., wreck=99.,
                 lap=0, pitch=.5, rider=0, note=9.)
        a["pos"][:] = [.3,1.66]
        a["route"] = [-1,-1]
        a["thrust"][:] = a["hit"][:] = 0.
    h,g = a["hero"],a["g"]
    s = a["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    a["time"] += dt
    a["note"] += dt
    a["kick"] = 0. if e.kick else a["kick"]+dt
    a["seam"] = 0. if e.snap else a["seam"]+dt
    a["wreck"] += dt
    if s.drop or f.pad["wreck"].pressed:
        a.update(wreck=0.,lap=e.beats,kick=0.,seam=0.)
        a["pos"][:] = [1.98, .85]
        a["route"] = [-1,-1]
    n = e.beats-a["lap"]
    crash = a["wreck"]
    surge = min(1., max(0.,(12-crash)/3))
    go = max(s.drive, surge)
    a["hit"] *= np.exp(-dt/.39)
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.17 and a["note"]>.22):
        a.update(note=0., pitch=h.pitch, rider=int(h.pitch<.48))
        j = 0 if crash<7 else a["rider"]
        a["hit"][j] = 1.
        a["thrust"][j] += .14+.17*h.pitch
    boost = a["thrust"]*(1-np.exp(-dt/.115))
    a["thrust"] -= boost
    pace = (.065+go*(.23+.16*(n//16%2)+.19*e.thump+.13*e.rumble))
    a["pos"] += f.knob["throttle"]*(pace*dt+boost*(.4+.6*go))
    if f.pad["overtake"].held:
        a["pos"][0] += dt*.9
    # The riders enter the same lane at the end of a build.
    trap = min(1.,max(0.,(16-s.togo)/14)) if crash>12 else 0.
    # Only turn onto a new route upon reaching its shared corner.
    # Keep one on the near square until the other returns.
    for j in (0,1):
        span = 4 if a["route"][j]<0 else 6
        if a["pos"][j]>=span:
            a["pos"][j] -= span
            leave = j!=n//8%2 and a["route"][1-j]<0 and crash>12 and s.togo>24
            a["route"][j] = s.scene%4 if leave else -1
    k, snap = a["kick"], a["seam"]
    heads = []
    for j, (body,edge) in enumerate((("blue","ion"), ("orange","hot"))):
        if j and crash<7:
            continue
        path = a["route"][j]
        i,u,length = a["ring"][j] if path<0 else a["tracks"][path][j]
        p = a["pos"][j]
        if trap and j and path<0 and a["route"][0]<0:
            p += ((a["pos"][0]-p+.11)%4-2)*trap
        tail = (p-u)%length
        extent = (.57+.37*go+.52*e.rumble+.39*e.thump+.71*surge)*f.knob["wall"]
        if j:
            extent *= min(1.,(crash-7)/3)
        live = (tail<extent) & (tail>.19)
        cut = abs(tail-(.22+snap*1.95))
        live &= cut>.105
        # Hard, stationary lengths of wall, bright border down the outside.
        rail = (g.lane[i]>.65) | (tail<.26+.62*e.thump) | (cut<.18)
        level = (.43+.38*go+.17*surge)*(.68+.32*(g.z[i]>0))
        for side,tone in ((rail,edge),(~rail,body)):
            on = live & side
            rgb[i[on]] = c[tone]*level[on,None]
        hit = a["hit"][j]
        if j==a["rider"]:
            hit = max(hit,h.level*.65)
        heads.append((i,tail,length,hit,edge))
    # Brake marks. On the snare an interrupted double line slashes
    # across the riders' paths. It breaks into finer teeth every eight.
    front = g.z>.79
    teeth = abs(g.arm*(3+n//8%2)-np.rint(g.arm*(3+n//8%2)))
    if snap<.87:
        stripe = (abs(g.arm-1.35*snap)<.17) & (teeth>.12) & ~g.corner
        rgb[stripe] = c["ice"]*(.98-snap)*(.25+.75*go)
    # Tyre tracks across the floor, separating on low notes. Kicks
    # drive a new pair of exhaust fronts all the way down the track.
    i,d = a["floor"],a["road"]
    dist = abs(d)-(.16+.43*e.rumble)
    rgb[i[abs(dist)<.095]] += c["blue"]*(.18+.51*go)
    if k<1.15:
        tread = abs(abs(d)-1.12*k)<.175
        rgb[i[tread]] = c["hot"]*(.16+.84*go)*min(1.,(1.15-k)*3)

    if crash<10:
        # The lost orange wall comes down in cubes. Successive columns
        # break loose at different times, accelerate, then bounce once.
        i = a["post"]
        age = np.maximum(0.,crash-.37*g.quarter[i])
        y = 1-g.up[i]
        phase = age%2
        drop = np.where(phase<1.48, (phase/1.48)**2, 1-.17*np.sin((phase-1.48)*6.04))
        blocks = (y-drop)*3.15
        gap = abs(blocks-np.rint(blocks))
        force = min(1.,(10-crash)/2)
        rgb[i[gap<.275]] = c["orange"]*force
        rgb[i[gap<.105]] = c["hot"]*force
        i = a["floor"]
        skid = (abs(d)*2.7+crash*1.45)%1
        rgb[i[skid<.48]] += c["orange"]*force
        burst = front & (g.y>0) & (g.arm>crash*.46)
        rgb[burst] = c["hot"]*max(0.,1-crash*.47)
    rgb *= s.light*(1-.76*trap)
    for i,tail,length,hit,edge in heads:
        lamp = np.minimum(tail,length-tail)
        rgb[i[lamp<.12+.14*hit]] = c[edge]*s.hero_light
        rgb[i[lamp<.056+.106*hit]] = c["ice"]*(.81+.48*hit)*s.hero_light
    rgb *= min(1.,.08+3.7*f.energy)
