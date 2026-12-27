"""Six floating plum struts held apart by silver wires. One string after
another winds up through yellow to white, the lead plucks a standing wave
and the bass pulls the joints in opposite directions. A cut sends all six
struts out to their stops. Green slack loops drift in behind. On the next
release opposite joints exchange ends and the final one folds back in pairs."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tension and Release (Original Mix)", "artist": "Evan Pollack", "bpm": 124.0, "seconds": 378}
SWATCHES = {"plum": "#84105f", "wire": "#a1b5cb", "taut": "#ffcb05",
            "ping": "#ffffe1", "slack": "#02da90"}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    # Looking at the front, clockwise from the lintel. The two extra
    # struts run away from the viewer on opposite corners of the square.
    lengthwise = cube.rails & (np.abs(z)<np.abs(x))
    across = cube.rails & ~lengthwise
    face = (a.post | across) & (z>0)
    which = np.where(a.post, np.where(x>0,1,3), np.where(y>0,0,2))
    which = np.where(lengthwise,np.where(y>0,4,5),which)
    along = np.where(lengthwise,z,np.where(across,x,y))
    along = (along*1.29*np.where((which==1)|(which==2)|(which==5),-1,1)).astype(np.float32)
    outer = np.where(lengthwise,np.abs(x),np.abs(z))>.90
    inner = np.where(a.post,np.abs(x),np.abs(y))<.90
    # One chord of the truss carries the string. Corner braces are the
    # attachment points, separate from both wire and strut.
    wire = cube.edges & outer & (inner | (across & (y<0) & (z<0)))
    return dict(score=Score(), hero=Hero("lead", 276, 516), a=a,
                front=face, line=wire, u=along, index=which, depth=lengthwise,
                diagonal=x*y>0, joint=a.corner & (z>0),
                anchors=cube.diagonals & (z>0), phase=np.arange(6,dtype=np.float32)*np.pi/3,
                t=0., kick=9., snap=9., slack=0., bass=0., turn=0., note=0,
                struck=np.full(6,12.,np.float32), pitch=np.zeros(6,np.float32),
                coupling=np.array([2,3,0,1,5,4]), foot=np.abs(along))


def lay(rgb, tone, power):
    for j in range(3):
        rgb[:,j] += tone[j]*power


def render(f, rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("lead",276,516), t=0., kick=9., snap=9.,
                 turn=0., bass=0., slack=0., note=0)
        w["struck"].fill(12)
    h,a = w["hero"],w["a"]
    s = w["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    if s.drop:
        w.update(t=0., turn=0.)
    else:
        w["t"] += db
    w["kick"] = 0. if e.kick else w["kick"]+db
    w["snap"] = 0. if e.snap else w["snap"]+db
    w["struck"] += db
    if h.note:
        # Pitch picks the string. A repeated pitch excites the opposing
        # string on the next pluck, leaving the first one ringing.
        pick = (2,3,1,0)[min(3,int(4*h.pitch))]
        if pick == w["note"] and w["struck"][pick]<1.25:
            pick = int(w["coupling"][pick])
        w["note"] = pick
        w["struck"][pick] = 0.
        w["pitch"][pick] = h.pitch
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-7*db))
    b,t = w["bass"],w["t"]
    block = int(t//8)
    act = (block//4 + s.drops)%4
    turn = (block//2)%4
    sign = 1 if block%2 else -1
    live = min(1., 3*f.energy)
    cut = max(0.,min(1.,(13-s.since)/5))
    go = max(s.drive,cut)
    quiet = f.track and f.track.phrase and f.track.phrase.kind in ("intro", "down")
    if quiet:
        go *= .23
    w["turn"] += db*(.23+.59*go+.41*b)
    w["slack"] += db*(.48+.24*go)
    tight = max(.18+.17*turn, e.lift)
    u,num = w["u"],w["index"]
    face,deep = w["front"],w["depth"]
    struts = face | (deep & (w["diagonal"] == (act%2==1)) & (go>.35))
    # Model six linked springs. A kick compresses them together, the bass
    # sets the throw. After release they overshoot, recoil and ring down.
    phase = w["phase"]
    k = w["kick"]
    thrust = np.exp(-3.6*k)*np.cos(6*k)
    flex = np.sin(w["turn"]+phase*(1,3,2,-1)[act])
    direction = np.array([1,-1,1,-1,1,-1],np.float32)
    if s.drops%2 == 0:
        direction[1:4] *= -1
    pos = (.51-.23*tight)*flex + direction*sign*(.32*b-.41*thrust)*go
    if s.since<16:
        fly = min(1.,t*3.6)
        release = direction*(.54+.14*np.cos(t*9)*np.exp(-.55*t))*fly
        if s.drops>=3:
            release *= np.cos(t*np.pi/4)
        pos = pos*(1-cut) + release*cut
    width = .181+.07*go+.058*b+.087*cut
    pos = np.clip(pos,-.94+width,.94-width)
    gap = np.abs(u-pos[num])
    bar = struts & (gap<width)
    # Clear black notches between plum and the brass ferrules.
    lay(rgb, c["plum"], bar*(.66+.34*b+.25*cut))
    ends = struts & (np.abs(gap-width+.043)<.038)
    lay(rgb, c["slack"] if cut>.15 else c["wire"], ends*(.46+.42*go))
    # Tightening runs along one visible chord, then bends to the next.
    selected = (num==turn) | ((num==(turn+2)%4) & (block%2==1))
    cord = w["line"] & ~bar & (gap>width+.046) & (face | (struts & (go>.56)))
    cord &= (w["foot"] < .54+.32*tight) | selected
    if s.since<16:
        cord &= (w["foot"]<1-cut)
    lay(rgb, c["wire"], (cord & ~selected)*(.32+.22*go))
    lay(rgb, c["taut"], (cord & selected)*(.63+.35*tight))
    lay(rgb, c["ping"], (cord & selected & (u<2*tight-1))*.74)
    # Opposite wall anchors slam together, alternating with the snare.
    if go>.18:
        push = np.exp(-2.7*k)
        latch = w["joint"] & (w["diagonal"]==(block%2==0))
        lay(rgb, c["taut"], latch*push**1.45*go)
        lay(rgb, c["wire"], (w["anchors"] & latch)*(.26+.53*b)*go)
        if k<.91:
            ring = np.abs(w["foot"]-1+1.55*k)
            lay(rgb, c["plum"], (face & (ring<.169))*go*(1-k))
        snap = w["snap"]
        if snap<1:
            part = w["joint"] & ~latch
            lay(rgb, c["ping"], part*go*np.exp(-3.7*snap))
            zipline = np.abs(u-sign*(1-2.55*snap))
            lay(rgb, c["taut"], (face & (zipline<.122))*go*(1-snap))
    # Unloaded cables sag across successively deeper chords of the truss.
    if s.since<24:
        belly = .66*np.sin(phase[num]+w["slack"]+.54*a.z)
        loose = np.abs(u-belly)
        sea = struts & ~bar & (loose<.074+.123*cut)
        lay(rgb,c["slack"],sea*min(1.,(24-s.since)/8)*(.44+.51*cut))
        lay(rgb,c["slack"],(w["joint"] & (w["diagonal"] == (s.drops%2==1)))*cut*(.61+.29*e.air))
    rgb *= live*s.light*(.16+.84*np.clip(s.togo/10,0,1))*(.84+.24*cut)
    # The pluck splits. A white pair passes through the collars, rebounds
    # from the ends and sends a yellow echo along the string opposite.
    age = w["struck"]
    power = np.maximum(0,1-age/1.43)
    power[w["note"]] = max(power[w["note"]],h.level*.82)
    dist = 1-np.abs(1-np.minimum(2,age*(1.48+.57*w["pitch"])))
    dist[w["note"]] = min(.94, dist[w["note"]] + .21*h.level)
    hit = np.abs(w["foot"]-dist[num])
    head = face & (hit<.127+.102*h.level)
    gain = power[num]*s.hero_light*live
    rgb[head & (gain>.42)] *= .2
    lay(rgb,c["ping"],head*gain*1.3)
    echo = (np.abs(w["foot"]+dist[w["coupling"]][num]-1)<.09) & face & (go>.36)
    lay(rgb,c["taut"],echo*power[w["coupling"]][num]*s.hero_light*live*.79)
