"""How We Do, on the drawbench. Kicks haul red copper through a black
die framed in blue steel. Each squeal grips the bright fine end in a new
place. The clap slams the jaws and the bass pushes fresh stock up behind.
Just a hair survives the build. It gets loose and whips into a spring at
the drop. On alternate drops two springs wind in opposite directions,
compress together and suddenly trade ends."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "How We Do - Original Mix", "artist": "Hardwell, Showtek", "bpm": 130.0, "seconds": 326}
SWATCHES = {"rod": "#eb3405", "wire": "#ff8c25", "nip": "#ffedaf", "steel": "#00a4ef"}
KNOBS = {"gauge": Knob(1., .55, 1.45), "tension": Knob(1., .4, 1.7)}
PADS = {"release": Pad("fire", "wire"), "rewind": Pad("toggle", "steel")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    depth = cube.rails & (abs(x) > .74)
    # A continuous scale round each bench, starting at bottom left.
    u = np.where(abs(x) >= abs(y), np.where(x < 0, .5+.5*y, 2.5-.5*y),
                 np.where(y > 0, 1.5+.5*x, 3.5-.5*x))
    u = np.where(depth, np.rint(u)+.5*(1-z), u)
    face = ~depth & (z > 0)
    return dict(score=Score(), hero=Hero("lead", 300, 990), u=u, front=face,
                back=~depth & (z<0), depth=depth, base=y<0, top=y>0,
                strand=(abs(z)>.93), outside=(np.maximum(abs(x), abs(y))>.94),
                cross=cube.diagonals, z=z, side=np.sign(x), corner=cube.corners,
                edition=0, start=0, beat=0., kick=8., snap=8., note=8., grip=0, low=0.,
                pitch=.35, wind=0., die=.5, pull=0., spring=99., hand=1)


def paint(rgb, mask, tone, gain):
    i = np.flatnonzero(mask)
    if i.size:
        rgb[i] += tone * (gain if np.ndim(gain)==0 else gain[i,None])


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(edition=0, start=0, beat=0., kick=8., snap=8., note=8., low=0., spring=99.,
                 wind=0., die=.5, pull=0., hero=Hero("lead", 300, 990))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["spring"] += dt
    if s.drop or f.pad["release"].pressed:
        v.update(start=e.beats, spring=0., wind=0., pull=0.)
    if s.drop:
        v["edition"] = s.drops
        if f.track and f.track.phrase:
            sections = f.track.phrases
            v["edition"] = sum(p.kind=="chorus" and (not j or sections[j-1].kind!="chorus")
                               for j,p in enumerate(sections) if p.time <= (f.track.elapsed or 0)+.2*s.span)
    n = e.beats-v["start"]
    v["beat"] = 0. if e.beat else v["beat"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.26):
        v.update(note=0., pitch=h.pitch, grip=v["grip"]+1)
    if e.snap:
        v["hand"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.13))
    k, a, low = v["kick"], v["snap"], v["low"]
    force = max(0., min(1., (10-v["spring"])/2))
    drive = max(s.drive, force)
    loose = force>0 or (s.drops and s.storm>.57 and s.calm<3)
    double = v["edition"]>0 and v["edition"]%2==0
    way = (-1 if f.pad["rewind"].active else 1)*(-1 if n//16%2 else 1)
    gauge = f.knob["gauge"]
    punch = np.exp(-k/.36)
    note = max(np.exp(-v["note"]/.46), h.level*.68)
    if e.kick:
        v["pull"] += .32*way
    step = v["pull"]*(1-np.exp(-dt/.16))
    v["pull"] -= step
    v["wind"] += f.knob["tension"]*(step+way*dt*(.09+.24*low+.30*force))
    u, face, back, depth = v["u"], v["front"], v["back"], v["depth"]
    draw = min(1.,max(0.,(16-s.togo)/16))
    # The die advances one station every two bars, travelling in the last beat.
    v["die"] += (.5+n//8-v["die"])*(1-np.exp(-dt/.24))
    die = v["die"]+.19*np.sin(1.57*(n+min(1.,v["beat"])))+.11*punch
    d = (u-die+2)%4-2
    if not loose:
        # The outer chord alone goes all the way through. A dark slot
        # separates input stock from the taut incandescent take-up wire.
        stock = (d < -.095) & (d > -.76-.39*low)
        width = (1-draw)*(.35+.65*drive)
        solid = v["strand"] | ((width>.41) & v["outside"]) | (width>.76)
        ridges = np.cos(18*(u-v["wind"]))
        paint(rgb,face & stock & solid,c["rod"],(.55+.23*low+.17*ridges)*(1-.5*draw))
        paint(rgb,face & stock & (ridges>.67) & solid,c["wire"],.3+.5*punch)
        wire = (d>.105) & (d<1.08+.38*low)
        thread = v["strand"] & (v["outside"] | (punch>.66 and draw<.45))
        paint(rgb,face & wire & thread,c["wire"],.75+.25*note)
        paint(rgb,face & (abs(abs(d)-.145)<.035+.035*e.crack),c["steel"],.95)
        # Supply reel on the far bench. Its two tails fold onto the rails.
        spool = np.cos(6.283*(u+v["wind"]*.55))
        paint(rgb,back & v["outside"] & v["strand"] & (spool>.82-.18*low) & ~v["cross"],c["rod"],.15+.39*drive)
        paint(rgb,depth & (spool<-.70) & (v["side"]==v["hand"]),c["steel"],.22+.45*drive)
        grip = die+.28+(.32*(v["grip"]%4)+.24*v["pitch"])*gauge
    else:
        # Successive turns have a different pitch on the inside chord.
        # On the return the two halves of the coil recoil against each other.
        phase = u if not double else abs((u-1.5+2)%4-2)
        if s.scene%3==1:
            phase = abs(d)
        turns = ((2.5, 2, 1, 1.5) if double else (1, 1.5, 2, 1.5))[n//8%4]
        q = turns*phase-v["wind"]*np.where(back,-1.,1.).astype(np.float32)
        q += .095*v["outside"]+.12*v["strand"]+.19*low*np.sin(3.14159*u)
        band = abs(q-np.rint(q))
        w = (.083+.027*low+.047*force)*gauge
        active = face | (depth & ((v["side"]==v["hand"]) | (force>.3))) | (back & v["strand"] & v["outside"] & ~v["cross"])
        paint(rgb,active & (band<w),c["rod"],.75+.25*punch)
        paint(rgb,active & (band<w*.60),c["wire"],.85)
        paint(rgb,face & (band<w*.23),c["nip"],.84)
        paint(rgb,(band>.465) & face & v["strand"],c["steel"],.45+.5*low)
        grip = .5+(v["grip"]*(3 if double else 1))%4+.53*(v["pitch"]-.5)
    # Kick drives a pair of plungers from the front floor into the bench.
    piston = abs(u-3.5) if n//8%2 else abs(abs(u-3.5)-.51)
    hit = (face & v["base"] & (abs(piston-.88*min(k,.93))<.195)) | (
        depth & v["base"] & (abs(v["z"]-1+2.9*k)<.44))
    paint(rgb,hit,c["wire"],max(0.,1.-k)*(.35+.85*drive))
    # The shear travels out through the upper corners on the backbeat.
    cut = (depth & v["top"] & (abs(v["z"]-1+3.2*a)<.56)) | (
        face & (abs(abs(u-1.5)-.2-.95*a)<.16))
    paint(rgb,cut,c["steel"],max(0.,1.-a)*(.48+.62*drive))
    paint(rgb,v["cross"] & v["top"] & (v["side"]==v["hand"]) & face,c["nip"],e.air*drive)
    rgb *= s.light*(1-.65*draw)*(1-.17*note)
    # Two steel fingers around the white nose, leaping on each new note.
    dist = abs((u-grip+2)%4-2)
    if loose and double:
        dist = np.minimum(dist,abs(dist-2))
    paint(rgb,face & (dist<.075*gauge+.047*note),c["nip"],(.56+.68*note)*s.hero_light)
    paint(rgb,face & (abs(dist-.21*gauge)<.036),c["steel"],note*s.hero_light)
    rgb *= min(1.,.18+3.3*f.energy)
