"""The river has got into the gallery. Two empty picture frames roll in the current,
brass and oxblood, gilding rubbing off in flecks on the water. Each clear note puts
a primrose picture in the space they share. At the drop the river goes up to the roof
and the frames line up into one long window. Next time the current capsizes them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Floating Frames", "artist": "Friction, Technimatic", "bpm": 174.0, "seconds": 297}
SWATCHES = {"brass": "#ffa52a", "oxblood": "#d81925", "water": "#879524", "primrose": "#fff3ab"}
KNOBS = {"current": Knob(1., .2, 2.), "gilt": Knob(1., .15, 1.6)}
PADS = {"flood": Pad("fire","water"), "align": Pad("hold","primrose")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype('f').T
    return dict(score=Score(), hero=Hero("lead",340,1080), x=x, y=y, z=z,
                glass=((z>.74) | (z>.05) & (abs(x)>.92) & (y>0)),
                rim=np.maximum(abs(x),abs(y)), grain=cube.rng.random(cube.n).astype('f'),
                floor=cube.rails & (y<0) & (z>0), timber=cube.posts, diag=cube.diagonals,
                clock=0., roll=0., momentum=0., swell=0., strike=10., wave=10.,
                flood=99., note=9., pitch=.5, start=0, direction=1, image=0.)


def brush(rgb, mask, colour, power):
    i = np.flatnonzero(mask)
    strength = power[i] if np.ndim(power) else power
    for channel in range(3):
        rgb[i,channel] += colour[channel]*strength


def moulding(x,y,z,angle,tilt,cx,cy,w,h):
    # Two oblong apertures project through the volume. Their offset at
    # the far end gives the frames depth when the current tips them.
    u = x-cx+tilt*(z-.91)
    v = y-cy-.44*tilt*(z-.91)
    co, si = float(np.cos(angle)), float(np.sin(angle))
    return np.maximum(np.abs(co*u+si*v)-w, np.abs(co*v-si*u)-h)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",340,1080),clock=0.,roll=0.,momentum=0.,swell=0.,
                  strike=10.,wave=10.,flood=99.,note=9.,start=0,image=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st["start"] = e.beats
    if s.drop or f.pad["flood"].pressed:
        st["flood"] = 0.
    age = st["flood"]
    st["flood"] += dt
    st["wave"] = 0. if e.kick else st["wave"]+dt
    st["strike"] = 0. if e.snap else st["strike"]+dt
    st["note"] += dt
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.16 and st["note"]>.35):
        st.update(note=0., pitch=h.pitch, image=1.)
    st["image"] = max(st["image"]*np.exp(-dt/.75), .68*h.level)
    n = e.beats-st["start"]
    side = 1 if n//8%2 else -1
    overturn = s.drops>0 and s.drops%2==0
    rush = min(1.,max(0.,(10-age)/2))
    go = max(rush,s.drive)
    if e.snap:
        st["direction"] *= -1
        st["momentum"] += (.16+.23*go)*side
    st["swell"] += (e.rumble-st["swell"])*(1-np.exp(-dt/.26))
    bass = min(1.,st["swell"])
    st["clock"] += dt*f.knob["current"]*(.115+.18*go+.08*bass)
    t = st["clock"]
    push = st["momentum"]*(1-np.exp(-dt/.33))
    st["momentum"] -= push
    st["roll"] += push + dt*f.knob["current"]*(.042+.12*go)*(-1 if overturn else 1)
    x,y,z = st["x"],st["y"],st["z"]
    front = z>.74
    # The kick lifts the surface on a steep wave. Behind it the reflected
    # light breaks into separate pieces on the floor beams.
    k = st["wave"]
    lift = min(1.,age*1.42)*min(1.,max(0.,(4-age)/2.4))
    water = -.68+.20*np.sin(.78*t)+.34*bass
    water += (.37+.28*go)*np.sin(np.pi*min(1.,k))
    water = water*(1-lift)+.94*lift
    surface = y-water-.11*np.sin(3.1*x+1.8*z-t*2.1)*(.35+go)
    lip = .055+.063*go+.065*bass
    brush(rgb,(abs(surface)<lip) & ((z>0) | st["timber"]),c["water"],(.48+.38*go)*np.where(front,1.,.64))
    brush(rgb,(abs(surface)<.045)&front,c["primrose"],.24+.54*e.thump)
    ripple = np.sin(10*x+6*z-3*t+.64*np.sin(5*z-t))
    brush(rgb,st["floor"] & (ripple>.63) & (z>-.7),c["water"],.24+.54*bass)
    if k<1.3:
        crest = abs(abs(x)+.28*(1-z)-1.22*k)<.21
        brush(rgb,st["floor"] & crest,c["brass"],(.41+.51*go)*min(1.,(1.3-k)*3))
    # Overlapping paintings. Every other sixteen the long frame lies down.
    # The two drops have different axes of rotation and a different catch.
    portrait = (n//16+s.scene)%2
    tilt = .26*np.sin(t*.61)+.12
    angle = st["roll"]+.34*np.sin(t)
    swing = (-.7 if s.scene%3!=1 else .52)*angle+.48*np.cos(.64*t)
    if overturn:
        swing += 1.57+1.35*lift
    cx = .41*np.sin(t*.88)
    cy = .48*np.cos(.69*t)+.29*water
    d = moulding(x,y,z,angle,tilt,cx,cy,1.01,.65+.16*bass)
    q = moulding(x,y,z,swing,-tilt,-cx,-.71*cy,.72+.31*portrait,1.02-.32*portrait)
    meet = (3.35 if overturn else 1.45)
    lock = max(float(f.pad["align"].held),min(1.,max(0.,1.85-abs(age-meet)*1.82)))
    if lock:
        # The two bevels coincide on the outside chord. Look through to the far end.
        d = d*(1-lock)+(st["rim"]-.98)*lock
        q = q*(1-lock)+(st["rim"]-.78)*lock
    width = .064+.035*go+.022*rush
    visible = st["glass"] | ((z<-.75) & (abs(x)<.72) & (rush>.4))
    if lock>.55:
        visible = (abs(z)>.93) & ~st["diag"]
    first = (abs(d)<width) & visible
    second = (abs(q)<width*.94) & visible
    if not s.drops and s.opened<32:
        second &= front & (y>0) & (x*side>0)
    depth = np.where(front,1.,.44+.28*rush).astype('f')
    bright = (.54+.26*go+.19*rush)*depth
    brush(rgb,second,c["oxblood"],bright*1.18)
    brush(rgb,first,c["brass"],bright*.94)
    edge = (first & (d<-.045)) | (second & (q>.055))
    brush(rgb,edge,c["brass"],.36*f.knob["gilt"]*depth)
    # A snare sends the gilding skimming from one side of the painting to the other.
    j = st["strike"]
    if j<1.45:
        slash = x*st["direction"]-.42*y+1.33-2.35*j
        brush(rgb,front & (abs(slash)<.34) & ((abs(d)<.26)|(abs(q)<.26)),
              c["primrose"],(.37+.31*go)*f.knob["gilt"])
    flecks = (st["grain"]>.88)&(abs(surface)<.29)
    brush(rgb,flecks,c["primrose"],min(.8,2*e.air)*f.knob["gilt"])
    if rush:
        # Reflection of the whole window in the flood.
        wake = st["timber"] & (abs(surface+.41)<.23)
        brush(rgb,wake | (front & st["diag"]),c["oxblood"],rush*.85)
    build = .22+.78*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.17*st["image"])
    # The picture lives in the common aperture. If the openings are far
    # apart the nearest fragment of the inner bevel catches the note.
    both = np.maximum(d,q)
    inside = front & (both<.015)
    if np.count_nonzero(inside)<300:
        inside = front & (both<np.min(both[front])+.19)
    picture = inside & (abs(y-(st["pitch"]*1.6-.8))<.52)
    if np.count_nonzero(picture)<150:
        picture = inside & (both>-.21)
    brush(rgb,inside & (both>-.16),c["brass"],(.055+.21*st["image"])*s.hero_light)
    brush(rgb,picture,c["primrose"],st["image"]*s.hero_light)
    brush(rgb,front & first & second,c["primrose"],.48*s.hero_light)
    rgb *= (.21+.79*min(1.,3*f.energy))
