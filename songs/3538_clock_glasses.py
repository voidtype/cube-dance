"""A psychedelic oil slide. Press a glass down over violet dye and green
oil. A voice opens a clear, silver-edged eye in the oil. Kicks press the
lower lip, claps rock the top glass. The first drop squeezes the slide out
to its rim. The second lifts the glass with the print reversed in twin eyes."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Melted Soul", "artist": "Cha Cha Shaw, Kingdom Come", "bpm": 123.43, "seconds": 145}
SWATCHES = {"dye":"#8911ff", "oil":"#19f397", "edge":"#e875ff", "silver":"#d2ffec"}
KNOBS = {"viscosity":Knob(1,.35,2.), "lens":Knob(1,.55,1.5)}
PADS = {"press":Pad("fire","edge"), "negative":Pad("toggle","oil")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype('f').T
    # The glass bends round the front. Pull the projection back along the
    # side rails, leaving an offset second image on the opposite corners.
    active = np.flatnonzero((z>-.43) | (cube.posts & (x*y<0) & (abs(y)<.55)))
    a,b,r = x[active],y[active],1-z[active]
    face = np.flatnonzero(z>.78)
    return dict(score=Score(),hero=Hero("voice",304,975), active=active, face=face,
                x=a, y=b, depth=r, fx=x[face], fy=y[face],
                fold=a*(2.8+1.6*r)+.7*b, bend=b*(3.1+1.9*r)-.5*a,
                radius=np.hypot(a,b)+.6*r, gain=np.clip(1.1-.54*r,.32,1),
                diag=cube.diagonals[active],clock=0., swirl=0., bass=0., weight=0.,
                slap=9., kick=9., pressure=99., finger=1, eyes=[], start=0,
                note=9., pitch=.5, take=0, hand=1, shift=0.)


def paint(rgb, i, colour, value):
    j = np.flatnonzero(value>.008)
    if j.size:
        at,lit = i[j],value[j].astype(np.float32,copy=False)
        for ch in range(3):
            rgb[at,ch] += colour[ch]*lit


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",304,975),clock=0.,swirl=0.,bass=0.,weight=0.,
                 slap=9.,kick=9.,pressure=99.,finger=1,eyes=[],start=0,
                 note=9.,pitch=.5,take=0,hand=1,shift=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,take=s.drops,eyes=[])
        if f.track and f.track.phrase:
            v["take"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    v["pressure"] = 0. if s.drop or f.pad["press"].pressed else v["pressure"]+dt
    v["slap"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    if e.snap:
        v.update(slap=0.,finger=-v["finger"])
    age, clap, kick = v["pressure"], v["slap"], v["kick"]
    n = e.beats-v["start"]
    mirror, long = n//8%2,n//16%2
    lift = (v["take"]>=2) ^ f.pad["negative"].active
    oil,dye = (c["dye"],c["oil"]) if lift else (c["oil"],c["dye"])
    press = min(1.,max(0.,(10-age)/2))
    go = max(press,s.drive)
    visc = f.knob["viscosity"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/(.18*visc)))
    bass = v["bass"]
    v["weight"] += (go-v["weight"])*(1-np.exp(-dt/.8))
    power = max(v["weight"],press)
    v["clock"] += dt*(.16+.18*power+.18*bass)/visc
    v["swirl"] += dt*(1-2*mirror)*(.14+.44*power+.30*press)/visc
    v["shift"] += (long-v["shift"])*(1-np.exp(-dt/1.3))
    t,w = v["clock"],v["swirl"]
    # As the plates turn, two ink fronts stretch, pinch and fuse. The
    # pressure wave is reversible. A hand rocks one edge on the snare.
    i,x,y,r = v["active"],v["x"],v["y"],v["depth"]
    roll = v["finger"]*np.sin(np.pi*min(1.,clap*1.22))
    throw = min(1.,kick*1.14)
    squeeze = (1-throw)**2
    a = v["fold"] + 1.28*np.sin(v["bend"]*.76+w) + .96*roll*(y+.66)
    b = v["bend"] + (.9+.65*bass)*np.sin(v["fold"]*.8-t) + 1.6*squeeze*(1-y)
    a += v["shift"]*(1.6*y-1.5*x)
    b += v["shift"]*(1.1*x+.73*y)
    field = np.sin(a-t) + .82*np.cos(b+w) + .56*np.sin(.74*a+.83*b+1.65*t)
    thickness = 1.13-.18*power-.14*press+.28*r
    if s.scene%2:
        field = -field
    pool = field-thickness
    bubble = -field-thickness-.14
    film = v["gain"]*(.48+.31*power+.18*press)
    paint(rgb,i,dye,np.clip(pool*3.4,0,1)*film)
    paint(rgb,i,oil,np.clip(bubble*3.4,0,1)*film)
    # Specular lip on just one side of the ink. Empty centre between
    # the two fluids, except at the instant a drum hits the glass.
    paint(rgb,i,c["edge"],(abs(pool-.075)<.103)*film*.88)
    paint(rgb,i,c["silver"],(abs(bubble-.06)<.09)*film*.59)
    if kick<.88:
        swell = abs(y+1.09-.83*throw-.29*abs(x)-.29*r)
        paint(rgb,i,oil,(swell<.21)*v["gain"]*(1-throw)*(.46+.48*go))
    if clap<.82:
        ridge = abs(x*v["finger"]+1-2.8*clap-.4*r)
        paint(rgb,i,c["edge"],(ridge<.36)*(y>.5)*v["gain"]*(1-clap)*(.42+.57*go))
    gleam = min(1.,e.air*4)*max(0.,1-abs(f.audio.beat-.5)*6)
    paint(rgb,i,c["silver"],v["diag"]*(field<0)*gleam*v["gain"])
    if press:
        # The liquid climbs out over the rim, then draws back each pair
        # of beats. The second glass catches the first from the other side.
        sweep = (age%2)*.5
        radius = 1.00+1.33*(1-sweep if lift else sweep)
        shell = abs(v["radius"]-radius)
        paint(rgb,i,c["edge"] if lift else oil,(shell<.145)*press*.76)
        paint(rgb,i,c["silver"],(shell<.057)*press*.54)
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    # Each syllable punches a new hole in the slide. Keep its last position
    # while the singer holds, then leave a contracting caustic behind.
    v["note"] += dt
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.19 and v["note"]>.32) or s.drop:
        v.update(pitch=h.pitch,note=0.,hand=-v["hand"])
        dx,dy = .98*v["hand"],(h.pitch-.48)*1.6
        if long:
            dx,dy = dy,dx
        v["eyes"] = v["eyes"][-1:]+[[dx,dy,0.]]
    j = v["face"]
    for eye in v["eyes"]:
        cx,cy,old = eye
        current = eye is v["eyes"][-1]
        eye[2] += dt if not current or not h.on else 0.
        size = (.47+.19*h.level if current else .45)*f.knob["lens"]
        size *= max(.16,1-old*.39)
        if lift and current:
            d = np.minimum(np.hypot(v["fx"]-cx,v["fy"]-cy),np.hypot(v["fx"]+cx,v["fy"]+cy))
        else:
            d = np.hypot(v["fx"]-cx,v["fy"]-cy)
        strength = max(0.,1-old*.65)*s.hero_light
        rgb[j[d<size+.09]] *= 1-.96*strength
        paint(rgb,j,oil,(abs(d-size)<.112)*strength)
        paint(rgb,j,c["silver"],(abs(d-size)<.062)*strength)
    v["eyes"] = [q for q in v["eyes"] if q[2]<1.5]
    rgb *= min(1.,.14+3.5*f.energy)
