"""A gunmetal silencer screws over the front lintel, a yellow lead note caught
between its threads. Bass squeezes the baffles against one another. The kick
punches a plug up the bore and the snare peels off rings of swarf.
As the last thread bites, the light chokes down to a slit. A black thud.
The lower left corner breaks up into three sprays of yellow-edged shrapnel.
Next time both diagonals break, and fragments fly back to rebuild the tube.
In the break a single loose collar slides back and forth on the screw."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Noisia Remix", "artist": "Moby/Noisia", "bpm": 171.74, "seconds": 303}
SWATCHES = {"metal": "#426085", "steel": "#89b4d1", "acid": "#e4fb00", "burr": "#fbffc0"}
KNOBS = {"thread pitch": Knob(1., .64, 1.65), "pressure": Knob(1., .4, 1.48)}
PADS = {"fracture": Pad("fire", "acid"), "unscrew": Pad("hold", "steel")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    # A U folded down from the front rail. Distance is measured from the muzzle.
    cap = (y > .77) & (z > .78)
    axis = np.abs(cube.xyz).argmin(1)
    rim = np.flatnonzero(cap & (axis != 2))
    thread = np.arctan2(y[rim]-.924, z[rim]-.924).astype(np.float32)/6.283
    side = np.flatnonzero((axis == 1) & ~cap & (z > 0))
    floor = np.flatnonzero((axis != 1) & ~cap & (y < 0) & ((z>.75) | (axis==2)))
    dist = np.where(axis == 0, x, z)
    cracks = []
    for corner in (1, 5, 7, 3):
        d = g.gaps[:,corner].astype(np.float32)
        i = np.flatnonzero(d < 1.09)
        cracks.append((i, d[i], (.78 + .42*g.lane[i]).astype(np.float32), g.grain[i]))
    return dict(score=Score(), hero=Hero("lead", 290, 995), g=g, rim=rim, thread=thread,
                u=(1-x[rim])*.5, side=side, y=y[side]*.5+.5, sign=np.sign(x[side]),
                floor=floor, v=dist[floor], depth=np.where(z>.7, 1., .54).astype(np.float32),
                cracks=cracks, clock=0., turn=0., goal=0., pitch=.5, strike=9.,
                kick=9., snap=9., hit=9., target=0, note=0, origin=0)


def paint(rgb, i, tone, value):
    j = np.flatnonzero(value > .012)
    if j.size:
        rgb[i[j]] += value[j,None]*tone


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    if f.discontinuity:
        st.update(kick=9., snap=9., hit=9., strike=9., goal=0., turn=0., origin=0, note=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    b, e = f.dt/s.span, s.ear
    st["clock"] += b
    for key in ("kick","snap","hit","strike"):
        st[key] += b
    if s.drop:
        st.update(origin=e.beats, hit=0., target=0, turn=0., goal=0.)
    n = e.beats-st["origin"]
    mirror = n//8%2
    act = (n//32)%4
    paired = s.drops >= 2
    blast = min(1., max(0., (10-s.since)/2))
    go = max(s.drive, blast)
    loose = s.calm > 4 and not blast
    tight = max(e.lift, min(1.,s.opened/160)*(.2 if loose else .66))
    if f.pad["unscrew"].held:
        tight = 0.
    if e.kick or s.drop:
        st["kick"] = 0.
        st["goal"] += -1 if f.pad["unscrew"].held else (.5 if act == 1 else 1.)
    if e.snap:
        st["snap"] = 0.
        if st["hit"] > 1.6 and go > .45:
            st["target"] = (st["target"] + (3 if mirror else 1))%4
            st["hit"] = 0.
    if f.pad["fracture"].pressed:
        st.update(hit=0., target=0)
    st["turn"] += (st["goal"]-st["turn"])*(1-np.exp(-b/.22))
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.2 and st["strike"]>.28):
        st.update(strike=0., pitch=h.pitch, note=st["note"]+1)
        st["goal"] += .25*(-1 if mirror else 1)
    bass = min(1., e.rumble*k["pressure"])
    drive = .29+.71*go
    # Vent slots down each post. Under pressure they bunch towards the muzzle
    # and, a phrase later, against the floor on the answering side.
    i, y = st["side"], st["y"]
    flip = (st["sign"]>0) if n//16%2 else (st["sign"]<0)
    if act == 2:
        y = abs(y-.5)*1.85
    u = np.where(flip, 1-y, y)
    q = (u*(2.75+1.25*bass)+.21*st["turn"]+.25*mirror)
    slot = abs(q-np.rint(q))
    walls = (slot < (.115+.069*bass-.052*tight))*st["depth"][i]
    paint(rgb,i,c["metal"],walls*(.69+.50*bass)*(.57+.43*go))
    paint(rgb,i,c["acid"],(slot<.036+.03*bass)*drive*st["depth"][i])
    kick = st["kick"]
    slug = min(1.22, kick*1.46)
    gap = slug-(u if act%2 else y)
    paint(rgb,i,c["steel"],np.clip((.245-abs(gap-.07))*7,0,1)*max(0.,1-kick**2)*drive)
    # Spent rings bounce outwards across the lower rails on the snare.
    i, v = st["floor"], st["v"]
    ring = abs(v) if not mirror else 1-abs(v)
    snap = st["snap"]
    d = abs(ring-1.34*snap)
    power = np.where(st["g"].y[i]<0, 1., .54)*drive*((st['depth'][i]>.75) | ((st['g'].x[i]>0)==bool(mirror)))
    paint(rgb,i,c["acid"],np.clip((.175-d)*11,0,1)*power)
    paint(rgb,i,c["steel"],(abs(d-.31)<.064)*power*(snap<1.))
    scale = 2 if act in (0,3) else 3
    grooves = abs(np.sin(np.pi*(scale*v+.25*st["turn"]+bass*.24)))
    paint(rgb,i,c["metal"],(grooves<.32+.19*bass)*power*(st['depth'][i]>.75)*(.65+.6*bass))
    # Spall tears away at different speeds along each strip. Rear fragments
    # appear as the front ones clear. Second salvo runs backwards on the echo.
    age = st["hit"]
    if age < 2.5:
        targets = [st["target"]]
        if paired and (blast or n//8%2):
            targets.append((st["target"]+2)%4)
        for j, target in enumerate(targets):
            i, dist, speed, chips = st["cracks"][target]
            a = max(0.,age-.09)
            gap = (1-(1-.58*a)**2)*speed - dist
            if j and paired and mirror:
                gap = gap+2*dist-1
            trail = np.clip((.34-gap)*4.6,0,1)*(gap>-.07)*(chips>.25)
            force = min(1.,max(0.,(2.45-age)*.94))*(1 if blast or paired else .82)
            paint(rgb,i,c["acid"],trail*force)
            paint(rgb,i,c["steel"],(abs(gap)<.075)*force)
    if s.since < 1.6:
        # All attention at the point of impact, then uncover the mechanism.
        rgb *= np.clip((s.since-.1)*.7 + 1.4 - 2*st["g"].gaps[:,1], 0, 1)[:,None] if not paired else 1.
    if blast:
        # The torn edges of the bore hang open for two bars.
        i = st["floor"]
        teeth = abs(np.cos(6.28*(st["v"]-.24*st["turn"])))
        paint(rgb,i,c["acid"],(teeth<.54)*blast*.76*min(1.,s.since))
    # Matte threaded jacket, extending left in discrete steps.
    i, u = st["rim"], st["u"]
    end = .48+.43*tight if not blast else .96
    thread = (7/k["thread pitch"])*u-st["thread"]-.32*st["turn"]
    cut = abs(thread-np.rint(thread))
    body = (u<end)*(cut<.31-.13*tight)
    paint(rgb,i,c["steel"],body*(.78-.38*tight))
    paint(rgb,i,c["acid"],(cut<.056)*(u<end)*(.54+.46*bass))
    paint(rgb,i,c["metal"],(u>end+.05)*(cut<.25)*.77)
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/9)))*(1-.22*h.shine)
    # A note knocks the locking collar to a new pitch. It drifts free in the break.
    at = .1+(.78*st["pitch"] if st["note"]%2 else .78*(1-st["pitch"]))
    if loose:
        at = .5+.35*np.sin(st["clock"]*.46)+.1*(st["pitch"]-.5)
    delta = abs(u-at)
    loud = max(np.exp(-st["strike"]/.43),h.level)
    paint(rgb,i,c["acid"],(delta<.092+.065*loud)*s.hero_light*.94*min(1.,.18+s.since))
    paint(rgb,i,c["burr"],(delta<.038+.03*loud)*loud*s.hero_light)
    rgb *= (.21+.79*min(1.,f.energy*3))*min(1.,max(0.,(s.since-.10)*5))
