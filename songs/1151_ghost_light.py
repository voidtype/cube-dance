"""A bare straw bulb hangs from the middle of the proscenium. Each sung
phrase throws a long blue shadow with a second, late shadow beside it.
The break leaves the bulb and its reflection. At the first drop the empty
spotlight dances a solo, kicking up stage dust, at the second two shadows
wheel apart, bow to the footlights and vanish as the house goes dark."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Love Has Gone", "artist": "Netsky", "bpm": 173.0, "seconds": 251}
SWATCHES = {"bulb": "#ffb83f", "brass": "#c2721c", "dust": "#9accff",
            "shade": "#3843a6", "moon": "#3068d4"}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    lamp = np.flatnonzero((y > .81) & (z > .82))
    floor = np.flatnonzero(y < -.82)
    # Bearings from centre stage, on planes parallel to the proscenium.
    # A turning shutter cuts the beam into an umbra and two penumbras.
    theta = np.arctan2(x, -y)
    deep = .5*(1-z)
    near = np.where(z > .76, 1., .60).astype(np.float32)
    return dict(score=Score(), hero=Hero("voice", 315, 1260), lamp=lamp,
                floor=floor, shade=theta, near=near, deep=deep, x=x, y=y,
                radius=np.hypot(x[lamp], .8*(1-y[lamp])),
                grain=a.grain, post=a.post, veil=((z > .72) | a.post | (abs(z) < .71)), boards=np.hypot(x[floor], .73*(1-z[floor])),
                feather=(.66+.34*np.sin(19*a.lane+8*y)).astype(np.float32),
                foot=9., leap=9., pace=0., target=.82, aim=.82, late=.82,
                side=1, bass=0., step=0, breath=8., still=0., curve=0.)


def spread(rgb, colour, power, where=None):
    ids = np.flatnonzero(power > .008)
    if ids.size:
        v = power[ids].astype(np.float32)
        ix = ids if where is None else where[ids]
        for k in range(3):
            rgb[ix, k] += colour[k]*v


def arc(angle, width):
    # Distance to a ray, with no seam at the top of the frame.
    d = abs(angle)
    return np.clip((width-np.minimum(d, abs(d-2*np.pi)))*11, 0., 1.)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice", 315, 1260), foot=9., leap=9., pace=0., step=0,
                  breath=8., target=.82, bass=0., aim=.82, late=.82, still=0., curve=0.)
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    live = min(1., 3.2*f.energy)
    debut = np.clip((13-s.since)/5, 0., 1.)
    st["still"] += (f.energy-st["still"])*(1-np.exp(-dt/2))
    go = max(s.drive, debut)
    duo = s.drops >= 2
    section = (s.scene+int(duo))%4
    call = int(s.since if s.drops else e.beats)//8 % 4
    st["breath"] += dt
    if e.kick or s.drop:
        st["foot"] = 0.
        st["step"] += 1
    else:
        st["foot"] += dt
    if e.snap or s.drop:
        st["leap"] = 0.
        st["side"] = 1 if (st["step"]+call)%2 else -1
    else:
        st["leap"] += dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.31))
    b = st["bass"]
    st["pace"] += dt*(.14+.52*go+.33*b)
    t = st["pace"]
    if h.note:
        st["breath"] = 0.
        st["target"] = (.58+1.77*h.pitch)*(-1 if st["target"] > 0 else 1)
    st["aim"] += (st["target"]-st["aim"])*(1-np.exp(-dt/.29))
    st["late"] += (st["aim"]-st["late"])*(1-np.exp(-dt/.83))
    st["curve"] += (h.level-st["curve"])*(1-np.exp(-dt/.36))
    voice = st["curve"]
    # In the quiet the shadow follows the singer. When the drums take over
    # it rocks from the hips, wheels over, then doubles back in a low bow.
    if s.drop:
        st["pace"] = t = 0.
    dance = (1.95*np.sin(t*1.45), (t*1.20+np.pi)%(2*np.pi)-np.pi,
             1.23*np.sin(2*t)+.69*np.sin(.53*t), 2.3*np.cos(t*.86))[section]
    turn = .89*go if s.drops else .38*go
    centre = st["aim"]*(1-turn)+dance*turn
    x, y, deep = st["x"], st["y"], st["deep"]
    angle = st["shade"]
    skew = (.43+.29*np.cos(t))*deep
    left = angle-centre+skew
    right = angle+centre-skew
    w = .38+.20*voice+.19*b+.12*debut
    beam = arc(left, w+.16)
    cut = arc(left, w*.52)
    if duo or call in (1, 3):
        beam = np.maximum(beam, arc(right, w+.12))
        cut = np.maximum(cut, arc(right, w*.38))
    # Moonlight interrupted by the moving silhouette. A chalky outer rim.
    ink = beam*(1-cut)*st["near"]*st["veil"]
    edge = ink*(1-arc(left, w+.08)) if not duo else ink
    spread(rgb, c["moon"], ink*(.31+.44*go+.18*debut)*st["feather"])
    spread(rgb, c["dust"], edge*(st["grain"]>.62)*(.27+.42*e.air)*go)
    # On the snare a leaping arc of dust goes up one wing and comes down
    # the other. Its partner jumps a little lower and a little later.
    leap = st["leap"]
    if leap < 1.75:
        way = st["side"]*x
        height = 1.22-3.4*(leap-.72+.28*way-.27*deep)**2
        fog = abs(y-height)
        cloud = np.clip((.36+.14*go-fog)*6, 0, 1)*st["near"]
        cloud *= st["post"] | ((deep < .56) & (abs(x) > .68))
        spread(rgb, c["shade"], cloud*(.29+.57*go))
        spread(rgb, c["dust"], cloud*(st["grain"]>.54)*(.24+.64*go))
    # Low notes widen the pool in two directions. A shoe slaps the boards
    # on the kick, throwing a hard gold ripple out across the blue.
    j = st["floor"]
    r = st["boards"]
    pool = abs(r-.18-.78*b+.20*x[j]*np.sin(t))
    spread(rgb, c["moon"], np.clip((.21+.24*b-pool)*6, 0, 1)*(.30+.44*go), j)
    heel = abs(r-.08-1.92*st["foot"]+.32*x[j]*st["side"])
    spread(rgb, c["bulb"], np.clip((.19-heel)*11, 0, 1)*(.26+.61*go), j)
    spread(rgb, c["brass"], np.clip((.45-r)*3, 0, 1)*(.34+.48*voice), j)
    # On the downbeat the ghost takes both wings in one stride. Sweep
    # through the centre on the return instead of leaping outwards.
    if debut > 0:
        part = abs(y+.22*x*np.cos(2*t))
        height = .5+(.46 if duo else -.46)*np.cos(2.6*t)
        slit = abs(part-height)
        pair = np.clip((.28-slit)*10, 0, 1)*debut*st["near"]*(st["post"] | (abs(x) > .85))
        spread(rgb, c["moon"], pair*.76)
        spread(rgb, c["dust"], pair*(slit < .10)*.47)
    build = .26+.74*min(1., s.togo/8) if s.since > 14 else 1.
    house = min(1., 3.2*st["still"])
    if not s.drops and s.opened < 12 and s.togo > 32:
        rgb *= .23+.77*min(1., s.opened/12)
    rgb *= live*house*build*s.light*(.86+.17*debut)*(1-.21*h.shine)

    # Echo of the previous syllable, sliding out of step with its owner.
    glow = .19+.49*voice+.31*np.exp(-st["breath"]/.65)
    ghost = arc(angle+st["late"]-.62*deep, .23+.36*voice)
    spread(rgb, c["dust"], ghost*glow*(.73+.27*deep)*st["veil"]*s.hero_light*build*live*house)
    # A small constant filament, hot edge and a breathing halo.
    i, d = st["lamp"], st["radius"]
    rgb[i] *= np.clip((d-.29-.17*voice)*5, 0, 1)[:, None]
    halo = np.clip((.40+.42*voice-d)*3, 0, 1)
    spread(rgb, c["brass"], halo*.58*s.hero_light*live, i)
    spread(rgb, c["bulb"], (d < .14+.16*h.level)*(.78+.29*glow)*s.hero_light*live, i)
