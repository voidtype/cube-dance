"""Years in a cut tree. The bass bends the growth rings, the kick drives
a shock through the roots and the voice cuts a gold-edged scar. A snare
scatters cinders along the cut. Old wounds light together in the first fire,
then green wood grows across them in the second."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Forest Fires (feat. Etherwood)", "artist": "Fred V & Grafix", "bpm": 174.0, "seconds": 206}
SWATCHES = {"sap": "#ff9216", "coals": "#ff2303", "heart": "#ffe593", "spring": "#72ee35", "bark": "#14914d"}


def setup(cube):
    p = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    # The tree lies lengthwise, slightly crooked, through the frame.
    u = x-.25*z+.055*np.sin(8*y+z*4)
    v = y+.18*z+.04*np.sin(11*x-z*3)
    face = np.arctan2(y, x)
    cuts = []
    for a in np.arange(12)*np.pi/6:
        # Width across a radial split, with a small kink in its path.
        along = np.cos(a)*x+np.sin(a)*y
        across = np.sin(a)*x-np.cos(a)*y
        d = np.abs(across+.075*np.sin(7*along+4*z+a)) + 3*np.maximum(0., .68-along)
        cuts.append(d.astype(np.float32))
    return dict(h=Hero("voice", 320, 1120), score=Score(), u=u, v=v, z=z,
                cuts=cuts, grain=p.grain, age=10., snap=10., wound=2, old=5,
                seed=0., pitch=.5, t=0., years=0., first=0, bass=0.,
                roots=np.hypot(x*.72, y+1)+.26*(1-z),
                ridges=.06*np.cos(face*7+2*z)+.04*np.sin(face*11-z),
                near=np.clip(.58+.47*z, .24, 1.))


def paint(rgb, tint, power):
    for i in range(3):
        rgb[:, i] += tint[i]*power


def render(f, rgb):
    w, c = f.state, f.colour
    h = w["h"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        w.update(age=10., snap=10., wound=2, old=5, seed=0., t=0., years=0., first=0, bass=0.)
    if s.drop:
        w.update(first=e.beats, years=0., t=0.)
    n = e.beats-w["first"]
    flip, bend, chapter = n//8 % 2, n//16 % 2, s.scene % 4
    t = w["t"] = w["t"]+dt
    w["age"] = 0. if e.kick or s.drop else w["age"]+dt
    w["snap"] = 0. if e.snap else w["snap"]+dt
    w["bass"] += (min(1., e.rumble)-w["bass"])*(1-np.exp(-dt*6))
    bass = w["bass"]
    heat = min(1., max(0., (11-s.since)/3))
    go = max(s.drive, heat)
    second = s.drops >= 2
    if f.track and f.track.phrase:
        phrases = f.track.phrases
        second |= sum(p.kind == "chorus" and p.time <= f.track.phrase.time and
                      (i == 0 or phrases[i-1].kind != "chorus")
                      for i, p in enumerate(phrases)) >= 2
    alive = min(1., f.energy*3.5)
    if h.note:
        # A pitch chooses an angle in the cut, the opposite bank replies.
        k = int(4.8*h.pitch)
        w["old"], w["wound"] = w["wound"], (k + (1 if w["wound"] >= 6 else 7)) % 12
        w["seed"], w["pitch"] = 1., h.pitch
    w["seed"] *= np.exp(-dt/1.3)
    voice = max(w["seed"], h.level)
    # Eccentric growth, counted outwards from the pith. A scar pushes
    # subsequent years out of true, even after its light has gone.
    cut, old = w["cuts"][w["wound"]], w["cuts"][w["old"]]
    z, near = w["z"], w["near"]
    w["years"] += dt*(.12+.24*go+.55*bass*go)*(-1 if second and bend else 1)
    a = t*np.pi/(8 if chapter in (1, 3) else 16)
    width = .39+.16*go+.13*bass
    x = w["u"]-width*np.cos(a)
    y = w["v"]-width*np.sin(a*(2 if bend else 1))
    r = np.sqrt(x*x+y*y) + w["ridges"] + .13*np.maximum(0., 1.-old*2)
    phase = r*(1.58 if chapter in (0, 3) else 2.36) - w["years"]
    line = np.abs(phase-np.rint(phase))
    annual = np.clip((.091+.021*go+.015*heat-line)*22, 0, 1)
    spring = second or (not s.drops and s.calm > 5)
    # Sections of the rings disappear as the sap recedes in the quiet.
    side = np.clip(.41+.57*z+.17*go, 0, 1)
    bark = annual*side*(.40+.27*go+.25*bass)
    paint(rgb, c["bark" if spring else "coals"], bark)
    paint(rgb, c["spring" if spring else "sap"], bark*np.clip((.065-line)*23, 0, 1)*near)
    # A broad travelling fault up from the roots, then a shower from the
    # last cut on the backbeat. Each shower splits as the crown catches.
    behind = .35+w["age"]*1.8-w["roots"]
    ridge = np.clip((.295-abs(behind-.18))*8, 0, 1)*max(0., 1.-w["age"]*.76)
    paint(rgb, c["sap" if second else "coals"], ridge*go*(.08+.90*near)*(z > -.62))
    age = w["snap"]
    wind = (old if flip else cut) - 1.75*age
    ash = np.clip((.33-np.abs(wind))*6, 0, 1)*np.clip(1.3-age, 0, 1)
    paint(rgb, c["sap"], ash*(.08+.84*(w["grain"]>.59))*go*near)
    if heat:
        # Open all four diagonal scars together and burn away from the seam.
        scar = np.minimum(np.minimum(w["cuts"][1], w["cuts"][5]),
                          np.minimum(w["cuts"][7], w["cuts"][11]))
        rim = np.abs(scar-(.13+.16*np.sin(3*t-z*2)))
        flames = np.clip((.15-rim)*14, 0, 1)
        paint(rgb, c["spring" if second else "sap"], heat*flames*(.56+.37*near)*(z > -.54))
    # Charred negative space around the singer, gold lips either side.
    gap = .06+.21*voice+.1*w["pitch"]
    if second:
        gap *= .38+.62*w["seed"]
    front = np.clip((z+.48)*1.8, 0, 1)
    rgb *= (1.-front*np.clip((gap+.15-cut)*10, 0, 1))[:, None]
    shade = .27+.73*min(1., max(0., s.togo/8))
    rgb *= s.light*shade*alive
    lips = np.clip((.14-abs(cut-gap))*15, 0, 1)
    paint(rgb, c["heart"], lips*front*(.53+.45*voice)*s.hero_light*alive*shade**.5)
