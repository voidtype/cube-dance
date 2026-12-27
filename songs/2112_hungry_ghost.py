"""A lilac belly too big for its single thread of a throat. Vocal syllables
roll peaches along the roof. They flare at the tiny mouth and go up in smoke.
The bass drags the belly across the floor, kicks send dimples through it.
At the drop a single bead of jade slips through and fills it from within.
The second time the ghost grows another mouth and drinks from both sides."""
import numpy as np
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": "I Wanna Feel (Radio Edit)", "artist": "Secondcity", "bpm": 122.0, "seconds": 185}
SWATCHES = {"skin": "#b268ff", "bruise": "#5717b5", "peach": "#ff994c", "pit": "#fa2731",
            "ember": "#ff4b08", "jade": "#0cffa6", "dew": "#ceffdd"}


def setup(cube):
    g = Place(cube)
    mouths = []
    for sign in (-1,1):
        # Distance from each lip, unfolded onto the front lintel and side of the roof.
        x = g.x*sign
        lip = np.flatnonzero((g.y > .77) & ~g.post & ((g.z > .77) | (x > .78)))
        r = np.hypot(1-x[lip], 1-g.z[lip])*.5
        post = g.post & (g.z > 0) & (x > 0)
        neck = np.flatnonzero(post)
        bright = g.z[neck] + .36*x[neck]
        line = bright > bright.max()-.055
        mouths.append(((lip, r, g.grain[lip], g.z[lip]>.77),
                       (neck, 1-g.up[neck], line)))
    floor = np.flatnonzero((g.y < -.72) | g.post)
    x,y,z = g.x[floor], g.y[floor], g.z[floor]
    belly = (floor, x, z, g.up[floor], g.arm[floor], g.post[floor])
    sparks = np.flatnonzero((g.y>.77) & (g.z<.64) & ~g.post)
    return dict(voice=Hero("voice",305,840), score=Score(), mouths=mouths, belly=belly,
                sparks=(sparks, g.arm[sparks], g.grain[sparks]), bass=Hero("bass",54,187),
                fruit=[], fires=np.zeros(2), time=0., spring=9., clap=9., count=0, side=0,
                swallow=99., double=False, breath=0.)


def paint(rgb, i, tint, a):
    on = np.flatnonzero(a>.009)
    if on.size:
        p, v = i[on], a[on].astype(np.float32)
        for k in range(3):
            rgb[p,k] += v*tint[k]


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(voice=Hero("voice",305,840), bass=Hero("bass",54,187), fruit=[], spring=9.,
                  clap=9., count=0, side=0, swallow=99., double=False, breath=0.)
        st["fires"].fill(0.)
    h, b = st["voice"], st["bass"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    b.hear(f.audio, e, f.dt, s.span)
    st["time"] += dt
    t = st["time"]
    st["spring"] = 0. if e.kick else st["spring"] + dt
    st["clap"] = 0. if e.snap else st["clap"] + dt
    st["swallow"] += dt
    if s.drop:
        st["swallow"] = 0.
        st["fruit"].clear()
        ph = getattr(f.track, "phrases", ())
        st["double"] = s.drops>=2 or sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                                         and p.time <= (f.track.elapsed or 0)+.3*s.span for j,p in enumerate(ph)) >= 2
        st["side"] = int(st["double"])
    age, double = st["swallow"], st["double"]
    wide = max(0., min(1., (12-age)*.25))
    drive = max(wide, s.drive)
    # Keep the high vocal pickup airy when cueing directly into a build.
    if s.togo<16 and s.since>16:
        drive *= .28+.72*max(0., (s.togo-5)/11)
    live = min(1., .36+3.3*f.energy)
    build = .28+.72*min(1.,max(0.,s.togo/8))
    pair = double and (wide or s.scene%2==0)
    st["fires"] *= np.exp(-dt/.46)
    if h.note:
        st["count"] += 1
        j = st["count"]%2 if pair else st["side"]
        st["fruit"] = st["fruit"][-4:] + [[j, 0., .53+.48*h.pitch]]
    for fruit in st["fruit"]:
        fruit[1] += dt*fruit[2]
        if fruit[1] >= .91:
            st["fires"][fruit[0]] = 1.
    st["fruit"] = [q for q in st["fruit"] if q[1]<.91]
    # A heavy round stomach resting on the bottom rails, outlined on the posts.
    # The skin dents wherever the pressure wave runs through it.
    i, x, z, y, arm, post = st["belly"]
    st["breath"] += (b.level-st["breath"])*(1-np.exp(-dt/.22))
    low = .57*st["breath"] + .43*e.rumble
    spin = -1 if e.beats//16%2 else 1
    swing = (.09+.21*drive)*np.sin(t*np.pi/4*spin)
    radius = .887 + .216*drive + .17*low + .15*wide
    # Squared distance to the shifting centre, flattened onto the wire floor.
    d = (.52*(x-swing)**2 + .51*(z-.41)**2 + 2.58*y)
    r = radius**2 - d
    front = z>.08
    skin = (r>0) & (r<.48+.39*drive)
    wall = (r>=.48+.39*drive)
    k = st["spring"]
    ring = np.abs(d-1.95*k)
    dent = (ring<.12) & (drive>.4)
    jade = wide * min(1., max(0., (age-1.0)*2))
    tone = c["skin"]*(1-jade) + c["jade"]*jade
    paint(rgb, i, tone, skin*~dent*(.43+.24*drive+.25*low+.24*wide))
    belly_tint = c["bruise"]*(1-jade) + c["jade"]*jade
    paint(rgb, i, belly_tint, wall*~dent*(.55+.35*low))
    # An echo of the silhouette on the far posts swells on the bass.
    echo = np.abs(y - .16 - low*.36 - swing*x)
    paint(rgb, i, tone, (echo<.084)*post*~front*drive*.62)
    if jade:
        ripple = np.abs((d-.83*age)%1-.5)
        paint(rgb, i, c["dew"], (ripple<.104)*(r>0)*jade*.58)
    paint(rgb, i, c["dew"], (ring<.24)*~dent*drive*.78)
    if drive>.2:
        ridges = np.abs(arm-.14-.62*low)<.095
        paint(rgb, i, c["skin"], ridges*~post*drive*(.43+.29*front))
    # Claps split a pair of scarlet flames down the cheek opposite the throat.
    for j, ((lip, gap, grain, near), (neck, down, line)) in enumerate(st["mouths"]):
        main = j == st["side"] or pair
        if main:
            fire = st["fires"][j]
            aperture = .085+.06*h.level
            lips = (gap<aperture) & ((gap<.043) | (gap>.078))
            paint(rgb, lip, c["pit"], lips*(.78+.28*fire))
            smoke = np.clip(1-np.abs(gap-.45*(1-fire))/.27,0,1)
            paint(rgb, lip, c["ember"], smoke * fire * (grain>.18)*1.4)
            paint(rgb, neck, c["skin"], line*(down<.94)*(.40+.25*h.shine))
            paint(rgb, neck, c["ember"], (down<.08+.35*fire)*fire*(1-down))
        if main:
            # The last bubbles of breath move up the empty neck between phrases.
            breath = (down*2.2+t*.48)%1
            paint(rgb, neck, c["peach"], (breath<.08)*(.24+.4*h.level))
        if not main or pair:
            cheek = np.abs(down-.36-.08*np.sin(t*1.57))
            slash = np.clip(1-np.abs(cheek-st["clap"]*.52)/.12,0,1)
            paint(rgb, neck, c["peach"], slash*drive*.92)
            # A second curl of the tail spins in as the beat fills out.
            curl = np.sin(down*11 + t*2.35*spin)
            paint(rgb, neck, c["bruise"], (curl>.48) * drive * (.58+.3*low))
    i, r, grit = st["sparks"]
    hat = np.exp(-9*abs(f.audio.beat-.5))*min(1.,3*e.air)
    paint(rgb, i, c["peach"], (np.abs(r-.2-.59*hat)<.14)*(grit>.24)*(.22+.72*hat)*drive)
    rgb *= live*build*s.light*(1-.21*h.shine)
    # Each syllable gets a whole fruit with a red stone, pale skin and one bright cheek.
    for j, p, pace in st["fruit"]:
        i, r, grain, near = st["mouths"][j][0]
        off = r-(.94-p)
        size = .072+.047*(1-p)+.02*h.level
        reach = near | (drive>.55 and e.beats//8%2==1)
        glow = live*s.hero_light*(.65+.35*build)
        paint(rgb, i, c["peach"], ((np.abs(off)<size) & (np.abs(off)>size*.45))*reach*glow)
        paint(rgb, i, c["pit"], (np.abs(off)<size*.49)*reach*glow)
        paint(rgb, i, c["dew"], (np.abs(off+.63*size)<.023)*reach*glow)
    if age<12:
        for j, ((i, r, grain, near), (neck, down, line)) in enumerate(st["mouths"]):
            if j!=st["side"] and not double:
                continue
            fall = age*.76
            trail = fall-down
            bead = np.abs(trail)<.105
            paint(rgb, neck, c["jade"], np.clip(1-trail/.55,0,1)*(trail>0)*1.16)
            paint(rgb, neck, c["dew"], bead*1.18)
            paint(rgb, i, c["jade"], (r<.48)*wide*max(.2,1-age*.66))
            # The neck remains full of rising bubbles for the next two bars.
            bubble = np.abs((down*2.6 + age*.88)%1-.5)
            paint(rgb, neck, c["jade"], (bubble<.13)*wide*.88)
