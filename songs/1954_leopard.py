"""A tawny stole with black rosettes rocks from hip to hip above two red heels.
A rocket climbs, a pair of headlights purrs and a silver comb slicks up the other
post. A flick of Shania's voice dismisses each with a black slash edged in ivory.
All three try at once in the refrain. Leopard spots eat them from the shoulders
down the first time and climb back from the heels the next."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "That Don't Impress Me Much", "artist": "Shania Twain", "bpm": 125.0, "seconds": 218}
SWATCHES = {"suede": "#ff920f", "honey": "#ffcc54", "heel": "#ec0811",
            "chrome": "#51e5d1", "ivory": "#fff5d9", "copper": "#bf3905"}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    axis = np.abs(cube.xyz).argmin(axis=1)
    # Sew the front into one continuous length of spotted fabric.
    front = (z > 0) & (axis != 2)
    v = np.where(axis == 1, 2-y, np.where(y > 0, abs(x), 4-abs(x)))
    u = np.sign(x)*v
    lane = np.where(axis == 1, abs(x), abs(y)) - z
    # Oval spots across the width of the fabric, staggered from strip to strip.
    transverse = lane*1.95
    def group(mask, t, cross):
        return np.flatnonzero(mask), t[mask].astype(np.float32), cross[mask].astype(np.float32)
    sole = (y < 0) & ((axis == 2) | front)
    floor = np.where(axis == 2, 1-z, abs(v-3))
    brim = (y > 0) & ((axis == 2) | front)
    above = np.where(axis == 2, 2-z, v)
    waist = (z < 0) & (axis != 2)
    return dict(h=Hero("voice", 320, 940), score=Score(), shawl=group(front, u, transverse),
                shoes=group(sole, floor, np.sign(x)), hat=group(brim, above, np.sign(x)),
                belt=group(waist, u, np.sign(x)), age=9., step=8., clap=8., sway=0.,
                count=0, kickside=1, pitch=.5, strut=0., wave=9., since=0, low=0.)


def ink(rgb, i, colour, a):
    k = np.flatnonzero(a > .005)
    if len(k):
        w, ids = a[k].astype(np.float32), i[k]
        for j in range(3):
            rgb[ids, j] += w*colour[j]


def inside(d, width):
    return np.clip(.5 + 34*(width-abs(d)), 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["h"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(age=9., step=8., clap=8., sway=0., count=0, kickside=1,
                  pitch=.5, strut=0., wave=9., since=0, low=0.)
    if s.drop:
        st.update(since=e.beats, wave=9.)
    n = e.beats-st["since"]
    turn = (n//16+s.drops) % 3
    pose = 1 if n//8%2 == 0 else -1
    encore = s.drops >= 2
    refrain = np.clip((16-s.since)/3, 0, 1)
    drive = max(s.drive, .66*e.drive, refrain)
    st["sway"] += dt
    st["strut"] += dt*(.045+.13*drive+.09*h.level)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.29))
    bass = st["low"]
    st["age"] += dt
    st["wave"] += dt
    if h.note:
        st["age"], st["pitch"] = 0., h.pitch
        st["count"] += 1
        if st["wave"] > 3 and (h.pitch > .48 or st["count"]%4 == 0):
            st["wave"] = 0.
    if e.kick:
        st["step"], st["kickside"] = 0., -st["kickside"]
    else:
        st["step"] += dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    step, clap, wave = st["step"], st["clap"], st["wave"]
    flick = np.exp(-st["age"]/.34)
    voice = max(flick, h.level)
    sway = np.sin(st["sway"]*np.pi/2)
    live = min(1., f.energy*3.8)
    gain = min(1., .26+.09*max(s.togo, 0.)) if not refrain else 1.
    loud = live*gain*(1+.31*refrain)

    # Oxblood pumps. The heel hits the corner square and rocks onto a pointed toe.
    i, length, foot = st["shoes"]
    travel = .09+.68*min(1., step)**1.6
    which = (foot == st["kickside"])
    pump = inside(length-travel, .32+.09*refrain)*which
    ink(rgb, i, c["heel"], pump*(.54+.46*drive)*np.clip(1.7-step, 0, 1))
    ink(rgb, i, c["honey"], inside(length-travel-.23, .055)*which*max(0., 1-step))
    ink(rgb, i, c["heel"], (length < .22)*(~which)*(.27+.31*drive))

    # The bass pulls the buckles in opposite directions. Alternate low and high belts.
    i, u, sign = st["belt"]
    buckle = abs(u) - (2 + sign*(bass-.5)*1.44 + pose*.25*sway)
    if turn == 2:
        buckle = abs(buckle)-.44
    width = (.14+.18*bass+.11*refrain)*(.55 if turn == 2 else 1.)
    ink(rgb, i, c["copper"], inside(buckle, width)*(.26+.46*drive))
    ink(rgb, i, c["honey"], inside(abs(buckle)-width, .048)*(.17+.52*drive))
    # Snare whips the brim out over the top two bends.
    i, reach, side = st["hat"]
    if clap < 1.5:
        line = reach - (2.65*clap + .25*side*pose)
        ink(rgb, i, c["ivory"], inside(line, .19)*(.33+.51*drive))
        ink(rgb, i, c["heel"], inside(line+.41, .13)*(.42+.39*drive))

    i, u, across = st["shawl"]
    face = u*pose
    # Take turns on the opposite lapel. The comb's teeth fan out, headlights
    # approach each other, the tail of the rocket trails its nose.
    phase = st["sway"]%4/4
    show = 1. if wave > 2.8 else np.clip((wave-1.4)/1.4, 0, 1)
    if wave < 1.4:
        show = np.clip(1.2-wave*1.8, 0, 1)
    for prop in range(3):
        if not refrain and prop != turn:
            continue
        q = (face+2 if prop == 0 else -face+2 if prop == 1 else face) if refrain else face+2
        if prop == 0:
            d = q-(-.87+1.83*phase**1.6)
            silver = inside(d, .16)
            trim = inside(d+.44, .21)*(.4+.6*e.thump)
        elif prop == 1:
            d = abs(q-.15*sway)-(.22+.41*bass)
            silver = inside(d, .145)
            trim = inside(d, .25)-silver
        else:
            d = q-.34*sway
            trim = inside(d,.66)*(across < -.1)
            silver = inside((d+.13)%.26-.13, .062)*inside(d,.62)
        level = (1. if refrain else show) * (.54+.33*drive)
        ink(rgb, i, c["chrome"], trim*level)
        ink(rgb, i, c["ivory"], silver*level)
    rgb *= s.light*loud*(1-.18*voice)

    # Low slung, over one shoulder, then up around the collar. Pull it wider on
    # each syllable. The spots move with the cloth even where it bends.
    anchor = (1.9, 2.63, 1.24)[(n//32)%3] + .40*sway
    centre = pose*(anchor + .36*(st["pitch"]-.5))
    d = (u-centre+4)%8-4
    radius = 1.02+.45*drive+.32*voice
    wrap = inside(d, radius)
    if refrain:
        edge = 4-abs(u) if encore else abs(u)
        curtain = np.clip(1+6*(.5+1.3*s.since-edge+.23*sway), 0, 1)
        # After engulfing them, open a moving slit. On the return, the two
        # shoulders part in opposite directions and reveal matching red linings.
        parted = np.clip((s.since-3)*.76, 0, 1)
        fold = abs(u)-2 if encore else (u+centre+4)%8-4
        slit = inside(fold-.7*sway, .36+.21*voice if encore else .84+.28*voice)
        wrap = np.maximum(wrap, refrain*curtain)*(1-slit*parted*refrain)
    drift = st["strut"] * (-1 if encore else 1)
    a = u-drift+.084*np.sin(4*(u-drift))+.15*across
    ring = np.sqrt(((a+.31)%.62-.31)**2 + (.25*across+.067*np.sin(9*a))**2)
    holes = inside(ring-.145, .078)
    gold = wrap*(1-holes)
    # Part the stole with an ivory fingernail, cutting a black wake through the suitors.
    slash = face+3.52-3.8*wave
    wipe = inside(slash+.37, .43) if wave < 1.8 else 0.
    rgb[i] *= ((1-wrap*.97)*(1-wipe))[:, None]
    bright = live*(.37+.63*gain)*s.hero_light
    ink(rgb, i, c["suede"], gold*(1-wipe)*bright*(.64+.31*voice+.25*refrain))
    ink(rgb, i, c["honey"], inside(ring, .063)*wrap*(1-wipe)*bright*(.56+.4*voice))
    ink(rgb, i, c["ivory"], inside(abs(d)-radius,.068)*bright*(.44+.63*flick))
    # Red lining snaps out below the gold when a heel lands. A snare
    # catches the top hem, including when the scarf covers both shoulders.
    if step < .85:
        lining = inside(abs(u)-3.02-.62*step, .22)*(u*st["kickside"] > 0)
        ink(rgb, i, c["heel"], lining*bright*(1-step)*drive)
    if clap < .78:
        hem = inside(abs(u)-1.75*clap, .13)*wrap
        ink(rgb, i, c["ivory"], hem*bright*(1-clap)*drive)
    if wave < 1.8:
        ink(rgb, i, c["ivory"], inside(slash, .15)*bright*1.15)
