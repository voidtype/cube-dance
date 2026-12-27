"""Memento develops in reverse. A narrow ivory print holds a coral sleeve,
a blue window and a plum silhouette. The tune picks out one detail at a time.
The kick ejects the paper, bass pulls the sleeve and the snare trips the
shutter. A shake restores the colours for two beats before they bleach away.
Later prints come back as negatives, with the head turned the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Memento - dBridge Remix", "artist": "SpectraSoul", "bpm": 170.02, "seconds": 393}
SWATCHES = {"paper": "#ffe7b5", "sleeve": "#ff4c37", "glass": "#0098ac",
            "plum": "#ad2278", "milk": "#ccc6cc", "flare": "#fff3dc"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Separate the outer face of the print from the emulsion behind it.
    front = z > .754
    outline = front & (z > .97) & (np.maximum(np.abs(x),np.abs(y)) > .97) & ~cube.diagonals
    print_id = np.flatnonzero(front & ~outline)
    u = (4/np.pi*np.arctan2(y, x)).astype(np.float32)
    side = np.flatnonzero(np.abs(z)<.755)
    upper = np.flatnonzero((y > .74) & (z > -.72) & ~outline)
    punch = (np.cos(x[upper]*21+z[upper]*11) > -.48)
    corners = np.flatnonzero(front & cube.diagonals)
    return dict(hero=Hero("lead",290,840), score=Score(), x=x, y=y, z=z, g=g,
                print_id=print_id, u=u[print_id], border=np.flatnonzero(outline),
                side=side, upper=upper, punch=punch, corners=corners,
                low=np.flatnonzero((y<-.75) & ~outline & (z>-.6)),
                base=0, kick=9., shutter=9., note=9., sub=0., detail=1., last=-1.,
                flip=1.)


def clip(x):
    return np.clip(x, 0, 1)


def ink(rgb, i, mask, colour):
    for k in range(3):
        rgb[i, k] += mask*colour[k]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(base=0, kick=9., shutter=9., note=9., sub=0., detail=1., last=-1.,
                  flip=1.)
    if s.drop:
        st["base"] = e.beats
    st["sub"] += float((e.rumble-st["sub"])*(1-np.exp(-db*4)))
    for key, hit in (("kick", e.kick), ("shutter", e.snap), ("note", h.note)):
        st[key] = 0. if hit else st[key]+db
    n = e.beats-st["base"]
    strip = n//8%4
    if h.note:
        st["last"] = st["detail"]
        # Four regions of the picture. Repeated notes turn the head.
        pick = min(3, max(0,int(float(h.pitch)*4)))
        pos = (-2.8,-.9,.94,2.78)[pick]
        st["detail"] = -pos if abs(pos-st["last"])<.2 else pos
    if e.kick:
        st["flip"] *= -1.
    x, y, z = st["x"], st["y"], st["z"]
    live = min(1.,f.energy*4)
    a = s.since
    lift = float(clip((11-a)/3))
    go = max(float(s.drive),lift)
    sub = st["sub"]
    neg = (s.drops >= 2) ^ (s.scene%2 == 1)
    # A sharp double shake as the print is snatched out. Fine registration
    # slips on later kicks move the ink relative to the stationary border.
    jolt = float(np.sin(a*6.28)*clip(1-a/2))*.69
    jog = .22*st["flip"]*float(np.exp(-st["kick"]*3))*go
    reverse = -1 if neg else 1
    i = st["print_id"]
    u = st["u"]*reverse + jolt + jog
    # Each sheet loses a dye every eight bars. At a drop all three return
    # and run out in order, leaving blank paper for the last two beats.
    if a < 10:
        dye = [float(clip((end-a)*.8)) for end in (4,6,8)]
        visible = float(clip((8-a)*.7))
    else:
        dye = [float((s.scene+j)%4 < 3-j) for j in range(3)]
        visible = .72+.28*go
    grade = (.66+.21*go+.46*lift)*visible
    milk = c["milk"]*.60
    # Three areas of pigment, separated by empty paper. Shutter movement
    # crops the window. The arm reaches higher with the bass.
    arm = clip((.27+.56*sub-np.abs(u+1.47+.51*sub))*13)
    shutter = float(np.exp(-st["shutter"]*2.6))
    pane = clip((.74-.43*shutter-np.abs(u-.32))*12)
    face = clip((.58-np.abs(u-2.44+.28*float(h.level)))*10)
    profiles = (arm,pane,face)
    dyes = ("glass","plum","sleeve") if neg else ("sleeve","glass","plum")
    for j, mask in enumerate(profiles):
        tone = c[dyes[j]]*dye[j] + milk*(1-dye[j])
        ink(rgb, i, mask*grade, tone)
    # Ivory edges stay thin. The heavier lower margin takes the date stamp.
    b = st["border"]
    edge = .28+.15*go+.21*lift+.15*(y[b]<-.78)
    # The kick bites two thumbprints into opposite margins of the photo.
    # As the paper snaps back each gap gets a thin red registration mark.
    where = x[b] if strip%2 else y[b]
    axis = y[b] if strip%2 else x[b]
    pinch = np.abs(where - axis*st["flip"]*(1.78*min(st["kick"],1.2)-.84))
    press = clip((.42-pinch)*15)*go*float(clip(1.2-st["kick"]))
    ink(rgb,b,edge*(1-press),c["paper"])
    ink(rgb,b,press*(pinch<.085),c[dyes[0]])
    low = st["low"]
    stamp = clip((.14+.29*sub-np.abs(x[low]*reverse+.52*z[low]-.43))*10)
    ink(rgb,low,stamp*(.17+.53*sub)*(.42+.58*go),c[dyes[0]] if a>10 or a<4 else milk)
    # Kick sends the loose print through the four rollers in perspective.
    # Flip feed direction halfway through the phrase.
    t = st["kick"]
    side = st["side"]
    if t < 1.52:
        travel = z[side]*(1 if strip<2 else -1)+.17*st["flip"]*y[side]
        gap = travel - .85 + t*1.46
        paper = clip((.196-np.abs(gap))*19)
        ink(rgb,side,paper*(.15+.71*go),c["paper"])
        ink(rgb,side,clip((.083-np.abs(gap-.43))*14)*go,c[dyes[1]])
    # A split shutter and a row of sprocket holes.
    t = st["shutter"]
    if t < 1.3:
        roof = st["upper"]
        d = np.abs(x[roof]-.27*z[roof]*reverse)
        iris = 1.25*t if strip%2 else 1.25*(1-t)
        aperture = clip((.31-np.abs(d-iris))*13)
        ink(rgb,roof,aperture*st["punch"]*(.14+.78*go),c["flare"])
    if a < 2:
        # Shake the side rails in the colours of the print, then bleach.
        ink(rgb,side,clip((.33-np.abs(z[side]+jolt))*10),c[dyes[2]])
    if lift > 0:
        # Emulsion rolls forward in bands as the picture fades to milk.
        pos = np.cos(6*z[side] + 1.7*a + x[side]*reverse)
        ink(rgb,side,clip((pos-.14)*4)*lift, c["milk"]*.67)
        ink(rgb,st["corners"],lift*.47,c["paper"])
    rgb *= s.light*live*min(1.,.19+.099*max(0.,s.togo))*(1-.21*float(h.level))

    # A pitch-selected detail exposed in ivory, and the ghost left by the
    # preceding note in the complementary negative.
    age = st["note"]
    pulse = float(np.exp(-age*3.4))
    for where, size, tone, power in (
        (st["last"],.34,c[dyes[2]],pulse*.53*go),
        (st["detail"],.41+.29*float(h.level),c["flare"],.22+.9*float(h.level)+.58*pulse)):
        gap = np.abs(u-where)
        mark = clip((size-np.minimum(gap,8-gap))*14)
        ink(rgb,i,mark*power*live*s.hero_light,tone)
