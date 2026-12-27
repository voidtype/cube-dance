"""Two flamingos on the lip of a lagoon. A syllable makes one crane its neck
towards its partner, with a gold bill and one bright eye. Bass ruffles the
flanks, kicks send out rings and claps unfold the wings. They tuck their heads
down in the break. On the drop the bills touch and a blush shoots down both
necks. Next time the pool comes alive with a second pair, dancing upside down.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Do To Me (Extended Mix)", "artist": "Tim Sanders", "bpm": 128.0, "seconds": 204}
SWATCHES = {"rose": "#ff1858", "down": "#ff816b", "bill": "#ffb21a",
            "eye": "#fff4bf", "pool": "#00acaf", "deep": "#005685"}


def setup(cube):
    a = Place(cube)
    x, y, z = a.x, a.y, a.z
    # Arc length from the kiss round either temple, down to the lagoon.
    front = (z > .78) & (cube.posts | (y > .78) | (cube.corners & (y < 0)))
    arc = np.where(cube.posts, 2-y, np.where(y > 0, np.abs(x)+1-y, 3.))
    birds = []
    for right in (False, True):
        i = np.flatnonzero(front & ((x > 0) == right))
        birds.append((i, arc[i], (np.abs(x[i])+z[i] > 1.83), a.lane[i].astype(np.float32)))
    water = np.flatnonzero((cube.rails | cube.corners) & (y < 0))
    depth = np.flatnonzero(cube.rails & (y > 0) & (np.abs(x) > .78) & (np.abs(z)<.78))
    return dict(score=Score(), hero=Hero("voice",310,880), birds=birds, a=a, depth=depth,
                water=water, shore=(1-np.abs(x[water]))+(1-z[water]),
                flanks=np.flatnonzero((z<-.78)&(y>.78)), rear=np.flatnonzero((z<0)&cube.posts), t=0., neck=np.array([1.3,1.6]),
                reach=np.zeros(2), turn=0, kick=9., wing=9., call=9., base=0, low=0.)


def dab(rgb, i, tone, w):
    j = np.flatnonzero(w > .01)
    rgb[i[j]] += tone*w[j,None]


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",310,880), kick=9., wing=9., call=9., base=0, low=0.)
        st["reach"][:] = 0
        st["neck"][:] = 1.5
    a, h = st["a"], st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    st["t"] += dt
    t = st["t"]
    if s.drop:
        st["base"] = e.beats
        st["neck"][:] = .018
    beat = e.beats-st["base"]
    answer = beat//8%2
    duet = (beat//16+s.drops)%2
    mirror = s.drops in (2,4) and s.storm > .48
    kiss = max(0., min(1., (10-s.since)/2))
    go = max(kiss, s.drive)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.14))
    bass = min(1.,st["low"]*1.35)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["wing"] = 0. if e.snap or s.drop else st["wing"]+dt
    k, w = st["kick"], st["wing"]
    st["call"] += dt
    st["reach"] *= np.exp(-dt/.69)
    if h.note:
        st["turn"] ^= 1
        st["call"] = 0.
        st["reach"][st["turn"]] = 1.
    st["reach"][st["turn"]] = max(st["reach"][st["turn"]], h.level*.78)
    pulse = max(0.,1-st["call"]*2.2)
    alive = min(1., .23+3*f.energy)
    build = max(.17,min(1.,s.togo/8))
    # The kick spreads out from two feet. Bass splits the reflection in
    # alternating lengths of jade. In the second chorus the water turns pink.
    i, shore = st["water"], st["shore"]
    pool = (1+a.z[i])*.37+.24
    r = np.abs(shore-2.85*k)
    bars = np.sin(10*shore+2.5*np.sin(1.6*t+a.x[i]*3)+a.lane[i]*3)
    glint = (bars>.25-.58*bass)*pool
    dab(rgb,i,c["deep"],glint*(.45+.46*go))
    dab(rgb,i,c["pool"],(r<.26+.12*go)*pool*(.34+.62*go))
    dab(rgb,i,c["eye"],(r<.055)*pool*.62*go)
    # Wing tips reach past the corner onto the rear beam in staggered pairs.
    j = st["flanks"]
    span = 1-np.abs(a.x[j])
    lift = max(0.,1-w/1.35)
    tips = (span<.29+.52*lift)&(np.sin(21*span-4*lift) > -.42)
    dab(rgb,j,c["rose"],tips*(.20+.31*lift)*go)
    if mirror:
        d = np.abs(np.abs(a.x[i])-st["neck"][(a.x[i]>0).astype(int)])
        mask = (d<.29)&(a.z[i]>.78)
        rgb[i[mask]] *= .14
        dab(rgb,i,c["down"],mask*(.78+.23*kiss))
        dab(rgb,i,c["bill"],(d<.10)*(a.z[i]>.78)*.84)
        j = st["rear"]
        u = np.abs(a.y[j]+.68*np.cos(1.7*t+2*a.x[j]))
        dab(rgb,j,c["rose"],(u<.33+.24*bass)*(.42+.18*kiss))
    # Flight feathers hinge at the shoulder, lift fast and fold slowly.
    i = st["depth"]
    u = (1-a.z[i])*.5
    fan = max(0.,1-w/1.36)
    extent = .18+.29*bass+.36*fan+.23*kiss
    shafts = np.sin(32*u-4*fan+a.lane[i]*2.7)
    dab(rgb,i,c["rose"],(u<extent)*(shafts>-.32)*go*(.36+.52*fan+.18*kiss))
    dab(rgb,i,c["down"],(np.abs(u-(.1+.9*min(1.,2.1*w)))<.15)*fan*go)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3.4)
    dab(rgb,i,c["eye"],(shafts>.64)*(u<extent+.14)*hat*go)
    for side,(i,d,outer,lane) in enumerate(st["birds"]):
        call = st["reach"][side]
        sway = np.sin(t*(.42+.4*go)+np.pi*side*answer)
        rest = 1.48+.29*sway
        high = 1.05+.27*sway-.25*duet-.84*call-.18*h.pitch
        aim = rest+(high-rest)*max(go,call*.68)
        if kiss:
            # The first kiss holds, then the pair bob together or take turns.
            aim = .018 if s.since<1.1 else .08+.54*(.5+.5*np.sin(np.pi*s.since+side*np.pi*mirror))
        st["neck"][side] += (max(.015,aim)-st["neck"][side])*(1-np.exp(-dt/(.11 if call>.7 else .32)))
        tip = st["neck"][side]
        offset = d-tip
        hip = 2.21+.1*sway-.22*e.thump*go
        hipdist = np.abs(d-hip)
        feather = np.sin(26*d+lane*3+6*e.crack)
        body = (hipdist<.21+.23*bass*go+.1*kiss)&(feather<.72)
        leg = (d>hip+.16)&(outer | (go>.46))&(d<2.91)
        neck = (offset>.44)&(d<hip-.08)&(outer | (d<1.21) | (go>.45))
        dab(rgb,i,c["rose"],leg*(.24+.36*go))
        dab(rgb,i,c["rose"],body*(.51+.39*bass*go+.18*kiss))
        dab(rgb,i,c["down"],neck*(.32+.22*go+.28*kiss+.18*call))
        # Three broad quills flick up the front at the clap.
        reach = hip-d
        spread = min(1.,w*4)*fan
        quills = (reach>0)&(reach<1.42*spread)&(np.cos(17*reach-5*spread)>.03)
        dab(rgb,i,c["rose"],quills*go*(.42+.38*fan))
        dab(rgb,i,c["bill"],(np.abs(reach-1.42*spread)<.10)*fan*go*.84)
        if mirror:
            reflection = np.abs(3-d-.82*tip)
            dab(rgb,i,c["pool"],(reflection<.23)*.77)
        # From the meeting point to the water, a single travelling blush.
        if kiss:
            blush = np.abs(d-1.67*(s.since%2))
            dab(rgb,i,c["eye"],(blush<.22)*kiss*.87)
        # Bill tip, black notch, cheek and eye. The answering cheek goes
        # pale on the next syllable even when a line repeats the same pitch.
        power = (.62+.32*call+.24*kiss)*s.hero_light
        cheek = (offset>.19)&(offset<.53+.07*h.level)
        dab(rgb,i,c["bill"],((offset>=-.02)&(offset<.145))*power)
        dab(rgb,i,c["rose"],cheek*power)
        dab(rgb,i,c["eye"],((np.abs(offset-.33)<.052+.09*call) + cheek*pulse*(side==st["turn"])*.68)*power)
    rgb *= alive*build*s.light*(.79+.21*s.storm+.18*kiss)
