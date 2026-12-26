"""A coral kite strains against a single thread over a cobalt shore. Each clear
tone tilts the sail and tugs its bows. The bass rolls up the beach in parallel
breakers. When the low end surges, the string snaps and the kite cartwheels
over the cube, trailing little diamonds. A second kite answers on the return."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sea Air", "artist": "Krakota", "bpm": 174.0, "seconds": 367}
SWATCHES = {"sail": "#ff3453", "silk": "#fff9ed", "deep": "#1239ec",
            "curl": "#00c3eb", "bow": "#ff748c"}


def add(rgb, idx, tint, scale):
    k = np.flatnonzero(scale > .012)
    gain = scale[k].astype(np.float32)
    q = idx[k]
    for j in range(3):
        rgb[q, j] += tint[j]*gain


def setup(cube):
    p = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    sails = []
    for corner in cube.corner_xyz:
        off = np.abs(cube.xyz-corner)/1.3
        r = np.linalg.norm(off, axis=1)
        idx = np.flatnonzero(r < 1.16)
        sails.append((idx, r[idx], off[idx].argmax(1), cube.diagonals[idx]))
    string = np.flatnonzero(p.post & (z>.8) & (np.abs(x)+z>1.9))
    posts = np.flatnonzero(p.post)
    floor = np.flatnonzero((y<-.82) & ~p.post)
    # Two ways to the breakers, one measured across the beach and one straight out.
    coast = np.abs(x[floor]) + 1-z[floor]
    return dict(score=Score(), song=Hero("lead", 325, 1250), x=x, y=y, z=z,
                sails=sails, string=string, post=posts, floor=floor, coast=coast,
                spray=p.grain[posts], time=0., roll=0., wind=0., tilt=0.,
                recent=0., bed=0., release=999., flights=0, kick=9., snap=9.,
                heel=1, cross=1, tug=8., turns=0, last=0., strength=0.)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["song"]
    s = st["score"].follow(f, h)
    e = s.ear
    bpm = f.audio.bpm or SONG["bpm"]
    if bpm < 115:
        bpm *= 2
    dt = f.dt*bpm/60
    if f.discontinuity:
        st.update(time=0., release=999., flights=0, kick=9., snap=9., recent=0.,
                  bed=0., wind=0., tug=8., turns=0, last=0., strength=0.)
    st["time"] += dt
    t = st["time"]
    # There is no phrase grid. Compare a short crest with the preceding swell
    # so the quiet introduction doesn't open the sail at full size.
    wave = f.audio.wave
    if wave is not None and len(wave) >= 64:
        summed = np.cumsum(np.mean(wave, axis=1))
        n = len(wave)//16
        power = float(np.sqrt(np.mean(np.square((summed[n:]-summed[:-n])/n))))
    else:
        power = .17*e.rumble
    st["recent"] += (power-st["recent"])*(1-np.exp(-dt/.46))
    now = st["recent"]
    st["bed"] += (now-st["bed"])*(1-np.exp(-dt/min(21., max(t*.36, 1.))))
    heavy = min(1., max(0., (now-.043)*8.8))
    st["strength"] += (heavy-st["strength"])*(1-np.exp(-dt/1.8))
    surge = now > max(.077, 1.55*st["bed"]) and e.rumble>.24
    st["release"] += dt
    if st["release"] > 40 and (s.drop or (t>13 and surge)):
        st["release"] = 0.
        st["flights"] += 1
        st["kick"] = st["snap"] = 0.
    age = st["release"]
    gust = min(1., max(0., (13-age)/4))
    drive = max(gust, .87*st["strength"]+.13*s.drive)
    act = int((age if st["flights"] else t)//8)
    if e.kick:
        st["kick"], st["heel"] = 0., -st["heel"]
    if e.snap:
        st["snap"], st["cross"] = 0., -st["cross"]
    if h.note:
        st["tug"] = 0.
        st["turns"] += 1
        st["last"] = h.pitch
    for k in ("kick", "snap", "tug"):
        st[k] += dt
    st["tilt"] += (st["last"]-st["tilt"])*(1-np.exp(-dt/.32))
    st["roll"] += dt*(.15+.28*drive+.35*e.rumble)
    st["wind"] += dt*(.32+.42*e.air+.64*drive)
    x, y, z = st["x"], st["y"], st["z"]
    floor, post = st["floor"], st["post"]

    # Tide lines bend around the front corners and run back out to sea.
    sea = 1-z[floor] + (.44 if act%4<2 else -.44)*x[floor]
    phase = sea+.22*np.sin(4*x[floor]+st["wind"])+st["roll"]
    ridge = np.sin(4.4*phase)
    swell = .36+.48*e.rumble+.16*gust
    add(rgb, floor, c["deep"], (ridge > .59-.25*drive)*swell)
    add(rgb, floor, c["curl"], (ridge>.86)*(.31+.52*drive))
    k = st["kick"]
    crest = st["coast"] - (.14+2.36*k) + .23*x[floor]*st["heel"]
    add(rgb, floor, c["silk"], np.clip(1.4-3.6*np.abs(crest),0,1)*(.3+.54*drive))
    # Snare throws a fan of spray higher on alternating sides. The return wave
    # on the uprights is displaced vertically by the live bass.
    u = 1+y[post]
    shift = np.sin(2.4*x[post]+1.4*z[post]+st["roll"]*1.8)
    tide = .13+.39*e.rumble+.20*shift+.31*drive
    add(rgb, post, c["deep"], ((u<tide) & (u>tide-.49))*(.42+.38*drive))
    add(rgb, post, c["curl"], (np.abs(u-tide)<.14)*swell)
    a = st["snap"]
    if a<1.55:
        spray = a*(2.6+st["spray"]*1.5)-1.8*a*a
        plume = (np.abs(u-spray)<.22) & (st["spray"]>.28)
        add(rgb, post, c["silk"], plume*(.36+.48*drive)*np.where(x[post]*st["cross"]>0,1.,.46))
    # The line winds down when the kite breaks loose.
    line = st["string"]
    anchor = 3 if st["flights"] and act%4==2 else 7
    line = line[(x[line]>0)==(anchor==7)]
    length = max(0., 2.-3*age) if age < 4 else 2.*(1.-drive)
    add(rgb, line, c["silk"], (1+y[line]<length)*(.42+.21*h.level))
    rgb *= (.43+.53*drive+.18*gust)*(1-.23*h.level)*s.light

    # Coral panels, a bright diagonal spar and a pair of bows down each arm.
    # Each flight visits the front every other turn. The far corner carries
    # a smaller reflection while the first one keeps its place in the wind.
    flight = (7, 3, 2, 3, 1, 5, 4, 5, 7, 6, 7, 3, 1, 0, 1, 5)
    free = gust > 0 or (drive>.44 and act%4 in (1, 3))
    step = int(age*1.5) if gust else st["turns"]//2
    home = flight[step%16] if free else anchor
    pull = np.exp(-st["tug"]*2.7)
    wind = st["wind"]
    def kite(loc, size, gain, rotation):
        idx, r, arm, diag = st["sails"][loc]
        radius = size*(.66+.19*np.sin(rotation+arm*2.094)+.2*pull+.11*st["tilt"])
        edge = np.abs(r-radius)
        canvas = (r<radius) & (r>.18) & (edge>.085)
        spar = (edge<.105) | (diag & (r<radius))
        add(rgb, idx, c["sail"], canvas*gain*(.84+.29*h.level))
        add(rgb, idx, c["silk"], spar*gain*(.61+.37*pull))
        add(rgb, idx, c["bow"], (np.abs(r-radius-.27)<.065)*gain)
    angle = wind+st["tilt"]*3.14
    strength = (.56+.29*h.level+.21*drive+.17*gust)*s.hero_light
    kite(home | 1, 1., strength, angle)
    if free:
        kite(flight[(step-1)%16], .68, strength*.63, -angle)
        kite(home & 6, .76, strength*.68, angle+2.)
    if gust or (st["flights"]>=2 and drive>.45 and act%4==2):
        kite((home | 1)^6, .94, .88*strength, -angle)
    # The last sound leaves a still kite in the air over the dark water.
    rgb *= .52+.48*min(1., 4*f.energy)
