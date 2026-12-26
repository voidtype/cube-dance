"""Two offset screens in a psytrance shop window. Their long hot pink and
violet slits slip across each other in short bass steps. Each squelch punches
a mint cutout where they cross. The beat drops out leaving one floating print.
On the drops it folds around the corners, turns inside out, then doubles."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sex Style", "artist": "Astrix", "bpm": 143.0, "seconds": 410}
SWATCHES = {"ink": "#ff008b", "shadow": "#7300ee", "mint": "#03ffba",
            "foil": "#c6ffeb"}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    return dict(hero=Hero("lead", 362, 1090), score=Score(),
                post=np.flatnonzero(cube.posts), trim=np.flatnonzero(cube.corners),
                hem=np.flatnonzero(cube.rails & (y<0)), rack=np.flatnonzero(cube.rails & (y>0)),
                x=x, y=y, z=z, diag=cube.diagonals, outer=(np.abs(x)+np.abs(z)>1.85),
                flat=np.where(np.abs(x)<np.abs(z), x, z).astype(np.float32),
                depth=np.where(z>.68, 1., .27).astype(np.float32),
                time=0., offset=0., contact=.0, pulse=9., slap=9., note=9.,
                pitch=.5, change=0, flip=1, start=0, drop=0, step=-1, low=0.)


def stamp(rgb, i, c, a):
    j = np.flatnonzero(a>.012)
    if j.size:
        rgb[i[j]] += c*a[j, None]


def stripe(u, half):
    # Width of an aperture in a repeating screen
    return np.clip((half-np.abs(u-np.rint(u)))*32+.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(time=0., offset=0., contact=0., pulse=9., slap=9., note=9., change=0,
                  start=0, drop=0, step=-1, low=0., hero=Hero("lead",362,1090))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        st.update(start=e.beats, offset=0., drop=s.drops)
        if f.track and f.track.phrase:
            st["drop"] = sum(p.kind == "chorus" and (not n or f.track.phrases[n-1].kind != "chorus")
                             for n,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    count = e.beats-st["start"]
    mirror = count//8 % 2
    folded = count//16 % 2
    act = (s.scene+st["drop"])%4
    fan = min(1., max(0., (10-s.since)/2))
    go = max(s.drive, fan)
    st["time"] += dt
    t = st["time"]
    st["note"] += dt
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.18 and st["note"]>.31):
        st.update(pitch=h.pitch, note=0., change=st["change"]+1)
    pitch = st["pitch"]
    st["pulse"] = 0. if e.kick or s.drop else st["pulse"]+dt
    st["slap"] = 0. if e.snap else st["slap"]+dt
    if e.snap:
        st["flip"] *= -1
    # Three spaces between kicks. Sample the weight of the bass in each
    # space and ratchet a screen by that amount. No motion on an empty slot.
    phase = f.audio.beat
    if not getattr(f.audio, "beat_confidence", 0.) > .4:
        phase = st["pulse"]%1
    slot = int(4*phase)
    low = min(1., max(f.audio.bass, e.rumble))
    if slot != st["step"]:
        st["step"] = slot
        if slot and low > .16:
            st["offset"] += (-1 if mirror else 1)*(.07+.18*low)*go
    st["low"] += (low-st["low"])*(1-np.exp(-dt/.09))
    st["contact"] += (st["offset"]-st["contact"])*(1-np.exp(-dt/.06))
    slide, low = st["contact"], st["low"]
    k, snap = st["pulse"], st["slap"]
    drift = .24*np.sin(.78*t)
    # Silk in two different thread counts. The rear copy is offset by
    # half a slit, so even a narrow crossing has a visible dark surround.
    i = st["post"]
    y, x, z = st["y"][i], st["x"][i], st["z"][i]
    u = y*np.where((x>0) & (mirror == 1), -1., 1.)
    if folded:
        u = np.abs(u)-.36
    lean = .12*x + .16*st["outer"][i]
    a = (1.48+.46*(act in (0,3)))*u+lean+drift+slide
    b = (1.04+.54*(act in (2,3)))*u-lean+drift-slide+(z<0)*.5
    silk = stripe(a, .082+.052*low)
    lining = stripe(b, .096)
    # A new note locks a broad lens to one of the bands. On alternate
    # calls its far end pivots to the opposite height on the other post.
    at = (round(6*pitch)-3)*.21
    if st["change"]%2:
        at = at*np.sign(x)
    opening = np.abs(y-at-.09*np.sin(t*1.32))
    lens = np.clip((.195+.09*h.level-opening)*28,0,1)
    voice = max(h.level, np.exp(-st["note"]/.52))
    weight = (.14+.86*go)*st["depth"][i]
    if not st["drop"] and s.opened < 32:
        weight *= np.where(z > 0, 1., .15)
    stamp(rgb,i,c["ink"], silk*weight*(1-.79*lens*voice))
    stamp(rgb,i,c["shadow"], lining*(1-silk)*weight*.74*(opening>.30))
    stamp(rgb,i,c["mint"], silk*lining*weight*.72)

    # Kick slams two solid plates in from the ends of the bottom rails.
    # The second pair open a black slit in the middle as they retreat.
    i = st["hem"]
    d = st["flat"][i]
    radius = np.abs(d) if act != 3 else np.abs(d+.27*np.sign(st["z"][i]))
    piston = .76-.76*min(1., 1.9*k)
    kick = (np.abs(radius-piston)<.16)*(k<.82)*min(1.,max(0.,(.82-k)*4))
    echo = stripe((1.7+folded*.58)*d+slide, .10)
    stamp(rgb,i,c["ink"], kick*(.19+.81*go)*np.where((st['z'][i]>0) | folded, 1., .09))
    stamp(rgb,i,c["shadow"], echo*(.20+.76*low)*(.12+.88*go)*np.where((st['z'][i]>0) | (mirror == 0), 1., .10))
    stamp(rgb,i,c["mint"], (np.abs(radius-piston)<.061)*kick*go)

    # A clap shears the top print in opposite directions. Offbeat hats
    # expose little cuts in the black between teeth, on the depth rails.
    i = st["rack"]
    d = st["flat"][i]
    scissor = (d*st["flip"] if not folded else np.abs(d)*2-1)
    gap = scissor + .54 - min(1.,snap*1.7)*1.48
    cut = np.clip((.30-np.abs(gap))*35,0,1)*max(0.,1-snap)
    hat = max(0.,1-abs(phase-.51)*5)*min(1.,3.4*e.air)
    teeth = stripe(d*(3 if mirror else 4)+.5*folded,.132)
    stamp(rgb,i,c["ink"], cut*(.25+.75*go)*np.where((st['z'][i]>0) | mirror,1.,.08))
    stamp(rgb,i,c["foil"], teeth*hat*(1-.66*cut)*.85)
    stamp(rgb,i,c["shadow"], stripe(d+.35*slide,.085)*(.11+.61*go)*(st['z'][i]>.3))

    # Fold the two screens round the cube on the downbeat. Only one
    # diagonal pair of corners prints in full at a time.
    i = st["trim"]
    diagonal = (st["x"][i]>0) ^ (st["y"][i]>0)
    select = diagonal == bool((count//2+st["drop"])%2)
    stamp(rgb,i,c["ink"], select*st["diag"][i]*(.22+.54*low)*go*(st['z'][i]>0))
    if fan:
        stamp(rgb,i,c["mint"], (~select)*(~st['diag'][i])*fan*(st['z'][i]>0)*.73)
        i = st["rack"] if st["drop"]%2 else st["hem"]
        stamp(rgb,i,c["mint"], stripe(st["flat"][i]*1.52-slide,.17)*fan*.85)
    rgb *= s.light*(.18+.82*max(0.,min(1.,s.togo/8)))
    i = st["post"]
    bright = (z>0)*s.hero_light
    stamp(rgb,i,c["mint"], lens*(.42+.58*voice)*bright)
    stamp(rgb,i,c["foil"], (opening<.09)*voice*bright)
    rgb *= min(1.,.15+f.energy*3)
