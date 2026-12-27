"""Blue Monday's black disk sleeve. The drum machine indexes a punched strip
spelling BLUE MONDAY in four inks. The synth catches a silver read head in
the slot. At the first drop the disk slides out down the right edge, dragging
its colour key after it. The second pulls two copies out in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Blue Monday - 2016 Remaster", "artist": "New Order", "bpm": 130.27, "seconds": 450}
SWATCHES = {"ochre": "#ff990a", "teal": "#00dfc2", "rose": "#ff2756",
            "grey": "#8098c5", "silver": "#effaff", "oxide": "#1330cc"}
KNOBS = {"notch": Knob(1, .5, 1.35), "feed": Knob(1, .4, 2)}
PADS = {"eject": Pad("fire", "teal"), "flip disk": Pad("toggle", "rose")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Three base-four digits per letter. Separate each word with unprinted stock.
    code = [((ord(ch)-64) >> bit) & 3 if ch != ' ' else 4
            for ch in 'BLUE MONDAY ' for bit in (4, 2, 0)]
    face = np.flatnonzero(z > .79)
    a, b = x[face], y[face]
    # Fold the paper down the posts, measuring from the centre of the top rail.
    u = np.where(abs(a) > abs(b), 2-b, np.where(b > 0, abs(a), 4-abs(a)))
    rails = np.flatnonzero((abs(z) <= .79) & cube.rails)
    rear = np.flatnonzero(cube.posts & (z < 0))
    return dict(score=Score(), hero=Hero("lead", 420, 1100), code=np.array(code),
                face=face, u=u, side=np.sign(a), slots=np.floor(u*3+.5).astype(int),
                local=abs(u*3-np.rint(u*3)), rails=rails, z=z[rails], y=y[rails],
                 rear=rear, height=y[rear], diag=cube.diagonals[face],
                age=20., slap=20., note=9., eject=90., head=2., hand=1,
                step=0, clock=0., start=0, low=0., last=0., peak=.15, page=0)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(age=20., slap=20., note=9., eject=90., step=0, start=0, last=0.,
                  peak=.15, page=0, hero=Hero("lead", 420, 1100))
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    for key in ("age","slap","note","eject","clock"):
        st[key] += dt
    if s.drop or f.pad["eject"].pressed:
        st.update(eject=0., start=e.beats, step=0, page=max(1,s.drops))
        if s.drop and f.track and f.track.phrase:
            st["page"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                             for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-st["start"]
    act, back, swap = n//32%4, n//16%2, n//8%2
    t = st["eject"]
    double = st["page"] >= 2
    out = np.clip((11-t)/3,0.,1.)
    go = max(s.drive, out)
    # Listener's gap would swallow the fastest double strokes of the drum machine.
    low = float(f.audio.bass)
    st["peak"] = max(low, st["peak"]*np.exp(-dt/5))
    hit = e.kick or (low-st["last"] > .22*st["peak"] and low > .43*st["peak"])
    st["last"] = low
    if (hit and st["age"] > .18) or s.drop:
        st["age"] = 0.
        st["step"] += -1 if back ^ f.pad["flip disk"].active else 1
    if e.snap:
        st["slap"] = 0.
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.13))
    bass = min(1.,st["low"])
    punch = np.exp(-st["age"]/.36)
    snap = st["slap"]
    if h.note or (h.on and abs(h.pitch-(st["head"]-.8)/2.4)>.20 and st["note"]>.28):
        st.update(head=.8+2.4*h.pitch, note=0., hand=-st["hand"])
    note = max(h.level, np.exp(-st["note"]/.42))
    # Each pair of side rails is a drive. The bass draws the disk in and
    # out. The snare sends a wide rose shutter from front to back above it.
    i, z = st["rails"], st["z"]
    upper = st["y"] > 0
    d = abs(z-.56+1.14*bass)
    bed = (~upper) & (d < .19+.23*bass+.10*out)
    rgb[i[bed]] = c["oxide"]*(.38+.54*go)
    rim = (~upper) & (d < .068+.12*punch)
    rgb[i[rim]] = c["teal"]*(.25+.68*go)
    cut = upper & (abs(z-.72+2.05*snap)<.32)
    rgb[i[cut]] = c["rose"]*(.45+.55*go)
    hatch = upper & (abs(z*3-np.rint(z*3)) < .095+.10*e.air)
    rgb[i[hatch]] += c["grey"]*(.20+.70*min(1.,e.air*3))*go
    # A reverse impression on the back of the disk.
    i, y = st["rear"], st["height"]
    holes = abs(y*2.6+st["step"]*.25-np.rint(y*2.6+st["step"]*.25)) < .125
    rgb[i[holes]] = c["oxide"]*go*(.43+.36*punch)
    rgb *= s.light
    # Paper apertures. The opening changes from one long slot to pairs of
    # short ones, then a torn diagonal and finally a continuous printed label.
    side, slot, u = st["side"], st["slots"], st["u"]
    rhs = (side>0) ^ bool(swap) ^ f.pad["flip disk"].active
    main = rhs | (double & (t<11))
    window = ((slot + st["step"] + 2*rhs) % 4 < 2)
    if act == 1:
        window = abs(u-2+.75*side*np.sin(st["clock"]*.75))<1.23
    elif act == 2:
        window = (slot+rhs+st["step"])%3 != 0
    elif act == 3:
        window = (u>1) & (u<3.5) if not back else (abs(u-2)>.88)
    opening = main | window
    if go < .36:
        opening = (abs(u-st["head"])<.67) | (main & (slot%3==0))
    # As the sleeve opens the unprinted portion stays black ahead of the head.
    progress = np.where(double & ~rhs,4-u,u)
    sweep = .35+3.3*((t*.5*f.knob["feed"])%1)
    if t < 8:
        opening = np.where(main, progress < sweep+.12, window)
    elif t < 11:
        opening = main | window
    feed = int(np.floor(min(t,11.)*6*f.knob["feed"])) if t<11 else 0
    index = (np.where(rhs,slot,-slot)-st["step"] + 9*act - feed) % len(st["code"])
    inks = np.array([c["ochre"],c["teal"],c["rose"],c["grey"],(0,0,0)],np.float32)
    width = (.264+.061*go+.052*punch+.06*out)*f.knob["notch"]
    exposed = opening & (st["local"] < width)
    idx = st["face"]
    light = (.52+.16*go+.26*punch+.35*out)*np.where(main,1.,.72+.18*out)
    ink = inks[st["code"][index]]
    rgb[idx[exposed]] = ink[exposed]*(light[exposed]*s.light)[:,None]
    # Slap the top shutter out from the centre, clear of the code below.
    shutter = (u<.92) & (abs(u-1.45*snap)<.24)
    rgb[idx[shutter]] = c["rose"]*s.light*(.64+.34*go)
    # One press of the kick stamps the four corner registration marks.
    stamp = ((slot%6)==3) & st["diag"]
    rgb[idx[stamp]] = c["teal"]*(.16+.79*punch)*s.light
    # The head leaves a black moat around a solid silver block on each note.
    centre = st["head"] if t>=8 else sweep
    dist = abs(progress-centre)
    read = (main if t<8 else (side==st["hand"])) & (dist<.36+.08*note)
    rgb[idx[read]] = 0
    read &= dist < .18+.12*note
    rgb[idx[read]] = c["silver"]*(.42+.66*note+.36*out)*s.hero_light
    if t<8:
        # A solid teal leader attached to the silver reader.
        leader = main & (progress<sweep-.36) & (progress>sweep-1.04)
        rgb[idx[leader]] = c["teal"]*s.hero_light
    rgb *= (.18+.82*min(1.,s.togo/8)) * min(1.,.24+3*f.energy)
