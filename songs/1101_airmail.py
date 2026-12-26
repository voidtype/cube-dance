"""All the letters that won't fit inside one envelope. A syllable ratchets the
bias-cut edging forward and peels a cream flap away from its corner. In the
break only the hem and the loose flap survive. The breakbeat stamps wax
and shakes out folded sheets of blue, a slit across the roof on the first
drop, twin tears down the sides on the return, then a concertina of paper."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "All of My Love - Technicolour & Komatic Remix", "artist": "LSB", "bpm": 175.0, "seconds": 420}
SWATCHES = {"wax": "#ff0c16", "ink": "#1334ff", "fold": "#499bff", "paper": "#fff0cb"}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz / 1.30).astype(np.float32).T
    # Unroll the four hems into a continuous strip, sheared across the truss.
    rim = np.where(abs(x) > abs(y), np.where(x > 0, 3-y, 7+y),
                   np.where(y > 0, 1+x, 5-x)) + .78*(z-1)
    front = np.flatnonzero(z > .83)
    posts = np.flatnonzero(a.post)
    top = np.flatnonzero((y > .82) & (z > -.82))
    foot = np.flatnonzero((y < -.82) & (z > -.82))
    return dict(hero=Hero("voice", 400, 880), score=Score(), front=front,
                rim=rim[front], posts=posts, top=top, foot=foot, x=x, y=y, z=z,
                diag=cube.diagonals, arm=a.arm,
                step=0., goal=0., k=8., clap=8., wind=0., flap=1, bass=0.,
                seal=0., turn=0, fold=0., heard=9.)


def put(rgb, idx, col, power):
    for j in range(3):
        rgb[idx, j] += col[j] * power


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(k=8., clap=8., step=0., goal=0., wind=0., bass=0., seal=0.,
                  turn=0, fold=0., heard=9., hero=Hero("voice", 400, 880))
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    x, y, z = st["x"], st["y"], st["z"]
    live = min(1., 3.5*f.energy)
    burst = np.clip((12-s.since)/4, 0., 1.)
    go = max(s.drive, burst)
    part = (s.scene + max(0, s.drops-1)) % 4
    answer = (int(s.since if s.drops else e.beats)//8) % 4
    pair = s.drops % 2 == 0 and s.drops > 0
    st["k"] = 0. if e.kick or s.drop else st["k"]+dt
    st["clap"] = 0. if e.snap or s.drop else st["clap"]+dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.22))
    bass = st["bass"]
    st["heard"] += dt
    if h.note:
        st["goal"] += (-1 if answer >= 2 else 1) * (.5 if h.pitch < .52 else 1.)
        st["heard"] = 0.
        st["turn"] += 1
        st["flap"] = (1 if st["turn"] % 4 < 2 else -1) * (-1 if pair else 1)
        st["fold"] = .35 + .9*h.pitch
    st["step"] += (st["goal"]-st["step"])*(1-np.exp(-dt/.105))
    st["seal"] += (h.level-st["seal"])*(1-np.exp(-dt/.45))
    st["wind"] += dt*(.10 + .37*go + .28*bass*go)
    build = .28+.72*min(1., max(0., s.togo/8)) if s.since > 12 else 1.

    # The gummed perimeter, solid colour interrupted by a narrow paper margin.
    i = st["front"]
    p = (st["rim"]*(1.5 if part in (0, 3) else 2.)-st["step"]) % 1
    lip = .19+.13*st["seal"]+.10*go
    on = (st["arm"][i] < .63+.24*go) | (y[i] > .8) | (answer % 2 == 1)
    if s.storm > .66:
        # The torn hem collects at the foot. Leave the posts free for paper.
        on &= (y[i] < -.82) | ((y[i] > .82) & (burst < .1)) | st["diag"][i]
    elif s.calm > 4 or (not s.drops and s.opened < 16):
        on &= (y[i] > .82) | (st["arm"][i] < .30+.28*st["seal"]) | ((y[i] < -.82) & (answer % 2 == 1))
    if s.togo < 8:
        on &= (y[i] > .8) | (st["arm"][i] < s.togo*.09)
    base = on * (.46+.18*go+.17*h.level)
    put(rgb, i, c["wax"], base*(p < lip))
    put(rgb, i, c["ink"], base*((p > .50) & (p < .50+lip)))
    put(rgb, i, c["paper"], base*.83*((p > .44) & (p < .50) | (p > .94)))

    # Bass pushes the packet out from its two bottom gussets. A kick drives
    # a red cancellation stamp from centre to ends, or from the ends inward.
    i = st["foot"]
    d = np.where(z[i] > .82, abs(x[i]), 2-z[i])
    gusset = abs(d-1) < .12+.64*bass
    put(rgb, i, c["ink"], gusset*(.25+.53*bass)*(.48+.52*go))
    k = st["k"]
    mark = d if answer < 2 else abs(d-1)
    if k < 1.45:
        strike = .21+2.05*k-mark
        put(rgb, i, c["wax"], np.clip(1.2-strike, 0, 1)*(strike > 0)*(.32+.66*go))
        put(rgb, i, c["paper"], (abs(strike-.07)<.065)*go*.85)

    # A clap snaps the crease up the roof rails from the slit. Hats pick
    # out just the torn fibres along its edge.
    i = st["top"]
    reach = 1-z[i]+.47*abs(x[i])
    cut = 2.8*st["clap"]+.30-reach
    put(rgb, i, c["fold"], (cut > 0)*np.clip(1.15-cut, 0, 1)*(.26+.66*go)*(1-.70*burst))
    put(rgb, i, c["paper"], (np.abs(cut-.13)<.11)*(.34+.58*go))
    put(rgb, i, c["paper"], st["diag"][i]*e.air*go*.72)

    # Sheets are slices of a rocking concertina, with a bright leading fold.
    # Successive returns fold at the centre, cross or fan in opposite directions.
    i = st["posts"]
    w = st["wind"]
    tilt = .32*np.sin(w*1.8) + .15*(1 if answer % 2 else -1)
    plane = y[i] + tilt*x[i] + .25*z[i]
    if part == 1:
        plane = abs(y[i]-.28*x[i]) * 1.48 + .24*z[i]
    elif part == 2:
        plane = y[i]*np.sign(x[i]) + tilt*z[i]
    elif part == 3:
        plane = y[i]*(1+.37*x[i]*np.cos(w)) - .4*x[i]
    gap = (plane*(1.16 if answer in (1, 2) else .88) + w) % 1
    weight = (.13+.87*go)*np.where(z[i] > 0, 1., .70)
    width = .18+.10*bass+.15*s.storm+.115*burst
    put(rgb, i, c["ink"], weight*((gap < width) & (gap > .055)))
    put(rgb, i, c["fold"], weight*(gap < .07+.065*e.crack))
    if s.storm > .66:
        # The free corners curl around both sides. Turn the page on the bass.
        i = st["foot"] if part in (1, 3) else st["top"]
        curl = (z[i] + .18*x[i] + w*.62) % 1
        wing = (z[i] < .82) & (curl < .27+.19*bass)
        put(rgb, i, c["fold"], wing*(.37+.44*bass))
    if s.since < 10:
        # Tear, then keep the two ragged margins apart for eight beats.
        i = st["front"]
        slit = (1-abs(x[i]) if pair else (x[i]+1)*.5)
        if s.drops > 2:
            slit = abs(x[i])
        torn = (slit < .09+1.5*s.since) & ((y[i] > .83) | ((y[i] < -.83) & pair))
        put(rgb, i, c["ink"], torn*.89*burst)
        put(rgb, i, c["paper"], torn*(abs(slit-1.5*s.since)<.20))
        margin = (z > -.74) & (y > .84) & (abs(x) > .83)
        put(rgb, slice(None), c["ink"], margin*burst*.63)
    rgb *= live*s.light*build*(1-.24*h.shine)*(.85+.30*burst)

    # The voice lifts one broad folded triangle. A blue carbon copy hangs
    # behind it, so even held vowels move the tip of the flap.
    i = st["front"]
    fold = 2-st["flap"]*x[i]-y[i]
    tip = .32+st["fold"]*(.32+.5*st["seal"])+.17*np.sin(w)
    echo = np.exp(-st["heard"]/1.3)
    power = live*s.hero_light*(.52+.48*build)
    put(rgb, i, c["ink"], (abs(fold-tip-.25)<.12)*power*(.38+.52*echo))
    put(rgb, i, c["paper"], ((fold < tip) & (fold > tip*.31))*power*(.29+.51*h.shine+.44*echo))
