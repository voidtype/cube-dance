"""A quick-change dancer in tangerine satin on the front post. Snare strokes
pull a silver hoop over her, trading satin for peacock, fringe or spots.
The band stabs open a fan above her head. At the chorus she whips the
costumes sideways every beat, leaving the last two hanging upstage.
On the return she gets a partner doing the changes in reverse."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Fast Soul Music", "artist": "London Elektricity", "bpm": 174.0, "seconds": 382}
SWATCHES = {"satin": "#ff5504", "peacock": "#00cf78", "silver": "#dcf5ff",
            "velvet": "#950538", "brass": "#ffb424"}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    i = np.flatnonzero(a.post)
    # 0 and 1 are the performers, 2 and 3 the two clothes racks.
    who = (x[i] > 0).astype(int) + 2*(z[i] < 0)
    edges = []
    for level in (-1, 1):
        j = np.flatnonzero((y*level > .82) & (z > -.84))
        # Two ways round from a front corner, fixed pleats run across each beam.
        edges.append((j, x[j], z[j], (z[j] > .82), a.lane[j].astype(np.float32)))
    return dict(score=Score(), hero=Hero("stab", 300, 1350), posts=i, who=who,
                up=a.up[i], lane=a.lane[i].astype(np.float32), edges=edges,
                pleat=(a.up[i]*6 + .5*(x[i]+z[i])).astype(np.float32),
                old=3, dress=0, change=8., kick=8., snap=8., spin=0., count=0,
                dancer=0, fan=8., spread=.55, hand=-1, bass=0., history=[2, 1])


def paint(rgb, idx, colour, amount):
    for ch in range(3):
        rgb[idx, ch] += colour[ch]*amount


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(change=8., kick=8., snap=8., spin=0., count=0, fan=8., bass=0.,
                  old=3, dress=0, history=[2, 1], hero=Hero("stab", 300, 1350))
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    live = min(1., f.energy*3.4)
    opening = np.clip((12-s.since)/4, 0., 1.)
    drive = max(s.drive, opening)
    solo = s.opened < 16 and not s.drops and s.togo > 32
    rip = s.storm > .73 or s.since < 16
    duet = s.drops >= 2 and rip
    phrase = int(s.since if s.drops else e.beats)//8
    act = (s.scene+s.drops) % 4
    st["spin"] += dt*(.38+.65*drive)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap or s.drop else st["snap"]+dt
    st["change"] += dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.30))
    st["fan"] += dt
    if h.note:
        st.update(fan=0., spread=.58+1.8*h.pitch, hand=2*st["dancer"]-1)
    if s.drop or ((e.beat if rip else e.snap) and st["change"] > .48):
        st["count"] += 1
        st["history"] = [st["dress"], st["history"][0]]
        st["old"] = st["dress"]
        st["dress"] = 0 if solo and s.opened < 6 else (st["dress"] + (1 if phrase%4 < 2 else -1)) % 4
        if rip or (not solo and drive > .4 and st["count"] % (2 if act%2 else 4) == 0):
            st["dancer"] ^= 1
        st["change"] = 0.

    t, side, b = st["spin"], st["dancer"], st["bass"]
    u, lane, who = st["up"], st["lane"], st["who"]
    i = st["posts"]
    forward = (st["count"]+phrase//2) % 2 == 0
    sweep = u if forward else 1-u
    if duet:
        sweep = np.where(who == side, sweep, 1-sweep)
    hoop = st["change"]*1.64-.08
    across = lane if forward else 1-lane
    new = across < st["change"]*3.4 if rip else sweep < hoop
    dress = np.where(new, st["dress"], st["old"])
    dress = np.where(who == side, dress, (dress + (2 if duet else 1))%4)
    for j in range(2):
        dress[who == 2+j] = st["history"][j]
    # The spare post carries the reflection in sections, like strips of mirror.
    mirror = abs(u-(.51+.31*np.sin(t*1.6))) < .13+.20*b
    if act in (1, 3):
        mirror = abs(u-.5) > .30-.16*b
    amount = np.where(who == side, .87, .77 if duet else mirror*(.13+.52*drive))
    amount = np.where(who >= 2, (.16*drive+.32*rip+.17*opening)*
                      (u > .14+.25*((who+phrase)%2))*(u < .87+.12*b), amount)
    if solo:
        amount[who != side] *= .16
    # The waist stays dark between the bodice and the flared skirt.
    waist = .55+.07*np.sin(t*2)
    hem = (abs(u-waist) > .042) & (u > .12-.10*b) & (u < .9)
    fabric = amount*hem
    glint = np.cos(7*u+6*lane-t*3)
    paint(rgb, i, c["satin"], fabric*(dress == 0)*(.73+.27*glint))
    paint(rgb, i, c["peacock"], fabric*(dress == 1)*(.83-.17*glint))
    tassel = (u+.36*lane+.10*np.sin(t*4+lane*7)) % .33
    paint(rgb, i, c["silver"], fabric*(dress == 2)*(.24+.43*(tassel < .18)))
    spot = (st["pleat"] % 1 < .43)
    paint(rgb, i, c["velvet"], fabric*(dress == 3)*~spot)
    paint(rgb, i, c["brass"], fabric*(dress == 3)*spot)
    if not rip:
        paint(rgb, i, c["silver"], (abs(sweep-hoop)<.092)*np.where(who<2, .87, drive*.47))
    else:
        fringe = abs(u-(.84-1.22*st["snap"]+.15*lane)) < .13
        paint(rgb, i, c["silver"], fringe*.56)

    # Bass swings the skirt out from the active foot. The kick scuffs
    # a pair of bright heel marks back towards her partner.
    j, x, z, face, pleats = st["edges"][0]
    foot = (2*side-1)*x
    dist = np.where(face, 1-foot, 1-z)
    use = face | (foot > 0) | duet
    fullness = .24+1.18*b+.21*np.sin(2.9*t)
    skirt = (dist < fullness)*use*(.38+.32*b)*(.46+.54*drive)
    paint(rgb, j, c["peacock"] if st["dress"]%2 else c["satin"], skirt)
    heel = dist - 2.8*st["kick"]
    paint(rgb, j, c["brass"], (abs(heel)<.34)*use*(.35+.42*drive))
    paint(rgb, j, c["silver"], (abs(heel+.41)<.085)*drive)
    if rip:
        # Second heel, half a step behind. It holds a low bow on the downbeat.
        bow = (abs(x) > .56-.17*b) & face
        paint(rgb, j, c["velvet"], bow*(.60+.24*e.thump)*live)
    # Sleeve flies from shoulder to shoulder, then hangs down the far side.
    j, x, z, face, pleats = st["edges"][1]
    shoulder = (2*side-1)*x
    d = np.where(face, 1+shoulder, 3-z)
    if rip:
        cloth = d-3.8*st["change"]
        paint(rgb, j, c[("satin", "peacock", "silver", "velvet")[st["old"]]],
              (abs(cloth)<.71)*(.70+.25*opening))
        paint(rgb, j, c["silver"], (abs(cloth-.74)<.11)*.66)
    else:
        paint(rgb, j, c["velvet"], (d < .36+1.1*e.crack)*(.35+.61*drive))
    paint(rgb, j, c["brass"], (pleats < .38)*(z < .8)*e.air*drive)
    under = .24+.76*min(1., s.togo/8.) if s.since > 12 else 1.
    rgb *= live*s.light*under*(.84+.16*opening)*(1-.21*h.level)

    # Gilt fan. Each band accent spreads the ribs in order, then holds
    # the outer one until the chord dies.
    dist = np.where(face, 1-x*st["hand"], 1-z)
    breath = np.exp(-max(0., st["fan"]-.36)/.56)
    reach = min(st["spread"], .24+5.5*st["fan"])*(.24+.76*breath)+.28*h.level
    if solo:
        reach *= .62
    if rip:
        mask = (z < .8) & (abs(z-.7+2.1*st["change"]) < .44)
        paint(rgb, j, c["peacock"], mask*.54*live*s.light)
    ribs = ((dist+.10*pleats)*3.2 % 1) < .65
    mask = (face | (x*st["hand"] > 0)) & (dist < reach)
    glow = (.16+.41*h.level+.38*np.exp(-st["fan"]/.62))*live*s.hero_light*(under**.6)
    paint(rgb, j, c["brass"], mask*ribs*glow)
    paint(rgb, j, c["silver"], mask*(dist > reach-.19)*glow)
