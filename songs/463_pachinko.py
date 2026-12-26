"""A pachinko cabinet. Steel shot hops between staggered red pins, one lane
at a time in the breakdown. Every growl prises open the pink catch on the
front. The winning ball lights the centre cup and the roof pays out a
cascade of silver. The second jackpot doubles the rows and reverses the
feed, pouring the winnings back up into the hopper."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dopamine", "artist": "Trex", "bpm": 174.0, "seconds": 267}
SWATCHES = {"pin": "#ef011b", "gate": "#ff0089", "steel": "#94bdcf",
            "glint": "#f7ffff", "oxide": "#920221"}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz01.T
    j = np.flatnonzero(g.post)
    # Alternate inside and outside wires. The offset is half a pin spacing.
    inner = ((abs(g.x[j])+abs(g.z[j]))<1.80).astype(np.float32)
    side = (g.x[j]>0).astype(np.float32)
    back = (g.z[j]<0).astype(np.float32)
    k = np.flatnonzero(cube.rails & (abs(g.z) > abs(g.x)))
    r = np.flatnonzero(cube.rails & (abs(g.x) >= abs(g.z)))
    corner = np.flatnonzero(cube.corners)
    return dict(score=Score(), bass=Hero("bass", 54, 236),
                post=j, row=1-y[j], back=back, side=side, lane=inner, stagger=.5*inner+.25*side,
                tray=k, u=x[k]-.5, top=g.y[k]>0, far=g.z[k]<0,
                feeder=r, depth=1-z[r], high=g.y[r]>0, right=g.x[r]>0,
                corner=corner, diagonal=cube.diagonals[corner], front=g.z[corner]>0,
                above=g.y[corner]>0, east=g.x[corner]>0,
                time=0., strike=5., crack=5., air=0., hat=0., fall=0., catch=0., count=0, tilt=0., payout=99., armed=True, wins=0)


def add(rgb, index, a, col):
    for j in range(3):
        rgb[index,j] += col[j]*a


def render(f,rgb):
    t,c = f.state,f.colour
    if f.discontinuity:
        t.update(time=0., strike=5., crack=5., air=0., hat=0., fall=0., catch=0.,
                 count=0, tilt=0., payout=99., armed=True, wins=0, bass=Hero("bass",54,236))
    h = t["bass"]
    s = t["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    # The fill before the first chorus can trip the bass detector early.
    # Keep the cup shut until the downbeat of a new chorus is audible.
    phrase = f.track.phrase if f.track else None
    t["payout"] += dt
    if phrase and phrase.kind != "chorus":
        t["armed"] = True
    jackpot = s.drop if not phrase else (
        phrase.kind == "chorus" and t["armed"] and f.energy>.12
        and (e.kick or e.beat or s.drop or h.note or e.thump>.6))
    if jackpot:
        t["payout"], t["armed"] = 0., False
        t["wins"] += 1
    t["strike"] = 0. if e.kick or jackpot else t["strike"]+dt
    t["crack"] = 0. if e.snap or jackpot else t["crack"]+dt
    t["time"] += dt
    if jackpot:
        t.update(time=0.,count=0,fall=0.,catch=1.)
    if h.note:
        t["count"] += 1
        t["catch"] = 1.
        t["tilt"] = h.pitch
    t["catch"] *= np.exp(-dt/.44)
    t["hat"] = max(t["hat"]*np.exp(-dt/.18), min(1.,8*(e.air-t["air"])))
    t["air"] = e.air
    win = min(1., max(0., (10-t["payout"])/2))
    drive = max(s.drive,win)
    kick = max(0.,1-t["strike"]/.74)
    snap = max(0.,1-t["crack"]/.68)
    live = min(1., 3.1*f.energy)
    block = int(t["time"]//8)
    act = (block//4)%3
    reverse = t["wins"]>=2 and block%4 in (0,3)
    speed = .24 + drive*(.47+.25*h.level+.22*kick+.14*(block%2))+.37*win
    t["fall"] += dt*speed
    if phrase and phrase.kind in ("down", "intro"):
        drive *= .42
    gain = live*(.16+.84*min(1.,max(0.,s.togo/8)))*(1+.27*win)

    # Pins are fixed, but each impact compresses the whole rack from below.
    # Quantise progress into flights between pins, with gravity on each hop.
    y = t["row"] if not reverse else 1-t["row"]
    n = (5,7,4)[act] + (2 if reverse else 0)
    v = y*n + t["stagger"] + .17*kick*np.square(y)
    pin = abs(v-np.rint(v))
    enabled = (t["back"]==0) | (drive>.6)
    active = (t["side"] == (block%2))
    rack = (pin < .095+.026*drive) * enabled * (.42+.30*drive+.22*active)
    add(rgb,t["post"],rack*(1-.36*t["back"]),c["pin"])
    # A kick launches a hard red ripple out of the cup. The backbeat
    # knocks three adjacent rows out in sequence from the opposite end.
    ripple = abs(1-y-1.44*t["strike"]) < .17+.07*h.level
    knock = abs(y-1.7*t["crack"]) < .25
    add(rgb,t["post"],ripple*kick*drive*(pin<.38),c["pin"])
    add(rgb,t["post"],knock*snap*drive*(pin>.20),c["steel"])
    offset = t["side"]*.39 + t["back"]*.67 + .13*t["lane"]
    step = t["fall"]*n + n*offset
    hop = step-np.floor(step)
    centre = np.floor(step)+hop*hop-.19*np.sin(np.pi*hop)
    repeat = n/(1+(drive>.6)+(win>.1)+(reverse and drive>.5))
    dist = v-centre
    dist -= np.rint(dist/repeat)*repeat
    ball = abs(dist)<(.16+.085*h.level+.07*win)
    lit = enabled & (active | (drive>.4) | (h.level>.57))
    steel = ball*lit*(1-.44*t["back"])
    add(rgb,t["post"],steel,c["glint"])
    add(rgb,t["post"],((dist<-.33)&(dist>-.49))*lit*(.17+.36*win),c["steel"])

    # Feeder slots. Bright bearings fall out of alternating hoppers on
    # the snare. On the second payout they travel up the lower returns.
    d = t["depth"]
    feed = t["high"] ^ reverse
    belt = abs(d-(.89-.77*min(1.,t["crack"]))) < .085+.048*snap
    add(rgb,t["feeder"],feed*belt*drive*(.35+.6*snap),c["steel"])
    tongues = (abs(d-(.18+.23*kick))<.082+.05*win) & ~feed
    add(rgb,t["feeder"],tongues*drive*(.48+.41*kick),c["gate"])
    if win:
        coins = (abs(np.sin(10*d+np.where(t["right"],1.,0.)+t["fall"]*4))<.31)
        add(rgb,t["feeder"],coins*win*.75,c["glint"])

    # The crossed corner laces form mechanical gates. One diagonal opens
    # for each hat. The other half locks shut on the kick or the snare.
    near = t["front"]
    which = t["east"] == (t["count"]%2)
    shutter = np.where(t["above"],snap,kick)
    catch = np.where(t["diagonal"], t["hat"]*(.45+.5*which),shutter)
    add(rgb,t["corner"],catch*drive*(near | (win>.1)),c["gate"])

    u, top, far = t["u"], t["top"] ^ reverse, t["far"]
    rail = np.abs(u)
    # Numbers along the roof tally each low stab. On the payout all the
    # empty cells fill with steel, leaving black dividers between coins.
    tick = (u+.5)*10
    slot = abs(tick-np.rint(tick)) < .25
    paid = (np.rint(tick).astype(int) + (t["count"] if block%2 else -t["count"]))%5
    roof = top & slot & (~far | (drive>.6))
    add(rgb,t["tray"],roof*(paid<2)*(.72-.37*far),c["pin"])
    add(rgb,t["tray"],roof*(paid>=2)*(.14+.43*snap+.55*win)*drive,c["steel"])
    cup = (rail < .07+.19*kick+.09*win) & ~top
    add(rgb,t["tray"],cup*(.33+.57*kick+.31*win)*(~far | (drive>.6)),c["pin"])
    rgb *= gain*s.light

    # Each growl swings a pair of hot pink jaws away from the illuminated
    # centre. Pitch sets the stop, so short and sustained hits read differently.
    gap = .081 + .16*h.level + .11*t["catch"] + .056*t["tilt"]
    jaw = abs(rail-gap) < .058+.04*h.level
    bright = live*s.hero_light*(.33+.67*min(1.,max(0.,s.togo/6)))
    add(rgb,t["tray"],jaw*(~top & ~far)*bright*(.56+.53*h.level+.33*t["catch"]),c["gate"])
    prize = (rail < .046+.061*win) & ~top & ~far
    add(rgb,t["tray"],prize*bright*(.4+.58*t["catch"]+.5*win),c["glint"])
