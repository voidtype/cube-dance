"""One white headlamp refuses to turn the corner. It slams up a post, shakes
twice and backs away. The bass yanks it sideways at the drop, leaving two
crooked tyre marks behind it. The second skid runs backwards, the last splits
the car into two heading for a collision. The snare stamps a red X at the exit."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fuck That", "artist": "Skrillex", "bpm": 128.0, "seconds": 232}
SWATCHES = {"lamp": "#f5faff", "stop": "#f40802", "rubber": "#b60900", "burn": "#ff4305"}
KNOBS = {"brake": Knob(1., .45, 1.4), "rubber": Knob(1., .4, 1.5)}
PADS = {"swerve": Pad("fire", "lamp"), "split": Pad("toggle", "burn")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    face = cube.posts | cube.corners | (abs(x)<abs(z))
    i = np.flatnonzero(face & (z>0))
    j = np.flatnonzero(~face)
    k = np.flatnonzero(face & (z<0))
    # One unit per edge, clockwise from bottom left. The tyres follow
    # separate rods. Offset them at the switchbacks in the skid.
    X,Y = x[i],y[i]
    u = (np.arctan2(-X,-Y)*(2/np.pi)-.5)%4
    lane = np.where(z[i]>.92,1.,-1.).astype(np.float32)
    bend = u + lane*(.07+.05*np.sin(16*u))
    return dict(score=Score(), hero=Hero("bass", 64, 252), voice=Hero("voice",305,680),
                front=i, u=u, bend=bend, tyre=lane, cross=cube.diagonals[i],
                duct=j, depth=(1-z[j])*.5, side=(x[j]*y[j]>0),
                back=k, backpos=np.where(cube.posts[k], y[k], x[k]),
                kick=8., slap=8., bark=8., rev=8., clock=0., laps=0., way=1,
                skid=.5, speed=0., stamp=1, edge=0, steer=0., split=False, low=0.)


def gap(x):
    return x-4*np.rint(.25*x)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=8., slap=8., bark=8., rev=8., laps=0., speed=0., clock=0.,
                 hero=Hero("bass",64,252), voice=Hero("voice",305,680), low=0., steer=0.)
    h, shout = v["hero"],v["voice"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    shout.hear(f.audio,e,f.dt,s.span)
    if s.drop or f.pad["swerve"].pressed:
        # Count chorus entrances on the deck even after a cue into a later build.
        number = s.drops
        if s.drop and f.track and f.track.phrase and f.track.elapsed is not None:
            phrases = f.track.phrases
            number = max(number, sum(q.kind=="chorus" and (n==0 or phrases[n-1].kind!="chorus")
                                     for n,q in enumerate(phrases)
                                     if q.time<=f.track.elapsed+.25*s.span))
        v["way"] = -1 if number%2 == 0 else 1
        v["speed"],v["laps"],v["skid"] = 1.7, (16. if s.drop else 4.), v["edge"]+.93
        v["split"] = number>=3
        v["clock"] = 0.
    v["clock"] += dt
    v["laps"] = max(0.,v["laps"]-dt)
    skid = v["laps"]>0 or (s.drops>0 and s.storm>.68 and s.drive>.4)
    twin = (v["split"] and skid) ^ f.pad["split"].active
    burst = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,burst)
    v["low"] += (max(h.level,e.rumble)-v["low"])*(1-np.exp(-dt/.16))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    v["bark"] = 0. if shout.note else v["bark"]+dt
    v["rev"] = 0. if h.note else v["rev"]+dt
    if e.snap:
        v["stamp"] *= -1
    if h.note:
        v["steer"] += .09+.24*h.pitch
    lurch = v["steer"]*(1-np.exp(-dt/.09))
    v["steer"] -= lurch
    k, snap = v["kick"],v["slap"]
    thump = max(0.,1.-k/.55)
    rev = np.exp(-v["rev"]/.32)
    bark = np.exp(-v["bark"]/.34)
    power = min(1.,f.energy*3+.14)
    build = .19+.81*min(1.,max(0.,s.togo/8))
    light = power*build*s.light
    burn = light*(.3+.56*go+.28*burst)
    u,i = v["u"],v["front"]
    if skid:
        # Bass stabs tug the wheel. Hand it back on the next straight.
        v["speed"] += (.42+.57*low+.46*thump+.22*(s.scene%2)-v["speed"])*(1-np.exp(-dt/.24))
        v["skid"] = (v["skid"]+v["way"]*(v["speed"]*dt+lurch))%4
        pos = v["skid"]
        way = v["way"]
        v["edge"] = int(pos)
    else:
        # Charge, stop, shake twice, reverse. Hold the last corner through
        # the build so the first sideways move starts against the stop.
        p = v["clock"]%4
        if p<dt and s.drive>.5 and s.togo>8:
            v["edge"] = (0,2,1,0,2,0,3,2)[int(v["clock"]//8)%8]
        t = min(1.,p/1.42)
        rush = 1-(1-t)**2
        if p>2.55:
            rush = (1-min(1.,(p-2.55)/1.45))**1.75
        shake = np.sin(4*np.pi*(p-1.45)) if 1.45<p<2.45 else 0.
        way = 1 if p<2.55 else -1
        pos = v["edge"]+.08+.82*rush+.083*shake*f.knob["brake"]+.045*way*bark
        if s.togo<4:
            pos += (v["edge"]+.94-pos)*(1-max(0.,s.togo/4))
    if not skid and not s.drops and s.opened<12 and s.togo>16:
        # Alone in the dark, before the engine catches.
        rgb[i[abs(gap(u-pos))<.113+.048*bark]] = c["lamp"]*power*s.hero_light
        return
    # Kick throws two diagonal banks of rubber towards the back.
    # On the backbeat the other two return to the crowd.
    j,d = v["duct"],v["depth"]
    bank = v["side"] == (v["stamp"]>0)
    push = abs(d-.06-1.33*k)<.14+.11*low
    pull = abs(1-d-1.68*snap)<.17
    rgb[j[push & (bank | skid)]] += c["burn"]*burn
    rgb[j[pull & ~bank]] += c["stop"]*burn
    if go>.32:
        j,y = v["back"],v["backpos"]
        tyre = abs(abs(y)-(.19+.5*low)) < (.075+.06*rev+.04*burst)
        rgb[j[tyre]] += c["rubber"]*(light*go*(.53+.47*rev))
    # The crossed corner braces are a stop sign. A short strip on
    # each side recoils from the clap, then leaves the X alone.
    stop = np.rint(pos+.32*way)
    away = abs(gap(u-stop))
    cross = (away<.16) & v["cross"]
    stopbar = abs(away-.11-.72*snap)<.14
    rgb[i[cross]] += c["stop"]*(.28+.72*max(bark,e.crack))*light
    rgb[i[stopbar & (away<.85)]] += c["burn"]*burn
    # Carbon tracks remain red behind the hot part of a skid. Each
    # tyre has its own broken tread, with a solid leading section.
    behind = gap(pos-v["bend"])*way
    length = (.52+.75*low+.37*thump+.46*skid)*f.knob["rubber"]
    if twin:
        length *= .69
    tread = (np.cos(24*behind+v["tyre"]*1.5)>-.36) | (behind<.52) | (burst>.7)
    if skid:
        # A skipped patch of rubber on alternating wheels reveals the fishtail.
        tread &= (np.sin(11*behind+2*low)*v["tyre"]<.82) | (behind<.34)
    trail = (behind>.07) & (behind<length) & tread
    hot = trail & (behind<.42+.27*rev)
    rgb[i[trail]] += c["rubber"]*burn
    rgb[i[hot]] += c["burn"]*burn
    # The second car takes the other side of the frame.
    if twin:
        twin_gap = gap(u+pos)*way
        rgb[i[(twin_gap>0)&(twin_gap<length)&(np.cos(16*twin_gap)>-.5)]] += c["burn"]*burn
    lamp = abs(gap(u-pos))<.092+.058*bark+.045*rev
    if twin:
        lamp |= abs(gap(u+pos))<.115
    rgb[i[lamp]] = c["lamp"]*power*s.hero_light*(.81+.33*bark)
    f.light("swerve",c["burn"],.22+.78*rev)
