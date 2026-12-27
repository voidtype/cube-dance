"""Electronica. A soldering iron walks the terminals of a dark green board.
On each note a silver bead melts into its copper ring and a grey curl lifts.
One last gap holds the board dead until the drop. The joint closes and the
current divides at right angles, striking four red seven-segment tubes.
The kick carries the count, the snare latches it and the bass heats the
filaments. On the return the counter borrows backwards from 9999.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Electronica", "artist": "Eastcolors", "bpm": 170.0, "seconds": 321}
SWATCHES = {"board": "#00884c", "copper": "#e77329", "tip": "#ff4000",
            "tin": "#e7f8ff", "tube": "#ff0810", "smoke": "#8599b3"}
KNOBS = {"solder": Knob(1., .52, 1.7), "heater": Knob(1., .3, 1.45)}
PADS = {"bridge": Pad("fire", "tin"), "borrow": Pad("toggle", "tube")}
# a b c d e f g, from the top clockwise then the middle crossbar
DIGITS = np.array([0x3f,0x06,0x5b,0x4f,0x66,0x6d,0x7d,0x07,0x7f,0x6f])


def setup(cube):
    x, y, z = cube.xyz.T
    post = np.flatnonzero(cube.posts)
    a, b, d = x[post], y[post], z[post]
    # From the crowd, each pair of parallel rods makes one vertical stroke.
    right = (a>0) == (abs(a)>1.27)
    seg = np.where(b>0, np.where(right,1,5), np.where(right,2,4))
    seg = np.where(abs(b)<.073, 6, np.where(abs(b)>.425, np.where(b>0,0,3), seg))
    bar = (abs(b)<.073) | ((abs(b)>.425) & (abs(b)<.565))
    stem = (abs(b)>.095) & (abs(b)<.408) & (abs(d)>1.27)
    tube = (d<0)*2+(a<0).astype(int)
    rack = np.flatnonzero(cube.rails & ((z>0) | (abs(x)>1.05)))
    direct = z[rack]>1.05
    upper = y[rack]>0
    u = np.where(direct,x[rack],z[rack])
    track = (u+1.3)/2.6
    pad = (track*6).astype(int).clip(0,5)
    local = track*6-pad.astype(np.float32)-.5
    strip = upper*3+np.where(direct,0,1+(x[rack]>0))
    outer = (abs(cube.xyz[rack])>1.27).sum(1)
    front = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(), hero=Hero("lead",330,1000), post=post, tube=tube,
                bit=1<<seg, bar=bar, mask=stem | bar,
                high=b, frontrod=abs(d)>1.27, rack=rack, direct=direct, upper=upper,
                track=track, pad=pad, local=local, copper=outer==2,
                terminal=pad+6*strip, front=front, diag=cube.diagonals[front],
                order=(x[front]>0).astype(int)+2*(y[front]>0),
                fill=np.zeros(36,np.float32), last=19, stroke=0, count=0, hold=0,
                spark=99., snap=9., kick=9., note=9., tone=.5, t=0., start=0,
                back=False, low=0., live=0., contact=0, armed=False)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",330,1000), last=19, stroke=0, count=0, hold=0, spark=99.,
                 snap=9., kick=9., note=9., t=0., start=0, back=False, low=0., live=0., contact=0, armed=False)
        v["fill"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    v["spark"] += b
    v["note"] += b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.15))
    if s.drop or f.pad["bridge"].pressed:
        v.update(spark=0., kick=0., start=e.beats, count=0, hold=0, last=2, note=0.,
                 back=s.drops>=2, live=1., armed=True)
        if s.drop and f.track and f.track.phrase:
            v["back"] = any(p.kind=="chorus" and p.time<f.track.phrase.time for p in f.track.phrases)
        v["fill"][2] = 1.
    n, t = e.beats-v["start"], v["t"]
    k, snap, age, bass = v["kick"], v["snap"], v["spark"], v["low"]
    fan = min(1.,max(0.,(10-age)/2))
    go = max(fan,s.drive)
    swap, cross, scene = n//8%2, n//16%2, s.scene%3
    reverse = v["back"] ^ f.pad["borrow"].active
    build = max(0.,1-s.togo/16)
    v["live"] += (max(fan,go*s.storm)-v["live"])*(1-np.exp(-b/1.6))
    power = v["live"] if v["armed"] else 0.
    if e.kick and age>.25:
        v["count"] += (1, 11, 101)[scene] if not cross else 10
    if e.snap:
        v["hold"] = v["count"]
        v["contact"] = (v["contact"]+1)%4
    # Work alternately from each end, skipping the open circuit at pad 2.
    v["fill"] *= np.exp(-b/(10+14*build))
    if h.note or (h.on and abs(h.pitch-v["tone"])>.18 and v["note"]>.26):
        v["note"], v["tone"] = 0., h.pitch
        if age>.6:
            v["stroke"] += 1
            p = (1,4,0,3,5)[v["stroke"]%5]
            v["last"] = p+18*((v["stroke"]+swap)%2)
        v["fill"][v["last"]] = 1.
    if build>.61 and age>12:
        v["last"] = 2
    if s.togo<8 and age>12:
        v["fill"][2] = 0.
    note = v["note"]
    shine = max(h.level*.71, np.exp(-note/.42))

    # The board has a narrow unbroken trace, with drilled holes on either
    # side. A bass hit fattens the annulus without filling its centre.
    i, u, local = v["rack"], v["track"], v["local"]
    top, face, pad = v["upper"], v["direct"], v["terminal"]
    wire = v["copper"]
    ring = (abs(local)>.15) & (abs(local)<.23+.12*bass)
    board = wire & (abs(local)>.29)
    near = face | ((u>.62) & wire)
    track = c["board"]*(board*(.54+.45*go))[:,None]
    track += c["copper"]*(ring*near*(.51+.39*go))[:,None]
    tin = v["fill"][pad]
    bead = (abs(local)<.112*f.knob["solder"])*tin
    track += c["tin"]*(bead*(.35+.28*shine))[:,None]
    # Wipe the tip on the offbeat. A kick charges the bottom conductor
    # in both directions. A snare discharges across the top to the return.
    hat = max(0.,1-abs(f.audio.beat-.5)*6)*e.air
    wipe = (abs(local)<.12) & ~face & top
    track += c["smoke"]*(wipe*hat)[:,None]
    kick = (abs(abs(u-.5)-min(.43,k*.62))<.112)*max(0.,1-k)
    clap = abs((u if swap else 1-u)-snap*1.38)<.17
    track += c["tip"]*(kick*~top*go)[:,None]
    track += c["tin"]*(clap*top*go*max(0.,.78-snap))[:,None]
    # Propagation time from the last joint. On the second drop discharge
    # the far terminals first and meet at the centre.
    path = np.where(face, abs(u-.43), .4+1-u)
    path = np.where(top,1.85-path,path)
    if reverse:
        path = 1.85-path
    wave = age*1.7-path
    pulse = (wave>=0) & (wave<.52)
    track += c["tin"]*(pulse*fan*.82)[:,None]
    track += c["copper"]*((wave>0)*fan*wire*.79)[:,None]
    # The glowing iron, its narrow shaft and the running bead.
    focus = v["last"]
    centre = ((focus%6)+.5)/6
    off = (u-centre)*(1 if centre<.5 else -1)
    same = face & (top == (focus>=18))
    tool = same & (off>-.036) & (off<.28) & wire
    tip = same & (abs(off)<.067+.041*shine)
    track *= (1-.92*tip)[:,None]
    track += c["smoke"]*(tool*.94)[:,None]
    track += c["tip"]*(tip*(.68+.48*shine))[:,None]
    molten = same & (abs(off-.065*max(0.,1-3*note))<.034*f.knob["solder"])
    track += c["tin"]*(molten*shine)[:,None]
    rgb[i] = track

    i, y, tube = v["post"], v["high"], v["tube"]
    # Smoke changes rods on its way up, lingering on the side just tinned.
    plume = np.sin(y*6-3*t)>.05
    curl = (plume==v["frontrod"]) & (tube==int(centre<.5))
    smoke = abs(y+.86-min(1.8,note*.94))<.25
    rods = c["smoke"]*(curl*smoke*max(0.,1-note/2.4)*.85*(1-power))[:,None]
    lead = v["frontrod"] & (tube<2) & (abs(y)<.73)
    rods += c["board"]*(lead*max(0.,1-1.65*power)*(.59+.41*go))[:,None]
    # Test voltage reaches the sockets well before the tubes come on.
    test = (abs(y+.84-1.85*k)<.16+.14*bass) & ((power<.5) | (abs(y)>.63))
    rods += c["tip"]*(test*go*max(0.,1-k))[:,None]
    # The front pair counts units and tens. On the back, the snare
    # holds a second reading. Cross the registers after sixteen beats.
    digits = [v["count"]%10, v["count"]//10%10, v["hold"]%10, v["hold"]//10%10]
    if cross:
        digits[1], digits[2] = digits[2], digits[1]
    if reverse:
        digits = [9-j for j in digits]
    bits = DIGITS[digits]
    lit = ((bits[tube] & v["bit"])!=0) & v["mask"]
    heat = min(1.,power*(.6+.4*bass+.25*fan)*f.knob["heater"])
    strength = lit*heat*np.where(tube<2,1.,.43)
    rods += c["tube"]*strength[:,None]
    rods += c["copper"]*(v["bar"]*strength*1.2)[:,None]
    # Leave black collars above and below each numeral. The filament
    # swells from the lower socket, the latch clicks at the top.
    base = (y<-.66) & (y>-.75-.22*bass)
    cap = (y>.66) & (y<.74+.21*max(0.,1-snap))
    rods += c["tube"]*(base*heat)[:,None]
    rods += c["copper"]*(cap*power*(.38+.61*e.crack))[:,None]
    rgb[i] = rods

    i = v["front"]
    closed = v["order"]==v["contact"]
    spark = closed & v["diag"]
    rgb[i] = c["tin"]*(spark*max(0.,1-snap)*(.38+.52*go))[:,None]
    rgb[i] += c["copper"]*(~v["diag"]*closed*(.32+.51*go))[:,None]
    rgb[i] += c["tube"]*(v["diag"]*fan*.64)[:,None]
    rgb *= s.light*(1-.85*build**2)*min(1.,.17+3*f.energy)
