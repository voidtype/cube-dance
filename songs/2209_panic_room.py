"""The panic room seals itself. Au/Ra's voice is the daylight in a joint between
steel shutters. Each syllable wrenches the joint to a new height, and the bass
presses the outer bars through to the inside. The last sliver closes on the build.
At the drop a fist buckles the door orange. Four knuckles leave cooling prints
on the front, the wall behind and the roof. Later the two walls cave in together.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Panic Room", "artist": "Au/Ra/CamelPhat", "bpm": 123.0, "seconds": 215}
SWATCHES = {"steel": "#385d85", "silver": "#a0b8ca", "day": "#dcfaff",
            "dent": "#ff3000", "hot": "#ff861f"}
KNOBS = {"buckling": Knob(1., 0., 2.), "slit": Knob(1., .35, 2.)}
PADS = {"punch": Pad("fire", "dent"), "pry": Pad("hold", "day")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    trim = np.flatnonzero(cube.corners & (z > 0))
    # Distance to each of the places the steel can be struck.
    blows = []
    for centre in ((-1,.28,1), (1,-.25,1), (0,1,1), (0,-1,1),
                   (-1,-.3,-1), (1,.3,-1), (-1,1,0), (1,1,0)):
        off = cube.xyz/1.3 - np.array(centre,np.float32)
        d = np.linalg.norm(off,axis=1)
        i = np.flatnonzero(d<1.3)
        along = off[i, centre.index(0) if 0 in centre else 1]
        blows.append((i,d[i],np.abs(along*4-np.rint(along*4))))
    return dict(score=Score(), hero=Hero("voice",330,1310), post=p, rail=r, trim=trim,
                x=x, y=y, z=z, depth=(np.abs(x[p])+np.abs(z[p])-1.81)*5,
                u=np.where(np.abs(x[r])<np.abs(z[r]),x[r],z[r]),
                blows=blows, ages=np.full(8,99.), slot=.4, target=.4, strike=0,
                tick=0., bang=9., latch=9., side=1, pitch=.45, last=9., start=0, act=0)


def paint(rgb, i, colour, value):
    k = np.flatnonzero(value>.006)
    rgb[i[k]] += value[k,None]*colour


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["ages"][:] = 99.
        v.update(hero=Hero("voice",330,1310),bang=9.,latch=9.,start=0,last=9.,strike=0,act=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,strike=0,act=s.drops)
        if f.track and f.track.phrase:
            v["act"] = max(s.drops, sum(ph.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus")
                for j,ph in enumerate(f.track.phrases) if ph.time<=(f.track.elapsed or 0)+.08))
    n = e.beats-v["start"]
    flip = -1 if n//8%2 else 1
    folded = n//16%2
    burst = min(1.,max(0.,(11-s.since)/3))
    drive = max(s.drive,burst)
    seal = min(1.,max(0.,1-s.togo/12))
    v["tick"] += dt
    v["last"] += dt
    v["bang"] = 0. if e.kick or s.drop else v["bang"]+dt
    v["latch"] = 0. if e.snap else v["latch"]+dt
    if e.snap:
        v["side"] *= -1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["last"]>.33):
        v.update(target=np.clip(1.52*h.pitch-.63,-.66,.66), pitch=h.pitch,last=0.)
    v["slot"] += (v["target"]-v["slot"])*(1-np.exp(-dt/.12))
    voice = max(h.level,np.exp(-v["last"]/.38))
    k = v["bang"]
    a = v["ages"]
    a += dt
    paired = v["act"] >= 2 and (v["act"]%2 == 1 or folded)
    if s.drop or f.pad["punch"].pressed or (e.kick and s.drops and drive>.45 and
                                           (s.storm>.62 or n%4==0) and a.min()>.52):
        order = (0,4,2,1,5,3,0,7) if not folded else (2,1,6,3,0,1,7,0)
        j = order[v["strike"]%8] ^ int(flip<0)
        v["strike"] += 1
        a[j] = 0.
        if paired or (burst and j>=4):
            a[j^1 if j<4 else j%2] = 0.

    # A slatted door, with each strip set back a little more under load.
    p = v["post"]
    x,y,z = (v[key][p] for key in ("x","y","z"))
    front = z>0
    bow = f.knob["buckling"]*(.025+.14*e.rumble)*v["depth"]*(1-y*y)
    angle = (.07+.16*np.sin(v["tick"]*.68))*x*flip
    seam = v["slot"]*(1-seal) + angle + bow + .09*np.sin(v["tick"]*.41+z)
    if s.scene%2 and folded:
        seam *= np.sign(x)
    gap = y-seam
    slit = (.042+.09*voice+.14*f.pad["pry"].held)*f.knob["slit"]*(1-.72*seal)
    travel = 1.01-1.95*min(1.,k/.73)**.65
    if folded:
        travel *= np.sign(x)
    rolled = y-bow+.12*flip*e.thump
    grooves = rolled*(3.7 if s.scene%3 else 4.6)
    blade = abs(grooves-np.rint(grooves)) < .154+.036*e.rumble
    curtain = (y>seam) | (drive>.46) | (y<seam-.44)
    weight = np.where(front,1.,.095)*(.48+.48*drive+.25*burst)
    plate = blade*curtain*(abs(gap)>slit+.055)
    paint(rgb,p,c["steel"],plate*weight*(.68+.32*(gap>0)))
    # The weighted bottom edge falls on the kick, rebounds and locks.
    kick = (abs(y-travel-bow)<.175)*max(0.,1-k)*drive
    paint(rgb,p,c["silver"],kick*np.where(front,.62,.31))
    r = v["rail"]
    u = v["u"]
    roof = v["y"][r]>0
    facing = v["z"][r]>.7
    # The two deadbolts shoot away from one another on the clap.
    path = abs(u) if not folded else (1+v["side"]*u)*.5
    bolt = abs(path-.12-.83*min(1.,2*v["latch"]))
    paint(rgb,r,c["silver"],(bolt<.135)*roof*(v["z"][r]>-.1)*max(0.,1-v["latch"])*(.4+.6*drive))
    # Bass pushes through the crossbars on both rails. Hats catch the rivets.
    cross = abs(abs(u)-(.12+.43*e.rumble))
    paint(rgb,r,c["steel"],(cross<.105+.04*drive)*np.where(facing,1.,.09)*
          (.57+.41*drive+.24*burst)*np.where(roof,.69,1.))
    rivet = abs(u*4-np.rint(u*4))<.113
    paint(rgb,r,c["day"],rivet*roof*(v["z"][r]>-.2)*e.air*max(0.,1-abs(f.audio.beat-.5)*4))
    i = v["trim"]
    lock = (v["x"][i]*v["y"][i]*flip>0) ^ f.cube.diagonals[i]
    paint(rgb,i,c["steel"],lock*(v["x"][i]*flip>0)*(.37+.52*drive+.27*e.crack))

    # Heat sinks into each impact while its raised lip spreads outwards.
    rgb *= 1-.24*voice
    for age,(i,d,knuckle) in zip(a,v["blows"]):
        if age>2.55:
            continue
        heat = np.exp(-age/(.99+.27*burst))
        radius = .35+.26*min(age*3,1)+.065*burst
        bruise = (d<radius)*(.12+.88*(knuckle<.32))*heat
        lip = np.clip((.115-abs(d-.21-min(.9,age*1.6)))*22,0,1)
        paint(rgb,i,c["dent"],(bruise+lip*heat)*1.23)
        paint(rgb,i,c["hot"],(d<radius*.73)*(knuckle<.32)*heat**2)
    rgb *= s.light*(1-.83*seal)
    paint(rgb,p,c["day"],(abs(gap)<slit)*np.where(front,1.,.095)*(.63+.55*voice)*s.hero_light)
    rgb *= min(1.,.12+3.7*f.energy)
