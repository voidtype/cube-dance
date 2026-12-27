"""Affair. Two pairs of shadows shuffle together in the apricot crack under a door.
Cold footsteps come down the hall on the bass. Every sung note turns the handle.
The door flies open on the drop, casting its whole outline down the hall with one
rocking shoe left behind. It opens from both sides next time, then off its hinges
entirely, with the rectangle of light folding up over the ceiling."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Affair", "artist": "Rules", "bpm": 126.0, "seconds": 188}
SWATCHES = {"apricot": "#ff7934", "wine": "#aa092f", "hall": "#1887ed",
            "brass": "#ffe39e", "frost": "#bcf4ff"}
KNOBS = {"stride": Knob(1, .5, 1.5), "crack": Knob(1, .35, 1.65)}
PADS = {"knock": Pad("fire", "brass"), "open": Pad("hold", "apricot")}


def setup(cube):
    a = Place(cube)
    # Two continuous paths. The seam goes from the sill up both jambs to the lintel.
    # The hall runs from the same sill down the floor to the far wall.
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    side = np.sign(x)
    seam = np.where(cube.posts, 2+y, np.where(y>0, 4-abs(x), abs(x)))
    hall = np.where(abs(x)>abs(z), 2-z, np.where(z>0, abs(x), 4-abs(x)))
    return dict(score=Score(), hero=Hero("voice", 290, 850), x=x, y=y, z=z,
                side=side, seam=seam, hall=hall, front=(z>.76) & (~cube.rails | (abs(x)<abs(z))),
                floor=(y<-.76) & ~cube.posts, sill=cube.rails & (z>.76) & (abs(x)<abs(z)) & (y<0),
                deep=cube.rails & (abs(x)>abs(z)), hinge=cube.diagonals,
                step=0, foot=0., low=0., age=10., knock=10., note=10., latch=1,
                time=0., start=0, act=0, opening=0.)


def paint(rgb, tone, level):
    i = np.flatnonzero(level>.01)
    for k in range(3):
        rgb[i,k] += tone[k]*level[i]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,850), step=0, foot=0., low=0., age=10.,
                 knock=10., note=10., time=0., start=0, act=0, opening=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, act=s.drops, step=0, foot=0.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                           for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.001) or s.drops
    n = e.beats-v["start"]
    mirror = 1 if n//8%2 else -1
    act = v["act"]
    v["time"] += dt
    v["age"] = 0. if e.kick or s.drop else v["age"]+dt
    v["knock"] = 0. if e.snap or f.pad["knock"].pressed else v["knock"]+dt
    if h.note or f.pad["knock"].pressed:
        v.update(note=0., latch=-v["latch"])
    v["note"] += dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.19))
    low, k, knock = v["low"], v["age"], v["knock"]
    if e.beat and low>.13:
        v["step"] = (v["step"]+1)%16
    v["foot"] += (abs(8-v["step"])*.40-v["foot"])*(1-np.exp(-dt/.13))
    opening = max(float(f.pad["open"].held), float(s.storm>.68 and act>0))
    v["opening"] += (opening-v["opening"])*(1-np.exp(-dt/.68))
    wide = max(v["opening"],float(s.since<8))
    drive = max(s.drive,wide)
    x,y,z,side = v["x"],v["y"],v["z"],v["side"]
    seam, hall, front, floor = v["seam"],v["hall"],v["front"],v["floor"]
    # The silhouettes interleave as they meet. A single heel rocks in the light after the slam.
    sway = .12*np.sin(1.57*v["time"])+.09*e.thump*mirror
    gap = .13+.42*(1-min(1., (n%16+f.audio.beat)/13))
    if wide>.5:
        shadow = abs(x-.26*np.sin(v["time"]*3.14)-sway)<.18+.08*low
    else:
        shadow = abs(abs(abs(x-sway)-gap)-.17)<.083
    sill = v["sill"]
    paint(rgb,c["apricot"], sill*(~shadow)*(.63+.34*low))
    paint(rgb,c["brass"], sill*(~shadow)*(y<-.95)*(.35+.52*e.thump))

    # Kick lifts the crack. Its bright leading edge runs up the frame, splitting
    # away from the fixed hinge. Every clap sends the lintel back to meet it.
    hinge = (side==mirror) | (act==2) | (n//16%2==1)
    lift = .24 + low*.82*f.knob["crack"] + .38*drive
    reach = 1 + lift*np.where(hinge,1.,.38)+wide*1.25
    jamb = front & ~floor & ~sill
    paint(rgb,c["wine"], jamb*(seam<reach)*(.54+.30*low))
    sweep = 1.05 + 3.1*min(1., k*1.45)**.76
    paint(rgb,c["apricot"], jamb*(abs(seam-sweep)<.44)*max(0.,1-k)*drive)
    paint(rgb,c["brass"], jamb*(abs(seam-sweep)<.10)*max(0.,1.1-k)*drive)
    crack = abs(seam-(4.05-2.9*knock))
    paint(rgb,c["brass"], jamb*(crack<.33)*max(0.,1-knock))
    paint(rgb,c["wine"], front*(y>.8)*(abs(x) < .2+.65*low)*(.36+.41*drive))

    # Bass footsteps alternate heel and toe on the two sides of the hall.
    d = hall - v["foot"]*f.knob["stride"]
    toe = abs(d - side*(.20+.1*e.thump)*(-1 if v["step"]%2 else 1))
    track = (floor & ~front) | (sill & shadow & (wide<.5))
    paint(rgb,c["hall"], track*(toe<.23+.33*low)*(.36+.47*drive))
    paint(rgb,c["frost"], track*(toe<.13)*(.55+.38*low))
    # The open door projects a rectangle. The long sides unroll onto the floor,
    # then fold up onto the roof in the last chorus, one corner ahead of the other.
    if wide>.02:
        cast = floor & ~front
        if act>=3:
            cast = ((y*side*mirror>.79) if n//8%2 else (y>.79)) & ~front
        dist = hall if act!=2 else 1+abs(2.5-hall)*1.75
        lip = 1.15 + 3*min(1.,s.since/.88)
        on = cast & (dist<lip)
        paint(rgb,c["apricot"], on*(.42+.43*e.thump)*wide)
        paint(rgb,c["brass"], on*(abs(dist-lip)<.32)*wide)
        # Solid gold on impact, a moving shadow cut out of it thereafter.
        rim = (seam>3.98-2.9*min(1.,s.since*2)) & jamb
        cut = abs(seam-2-.84*np.sin(.79*v["time"]+side))<.56
        if act>=3:
            # The door has come loose. Its shadow tilts across both sides,
            # seesawing on each kick with a cold blue edge.
            edge = y-.63*side*mirror*np.cos(1.57*s.since)-.26*e.thump
            rgb[jamb & (abs(edge)<.43)] *= .08
            paint(rgb,c["hall"], jamb*(abs(edge+.43)<.14)*wide)
            rim &= edge>.43
            hinge = True
        paint(rgb,c["apricot"], rim*hinge*(~cut | (s.since<2))*wide*(.78+.15*low))
        paint(rgb,c["brass"], rim*v["hinge"]*wide*.82)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3)
    paint(rgb,c["frost"], v["deep"]*(y>0)*(abs(z-.44*side*mirror)<.32)*hat)
    rgb[sill & shadow & ((wide>.5) | (toe>.28))] = 0.
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))

    # Each syllable pivots the cold handle on a different jamb. The long arm
    # falls with pitch, the second short one catches the note on the far side.
    a = max(.75*h.level,np.exp(-v["note"]/.54))
    latch = (side==v["latch"])
    knob = abs(y-.74*(h.pitch-.5)+.32*a*np.where(latch,1.,-1.))
    handle = jamb & (abs(y)<.8) & (knob < np.where(latch,.15+.37*a,.11))
    paint(rgb,c["hall"], handle*(.52+.37*a)*s.hero_light)
    paint(rgb,c["frost"], handle*(knob<.13)*(.55+.67*a)*s.hero_light)
    rgb *= min(1.,.16+3.5*f.energy)
