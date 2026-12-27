"""A square of salt keeps something out. Every cry splits the white line, leaving
two brilliant ends on either side of a black wound. Violet fingers reach out of
the dark and bend round the door as the sub bears down. The kick knocks from
inside, the clap dislodges the powder. On the drop the ward tears in half and
the salt flies up the doorposts. Next time it pours down from the lintel in two
streams, then the entire spell turns inside out, with the fingers on the outside."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "SALT", "artist": "CRIM3S", "bpm": 128.0, "seconds": 198}
SWATCHES = {"dust": "#b39eff", "salt": "#fffafa", "bruise": "#5500ff",
            "curse": "#ed006c", "cut": "#ff76bc"}
KNOBS = {"breach": Knob(1., .42, 1.65), "pressure": Knob(1., .2, 1.55)}
PADS = {"tear": Pad("fire", "curse"), "seal": Pad("hold", "salt")}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Distance from the centre of the sill to the centre of the lintel,
    # up either jamb. Each side of the door is two units long.
    u = np.where(cube.posts, 2+y, np.where(y>0, 4-abs(x), abs(x)))
    u = np.where(cube.corners, np.where(y>0, 3, 1)+.6*(abs(y)-abs(x))*np.sign(y), u)
    side = cube.rails & (abs(x)>abs(z))
    hoop = np.flatnonzero(~side & ((z>0) | ((abs(z)>.95) & ~cube.corners)))
    lane = (g.lane-.5).astype(np.float32)
    return dict(hero=Hero("voice", 340, 930), score=Score(), i=hoop,
                u=u[hoop].astype(np.float32), right=(x[hoop]>0), front=(z[hoop]>0),
                outer=(abs(z[hoop])>.93) & (~cube.corners[hoop] | cube.diagonals[hoop]), grit=g.grain[hoop], lane=lane[hoop],
                depth=np.flatnonzero(side), z=z[side], high=y[side]>0,
                pigment=np.empty((len(hoop),3),np.float32), time=0., bass=0., voice=9., hole=2., other=1., hand=False,
                kick=9., slap=9., start=0, turn=0, tear=99., strike=False)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",340,930), voice=9., kick=9., slap=9., tear=99.,
                 time=0., start=0, bass=0., turn=0, hole=2., other=1., hand=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, turn=s.drops)
        if f.track and f.track.phrase:
            v["turn"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    v["time"] += dt
    v["tear"] = 0. if s.drop or f.pad["tear"].pressed else v["tear"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    if e.snap:
        v["strike"] = not v["strike"]
    v["voice"] += dt
    if h.note or (h.on and v["voice"]>.32 and abs(1.24+1.52*h.pitch-v["hole"])>.35):
        v.update(other=v["hole"], hole=1.24+1.52*h.pitch, hand=not v["hand"], voice=0.)
    v["bass"] += (max(e.rumble,f.audio.bass)-v["bass"])*(1-np.exp(-dt/.12))
    bass = min(1.,v["bass"]*f.knob["pressure"])
    n = e.beats-v["start"]
    flip, echo = n//8%2, n//16%2
    scene = (s.scene+v["turn"])%3
    age, kick, slap = v["tear"], v["kick"], v["slap"]
    seal = f.pad["seal"].held
    burst = np.clip((10-age)/2,0,1)*(not seal)
    go = max(s.drive, burst)
    pre = np.clip(s.togo/8,0,1)
    live = .16+.84*min(1.,3*f.energy)
    i, u, right, front = v["i"], v["u"], v["right"], v["front"]
    lane, grit = v["lane"], v["grit"]
    weight = np.where(front,1.,(.13+.23*burst)*go).astype(np.float32)
    reverse = v["turn"]==2 or (scene==2 and echo and age>8)
    path = 4-u if reverse else u
    if v["turn"]>=3:
        path = np.where(right,u,4-u)
    # Four long crooked fingers crook over the corners. Their tips recoil
    # independently until the door tears, then follow the same broken rhythm.
    phase = v["time"]*.87 + right*2.5 + (~front)*1.7
    bend = .17*np.sin(phase)*(1-burst)
    root = 1. if (flip or burst) else 3.
    if scene==0 and age>8:
        root = np.where(right,root,4-root)
    d = (path-root)*np.sign(2-root)+.31*lane
    reach = .20+.54*bass+.55*burst+.18*go+bend
    finger = (d>-.18)&(d<reach)&((d<.13)|(d>.33))
    finger &= (right==bool(flip)) | (d>.34) | bool(burst)
    tip = (d>reach-.16)&(d<reach)
    power = (.33+.44*go+.25*burst)*(1-.75*seal)
    purple = finger*power*weight
    pink = tip*weight*(.6+.4*go)
    # The knock travels out from the middle of the sill and turns the corners.
    if kick<1.1:
        hit = path-2.6*kick-.16
        if echo:
            hit = np.where(right,hit,4-path-2.6*kick-.16)
        pink += (abs(hit)<.25)*(.3+.68*go)*weight
        purple += (abs(hit+.55)<.085)*weight*go
    if age<8 and not seal:
        # Repour the broken line four times, the last pass in separate clumps.
        wake = path-4.95*(age%2)/2
        purple += (abs(wake+.44)<.61)*weight*.84
        pink += (abs(wake)<.22)*weight
    # White salt lies on one rod, loose grains on the other. It piles up
    # in a new place after each tear. A clap scatters it around the lintel.
    drift = v["time"]*.48
    draw = min(4.,.72+v["time"]*.38)
    base = np.where(v["outer"],.72,.38*(grit>.91))
    line = (u<draw)&front
    gap = abs(u-np.where(right==v["hand"],v["hole"],v["other"]))
    shout = max(h.level*.85,np.exp(-v["voice"]/.56))
    width = (.13+.43*shout+.24*burst)*f.knob["breach"]*(not seal)
    if not seal:
        line &= ((np.sin(6*path-2*drift)>.04)|(go<.4)|(s.togo<8))
        line &= (gap>width+.15)&((path<1.14+.26*np.sin(drift))|(path>2.88+.35*np.cos(drift))|
                                 (go<.36)|(s.togo<8))
        if age<8:
            line = front & (abs(wake-.33-.46*lane)<.37) & (grit>.24)
    dust = base*line*(.82 if seal else .63+.22*e.air)
    if slap<1.25:
        trail = 4-u-3.2*slap*(1+.37*lane)
        dust += (abs(trail)<.25)*(grit>.46)*weight*(.52+.48*(right==v["strike"]))
    pigment = v["pigment"]
    for j in range(3):
        pigment[:,j] = purple*c["bruise"][j]+pink*c["curse"][j]+dust*c["dust"][j]
    # The four beams behind the doorway carry the pressure towards the crowd.
    z = v["z"]
    pulse = abs(z-(1.7*bass-.8)*np.where(v["high"]==bool(flip),1.,-1.))
    band = (pulse<.059+.10*go+.14*burst)*(.18+.54*go)
    rgb[v["depth"]] = band[:,None]*c["bruise"]
    if slap<1.:
        chips = (abs(z-1+2.3*slap)<.14)*go*(.35+.6*e.air)
        rgb[v["depth"]] += chips[:,None]*c["cut"]
    dim = s.light*(.23+.77*pre)*(1-.21*shout)
    rgb *= dim
    pigment *= dim
    # Each scream rips the salt open. Even in the quiet the two broken
    # ends smoulder. A second mouth joins on the answering eight.
    lip = abs(gap-width)
    lead = (right==v["hand"])
    white = front*(lip<.083+.052*shout)*np.where(lead|bool(echo)|bool(burst),1.,.39)
    halo = front*(lip<.18)*(gap>width)*(.34+.66*shout)
    if not seal:
        pigment[front & (gap<width)] *= .06
        for j in range(3):
            pigment[:,j] += (white*c["salt"][j]*(.52+.64*shout)+halo*c["cut"][j])*s.hero_light
    rgb[i] = pigment
    rgb *= live
