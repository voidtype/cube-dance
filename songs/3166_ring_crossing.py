"""Voyager threads the black division in Saturn's rings. A star caught between
two banks of amber dust and jade ice jumps with the keys. The bass tips the
plane, kicks eject gravel and the snare cracks a bright rim off the inner ring.
At each heavy bridge the rings open, stream past and close behind the ship."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Voyager", "artist": "T-Ak & Makoto", "bpm": 175.0, "seconds": 361}
SWATCHES = {"ice": "#06db71", "dust": "#ffa313", "jade": "#009951",
            "star": "#fffaca", "rim": "#caff88"}
KNOBS = {"tilt": Knob(1., .25, 1.6), "division": Knob(1., .45, 1.55)}
PADS = {"transit": Pad("fire","dust"), "invert": Pad("toggle","ice")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    rails = cube.rails & (abs(z)<abs(x))
    face = ~rails
    i = np.flatnonzero(face)
    # Angular position along the front rim for the occulted star.
    return dict(score=Score(fade=False), hero=Hero("lead",300,790),
                i=i, x=x[i], y=y[i], z=z[i], rear=z[i]<0,
                phi=np.arctan2(y[i],x[i]), grain=cube.rng.random(i.size).astype(np.float32),
                j=np.flatnonzero(rails), depth=(1-z[rails])*.5, high=y[rails]>0,
                grain2=cube.rng.random(rails.sum()).astype(np.float32),
                clock=0., spin=.38, low=0., k=9., cut=9., star=9., angle=.2,
                pitch=.5, side=1, age=99., passno=0, small=False, start=0, waiting=False, last=None)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,790), clock=0., spin=.38, low=0., k=9., cut=9.,
                 star=9., age=99., passno=0, small=False, start=0, waiting=False, last=None)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    track = f.track if f.track and f.track.phrase else None
    # No chorus markers. Two Verse 2 builds lead into the full-weight bridges.
    build = 0.
    if track:
        p = track.phrase
        if p.kind=="bridge" and v["last"]!=p.time:
            v["waiting"] = True
        if p.kind!="bridge":
            v["waiting"] = False
        v["last"] = p.time
        if track.next_phrase and track.next_phrase.kind=="bridge" and track.next_phrase_in is not None:
            build = max(0.,1-track.next_phrase_in/(8*s.span))
    cross = (v["waiting"] and (e.beat or e.kick) and f.energy>.12) or (not track and (s.drop or e.drop))
    if cross or f.pad["transit"].pressed:
        v.update(waiting=False, passno=v["passno"]+1, age=0., start=e.beats)
        if track and cross:
            bridges = [j for j,p in enumerate(track.phrases)
                       if j and p.kind=="bridge" and p.time<=track.phrase.time]
            v["small"] = bool(bridges and track.phrases[bridges[-1]-1].name!="Verse 2")
            v["passno"] = sum(track.phrases[j-1].name=="Verse 2" for j in bridges)
    a = v["age"]
    v["age"] += db
    n = e.beats-v["start"]
    scene = (n//32+v["passno"])%4
    odd = v["passno"]%2
    flying = min(1.,max(0.,(11-a)/3))
    if v["small"]:
        flying *= .52
    go = max(s.drive,flying)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.22))
    bass = v["low"]
    v["k"] = 0. if e.kick or cross else v["k"]+db
    v["cut"] = 0. if e.snap else v["cut"]+db
    v["clock"] += db
    t = v["clock"]
    # Slow bank, pure edge-on flight, a roll, then a figure eight.
    way = -1 if f.pad["invert"].active else 1
    v["spin"] += way*db*(.026+go*(.045+.035*bass)+.18*flying)
    spin = v["spin"]
    roll = (spin, 1.05*np.sin(spin), -spin, .72*np.sin(2*spin)+1.25)[scene]
    roll += f.knob["tilt"]*(.32*(bass-.5)+.11*np.sin(t*.34))
    if flying:
        if v["small"]:
            roll += flying*.72*np.sin(a)
        else:
            target = (1 if odd else -1)*(.49+.23*a)
            delta = target-roll
            roll += flying*(delta-6.283185*round(delta/6.283185))
    i,x,y,z = v["i"],v["x"],v["y"],v["z"]
    depth = (1-z)*.5
    # Signed distance from a tilted plane. The remote half folds back on itself.
    cs,sn = float(np.cos(roll)),float(np.sin(roll))
    plane = y*cs-x*sn + depth*(.39*np.sin(spin*.7)+.24*e.thump)
    if n//16%2:
        plane += .18*(x*cs+y*sn)**2-.09
    half = (.09+.12*bass+.10*e.thump)*f.knob["division"]
    if flying:
        half += flying*(.15+.31*np.sin(a*np.pi/4)**2)
    gap = np.abs(plane)-half
    width = (.24+.126*go+.09*bass+.19*flying)*(1-.6*build)
    side = (plane>0) ^ bool(n//8%2)
    flank = (gap>0) & (gap<width)
    light = .49+.27*go+.14*flying
    grain = v["grain"]
    # A broad body, a narrow empty groove, then a detached fringe of stones.
    flank &= (abs(gap-.67*width)>.035) & (~v["rear"] | (grain<.31+.21*flying))
    edge = (gap>width+.045) & (gap<width+.18) & (grain<.35)
    inner = flank & (gap<.075)
    for mask,tone in ((flank & side,"dust"),(flank & ~side,"ice"),(edge,"jade")):
        on = np.flatnonzero(mask)
        value = light*(1-.56*v["rear"][on])*(.68+.38*grain[on])
        rgb[i[on]] += c[tone]*value[:,None]
    rgb[i[inner & ~v["rear"]]] += c["star"]*.34
    # Snare peels off the inner rim. Kick debris shoots along the depth rails.
    q = v["cut"]
    if q<.98:
        fracture = abs(gap-.91*q)<.105
        rgb[i[fracture & (~v["rear"] | (scene==2))]] += c["rim"]*((.21+.47*go)*(1-.52*q))
    j,r,top = v["j"],v["depth"],v["high"]
    k = v["k"]
    if k<1.15:
        debris = abs(r-.93+1.04*k)<.17
        rgb[j[debris & (v["grain2"]<.82)]] += c["dust"]*(.26+.56*go)
    # Ribbons viewed lengthwise. Alternate the dense lane on each 8.
    far = abs(r-.49-.26*np.sin(t*.58+.85*top))
    wide = far<.084+.15*bass
    rgb[j[wide & (top==bool(n//8%2))]] += c["ice"]*(.24+.54*go)
    if flying:
        trail = abs(r-((a*.43)%1))
        rgb[j[trail<.22]] += c["ice"]*.64*flying
        rgb[i[(abs(gap-.11)<.11) & ~v["rear"]]] += c["dust"]*.43*flying
    rgb *= (1-.71*build)*(1-.16*h.shine)
    # A lead note catches the star in the gap, a held note carries it with the rings.
    v["star"] += db
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["star"]>.29):
        v.update(star=0., pitch=h.pitch, side=-v["side"])
    point = roll+(np.pi if v["side"]<0 else 0.) + (v["pitch"]-.45)*.66
    delta = np.abs(v["phi"]-point)
    delta = abs(delta-6.283185*np.rint(delta/6.283185))
    glow = max(h.level,np.exp(-v["star"]/.65))
    lens = (delta<.095+.17*glow) & ~v["rear"]
    rgb[i[(delta<.17+.18*glow) & ~v["rear"]]] *= .12
    rgb[i[lens]] = c["star"]*(.56+.54*glow)
    rgb[i[(delta<.035) & ~v["rear"]]] += c["rim"]*.55
    rgb *= min(1.,.28+3*f.energy)
