"""Minor Happy. A rose-gold sliver slips across a shelf of blue ice, each pass
reaching a little further up one post before slipping back. The tune strikes
a bright inner arc in it. Kicks heave the floes, snares split the ice overhead.
For eight bars the sliver escapes the shelf and becomes a sun with two detached
halos. The next sunrise has a second, upside-down sun on the far side of the sky.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "4816224_Minor_Happy_Original_Mix", "artist": "", "bpm": 174.0, "seconds": 270}
SWATCHES = {"slate": "#3458b4", "lilac": "#a279ff", "rime": "#a5dcff",
            "rose": "#ff1132", "gold": "#ff7914", "core": "#fff6be"}
KNOBS = {"latitude": Knob(1., .45, 1.4), "refraction": Knob(1., .55, 1.5)}
PADS = {"noon": Pad("fire", "gold"), "sundog": Pad("hold", "rose")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    # Unfold the two uprights and the sill into one continuous horizon.
    arc = np.where(cube.posts, np.sign(x)*(2+y), x)
    arc = np.where(cube.corners, np.sign(x)*np.where(y<0, 1., 3.), arc)
    front = np.flatnonzero((z>.77) & (cube.posts | (y<0) | cube.corners))
    shelf = np.flatnonzero((y<0) & ~cube.posts & (z>-.24))
    roof = np.flatnonzero((y>0) & ~cube.posts & (z>-.24))
    post = np.flatnonzero(cube.posts & ((z>0) | (x>0)))
    return dict(back=np.flatnonzero((z<-.82)&(y<0)&cube.rails), score=Score(), hero=Hero("lead",260,1440), arc=arc[front], front=front,
                x=x, y=y, z=z, post=post, shelf=shelf, roof=roof,
                along=np.where(abs(x)<abs(z),x,z), depth=np.where(z>.72,1.,.44).astype('f'),
                time=0., day=99., season=0, kick=9., split=9., pitch=.45, note=8.,
                drift=0., drift_to=0., side=1, low=0., fast=0., slow=0., clock=0.)


def band(q, r):
    return np.clip((r-abs(q))*30+.5,0,1)


def tint(rgb, i, shade, value):
    j = np.flatnonzero(value>.006)
    rgb[i[j]] += value[j,None]*shade


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(time=0., day=99., kick=9., split=9., note=8., drift=0., drift_to=0.,
                 low=0., fast=0., slow=0., clock=0., hero=Hero("lead",260,1440))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["day"] += b
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.32):
        v.update(note=0., pitch=h.pitch)
    if e.snap:
        v["side"] *= -1
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["split"] = 0. if e.snap else v["split"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.24))
    # The unmarked mix has steps up in level even while the break keeps playing.
    w = f.audio.wave
    power = np.sqrt(np.mean(np.square(w))) if w is not None and len(w) else f.energy
    for name,span in (("fast",1.25),("slow",14)):
        v[name] += (power-v[name])*(1-np.exp(-b/span))
    leap = v["time"]>36 and v["day"]>40 and v["fast"]>1.29*v["slow"] and e.kick and s.drive>.53
    if s.drop or leap or f.pad["noon"].pressed:
        if v["day"]>12:
            v["season"] += 1
        v.update(day=0.,kick=0.,split=0.)
    t, day, low = v["time"], v["day"], v["low"]
    noon = min(1.,max(0.,(32-day)/3))
    blaze = min(1.,max(0.,(11-day)/3))
    drive = max(blaze,s.drive)
    alive = min(1.,.34+3*f.energy)
    act = (s.scene+v["season"])%3
    v["clock"] += b*(.52+.48*drive)
    if e.kick:
        v["drift_to"] += (.11+.22*low)*(1 if e.beats//8%2 else -1)
    v["drift"] += (v["drift_to"]-v["drift"])*(1-np.exp(-b/.21))
    k, snap = v["kick"],v["split"]
    # Long plates of ice with dark seams. A kick parts the ice from below.
    i = v["shelf"]
    u = v["along"][i]
    seam = (u*(1.42+.45*low)+v["drift"]+.1*v["z"][i])%1
    floor = (seam<.32+.16*low)*(.53+.39*drive)
    tint(rgb, i, c["slate"], (floor*v["depth"][i]))
    r = abs(u) if act!=1 else .5*(1+u*v["side"])
    shock = band(r-1.4*k,.164)*drive
    tint(rgb, i, c["lilac"], shock)
    # The weight of the bass bows the strata. On the back pair the fold
    # travels the other way, revealing a dark line between the two.
    i = v["post"]
    x, y, z = v["x"][i], v["y"][i], v["z"][i]
    tide = .13*np.sin(v["clock"]*.48+2*x)+.58*low
    fold = y+.81-tide + .16*x*(1 if act==0 else -1) + .18*(z<0)
    plates = band(fold,.096+.09*drive)+.76*band(fold+.43,.05)
    tint(rgb, i, c["slate"], (plates*v["depth"][i]*(.56+.44*low)))
    lift = band(y+.86-1.38*k,.172)*max(0.,1-k*.8)*drive
    tint(rgb, i, c["lilac"], lift)
    ref = (y-.14*np.sin(2.2*x+.4*t))*f.knob["refraction"]
    frost = band(ref-.42+.3*low,.06+.06*drive)*(.2+.61*drive)
    tint(rgb, i, c["lilac"], (frost*v["depth"][i]))
    # Cracks open from a different shoulder on each backbeat.
    i = v["roof"]
    u = v["along"][i]
    d = 1-u*v["side"] if act!=2 else 2*abs(u)
    crack = band(d-2.35*snap,.36)*max(0.,1-snap)*drive
    shards = ((u*2.25+.22*np.sin(t*.8)+.35*v["z"][i])%1 < .17+.115*e.air)
    tint(rgb, i, c["lilac"], (shards*v["depth"][i]*(.22+.51*drive)))
    tint(rgb, i, c["rime"], (crack*v["depth"][i]))
    if noon:
        tint(rgb, i, c["rose"], (band(abs(u)-(.42+.26*np.sin(day*.7)),.16)*noon*v["depth"][i]))
    rgb *= s.light*min(1.,.23+.1*max(0.,s.togo))*(.7+.18*drive+.19*blaze)
    # A low transit becomes a complete disc upon clearing the floes.
    i, u = v["front"], v["arc"]
    orbit = v["clock"]*np.pi/16
    extent = .84+.105*(int(v["clock"]//16)%5)+.18*v["pitch"]
    skim = np.sin(orbit)*extent*f.knob["latitude"]
    east = 1 if v["season"]%2 else -1
    rise = east*(1.14+1.31*min(1.,day/3)**.7-.65*(1-np.cos(day*np.pi/8)))
    pos = skim*(1-noon)+rise*noon
    strike = max(np.exp(-v["note"]/.49),h.level*.78)
    radius = .20+.10*strike+.11*noon
    for centre, gain in ((pos,1.),(-pos, max(float(f.pad["sundog"].held),noon*(east<0)))):
        if gain:
            d = abs(u-centre)
            ring = band(d-radius-.16,.056)+band(d-radius-.38,.055)*noon
            rim = band(d,radius)
            pearl = band(u-centre-.26*(v["pitch"]-.5),.038+.08*strike+.046*noon)
            a = s.hero_light*gain*(.63+.36*strike+.26*blaze)
            j = i[d<radius+.11]
            rgb[j] *= .06
            tint(rgb, i, c["rose"], ((.70*rim+ring)*a))
            tint(rgb, i, c["gold"], (band(d,radius*.73)*a*.75))
            tint(rgb, i, c["core"], (pearl*strike*s.hero_light*.69))
    # Thin glint at the back of the ice.
    i = v["back"]
    tint(rgb, i, c["rose"], ((v["z"][i]<-.8)*band(v["x"][i]-.78*np.sin(orbit),.26)*.54*s.light))
    rgb *= alive
