"""Freezing rain. Lines of sleet bounce off the lower rail as pellets. Every synth
note traps a sulphur streetlamp inside another tooth of glass under the eaves.
A gust splits the cable's ice sheath at the drop. Empty sleeves slide down the
posts and shatter on impact, leaving the wire vibrating. Next time one side
rebounds as the other falls, then the whole storm goes into reverse.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Original Mix", "artist": "Wolfgang Gartner", "bpm": 127.0, "seconds": 343}
SWATCHES = {"pewter":"#537cca", "glass":"#31cdff", "hail":"#deffff", "lamp":"#ffeb0a"}
KNOBS = {"Gravity": Knob(1.,.62,1.4), "Icicles": Knob(1.,.5,1.65)}
PADS = {"Thaw": Pad("fire","glass"), "Hail": Pad("hold","hail")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    lane = np.zeros(cube.n, np.float32)
    for r in cube.runs:
        lane[r] = cube.rng.random()
    post = np.flatnonzero(cube.posts)
    top = np.flatnonzero(cube.rails & (y>0))
    floor = np.flatnonzero(cube.rails & (y<0))
    # Longitudinal position and which rod in the truss catches the ice.
    u = np.where(abs(x)<abs(z), x, z)
    outer = (abs(x)+abs(z)>1.84)
    return dict(score=Score(), hero=Hero("lead",344,730), x=x, z=z, y=y, u=u,
                lane=lane, outer=outer, post=post, top=top, floor=floor,
                seam=np.flatnonzero(cube.corners & (z>0)), time=0., water=0.,
                start=0, run=99., snap=9., kick=9., ice=.18, bass=0., bell=0,
                bulbs=np.zeros(7,np.float32), mark=3, note=8., gust=1, pitch=.5)


def light(rgb, i, col, a):
    j = np.flatnonzero(a>.009)
    rgb[i[j]] += a[j,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",344,730), start=0, run=99., ice=.18, kick=9.,
                 snap=9., note=8., pitch=.5, bass=0.)
        v["bulbs"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v["start"] = e.beats
    n = e.beats-v["start"]
    gust = s.drop or f.pad["Thaw"].pressed
    if gust:
        v.update(run=0., ice=1., pitch=.5, gust=max(1,s.drops))
    v["time"] += dt
    v["run"] += dt
    t,r = v["time"],v["run"]
    hit = max(0.,min(1.,(9-r)*2))
    go = max(s.drive,hit)
    act = (s.scene+v["gust"]-1)%3
    alternate, cross = n//8%2, n//16%2
    reverse = act==2 and s.storm>.6
    v["snap"] = 0. if e.snap or gust else v["snap"]+dt
    v["kick"] = 0. if e.kick or gust else v["kick"]+dt
    k, clap = v["kick"], v["snap"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.105))
    bass = v["bass"]
    v["water"] += dt*(.38+.41*go+.19*bass)*f.knob["Gravity"]
    v["ice"] += ((.15 if s.storm>.62 else .48+.5*e.lift)-v["ice"])*(1-np.exp(-dt/(.45 if r<3 else 7)))
    ice = v["ice"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-abs(.51-phase)*4.4)*min(1.,e.air*3)
    hail = f.pad["Hail"].held or (alternate and go>.46)
    v["note"] += dt
    v["bulbs"] *= np.exp(-dt/.72)
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.18 and v["note"]>.29) or gust:
        v["bell"] += 1
        mark = int(round(6*h.pitch))
        if mark==v["mark"]:
            mark = (mark+(-2 if alternate else 2))%7
        v.update(mark=mark,note=0.,pitch=h.pitch)
        v["bulbs"][mark] = 1.
    v["bulbs"][v["mark"]] = max(v["bulbs"][v["mark"]], .44+.56*h.level)
    x,y,z = v["x"],v["y"],v["z"]

    # Each cable springs back at its own frequency. The antinodes switch
    # between parallel rods, keeping a black rod beside the vibrating one.
    i = v["top"]
    u = v["u"][i]
    front = z[i]>.76
    away = np.where(front,1.,.52*((x[i]>0)==bool(alternate))*(z[i]>-.34))
    wire = np.sin((2+cross)*np.pi*u)*np.cos(8.2*clap+.6*u)*np.exp(-clap/1.1)
    layer = np.where(y[i]>.91,1.,-1.)
    edge = np.clip((u+.76)*4.55+.5,0,6)
    cell = np.rint(edge).astype(int)
    teeth = abs(edge-cell)
    glass = (teeth<(.09+.25*ice)*f.knob["Icicles"]) & (layer<0)
    fracture = abs(abs(u)-min(1.4,clap*2.6))<.22
    cable = (layer*wire>.17) | ((layer>0)&(abs(u)<.22+.48*ice))
    light(rgb,i,c["pewter"],cable*away*(.50+.46*go))
    light(rgb,i,c["glass"],glass*away*(.42+.57*ice))
    light(rgb,i,c["hail"],fracture*away*(.57+.29*go)*(layer<0))
    light(rgb,i,c["hail"],(teeth<.10)*(~front)*hat*.79*away)
    # Sleet, with gravity along each strip. On alternate eights pellets
    # retrace shrinking arcs out of the puddle.
    i = v["post"]
    high = y[i]*(-1 if reverse else 1)
    lane = v["lane"][i]
    weight = np.where(z[i]>0,1.,.39*hit*((x[i]>0)==bool(cross)))
    progress = (v["water"]*(.87+.39*lane)+lane*5)%1
    bead = 1.-2.18*progress**1.55
    if hail:
        bead = -.91+1.85*(1-(2*progress-1)**2)
    d = high-bead
    rain = (d>-.075)&(d<(.10 if hail else .18+.08*go))
    light(rgb,i,c["hail"] if hail else c["pewter"],rain*(.67+.26*go)*weight)
    light(rgb,i,c["glass"],(abs(d)<.057)*weight)
    # A low growl extends the icicles. Stagger individual strands.
    tip = .91-(.08+.59*ice+.31*bass)*(.54+.6*lane)*f.knob["Icicles"]
    light(rgb,i,c["glass"],(high>tip)*weight*(.30+.46*bass))
    light(rgb,i,c["hail"],(abs(high-tip)<.047)*weight*(.46+.5*hat))
    # A hollow sleeve has two bright lips joined on the outside rods.
    # On the second break the right sleeve drops half a beat late.
    age = r if r<2.4 else k*2.35
    fall = age*f.knob["Gravity"] - (.49 if act==1 else .12)*(x[i]<0) - .21*(z[i]<0)
    at = .87-1.62*np.minimum(1.05,np.maximum(0,fall))**2
    at += .57*np.maximum(0,1-((fall-1.33)/.31)**2)
    dist = abs(high-at)
    sleeve = ((dist<.39)&v["outer"][i]) | (abs(dist-.33)<.08)
    free = (fall>=0)&(fall<1.7)
    power = weight*free*(.29*go+.45*s.storm+.42*hit)
    light(rgb,i,c["glass"],sleeve*power)
    light(rgb,i,c["hail"],(abs(dist-.33)<.075)*power)
    # A dropped sleeve takes the trapped light down with it.
    shard = free & (dist<.19) & (z[i]>0) & (r<2.35)
    rgb[i[shard]] *= .03
    light(rgb,i,c["lamp"],shard*1.1)
    # Impact kicks two fans of splinters out from the foot of each post.
    i = v["floor"]
    a = v["u"][i]
    span = 1-abs(a)
    force = min(k, max(0., r-1/f.knob["Gravity"])) if r<2.2 else k
    fan = span-1.38*force*(.89+.25*v["lane"][i])
    reach = np.where(z[i]>.74,1.,.65*(z[i]>-.08))
    shards = (abs(fan)<.145+.086*bass)
    pool = (abs(a)<.18+.46*bass)&((y[i]<-.92) if not cross else (y[i]>-.92))
    light(rgb,i,c["glass"],pool*reach*(.5+.49*bass))
    light(rgb,i,c["hail"],shards*reach*(.22+.63*go))
    light(rgb,i,c["pewter"],(fan<-.24)*(fan>-.39)*reach*go*(y[i]<-.91))
    i = v["seam"]
    light(rgb,i,c["glass"],f.cube.diagonals[i]*((y[i]>0)==bool(alternate))*(.3+.7*go))
    light(rgb,i,c["hail"],(~f.cube.diagonals[i])*(y[i]<0)*max(0.,1-force*2)*go)
    dim = .22+.78*max(0.,min(1.,s.togo/8))
    rgb *= s.light*dim*(1+.32*hit)
    # Each pitched attack lights a separate pocket inside the glaze.
    i = v["top"]
    bulb = v["bulbs"][cell]*front
    pocket = (teeth<.43)*bulb
    rgb[i] *= (1-np.minimum(1,bulb*2.8))[:,None]
    light(rgb,i,c["lamp"],pocket*1.44)
    j = v["post"]
    gleam = (abs(high-tip)<.154)&(z[j]>0)&((x[j]>0)==bool(v["bell"]%2))
    rgb[j[gleam]] *= .06
    light(rgb,j,c["lamp"],gleam*max(.60,h.level,np.exp(-v["note"]/.39)))
    rgb *= s.hero_light*min(1.,.18+3*f.energy)
