"""Faith. Luciana tilts a violet glass reliquary above white votives.
The dark clot stays stuck even when the congregation stamps. At the
drop it liquefies and the two sides exchange scarlet with a lag, throwing
bubbles and spray. The second miracle defies gravity, filling from above."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Faith","artist":"MOGUAI/Luciana","bpm":124.0,"seconds":206}
SWATCHES = {"glass":"#7638ff","silver":"#c3bfff","wick":"#fff4db",
            "clot":"#790650","blood":"#ff0905","lip":"#ff697c"}
KNOBS = {"tilt":Knob(1.,.15,1.55), "viscosity":Knob(1.,.45,1.7)}
PADS = {"miracle":Pad("hold","blood"),"invert":Pad("toggle","glass")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts & (z>0))
    side = np.sign(x[post])
    # One uninterrupted highlight down the outside of the glass.
    glass = (abs(x[post])>.88) & (z[post]>.88)
    altar = np.flatnonzero(cube.rails & (y<0) & (z>-.35))
    lid = np.flatnonzero(cube.rails & (y>0) & (z>-.25))
    joint = np.flatnonzero(cube.corners & (z>0) & (z>.88))
    wax = cube.rng.random(len(altar)).astype(np.float32)
    rail = np.where(abs(x)<abs(z),x,z)
    return dict(score=Score(),hero=Hero("voice",290,1030),post=post,side=side,glass=glass,
                x=x,y=y,z=z,rail=rail,diag=cube.diagonals,altar=altar,wax=wax,lid=lid,joint=joint,
                time=0.,kick=9.,snap=9.,note=9.,start=0,act=0,chant=1,tip=0.,swirl=0.,speed=0.,
                loose=0.,bass=0.,pitch=.5,foam=[],turn=0.,impulse=0.)


def paint(rgb,i,col,v):
    k = np.flatnonzero(v>.01)
    rgb[i[k]] += col*v[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,1030),time=0.,kick=9.,snap=9.,note=9.,start=0,act=0,
                 chant=1,tip=0.,swirl=0.,speed=0.,loose=0.,bass=0.,foam=[],turn=0.,impulse=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    for key in ("time","kick","snap","note"):
        v[key] += dt
    if s.drop:
        v.update(start=e.beats,act=s.drops,loose=1.,swirl=.82,speed=-.72,turn=0.,foam=[])
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    t = v["time"]
    burst = min(1.,max(0.,(11-s.since)/3))
    drive = max(s.drive,burst)
    second = (v["act"]>=2) ^ f.pad["invert"].active
    if e.kick or s.drop:
        v["kick"] = 0.
        v["impulse"] += .57*(1 if n%4<2 else -1)
    if e.snap:
        v["snap"] = 0.
    if h.note:
        v.update(note=0.,pitch=h.pitch,chant=-v["chant"])
    k,slap = v["kick"],v["snap"]
    voice = max(h.level,np.exp(-v["note"]/.4))
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-dt/.17))
    low = v["bass"]
    thaw = max(burst,float(s.drops>0 and s.storm>.6 and s.calm<4),float(f.pad["miracle"].held))
    v["loose"] += (thaw-v["loose"])*(1-np.exp(-dt/(.35 if thaw else 2.)))
    liquid = v["loose"]
    # Raise and tip the vessel in time with each line sung. Its contents
    # lag, with equal and opposite changes in level on the two sides.
    v["turn"] += dt*(.28+.49*drive+.39*liquid+.32*(s.scene%2))
    target = .68*np.sin(v["turn"])+.54*voice*v["chant"]
    v["tip"] += (target*f.knob["tilt"]-v["tip"])*(1-np.exp(-dt/.37))
    tilt = v["tip"]
    dt2 = min(dt,.18)
    v["speed"] += dt2*(4.9*(tilt-v["swirl"])-1.9*f.knob["viscosity"]*v["speed"])
    v["speed"] += v["impulse"]*drive
    v["impulse"] = 0.
    v["swirl"] = min(1.2,max(-1.2,v["swirl"]+dt2*v["speed"]))
    sway = np.tanh(1.36*v["swirl"])
    cap = min(1.,max(.16,s.togo/8))
    alive = min(1.,.12+3.4*f.energy)
    # Votives. The kick brings a wave of little wicks to their feet,
    # the offbeat air bends their tips sideways.
    i = v["altar"]
    r,wax = v["rail"][i],v["wax"]
    flame = .5+.5*np.sin(t*(1.2+2.7*wax)+wax*83)
    choir = (abs(r*5+.19*e.air-.17*tilt-np.round(r*5+.19*e.air-.17*tilt))<.094)
    gust = np.clip(1.3-abs(abs(r)-1.4*k)*3.5,0,1)
    row = (v["z"][i]>.7) | (wax>.64)
    paint(rgb,i,c["wick"],row*(choir | (wax>.91))*(.21+.44*flame+.39*gust+.18*voice))
    paint(rgb,i,c["glass"],gust*drive*row*(.44+.26*low)*(1-liquid))
    # The silver stopper and its two flanges slide from side to side.
    i = v["lid"]
    length = v["rail"][i]
    front = v["z"][i]>.74
    gap = abs(length-.46*tilt)
    metal = (gap<.21+.15*voice) | (abs(gap-.44)<.052)
    paint(rgb,i,c["glass"],metal*front*(.67+.27*low)*(1-.85*liquid*second))
    paint(rgb,i,c["silver"],(gap<.095)*front*(.52+.47*voice))
    # Clap rings the lip in two directions, through the depth rails.
    ring = abs(abs(length)-min(1.25,1.64*slap))
    paint(rgb,i,c["silver"],(ring<.146)*max(0.,1.08-slap)*(.25+.71*drive))
    i = v["joint"]
    upper = v["y"][i]>0
    high = v["x"][i]*tilt>0
    cross = v["diag"][i]
    paint(rgb,i,c["glass"],cross*(.09+.61*high+.18*voice))
    paint(rgb,i,c["silver"],(~cross)*upper*high*e.crack*.68)
    paint(rgb,i,c["blood"],(~cross)*(upper==second)*liquid*(.62+.44*low))
    # Through the front glass. The solid holds its thickness and has
    # one fissure through it even when the vial tips the other way.
    i = v["post"]
    left = v["side"]
    y = v["y"][i]*(-1 if second else 1)
    stuck = y+.20-.37*left*tilt-.065*np.sin(t*.4)
    width = .18+.15*low+.09*e.thump
    clot = (abs(stuck)<width)&(abs(stuck-.08)>.047)
    paint(rgb,i,c["clot"],clot*(1-liquid)*(.76+.48*drive))
    paint(rgb,i,c["glass"],(abs(abs(stuck)-width)<.045)*(1-liquid)*(.68+.28*voice))
    # A travelling caustic on each kick and a fixed long glint.
    glint = np.clip(1.2-abs(y+.74-1.93*k)*3,0,1)
    paint(rgb,i,c["glass"],v["glass"]*(.27+.26*voice)+glint*drive*(.75-.48*liquid))
    if liquid>.025:
        surface = -.17+.24*low+.62*left*sway+.12*burst+.13*e.thump
        surface += .06*np.sin(8*t+left*3+v["z"][i]*12)*abs(v["speed"])
        depth = surface-y
        # Small air pockets rise against the red, the spray above
        # follows a ballistic arc. The second spill falls upwards.
        hole = np.sin(14*y-5*t+7*left+9*v["z"][i])>.87
        pool = (depth>0)&(~hole)
        paint(rgb,i,c["blood"],pool*liquid*(.69+.29*burst+.26*low))
        paint(rgb,i,c["lip"],(abs(depth)<.092)*liquid*(.75+.24*burst))
        paint(rgb,i,c["wick"],(abs(depth)<.035)*liquid*.84)
        if e.snap or s.drop:
            v["foam"] = v["foam"][-3:]+[[0.,1 if sway>0 else -1,.52+.57*low]]
        for drop in v["foam"]:
            a,sign,height = drop
            path = 4*a*(1-a)*height
            beads = (left==sign)&(abs(depth+path)<.075)
            paint(rgb,i,c["lip"],beads*liquid*min(1.,(1-a)*3))
            drop[0] += dt
        v["foam"] = [d for d in v["foam"] if d[0]<1.]
    else:
        v["foam"].clear()
    rgb *= cap*s.light*(1-.18*h.shine)
    # A continuous spill joins the two columns, sliding into the
    # deeper end as the other one empties.
    if liquid>.025:
        plate = v["lid"] if second else v["altar"]
        xx = v["x"][plate]
        span = abs(xx-.40*sway)
        spill = (span<.43+.22*low+.28*burst)&(v["z"][plate]>.72)
        paint(rgb,plate,c["blood"],spill*liquid*s.light*cap)
        paint(rgb,plate,c["lip"],spill*(span>.53)*liquid*low*s.light*cap)
    # A syllable taps a pair of pale rings into the glass. The struck
    # side is broad, the answering side an octave of thin reflections.
    mark = v["pitch"]*1.17-.58
    d = abs(y-mark-left*tilt*.24)
    struck = left==v["chant"]
    ring = (struck & (d<.085+.12*voice)) | (~struck & (abs(d-.23)<.046))
    paint(rgb,i,c["silver"],ring*s.hero_light*(.21+.85*voice))
    paint(rgb,i,c["wick"],(d<.073)*struck*s.hero_light*voice)
    rgb *= alive*(.45+.55*cap)
