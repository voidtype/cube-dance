"""Muja grows a bismuth crystal. A brass tread appears under each pluck,
folding over a pink right angle. In the breaks only the blue mould and one
bright, growing elbow remain. At the drop the steps invert, punching nested
square rims out through the depth rails. Next time they interleave like drawers
opening from opposite ends, then split into four independent stairways."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Muja - Original Mix", "artist": "Avicii", "bpm": 128.0, "seconds": 430}
SWATCHES = {"rose": "#fc236a", "brass": "#ffa625", "blue": "#2868ac", "glint": "#fff0b4"}
KNOBS = {"tread": Knob(1., .5, 1.55), "depth": Knob(1., .3, 1.7)}
PADS = {"invert": Pad("toggle", "rose"), "extrude": Pad("fire", "brass")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    X, Y, Z = abs(x), abs(y), abs(z)
    # On the two faces, measure from an elbow along either arm of the L.
    rim = (Z >= np.minimum(X,Y))
    axis = X < Y
    side = (x > 0).astype(int) + 2*(y > 0)
    edges = []
    for take in (rim & (z>0), rim & (z<0)):
        i = np.flatnonzero(take)
        out = np.maximum(X,Y)[i] > .9
        run = 1-np.minimum(X,Y)[i]
        edges.append((i, run, side[i], axis[i], out, cube.diagonals[i]))
    j = np.flatnonzero(~rim)
    return dict(score=Score(), hero=Hero("lead", 325, 815), edges=edges,
                links=(j, (1-z[j])*.5, side[j]), age=99., kick=9., clap=9.,
                hit=9., corner=0, start=0, pitch=.4, notes=0, bass=0.,
                clock=0., growth=np.zeros(4, np.float32))


def add(rgb, i, col, amount):
    j = np.flatnonzero(amount>.005)
    if j.size:
        rgb[i[j]] += col*amount[j,None]


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,815), age=99., kick=9., clap=9., hit=9.,
                 clock=0., start=0, notes=0, bass=0.)
        v["growth"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    if s.drop:
        v.update(start=e.beats, notes=0)
        v["growth"][:] = 1
    n = e.beats-v["start"]
    scene = (s.scene+max(0,s.drops-1))%4
    pair = n//8%2
    flip = bool(n//16%2) ^ f.pad["invert"].active
    v["age"] = 0. if s.drop or f.pad["extrude"].pressed else v["age"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["hit"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.15))
    low = v["bass"]
    age, k, clap = v["age"], v["kick"], v["clap"]
    burst = min(1., max(0., (10-age)/2))
    go = max(s.drive,burst)
    build = min(1.,max(0.,1-s.togo/12))
    turn = (bool(s.drops) and s.storm>.61 or burst>0) ^ flip
    # One clean new elbow on every attack, including joined changes of pitch.
    v["growth"] *= np.exp(-b/(5+5*go))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["hit"]>.26) or s.drop:
        v["notes"] += 1
        pick = ((0,3,1,2),(2,3,0,1),(1,2,3,0),(3,1,0,2))[scene][v["notes"]%4]
        v.update(corner=pick, pitch=h.pitch, hit=0.)
        v["growth"][pick] = 1.
    hit = max(np.exp(-v["hit"]/.46), .75*h.level)
    knock = max(0.,1-k/.87)
    cut = max(0.,1-clap/.73)
    tick = max(0., 1-abs(f.audio.beat-.51)*6)*min(1., e.air*3)
    width = f.knob["tread"]
    light = s.light*(1-.83*build)*(.78+.22*burst)
    for back,(i,d,corner,rail,out,lace) in enumerate(v["edges"]):
        base = (.46*burst) if back else 1.
        if base < .04:
            continue
        diag = ((corner==0)|(corner==3)) == bool(pair)
        if back:
            diag = ~diag
            base = base*diag
        # Each tread drops to another strip. Six diminishing widths, with a
        # clean kerf between neighbours. The kick stamps the bottom pair,
        # the clap cuts back the roof, and bass steps the vertical shelves.
        floor = rail & (corner<2)
        roof = rail & ~floor
        motion = np.where(floor, knock, np.where(roof,cut,low))
        off = np.floor(motion*5)*.023
        if scene==2:
            off *= np.where(diag,-1.,1.)
        u = (1-d if turn != bool(back) else d) + .077*out + off
        step = u*(4 if scene!=3 else 6)
        level = np.floor(step)
        face = step-level
        reach = .25+.06*go+.28*diag+.29*v["growth"][corner]+.18*motion
        reach = reach*(1-.45*build)+.14*burst
        rim = (u<reach) & (face<width*(.54-.058*level)) & ~lace
        power = (.36+.42*go+.25*motion+.25*burst)*base*light
        add(rgb,i,c["blue"],rim*power*~((level%2==0)^diag))
        add(rgb,i,c["rose"],rim*((level%2==0)^diag)*power*.98)
        add(rgb,i,c["brass"],rim*(face<.078)*power*.9)
        shove = np.where(floor, 1-knock, np.where(roof,cut, .12+.71*low))
        blade = (abs(d-shove)<.105)*motion*base*light
        add(rgb,i,c["rose"],blade*(.4+.8*go))
        add(rgb,i,c["glint"],lace*(tick+.54*burst)*diag*base*light)
        if not back:
            # Keep the hot cut distinct from the tread behind it.
            hand = (corner==v["corner"]) | ((corner==3-v["corner"]) & (burst>.5))
            length = .31+.32*v["pitch"]+.16*hit
            elbow = hand & (d<length) & (~lace | (hit>.6))
            shine = elbow*hit*s.hero_light
            rgb[i] *= (1-.86*shine[:,None])
            add(rgb,i,c["brass"],shine*1.2)
            add(rgb,i,c["glint"],shine*((abs(d-length)<.13)|out)*.92)

    # The four corners of each hollow square travel as a unit on the rails.
    i, z, side = v["links"]
    split = (side==0)|(side==3)
    travel = (age if age<99 else v["clock"])*.25
    travel *= f.knob["depth"]
    if scene==1:
        z = np.where(split,z,1-z)
    elif scene==2:
        z = z+.25*side
    elif scene==3:
        z = abs(z-.5)*2
    q = (z*3 + (1 if flip else -1)*(travel*3+.38*low))%1
    power = (.34*go+.19*s.storm+.48*burst)*light*(split==bool(pair) if not burst else 1.)
    add(rgb,i,c["rose"], (q<.28*width)*power)
    add(rgb,i,c["brass"], (q<.13)*power)
    add(rgb,i,c["glint"], (q>.88)*tick*go*light)
    rgb *= min(1.,.32+3*f.energy)
