"""A dry brick of instant noodles tucked in the foot of the cube. The amber
waterline rises on the sub, turning the sharp crimps into loose, rolling loops.
Each clear low note picks up another bend. The break draws the water back down,
the drums bring it to the boil and at the last lift one unbroken strand is
pulled up a front post and right over the lip, trailing little drops of soup."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Instant", "artist":"Calibre", "bpm":172.01, "seconds":111}
SWATCHES = {"noodle":"#ffd556", "starch":"#fff8bd", "broth":"#ff7302", "chilli":"#e93305"}
KNOBS = {"curl":Knob(1,.55,1.55), "simmer":Knob(1,.38,2.)}
PADS = {"slurp":Pad("fire","starch"), "drain":Pad("hold","broth")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # Run a continuous coordinate up either way from the middle of the sill.
    # The two visible rows of LEDs on a truss are the two sides of a fold.
    post = cube.posts
    horiz = cube.rails & (abs(z)>.99)
    base = (y<0)&~post
    u = np.where(post,(y+2.3)*np.sign(x),np.where(base,x,np.sign(x)*(4.6-abs(x))))
    rail = np.where(post,abs(x),abs(y))
    loop = np.flatnonzero(post|horiz)
    depth = np.flatnonzero(cube.rails & ~horiz)
    corner = np.flatnonzero(cube.corners)
    return dict(score=Score(),hero=Hero("lead",265,510),loop=loop,u=u[loop],
                level=y[loop],front=z[loop]>0, fold=np.sign(rail[loop]-1.15),
                post=post[loop],out=abs(z[loop])>1.15,
                depth=depth,z=z[depth],bottom=y[depth]<0,side=np.sign(x[depth]),
                corner=corner,lacing=cube.diagonals[corner],cy=y[corner],cz=z[corner],
                cx=np.sign(x[corner]),seed=cube.rng.random(len(depth)).astype(np.float32),
                flow=0.,water=.0,soak=0.,poke=9.,whip=9.,lift=99.,kick=9.,pitch=.4,
                hand=1,note=0.,turn=1,boil=99.,t=0.,bass=0.,origin=0)


def put(rgb,i,tone,w):
    k = np.flatnonzero(w>.01)
    rgb[i[k]] += tone*w[k,None].astype(np.float32)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",265,510),water=0.,soak=0.,poke=9.,whip=9.,
                 lift=99.,kick=9.,boil=99.,flow=0.,origin=0,bass=0.,t=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["lift"] += b
    v["boil"] += b
    if e.drop and v["boil"]>24:
        v["boil"] = 0.
    if s.drop or f.pad["slurp"].pressed:
        v.update(lift=0.,hand=-v["hand"],origin=e.beats)
    v["poke"] += b
    if h.note or (h.on and v["poke"]>.33 and abs(h.pitch-v["pitch"])>.14):
        v.update(poke=0.,pitch=h.pitch,turn=-v["turn"])
        v["note"] = v["turn"]*(.26+2.6*h.pitch)
    v["whip"] = 0. if e.snap else v["whip"]+b
    v["kick"] = 0. if e.kick else v["kick"]+b
    p,k,a = v["poke"],v["kick"],v["whip"]
    picked = max(np.exp(-p/.73),h.level)
    kick,snap = np.exp(-k/.58),np.exp(-a/.66)
    age = v["lift"]
    pull = min(1.,max(0.,(13-age)/3))
    boil = max(pull,min(1.,max(0.,(10-v["boil"])*.5)))
    drive = max(s.drive,boil)
    n = e.beats-v["origin"]
    act = n//32%3
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.24))
    bass = v["bass"]
    # The brick does not stiffen again when the water drains away.
    v["soak"] = min(1.,v["soak"]+b*(.003+.014*drive))
    target = min(1.,.06+.23*v["soak"]+drive*(.31+.38*bass)+.21*boil)
    if f.pad["drain"].held:
        target = 0.
    v["water"] += (target-v["water"])*(1-np.exp(-b/(1.6 if target>v["water"] else 3.8)))
    v["flow"] += b*f.knob["simmer"]*(.32+drive*(.65+1.19*bass))
    t,w = v["flow"],v["water"]
    line = -1.15+1.88*w
    i,u,y = v["loop"],v["u"],v["level"]
    face = v["front"]
    side = np.sign(u)
    # Moving meniscus. Two wakes climb from the point where the kick
    # struck the broth. The hot surface follows the sub with a little lag.
    surface = line+.18*np.sin(2.6*u+.63*t)+.26*kick+.09*side*np.cos(t)
    wet = np.clip((surface-y+.14)*3.5,0,1)
    soften = np.minimum(1.,v["soak"]+.5*wet)
    length = 1.18+2.12*w+.34*kick+.46*boil
    wrapped = abs(u)<length+.15*np.sin(t+side)
    curve = u*(12.6-7.8*soften)*f.knob["curl"]
    curve += soften*(1.28*np.sin(2.4*u-t)+t*(1 if n//16%2 else -1))
    wave = np.sin(curve+.7*(~face))
    # As the noodle bends across a truss, leave a tiny bridge on both rows.
    strand = (wave*v["fold"]>-.045)&wrapped
    shadow = (np.sin(curve*.79+t)*v["fold"]>.64)&(wet>.25)&wrapped&face
    gain = np.where(face,.63+.24*drive,.23*drive*v["out"]*(side==v["turn"]))
    put(rgb,i,c["noodle"],strand*gain*(.71+.23*bass))
    put(rgb,i,c["chilli"],shadow*gain*(.42+.55*kick))
    waterline = abs(y-surface)
    put(rgb,i,c["broth"],(waterline<.11+.09*bass)*v["post"]*face*(.36+.63*drive))
    ripple = abs(abs(u)-2.84*k)
    put(rgb,i,c["broth"],(ripple<.38)*face*drive*(.3+.69*kick))
    # Steam peels off the water in opposite arcs on the snare.
    curl = y-line-(1.32-.32*side)*a+.24*np.cos(3.4*a+side)
    put(rgb,i,c["starch"],(abs(curl)<.21)*v["post"]*face*snap*drive)
    roof = abs(u)>3.45
    steam = abs(abs(u)-3.56-min(1.,a*1.17))
    put(rgb,i,c["noodle"],roof*face*(steam<.31)*drive*(.08+.8*snap))
    # Side folds sink and resurface in the amber liquid.
    j,z = v["depth"],v["z"]
    slosh = np.sin(6.6*z+v["side"]*t)
    pool = v["bottom"] & (slosh>.13) & (z>-.15-.85*w)
    put(rgb,j,c["broth"],pool*(.26+.58*bass+.23*kick))
    foam = ~v["bottom"] & (v["seed"]>.8) & (np.sin(5*z-t)>.12)
    put(rgb,j,c["starch"],foam*(.16+.74*e.air)*drive)
    j = v["corner"]
    low = v["cy"]<0
    near = v["cz"]>0
    put(rgb,j,c["broth"],low*near*~v["lacing"]*(.36+.57*wet.mean()+.27*kick))
    put(rgb,j,c["chilli"],low*near*v["lacing"]*drive*(.32+.55*bass))
    put(rgb,j,c["noodle"],~low*near*v["lacing"]*snap*drive)
    wind = min(1.,max(0.,s.togo/8))
    rgb *= (.27+.73*wind)*s.light
    # A note plucks one crimp out of the broth. It slides up a little
    # while held, and throws its reflection the other way in the second act.
    centre = v["note"]+.31*v["turn"]*min(1.,p)
    d = abs(u-centre)
    if act==1 and drive>.5:
        d = np.minimum(d,abs(u+centre))
    put(rgb,i,c["starch"],(d<.23+.19*h.level)*picked*face*s.hero_light)
    if pull:
        # One side is pulled tight, leaving the slack in the other.
        path = u*v["hand"]
        tip = min(4.64,.65+age*1.35)
        taut = face & (path>-.4) & (path<tip)
        curl = np.sin(5*path+2.4*t)
        rgb[i[taut]] *= .14
        put(rgb,i,c["noodle"],taut*pull*(.53+.27*curl))
        put(rgb,i,c["starch"],taut*(v["out"] | (path>tip-.62))*pull*.86)
        put(rgb,j,c["noodle"],near*(v["cx"]==v["hand"])*(low | (tip>3.27))*pull)
        put(rgb,i,c["broth"],(path<0)*face*(np.cos(7*path+t)>.4)*pull)
    rgb *= min(1.,.32+3*f.energy)*(1+.19*boil)
