"""A tabi sock slides across a gold Noh stage, poised on the toe until the stomp.
A buried clay jar sings up through the boards and the rafters knock back.
Both feet land together at the drop. Four jars answer in canon, one breaks,
and at the second landing the broken halves run up and down past one another."""
import numpy as np
from cube_dance.songkit import Hero, Score


API = 1
SONG = {"title": "Temple Stomp", "artist": "Pola & Bryson", "bpm": 174.0, "seconds": 205}
SWATCHES = {"tabi": "#fff6dc", "wood": "#ffad29", "clay": "#d32f09",
            "kiln": "#ff5613", "lacquer": "#930e08", "glaze": "#35dcc4"}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Unroll the front boards and the two posts into one continuous U.
    front = (z > .74) & (cube.posts | (y < -.74))
    u = np.where(cube.posts, np.sign(x)*(2+y), x)
    across = np.where(abs(x)<abs(z), x, z)
    jar = (x < 0).astype(int) + 2*(z < 0)
    r = np.sqrt((1-abs(x))**2 + (1-abs(z))**2 + (y+1)**2)
    return dict(hero=Hero("lead", 282, 650), score=Score(), x=x, y=y, z=z,
                foot=np.flatnonzero(front), u=u[front],
                floor=np.flatnonzero(cube.rails & (y<0)), d=across,
                roof=np.flatnonzero((y>.74) & ~cube.posts),
                post=np.flatnonzero(cube.posts), jar=jar, r=r,
                outer=(abs(x)+abs(z)>1.78), cross=cube.diagonals,
                time=0., age=9., tap=9., knock=9., low=0., step=0, side=1,
                toe=.15, aim=.15, land=0, start=0, turn=1, waves=[])


def ink(rgb, idx, colour, val):
    j = np.flatnonzero(val > .01)
    rgb[idx[j]] += colour * val[j, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",282,650), age=9., tap=9., knock=9., waves=[],
                 start=0, land=0, time=0., toe=.15, aim=.15, step=0, low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    if s.drop:
        v.update(start=e.beats, land=s.drops, waves=[], step=0)
        if f.track and f.track.phrase:
            v["land"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    echo = n//8%2
    swap = n//16%2
    act = s.scene%3
    second = v["land"] >= 2
    fan = min(1.,max(0.,(10-s.since)/2))
    phrase = f.track.phrase.kind if f.track and f.track.phrase else ""
    hush = phrase in ("intro","down","outro") or s.calm>5
    go = max(s.drive*(.27 if hush else 1.),fan)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.17))
    bass = min(1.,v["low"]*1.25)
    v["tap"] = 0. if h.note else v["tap"]+dt
    v["knock"] = 0. if e.snap else v["knock"]+dt
    if e.snap:
        v["turn"] *= -1
    if h.note:
        v["side"] *= -1
        v["aim"] = v["side"]*(.38 + .98*h.pitch)
    if e.kick or s.drop:
        v["age"] = 0.
        v["step"] += 1
        side = (v["step"]+swap)%2
        v["aim"] = (1-2*side)*.88
        if go>.35 or v["step"]%2:
            v["waves"].append([0.,side])
    else:
        v["age"] += dt
    if v["age"]>2.5:
        v["aim"] = 1.21*np.sin(v["time"]*.39)
    v["toe"] += (v["aim"]-v["toe"])*(1-np.exp(-dt/(.09 if go>.55 else .6)))
    k, t = v["age"], v["time"]
    x,y,z = v["x"],v["y"],v["z"]
    # The cypress floorboards spread under the sole. Dark joints are fixed
    # to the stage while a pair of pressure fronts races into the wings.
    i = v["floor"]
    d = v["d"][i]
    weight = np.where(z[i]>.74,1.,.64*fan*(z[i]>-.6))
    boards = (np.abs(d*3-np.rint(d*3)) < .24)
    ink(rgb,i,c["wood"],boards*weight*(.32+.37*bass)*((z[i]>0) | (go>.5)))
    hit = np.abs(abs(d)-min(1.,k*1.45))
    ink(rgb,i,c["tabi"], (hit<.19)*weight*max(0.,1.-k)*.87)

    # The resonators have a hollow mouth and a hot lip. The broken jar
    # loses its middle and shows a turquoise seam along the cross brace.
    split = second or (s.drops and s.since>5 and (echo or act==2))
    broken = (v["jar"]==swap) & bool(split)
    radius = .26 + .32*bass + .09*fan
    r = v["r"]
    pot = (r < radius) & (((z>.7) & ((v["jar"]==v["step"]%2) | (go>.55))) | (fan>.45)) & ~(broken & ~v["outer"])
    rgb[pot] += c["clay"]*(.33+.49*go+.29*bass)
    rgb[pot & (r>radius-.095)] += c["wood"]*(.44+.4*go)
    rgb[broken & v["cross"] & (y<0)] += c["glaze"]*(.35+.6*go)

    # Each kick sounds first on the struck post, then on the far side.
    # A snare bounces the rings back down in alternating phrases.
    i = v["post"]
    jar = v["jar"][i]
    up = (1+y[i])*.5
    ring = np.zeros_like(up)
    rim = np.zeros_like(up)
    for a,side in v["waves"]:
        lag = (jar%2 != side)*(.14 if fan else .34)+(jar>=2)*(.32 if echo else .48)
        age = a-lag
        progress = age*(.81 if act==1 else 1.03)
        path = 1-up if swap and act==2 else up
        if second or (split and act!=1):
            path = np.where(broken[i] ^ v["outer"][i], 1-path, path)
        gap = progress-path
        power = np.clip((2.-age)*1.4,0,1)*np.where(jar==side,1.,go*.86*((jar<2) | (jar%2==side) | (fan>.2)))
        ring = np.maximum(ring, ((gap>0)&(gap<.15+.065*bass))*power)
        rim = np.maximum(rim, ((abs(gap)<.052) | (abs(gap-.31)<.024))*power)
    v["waves"] = [[a+dt,j] for a,j in v["waves"] if a<2.6]
    ink(rgb,i,c["glaze"] if second else c["kiln"],ring)
    ink(rgb,i,c["glaze"] if split and not second else c["wood"],rim)
    # Knock two wooden clappers together across the lintel, then let
    # a staggered set of gold pendants swing in the gaps between hats.
    i = v["roof"]
    q = v["d"][i]
    a = v["knock"]
    face = np.where(z[i]>.74,1.,.68*go*((x[i]*v["turn"]>.75) & (z[i]>-.6) & (go>.5)))
    knock = abs(abs(q)-abs(.92-1.8*a)) if not echo else abs(q-v["turn"]*(2*a-.92))
    ink(rgb,i,c["wood"], (knock<(.17 if not echo else .30))*face*max(0.,1.2-a)*(go>.3))
    bell = np.abs(np.sin(8*q+.42*np.sin(t*1.4)))<.34
    ink(rgb,i,c["lacquer"],bell*face*(.58+.4*go))
    ink(rgb,i,c["wood"],bell*face*(.16+e.air)*(.36+.64*go))
    if fan:
        ink(rgb,i,c["kiln"],(abs(q)<.68)*face*fan*.83)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))

    # Heel, gap, bright split toe. In the air the heel tucks up a post.
    i = v["foot"]
    toe = v["toe"]
    if fan:
        toe = .85+.44*np.sin(np.pi*min(1.,k))
    off = (v["u"]-toe)*(1 if toe>=0 else -1)
    if fan or (go>.5 and (echo if not second else swap)):
        off = np.abs(v["u"])-abs(toe)
    shape = ((off>-.42)&(off<-.12)) | ((off>-.07)&(off<.15+.14*h.level))
    ink(rgb,i,c["tabi"],shape*s.hero_light*(.67+.53*max(h.level,np.exp(-v["tap"]/.32),fan)))
    rgb *= min(1.,.12+3.6*f.energy)
