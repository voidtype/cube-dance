"""Shatter. A Prince Rupert's drop balances in a lower front corner, green
glass with a hair of light curled over the roof. The snare's black hammer
can't break it. High notes send glints out to the pincers. One nip releases
a white crack, the bulb explodes into needles, and chips bounce on the sub.
Later drops fracture two tails together and put the shards back in reverse."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shatter", "artist": "The Upbeats", "bpm": 172.0, "seconds": 338}
SWATCHES = {"edge": "#00ff89", "bottle": "#00824e", "glint": "#cbfff2",
            "jaw": "#b343ff", "stress": "#5520ce"}
KNOBS = {"fracture": Knob(1.,.55,1.6), "bulb": Knob(1.,.72,1.32)}
PADS = {"nip": Pad("fire","glint"), "twins": Pad("toggle","edge")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # Positive distances run up the narrow neck, over the top and around
    # the far jaw. Negative ones measure each ray out from the bulb.
    halves = []
    for sign in (-1,1):
        u = sign*x
        r = np.sqrt((u-1.15)**2+(y+1.15)**2+(z-1.15)**2)
        post = (u>.96)&(z>.96)
        crown = (y>.96)&(z>.96)
        end = (y>.96)&(u<-.96)
        along = np.select([post, crown, end], [1.15+y,3.45-u,5.75-z], default=-9.).astype(np.float32)
        fibre = np.where(post,(z>1.18)&(u>1.18),np.where(crown,(y>1.18)&(z>1.18),u<-1.18))
        fibre &= ~cube.corners | cube.diagonals
        keep = (r<1.36)|(along>0)
        i = np.flatnonzero(keep)
        halves.append((i,r[i],along[i],fibre[i],cube.diagonals[i],y[i]))
    # Each sliver has its own direction, size and initial upward velocity.
    run = np.zeros(cube.n,int)
    for j,part in enumerate(cube.runs):
        run[part] = j
    seed = cube.rng.random(len(cube.runs)).astype(np.float32)[run]
    flat = np.where(abs(x)<abs(z),x,z)
    coord = np.where(cube.posts,y,flat)
    return dict(score=Score(), hero=Hero("lead",365,1490), halves=halves, x=x, y=y, z=z,
                face=(z>.93), along=coord, seed=seed, cross=cube.diagonals, post=cube.posts,
                corner=cube.corners, grain=cube.rng.random(cube.n).astype(np.float32),
                bang=99., kick=9., snap=9., note=9., hand=0, point=2., pitch=.5,
                first=0, number=0, clock=0., spin=0., low=0., side=0)


def add(rgb, tone, a):
    for j in range(3):
        rgb[:,j] += a*tone[j]


def render(f,rgb):
    st, c = f.state,f.colour
    if f.discontinuity:
        st.update(bang=99., kick=9., snap=9., note=9., first=0, number=0,
                  clock=0., spin=0., low=0., hero=Hero("lead",365,1490))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        st.update(first=e.beats, number=s.drops)
        if f.track and f.track.phrase:
            st["number"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12*s.span)
    n, number = e.beats-st["first"], st["number"]
    scene = (s.scene+number)%4
    st["clock"] += b
    t = st["clock"]
    st["bang"] = 0. if s.drop or f.pad["nip"].pressed else st["bang"]+b
    age = st["bang"]
    surge = min(1.,max(0.,(10-age)*.5))
    drive = max(s.drive,surge)
    if not number:
        drive *= .26+.74*min(1.,s.opened/42)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    k,a = st["kick"], st["snap"]
    if e.snap:
        st["hand"] ^= 1
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.16))
    low = st["low"]
    st["spin"] += b*(.12+.63*low)*(-1 if n//8%2 else 1)
    st["note"] += b
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.21 and st["note"]>.27):
        st.update(point=.86+3.52*h.pitch,pitch=h.pitch,note=0.,side=1-st["side"])
    flash = max(np.exp(-st["note"]/.48),h.level*.7)
    twin = f.pad["twins"].active or (number%2==0 and number>0 and drive>.4)
    root = ((number//2)+(n//32 if age>16 and drive>.55 else 0))%2
    x,y,z,front = st["x"],st["y"],st["z"],st["face"]
    u,rnd = st["along"],st["seed"]
    # After the nip the glass flies apart in long triangular splinters.
    # The sub folds the spray into a rotating facet, the kick throws the
    # pieces up again. In the second half the same pieces fall upwards.
    broken = max(surge,drive*(.94 if number else .25))
    kick = min(k,1.)
    hop = 4*kick*(1-kick)
    spin = st["spin"]
    shard = u*(1.25+.72*(scene%2)) + rnd*1.2
    if scene==2:
        shard = abs(u)*2.1 + rnd
    slide = np.where(st["post"], (.32+.7*rnd)*hop, spin*np.sign(y))
    phase = shard-slide*(1 if number<3 else -1)
    cut = abs(phase-np.rint(phase))
    width = (.058+.053*low+.048*surge)*f.knob["fracture"]
    screen = front | ((z>-.88)&(rnd<.54)) | ((z<-.9)&(rnd<.24)&(n//16%2==1))
    chips = (cut<width)&screen&~st["corner"]
    add(rgb,c["edge"],chips*(.49+.38*low+.11*hop)*broken)
    add(rgb,c["glint"],chips*(cut<.036)*(.29+.42*e.air)*broken)
    # A heavy kick lifts a wedge of purple backing away from the floor.
    lift = y+1.19-hop*(.62+1.05*low)
    wedge = (abs(lift)<.19+.18*e.thump)&(front | (abs(z)<.8))
    add(rgb,c["stress"],wedge*(.25+.74*drive)*(k<.95))
    # In the loud verses a tilted plane of compression travels between
    # the two bulbs, cutting a second set of facets with the bass.
    plane = x*np.sin(spin)+y*np.cos(spin)+.38*z
    band = (abs(plane)<.12+.23*low)&(front | st["cross"] | (abs(z)<.95))
    add(rgb,c["bottle"],band*drive*(.55+.58*low))
    add(rgb,c["jaw"],band*(abs(plane)<.062)*broken*.68)

    if age<9.:
        # The shock refracts round the back, bouncing off alternate facets.
        d = np.sqrt((x+(1-2*root)*1.15)**2+(y+1.15)**2+(z-1.15)**2)
        ring = abs(d-(age*1.35)%4.3)
        add(rgb,c["edge"], (ring<.36)*(rnd<.72)*surge*.76)
        add(rgb,c["glint"], (ring<.12)*surge*.62)
    build = max(0.,min(1.,1-s.togo/16))
    for hand,(i,r,path,fibre,cross,height) in enumerate(st["halves"]):
        main = hand==root
        if not (main or twin or (number and drive>.5 and (surge or n//8%2))):
            continue
        amp = 1. if main else .82 if twin else .58
        glass = np.zeros((len(i),3),np.float32)
        radius = (.58+.13*low+.07*np.sin(t*.74+hand))*f.knob["bulb"]
        # Snare impact. Dark rectangular bite with two violet striking faces.
        hit = max(0.,1-a/.86)
        edge = radius-.16+1.25*(1-hit)**2
        hammer = abs(r-edge)
        solid = (r<radius)&(r>.24)
        stress = abs(r-radius)<.082
        # Pull the fragments back together a side at a time.
        whole = min(1.,max(0.,(age-3.4-hand*.8)/2.6))
        if not main and not twin:
            whole *= .48
        if age<.41:
            whole = 1.
        if age>10 and number and drive>.6:
            whole *= .52+.48*(st["hand"]==hand)
        add(glass,c["bottle"], solid*whole*(.82+.27*e.thump))
        add(glass,c["edge"], (stress | ((r<.36)&cross))*whole*(.75+.23*low))
        add(glass,c["glint"], (abs(r-radius*.7)<.054)*whole*(.51+.35*h.level))
        tail = (path>radius)&(path<4.98)
        if number and drive>.5:
            tail &= ((path-.32*spin)%1.45<.67) | (age<.41)
        if not (main or twin):
            tail &= False
        add(glass,c["edge"], tail*fibre*(.32+.14*h.shine)*whole)
        if main or twin:
            gap = abs(path-4.74)
            jaw = .09+.65*(1-build)**2
            add(glass,c["jaw"], (abs(gap-jaw)<.16)*(.56+.41*build)*whole)
        if hit and (main or twin or hand==st["hand"]):
            glass[hammer<.21] = 0.
            add(glass,c["jaw"], (abs(hammer-.22)<.088)*hit)
            add(glass,c["glint"], (r>edge+.25)*(r<edge+.64)*cross*hit)
        if age<4.8 and (main or twin):
            # Crack travels from the pincers to the foot in under half
            # a beat. The first shell holds still before the dust falls.
            crack = 4.78-11.4*age
            add(glass,c["glint"], (abs(path-crack)<.56)*1.1)
            burst = max(0.,age-.36)
            ray = r+max(0.,burst-1.1)**2*.38*np.sign(-height)
            size = min(1.47,.32+2.22*burst)
            splinter = (ray<size)&(ray>.19)&(st["seed"][i]>.27)
            add(glass,c["edge"],splinter*max(0.,1-burst/3.9))
            add(glass,c["glint"],(abs(ray-size)<.12)*max(0.,1-burst/2.8))
            add(glass,c["edge"],(st["grain"][i]>.78)*(r<1.25)*(burst>1.)*max(0.,1-burst/4))
        # Each high attack throws a sliver to its pitch on the glass.
        tip = st["point"] + (.36 if st["side"] else -.36)*min(1.,st["note"])
        gleam = (abs(path-tip)<.17+.21*flash)
        add(glass,c["glint"],gleam*flash*(1.16 if main else .6))
        rgb[i] += glass*amp
    rgb *= (.22+.78*min(1.,3.5*f.energy))*max(s.light,.68*s.hero_light)*(.19+.81*min(1.,max(0.,s.togo/8)))
