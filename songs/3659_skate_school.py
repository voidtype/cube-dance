"""A dolphin balances on four tangerine wheels. Its white grin snaps up
on a squeak and the tail pumps the skate along on the bass. A snare sends
a flipper windmilling. The wheels lock at the drop and the dolphin rolls
belly up across the lintel, plunges down the far post and throws up lemon
spray. On the return two dolphins dive nose to nose and rebound."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dolphin On Wheels", "artist": "Kill The Noise/Dillon Francis", "bpm": 130.0, "seconds": 174}
SWATCHES = {"back": "#0073cc", "fin": "#14ccf6", "grin": "#d4faff",
            "tyre": "#ff5705", "spray": "#ffdc0e"}
KNOBS = {"wobble": Knob(1., 0., 2.), "wheels": Knob(1., .45, 1.5)}
PADS = {"dive": Pad("fire", "spray"), "squeak": Pad("fire", "grin")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Unroll the proscenium from the left skate, one unit per edge.
    r = np.maximum(np.maximum(abs(x),abs(y)),.01)
    u,v = x/r,y/r
    along = np.where(abs(u)>abs(v),np.where(u<0, .5+.5*v, 2.5-.5*v),
                     np.where(v>0,1.5+.5*u,3.5-.5*u))
    front = np.flatnonzero((z>.93)&(cube.posts|cube.corners|(abs(x)<.99)))
    depth = np.flatnonzero(cube.rails & (abs(z)<.99) & (abs(x)>1.))
    floor = np.flatnonzero(cube.rails & (y<0))
    post = np.flatnonzero(cube.posts)
    return dict(hero=Hero("lead", 490, 1570), score=Score(), front=front, u=along[front],
                depth=depth, inwards=(1-z[depth])*.5, high=y[depth]>0,
                floor=floor, road=np.where(abs(x[floor])<abs(z[floor]),x[floor],z[floor]),
                post=post, up=.5+.5*y[post], near=z[post]>0, side=np.sign(x[post]),
                outer=(z[front]>1.18)|(abs(x[front])>1.18), diagonal=cube.diagonals[front],
                coast=99., sideway=1, roll=0., kick=9., clap=9., dive=99., note=9.,
                pitch=.45, turn=0, low=0., two=False, last=-1, landed=99.)


def add(rgb, i, tone, light):
    j = np.flatnonzero(light>.006)
    if j.size:
        rgb[i[j]] += tone*light[j,None].astype(np.float32)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",490,1570), coast=99., sideway=1, roll=0., kick=9., clap=9., dive=99.,
                 note=9., pitch=.45, turn=0, low=0., two=False, last=-1, landed=99.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        a.update(turn=e.beats, last=0, two=s.drops%2==0)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            a["two"] = sum(p.kind=="chorus" and (not k or ph[k-1].kind!="chorus")
                           for k,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.1)>=2
    n = e.beats-a["turn"]
    act = (s.scene+int(a["two"]))%3
    a["coast"] += b
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["clap"] = 0. if e.snap else a["clap"]+b
    a["note"] += b
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.18 and a["note"]>.21) or f.pad["squeak"].pressed:
        a.update(note=0.,pitch=h.pitch)
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-b/.12))
    bass = a["low"]
    kick = np.exp(-a["kick"]/.37)
    snap = np.exp(-a["clap"]/.45)
    squeal = max(.68*h.level,np.exp(-a["note"]/.56))
    go = max(s.drive, min(1.,max(0.,(12-s.since)/3)))
    a["roll"] += b*(.19+.26*go+.74*kick+.28*bass)*(-1 if f.reverse else 1)
    a["landed"] += b
    a["dive"] += b
    # One long flip, then shorter tricks in answer to the kicks.
    interval = 8 if act==1 else 16
    trick = e.beat and s.storm>.58 and n%interval==0 and n!=a["last"] and a["dive"]>5
    if trick or s.drop or f.pad["dive"].pressed:
        a.update(dive=0.,last=n,landed=99.,coast=99.)
    speed = 1.37 if a["two"] else 1.
    if a["dive"]*speed>=3.14 and (a["dive"]-b)*speed<3.14:
        a["landed"] = 0.
        a["sideway"] *= -1
    t = a["dive"]*speed
    flying = t<3.14
    # Every other bar the skate runs across the sill. The body folds
    # back along the floor, then springs upright on the opposite post.
    if not flying and e.beat and n%8==5 and (n//8%2 or not a["two"]) and s.togo>4:
        a["coast"] = 0.
    if a["coast"]-b<1.1<=a["coast"]:
        a["sideway"] *= -1
    coast = max(0.,1-abs(a["coast"]-1.1)/1.1)
    land = a["landed"]
    boost = max(0.,min(1.,(10-s.since)/2))
    live = min(1.,.18+f.energy*3.2)
    light = live*s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*(1+.28*boost)
    star = live*s.hero_light*(.45+.55*min(1.,max(0.,s.togo/6)))

    # Four rotating wheels. Kicks spread the axles and send the spare
    # wheels through the depth rails, front to rear and back.
    i = a["floor"]
    road = a["road"]
    shift = .27*np.sin(2.7*a["roll"])*f.knob["wobble"]
    shift = shift*.48 - .25*a["sideway"]*(1-coast)
    wheel = (road-shift)/(.32+.084*kick)
    radius = abs(wheel-np.floor(wheel)-.5)
    tyre = (radius<.32*f.knob["wheels"]) & (abs(wheel)<2.)
    spoke = abs(radius-.22*abs(np.sin(12*a["roll"])))<.055
    weight = np.where(f.cube.xyz[i,2]>1.,.87,.11+.35*go)
    if flying:
        weight *= .04
    add(rgb,i,c["tyre"],tyre*weight*light*(.7+.38*kick))
    add(rgb,i,c["spray"],tyre*spoke*weight*light*.74)
    i,d = a["depth"],a["inwards"]
    skid = abs(d-(.02+1.15*a["kick"]))<.155
    if n//8%2:
        skid = abs(1-d-(.02+1.15*a["kick"]))<.16
    add(rgb,i,c["tyre"],skid*~a["high"]*go*light)
    fin = abs(d-.15-.95*a["clap"])<.19
    add(rgb,i,c["fin"],fin*a["high"]*(.27+.72*go)*light)
    hat = max(0.,1-5*abs(f.audio.beat-.5))*e.air
    add(rgb,i,c["grin"],a["high"]*((d*5+a["roll"])%1<.22)*hat*light)

    # Wake rolling under the fins. It rises into the other post as the
    # dolphin tips, then both banks erupt when the nose hits the floor.
    i,y = a["post"],a["up"]
    up = .12+.32*bass+.17*kick+.10*np.sin(a["roll"]*3+a["side"]*1.6)
    wave = (y<up)&(y>up-.29)
    other = (a["side"]==a["sideway"]) | ~a["near"]
    add(rgb,i,c["back"],wave*other*light*(.12+.52*go))
    if land<3.7:
        phase = land/3.7
        height = 3.8*phase*(1-phase)
        drop = y + .06*a["side"] + .13*~a["near"]
        spray = (drop<height+.17)&(drop>height-.46)
        drops = ((drop*6-2*land)%1 < .51)
        add(rgb,i,c["spray"],spray*(.09+.91*drops)*light*(1-phase**3))
    # The squeak lifts the snout. The blue body goes round the bend as
    # a single piece, with a slit behind the grin and a forked tail.
    i = a["front"]
    rise = .062*f.knob["wobble"]*np.sin(a["roll"]*4.3)
    head = .67+rise+.17*squeal+.21*a["pitch"]+.10*kick-.67*coast**2
    if flying:
        head = .97+2.08*(.5-.5*np.cos(np.pi*t/3.14))
    twins = (a["two"] and s.storm>.48) or (act==2 and n//8%2 and go>.65)
    if not flying:
        # A high squeak sends two bright drops off the tip of the nose.
        hop = (a["u"]-1.5)*a["sideway"]+.49
        distance = abs(hop-.22-1.25*a["note"])
        mist = ((distance<.083)|((distance>.15)&(distance<.20))) & (abs(a["u"]-1.5)<.5)
        add(rgb,i,c["fin"],mist*star*max(0.,1-a["note"])*(.55+.55*h.pitch))
    for k in range(1+int(twins)):
        u = a["u"] if (a["sideway"]>0)^bool(k) else 3-a["u"]
        back = (head-u+.4)%4-.4
        length = (.69+.19*bass) if not flying else 1.06
        body = (back>.19)&(back<length-.12)
        tail = (back>length-.07)&(back<length+.06)
        belly = body & (a["outer"] ^ bool(flying))
        shade = (.69 if k else 1.)*star
        add(rgb,i,c["back"],(body|tail)*shade*(.69+.24*go))
        add(rgb,i,c["fin"],belly*shade*(.36+.27*bass))
        add(rgb,i,c["grin"],((back<.135)&(back>-.04))*shade*(.69+.49*squeal))
        flap = abs(back-.38-.24*np.sin(a["roll"]*4)-.22*snap)<.072+.055*snap
        add(rgb,i,c["fin"],flap*shade*(.44+.67*snap))
        if flying:
            wheels = (back>length+.08)&(back<length+.78)&((back*6.0)%1<.65)
            add(rgb,i,c["tyre"],wheels*light*.94)
        # Sharp yellow warning at the corner, then a high plume.
        cross = ((u>2.85)&(u<3.14)) if flying else (abs(u)<.15)
        add(rgb,i,c["spray"],cross*a["diagonal"]*light*(.28+.7*go))
    if land<2.4 or boost:
        arc = abs(abs(a["u"]-1.5)-.55*abs(np.sin(2.2*a["dive"])))
        add(rgb,i,c["spray"],(arc<.16)*light*max(.65*boost,1-land/2.4))
