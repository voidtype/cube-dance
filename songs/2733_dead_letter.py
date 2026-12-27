"""A lost cream envelope with a blue satchel trailing it. It knocks at the
four front doors, gains a scarlet postmark with each refusal and eventually
rests under a street lamp. The lead holds it to the light, exposing one
more stroke of an invisible address. At the drop the writing runs out of
the paper, turns three corners and opens a yellow door deep in the cube.
On its return the door sends the writing racing back in both directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Quest - Break Remix", "artist": "Calyx/TeeBee", "bpm": 173.97, "seconds": 335}
SWATCHES = {"paper": "#fff1c1", "stamp": "#ff1026", "bag": "#1238c7",
            "ink": "#00b5ff", "lamp": "#ff9b03"}
KNOBS = {"postage": Knob(1,.55,1.5), "stride": Knob(1,.55,1.75)}
PADS = {"reject": Pad("fire","stamp"), "deliver": Pad("fire","lamp")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Front circuit starts at the doorstep on the left. Signed distances
    # from its four doors extend through the depth rails to the far square.
    side = cube.rails & (abs(z)<abs(x))
    u = np.where(cube.posts, np.where(x<0,.5+.5*y,2.5-.5*y),
                 np.where(y>0,1.5+.5*x,3.5-.5*x))
    door = np.where(y>0, np.where(x<0,1,2), np.where(x<0,0,3))
    u = np.where(side | cube.corners,door,u).astype(np.float32)
    front = (z>0)&~side
    far = (z<0)&~side
    reach = np.where(side, .5-.5*z, np.abs(u-np.rint(u)))
    return dict(hero=Hero("lead",295,1080),score=Score(), u=u, door=door, front=front,
                far=far, side=side, post=cube.posts, reach=reach, corner=cube.corners,
                outer=cube.diagonals, radius=np.where(side,reach,2*reach),
                stamp=np.floor(u).astype(int)%4, where=np.flatnonzero(front),
                stops=0, loc=0., way=1, advance=0., age=99., lost=9., hit=9.,
                skip=0, marks=np.full(4,99.), strokes=np.full(4,99.),
                trips=0, start=0, light=0., clock=0., knock=0, address=2, rest=0.)


def distance(u):
    return abs(u-4*np.rint(u*.25))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",295,1080),stops=0,loc=0.,way=1,advance=0.,
                 age=99.,lost=9.,hit=9.,skip=0,trips=0,start=0,light=0.,
                 clock=0.,knock=0,address=2,rest=0.)
        v["strokes"][:] = v["marks"][:] = 99.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["age"] += b
    v["marks"] += b
    v["strokes"] += b
    v["hit"] += b
    v["lost"] += b
    # The heavy break comes back in the middle of verses as well.
    returning = v["rest"]>6 and e.drive>.8 and e.kick
    if e.drive<.45:
        v["rest"] += b
    elif e.drive>.8:
        v["rest"] = max(0.,v["rest"]-3*b)
    if s.drop or ((returning or e.drop) and v["age"]>24) or f.pad["deliver"].pressed:
        v.update(age=0.,trips=v["trips"]+1,start=e.beats,stops=0,
                 address=(2,0,1,3)[v["trips"]%4], rest=0.)
        v["way"] = -1 if v["trips"]%2==0 else 1
        v["loc"] = (v["address"]-3*v["way"])%4
        v["advance"] = 0.
        v["strokes"][:] = 0.
    n = e.beats-v["start"]
    age, sign = v["age"],v["way"]
    wide = np.clip((12-age)/3,0,1)
    drive = max(s.drive, wide, e.drive*.72)
    v["light"] += (drive-v["light"])*(1-np.exp(-b/.65))
    go = max(wide,v["light"])
    soft = not v['trips'] and s.opened < 48 and s.togo<80
    if soft:
        go *= .43
    if e.kick:
        v["hit"] = 0.
        v["knock"] = (v["knock"]+sign)%4
        v["advance"] += (.24 if n//8%2 else .42)*go
    if e.snap or f.pad["reject"].pressed:
        v["lost"] = 0.
        v["marks"][round(v["loc"])%4] = 0.
        v["stops"] = (v["stops"]+1)%9
    if h.note:
        v["skip"] = (v["skip"]+1)%4
        v["strokes"][v["skip"]] = 0.
        v["advance"] += .14+.27*h.pitch
    u,front,side,far = v["u"],v["front"],v["side"],v["far"]
    d,door = v["reach"],v["door"]
    # Paused under the lamp, then a two-step with a halt at each door.
    if age<4:
        v["loc"] = (v["address"]-sign*max(0,3-age))%4
        v["advance"] = 0.
    elif s.calm>7 and go<.35:
        v["loc"] += (1.2-v["loc"])*(1-np.exp(-b/2))
        v["advance"] = 0.
    else:
        step = min(v["advance"],1.8*b)*f.knob["stride"]
        v["advance"] = max(0.,v["advance"]-step)
        v["loc"] = (v["loc"]+sign*(step+b*(.04+.10*go)))%4
    here = v["loc"]
    loc = here-.067*np.sin(2*np.pi*here)
    lag = sign*(loc-u)
    lag -= 4*np.rint(lag*.25)
    # The bass opens the bag behind the letter, its leather straps run
    # back under the roof. The knock travels along pairs of opposite rails.
    depth = .50+.28*e.rumble+.14*go
    satchel = front & (lag>.32) & (lag<depth)
    belt = side & (d<.07+.32*e.rumble) & ((door+v["knock"])%2==0)
    ink = (satchel*(.54+.31*e.rumble)+belt*go*.70).astype(np.float32)
    kick = v["hit"]
    pair = (door-v["knock"])%2==0
    radius = v["radius"]
    wave = abs(radius-1.58*kick)
    rap = (wave<.21)&(front | (side & (n//16%2==1)))&pair
    blue = rap*max(0.,1-kick)*(.4+.62*go)
    # A punched edge and scalloped postmark. The snare stamps the facing
    # door too, then a red cancellation line pulls away into the depth.
    memory = v["marks"][door]
    lip = (d<.085+.1*np.exp(-memory/.45)) & (memory<1.8)
    red = lip*front*(.37+.55*np.exp(-memory/.64))
    sweep = abs(d-.88*v["lost"])
    red += (sweep<.105)*side*go*.76*((door+n//8)%2==1)
    red += (d<.14)*front*(~pair)*e.crack*.76
    red *= np.where(v["corner"],.42+.58*v["outer"],1.)
    # Four letters of the address, written in cyan one stroke at a time.
    stamp = v['stamp']
    stroke = v["strokes"][stamp]
    line = (stroke<1.55)&front&(d<.255)
    blue += line*np.exp(-stroke/1.25)*(.55+.38*h.level)
    # Door at the back. The threshold opens on three sides and the
    # light spills towards the crowd along the corresponding two rails.
    key = v["address"]
    reveal = np.clip(age-2,0,1)*wide
    gap = distance(u-key)
    doorlight = far & (gap<.74*reveal) & (gap>.08)
    spill = side & (gap<=1) & (d>1-.62*reveal)
    gold = (doorlight*.63+spill*.76)*reveal
    if wide:
        trail = distance(u-(key-3*sign))*1.
        if sign>0:
            trail = (u-key+3)%4
        gold += front*(trail<.54+age)*(d<.22)*wide*(.48+.4*e.rumble)
        blue += front*(abs(trail-age)<.32)*wide
    elif go<.45:
        gold += front*(distance(u-1)<.28+.1*h.level)*(.64-.75*go)
    else:
        # Bass shadows of the mail slots alternate by eight-bar phrase.
        slot = far & (abs(d-.30)<.042+.047*e.rumble)
        ink += slot*(v["post"]==bool(s.scene%2))*.59*go
    rgb += np.column_stack((ink,blue,red,gold)).astype(np.float32) @ np.stack(
        (c["bag"],c["ink"],c["stamp"],c["lamp"]))
    rgb *= s.light*(.18+.82*np.clip(s.togo/8,0,1))*(.60 if soft else 1.)*(1-.27*h.level)

    # A folded V of paper. Each fresh lead attack lights the flap and
    # shows one more perforation in the red stamp.
    i = v["where"]
    q = lag[i]/f.knob["postage"]
    size = .157+.064*h.level+.035*wide
    card = abs(q)<size
    marked = (q<-.10+.027*v["stops"]) & (np.cos(74*q)>-.58)
    fold = abs(q)<.027+.035*h.level
    pitch = .8+.15*np.cos(v["clock"]*1.6)
    rgb[i[abs(q)<size+.067]] = 0
    light = (pitch+.4*h.level)*s.hero_light
    rgb[i[card]] = c["paper"]*light
    rgb[i[card & marked & ~fold]] = c["stamp"]*light
    rgb *= min(1.,.14+3.3*f.energy)
