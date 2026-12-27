"""A frigatebird whistles from the front corner. Each clear note opens
the hooked beak and skips away in gold. Breath by breath his scarlet pouch
balloons under the bill, bouncing to the bass between wing claps.
When he throws his head back it fills the front arch. Next time a rival
answers him from the opposite perch, then they dance in unison."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": 'Moves Like Jagger - Studio Recording From "The Voice" Performance',
        "artist": "Maroon 5/Christina Aguilera", "bpm": 127.98, "seconds": 201}
SWATCHES = {"throat": "#ff1003", "wine": "#a9000b", "bill": "#ffaf0b",
            "bone": "#fff1b0", "feather": "#224390", "gloss": "#6091cb"}
KNOBS = {"pouch": Knob(1,.55,1.32), "wingspan": Knob(1,.45,1.45)}
PADS = {"whistle": Pad("fire","bill"), "duet": Pad("hold","throat")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    front = np.flatnonzero(z>.76)
    # The bill turns down across the top truss. The pouch hangs
    # below the eye, with room to spill round either adjoining corner.
    perches = []
    for sign in (-1,1):
        top = np.flatnonzero((z>.76)&(y>.77))
        neck = np.flatnonzero((z>.73)&(sign*x>.66))
        perches.append((top, 1-sign*x[top], y[top]>.9, neck, y[neck]))
    # A wing folds over the roof and down the far post in one piece.
    wing = np.flatnonzero((abs(x)>.75)&((y>.74)&(z<.76)|(z<-.76)))
    leg = np.flatnonzero((y<-.77)&(abs(x)>.76))
    floor = np.flatnonzero((y<-.77)&(abs(z)>.76))
    return dict(score=Score(), hero=Hero("lead",360,1200), voice=Hero("voice",260,730),
                x=x, y=y, z=z, front=front, perches=perches, wing=wing,
                reach=np.where(y[wing]>.74,1-z[wing],3-y[wing]),
                leg=leg, floor=floor, age=99., kick=99., clap=99., calls=[], side=0,
                turn=0, pitch=.4, puff=np.zeros(2), bass=0., time=0.,
                phrase=0, start=0, second=0., flap=0, manual=0.)


def ink(rgb,i,tone,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",360,1200), voice=Hero("voice",260,730),
                 age=99., kick=99., clap=99., calls=[], start=0, side=0,
                 phrase=0, second=0., manual=0., bass=0.)
        v["puff"].fill(0)
    h, voice = v["hero"], v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    voice.hear(f.audio,e,f.dt,s.span)
    v["time"] += b
    if s.drop:
        v['start'] = e.beats
        v["puff"][:] = 1.
    n = e.beats-v["start"]
    fan = min(1.,max(0.,(10-s.since)/2))
    drive = max(fan,s.drive)
    act = (n//32+s.drops)%3
    # A cue into a later chorus should call up the same bird.
    if s.drop and f.track and getattr(f.track,"phrases",None):
        v["phrase"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    elif s.drop:
        v["phrase"] = s.drops
    if s.drop:
        v['side'] = (v['phrase']-1)%2
    rivals = v["phrase"]>=2 and s.storm>.48
    if rivals and e.beat and n%8==0 and s.since>.5:
        v["side"] ^= 1
    both = f.pad["duet"].held or (rivals and (v["phrase"]>=3 or n//16%2))
    v["second"] += (float(both)-v["second"])*(1-np.exp(-b/.39))
    v["age"] += b
    v["manual"] *= np.exp(-b/.53)
    if f.pad["whistle"].pressed:
        v["manual"] = 1.
    # Resolve changes inside a continuous whistle as well as separated attacks.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.092 and v["age"]>.22) or f.pad["whistle"].pressed:
        v["age"],v["pitch"],v["turn"] = 0.,h.pitch,v["turn"]+1
        bird = v["side"] ^ int(both and v["turn"]%2)
        v["calls"] = v["calls"][-2:]+[[bird,0.,h.pitch]]
        v["puff"][bird] = min(1.,v["puff"][bird]+.34)
    if voice.note:
        v["puff"][v["side"]] = min(1.,v["puff"][v["side"]]+.24)
    v["puff"] *= np.exp(-b/(1.8+1.4*s.storm))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if e.snap:
        v["clap"],v["flap"] = 0.,1-v["flap"]
    else:
        v["clap"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.13))
    low,beat,slap = v["bass"],v["kick"],v["clap"]
    x,y,z = v["x"],v["y"],v["z"]
    breath = max(h.level,np.exp(-v["age"]/.36),v["manual"])
    # Spread and tuck long blue-black primaries. On the backbeat a silver
    # edge runs from the shoulder to the tip of the outstretched wing.
    i,r = v["wing"],v["reach"]
    lag = .34*(x[i]>0)*(n//8%2)
    sweep = np.sin(1.57*v["time"]+lag+2.2*e.crack)
    span = (.73+drive*(1.19+.65*sweep+.77*e.crack)+.77*fan)*f.knob["wingspan"]
    feather = ((r*2.15+.21*sweep+.19*lag)%1<.39)
    ink(rgb,i,c["feather"],feather*(r<span)*(.48+.39*drive))
    ink(rgb,i,c["gloss"],(abs(r-3.9*slap-lag)<.32)*drive*(.5+.28*feather))
    # Forked tail, two long quills jerk towards the audience on a kick.
    i = v["leg"]
    gap = z[i]+.88-min(2.5,2.7*beat)+.17*x[i]*(act==1)
    ink(rgb,i,c["gloss"],(abs(gap)<.24)*drive*max(0.,1.05-beat))
    i = v["floor"]
    heel = abs(x[i]-.44*(1-2*v["flap"])*(act==2))
    weight = np.where(z[i]>0,1.,.18)
    ink(rgb,i,c["bill"],(abs(heel-.84+1.45*beat)<.19)*drive*weight)
    ink(rgb,i,c["wine"],(heel<.10+.42*low)*weight*drive)

    # Scarlet balloon. A dark pinch separates the lower lobe from the bill.
    # At the drop the throat stretches right round both front elbows.
    i = v["front"]
    nod = np.exp(-beat/.52)*np.sin(6.2*beat)*drive
    throw = fan*(.77+.23*np.cos(s.since*np.pi))
    for j,(top,u,upper,neck,vertical) in enumerate(v["perches"]):
        on = 1. if j==v["side"] else v["second"]
        if on<.04:
            continue
        sign = 2*j-1
        puff = max(v["puff"][j],voice.level*.82,throw)
        centre = .42-.48*puff-.31*nod+.23*np.sin(v['time']*1.57+j*2.8)
        height = (.17+.25*puff+.24*low+.69*throw)*f.knob["pouch"]
        reach = .32+.31*low+.16*puff+throw*(1.59 if not both else .69)
        gap = np.hypot((x[i]-sign*.89)/reach,(y[i]-centre)/height)
        skin = (gap<1.)*(y[i]<.82)
        ink(rgb,i,c["wine"],skin*on*(.52+.24*low))
        ink(rgb,i,c["throat"],skin*on*(.37+.49*puff+.44*fan))
        ink(rgb,i,c["bill"],(abs(gap-.91)<.058)*skin*on*(.35+.52*breath))
        # The beak opens into two unequal jaws and curls down at the end.
        length = .31+.16*puff+.17*breath+.20*throw
        bill = ((u<length)&(u>.19)&upper)|((u<length-.12)&(u>.20)&~upper&(breath>.57))
        ink(rgb,top,c["bill"],bill*on*(.51+.48*breath))
        ink(rgb,top,c["bone"],((abs(u-length)<.061)&~upper | ((u<.16)&upper))*on*(.64+.36*breath))
        # On claps the free wing hooks down the unoccupied front post.
        if not both:
            _,_,_,other,high,*_ = v["perches"][1-j]
            hook = .78-.55*np.sin(v["time"]*.78)-.82*low
            ribs = ((high*1.79+.19*e.crack)%1<.57)
            ink(rgb,other,c["feather"],(high<hook+.12)*(high>hook-1.05)*ribs*drive)
            ink(rgb,other,c["gloss"],(abs(high-.91+2.73*slap)<.32)*(.33+.57*drive))
    rgb *= s.light*(.29+.71*min(1.,max(0.,s.togo/8)))
    # Each whistle takes its own flight, higher pitches run further along the roof.
    for call in v["calls"]:
        j,age,pitch = call
        top,u,upper,*_ = v["perches"][j]
        d = u-(.77+age*(1.06+1.23*pitch))
        flash = np.clip(1.24-age,0,1)*s.hero_light
        ink(rgb,top,c["bill"],(d<0)*(d>-.25)*flash*.62)
        ink(rgb,top,c["bone"],(abs(d)<.108)*flash*1.34)
        call[1] += b
    v["calls"] = [q for q in v["calls"] if q[1]<1.24]
    rgb *= min(1.,.15+3.8*f.energy)
