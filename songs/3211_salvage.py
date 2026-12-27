"""Raise the wreck. Two yellow air bags buck on black straps above a buried keel.
Each shout fills one, the kick strains the sling and silt spills out of the black ribs.
The mud gives on the drop. The bags shoot up and meet overhead with the whole rib
cage coming after them, streaming white water. Next time the wreck rolls free bow first."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Raise It Up (feat. MC GQ)", "artist": "Zero T;L-Side;MC GQ", "bpm": 172.0, "seconds": 226}
SWATCHES = {"glass": "#008878", "sea": "#00e7ad", "bag": "#ffbf06", "air": "#fff788",
            "foam": "#c1fff3", "silt": "#c56119"}
KNOBS = {"buoyancy": Knob(1., .45, 1.45), "drain": Knob(1., .35, 1.8)}
PADS = {"hoist": Pad("fire", "bag"), "capsize": Pad("toggle", "sea")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Unfold each end of the ship from the keel to the crown, either side.
    front = (z > .76)
    aft = z < -.76
    # One unit per post, half a unit along either half of a beam.
    u = np.where(np.abs(y) > np.abs(x), np.where(y<0, (np.abs(x)-1)*.5, 1.5-.5*np.abs(x)),(y+1)*.5)
    flank = ~(front | aft)
    return dict(hero=Hero("voice",290,820), score=Score(), x=x, y=y, z=z, u=u,
                front=front, ends=front|aft, side=np.sign(x), flank=flank,
                lane=(cube.rng.random(len(cube.runs))[np.repeat(np.arange(len(cube.runs)),
                      [r.stop-r.start for r in cube.runs])]).astype(np.float32),
                dust=cube.rng.random(cube.n).astype(np.float32),
                clock=0., active=1, fill=np.zeros(2), kick=8., snap=8., roll=1, lift=99.,
                bass=0., count=0, calls=0, voyage=0)


def put(rgb, mask, colour, power):
    i = np.flatnonzero(mask)
    if i.size:
        rgb[i] += colour * (power[i,None] if np.ndim(power) else power)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,820),kick=8.,snap=8.,lift=99.,bass=0.,count=0,calls=0,voyage=0)
        v["fill"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["roll"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.21))
    v["fill"] *= np.exp(-b/.84)
    if h.note:
        v["calls"] += 1
        v["active"] *= -1
        v["fill"][int(v["active"]>0)] = 1.
    if s.drop:
        v["voyage"] = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["voyage"] = max(s.drops, sum(p.kind=="chorus" and (not i or phrases[i-1].kind!="chorus")
                                          for i,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+s.span*.25))
    if s.drop or f.pad["hoist"].pressed:
        v.update(lift=0.,count=e.beats)
        v["fill"][:] = 1.
    else:
        v["lift"] += b
    t,k,a = v["clock"],v["kick"],v["snap"]
    n = e.beats-v["count"]
    second = (v["voyage"]>0 and v["voyage"]%2==0) ^ f.pad["capsize"].active
    act = (n//32+2*second)%4
    surge = min(1.,max(0.,(10-v["lift"])/2))
    go = max(s.drive,surge)
    floating = min(1.,max(surge,s.storm*(s.drops>0))*1.12)
    low = v["bass"]
    side,u,y,z = v["side"],v["u"],v["y"],v["z"]
    front,ends,flank = v["front"],v["ends"],v["flank"]
    # The port and starboard ropes take up slack in different orders.
    roll = np.sin(t*np.pi/(4 if act==2 else 8))
    tilt = side*(1-2*(n//8%2))*(.05+.15*floating)*roll
    bob = (.07+.17*go)*np.sin(min(1.,k/.98)*np.pi)
    high = .04+.12*low+.085*min(1.,v["calls"]/6)+bob+tilt
    high += .24*(side==v["active"])*v["fill"].max()*(1-floating)
    high += floating*(.42+.13*np.cos(t*np.pi/4))-.12*(~front)
    if act==1:
        high += .18*side*low*go
    if act==3:
        high += .16*np.sin(t*np.pi/2+z)*go
    # Release. Meet on the top beam, then ride back down the stays.
    if surge:
        age = v["lift"] - (.74*(1-side) if second else .23*(z<0))
        ascent = np.clip(age/(2.8 if second else 2.25),0,1)
        escape = -.06+1.52*(1-(1-ascent)**2)
        hang = np.clip((5.4-age)/2.4,0,1)
        high = high*(1-hang)+escape*hang
    high = np.clip(high*f.knob["buoyancy"],-.18,1.48)
    gap = high-u
    light = np.where(front,1.,.40*go*(v["lane"]<.28)).astype(np.float32)
    # Ribbed timbers, green water between them. Each bass note opens their spacing.
    pitch = .21+.08*low+.05*(n//16%2)
    ribs = (gap+.08*side*y*y)/pitch
    bars = (ribs-np.floor(ribs)) < (.34+.115*go)
    body = front & (gap>.12) & (gap<.62+.52*floating)
    put(rgb,body & bars,c["glass"],light*(.62+.46*low))
    put(rgb,body & bars & (gap<.36),c["sea"],light*(.26+.64*e.thump))
    # The keel breaks surface after the bags. The kick throws a rope taut from below.
    keel = (np.abs(gap-.49-.35*floating)<.046+.052*low)
    put(rgb,front & keel,c["silt"] if floating<.45 else c["sea"],light*(.54+.45*low))
    if k<1.1:
        bolt = gap-(1-k*1.75)
        put(rgb,ends & (abs(bolt)<.135) & (gap>0),c["sea"],light*(1-k/1.1))
    # Silt puffs out along the bottom planks, then the planks come up to the roof.
    cross = z*(1 if n//8%2 else -1)+.26*side*roll
    wood = (cross*(2.1+.48*low)+.25*side+.32*e.thump)%1
    plank = flank & (wood<.27+.17*low) & ((y<0) if floating<.5 else (y>0))
    put(rgb,plank,c["silt"],(.38+.52*go)*(.65+.35*low))
    put(rgb,flank & (y<0) & (abs(z-.84+1.9*k)<.35) & (v["dust"]<.72),c["sea"],.44+.44*go)
    if floating>.3:
        put(rgb,flank & (y<0) & (wood>.8),c["glass"],.85*floating)
    # A snare tears a sheet of water off one side. Falling streams split by strip.
    water = (u*2.45+t*.62*f.knob["drain"]+v["lane"]*.74)%1
    wet = floating*(.4+.6*e.air)
    put(rgb,ends & (gap>.12) & (water<.115),c["foam"],light*wet)
    if a<1.35:
        spill = (side==v["roll"]) | (surge>.1)
        spray = abs(u-1.34+1.5*a-.18*v["lane"])<.19
        put(rgb,ends & spill & spray,c["foam"],light*(.34+.66*go)*(1-.58*a))
        put(rgb,flank & (y>0) & spill & (abs(z-1+2*a)<.40),c["sea"],.8*go)
    if surge:
        put(rgb,flank & (abs((z+1)*1.8-t*.58)%1<.23),c["foam"],.78*surge)
    build = .24+.76*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.19*h.shine)
    # Canvas bags with black webbing and a small sunlit cap.
    fill = np.where(side>0,v["fill"][1],v["fill"][0])
    voice = np.maximum(fill,h.level*(side==v["active"]))
    size = .088+.067*voice+.038*go+.048*surge
    d = gap/size
    bag = ends & (abs(d)<1) & (front | (floating>.48))
    rgb[bag] *= .06
    canvas = bag & (abs(d-.38)>.12)
    power = light*(.64+.42*voice+.32*surge)*s.hero_light
    put(rgb,canvas,c["bag"],power)
    put(rgb,bag & (d<-.46),c["air"],power*(.35+.72*voice))
    rgb *= min(1.,.22+3.6*f.energy)
