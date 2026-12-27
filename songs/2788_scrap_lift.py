"""Three orange jaws in a scrapyard. A ribbed radiator scrapes towards
them, hangs trembling as each lead note tightens the field, then shoots
through the opposite corner. On the second shot the magnet burns ice blue
and the fins float loose. On the last, gravity runs in two directions and
the roof and floor throw the iron back and forth between them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "City 17", "artist": "Joe Ford", "bpm": 172.0, "seconds": 293}
SWATCHES = {"rust":"#e63304", "coil":"#ff7400", "arc":"#ffcd5a",
            "flux":"#0081ff", "frost":"#9aeaff", "weld":"#fff6db"}
KNOBS = {"grip":Knob(1,.52,1.38), "lift":Knob(1,.5,1.52)}
PADS = {"punt":Pad("fire","weld"), "suspend":Pad("hold","flux")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Distances in edges. A bevel across each front corner cuts the
    # radiator in two at the bend, keeping the ribs evenly spaced.
    side = cube.rails & (abs(z)<abs(x))
    front = ~side & (z>0)
    jaws = []
    for a,b in ((-1,-1),(1,-1),(1,1),(-1,1)):
        p = (1-a*x)/2
        q = (1-b*y)/2
        r = (1-z)/2
        far = p+q+.78*r
        bend = np.where(cube.posts,q,np.where(side,r,p))
        at = (far<1.02)&((p<.2)&(q<.2)|(p<.2)&(r<.2)|(q<.2)&(r<.2))
        i = np.flatnonzero(at)
        plane = np.where(front,np.where(cube.posts,q+(a*x<0),p+(b*y<0)),far)
        jaws.append((i,np.where(cube.corners,0,bend)[i],plane.astype(np.float32),
                     far.astype(np.float32)))
    # Each of twelve loose iron bars is caught on a different edge.
    rail = np.where(cube.posts,y,np.where(side,z,x))*.5+.5
    edge = np.where(cube.posts, (x>0)*2+(z>0),
                    np.where(side,4+(x>0)*2+(y>0),8+(y>0)*2+(z>0)))
    j = np.flatnonzero(~cube.corners)
    return dict(hero=Hero("lead",305,938),score=Score(),jaws=jaws,front=front,
                depth=np.where(front,1.,np.where(side,.63,.36)).astype(np.float32),
                metal=np.where(front,1.,np.where(side,.40,.07)).astype(np.float32),
                post=cube.posts, grain=cube.rng.random(cube.n).astype(np.float32),
                rails=j,edge=edge[j],rail=rail[j],axis=np.arange(12),side=side,
                height=np.full(12,.16), velocity=np.zeros(12),pitch=.5,
                clock=0.,grip=0.,phase=0.,pull=0.,twitch=9.,shot=99.,kick=9.,snap=9.,
                jaw=0,round=0,heat=0.,last=-1,aim=0,start=0,teeth=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,938),clock=0.,grip=0.,phase=0.,pull=0.,
                 twitch=9.,shot=99.,kick=9.,snap=9.,jaw=0,round=0,heat=0.,
                 last=-1,aim=0,start=0,teeth=0)
        v["height"][:],v["velocity"][:] = .16,0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["shot"] += b
    v["twitch"] += b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["kick"] = 0. if e.kick else v["kick"]+b
    if s.drop:
        # Recover the correct shot when the DJ cues into a later build.
        number = s.drops
        if f.track and f.track.phrase and f.track.elapsed is not None:
            phrases = f.track.phrases
            number = max(number,sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                                    for j,p in enumerate(phrases) if p.time<=f.track.elapsed+.3*s.span))
        v.update(start=e.beats,round=number,last=0,shot=0.,jaw=(0,1,3,2)[(number-1)%4])
        v["height"][:] = .12
        v["velocity"][:] = .95+.07*v["axis"]
    n = e.beats-v["start"]
    big = v["round"]>=2
    split = v["round"]>=3
    wide = np.clip((11-s.since)/3,0,1)
    go = max(s.drive,wide)
    if not s.drops and s.togo<80:
        go *= .53
    hot = (s.storm>.58 and big) or f.pad["suspend"].held
    v["heat"] += (float(hot)-v["heat"])*(1-np.exp(-b/(.48 if hot else 2.5)))
    blue = v["heat"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.20 and v["twitch"]>.27):
        v.update(twitch=0.,pitch=h.pitch,teeth=(v["teeth"]+1)%3)
        v["pull"] = min(1.,v["pull"]+.18+.19*h.pitch)
    if e.kick:
        v["pull"] = min(1.,v["pull"]+.26*go)
    v["pull"] *= np.exp(-b/(4.5 if go>.5 else 2.3))
    tension = max(v["pull"],e.lift,h.held, float(f.pad["suspend"].held))
    v["grip"] += (tension-v["grip"])*(1-np.exp(-b/.38))
    tight = v["grip"]
    # Swing the magnet to a fresh corner during the snare recoil.
    block = n//(8 if big and go>.55 else 16)
    if block!=v["last"] and (e.snap or e.kick) and s.togo>8:
        v["last"] = block
        v["jaw"] = (v["jaw"]+(3 if s.scene%2 else 1))%4
        if go>.65 and s.drops:
            v["shot"] = 0.
    if f.pad["punt"].pressed:
        v["shot"] = 0.
    shot = v["shot"]
    i,d,plane,far = v["jaws"][v["jaw"]]
    kick = np.exp(-v["kick"]/.34)
    note = np.exp(-v["twitch"]/.38)
    t = v["clock"]
    depth,front = v["depth"],v["front"]
    # Hanging from the magnet. A held note raises the pitch of the
    # vibration. The kick sends the whole radiator back against its stop.
    v["phase"] += b*(5+7*h.level)
    shake = (.012+.039*h.level)*np.sin(v["phase"])
    center = 1.48-.87*tight-.18*kick+.23*(1-e.rumble)+shake
    if shot<2.9:
        center = .5+1.97*min(1.,shot/1.42)**1.5
        center -= 1.83*(max(0.,shot-1.42)/1.48)**.65
    strike = max(0.,1-shot/1.6)
    width = .235+.12*e.rumble+.13*strike
    off = np.where(shot<2.9,far,plane)-center
    # Alternating hot and dark fins, with heavy end caps.
    rib = np.abs(off)*(5.8 if n//16%2 else 7.1)
    cap = abs(abs(off)-width)<.036
    bars = (abs(off)<width-.055)&(abs(rib-np.rint(rib))<.265)
    visible = v['metal']
    iron = c["rust"]*(1-blue)+c["flux"]*blue
    edge = c["arc"]*(1-blue)+c["frost"]*blue
    level = (.52+.28*go+.34*wide)*visible
    rgb += (bars*level)[:,None]*iron
    rgb += (cap*level)[:,None]*edge
    # Crack of the release, then the impact scatters hot chips back
    # from the far corner. The snare peels a second shell off the metal.
    if shot<2.4:
        wake = (abs(far-center+.23)<.21)&(v["grain"]>.32)
        rgb += (wake*depth*(.47+.56*strike))[:,None]*c["weld"]
    ring = abs(abs(off)-.24-1.46*v["snap"])
    chips = (ring<.107)&(v["grain"]>.44)
    rgb += (chips*depth*(.28+.69*go)*max(0.,1-v["snap"]))[:,None]*edge
    # Loose metal. Damped springs with staggered lengths share the same
    # bass pull. Every other bank receives a reversed impulse on the snare.
    a = v["axis"]
    if blue>.05 or (go>.6 and s.drops) or wide:
        bank = (a+n//8)%2==0
        up = .18+.53*e.rumble+.13*np.sin(t*.82+a*1.6)
        goal = np.where(bank | (not split),up,1-up)
        speed = v["velocity"]
        y = v["height"]
        if e.kick:
            speed[bank] += .82*f.knob["lift"]
        if e.snap:
            speed[~bank] -= 1.25*f.knob["lift"]
        speed += b*((goal-y)*(10+a*.87)-4*speed)
        y += b*speed
        speed[(y<.12)|(y>.88)] *= -.57
        np.clip(y,.12,.88,out=y)
        j = v["rails"]
        dist = abs(v["rail"]-y[v["edge"]])
        show = front[j] | (bank[v["edge"]] & (blue>.32 or wide>.1) & v['side'][j])
        piece = (dist<.053+.025*blue+.035*wide)&show&(bank[v['edge']] | (wide>.1) | (v['post'][j] == bool(n//8%2)))
        glow = (.41*go+.38*blue+.27*wide)*depth[j]
        rgb[j] += (piece*glow)[:,None]*iron
        rgb[j] += ((dist<.027)*piece*glow)[:,None]*edge
    rgb *= s.light*(.16+.84*np.clip(s.togo/8,0,1))
    # Three prongs with a black air gap and a weld at the ends. Each
    # pitch attack picks one prong to fire further out.
    pick = (v["post"][i] if v["teeth"]==0 else v["side"][i] if v["teeth"]==1
            else ~(v["post"][i]|v["side"][i]))
    length = (.24+.15*tight+.085*e.rumble+.32*note*pick)*f.knob["grip"]
    tip = abs(d-length)<.064+.022*note
    jaw = (d<length-.165)|(d==0)
    rgb[i[(d<length+.11)&~(jaw|tip)]] = 0.
    coil = c["coil"]*(1-blue)+c["flux"]*blue
    power = (.49+.23*kick+.18*h.level+.32*wide)*s.hero_light
    rgb[i[jaw]] = coil*power
    rgb[i[tip]] = (edge+.35*note*c["weld"])*power
    rgb *= min(1.,.1+3.4*f.energy)
