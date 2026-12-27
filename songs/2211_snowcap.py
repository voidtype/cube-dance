"""Wake Me Up. Snow lies along the folded rim of a dormant crater.
Guitar strokes pick out blue cracks, a puff escapes on the bar and a red
fault creeps under the ice. The cap blows clear across the twin shoulders
on the chorus. Every lead attack tosses a separate orange bomb up over
the crown to land in a corner. The second eruption throws them in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Wake Me Up - Radio Edit","artist":"Avicii","bpm":124.0,"seconds":249}
SWATCHES = {"snow":"#cff6ff","shadow":"#2776cd","ash":"#768da3",
            "lava":"#ff1603","bomb":"#ff6504","core":"#ffdf98"}
KNOBS = {"altitude":Knob(1.,.55,1.25),"snowline":Knob(0.,-.24,.38)}
PADS = {"erupt":Pad("fire","lava"),"bomb":Pad("fire","bomb")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = z>.77
    # Unfold each side of the mountain from the middle of the floor
    # to the crown. The base and roof both bend round into the side rails.
    along = np.where(abs(x)<abs(z),x,z)
    outer = np.maximum(abs(x),abs(z))
    r = np.where(cube.posts, 2+y, np.where(y<0,abs(along),4-abs(along)))
    r = np.where(cube.corners,2+np.sign(y),r).astype(np.float32)
    face = np.where(front,1.,np.where(z<-.77,.042,.21)).astype(np.float32)
    rough = (.085*np.sin(16*x+10*z)+.05*np.cos(32*z-18*x)+.38*(outer-.93))
    path = np.where(cube.posts,np.sign(x)*(2+y),np.where(y<0,x,np.sign(x)*(4-abs(x))))
    # One continuous path across the front, measured up either slope.
    path = np.where(cube.corners,np.sign(x)*(2+np.sign(y)),path)
    indices = np.flatnonzero(front)
    return dict(hero=Hero("lead",400,1510),score=Score(),strum=Hero("stab",290,1650),
                r=r, face=face, rough=rough.astype(np.float32), x=x, y=y, z=z,
                slope=np.sign(x),lace=cube.diagonals,grain=cube.rng.random(cube.n).astype(np.float32),
                path=(indices,path[indices].astype(np.float32)),flight=[],impact=np.zeros(2),
                clock=0.,kick=9.,snap=9.,puff=9.,blast=99.,note=9.,count=0,
                low=0.,start=0,pitch=.5,side=1,strike=0.,wake=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",400,1510),strum=Hero("stab",290,1650),flight=[],
                 kick=9.,snap=9.,puff=9.,blast=99.,note=9.,count=0,low=0.,start=0,
                 strike=0.,wake=0.)
        v["impact"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    g = v["strum"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,count=0,flight=[])
    n = e.beats-v["start"]
    v["blast"] = 0. if s.drop or f.pad["erupt"].pressed else v["blast"]+b
    t = v["blast"]
    pair = s.drops>0 and s.drops%2==0
    big = min(1.,max(0.,(10-t)*.55))
    target = max(big,float(s.storm>.62 and s.drops>0 and s.calm<4))
    v["wake"] += (target-v["wake"])*(1-np.exp(-b/2.4))
    wake = max(big,v["wake"])
    go = max(s.drive,big)
    v["clock"] += b
    time = v["clock"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["puff"] = 0. if e.beat and n%4==0 else v["puff"]+b
    v["strike"] = 1. if g.note else v["strike"]*np.exp(-b/.37)
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    v["note"] += b
    v["impact"] *= np.exp(-b/.56)
    launch = h.note or (h.on and v["note"]>.26 and abs(h.pitch-v["pitch"])>.145)
    if launch or f.pad["bomb"].pressed or s.drop:
        v["count"] += 1
        v.update(note=0.,pitch=h.pitch,side=(-1 if (v["count"]+n//8)%2 else 1))
        if wake>.35 or f.pad["bomb"].pressed:
            v["flight"].append([0.,v["side"],h.pitch,pair or f.pad["bomb"].pressed])
            v["flight"] = v["flight"][-5:]
    k,clap = v["kick"],v["snap"]
    r,x,y,z = v["r"],v["x"],v["y"],v["z"]
    rough,side = v["rough"],v["slope"]
    light = s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    face = v["face"]
    depth = face*(.58+.42*go)
    # The crater rim breathes as one. The snow starts torn by strummed
    # crevasses. At the drop it leaves the ground in one piece, then melts.
    cap = .96+f.knob["snowline"]+.12*np.sin(time*.78)+.13*h.level
    if t<4:
        cap += 3.38*(1.-(1.-min(1.,t/2.05))**2)
    d = r-cap-rough
    snow = np.clip((.211+.084*v["strike"]-abs(d))*19,0,1)
    snow *= (1.-.89*wake if t>=4 else 1.)
    crack = (abs(np.sin(10*r+side*(v["count"]%3)))<.37)
    ice = snow*(1-.83*crack)*(.51+.31*v["strike"]+.16*big)
    shade = ((d<-.17)&(d>-.46))*((1.-wake)*.52+big*.66)
    # A lone ash ring lofts out of the mouth every bar.
    puff = v["puff"]
    smoke = abs(r-(1.24+1.15*puff-.14*puff*puff)+.19*rough)<.125+.052*min(puff,3.)
    ash = smoke*max(0.,1-puff/3.4)*(1.-wake)*(.25+.55*v["grain"])
    blue = (ice*c["snow"][2]+shade+ash*.58)*face
    red = (ice*.79+ash*.45)*face
    green = (ice*.95+shade*.37+ash*.53)*face
    # Magma surges in two fissures beneath the snow. The kick shoots
    # a tongue through the throat, the bass keeps the flanks molten.
    radius = abs(r-(.34+.23*np.sin(1.7*time+side)+.37*low))
    pool = (radius<.09+.162*low)*(.25+.33*go+.18*low)
    length = .92+1.39*wake+.63*go
    head = min(1.38,2.04*k)*length
    if t<1.65:
        head = .52+min(1.,t)*2.95
    behind = head-r
    tongue = np.clip((.37+.32*wake-abs(behind-.29))*6,0,1)
    tongue *= (1. if t<1.65 else max(0.,min(1.,(1.03-k)*3.1)))
    tongue *= np.where((side==v["side"])|pair| (n//16%2==1),1.,.25)
    vein = (abs(r-1.24-.8*low-.56*np.sin(time*1.35+side))<.13+.13*low)*wake
    fire = (pool+tongue*(.19+.62*go)+vein*.88)*depth
    # The clap blows opposite chunks off the lip and into depth.
    chip = (abs(r-3.7+2.4*clap)<.28)*(y>0)*(.19+.72*go)
    chip *= (z>.79) & ((side==(-1 if n%2 else 1)) | (wake>.6))
    chip *= .73
    red += fire+chip
    green += fire*.082+chip*(.81-.48*wake)
    blue += chip*(1.-wake)
    if wake>.15:
        # Stream of cooling cinders around the dark rear of the cone.
        p = r+rough*1.3+.42*time*(1 if s.scene%2 else -1)
        ember = (np.cos(p*5.4)>.63)*(z<.77)*(z>-.2)*wake*(.32+.34*low)
        red += ember
        green += ember*.16
    rgb[:,0],rgb[:,1],rgb[:,2] = red,green,blue
    rgb *= light
    # Each heard lead note gets a distinct projectile. It rises fast,
    # hangs at the crown, then falls on the opposite shoulder.
    i,u = v["path"]
    for one in v["flight"]:
        one[0] += b
        age,sign,pitch,double = one
        phase = min(1.,age/((1.3+.72*pitch)*f.knob["altitude"]))
        q = .65*(1.-(1.-2*phase)**2)+.35*(1.-abs(1.-2*phase))
        at = (1.+3.*q)*(-1 if phase>.5 else 1)*sign
        gap = abs(u-at)
        gap = np.minimum(gap,8-gap)
        if double:
            gap = abs(abs(u)-abs(at))
        ball = np.clip((.245+.11*pitch-gap)*10,0,1)
        hit = np.flatnonzero(ball>.02)
        if hit.size:
            rgb[i[hit]] = (c["bomb"]+c["core"]*(gap[hit]<.106)[:,None]*.56)*ball[hit,None]*s.hero_light
        if phase>=1.:
            v["impact"][int(sign<0)] = 1.
            if double:
                v["impact"][:2] = 1.
            one[0] = 99.
    v["flight"] = [a for a in v["flight"] if a[0]<9.]
    for j,burn in enumerate(v["impact"][:2]):
        if burn>.06:
            shock = abs(abs(r-1.)-.85*(1-burn))<.22
            ids = np.flatnonzero(shock&((x>0)==bool(j))&(z>-.2))
            rgb[ids] += c["bomb"]*burn*light
            if pair:
                rear = np.flatnonzero(shock&((x>0)!=bool(j))&(z<-.8)&v["lace"])
                rgb[rear] += c["lava"]*burn*light*.68
    if wake<.75:
        # The same pitches pick out single teeth in the snow before it wakes.
        tooth = abs(r-(.40+1.14*v["pitch"]))<.20
        here = np.flatnonzero(tooth&(side==v["side"])&(z>.77))
        rgb[here] = c["snow"]*(.32+.56*max(h.level,np.exp(-v["note"]/.36)))*s.hero_light
    rgb *= min(1.,.15+3.3*f.energy)
    np.minimum(rgb, .935, out=rgb)
