"""Manic Miner. A tiny yellow canary rides a cage down the left girder.
The winch skips teeth with the drums, the bird chirps back at the snare.
The lamp dies for a bar. At the cave-in the cage splits, the canary shoots
up through the falling slate and darts around the proscenium on the riff.
The second fall tears open two shafts and the last sends the bird down below."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "01 Serum - Manic Miner", "artist": "", "bpm": 178.0, "seconds": 261}
SWATCHES = {"slate":"#0866a0","ore":"#12cfb9","rust":"#fc3d17",
            "bird":"#ffdf00","eye":"#fffda1"}
KNOBS = {"wings":Knob(1,.4,1.65), "cave":Knob(1,.55,1.4)}
PADS = {"fly":Pad("fire","bird"), "pit":Pad("toggle","ore")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # One continuous flight path up, over, down and under.
    i = np.flatnonzero(z>.77)
    a,b = x[i],y[i]
    ring = np.where(np.abs(a)>np.abs(b),np.where(a<0,1+b,5-b),
                    np.where(b>0,3+a,7-a))*.5
    j = np.flatnonzero(z>-.47)
    side = np.abs(x[j])>np.abs(z[j])
    u = np.where(side,z[j],x[j])
    return dict(score=Score(), hero=Hero("lead",318,760),i=i,ring=ring,
                j=j,x=x[j],y=y[j],z=z[j],u=u,post=cube.posts[j],
                roof=cube.rails[j] & (y[j]>0),floor=cube.rails[j] & (y[j]<0),
                chain=cube.diagonals[j],corner=cube.corners[j],
                prop=cube.corners[j] & ~cube.diagonals[j] & (np.abs(y[j])>.945),
                wingtip=(np.abs(a)+np.abs(b)>1.92).astype(np.float32),
                tilt=(np.abs(x[j])+np.abs(z[j])>1.88).astype(np.float32),
                dust=cube.rng.random(len(j)).astype(np.float32),
                layers=np.zeros((3,len(j)),np.float32),
                t=0.,kick=9.,snap=9.,peep=9.,fall=99.,step=0,start=0,
                low=0.,pitch=.5,wing=1,act=0,fly=.8,goal=.8,depth=0.)


def block(d,r):
    return np.clip((r-np.abs(d))*40+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",318,760),t=0.,kick=9.,snap=9.,peep=9.,
                 fall=99.,step=0,start=0,low=0.,act=0,fly=.8,goal=.8,depth=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    for key in ("t","kick","snap","peep","fall"):
        v[key] += dt
    if s.drop:
        v.update(start=e.beats,act=s.drops,depth=0.)
        if f.track and f.track.phrase:
            parts = f.track.phrases
            v["act"] = sum(q.kind=="chorus" and (k==0 or parts[k-1].kind!="chorus")
                    for k,q in enumerate(parts) if q.time<=(f.track.elapsed or 0)+.2*s.span)
    if s.drop or f.pad["fly"].pressed:
        v["fall"] = 0.
    if e.kick or s.drop:
        v["kick"] = 0.
        v["step"] += 1
    if e.snap:
        v["snap"],v["wing"] = 0.,-v["wing"]
    n = e.beats-v["start"]
    mode = (s.scene+v["act"])%4
    flip = (-1 if n//8%2 else 1)*(-1 if f.pad["pit"].active else 1)
    twin = (v["act"]==2) ^ bool(n//16%2)
    t,age,k,r = v["t"],v["fall"],v["kick"],v["snap"]
    slam = np.clip((10-s.since)/2,0,1)
    go = max(s.drive,slam)
    free = age<8 or (s.drops and s.calm<4 and s.togo>8)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.17))
    low = v["low"]
    # A hoist pays out rope one notch at a time. It spools all the way
    # out during the build, even if the bass has already stopped.
    v["depth"] += dt*(.55+.45*go)
    notch = min(1.,max(0.,1-s.togo/24))
    depth = max(notch, (int(v["depth"])%32)/32)
    home = .84-.7*depth
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["peep"]>.23):
        v["pitch"],v["peep"] = h.pitch,0.
        if free and age>=2:
            v["goal"] += flip*(.26+.64*h.pitch)
    if age<2:
        rise = 1-(1-age/2)**2
        v["goal"] = v["fly"] = .09+rise*(1.38 if v["act"]!=3 else 2.8)
    elif free:
        v["goal"] += dt*flip*(.33+.36*low)
    else:
        v["goal"] = home
        v["fly"] %= 4.
        if v["fly"]>2.5:
            v["fly"] -= 4.
    v["fly"] += (v["goal"]-v["fly"])*(1-np.exp(-dt/(.115 if free else .32)))

    x,y,u,z = v["x"],v["y"],v["u"],v["z"]
    post,floor,roof = v["post"],v["floor"],v["roof"]
    rock,ore,iron = v["layers"]
    side = np.sign(x)
    # Broken ledges shear out of alignment. On the second collapse
    # they meet in the middle instead of falling together.
    angle = y*(side if twin else 1.)+.105*v["tilt"]
    seam = angle*(1.42 if mode in (0,2) else 1.02)+side*.32*flip
    if mode==3:
        seam = np.abs(angle)*1.8-.4*side
    seam += .19*t+.24*e.thump+low*.23
    if slam:
        seam += 1.32*s.since
    d = seam-np.rint(seam)
    width = (.135+.093*low+.084*slam)*f.knob["cave"]
    rock[:] = post*block(d,width)*(.48+.52*go)
    ore[:] = post*block(d-width,.038)*(.42+.57*go)
    iron[:] = 0
    if not free:
        rope = (y>2*v["fly"]-1) & post & (v["tilt"]>0) & (x<0)
        teeth = 4*y+.5*v["step"]
        iron += rope*(.25+.52*block(teeth-np.rint(teeth),.18))
    # Kick drives the pit props apart. The snare cleaves a bright
    # fault through the roof and down one column.
    out = .08+.88*min(1.,k*1.8)
    force = max(0.,1-k)*(.3+.7*go)
    iron += floor*block(np.abs(u)-out,.265)*force
    iron += post*block(y+1-.84*min(1.,k*2),.21)*force
    split = np.abs(u) if twin else u*v["wing"]
    crack = max(0.,1-r*1.2)
    ore += roof*block(split+.80-1.72*min(1.,r*2.25),.34)*crack
    ore += post*(side==v["wing"])*block(y-.76+2.55*r,.31)*crack
    # Bass pries slate wedges out of both sides of the shaft.
    edge = np.abs(u)+.11*v["tilt"]
    lip = .90-.53*low-.14*slam
    rock += floor*(edge>lip)*(.32+.66*go)
    ore += floor*block(edge-lip,.077)*(.34+.61*go)
    rock += roof*block(edge-.73+.24*np.sin(t*1.1+side),.14+.1*low)*(.48+.43*go)
    iron += v["prop"]*(y*flip>0)*(.29+.68*go)
    ore += v["corner"]*(v["dust"]>.78)*(.21+.58*low)
    if slam:
        iron += v["prop"]*slam
        ore += roof*block(edge-.46,.24)*slam
        rock += post*block(y-.85+1.7*(s.since%2)/2,.26)*slam
    grit = (v["dust"]>.91)*(z>.22)*e.air*go
    ore += grit
    strength = s.light*(.26+.74*min(1.,max(0.,s.togo/8)))
    rgb[v["j"]] = v["layers"].T @ (np.stack((c["slate"],c["ore"],c["rust"]))*float(strength))

    # Canary and the open ribs of the cage. A chirp throws paired
    # feathers out of the yellow core, leaving a coal-black gap.
    i = v["i"]
    chirp = max(np.exp(-r/.47),np.exp(-v["peep"]/.34))
    flight = v["fly"]+.046*chirp*v["wing"]
    if f.pad["pit"].active:
        flight = 2.-flight
    for bird in range(2 if free and twin else 1):
        center = (2.-flight if bird else flight)%4
        gap = v["ring"]-center
        gap -= np.rint(gap*.25)*4
        dist = np.abs(gap)
        size = (.051+.034*chirp+.034*free)*f.knob["wings"]
        cut = dist<size+.105
        rgb[i[cut]] *= .08
        feathers = block(dist-size-.043-.14*(1-chirp),.039)*chirp
        if free:
            way = (1 if age<2 else flip)*(-1 if bird else 1)
            if f.pad["pit"].active:
                way *= -1
            behind = -gap*way
            feathers += block(behind-.22-.10*v["wingtip"],.076)*.68
            feathers += block(behind-.42,.046)*.28
        else:
            feathers += block(dist-.15,.021)*.83
        light = s.hero_light*(1. if free or s.togo>4 else 0.)
        ink = np.stack((block(dist,size)+feathers,block(dist,.024)))
        j = np.flatnonzero(ink[0]>.002)
        rgb[i[j]] += ink[:,j].T @ (np.stack((c["bird"],c["eye"]))*float(light))
    rgb *= min(1.,.15+3*f.energy)
