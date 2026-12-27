"""Underwater, a pale swimmer kicks and glides above a black lane line.
A bubble of song rolls up the nearer wall. Each length ends in a tucked
turn. The pool closes in until the swimmer tears through the surface,
splitting the lid from the middle, then swims along the roof in the spray.
On the return the two walls break first and a reflection races underneath."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hold Your Breath", "artist": "Etherwood", "bpm": 175.0, "seconds": 405}
SWATCHES = {"tile":"#00c89d", "deep":"#0040bc", "sun":"#54edff", "foam":"#e0fff9"}
KNOBS = {"glide":Knob(1.,.4,1.8), "swell":Knob(1.,.3,1.55)}
PADS = {"surface":Pad("fire","foam"), "turn":Pad("fire","tile")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    def lane(mask):
        i = np.flatnonzero(mask)
        # Leave the inside lower strip black the entire length of the pool.
        flat = np.where(abs(x[i])<abs(z[i]),x[i],z[i])
        edge = (abs(y[i])>.97) | (abs(z[i])>.98)
        front = z[i]>.78
        return i,flat,x[i],z[i],edge,front,cube.diagonals[i]
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(z>.78)
    return dict(hero=Hero("voice",330,870), score=Score(), floor=lane(~cube.posts & (y<0)),
                sky=lane(~cube.posts & (y>0)), wall=(i,cube.xyz01[i,1],np.sign(x[i]),z[i]>0),
                face=(j,x[j],cube.xyz01[j,1],cube.posts[j],z[j]>.99),
                grain=cube.rng.random(cube.n).astype(np.float32),
                time=0., distance=.36, way=1., speed=0., kick=9., turn=9., clap=9.,
                rip=99., breath=0., tide=0., count=0, start=0, bubble=[], last=0.,
                note=9., low=0., pitch=.5)


def water(rgb,i,colour,a):
    j = np.flatnonzero(a>.009)
    rgb[i[j]] += a[j,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(time=0.,distance=.36,way=1.,speed=0.,kick=9.,turn=9.,clap=9.,rip=99.,
                 breath=0.,tide=0.,count=0,start=0,bubble=[],note=9.,low=0.,
                 hero=Hero("voice",330,870))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(count=s.drops,start=e.beats,bubble=[],distance=1.,way=1.)
        if f.track and f.track.phrase:
            v["count"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    if f.pad["surface"].pressed or s.drop:
        v.update(rip=0.,breath=1.)
    else:
        v["rip"] += b
    age = v["rip"]
    air = min(1.,max(0.,(11-age)/3))
    second = v["count"]>=2
    go = max(s.drive,air)
    n = e.beats-v["start"]
    tilt = -1 if n//8%2 else 1
    act = (s.scene+v["count"])%4
    shut = min(1.,max(0.,(12-s.togo)/10))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    v["tide"] += b*(.31+.44*low+.58*go)
    v["breath"] += (max(air,s.storm*go)-v["breath"])*(1-np.exp(-b/3))
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["turn"] += b
    # A short strong kick followed by a long streamline. Coil at the end,
    # leave a print on the wall, push off facing the other way.
    if e.kick:
        v["speed"] = .29+.19*go
    v["speed"] *= np.exp(-b/.43)
    pace = .069+.067*go+.059*(act==2)+v["speed"]
    v["distance"] += b*pace*f.knob["glide"]*min(1.,v["turn"]*2.6)
    if v["distance"]>=2. or f.pad["turn"].pressed:
        v.update(way=-v["way"],distance=max(0.,2-v["distance"]),turn=0.)
    way = v["way"]
    nose = way*(v["distance"]-1.)
    curl = max(0.,1-v["turn"]/1.38)
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.36):
        v.update(note=0.,pitch=h.pitch,last=1. if nose>0 else -1.)
        v["bubble"] = v["bubble"][-3:]+[[0.,v["last"],.42+.42*h.pitch]]
    voice = max(h.level,np.exp(-v["note"]/.62))
    t = v["tide"]
    # Refracted bars on tiles shift with the bass. The kick displaces
    # their image in two directions from the swimmer's feet.
    i,d,x,z,edge,front,diag = v["floor"]
    face = np.where(front,1.,np.where(z<-.38,.06,.37))
    seam = abs(d*4-np.rint(d*4))
    tile = (seam<.285)&edge&(~diag)
    caustic = .5+.5*np.cos(7*d+2.7*z-t+1.4*np.sin(4*d+t*.35))
    pool = (.21+.31*low+.19*caustic)*face
    water(rgb,i,c["tile"],tile*pool*(.8+.2*go))
    water(rgb,i,c["deep"],(~edge)*face*(~front)*(.18+.47*caustic)*go)
    wake = abs(d-(nose-way*.39))-1.8*v["kick"]
    water(rgb,i,c["sun"],(abs(wake)<.19)*max(0.,1-v["kick"]*.87)*face*go*.77)

    # A bowed waterline inclines from post to post. In the gap before
    # a breath it sinks until the head barely fits underneath.
    i,y,x,front = v["wall"]
    face = np.where(front,1.,.074+.146*air)
    swell = .13*np.sin(.84*t+x*1.77)+.08*tilt*x
    if act==3:
        swell = .21*np.cos(t*1.14)*x
    surface = .63+.20*v["breath"]-.49*shut+swell*f.knob["swell"]-.19*low
    depth = surface-y
    foam = abs(depth)<.045+.034*low
    water(rgb,i,c["sun"],foam*face*(.47+.25*go))
    band = (depth>.061)&(depth<.21+.19*low)
    water(rgb,i,c["deep"],band*face*(.44+.41*go))
    ripple = abs(y-(.11+1.04*v["kick"]))
    water(rgb,i,c["tile"],(ripple<.122)*max(0.,1-v["kick"]*.94)*face*go)
    if curl:
        ring = abs(y-.05-.65*(1-curl))
        water(rgb,i,c["foam"],(ring<.09)*(x==-way)*face*curl*.77)
    # The snare drives a fan of spray up from the wave. On the return
    # length the second crest breaks half a stroke later.
    splash = v["clap"]
    drop = min(1.,max(0.,(3.5-age)/2))
    if splash<1.2 or drop:
        offset = y-(.56+.42*np.sin(min(splash,1.)*np.pi))
        spray = (abs(offset)<.235)*(v["grain"][i]<.56)
        water(rgb,i,c["sun"],spray*face*go*max(0.,1-splash)*.76)
        if drop:
            crest = abs(y-np.minimum(1.,(age-.42*second*(x<0))*1.38+.13))
            water(rgb,i,c["foam"],(crest<.16)*face*drop*.74)

    # Lid of the pool. The second breath cuts in from both walls instead.
    i,d,x,z,edge,front,diag = v["sky"]
    face = np.where(front,1.,np.where(z<-.39,.075,.42))
    p = d+.17*np.sin(3*z+t*.35)+.27*tilt
    glints = np.sin(6*p+t+np.sin(3*p-t*.48))
    water(rgb,i,c["deep"],(glints>.42)*face*(.34+.26*go+.23*air))
    water(rgb,i,c["tile"],(glints>.76)*face*(.39+.34*low))
    if drop:
        split = (1-abs(d) if second else abs(d))-min(1.,age*.85)
        water(rgb,i,c["foam"],(abs(split)<.22)*face*drop)
        water(rgb,i,c["sun"],(split<0)*face*drop*(v["grain"][i]>.59))
    if air:
        water(rgb,i,c["sun"],diag*face*air*.73)
    rgb *= s.light*(1-.75*shut)

    # Above the black line a solid cap and two narrow feet. When the real
    # swimmer breaches, the returning length has a broken mirror image.
    i,x,y,post,outer = v["face"]
    gap = way*(nose-x)
    up = age<10 or (v["breath"]>.63 and (n//16)%2==0)
    lane = (y>.85 if up else y<.15)&(~post)
    length = (.43+.19*e.thump)*(1-.57*curl)
    body = np.clip(1-gap/length,0,1)*(gap>-.045)
    feet = (gap<length)&(gap>.68*length)&outer
    cap = abs(gap)<.104+.045*voice
    # A sliver of unlit water around the head and the trailing feet.
    near = lane & (gap>-.2) & (gap<length+.09)
    rgb[i[near]] *= .16
    water(rgb,i,c["sun"],(body*.71+feet*.64)*lane*s.hero_light)
    water(rgb,i,c["foam"],cap*lane*(.72+.28*voice)*s.hero_light)
    if up and second:
        water(rgb,i,c["sun"],(y<.15)*outer*(abs(x+nose)<.26)*s.hero_light*.66)
    i,y,x,front = v["wall"]
    for bubble in v["bubble"]:
        bubble[0] += b
        a,side,speed = bubble
        far = abs(y-(.055+speed*a))
        size = .042+.048*min(1.,a)
        rim = abs(far-size)<.026
        water(rgb,i,c["foam"],rim*(x==side)*front*s.hero_light*max(0.,1-.32*a))
    v["bubble"] = [q for q in v["bubble"] if q[0]*q[2]<1.14]
    rgb *= min(1.,.15+3.7*f.energy)
