"""A binary counter wired round the truss. Every lead note adds one. An extinguished
switch hands a copper spark to the next, while the snare prints the sum overhead.
The build sets seven bits. At the drop they clear in order and the eighth alone
blazes, sending its answer back down three wires. Subsequent carries start on
opposite hands, run in parallel, and finally read out the sum and its inverse.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Everything For A Reason", "artist": "TC", "bpm": 174.0, "seconds": 240}
SWATCHES = {"on":"#cdf6ff", "wire":"#0736ff", "spark":"#db691e", "read":"#119fff"}
KNOBS = {"carry":Knob(1.,.5,1.8), "digits":Knob(1.,.58,1.4)}
PADS = {"add one":Pad("fire","spark"), "invert":Pad("hold","wire")}
ORDER = np.array([3,1,0,2,6,4,5,7])
BITS = 1 << np.arange(8)


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Both ends of the chain always face the crowd.
    chains = []
    for mask in (0,4,2,6):
        path = ORDER^mask
        links = [cube.route(int(i),int(j)) for i,j in zip(path,path[1:])]
        chains.append((path,np.argsort(path)[g.near],links))
    outer = (np.abs(cube.xyz)>1.27).sum(axis=1)>=2
    wire = (z>.72) | outer
    rails = np.flatnonzero(cube.rails & wire)
    posts = np.flatnonzero(cube.posts & wire)
    chip = np.flatnonzero(cube.corners & ((z>0)|cube.diagonals))
    u = .5+.5*np.where(abs(x)<abs(z),x,z)
    return dict(hero=Hero("lead",315,820), score=Score(), chains=chains,
                x=x,y=y,z=z, depth=np.where(z>.72,1.,np.where(z<-.72,.32,.57)).astype(np.float32),
                wire=wire,posts=posts, rails=rails, chip=chip, diag=cube.diagonals, gaps=g.gaps,
                arm=g.arm, u=u[rails], index=np.clip((8*u[rails]).astype(int),0,7),
                count=1, start=0, printed=1, mask=0, stage=0, kick=9., snap=9.,
                age=9., pitch=.5, tick=0., low=0., pulses=[], glow=np.zeros(8,np.float32),
                raised=0, shift=0, word=0)


def put(rgb,i,colour,level):
    j = np.flatnonzero(level>.01)
    if len(j):
        rgb[i[j]] += colour*level[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,820), count=1,start=0,printed=1,mask=0,stage=0,
                 kick=9.,snap=9.,age=9.,tick=0.,low=0.,pulses=[],raised=0,shift=0)
        v["glow"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for key in ("kick","snap","age","tick"):
        v[key] += b
    v["glow"] *= np.exp(-b/.7)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    if s.togo<12 and s.since>10:
        v["mask"] = v["stage"]%4
    if s.drop:
        stage = s.drops
        if f.track and f.track.phrase:
            stage = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                        for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.22*s.span) or stage
        v.update(stage=stage,mask=(stage-1)%4,start=e.beats,count=128,
                 printed=127,kick=0.,snap=0.,pulses=[],raised=0,shift=0)
        v["glow"].fill(0)
    path,bit,links = v["chains"][v["mask"]]
    n = e.beats-v["start"]
    low,kick,snap = v["low"],v["kick"],v["snap"]
    if e.kick:
        v["kick"] = kick = 0.
        v["shift"] ^= 1
    if e.snap:
        v.update(printed=v["count"],snap=0.)
        snap = 0.
    age = s.since
    burst = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,burst)
    build = min(1.,max(0.,1-s.togo/12))
    note = h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["age"]>.31)
    if note or f.pad["add one"].pressed:
        v.update(age=0.,pitch=h.pitch,word=v["word"]+1)
        if (age>=3.5 and not build) or f.pad["add one"].pressed:
            before = v["count"]
            after = (before+1)%256
            v["count"] = after
            for j in range(7):
                if not before & (1<<j):
                    break
                v["pulses"].append([j,-.12*j])
            v["glow"][(before ^ after)&BITS != 0] = 1.
    if build>0 and age>10:
        v["raised"] = min(7,1+int(8*build))
        v["count"] = (1<<v["raised"])-1
    value = v["count"]
    if age<1.68:
        # 01111111 + 1. The last carry has just one destination.
        j = min(6,int(age/.24))
        value = 127 & ~((1<<(j+1))-1)
        v["glow"][j+1] = 1.
    if f.pad["invert"].held:
        value ^= 255
    on = (value & BITS)!=0
    x,y,z,d = v["x"],v["y"],v["z"],v["depth"]
    i = v["chip"]
    digit = bit[i]
    glow = v["glow"][digit]
    switches = on[digit]
    # Solid porcelain switches. On the off state the X is completely black.
    lamps = switches*(.54+.13*go+.07*glow)*np.where(z[i]>0,1.,.61)

    # Bass extends the live terminals. After every eight beats the live
    # and return wires exchange their roles on the two front posts.
    i = v["posts"]
    u = .5+.5*y[i]
    side = (x[i]>0) ^ bool(n//8%2)
    a = np.where(side,u,1-u)
    if n//16%2:
        a = abs(2*a-1)
    length = (.16+.48*low)*f.knob["digits"]
    teeth = (a*6)%1<.55
    bus = (a<length)*teeth
    put(rgb,i,c["wire"],bus*d[i]*(.32+.64*go))
    put(rgb,i,c["read"],(abs(a-length)<.063)*d[i]*(.49+.41*go))
    terminal = (v["arm"][i]<.21+.20*low)*on[bit[i]]
    put(rgb,i,c["read"],terminal*d[i]*(.3+.32*go))
    # Kick writes an address from the centre outwards. Snare latches the
    # register in eight distinct cells, leaving the old number between hits.
    i,u,j = v["rails"],v["u"],v["index"]
    top = y[i]>0
    if n//8%2:
        j = 7-j
    read = ((v["printed"]&BITS[j])!=0)
    if v["stage"]>=3 or n//16%2:
        read ^= ~top
    cell = abs(u*8-np.floor(u*8)-.5)<.29*f.knob["digits"]
    put(rgb,i,c["wire"],cell*read*d[i]*(.32+.35*go+.23*burst))
    k = abs(2*u-1)
    travel = k if v["shift"] else 1-k
    strike = abs(travel-min(1.,kick*1.48))<.215
    put(rgb,i,c["read"],(~top)*strike*go*d[i]*max(0.,min(1.,(1.05-kick)*3)))
    stamp = (abs(u-.5)<.08+.87*snap)*cell*top
    put(rgb,i,c["spark"],stamp*d[i]*max(0.,1-snap)*(.35+.65*go))
    put(rgb,i,c["read"],(v["arm"][i]<.26+.14*go)*on[bit[i]]*d[i]*.53)
    # Carry overflow launches three packets, then delayed reflections from
    # the other end. Subsequent drops use paired or alternating buses.
    if burst:
        gap = v["gaps"][:,path[7]]
        t = age-1.68
        if t>=0:
            phase = (t*.85)%2
            radius = phase if phase<1 else 2-phase
            band = (abs(gap-radius)<.15)&v["wire"]
            rgb += c["read"]*(band*d*burst*.85)[:,None]
            if v["stage"]%2==0 or v["stage"]>=4:
                echo = (abs(v["gaps"][:,path[0]]-(1-radius))<.14)&v["wire"]
                rgb += c["spark"]*(echo*d*.83*burst)[:,None]
            rgb[i] += (cell*~read*d[i]*burst*.51)[:,None]*c["wire"]

        else:
            for ix,(led,along) in enumerate(links):
                if ix<=int(age/.24):
                    put(rgb,led,c["wire"],(along<age/.24-ix)*(.85-.062*ix))
            led,along = links[min(6,int(age/.24))]
            put(rgb,led,c["spark"],(abs(along-age/.24%1)<.29)*1.2)
    rgb *= s.light*(1-.81*build)
    # Readable even at the end of a carry. Sparks stop at the switch.
    rgb[f.cube.corners] = 0.
    rgb[v["chip"]] = c["on"]*(lamps*(1-.56*build))[:,None]
    if 1.68<=age<3.5:
        rgb[f.cube.corner[path[7]]] = c["on"]*.91
    # Bronze carries and a separate strike at the front for every note,
    # including odd numbers with no overflow.
    for pulse in v["pulses"][-10:]:
        ix,at = pulse
        pulse[1] += b*f.knob["carry"]
        if at<0:
            continue
        led,along = links[ix]
        lag = at*1.65-along
        put(rgb,led,c["spark"],np.clip((.38-abs(lag))*5,0,1)*s.hero_light)
    v["pulses"] = [p for p in v["pulses"][-10:] if p[1]<.88]
    i = v["posts"]
    hand = (z[i]>0)&((x[i]>0)==bool(v["word"]%2))
    hit = max(np.exp(-v["age"]/.58),h.level*.75)
    loc = np.abs(y[i]-(1.28*v["pitch"]-.64))
    put(rgb,i,c["spark"],hand*(loc<.27)*hit*1.3*s.hero_light)
    put(rgb,i,c["on"],hand*(loc<.094)*hit*s.hero_light)
    rgb[~v["wire"] & ~f.cube.corners] = 0.
    rgb *= min(1.,.34+3*f.energy)
    np.minimum(rgb,.69,out=rgb)
