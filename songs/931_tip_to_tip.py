"""Make Luv, live in stereo. Two cream VU scales curl up the front
posts to meet over the dance floor. Black needles with cherry tips take
turns singing, one answering the other a half beat late. The clap releases
the peak markers. On the hook both swing into the red and kiss, trembling
against the stop. On the last return the scales turn over and kiss below.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Make Luv - Live", "artist": "Room 5, Oliver Cheatham", "bpm": 124.79, "seconds": 212}
SWATCHES = {"dial":"#ffce84","glass":"#00cead","ruby":"#ff0033","tip":"#fff3d6"}
KNOBS = {"Swing":Knob(1,.4,1.55),"Damping":Knob(1,.52,1.65)}
PADS = {"Kiss":Pad("fire","ruby"),"Swap L R":Pad("toggle","glass")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = cube.rails & (abs(x)>abs(z))
    dials = []
    for up in (1,-1):
        # The truss curves round the top of each meter. Parameterise its
        # outermost and innermost rows in the same scale divisions.
        i = np.flatnonzero((z>0) & ~side & (cube.posts | (y*up>0)))
        a,b = abs(x[i]),y[i]*up
        u = np.where(a>=b,1+b,3-a)/3
        outer = np.maximum(a,b)>.91
        marks = (np.cos(2*np.pi*16*u)>.36) & outer
        major = (np.cos(2*np.pi*4*u)>.91)
        j = np.flatnonzero((z>0) & ~side & ~cube.posts & (y*up<0))
        dials.append((i,u,marks,major,outer,(x[i]>0).astype(int),j,abs(x[j])))
    k = np.flatnonzero(side)
    rear = np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(),hero=Hero("voice",295,1030),dials=dials,k=k,
                channel=(x[k]>0).astype(int),z=(1-z[k])*.5,side=np.sign(y[k]),
                rear=rear,level=(y[rear]+1)*.5,lr=(x[rear]>0).astype(int),
                needle=np.array([.26,.3]),speed=np.zeros(2),peak=np.zeros(2),
                voice=np.zeros(2),delay=9.,clock=0.,kick=9.,clap=9.,kiss=99.,
                hand=0,turn=0,start=0,hold=0.,pitch=.5)


def band(x,w):
    return np.clip((w-abs(x))*105+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",295,1030),delay=9.,clock=0.,kick=9.,clap=9.,
                 kiss=99.,hand=0,turn=0,start=0,hold=0.,pitch=.5)
        for key in ("needle","speed","peak","voice"):
            v[key][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,turn=s.drops)
        if f.track and f.track.phrase:
            v["turn"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    kiss = s.drop or f.pad["Kiss"].pressed
    v["kiss"] = 0. if kiss else v["kiss"]+b
    age = v["kiss"]
    lock = max(0.,min(1.,(9-age)/2))
    n = e.beats-v["start"]
    answer = n//8%2
    mirror = n//16%2
    mode = (s.scene+v["turn"])%3
    down = (v["turn"]>=3) ^ (mode==2 and n>=32)
    go = max(s.drive,lock)
    v["clock"] += b
    t = v["clock"]
    v["kick"] = 0. if e.kick or kiss else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    cl = max(0.,1-v["clap"]/1.1)
    boom = max(0.,1-v["kick"]/.93)
    # Each syllable pushes a lever. Its echo lands on the other channel.
    voice = v["voice"]
    voice *= np.exp(-b/.55)
    v["delay"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.20 and h.since>s.span*.24):
        v.update(hand=1-v["hand"],pitch=h.pitch,delay=0.)
        voice[v["hand"]] = 1.
    if v["delay"]>=.5 and v["delay"]<8:
        voice[1-v["hand"]] = max(voice[1-v["hand"]],.73)
        v["delay"] = 9.
    if h.on:
        voice[v["hand"]] = max(voice[v["hand"]],h.level*.72)
    if f.audio.buckets_l is None or f.audio.buckets_r is None:
        levels = np.array([e.voice,e.rumble])
    else:
        levels = np.array([np.mean(q[:5]) for q in (f.audio.buckets_l,f.audio.buckets_r)])
    # Spring return with a mechanical stop. On a clap one meter recoils
    # while its partner carries on up. The release alternates every 8.
    v["hold"] += (e.rumble-v["hold"])*(1-np.exp(-b/.17))
    bass = v["hold"]
    mid = .155+.08*go+.14*bass+.25*levels
    swing = .32*voice+.09*h.level
    lean = .22*np.sin(t*np.pi/(2 if mode==1 else 4))*(1-.5*go)
    offset = np.array([lean,-lean])*(-1 if answer else 1)
    if mirror:
        offset += (.13*cl)*np.array([1,-1])
    else:
        offset[answer] -= .29*cl
    target = np.clip(mid+(swing+offset)*f.knob["Swing"],.075,.92)
    tremor = .963+.016*np.sin(13*t)+.016*e.air
    target = target*(1-lock)+tremor*lock
    pos,speed = v["needle"],v["speed"]
    if kiss:
        pos[:] = .97
        speed[:] = 0.
    # Keep spring integration stable when frames are missed.
    steps = max(1,int(b/.035)+1)
    dt = b/steps
    for _ in range(steps):
        speed += ((target-pos)*135-speed*(15*f.knob["Damping"]))*dt
        pos += speed*dt
    np.clip(pos,.04,.99,out=pos)
    peak = v["peak"]
    peak[:] = np.maximum(pos,peak-b*(.065+.58*cl))
    i,u,marks,major,outer,lr,j,r = v["dials"][int(down)]
    if f.pad["Swap L R"].active:
        lr = 1-lr
    gap = u-pos[lr]
    # The warm pool moves behind each needle, leaving the scale unlit
    # on either side. A narrow black slot separates pointer and dial.
    pool = band(gap,.145+.048*go+.22*lock)
    slot = band(gap,.052+.013*voice[lr])
    ticks = (marks | major)*(.16+.17*go+.14*e.air)
    face = np.maximum(pool*(.42+.28*go+.14*h.level),ticks)*(1-slot)
    red = np.clip((u-.875+.22*lock)*42,0,1)
    point = band(gap,.024+.01*voice[lr])
    tip = point*outer
    flag = band(u-peak[lr]-.07,.016)*(1-slot)
    rgb[i] = (face*(1-red))[:,None]*c["dial"]+(face*red+point*(~outer))[:,None]*c["ruby"]
    rgb[i] += (tip*(.65+.35*voice[lr])+.37*flag)[:,None]*c["tip"]
    if lock:
        # In overload the two green strips run up to the red stop together.
        trail = band(u-.18-.31*(1-boom),.125)*outer*lock
        rgb[i] += trail[:,None]*c["glass"]
    # Bass winds the paired counterweights along the opposite beam.
    radius = .13+.54*bass
    weight = band(r-radius,.115+.054*go)
    spark = band(r-.89*boom,.09+.10*boom)*go
    rgb[j] = (weight*(.34+.52*go))[:,None]*c["glass"]+spark[:,None]*c["dial"]
    if lock:
        rgb[j] += (band(r,.31)*lock)[:,None]*c["ruby"]
    # Side windows of the amp. Kicks pull a pair of green blocks forward,
    # claps let the peak flags fly back. Treble picks out the glass etching.
    k,z = v["k"],v["z"]
    top = v["side"]*(-1 if down else 1)>0
    stretch = band(z-(.08+.7*boom**2),.09+.058*bass)
    release = band(z-(.12+.73*(1-cl)),.14)*cl
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3)
    etch = (np.cos(48*z)>.38)*hat
    rgb[k] = (np.where(top,release,stretch)*go)[:,None]*c["glass"]
    rgb[k] += (etch*.57)[:,None]*c["dial"]
    if lock:
        rgb[k] += (top*band(z-.46,.32)*lock*.9)[:,None]*c["ruby"]
    p = v["rear"]
    echo = band(v["level"]-peak[v["lr"]],.056+.14*lock)
    rgb[p] = (echo*(.21+.46*go))[:,None]*c["glass"]
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))*min(1.,.24+3*f.energy)
