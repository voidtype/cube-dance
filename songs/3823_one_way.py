"""Free. Somebody is repainting the one-way signs outside a club.
A voice sprays fat pink strokes across the red Xs, the bass makes them
run, a clap rattles the can and the kick stamps the pavement. At the drop
the arrows burst out of the signs, free to point wherever they please.
The next choruses split the traffic, draw it back in and finally turn
every sign into two dancers facing each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Free", "artist": "Ultra Nate", "bpm": 125.0, "seconds": 727}
SWATCHES = {"spray": "#ff007d", "stop": "#d60c20", "gold": "#ffb500", "glint": "#fff2a6"}
KNOBS = {"nozzle": Knob(1., .55, 1.55), "stride": Knob(1., .4, 1.7)}
PADS = {"tag": Pad("fire", "spray"), "two way": Pad("toggle", "gold")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Front edges clockwise, then the four roads into the distance and
    # their far ends. The arrowheads step back on the inner chords.
    cross = abs(x)<abs(z)
    front = (cube.posts | cross) & (z>0)
    road = cube.rails & ~cross
    corner = (x>0).astype(int)+2*(y<0)
    edge = np.where(cube.posts,np.where(x>0,1,3),np.where(y>0,0,2))
    edge = np.where(road,4+corner,np.where(front,edge,8+edge))
    pos = np.where(cube.posts,-y*np.sign(x),np.where(road,-z,x*np.sign(y)))
    chord = np.where(cube.posts,abs(x),abs(y))
    idx = np.flatnonzero(cube.edges)
    signs = np.flatnonzero(cube.corners)
    # Spray crosses the nearest two half-edges as well as the sign.
    distance = np.where(cube.posts,abs(y),np.where(road,abs(z),abs(x)))
    return dict(hero=Hero("voice",320,1130),score=Score(),
                lines=(idx,edge[idx],pos[idx]*1.27,(chord[idx]>.88),corner[idx],
                       1-distance[idx],cube.posts[idx],cube.rng.random(len(idx)).astype(np.float32)),
                signs=(signs,corner[signs],cube.diagonals[signs],z[signs]>0),
                mark=np.full(4,9.),phase=np.zeros(12),rate=np.arange(12),
                last=0,note=9.,kick=9.,clap=9.,sub=0.,start=0,act=0,time=0.,
                tilt=1,pressure=0.,stamp=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",320,1130),note=9.,kick=9.,clap=9.,sub=0.,start=0,act=0,
                 last=0,tilt=1,pressure=0.,stamp=0,time=0.)
        v["mark"][:] = 9.
        v["phase"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,act=s.drops,pressure=0.,stamp=0)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        v["phase"][:] = 0.
        v["mark"][:] = .91
    n = e.beats-v["start"]
    act = v["act"]
    free = act>0 and s.storm>.59
    launch = min(1.,max(0.,(10-s.since)*.5))
    go = max(s.drive,launch)
    if not act and n<64:
        go *= .44
    v["time"] += b
    v["note"] += b
    v["mark"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["tilt"] *= -1
    v["sub"] += (e.rumble-v["sub"])*(1-np.exp(-b/.13))
    low = v["sub"]
    # The singer can paint an entire side with a long vowel. The next
    # attack skips to a different sign, high across the top, low below.
    if h.note or f.pad["tag"].pressed:
        j = int(h.pitch<.41)*2+(1-v["last"]%2)
        v["mark"][j] = 0.
        v["last"],v["note"] = j,0.
        v["stamp"] += 1
    if h.on:
        v["mark"][v["last"]] = min(v["mark"][v["last"]],.55)
    if e.kick:
        v["pressure"] += .38+.33*low
    jump = v["pressure"]*(1-np.exp(-b/.14))
    v["pressure"] -= jump
    # Phrases of eight choose lanes, sixteen reverse the stencils.
    # A long chorus gets six distinct dances, reordered at the next one.
    block = n//8
    dance = (n//32+max(0,act-1)*2)%6
    turn = 1-2*((block//2)%2)
    road = v["rate"]
    rate = .23+.11*((road*5+block)%4) if free else .19
    v["phase"] += (b*(.18+go*rate)+jump*.43)*f.knob["stride"]*(-1 if f.reverse else 1)*(not f.freeze)
    i,j,u,outer,corner,dist,post,grain = v["lines"]
    front,side = j<4,(j>=4)&(j<8)
    # Gold stencils. Each has a solid head, two black cuts, then a
    # thin tail on just one track. Before release they all obey the sign.
    twoway = f.pad["two way"].active
    split = twoway or free and (dance in (2,5) or (act==4 and launch))
    direction = np.ones(12,np.float32)
    if free:
        direction = np.where((road+block+act)%3==0,-1.,1.).astype(np.float32)
        if dance in (1,4):
            direction[1],direction[3] = -1,1
        if act==3 and launch:
            split = True
            direction[:] = -1.
    velocity = direction[j]*turn
    length = .44+.14*go+.24*launch
    if split:
        along = (2*abs(u)-1)*velocity
        length *= .88
    elif free and dance==3:
        along = u*np.where(outer,velocity,-velocity)
    elif free and dance==1:
        # The posts swing together in double time, with a half-step
        # delay for the answer on the roof and floor.
        along = u*velocity*(1.+post)
    elif free and dance==0 and block%4==3:
        along = (2*abs(u)-1)*velocity
    else:
        along = u*velocity
    # At the release the first arrow begins flush against the old X.
    run = v["phase"][j].astype(np.float32)
    if free and dance==4:
        run = run*.5+.24*np.sin(v["time"]*2.4+j).astype(np.float32)
    if free and dance==1:
        run += .5*(~post)
    head = (run-along*.5+.16)%1.
    tip = head*2-.138*(~outer)
    stencil = ((tip>0)&(tip<.44*length)) | ((tip>.58*length)&(tip<length)&outer)
    tail = (tip>1.12*length)&(tip<1.26*length)&outer
    open_road = ((j+block)%2==0) | (launch>.3)
    strength = np.where(front,.65+.21*go,np.where(side,.32+.38*go,.33*go))
    strength *= front | (side & open_road & (go>.5)) | ((j>=8)&open_road&(launch>.5))
    gold = stencil*strength
    white = stencil*(tip<.13)*strength*(.32+.32*launch)
    pink = tail*strength
    # The bass pulls wet paint down the posts in unequal lengths.
    a = v["mark"][corner]
    nozzle = f.knob["nozzle"]
    dab = np.clip((.51*nozzle-dist)*14,0,1)*np.clip(1.45-a,0,1)*front
    drip = (.16+.54*low)*np.where(outer,1.,.66)
    wet = post*(1-u<drip*1.5)*(1-u>.08)*(.33+.42*low)*np.where(front,1.,.105*go)
    spray = dab*(.75+.25*(grain>.52))
    pink = np.maximum(pink,np.maximum(spray,wet))
    gold *= 1-.74*spray*(1-launch)
    pink *= 1-.89*stencil*launch
    white += (abs(dist-.16-min(v["note"],.85)*.82)<.105)*(corner==v["last"])*front*max(0.,1-v["note"])
    # Kick opens the pavement under the feet. Clap whips the paint
    # can across the lintel. Hats leave a broken line on the side roads.
    k,clap = v["kick"],v["clap"]
    shoe = abs(abs(u)-min(.94,k*1.42))
    kick = ((j==2)|(j==10))*(shoe<.25)*(k<.83)*go
    rattle = abs(u*v["tilt"]+.76-2.45*clap)
    shake = ((j==0)|(j==8))*(rattle<.32)*(clap<.83)*go
    pink += (kick+shake)*np.where(front,.88,.107)
    white += ((shoe<.076)*kick+(rattle<.09)*shake)*.53*front
    hat = max(0.,1-abs(f.audio.beat-.5)*5.)*min(1.,e.air*3.)
    white += side*(abs(np.sin(8*u))>.82)*hat*.49
    # A dark pause before the next set of arrows is released.
    dim = s.light*(.16+.84*min(1.,max(0.,s.togo/8)))
    for ch in range(3):
        rgb[i,ch] = (gold*c["gold"][ch]+pink*c["spray"][ch]+white*c["glint"][ch])*dim
    i,j,x,near = v["signs"]
    tag = np.clip(1.75-v["mark"][j],0,1)
    solid = near & ((j+block)%2==0)
    red = x*near*(1-tag)*(.68 if not free else .045)
    outline = (~x)*near*np.maximum(.39*solid,tag)
    # In the chorus the X vanishes, then only its gold outline returns.
    halo = (~x)*np.maximum(near*launch,(~near)*launch*.52)
    for ch in range(3):
        rgb[i,ch] = (red*c["stop"][ch]+outline*c["spray"][ch]+halo*c["gold"][ch])*dim
    rgb *= (.28+.72*min(1.,3.6*f.energy))*s.hero_light
