"""A tour guide walks the front parapet. The tune skips the yellow umbrella
forward and forty tourists bunch up below it to take the same photograph.
At the drop the guide disappears around the corner. They bolt into the side
streets and up the walls, leaving one latecomer to discover the terracotta
skyline. On the return they tumble down from the roof in opposing streams."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Tourist - Short Version", "artist": "Tobi Kramer", "bpm": 124.0, "seconds": 210}
SWATCHES = {"lemon": "#ffdc03", "linen": "#ffc48b", "sky": "#51cfff",
            "tile": "#f44518", "film": "#fffcdf"}
KNOBS = {"stride": Knob(1, .4, 1.8), "canopy": Knob(1, .55, 1.65)}
PADS = {"photo": Pad("fire", "film"), "scatter": Pad("hold", "tile")}


def setup(cube):
    # Streets with equal spacing despite the short truss sections at the ends.
    x,y,z = (cube.xyz / 1.3).T
    i = np.flatnonzero(cube.edges)
    post = cube.posts[i]
    across = ~post & (abs(x[i]) < abs(z[i]))
    u = np.where(post, y[i], np.where(across,x[i],z[i])) * .64 + .5
    front = (post | across) & (z[i]>0)
    roof = ~post & (y[i]>0)
    right = np.where(post,x[i]>0,np.where(across,z[i]<0,x[i]>0))
    lane = np.where(post,0,np.where(across,4,8)) + 2*np.where(post,z[i]<0,y[i]>0) + right
    j = np.flatnonzero(cube.corners)
    side = np.where(right,1.,-1.).astype(np.float32)
    count = np.where(post,6.,2.).astype(np.float32)
    pace = cube.rng.uniform(.32,.63,12).astype(np.float32)
    return dict(count=count, side=side, sign=np.where(post,1.,-1.).astype(np.float32),
                base=np.where(front,1.,np.where(post | across,.42,.67)).astype(np.float32),
                along=u*count, fold=abs(u-.5)*count*1.5, rim=np.where(post,u,abs(u-.5)*2),
                score=Score(), hero=Hero("lead",555,1050), i=i, j=j, x=x, y=y, z=z,
                post=post, roof=roof, across=across, front=front, right=right, u=u,
                lane=lane, diag=cube.diagonals[j], time=0., step=0., guide=0., trip=0.,
                age=9., kick=9., snap=9., itinerary=0, pitch=.4, last=-1., open=0.,
                pace=pace[lane])


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",555,1050), step=0., guide=0., trip=0., open=0.,
                 age=9., kick=9., snap=9., last=-1.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if f.pad["photo"].pressed or (e.snap and v["snap"]>.72) else v["snap"]+b
    v["age"] += b
    if s.drop:
        v.update(trip=0.,open=1.,itinerary=e.beats,age=0.)
    n = e.beats-v["itinerary"]
    turn = n//8%2
    act = s.scene%3
    drive = max(s.drive, min(1.,max(0.,10-s.since)))
    lost = f.pad["scatter"].held or (s.drops and s.calm<4 and (s.storm>.58 or s.since<16))
    v["open"] += (float(bool(lost))-v["open"])*(1-np.exp(-b/.75))
    free = v["open"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["age"]>.28):
        v["age"],v["pitch"] = 0.,h.pitch
        v["step"] += (.105+.21*h.pitch)*f.knob["stride"]
    pop = np.exp(-v["age"]/.38)
    if e.kick:
        v["step"] += .075*f.knob["stride"]
    v["guide"] += (v["step"]-v["guide"])*(1-np.exp(-b/.17))
    walk = lambda t: np.clip(.5-.63*np.cos(np.pi*t),0,1)
    pos = walk(v["guide"])
    v["last"] += (pos-v["last"])*(1-np.exp(-b/2.5))
    if s.togo < 5:
        pos += (1-pos)*max(0.,1-s.togo/5)
    flash = np.exp(-v["snap"]/.24)
    foot = min(1.,v["kick"]*1.55)
    v["trip"] += b*(.38+.52*e.rumble+.42*pop)*f.knob["stride"]*(-1 if f.reverse else 1)
    i,j = v["i"],v["j"]
    x,y,z = v["x"],v["y"],v["z"]
    post,roof,across,u = v["post"],v["roof"],v["across"],v["u"]
    front,right = v["front"],v["right"]
    # Four walking groups on each horizontal pair and six on each post.
    # When they run loose the bass controls the length of their stride.
    lane = v["lane"]
    side = v["side"]*(-1 if turn else 1)
    if free<.5:
        offset = abs(pos-right.astype(np.float32))
        centre = np.where(post,.25+.45*offset,np.where(across,pos,.82-.35*offset))
        parade = (u-centre)/(.48+.45*np.sin(np.pi*pos))
        line = (abs(parade)<.5) & (~roof | ~across)
        d = parade*v["count"]+.23*np.sin(v["time"]*np.pi*2+lane*.4)
    else:
        direction = side if n//16%2==0 else v["sign"]
        if s.drops%2==0:
            direction = np.where(post,-1.,side) if not turn else -direction
        if act==1:
            direction = v["sign"]*side
        d = v["along"] - direction*(v["pace"]*v["trip"]+.54*foot)
        if act==2:
            d = v["fold"] - v["trip"]*.52
        line = True
    gap = abs(d-np.rint(d))
    width = .114+.037*drive+.025*e.rumble-.03*free
    dots = np.clip((width-gap)*29,0,1)*line
    blue = (np.rint(d).astype(int)+lane)%2==0
    power = (.52+.13*drive+.19*free)*v["base"]*dots
    for colour,mask in (("sky",blue),("linen",~blue)):
        k = np.flatnonzero(mask & (dots>0))
        rgb[i[k]] = power[k,None]*(c[colour]+(c["film"]-c[colour])*flash)
    # A kick throws the feet up the uprights. The clap opens camera shutters
    # in alternate corners and leaves a blue strip of film on the roof.
    hop = abs(u-(foot if not turn else 1-foot))
    if foot<1:
        rgb[i[post & (front | bool(turn)) & (hop<.135)]] += drive*(1-foot**3)*.78*c["lemon"]
    strip = roof & (abs(u-.5)<.46*flash)
    rgb[i[strip]] += (.38+.31*flash)*c["sky"]
    near = z[j]>0
    select = (x[j]*y[j]>0) ^ bool(turn)
    rgb[j] += (flash*(select | near)*v["diag"]*.92)[:,None]*c["film"]
    # Evening climbs the buildings from the selected corner. A sustained
    # hot rim on the first eight beats, then windows open in it.
    view = free*(.52+.38*e.rumble+.27*(s.since<8))
    rim = v["rim"]
    cut = .17+.28*e.rumble+.14*np.cos(v["time"]*1.57+side)
    if s.drops%2==0:
        rim = 1-rim
    wall = (rim<cut+.11*(s.since<8)) & front
    rgb[i[wall]] += (view*(1-.88*dots[wall]))[:,None]*c["tile"]
    lit = near & (select | (s.since<8) | (e.rumble>.69) | v["diag"])
    rgb[j[lit]] += view*c["tile"]
    rgb *= s.light*(.27+.73*min(1.,s.togo/8))
    # Scalloped umbrella, its bright brass button and the late photographer.
    # Once the guide goes missing the tune picks out a single yellow traveller.
    tip = pos*(1-free)+free*(.13+.74*v["pitch"])
    delta = abs(x-1.59*(tip-.5))
    r = (.26+.12*pop+.09*h.level)*f.knob["canopy"]
    canopy = (z>.74) & (y>.77+.08*pop) & (delta<r)
    ribs = np.where(delta<r*.25,1.,np.where((delta/r*4)%1<.22,.38,.83))
    rgb[canopy] = (ribs[canopy,None]*s.hero_light*(1-free)*1.24)*c["lemon"] + rgb[canopy]*free
    rgb[canopy & (delta<.057)] += c["film"]*.56*(1-free)*s.hero_light
    hero = front & post & (right==(int(v["step"]*6)%2==0)) & (abs(u-tip)<.105+.11*pop)
    rgb[i[hero]] += free*(.73+.54*pop)*s.hero_light*c["lemon"]
    late = (y<-.8)&(z>.8)&(abs(x-1.43*(v["last"]-.5))<.095+.08*pop)
    rgb[late] += c["film"]*(.68+.4*pop)*s.hero_light
    rgb *= min(1.,.16+3.5*f.energy)
