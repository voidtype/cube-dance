"""Look through a weathered stone. A grey room is hiding a violet street.
Only through the moving hole can you see the eaves and the lit windows.
Two eyes blink back on the vocal, always in a different window. At the drop
we go through head first. The grey room shrinks into the hole behind us.
On the next passes a second opening cuts across the first like a double lens."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Look Right Through - MK Dub III", "artist": "Storm Queen, MK", "bpm": 120.0, "seconds": 352}
SWATCHES = {"stone":"#b4bbc6", "room":"#506288", "dusk":"#6407ff",
            "window":"#ff46bd", "eye":"#13ffad"}
KNOBS = {"aperture":Knob(1.,.66,1.32), "drift":Knob(1.,.15,2.)}
PADS = {"look":Pad("fire","eye"), "other side":Pad("hold","dusk")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    face = np.flatnonzero(z>.74)
    side = np.flatnonzero(cube.rails & (abs(z)<.76) & (abs(x)>.74))
    back = np.flatnonzero((z<-.76)&cube.edges)
    u,v = x[face],y[face]
    flat = abs(u)>abs(v)
    # The same set of windows continues round all four bends in the street.
    road = np.where(flat,np.where(u>0,v+1,5-v),np.where(v>0,3-u,7+u))
    ledge = np.maximum(abs(u),abs(v))>.91
    grit = cube.rng.random(len(u)).astype(np.float32)
    return dict(score=Score(), hero=Hero("voice",285,1080), face=face, x=u, y=v,
                line=road, rim=ledge, inner=z[face]<.9, cross=cube.diagonals[face],
                rough=.037*np.sin(23*road)+.022*np.cos(39*road)+.038*(grit-.5),
                dust=grit, side=side, depth=1-z[side], high=y[side]>0,
                back=back, far=np.where(cube.posts[back], y[back],x[back]),
                rear=(z[back]<-.9), t=0., slide=0., aim=0.,
                age=9., kick=9., snap=9., low=0., sideway=1, number=0, start=0)


def add(rgb,idx,colour,power):
    j = np.flatnonzero(power>.007)
    rgb[idx[j]] += colour*power[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(t=0.,slide=0.,aim=0.,age=9.,kick=9.,snap=9.,
                 low=0.,number=0,start=0,hero=Hero("voice",285,1080))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,number=s.drops)
        if f.track and f.track.phrase:
            v["number"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.5*s.span)
    n = e.beats-v["start"]
    act = (s.scene+v["number"])%3
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.13))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["age"] += dt
    if h.note or f.pad["look"].pressed or s.drop:
        v["sideway"] *= -1
        v["age"] = 0.
        v["aim"] = v["sideway"]*(.12+.25*h.pitch)
    v["slide"] += (v["aim"]-v["slide"])*(1-np.exp(-dt/.11))
    fan = np.clip((10-s.since)/2,0,1)
    go = max(s.drive,fan)
    beyond = f.pad["other side"].held or (s.drops>0 and s.storm>.60 and s.togo>8)
    low = v["low"]
    v["t"] += dt*f.knob["drift"]*(.096+.14*go+.067*low)
    t = v["t"]
    i,x,y,u = v["face"],v["x"],v["y"],v["line"]
    # The hole rolls in a lopsided orbit. Its nearest point on the frame is
    # always in view. The bass leans the stone over towards the audience.
    centre = t+.39*np.sin(.83*t)+v["slide"]
    cx,cy = np.cos(centre),np.sin(centre)
    ax = (.73+.12*np.cos(.73*t))*cx
    ay = (.78+.10*np.sin(.55*t))*cy
    if act==2:
        ax,ay = ay,-ax
    dx,dy = x-ax,y-ay
    radius = (.74+.16*low+.12*e.thump)*f.knob["aperture"]
    if s.togo<8:
        radius *= .64+.045*s.togo
    if beyond:
        radius *= .82
    r = np.sqrt(dx*dx+(dy+.32*low*dx)**2)
    if beyond and v["number"]>1:
        r = np.minimum(r,np.hypot(x+ax,y+ay)*1.18)
    # A huge stone passes our heads. Its lip races off down the depth rails.
    passby = max(0.,1-s.since/2.5)
    d = r-radius-1.65*passby**2+v["rough"]
    lip = np.clip((.143+.047*e.thump-abs(d))*24,0,1)
    street = (d>.16) if beyond else (d<-.16)
    if passby>0:
        street = street | (d<-.15)
    # A hairline of grey plaster outside, solid violet lintels within.
    wall = (~street)&(abs(d)>.17)&v["inner"]&(~v["rim"])&(~v["cross"])
    add(rgb,i,c["room"],wall*(.46+.18*go))
    drift = .23*np.sin(t*.62)+(.20*low if n//8%2 else -.20*low)
    row = u if n//16%2==0 else abs(u-4)
    house = row*(1.65 if act!=1 else 2.18)+drift
    cell = abs(house-np.rint(house))
    sash = (cell<.099+.049*low)&v["rim"]
    eave = (cell>.295)&(~v["inner"])
    add(rgb,i,c["dusk"],street*(eave|v["cross"])*(.66+.33*go+.24*fan))
    add(rgb,i,c["window"],street*sash*(.6+.34*low))
    add(rgb,i,c["stone"],lip*(.39+.32*v["dust"]+.10*e.thump))
    # Bass rolls the far wall into a little stack of retreating grey slats.
    j,b = v["back"],v["far"]
    slat = (abs(np.sin(5*b+1.1*t))<.38)&v["rear"]
    add(rgb,j,c["room"],slat*(.32+.42*low)*go)
    # Kick opens the cellar doors. The clap shuts the shutters upstairs.
    j,b,top = v["side"],v["depth"],v["high"]
    k,a = v["kick"],v["snap"]
    shut = np.where(top,1.73-2.2*a,.29+1.94*k)
    add(rgb,j,c["window"],np.clip(1.5-abs(b-shut)*6.1,0,1)*go*.88)
    add(rgb,j,c["dusk"],(np.cos(b*9-4*low)>.64)*(.32+.55*low)*go)
    if s.since<2.5:
        add(rgb,j,c["stone"],(abs(b-.21-.84*s.since)<.25)*.88)
    floor = abs(y)>.75
    beam = np.where(y>0, .78-1.31*a, 1.22*k)
    split = abs(abs(x)-beam)
    add(rgb,i,c["dusk"],(split<.14)*floor*go*(.66+.27*fan))
    add(rgb,i,c["window"],(split<.072)*floor*go*.75)
    rgb *= s.light*(.21+.79*np.clip(s.togo/8,0,1))*(.94-.2*h.shine+.25*fan)
    # A pair of eyes in their own dark recess. Before the crossing they
    # track the centre of the hole. After it they peer over the stone's lip.
    look = u[np.argmin((x-ax)**2+(y-ay)**2)]
    if beyond:
        look += (1.04 if v["number"]<2 else 1.25)*v["sideway"]
    distance = abs((u-look+.12*v["sideway"]+4)%8-4)
    blink = max(h.level,np.exp(-v["age"]/.52),float(f.pad["look"].pressed))
    eyes = abs(distance-(.155+.057*blink))
    recess = distance<.34
    rgb[i[recess]] *= .14
    add(rgb,i,c["eye"],(eyes<.065+.052*blink)*(.59+.68*blink)*s.hero_light)
    rgb *= min(1.,.14+3.6*f.energy)
