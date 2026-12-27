"""A violet probe hunts for flaws on a petrol-blue silicon wafer. Each
vocal attack picks a speck, reads inwards and buffs it away. The perfect
wafer tips to one white edge on the drop and unfolds in diffraction rings.
The second pass opens sideways and the slice splits into two reflections."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Topic - Flawless (Radio Mix)", "artist": "The Ones", "bpm": 125.0, "seconds": 204}
SWATCHES = {"silicon": "#1033ed", "petrol": "#00c9df", "laser": "#9226ff",
            "line": "#f4fdff", "uv": "#4f08bb"}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # The front rim is always in focus. Include a short lip beyond
    # the corners so that the laser wraps onto the four depth beams.
    j = np.flatnonzero(z>.70)
    i = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    k = np.flatnonzero(z<-.76)
    top,_ = cube.route(3,7)
    right,_ = cube.route(5,7)
    return dict(hero=Hero("voice",350,1420), score=Score(), x=x,y=y,z=z,face=j,
                depth=i,rear=k,edge=(top,right),angle=np.arctan2(y[j],x[j]),
                radius=np.hypot(x[j],y[j]),time=0.,spin=0.,push=0.,low=0.,
                note=9.,beat=9.,clap=9.,site=0,hits=0,aim=0.,turn=1,start=0,passage=0)


def coat(rgb,i,tint,value):
    p = np.flatnonzero(value>.009)
    rgb[i[p]] += tint*value[p,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",350,1420),time=0.,spin=0.,push=0.,low=0.,
                 note=9.,beat=9.,clap=9.,site=0,hits=0,aim=0.,turn=1,start=0,passage=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,passage=s.drops,spin=0.,push=0.)
        if f.track and f.track.phrase:
            v["passage"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    flip,etch = n//8%2,n//16%2
    second = v["passage"]>=2
    act = (s.scene+second)%4
    age = s.since
    bloom = min(1.,max(0.,(10-age)/2))
    quiet = f.track and f.track.phrase and f.track.phrase.kind in ("intro","up","outro")
    go = max(bloom,s.drive*(.52 if quiet else 1.))
    v["time"] += dt
    v["note"] += dt
    v["beat"] = 0. if e.kick or s.drop else v["beat"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    if e.snap:
        v["turn"] *= -1
    if h.note:
        # The pitch picks a die in the next quadrant. Alternate calls
        # cross the spindle instead of stepping to a neighbour.
        step = (1,2,1,3) if not etch else (3,1,2,3)
        v["site"] += step[v["hits"]%4] if not flip else -1
        v["hits"] += 1
        v["aim"] = (v["site"]%4 + .84*h.pitch-.42)*TAU/4
        v["note"] = 0.
        v["push"] += .14+.19*h.pitch
    v["low"] += (min(1.,1.38*e.rumble)-v["low"])*(1-np.exp(-dt/.14))
    kick,clap,t,low = v["beat"],v["clap"],v["time"],v["low"]
    advance = v["push"]*(1-np.exp(-dt/.16))
    v["push"] -= advance
    v["spin"] += (1-2*flip)*(dt*(.13+.33*go+.32*low)+advance)
    a = v["spin"]
    # Projection of a tipped wafer. One axis foreshortens as the
    # spindle tilts. Rotation carries the scribe grid with the silicon.
    i = v["face"]
    x,y = v["x"][i],v["y"][i]
    u = x*np.cos(a)+y*np.sin(a)
    w = y*np.cos(a)-x*np.sin(a)
    tilt = .94+.68*low+.42*np.sin(.61*t)
    if act==2:
        u = abs(u)-.27
    if act==3:
        w = w+.25*np.sin(.84*t)
    r = np.sqrt(u*u+(1+tilt)*w*w)
    # On the kick a pressure ring expands from within. The vocal
    # iridescence travels along the brighter edge of the rotating disc.
    disc = 1.06+.21*low+.12*bloom
    breadth = .071+.063*go+.065*bloom
    rim = abs(r-disc)
    grid = (np.abs(np.sin(8.1*u))>.24)&(np.abs(np.sin(8.1*w))>.18)
    glaze = .5+.5*np.sin(10*r-2*a+1.4*w)
    surface = (rim<breadth) & (grid|bool(not etch))
    coat(rgb,i,c["silicon"],surface*(.68+.28*go))
    coat(rgb,i,c["petrol"],surface*glaze**2*.95)
    coat(rgb,i,c["petrol"],(abs(r-disc+.078)<.026)*(.66+.27*go))
    expanding = abs(r-.81-1.19*kick)
    coat(rgb,i,c["petrol"],(expanding<.085)*go*max(0.,1.13-.92*kick))
    # The sawn edge seen in the reflection follows the opposite tilt.
    j = v["rear"]
    skew = v["x"][j]*np.sin(a)+v["y"][j]*np.cos(a)
    line = abs(abs(skew)-(.38+.42*low))
    coat(rgb,j,c["uv"], (line<.088+.08*bloom)*go*.73*float(not quiet))
    if second and (etch or bloom):
        coat(rgb,j,c["petrol"],(line<.082)*go*.54)

    # The shutter slams down a diagonal pair of tracks on a clap.
    # Kick returns on the other pair. Hat ticks along the ruler.
    j = v["depth"]
    back = (1-v["z"][j])*.5
    diag = v["x"][j]*v["y"][j]*v["turn"]>0
    p = back if not etch else 1-back
    coat(rgb,j,c["laser"],(abs(p-1.72*clap)<.16)*diag*go)
    coat(rgb,j,c["silicon"],(abs(back-1.25*kick)<.18)*(~diag)*go)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else kick%1
    hat = max(0.,1-5.5*abs(phase-.5))*min(1.,e.air*3.6)
    coat(rgb,j,c["line"],(np.abs(np.sin(23*back))<.45)*hat*diag)
    if bloom:
        band = np.abs(np.sin(9*back+2.5*age))
        coat(rgb,j,c["petrol"],(band<.53)*bloom*.82)
        coat(rgb,i,c["laser"],(abs(r-disc-.32)<.113)*bloom*.89)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # The laser selects a radial cut. The head travels from the outer
    # circumference into the polished band, erasing the tiny white burr.
    bearing = v["aim"]+.4*np.sin(t*.9)+.22*min(1.,v["note"])
    error = v["angle"]-bearing
    cross = abs(np.sin(error))
    ray = np.cos(error)>0
    size = .21+.14*h.level
    probe = (cross<size)&ray
    if second and go>.5:
        probe |= (cross<size*.7)&(~ray)
    age_note = v["note"]
    intensity = max(h.level,np.exp(-age_note/.46))
    read = (v["radius"]<1.46-.49*min(1.,age_note*1.35))
    rgb[i[probe]] *= .11
    coat(rgb,i,c["laser"],probe*(.79+.24*intensity)*s.hero_light)
    coat(rgb,i,c["line"],(cross<.076+.062*intensity)*probe*s.hero_light*(.58+.62*intensity))
    coat(rgb,i,c["line"],probe*read*(abs(cross-.19)<.06)*s.hero_light)
    # Exactly one edge at the instant of approval. It opens across
    # the front face in a fraction of a beat, then resolves into rings.
    if age<1.3:
        along = x if second else y
        reveal = min(1.,max(0.,(age-.26)/.76))
        rgb *= reveal
        rgb[v["edge"][int(second)]] += c["line"]*(1-reveal)
        coat(rgb,i,c["line"],(abs(along-1+2*reveal)<.18)*min(1.,reveal*5,4*(1.3-age)))
    rgb *= min(1.,.12+3.5*f.energy)
