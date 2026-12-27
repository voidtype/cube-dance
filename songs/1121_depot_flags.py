"""Out In the Cold. A tiny apricot traveller follows black pennants cut from
the ice. Each clear note is a step. The wind erases the trail and for the last
eight bars the traveller is lost. A left-to-right clearing reveals a warm
cross-paned window one edge away. A reflection appears under the ice on the
next drop and on the last there are two huts signalling through a blizzard."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Out In the Cold", "artist": "BCee", "bpm": 174.0, "seconds": 311}
SWATCHES = {"polar": "#3034ea", "ice": "#70ceff", "snow": "#dcfaff",
            "lamp": "#ff8b16", "hearth": "#ff3b04"}
KNOBS = {"wind": Knob(1., .25, 2.), "beacon": Knob(1., .25, 1.65)}
PADS = {"signal": Pad("fire","lamp"), "whiteout": Pad("hold","snow")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = (z>.76) & ~(cube.rails & (abs(z)<abs(x)))
    ground = (y<-.75) & ~cube.posts
    # Six flag intervals across the front, another three round each bend.
    u = np.where(abs(x)<abs(z),x,np.sign(x)*(2-z))
    # Each hut sits astride three beams with a dark window frame and
    # separate orange crossbars in the actual corner lacing.
    huts = []
    for side in (1,-1):
        for height in (-1,1):
            dist = np.sqrt((x-side)**2+(y-height)**2+(z-1)**2)
            i = np.flatnonzero(dist<1.55)
            huts.append((i,dist[i],cube.corners[i],cube.diagonals[i]))
    snow = np.flatnonzero(~ground & ((z>-.55) | cube.posts))
    lane = a.lane[snow].astype(np.float32)
    return dict(score=Score(), hero=Hero("voice",290,1040), x=x, y=y, z=z, u=u,
                front=front, ground=np.flatnonzero(ground & (z>-.4)), snow=snow, huts=huts,
                lane=lane, grain=a.grain[snow], post=np.flatnonzero(cube.posts),
                roof=np.flatnonzero(cube.rails & (y>0)), 
                walker=-.78, stop=-.78, note=9., kick=9., gale=9., sign=1, base=0,
                wind=0., heat=0., time=0., low=0., lamp=0., step=0, depot=0)


def tint(rgb,i,tone,v):
    take = np.flatnonzero(v>.008)
    j = i[take]
    for k in range(3):
        rgb[j,k] += tone[k]*v[take]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,1040),walker=-.78,stop=-.78,note=9.,kick=9.,gale=9.,
                 sign=1,base=0,wind=0.,heat=0.,time=0.,low=0.,lamp=0.,step=0,depot=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(base=e.beats,depot=s.drops,lamp=1.)
        if f.track and f.track.phrase:
            v["depot"] = max(s.drops,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                                  for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.18*s.span))
    n = e.beats-v["base"]
    reverse, flank, scene = n//8%2, n//16%2, s.scene%4
    show = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,show)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    if e.snap:
        v.update(gale=0.,sign=-v["sign"])
    v["gale"] += dt
    v["note"] += dt
    v["time"] += dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.18))
    v["wind"] += dt*f.knob["wind"]*(.21+.59*go+.25*e.air)
    lost = 0<s.togo<=32 and s.since>16
    if h.note or f.pad["signal"].pressed:
        v["note"] = 0.
        if not lost or f.pad["signal"].pressed:
            v["step"] = (v["step"]+1)%10
            v["stop"] = .312*(2.5-abs(5-v["step"]))
    v["walker"] += (v["stop"]-v["walker"])*(1-np.exp(-dt/.11))
    if f.pad["signal"].pressed:
        v["lamp"] = 1.
    v["lamp"] *= np.exp(-dt/2.5)
    v["heat"] += (float(v["depot"]>0 and go>.42 and not lost)-v["heat"])*(1-np.exp(-dt/2))
    x,y,z,front = v["x"],v["y"],v["z"],v["front"]
    low,t,k,gale = v["low"],v["time"],v["kick"],v["gale"]
    step, wind = v["walker"],v["wind"]
    call = max(.9*h.level,np.exp(-v["note"]/.58),v["lamp"])
    # A flag is negative space. The black notch tapers across three
    # parallel strips and closes up again behind the traveller.
    i = v["ground"]
    u = v["u"][i]
    spacing = (u+.78)/.312
    d = spacing-np.floor(spacing)
    last = (u-step)*(1 if v["step"]<=5 else -1)
    flag = (d<.24+.14*(y[i]>-.9)) & (last>-.44)
    shelf = np.clip(1.3-.39*abs(u),0,1)
    blue = (~flag)*shelf*(.41+.31*low+.15*go)
    tint(rgb,i,c["ice"],blue*(last>-.56))
    tint(rgb,i,c["polar"],blue*(last<=-.56))
    # A kick splits the ice away from the boots. A bass swell heaves
    # the two shelves to different heights at the sides of the stage.
    crack = abs(abs(u-step)-k*2.8)
    tint(rgb,i,c["snow"],(crack<.19)*(~flag)*max(0.,1-k)*go)
    i = v["post"]
    height = y[i]+1
    bank = .24+.62*low+.13*np.sin(.8*t+2*x[i])+.11*x[i]*(1-2*reverse)
    ridge = height-bank
    power = (.34+.58*go)*np.where(front[i],1.,.31)
    tint(rgb,i,c["polar"],(ridge<0)*power)
    tint(rgb,i,c["ice"],(abs(ridge)<.077)*power)
    if k<.9:
        split = abs(height-.16-1.85*k)
        tint(rgb,i,c["ice"],(split<.20)*go*(.9-k))
    # Crosswinds in two depths. Sharp snare gusts carve one broad diagonal
    # through the dry snow. The hats only lift spindrift along the roof.
    i = v["snow"]
    a,b,d = x[i],y[i],z[i]
    grain,lane = v["grain"],v["lane"]
    gust = f.pad["whiteout"].held
    slant = (.55 if flank else -.76)
    band = b+slant*a+.34*d+.25*lane
    phase = band*(1.32 if scene in (0,3) else .85)+wind
    wave = abs(phase-np.rint(phase))
    flake = grain>(.83-.145*go-.32*gust)
    depth = np.where(front[i],1.,.29)
    white = (wave<.14+.03*go+.14*gust)*flake*(.46+.25*go+.23*gust)
    sweep = a*v["sign"]+.52*b-.28*d
    drift = abs(sweep+1.56-3.3*gale)
    if gale<1.2:
        tint(rgb,i,c["polar"],(drift<.30)*go*depth*min(1.,1.2-gale))
        white += (drift<.14)*(grain>.45)*go*.5
    tint(rgb,i,c["snow"],white*depth*(1-.75*show))
    i = v["roof"]
    hat = max(0.,1-abs(f.audio.beat-.52)*5)*min(1.,4*e.air)
    ice = abs(x[i]-.5*np.sin(t*.39)-.16*z[i])
    tint(rgb,i,c["ice"],(ice<.19+.22*hat)*(.26+.5*hat))
    # The cold front parts, uncovering a hut. First a single hearth,
    # then its reflection; later a high beacon answers from across the pass.
    act = v["depot"]
    if s.since<2:
        sweep = x if act%2 else -x
        edge = sweep+1.22-s.since*1.52
        rgb *= np.where(edge>0,.25,1.)[:,None]
        rgb[abs(edge)<.22] += c["ice"]*.78
    heat = max(show,v["heat"],v["lamp"])
    if heat>.025:
        home = 0 if act%2 else 2
        windows = [home]
        if act>=4:
            windows.append(home^3)
        elif act>=2:
            windows.append(home^1)
        for j,key in enumerate(windows):
            i,r,frame,cross = v["huts"][key]
            signal = call if not j else .84*e.crack
            beam = heat*(1-.25*j)*f.knob["beacon"]
            # Broken shafts of lamplight. The warm pool expands as the
            # bass returns, but the black sash always separates the panes.
            reach = .42+.37*low+.37*show+.25*signal
            rays = (r<reach) & ~frame & (r>.29)
            rgb[i[frame]] *= 1-.96*heat
            tint(rgb,i,c["hearth"],rays*beam*(.46+.35*low+.14*show))
            tint(rgb,i,c["lamp"],cross*beam*(.76+.38*signal))
            tint(rgb,i,c["lamp"],(abs(r-reach)<.10)*beam)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # Follow the traveller even when the chart disappears.
    i = v["ground"]
    gap = abs(v["u"][i]-step)
    halo = gap<.115+.13*call
    rgb[i[halo]] *= .09
    tint(rgb,i,c["hearth"],halo*.84*s.hero_light)
    tint(rgb,i,c["lamp"],(gap<.052+.064*call)*(.86+.58*call)*s.hero_light)
    rgb *= min(1.,.20+3.6*f.energy)
