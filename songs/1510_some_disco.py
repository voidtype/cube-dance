"""A torch and a handful of sweet wrappers make a bedroom disco. A raspberry
filter unfurls over the torch. Bass rolls a second sheet across it, the snare
crumples a corner and the melody catches on a silver fold. On the drop the
hand flicks open into three broad fans. The next time they fold back over
each other like a concertina, turning a different colour at each crossing."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Some Disco", "artist": "Lsb", "bpm": 174.0, "seconds": 397}
SWATCHES = {"berry": "#ff0069", "cordial": "#9deb04", "sugar": "#ff870e",
            "rose": "#ff604a", "lemon": "#ffe62e", "foil": "#fff2dc"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # Light rays leave the torch on the front sill and intercept the
    # posts, roof and return rails. The back wall takes a skewed print.
    screen = np.flatnonzero(((y>-.86) & ((z>-.46) | (abs(x)>.8))) | ((abs(x)>.81) & (z>.62)))
    a,b,d = x[screen],y[screen],z[screen]
    angle = np.arctan2(a,1.06+b+.18*(1.-d))
    ribbon = np.where(abs(b)<abs(a),np.sign(a)*(2-b),a)
    creases = (9.7*ribbon + 4.*d + .92*g.lane[screen]).astype(np.float32)
    floor = np.flatnonzero((y<-.80)&(z>.78))
    rim = np.flatnonzero((y>.8)&(z>-.6))
    return dict(hero=Hero("lead",340,775),score=Score(),screen=screen,angle=angle,
                marks=creases,depth=d,side=a,run=ribbon, floor=floor,base=x[floor],
                rim=rim,cap=np.where(abs(x[rim])<abs(z[rim]),x[rim],np.sign(x[rim])*(2.-z[rim])),
                glint=0.,pitch=.5,choose=0,beat=0.,wind=0.,turn=1,kick=9.,clap=9.,
                start=0,show=0,low=0.,tilt=0.,fan=99.,ready=False)


def add(rgb,i,col,a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += col*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",340,775),glint=0.,pitch=.5,choose=0,beat=0.,wind=0.,
                 turn=1,kick=9.,clap=9.,start=0,show=0,low=0.,tilt=0.,fan=99.,ready=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    v["beat"] += db
    v["fan"] += db
    # A long unmarked instrumental break also earns a small flourish
    # when the drums come back. Save the full fan for the two choruses.
    if s.calm>12:
        v["ready"] = True
    if s.drop:
        v.update(start=e.beats,show=s.drops,fan=0.,ready=False)
        if f.track and f.track.phrase:
            v["show"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    elif v["ready"] and s.drive>.72 and e.kick and s.togo>16:
        v.update(fan=0.,ready=False,start=e.beats)
    n = e.beats-v["start"]
    toss = v["fan"]
    spread = min(1.,max(0.,(13.-toss)/5.))
    full = min(1.,max(0.,(12.-s.since)/4.))
    go = max(s.drive,.76*spread,full)
    second = v["show"]>=2
    act, flip, pair = (n//32+int(second))%4, 1-2*(n//8%2), n//16%2
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.21))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["clap"] = 0. if e.snap else v["clap"]+db
    if e.snap:
        v["turn"] *= -1
    k,slap = v["kick"],v["clap"]
    v["wind"] += db*(.22+.21*go+.22*low)
    t,w = v["beat"],v["wind"]
    v["glint"] *= np.exp(-db/.63)
    if h.note:
        v.update(glint=1.,pitch=h.pitch,choose=1-v["choose"])
    v["tilt"] += (flip*(.19+.5*low)-v["tilt"])*(1-np.exp(-db/.74))
    glow = max(v["glint"],h.level if h.on else 0.)
    trims = (c["berry"],c["cordial"],c["sugar"])
    order = (n//16+v["show"])%3

    # A short torch rolls under the filters. On a kick the two brass
    # shoulders spring apart and the hot filament is suddenly exposed.
    i,x = v["floor"],v["base"]
    centre = .56*np.sin(w*.43)+.16*v["tilt"]
    r = abs(x-centre)
    lens = .105+.12*e.thump+.07*low
    ring = lens+.10+.48*min(1.,k*1.3)
    add(rgb,i,c["sugar"],(r<lens+.075)*(.47+.30*go))
    add(rgb,i,c["foil"],(r<lens)*(.67+.32*e.thump))
    add(rgb,i,trims[order],(abs(r-ring)<.13+.11*go)*max(0.,1.15-k)*(.48+.49*go))
    add(rgb,i,c["lemon"],(abs(r-ring)<.045)*go*max(0.,1-k))

    # Each snare crushes a wrapper along one top rail. It straightens
    # as the short, closely spaced folds run out towards its ends.
    i,u = v["rim"],v["cap"]
    wrinkle = u*v["turn"]-.89+.16*np.sin(w)
    reach = .18+min(1.45,slap*1.8)
    pinched = np.cos((12.+14.*e.crack)*wrinkle-2.*slap)
    fold = (abs(wrinkle)<reach)*max(0.,1.-slap)*go
    add(rgb,i,trims[(1+order)%3],fold*(pinched>-.45))
    add(rgb,i,c["foil"],fold*(pinched>.63)*.76)

    # Three superimposed filters. Rotate the rays around the moving lamp.
    # Variation across strips bends a straight edge into a crease.
    i = v["screen"]
    z,angle = v["depth"],v["angle"]
    crinkle = np.sin(v["marks"]+w*1.6+.64*np.sin(t+v["run"]))
    rays = angle-.24*centre+.07*crinkle+.13*(1-z)*np.sin(.5*w)
    tilt = v["tilt"]
    a = 1.02*np.sin(.67*w)+.23*tilt
    b = -.82*np.cos(.51*w)+.49*tilt
    if act==1:
        b = -a+.33*np.sin(w)+.46*tilt
    elif act==2:
        a = -.96+.62*np.sin(w*.9)
        b = .88+.58*np.cos(w*.73)
    elif act==3:
        a = 1.13*np.cos(.8*w)
        b = a-.52-.49*low
    if spread:
        # A wrist flick from the centre to the two outer edges, followed
        # by a slower rocking motion. On the return, reverse through zero.
        flick = 1.-(1.-min(1.,toss/1.25))**3
        fan = .33+.69*flick+.21*np.sin(1.45*toss)
        if second:
            fan *= np.cos(.91*toss+.93)
        swing = .32*np.sin(toss*1.23)
        a += (swing-fan-a)*spread
        b += (swing+fan-b)*spread
    mid = (.28*np.sin(toss*1.23)-.82*second*np.cos(toss*.68)) if spread else tilt+.54*np.sin(.9*w)
    width = .182+.078*go+.06*low+.05*full
    da = abs(rays-a)
    dband = abs(rays-b-.17*(1.-z)*flip)
    dc = abs(rays-mid+.09*crinkle)
    alpha = np.clip((width-da)*20,0,1)
    beta = np.clip((width*.91+.11*low-dband)*20,0,1)
    third = np.clip((.29-dc)*20,0,1)*max(spread,.65*pair*go)
    beta *= max(.17,min(1.,s.opened/16.),go)
    reflection = .42*go*((v["side"]*flip>0) | (full>.5))
    tint = np.where(z>.68,1.,np.where(z>-.34,.45+.25*go,reflection))
    tint *= (.58+.34*go+.21*full)*(.78+.22*crinkle)
    # Deep creases interrupt the paper without dimming its top edge.
    # The shadows change sides with the wrist, even during the fan.
    crease = np.cos(7.2*v["run"]+.6*z+w*flip)
    tint *= np.where(crease<-.96,.08,1.)
    # Different dyes at the crossings. Use a bounded mixture so the
    # layered sheets keep their colour even in the tightest folds.
    ab = np.minimum(alpha,beta)
    bc = np.minimum(np.maximum(alpha,beta),third)
    add(rgb,i,trims[order],(alpha-ab)*(1.-third)*tint)
    add(rgb,i,trims[(order+1)%3],(beta-ab)*(1.-third)*tint)
    add(rgb,i,trims[(order+2)%3],(third-bc)*tint)
    add(rgb,i,c["rose"],ab*tint*(1.-third))
    add(rgb,i,c["lemon"],bc*tint)
    phase = f.audio.beat if f.audio.beat_confidence>.4 else k%1.
    hat = max(0.,1.-abs(.51-phase)*4.5)*min(1.,e.air*3.6)
    add(rgb,i,c["foil"],(crinkle>.79)*np.maximum(alpha,beta)*hat*tint*.65)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # The melody catches the taut leading edge. Its pitch decides how
    # far along the sheet the hot spot sits, held until that note ends.
    at = (a if v["choose"] else b)+.33*(v["pitch"]-.5)
    glint = abs(rays-at)
    add(rgb,i,c["foil"],np.clip((.122-glint)*20,0,1)*glow*(z>.72)*s.hero_light)
    # Keep the bare bulb legible underneath the coloured projection.
    i = v["floor"]
    core = i[r<lens*.56]
    rgb[core] = c["foil"]*(.73+.27*e.thump)*s.light*min(1.,max(0.,s.togo/4))
    rgb *= min(1.,.22+3.7*f.energy)
