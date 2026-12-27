"""A little buttercup hat among the boots, too low to see the parade.
His father's hands lift him, one step for each sung line. At the chorus
he clears the last blue coat and the flags come pouring past his face.
Next time they wrap down the pillars. In the finale two ranks of flags
part at his wave and he has the highest seat in the world."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Don't You Worry Child - Radio Edit", "artist": "Swedish House Mafia/John Martin",
        "bpm": 129.0, "seconds": 212}
SWATCHES = {"coat": "#365179", "lapel": "#7197ab", "hat": "#ffdb00",
            "hand": "#ff7026", "silk": "#ff0920", "stripe": "#fff4e8"}
KNOBS = {"stride": Knob(1., .3, 2.), "flutter": Knob(1., 0., 2.)}
PADS = {"lift": Pad("hold", "hat"), "wave": Pad("fire", "silk")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    scale = np.maximum(.1,np.maximum(abs(x),abs(y)))
    u,v = x/scale,y/scale
    # Positions along the two pavements, from the centre of the roof
    # over either shoulder, down the posts and under the crowd.
    roof = abs(v)>=abs(u)
    path = np.where(roof,np.where(v>0,u,np.sign(u)*(4-abs(u))),np.sign(u)*(2-v))
    along = (abs(z)<1.) & (abs(x)>1.) & cube.rails
    front = np.flatnonzero(~along & (z>0))
    street = np.flatnonzero((cube.posts | cube.rails) & ~along & (path*path>1.01) & (z>0))
    crowd = abs(path[street])
    row = (np.floor((crowd-1)*2.75)+8*(x[street]>0)+16*(z[street]<0)).astype(int)
    return dict(score=Score(), hero=Hero("voice",300,1060), front=front, path=path[front],
                outer=z[front]>1.16, diag=cube.diagonals[front],
                street=street, crowd=crowd, row=row, height=cube.rng.uniform(.07,.26,36)[row],
                position=path[street], seam=z[street]>1.18,
                side=np.flatnonzero(along), distance=z[along], top=y[along]>0, right=x[along]>0,
                time=0., lift=0., aim=0., kick=9., clap=9., call=9., pitch=.4, hold=9.,
                origin=0, act=0, march=0., swell=0., wind=9., step=0., direction=-1)


def draw(rgb,i,tone,light):
    j = np.flatnonzero(light>.004)
    if j.size:
        rgb[i[j]] += tone*light[j,None].astype(np.float32)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",300,1060), time=0., lift=0., aim=0., kick=9., clap=9.,
                 call=9., pitch=.4, hold=9., origin=0, act=0, march=0., swell=0.,
                 wind=9., step=0., direction=-1)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["time"] += b
    a["hold"] += b
    a["call"] += b
    if s.drop:
        a.update(origin=e.beats, act=s.drops, wind=0., march=0., step=0., aim=1., lift=1.)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            a["act"] = sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                           for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.1) or s.drops
    act = a["act"]
    if s.togo<32 and a["lift"]<.2 and f.track and f.track.phrase:
        ph = f.track.phrases
        previous = sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                       for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0))
        a["direction"] = -1 if previous in (0,3) else 1
    n = e.beats-a["origin"]
    first = np.clip((12-s.since)/3,0,1)
    go = max(s.drive,first)
    half = n//8%2
    scene = (s.scene+act)%3
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["clap"] = 0. if e.snap else a["clap"]+b
    a["wind"] = 0. if f.pad["wave"].pressed else a["wind"]+b
    wave = max(0.,1-a["wind"]/4)
    hit = np.exp(-a["kick"]/.34)
    clap = np.exp(-a["clap"]/.35)
    bass = e.rumble
    # Stay above the crowd for the chorus. Settle back to street level
    # in the verse, then climb in short steps as the voice returns.
    high = act and (s.since<16 or (s.storm>.62 and s.togo>30))
    if not high and s.togo>36 and s.since>16:
        a["aim"] = max(0.,a["aim"]-b*.095)
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.19 and a["call"]>.38):
        a.update(call=0.,pitch=h.pitch)
        if s.togo<34 and a["hold"]>3 and not high:
            a["aim"] = min(.79,a["aim"]+.108)
            a["hold"] = 0.
    if s.togo<32 and not high:
        a["aim"] = max(min(.79,a["aim"]),int(max(0.,32-s.togo)/4)*.087)
    target = 1. if high or f.pad["lift"].held else a["aim"]
    a["lift"] += (target-a["lift"])*(1-np.exp(-b/.68))
    lift = a["lift"]
    call = np.exp(-a["call"]/.53)
    seen = max(first,float(bool(high)),wave)
    a["swell"] += (seen-a["swell"])*(1-np.exp(-b/1.6))
    show = max(first,a["swell"],wave)
    if e.kick or e.beat and a["kick"]>.6:
        a["step"] += .19*f.knob["stride"]
    a["march"] += (a["step"]-a["march"])*(1-np.exp(-b/.21))
    walk = a["march"]+.08*a["time"]*f.knob["stride"]
    live = min(1.,.28+3.7*f.energy)
    build = np.clip(s.togo/9,0,1)
    world = live*s.light*(.21+.79*build)*(1+.25*first)
    hero = live*max(s.hero_light,.21)*(.6+.4*build)
    # His hat is the only gold in the crowd. The closer he is to the
    # roof, the more of the parade becomes visible.
    sign = a["direction"]
    place = sign*(3.49-3.22*lift-.1*hit-.14*(a["pitch"]-.5)-.06*np.sin(walk*3))
    # Rows of different sized coats sway apart in the low end. The
    # boots stamp in pairs and trade feet with the other rank.
    i,u = a["street"],a["crowd"]
    row = a["row"]
    pair = (row+n)%2==0
    foot = u>3.
    sway = (.06+.10*bass)*np.sin(.91*a["time"]+row*.76)
    d = (u-1)*2.75-row%8-.5+sway
    coat = abs(d)<.21+a["height"]*.42+.082*bass
    shoulder = (d<-.11)&(d>-.23)&a["seam"]
    rank = np.where(pair,.68+.48*hit,.65)
    room = abs((a["position"]-place+4)%8-4)>.48
    jacket = (~foot)&coat&room
    draw(rgb,i,c["coat"],jacket*rank*world*(.73+.44*bass)*(1-.56*show))
    draw(rgb,i,c["lapel"],jacket*shoulder*world*(.46+.35*clap))
    boots = foot & room & (abs(d)<.20+.13*hit)
    draw(rgb,i,c["lapel"],boots*rank*world*(.38+.39*go))
    draw(rgb,i,c["hand"],boots*pair*hit*go*world)
    # A march approaching down the long edges. The clap opens a pair
    # of white cuffs at the front, then they fall back down the street.
    i = a["side"]
    d = a["distance"]
    rank = (a["right"]==bool(half))^a["top"]
    pulse = abs(d-.86+2.35*a["clap"])<.24
    draw(rgb,i,c["stripe"],pulse*world*go*(.48+.33*rank))
    passing = ((d*1.8-walk+.5*rank)%1)<.33
    draw(rgb,i,c["silk"],passing*a["top"]*show*world*(.6+.4*go))
    draw(rgb,i,c["coat"],passing*~a["top"]*world*(.32+.42*bass))
    # First one glimpse through the crowd, then flags at full stretch.
    i,u = a["front"],a["path"]
    gap = abs((u-place+4)%8-4)
    far = abs(u)
    scope = .36+.45*lift+show*(.65+.61*(act>=2)+.55*(act>=4)+.47*wave)
    flags = (far<scope)&(gap>.5)
    direction = 1 if n//16%2 else -1
    cloth = abs(u) if act>=4 or (act>=2 and scene==1) else direction*u
    crease = np.sin(cloth*5.2-a["time"]*2.7+.8*a["outer"])
    fabric = (cloth*(1.6+.42*half)-walk+.085*f.knob["flutter"]*crease)%1
    red = fabric<.38+.07*bass
    white = (fabric>.49)&(fabric<.64)
    strength = world*(.18+.76*show+.18*clap)
    draw(rgb,i,c["silk"],flags*red*strength*(.9+.23*crease))
    draw(rgb,i,c["stripe"],flags*white*strength*(.58+.18*go))
    # The snare makes a ripple in both ranks. Hats pick out the fittings.
    ripple = abs(far-.27-2.5*a["clap"])<.19
    draw(rgb,i,c["silk"],ripple*(gap>.49)*go*world*(.46+.46*show))
    hat = max(0.,1-5*abs(f.audio.beat-.5))*e.air
    draw(rgb,i,c["stripe"],a["diag"]*(far<2)*world*hat*.71)
    # Two hands cup the hat. Each syllable tips it, leaving a short
    # cream brim. The boy waves out across the flags on a long note.
    palm = (gap>.288)&(gap<.366+.062*lift+.043*h.level)
    draw(rgb,i,c["hand"],palm*hero*(.37+.35*lift+.14*call))
    draw(rgb,i,c["hat"],(gap<.17+.05*call)*hero*(.78+.24*h.level))
    brim = (gap<.037+.023*call)&a["outer"]
    draw(rgb,i,c["stripe"],brim*hero*(.14+.58*call))
    salute = abs(gap-.35-.62*a["call"])<.11
    draw(rgb,i,c["hat"],salute*show*hero*max(0.,1-a["call"]*.85))
