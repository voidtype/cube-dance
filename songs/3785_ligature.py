"""Two signatures become one ampersand. Blue ink curls down the front, orange curls
over the roof. Each new pitch punches a split ivory nib into the joining bar.
Kick presses the pen, bass lengthens its stroke, clap flicks ink off the bar.
The build draws the nibs together. The first drop ties both strokes into a double
loop. The second opens the book, writing on facing pages with a shared flourish."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ampersand", "artist": "Stephen Walking, Soulero", "bpm": 128.0, "seconds": 296}
SWATCHES = {"blue": "#1745ff", "orange": "#ff5405", "ivory": "#ffecbf", "sky": "#39bbff"}
KNOBS = {"ink": Knob(1, .5, 1.4), "slant": Knob(0, -.24, .24)}
PADS = {"sign": Pad("fire", "ivory"), "unfold": Pad("toggle", "orange")}


def setup(cube):
    # Arc lengths in edges. Keep only one copy of each corner in a stroke.
    def path(points):
        a = np.full(cube.n, -1, np.float32)
        for j, (u, v) in enumerate(zip(points, points[1:])):
            idx, d = cube.route(u, v)
            a[idx] = j+d
        i = np.flatnonzero(a >= 0)
        x, y, z = cube.xyz[i].T
        return i, a[i], (np.abs(x)+np.abs(y)+np.abs(z)-np.minimum(np.minimum(abs(x),abs(y)),abs(z)) > 2.42)
    return dict(score=Score(), hero=Hero("lead", 305, 865),
                pages=[(path(a), path(b), path(bar)) for a,b,bar in (
                    ((3,1,5,7,3), (7,6,2,3,7), (3,7)),
                    ((3,1,0,2,3), (7,5,4,6,7), (3,7)),
                    ((1,3,7,5,1), (5,4,0,1,5), (1,5)))],
                kickline=path((0,1,5,4)), snapline=path((2,3,7,6)),
                anchor=0, pen=0., thrust=0., pitch=.5, hit=9., kick=9., slap=9.,
                bass=0., count=0, edition=0, flick=1)


def paint(rgb, i, col, power):
    j = np.flatnonzero(power > .01)
    rgb[i[j]] += col * power[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,865), anchor=0, pen=0., thrust=0., pitch=.5,
                 hit=9., kick=9., slap=9., bass=0., count=0, edition=0, flick=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(anchor=e.beats, pen=0., thrust=0., edition=s.drops)
        if f.track and f.track.phrase:
            v["edition"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                     for j,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed))
    n = e.beats-v["anchor"]
    second = v["edition"] > 1
    opening = max(0.,min(1.,(10-s.since)/2))
    go = max(s.drive,opening)
    joined = s.storm > .62 and bool(s.drops)
    v["kick"] = 0 if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0 if e.snap else v["slap"]+dt
    if e.snap:
        v["flick"] *= -1
    v["hit"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["hit"]>.23) or f.pad["sign"].pressed or s.drop:
        v.update(hit=0., pitch=h.pitch, count=v["count"]+1, thrust=v["thrust"]+.32)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.16))
    bass = v["bass"]
    push = v["thrust"]*(1-np.exp(-dt/.13))
    v["thrust"] -= push
    v["pen"] += dt*(.12+.31*go+.26*joined+.22*e.thump)+push
    build = max(0.,1-s.togo/16)
    page = (1 if second else 0) if opening else (s.scene+int(second))%3
    if f.pad["unfold"].active:
        page = 1
    left, right, bar = v["pages"][page]
    # A thinner return stroke on the inside of each truss. Each new line
    # starts on a different stave, then both pens agree in the build.
    for k,(i,u,outer) in enumerate((left,right)):
        sign = -1 if k and (n//8)%2 else 1
        head = (v["pen"]*(1 if joined or not k else .71)+k*(n//16%2))%4
        head += ((3.96-head+2)%4-2)*build
        period = 2 if joined and (opening or n//16%2==0) else 4
        lag = (sign*(head-u) + f.knob["slant"]*outer)%period
        length = (.58+.40*go+.23*bass+.18*e.thump)*f.knob["ink"]
        if period==2:
            length *= .67
        power = (.43+.32*go+.15*e.thump+.25*opening)*(1 if not k or s.opened>8 or s.drops else .44)
        stroke = np.clip((length-lag)*12,0,1)*(.92-.52*lag/length).clip(0,1)
        stroke *= np.where(outer | (lag < .54*length),1.,.26)
        paint(rgb,i,c["orange" if k else "blue"],stroke*power*1.3)
        paint(rgb,i,c["ivory" if k else "sky"],(lag<.105+.08*e.thump)*power)
    # The pool underneath the nib splits and rolls around both lower corners.
    i,u,_ = v["kickline"]
    d = abs(u-1.5)
    ripple = abs(d-min(1.65,v["kick"]*1.94))
    paint(rgb,i,c["sky"],(ripple<.15+.07*bass)*max(0.,1-v["kick"])*go)
    paint(rgb,i,c["blue"],(d<.115+.39*bass)*(.22+.42*bass)*go)
    i,u,_ = v["snapline"]
    off = (u-1.5)*v["flick"]
    whip = abs(off+1.13-3.8*v["slap"])
    paint(rgb,i,c["orange"],(whip<.32)*go*max(0.,1.25-v["slap"]))
    paint(rgb,i,c["ivory"],(whip<.09)*go*max(0.,1-v["slap"]))
    paint(rgb,i,c["orange"],(abs(u*4-np.rint(u*4))<.11)*(abs(off)>.55)*e.air*go)
    rgb *= s.light*(1-.82*build**2)
    # Gold fork on the crossbar, with a dark slit cut through both inks.
    i,u,outer = bar
    x = .16+.68*v["pitch"]
    if v["count"]%2:
        x = 1-x
    x += (.5-x)*build
    gap = abs(u-x)
    hit = max(np.exp(-v["hit"]/.46),h.level*.84)
    edge = .098+.075*hit+.052*opening
    nib = (gap<edge)&(gap>.036)
    rgb[i] *= np.where(gap<edge+.045,.07,1.)[:,None]
    paint(rgb,i,c["ivory"],nib*(.36+.83*hit+.24*opening)*s.hero_light)
    paint(rgb,i,c["orange"],(gap<edge)*outer*(gap>.075)*.38*s.hero_light)
    rgb *= min(1.,.12+3.2*f.energy)
