"""A parade in gunmetal with one scarlet dissenter. Every low lead note takes
another stride against the column. The drums stamp boots on the floor and
snap the upper ranks to attention. In the break only the front file remains.
The red coat plants its feet at the drop, splitting a whole regiment into
two cascades. Next time they mutiny from below, then the posts turn red too.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rebel", "artist": "findmyname", "bpm": 170.03, "seconds": 181}
SWATCHES = {"steel": "#8096b0", "blade": "#d5e9ff", "blue": "#41669c", "coat": "#ff0801", "seam": "#ff7350"}
KNOBS = {"stride": Knob(1., .35, 1.8), "shoulders": Knob(1., .55, 1.6)}
PADS = {"stand": Pad("fire", "coat"), "defect": Pad("hold", "seam")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Measure the front in edge lengths, clockwise from the top centre.
    a = np.maximum(abs(x), abs(y))
    u = np.where(abs(x) > abs(y), np.sign(x)*(2-y/a), np.where(y>0,x/a,4-x/a))
    u = (u + 4) % 8 - 4
    bridge = cube.rails & (abs(z)<abs(x))
    return dict(score=Score(), hero=Hero("lead",285,720), u=u, x=x, y=y, z=z,
                front=~bridge & (z>0), back=~bridge & (z<0), side=bridge,
                flank=np.sign(x), leg=np.sign(y), cross=cube.diagonals,
                clock=0., march=0., foot=0., kick=9., clap=9., turn=1,
                step=0., red=0., target=None, note=9., pitch=.5, halt=99., start=0, act=0)


def put(rgb, colour, light):
    i = np.flatnonzero(light>.005)
    rgb[i] += light[i,None]*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,720), kick=9., clap=9., note=9., halt=99.,
                 march=0., foot=0., step=0., red=0., target=None, start=0, act=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    if s.drop or f.pad["stand"].pressed:
        v.update(halt=0., start=e.beats, act=v["act"]+1)
        if s.drop and f.track and f.track.phrase:
            v["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1))
    else:
        v["halt"] += b
    n, age = e.beats-v["start"], v["halt"]
    volley = max(0., min(1., (10-age)/2))
    go = max(s.drive,volley)
    revolt = age<10 or (v["act"] and s.storm>.55 and s.calm<4)
    second = v["act"]%2 == 0
    flip = n//8%2
    low = min(1.,e.rumble)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["turn"] *= -1
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.29):
        v.update(note=0., pitch=h.pitch)
        v["step"] -= (.42+.52*h.pitch)*f.knob["stride"]
    v["step"] -= b*(.058+.12*go)
    v["red"] += (v["step"]-v["red"])*(1-np.exp(-b/.12))
    if e.beat:
        v["foot"] += (.34+.15*low)*f.knob["stride"]
    v["march"] += (v["foot"]-v["march"])*(1-np.exp(-b/.16))
    u,x,y,z = v["u"],v["x"],v["y"],v["z"]
    front, back, side = v["front"],v["back"],v["side"]
    k, sn = v["kick"],v["clap"]
    accent = max(h.level,np.exp(-v["note"]/.48))
    # Close up the spaces before the impact. The rebel turns sideways.
    close = min(1.,max(0.,1-s.togo/16))
    centre = v["red"]
    if close:
        if v["target"] is None:
            v["target"] = 8*np.floor(centre/8)
        centre += close*(v["target"]-centre)
    else:
        v["target"] = None
    if revolt:
        centre = 4. if second else (2. if v["act"]>=3 else 0.)
        if age>8:
            centre += (0,1,-1,2)[(n//8)%4]
    d = (u-centre+4)%8-4
    half = (.29+.16*accent+.23*volley)*f.knob["shoulders"]*(1-.58*close)
    # Cut the parade at the coat. Ranks that pass it lose step independently
    # on the two sides, then roll out along the four depth beams.
    if revolt:
        slip = np.sin(3*d + v["leg"]*age*1.55) * min(1.,age/3)
        dist = abs(d) if n//16%2==0 else 4-abs(d)
        q = dist*(1.13+.19*(s.scene%2)) - .72*age - .27*slip - .38*e.crack*v["flank"]
        q = np.where(side, 1-z+v["leg"]*.27-age*.73, q)
        width = .096+.044*low+.04*volley
    else:
        line = np.where(side,1-z, np.where(y>0,u,4-u))
        if n//16%2:
            line = np.where(abs(u)>1, u, line)
        q = line*(1.22+.53*close+.22*(s.scene%2)) - v["march"] - .075*v["clock"]
        q += v["leg"]*(.18*e.crack+.09*flip) + .25*back
        width = .079+.041*low+.012*go
    gap = abs(q-np.rint(q))
    rank = np.clip((width-gap)*40+.5,0,1)
    depth = front*(.48+.35*go) + back*(.31*volley)*(x*y>0) + side*(.52*go+.10)*((v["leg"]==v["turn"]) | bool(revolt))
    enlist = f.pad["defect"].held or (revolt and v["act"]>=3)
    defect = (v["flank"]==(1 if flip else -1)) & (y<.8) if enlist else False
    put(rgb,c["steel"],rank*depth*(1-.88*defect))
    put(rgb,c["coat"],rank*depth*defect)
    put(rgb,c["blade"],(gap<.046)*rank*depth*(.22+.48*e.air))
    # Boot soles slam down and skid out. The snare flings the other half
    # of the file over the lintel, clipping the corner lacing as it passes.
    shoe = abs(abs(u)-3.94+min(1.62,1.95*k))
    put(rgb,c["steel"],(shoe<.23+.14*low)*(front+.24*back*volley)*max(0.,1-k)*go)
    cut = abs(u*v["turn"]+1.15-min(2.6,3.4*sn))
    put(rgb,c["blade"],((cut<.46)*front + v["cross"]*(y>0)*(z>0)*.68)*max(0.,1-sn)*go*.86)
    # Bass presses the lower front ranks up against their neighbours.
    boot = abs(abs(u)-2.93+.74*low)
    put(rgb,c["blue"],(boot<.11+.255*low)*front*go*(.43+.44*low))
    if revolt:
        # The split travels away from a single fixed point. Each fresh
        # note throws a shorter pair of splinters out through the gap.
        shock = abs(abs(d)-.48-1.46*(age%4))
        put(rgb,c["coat"],(shock<.31)*(front+.29*back*volley)*(.66+.34*volley))
        chip = abs(abs(d)-half-.14-1.85*v["note"])
        put(rgb,c["seam"],(chip<.19)*front*max(0.,1-v["note"]*.6))
    rgb *= s.light*(1-.77*close)*(.94+.27*volley)
    # A clear black shoulder on both sides of the red coat.
    rgb[front & (abs(d)<half+.17)] = 0.
    put(rgb,c["coat"],front*(abs(d)<half)*(.83+.36*accent)*s.hero_light)
    put(rgb,c["seam"],front*(abs(d+.61*half)<.058)*(.38+.62*accent)*s.hero_light)
    rgb *= min(1.,.18+3*f.energy)
