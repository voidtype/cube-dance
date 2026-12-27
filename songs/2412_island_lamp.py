"""Yamore. Saharan dust blows from the left foot of the frame, crossing a
teal sea in two long breaths. An ivory lamp sings back from the far headland.
The dust falls just short until the drop dyes the lamp rose and its beam
retraces the plume. Next time it forks, then the two winds trade places."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Yamore", "artist": "MoBlack", "bpm": 120.0, "seconds": 247}
SWATCHES = {"ochre": "#f56312", "sand": "#ffb43b", "lamp": "#fff4d6",
            "rose": "#ff1456", "sea": "#008887"}
KNOBS = {"wind": Knob(1., .3, 1.8), "lantern": Knob(1., .55, 1.55)}
PADS = {"reply": Pad("fire", "rose"), "sandstorm": Pad("hold", "sand")}


def setup(cube):
    x,y,z = cube.xyz01.astype(np.float32).T
    # Two ways across the near face, and a longer one round each headland.
    # Both routes start at zero and finish at two at the lamp.
    near = z>.80
    rear = z<.2
    around = np.where(near, x+y, np.where(rear, .5+.5*(x+y),
                      np.where(x+y<1, (1-z)*.5, 1.5+.5*z))).astype(np.float32)
    lane = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    sea = np.flatnonzero((y<.16)&~near & (z>.1))
    channels = near | ((z>.14)&(y>.84)&(lane<.08))
    i = np.flatnonzero(channels)
    return dict(score=Score(), singer=Hero("voice", 276, 840), route=i, u=around[i],
                side=np.where(y>x, -1.,1.).astype(np.float32)[i], lane=lane[i],
                coast=np.where(near,1.,.44).astype(np.float32)[i], sea=sea,
                water=(x[sea]+1.23*z[sea]+.08*lane[sea]), salt=cube.rng.random(cube.n).astype(np.float32),
                lamp=np.flatnonzero(near & (x+y>1.19)), wick=(x+y)[near & (x+y>1.19)], diagonal=cube.diagonals,
                t=0., kick=9., clap=9., answer=99., breath=0., pitch=.4, root=0,
                turn=0, echo=1, bass=0., bloom=0., dye=0.)


def add(rgb, colour, amount):
    for j in range(3):
        rgb[:,j] += colour[j]*amount


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(singer=Hero("voice",276,840), kick=9., clap=9., answer=99., root=0,
                 turn=0, breath=0., bloom=0., bass=0., dye=0.)
    h = v["singer"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(root=e.beats, turn=s.drops, dye=1., t=0.)
        if f.track and f.track.phrase:
            v["turn"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                     for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12))
    if s.drop or f.pad["reply"].pressed:
        v["answer"] = 0.
    else:
        v["answer"] += b
    if h.note:
        v["bloom"],v["pitch"] = 1.,h.pitch
    v["bloom"] *= np.exp(-b/.58)
    v["breath"] += (h.level-v["breath"])*(1-np.exp(-b/.56))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["echo"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    n = e.beats-v["root"]
    act = (s.scene+v["turn"])%3
    wind = 1 if n//8%2 else -1
    a = v["answer"]
    opening = min(1.,max(0.,(9-a)))
    go = max(s.drive,opening,float(f.pad["sandstorm"].held))
    v["dye"] += (max(opening,go*s.storm)-v["dye"])*(1-np.exp(-b/2.1))
    dye = v["dye"]
    bass, voice = v["bass"], max(v["bloom"],h.level)
    v["t"] += b*f.knob["wind"]*(.25+.37*go+.44*bass+.16*h.level)*(not f.freeze)
    t = v["t"]
    u, side, lane = v["u"],v["side"],v["lane"]
    i = v["route"]
    wind_rgb = np.zeros((len(i),3),np.float32)
    fork = v["turn"]==2 or n//16%2==1
    back = v["turn"]>=3 and (a<8 or act==0)
    # The plume has a ragged rim. Its lower strands trail its leading
    # edge, and the undercurrent peels away as the singer breathes in.
    far = 2-u if back else u
    ripple = .085*np.sin(9*far-2.7*t+2*lane)+.038*np.sin(23*far-4*t+lane)
    shear = .11*lane + ripple + .065*v["salt"][i]
    long = .92+.42*go+.34*v["breath"]+.18*bass+.16*np.sin(.87*t)
    reach = min(1.79,long)+.38*dye
    if f.pad["sandstorm"].held:
        reach = 2.35
    leader = side==wind
    length = reach*np.where(leader,1.,.84 if fork else .56).astype(np.float32)
    edge = length-far+shear
    dust = np.clip(edge*6,0,1)
    # Ochre banks with black slots between them. A kick lofts a fresh
    # bank out of the corner, the bass fattens the folds of the old one.
    phase = (far-.38*t+shear*.53)*(1.42 if act==1 else 1.07)
    cloth = .5+.5*np.cos(6.283*phase)
    bank = np.clip((cloth-.65+.17*bass)*3,0,1)*dust
    power = v["coast"]*(.52+.32*go+.19*opening)
    add(wind_rgb,c["ochre"],bank*power*(.63+.37*cloth))
    add(wind_rgb,c["sand"],np.clip(1-abs(edge-.10)*10,0,1)*power*(.45+.55*v["salt"][i]))
    k = v["kick"]
    if k<1.35:
        wave = far-1.41*k-.12+shear*.4
        gust = np.clip(1.3-abs(wave)*7,0,1)*(edge>0)*min(1.,1.35-k)
        add(wind_rgb,c["sand"],gust*go*v["coast"])
    # Offshore chop under the mouth of the plume, broken by the hats.
    j = v["sea"]
    surf = .5+.5*np.sin(13*v["water"]+t*2.15)
    rgb[j] += (np.clip((surf-.61)*4,0,1)*(.26+.38*bass+.23*e.air))[:,None]*c["sea"]
    # On the first crossing a single answer runs all the way home.
    # The second opens both paths. The last keeps blowing from the lamp.
    if a<9:
        out = min(2.,a*.61)
        home = 2-u+.05*lane
        route = (side<0) | fork | back
        beam = np.clip((out-home+.18)*10,0,1)*route
        body = np.clip(1.1-(out-home)*1.65,.0,1.)
        if a>3.3:
            body = np.clip(.19+.88*np.cos(7*home+3*t),0,1)
        add(wind_rgb,c["rose"],beam*body*v["coast"]*opening)
        add(wind_rgb,c["lamp"],np.clip(1-abs(out-home)*8,0,1)*route*v["coast"]*opening)
    # Snare tears a ribbon from the lit end, alternating above and below.
    if v["clap"]<1.25:
        tear = abs(2-u-1.62*v["clap"]+.09*lane)
        add(wind_rgb,c["rose"] if dye>.38 else c["sea"],
            np.clip(1.5-7*tear,0,1)*(side==v["echo"])*v["coast"]*(.48+.55*go))
    rgb[i] += wind_rgb
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/8)))*(1-.19*voice)
    # A fixed wick and separate rings of light. The height of each
    # syllable sets how far its ring jumps from the lamp.
    j = v["lamp"]
    d = (2-v["wick"])/f.knob["lantern"]
    size = .16+.16*voice+.09*v["pitch"]
    glow = np.clip((size-d)*11,0,1)
    ray = np.clip(1-abs(d-size-.19*v["bloom"])*13,0,1)
    tone = c["lamp"]*(1-dye)+c["rose"]*dye
    rgb[j] *= (1-.95*glow)[:,None]
    rgb[j] += (glow*(.67+.48*voice))[:,None]*tone*s.hero_light
    rgb[j] += (ray*voice+v["diagonal"][j]*.52*voice)[:,None]*c["lamp"]*s.hero_light
    rgb *= min(1.,.24+f.energy*3)
