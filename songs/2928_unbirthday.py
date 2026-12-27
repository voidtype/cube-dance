"""A birthday film running backwards. The singer fans two apricot flames while
fluted pillars of violet wax melt into puddles. A snare spits gold up and out.
On the drop the kick sucks the puddles back inside the candles, in great gulps,
until the flames lap along the roof. Next time the whole birthday hangs upside down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "4991881_Turn_Back_Time_Metrik_Remix", "artist": "", "bpm": 174.0, "seconds": 254}
SWATCHES = {"wax":"#7832ff", "melt":"#bb40ff", "flame":"#ff6904", "heart":"#fff3a6"}
KNOBS = {"wick":Knob(1.,.5,1.7), "puddle":Knob(1.,.4,1.45)}
PADS = {"unmelt":Pad("fire","melt"), "invert":Pad("toggle","flame")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    post = np.flatnonzero(cube.posts | cube.corners)
    rail = np.flatnonzero(cube.rails)
    side = (x>0).astype(int)+2*(z<0)
    # Keep the lacing at each end attached to its own candlestick.
    return dict(score=Score(), hero=Hero("voice",270,1240), post=post, rail=rail,
                who=side[post], up=cube.xyz01[post,1], flute=np.abs(x[post])+np.abs(z[post])>1.82,
                foot=y[rail], away=1-np.minimum(abs(x[rail]),abs(z[rail])),
                front=np.where(z[rail]>.68,1.,np.where(z[rail]<-.7,.03,.43)).astype('f'),
                hand=np.sign(x[rail]), heat=np.zeros(4), height=np.array([.68,.47,.32,.22]),
                time=0., kick=9., snap=9., flip=0, turn=0, singer=0, age=999., start=0,
                speed=0., high=0., low=0., nozzle=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,snap=9.,age=999.,turn=0,start=0,high=0.,low=0.,time=0.,
                 hero=Hero("voice",270,1240))
        v["heat"][:] = 0
        v["height"][:] = [.68,.47,.32,.22]
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    # This edit has no phrase grid. Listen for a sustained increase in weight
    # against the previous few bars, including when there is already a beat.
    wave = f.audio.wave
    power = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy*.2
    for key,period in (("high",.66),("low",10.)):
        v[key] += (power-v[key])*(1-np.exp(-b/period))
    lift = np.clip((v["high"]/max(.01,v["low"])-1.08)*2.9,0,1) if t>11 else 0.
    surge = t>12 and v["high"]>1.38*max(.012,v["low"]) and (e.beat or e.kick)
    v["age"] += b
    if (s.drop or surge or e.drop) and v["age"]>32:
        v.update(turn=v["turn"]+1,age=0.,start=e.beats)
    if f.pad["unmelt"].pressed:
        v.update(age=0.,start=e.beats)
    a = v["age"]
    reverse = bool(v["turn"] and v["turn"]%2==0) ^ f.pad["invert"].active
    n = e.beats-v["start"]
    act = (n//32)%3
    burst = min(1.,max(0.,(11-a)/3))
    go = max(s.drive,burst)
    v["kick"] = 0. if e.kick or a==0 else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["flip"] ^= 1
    k,r = v["kick"],v["snap"]
    v["heat"] *= np.exp(-b/.54)
    if h.note:
        v["singer"] ^= 1
        v["heat"][v["singer"]] = 1.
        v["heat"][3-v["singer"]] = .74
    v["heat"][v["singer"]] = max(v["heat"][v["singer"]],h.level*.84)
    v["nozzle"] += (h.pitch-v["nozzle"])*(1-np.exp(-b/.16))
    # Four different burn rates. After the reversal they take turns
    # rebuilding, then work as pairs and finally rock from side to side.
    j = np.arange(4)
    phase = np.array([0.,.36,.67,.16]) if act==0 else (j%2)*.5 if act==1 else (j//2)*.5
    v["speed"] += b*(.018+.053*go+.038*e.rumble)
    beat = v["speed"]+phase
    if n//8%2:
        beat += .18*(j%2)
    goal = .17+.58*(1-beat%1 if not v["turn"] or s.calm>5 else beat%1)
    if act==2:
        goal = .48+.25*np.cos(beat*6.283)
    if a<8:
        goal = np.clip(.14+.107*np.floor(a+1)-.07*(j//2),.2,.87)
    elif s.togo<8:
        goal *= .25+.75*s.togo/8
    v["height"] += (goal-v["height"])*(1-np.exp(-b/(.16 if a<8 else .55)))
    tall = v["height"]+.075*e.thump*go
    p,who = v["post"],v["who"]
    y = 1-v["up"] if reverse else v["up"]
    front = who<2
    gain = np.where(front,1.,.035+.05*go+.28*burst)
    d = y-tall[who]
    heat = v["heat"][who]
    groove = np.sin(32*d+1.9*v["flute"]+t*.7)
    solid = (d<-.024)*(v["flute"] | (groove>-.12) | (burst>.2))*(.63+.22*v["flute"]+.12*groove)*gain
    candle = c["wax"]*(solid*(.8+.24*go))[:,None]
    # A white lip of molten wax runs up from the foot with each kick.
    slug = (np.abs(y-tall[who]*min(1.,k*1.65))<.101)*(k<.69)*(d<0)
    candle += c["melt"]*(gain*(slug*go+.44*((d>-.073)&(d<-.02))))[:,None]
    i = v["rail"]
    foot = (v["foot"]>0)==reverse
    u,w = v["away"],v["front"]
    size = (.13+.34*e.rumble+.17*(1-tall[:2].mean()))*f.knob["puddle"]
    pool = (u<size)*foot
    plate = c["wax"]*(pool*w*(.46+.38*go))[:,None]
    plate += c["melt"]*((abs(u-size)<.074)*foot*w*(.6+.37*e.thump))[:,None]
    # Gold spatters fold back into the wicks when time changes direction.
    out = min(1.,r*1.45)
    if v["turn"] and n//16%2==0:
        out = 1-out
    arc = (abs(u-out)<.21)*(r<.8)*(1-r*.75)*np.where((v["hand"]>0)==v["flip"],1.,.52)
    crown = (np.cos(u*19-4*t)>.38)*(.37*go+.62*burst)
    plate += c["flame"]*((~foot)*w*(arc+crown))[:,None]
    plate += c["heart"]*((~foot)*w*(abs(u-out)<.065)*(r<.58)*go)[:,None]
    base = s.light*(.35+.65*np.clip(s.togo/8,0,1))*(.59+.45*burst+.44*lift)
    rgb[i] = plate*base
    candle *= base
    length = (.104+.115*heat+.082*e.crack+.035*v["nozzle"])*f.knob["wick"]
    tip = length*(1+.21*np.sin(t*8+who*4+v["flute"]*2))
    flame = np.clip((tip-d)*31,0,1)*(d>0)*gain
    candle += c["flame"]*(flame*s.hero_light)[:,None]
    candle += c["heart"]*(flame*(d<.46*tip)*(.49+.64*heat)*s.hero_light)[:,None]
    rgb[p] = candle
    rgb *= min(1.,.32+2.8*f.energy)*(.52+.48*min(1.,v["high"]*5)+.31*lift)
