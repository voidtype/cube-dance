"""Two forecasts for Chaos Theory. Two sides of a butterfly trace the same
weather in violet and lime. A tiny nudge at the drop splits the forecasts.
The wings open, leaving a rib for every pass. Kicks drive a cold front up
from the floor, snares peel a second skin off the roof and each lead note
pins an eye in both wings. When the bass goes the two models agree again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Chaos Theory - Original Album Mix", "artist": "ShockOne", "bpm": 175.0, "seconds": 322}
SWATCHES = {"west": "#8825ff", "east": "#abff00", "eye": "#d3fff5", "ice": "#00e8fc"}
KNOBS = {"weather": Knob(1,.35,1.7), "wings": Knob(1,.5,1.45)}
PADS = {"nudge": Pad("fire","east"), "agree": Pad("hold","west")}
SEED = (-8.,-9.,26.)


def integrate(point, duration):
    # Midpoint steps keep both forecasts stable through changes in frame rate.
    x,y,z = point
    steps = 1+int(duration/.012)
    dt = duration/steps
    for j in range(steps):
        a = x+dt*5*(y-x)
        b = y+.5*dt*(x*(28-z)-y)
        c = z+.5*dt*(x*y-8*z/3)
        x,y,z = x+dt*10*(b-a), y+dt*(a*(28-c)-b), z+dt*(a*b-8*c/3)
    return x,y,z


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Two arcs from top centre round the posts to bottom centre.
    u = np.abs(np.arctan2(x,y))*4/np.pi
    wings = []
    for sign in (-1,1):
        i = np.flatnonzero((abs(z)>.75)&((x>=0)==(sign>0)))
        wings.append((i,u[i].astype(np.float32),z[i]>0,
                      cube.diagonals[i],(abs(z[i])>.92)&~cube.diagonals[i]))
    j = np.flatnonzero(abs(z)<=.75)
    return dict(score=Score(),hero=Hero("lead",405,1320), wings=wings,
                j=j, z=z[j], high=y[j]>0, t=0., clouds=[SEED,SEED],
                spread=False, gust=99., kick=9., snap=9., eye=2., note=9.,
                low=0., origin=0, exchange=False, pitch=.5,
                history=np.zeros((2,192),np.float32),
                bins=np.arange(192,dtype=np.float32)/48)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",405,1320),t=0.,clouds=[SEED,SEED],
                 gust=99.,kick=9.,snap=9.,note=9.,low=0.,origin=0,spread=False,
                 exchange=False,eye=2.,pitch=.5)
        v["history"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["note"] += b
    v["gust"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k,l = v["kick"],v["snap"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.3):
        v.update(note=0.,eye=.42+3.16*h.pitch,pitch=h.pitch)
    if s.calm>6 or f.pad["agree"].held or (s.togo<8 and s.since>20):
        v["spread"] = False
    if s.drop or f.pad["nudge"].pressed or (e.drop and v["gust"]>32):
        v.update(gust=0.,origin=e.beats,spread=True,exchange=not v["exchange"])
        v["history"].fill(0)
        x,y,z = v["clouds"][0]
        v["clouds"][1] = (x+.067,y,z)
    n = e.beats-v["origin"]
    act = n//32%4
    if e.beat and n>0 and n%64==0 and s.drive>.65 and s.drops and s.togo>16:
        # Each new experiment starts one small step from the other forecast.
        x,y,z = v["clouds"][0]
        v["clouds"][1] = (x,y-.041,z)
        v["spread"] = True
    if not v["spread"] or f.pad["agree"].held:
        v["clouds"][1] = v["clouds"][0]
    burst = min(1.,max(0.,(12-v["gust"])/4))
    go = max(s.drive,burst)
    if not s.drops and v["t"]<24:
        go *= .38+.62*v["t"]/24
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    pace = b*(.094+.33*go+.12*low)*f.knob["weather"]
    note = np.exp(-v["note"]/.54)
    v["history"] *= np.exp(-b/(.5+.73*go))
    for j,(idx,u,front,lace,rim) in enumerate(v["wings"]):
        point = v["clouds"][j] = integrate(v["clouds"][j],pace)
        x,y,z = point
        col = c["east" if bool(j)^v["exchange"] else "west"]
        # See a different projection of the same attractor every eight bars.
        altitude = ((z-25)/17,x/14,y/18,(z-25+x)/20)[act]
        opening = (.73+.46*low)*f.knob["wings"]
        head = np.clip(2.+altitude*opening,.22,3.78)
        if v["gust"]<8 and j:
            head += (4.-2.*head)*min(1.,(8-v["gust"])/2)
        if n//16%2 and j and v["spread"]:
            head = 4-head
        history = v["history"][j]
        np.maximum(history,np.clip((.22-abs(v["bins"]-head))*12,0,1),out=history)
        flight = history[np.minimum(191,(u*48).astype(int))]
        # A comb in the wake cuts the long exposure into wing veins.
        veins = np.cos(u*(16 if n//8%2 else 11)+.12*x)>.18
        ink = flight*(.32+.36*go)*veins
        edge = abs(u-head)
        nucleus = np.clip((.20+.13*low-edge)*20,0,1)
        feather = np.clip((.12+.058*go-abs(u+head-4))*22,0,1)
        body = np.maximum(ink,nucleus*(.72+.24*go))
        body = np.maximum(body,feather*(.18+.64*go)*(.14+.86*rim))
        # At the split, break out from the middle of both posts at once.
        if burst:
            arc = abs(abs(u-2)-(.18+1.52*abs(np.sin(v["gust"]*np.pi/4))))
            body = np.maximum(body,np.clip((.34-arc)*14,0,1)*burst)
        # A crack peels the upper wing back. The kick runs a pressure
        # front up through the lower lobe. They collide on sustained rolls.
        cold = np.clip((.33-abs(3.84-u-2.8*k))*12,0,1)*max(0.,1-k/1.35)
        shed = np.clip((.28-abs(u-.17-2.65*l))*15,0,1)*max(0.,1-l/1.17)
        body = np.maximum(body, (cold+.8*shed)*(.25+.75*go))
        body = np.maximum(body,lace*(.22+.57*low)*go*(abs(u-head)<1.12))
        # A fast trill brings out just one bright rib with a black seam either side.
        if v["spread"] and (n//8+j)%2:
            body *= 1.-.94*((edge>.22)&(edge<.47))
        weight = np.where(front,1.,.045+rim*(.09+.13*go)*burst).astype(np.float32)
        wing = col*(body*weight)[:,None]
        wing += c["ice"]*((shed*rim+.47*cold*lace)*go*weight)[:,None]
        # Each pitch puts a pale pupil inside a dark ring. Both eyes
        # answer immediately, even when the two histories no longer agree.
        gap = abs(u-v["eye"])
        eye = max(note,.65*h.level if h.on else 0.)
        wing *= (1-.86*eye*(gap<.35))[:,None]
        pupil = np.clip((.14+.11*note-gap)*26,0,1)*eye
        wing += c["eye"]*(pupil*front)[:,None]
        wing += c["ice"]*((edge<.076)*front*(.28+.45*go))[:,None]
        rgb[idx] = wing
    # Wing tips fold into the side rails, first together, later out of phase.
    z = v["z"]
    phase = np.where(v["high"],l,k).astype(np.float32)
    reach = np.clip((.26-abs(z-.71+2.6*phase))*18,0,1)
    stripe = (abs(np.sin(z*7+v["t"]*1.5))>.87)*low
    rgb[v["j"]] = (c["ice"]*(reach*go*.65)[:,None]
                  +c["west"]*(stripe*(.15+.42*go))[:,None])
    rgb *= (.42+.58*min(1.,3*f.energy))*s.light*(.19+.81*np.clip(s.togo/8,0,1))*(.88+.32*burst)
