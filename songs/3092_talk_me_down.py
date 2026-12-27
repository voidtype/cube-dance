"""A passenger flying on the voice in the headset. The apricot signal
on the left stays upright while the blue horizon banks and the runway
wanders under it. The kick pushes the threshold underfoot. Snare hits
correct the roll. At touchdown the perspective opens, the wheels bounce
twice and smoke climbs the windscreen. The next approach lands one wheel
first, the last one comes in straight through a pair of red beacons."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Talk Me Down", "artist":"Mistabishi", "bpm":174.0, "seconds":329}
SWATCHES = {"slate":"#1957c0", "sky":"#49bcff", "lamp":"#e1f6ff",
            "radio":"#ff8730", "tip":"#ff2411"}
KNOBS = {"bank":Knob(1.,0.,1.6), "airspeed":Knob(1.,.3,1.8)}
PADS = {"bounce":Pad("fire","lamp"), "mayday":Pad("hold","radio")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    floor = np.flatnonzero(cube.rails & (y<0))
    side = abs(x[floor])>abs(z[floor])
    posts = np.flatnonzero(cube.posts)
    roof = np.flatnonzero(cube.rails & (y>0) & (z>0))
    corner = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(), hero=Hero("voice",320,910), post=posts, y=y[posts],
                hand=np.sign(x[posts]), front=z[posts]>0, near=z[posts]>.91,
                floor=floor, x=x[floor], depth=z[floor], side=side, far=(z[floor]<0)&~side,
                wheels=(z[floor]>0)&~side, lane=abs(y[floor])>.9, road=1.05-.76*z[floor],
                roof=roof, span=x[roof], forward=z[roof]>.8, trim=corner,
                left=x[corner]<0, up=y[corner]>0, lace=cube.diagonals[corner],
                time=0., miles=0., roll=0., low=0., bump=99., kick=9., snap=9.,
                steer=1., landing=0, voice=0., note=0, pitch=.5, start=0, smoke=0.)


def paint(rgb,i,a,one,b,two,d,three):
    for k in range(3):
        rgb[i,k] = a*one[k]+b*two[k]+d*three[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",320,910),time=0.,miles=0.,roll=0.,low=0.,bump=99.,
                 kick=9.,snap=9.,steer=1.,landing=0,voice=0.,note=0,start=0,smoke=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,landing=s.drops,miles=0.)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            p = f.track.phrases
            v["landing"] = max(1,sum(a.kind=="chorus" and (not k or p[k-1].kind!="chorus")
                               for k,a in enumerate(p) if a.time<=f.track.elapsed+.35*s.span))
    v["time"] += b
    v["bump"] = 0. if s.drop or f.pad["bounce"].pressed else v["bump"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["steer"] *= -1
    if h.note:
        v.update(voice=1.,note=v["note"]+1,pitch=h.pitch)
    v["voice"] = max(h.level, v["voice"]*np.exp(-b/.75),float(f.pad["mayday"].held))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.20))
    t,low,age = v["time"],v["low"],v["bump"]
    n = e.beats-v["start"]
    act = (s.scene+max(0,v["landing"]-1))%4
    crosswind = v["landing"]==2
    flare = min(1.,max(0.,(12-age)/4))
    ground = max(flare, s.storm if v["landing"] else 0.)
    go = max(s.drive*.88,ground)
    intro = min(1.,.27+t/41) if not v["landing"] else 1.
    go *= intro
    align = min(1.,max(e.lift,ground))
    bank = (.39*np.sin(t*.22)+.18*np.sin(.67*t)+.25*v["steer"]*e.crack)
    bank *= (1-.87*align)*f.knob["bank"]
    v["roll"] += (bank-v["roll"])*(1-np.exp(-b/.45))
    roll = v["roll"]
    v["miles"] += b*f.knob["airspeed"]*(.08+.18*go+.35*ground+.22*e.thump+.27*flare)
    # Wheels compress, lift off and come down again in two ballistic arcs.
    def hop(a):
        x = (a-.22)/2.8
        y = (a-3.18)/1.6
        return max(0.,4*x*(1-x),1.8*y*(1-y))
    lift = hop(age)
    if age<.45 or 3.04<age<3.43 or 4.79<age<5.1:
        v["smoke"] = 1.
    v["smoke"] *= np.exp(-b/2.5)
    steer = .45*np.sin(t*.27)*(1-align)+.28*roll
    if crosswind:
        steer += .39*max(0.,1-age/5)
    # A short string of lights seen from above. Their centre is the vanishing
    # point. Crossing it throws two matching sets of lights out to the tyres.
    i,x,z,side = v["floor"],v["x"],v["depth"],v["side"]
    r = abs(x-steer)
    reach = .17+.34*intro+.24*go+.36*ground
    road = np.where(side,v["road"],np.where(v["far"],2.38-r,r))
    stripe = (np.sqrt(.04+road)*(2.9+1.8*intro)-v["miles"])
    lamps = abs(stripe-np.rint(stripe))<.11+.032*ground
    shown = np.where(side, .2+.77*go, np.where(z>0,(r<reach),.52*ground)).astype(np.float32)
    rubber = abs(road-(.08+1.64*v["kick"]))
    kick = np.clip((.37-rubber)*9,0,1)
    edge = (road<reach+.15) & (abs(road-.46)<.12+.37*low)
    runway = (.23+.42*low+.21*ground)*edge*shown*(v["lane"]|side)
    paint(rgb,i,runway,c["slate"],kick*(.31+.55*go)*(~v["wheels"]|v["lane"]),c["sky"],
          lamps*shown*(.84+.23*ground)*(1-.55*lift),c["lamp"])
    # The horizontal flight indicator is read across both uprights. In a
    # skid one end lifts first, with chalky smoke hanging over each tyre.
    i,hand,y = v["post"],v["hand"],v["y"]
    front = v["front"]
    jump = np.where(hand>0,hop(age-.68),lift) if crosswind else lift
    level = .14+.16*np.sin(.25*t)-.61*ground+hand*roll+.82*jump
    if act==3 and age>10:
        level += ground*.27*hand*np.sin(t*.84)
    d = level-y
    width = .16+.35*low+.17*go
    colour = np.where(front,1.,.19+.34*go).astype(np.float32)
    panel = (d>.06)&(d<width)
    line = abs(d)<.048+.057*e.thump
    wake = (d<-.13)&(d>-.32-1.05*v["smoke"]-.49*e.crack*ground)
    curls = np.sin(13*d+4*t+hand*2)>.04
    paint(rgb,i,panel*colour*(.29+.60*go)*intro,c["slate"],line*colour,c["sky"],
          wake*curls*colour*max(v["smoke"],.54*ground*e.crack),c["lamp"])

    # Wing tips, braking lamps, and a banking correction from the snare.
    j,u = v["roof"],v["span"]
    shift = u*v["steer"]
    if n//16%2:
        shift = 2*abs(u)-.78
    cut = np.clip((.38-abs(shift+.80-1.98*v["snap"]))*12,0,1)
    canopy = abs(u+roll)<(.10+.4*low)
    rgb[j] = c["slate"]*(canopy*v["forward"]*go*.61*intro)[:,None]
    rgb[j] += c["sky"]*(cut*go*intro)[:,None]
    j,up = v["trim"],v["up"]
    signal = v["left"]==bool(n//8%2)
    beam = (~up)*(.24+.47*low+.29*e.thump)*intro
    if crosswind and age<1.:
        beam *= v["left"]
    red = up*(signal | (v["landing"]>=3) | (e.crack>.48))*(.18+.68*e.crack+.19*go)
    paint(rgb,j,beam*(~v["lace"]),c["slate"],beam*v["lace"]*ground,c["lamp"],
          red*(v["lace"] | (ground>.68))*intro,c["tip"])
    rgb *= s.light*min(1.,max(.13,s.togo/9))

    # The same calm voice stays with the pilot. Each syllable adds a bar
    # and moves the bright mouthpiece to the new pitch.
    a = v["voice"]
    station = (hand<0)&front
    if f.pad["mayday"].held or (ground>.68 and act==2):
        station = front
    centre = .17+.49*v["pitch"]+.07*np.sin(.44*t)
    delta = y-centre
    bars = (abs(delta)<.15+.42*a) & (np.cos(31*delta+v["note"]*np.pi)>.04)
    mic = (abs(delta)<.083+.07*a)&v["near"]
    talk = station*(bars*(.44+.50*a)+mic*.8)
    lit = np.flatnonzero(talk)
    rgb[i[lit]] = (rgb[i[lit]]*(1-.87*np.minimum(talk[lit,None],1))+
                   c["radio"]*(talk[lit,None]*s.hero_light))
    rgb *= min(1.,.17+3.4*f.energy)
