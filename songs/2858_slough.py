"""Changing. A cloudy blue eye rubs against the top left joint of the frame.
Paloma opens the lip a little further with each syllable. At the chorus a wet
emerald snake comes out head first, leaving a dry white skin exactly where
it was. It coils the other way after the bridge, doubles back to look and
the old skin powders away from the tail, scale by scale."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Changing - Radio Edit", "artist": "Sigma/Paloma Faith", "bpm": 171.0, "seconds": 192}
SWATCHES = {"wax": "#e6b575", "paper": "#ffeac6", "cloud": "#4e96ff",
            "jade": "#00b661", "wet": "#12ff88", "eye": "#daffef"}
KNOBS = {"Glide": Knob(1.,.45,1.8), "Scales": Knob(1.,.55,1.5)}
PADS = {"Tongue": Pad("fire","cloud"), "Coil back": Pad("hold","wet")}


def setup(cube):
    # Start at the chin. Each corner is one scale, with its own eye socket.
    rings = []
    for ring in ((3,1,5,7),(2,0,4,6)):
        p = np.full(cube.n, -1., np.float32)
        for j, a in enumerate(ring):
            i,d = cube.route(a,ring[(j+1)%4])
            p[i] = j+d
        for j,a in enumerate(ring):
            p[cube.corner[a]] = j
        i = np.flatnonzero(p>=0)
        rings.append((i,p[i],cube.diagonals[i]))
    rails = np.flatnonzero(cube.rails & (np.abs(cube.xyz[:,2])<np.abs(cube.xyz[:,0])))
    q = cube.xyz[rails]
    return dict(hero=Hero("voice",315,1230), score=Score(), rings=rings, rails=rails,
                depth=1-cube.xyz01[rails,2], high=q[:,1]>0, right=q[:,0]>0,
                grain=cube.rng.random(len(rings[0][0])).astype(np.float32),
                head=0., thrust=0., chin=0., hiss=9., kick=9., clap=9., time=0.,
                count=0, verse=0., start=0, second=False, low=0., mouth=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,1230),head=0.,thrust=0.,chin=0.,hiss=9.,
                 kick=9.,clap=9.,time=0.,count=0,verse=0.,start=0,second=False,low=0.,mouth=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(head=0.,start=e.beats,thrust=0.,second=s.drops>=2,verse=0.)
        if f.track and getattr(f.track,"phrases",None):
            phrases = f.track.phrases
            v["second"] = sum(p.kind=="chorus" and (j==0 or phrases[j-1].kind!="chorus")
                              for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.1*s.span)>1
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["hiss"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    v["verse"] += b
    if h.note or f.pad["Tongue"].pressed:
        v["count"] += 1
        v["thrust"] += .155+.18*h.pitch
        v["hiss"] = 0.
        v["chin"] = 1.
    v["chin"] *= np.exp(-b/.52)
    push = v["thrust"]*(1-np.exp(-b/.18))
    v["thrust"] -= push
    t, low, age = v["time"], v["low"], s.since
    count = e.beats-v["start"]
    burst = max(0.,min(1.,(12-age)/3))
    go = max(burst,s.drive)
    second = v["second"]
    live = s.drops>0 and (age<16 or s.storm>.56 and s.calm<4)
    # The eye rubs back and forth as the orchestra pulls at the jaw.
    rub = .074*np.sin(t*2.9) + .12*v["chin"]
    v["mouth"] += (max(h.level,v["chin"])-v["mouth"])*(1-np.exp(-b/.11))
    mouth = v["mouth"]
    if live:
        pace = (.21,.35,.18,.29)[s.scene%4]+.17*low
        reverse = (second and 6<age<8) or f.pad["Coil back"].held
        stride = (b*pace+push)*f.knob["Glide"]
        v["head"] += -stride if reverse else stride
        head = v["head"]
    else:
        head = rub + .11*np.sin(.44*t) - max(0.,1.-v["verse"]/12)*1.46
    i,p,diag = v["rings"][0]
    if second or (s.drops and not live):
        p = (4-p)%4
    tail = (-p)%4 if live else (head-p)%4
    old = 2.88 if live else 1.70+1.43*min(1.,t/24)+.35*low+.18*np.sin(.67*t)
    if live and second:
        old = max(0.,old-max(0.,age-8)*.16)
    # Papery tube, fixed scale pattern. It becomes hollow as the new
    # skin emerges. The last loose pieces trail the retreating edge.
    flake = v["grain"]
    edge = old-tail
    pitch = 7*f.knob["Scales"]
    scale = np.cos(6.283*pitch*tail)
    casing = (edge>0)*(scale>-.08)
    front = np.zeros((len(i),3),np.float32)
    if live:
        dry = (.17+.29*np.maximum(scale,0))*(~diag)
        dry *= np.where(tail<min(age*.39,3.),1.,.46)
        dust = (edge<0)&(edge>-.48)&(flake>.45-edge)&(tail<3.)&(old>0)
        front += c["paper"]*(casing*dry+dust*.56)[:,None]
    else:
        warmth = (.28+.19*go+.15*h.level)*(.76+.24*scale)
        front += c["wax"]*(casing*warmth)[:,None]
        # Light leaks from the lip in the build.
        split = .04+.19*mouth+.22*e.lift
        front += c["wet"]*((tail<split)*(tail>.055)*(.32+.53*mouth))[:,None]

    behind = (head-p)%4
    if live:
        length = min(1.93+.70*low+.27*burst, 1.04+age*.59)
        # A kick makes a bulge travel from throat to tail. The snare
        # flicks silver across the scales from the opposite direction.
        jump = np.abs(behind-2.84*v["kick"])
        flick = np.abs(length-behind-3.7*v["clap"])
        rib = np.cos(6.283*(pitch*behind+.16*np.sin(5*behind-2*t)))
        on = (behind<length)&((rib>-.08-.48*low)|(jump<.33)|(behind<.28))
        body = (.51+.23*go+.2*burst)*np.clip((length-behind)*3,0,1)
        front *= (1-.88*on[:,None])
        front += c["jade"]*(on*body)[:,None]
        front += c["wet"]*(on*(.22*(rib>.55)+.42*(jump<.32)))[:,None]
        front += c["eye"]*((flick<.14)*on*.64)[:,None]
        if count//16%2:
            # Its reflection slips backwards along the far truss.
            j,q,d = v["rings"][1]
            r = (head+q)%4
            rgb[j] += c["jade"]*((r<1.64)*(np.cos(6.283*r*5)>.12)*.38*go)[:,None]
    else:
        front += c["paper"]*((tail<old)*(np.abs(tail-v["kick"]*2.7)<.23)*go*.52)[:,None]

        recoil = np.abs(tail-old+v["clap"]*3.2)
        front += c["cloud"]*((recoil<.22)*(tail<old)*(.24+.56*go))[:,None]

    # The loose ribs are pulled taut between the two coils on the bass.
    # Kick draws them forward from below, clap whips the top pair back.
    j,u,high,right = v["rails"],v["depth"],v["high"],v["right"]
    r = u+.19*np.sin(1.4*t+right*2.4)+.23*low
    ribs = (np.cos((3+count//8%2)*6.283*r)>.54)&(u<.28+.54*low)
    feet = (~high)&(np.abs(u-.9+1.4*v["kick"])<.22)
    slap = high&(np.abs(u-v["clap"]*1.66)<.24)
    rgb[j] += c["wet" if live else "wax"]*((ribs*.45+feet*.66)*(.15+.85*go))[:,None]
    rgb[j] += c["cloud"]*(slap*(.31+.58*go))[:,None]
    dim = s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(1-.14*h.shine+.13*burst)
    rgb *= dim
    front *= dim
    # Blue chin, bright eye and a fork that shoots out on each syllable.
    dist = (p-head+.5)%4-.5
    tongue = min(1.,v["hiss"]*6)*np.exp(-max(0.,v["hiss"]-.18)/.43)
    jaw = (dist>-.32)&(dist<.072)
    eye = (np.abs(dist+.121)<.078)|(diag&jaw)
    reach = .13+(.47+.38*h.pitch)*tongue
    lick = (dist>.08)&(dist<reach)&((dist<reach-.14)|(dist>reach-.084))
    bite = max(mouth,tongue)
    front *= 1-.84*jaw[:,None]
    front += (jaw[:,None]*c["wet" if live else "cloud"]*(.40+.36*bite)
               + eye[:,None]*c["eye"]*(.61+.52*bite)
               + lick[:,None]*c["cloud"]*max(.26,bite))*s.hero_light
    rgb[i] = front
    rgb *= min(1.,.26+3*f.energy)
