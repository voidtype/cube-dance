"""A headache like a dented bronze gong. Each syllable drives the little gold
hammer into a different spot on the rim. Kicks send crimson rings through it
while the bass bends the whole disc and claps set its two halves rocking.
In the quiet, two cold fingers creep up the rim and pinch it at the crown.
The bronze goes dead from the outside in. The blow comes back in blue."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Need A Painkiller - Armand Van Helden Vs. Butter Rush",
        "artist": "Armand Van Helden/Butter Rush", "bpm": 125.0, "seconds": 195}
SWATCHES = {"bronze": "#ce5b0c", "pain": "#ff0026", "brass": "#ffce5b",
            "relief": "#006bff", "cold": "#80e2ff", "ice": "#dbfaff"}
KNOBS = {"bend": Knob(1.,0.,1.7), "ring": Knob(1.,.5,1.55)}
PADS = {"strike": Pad("fire","brass"), "pinch": Pad("hold","cold")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    depth = (1-z)*.5
    # Position around the rim in eighths, zero at the crown.
    arc = np.arctan2(x,y)*np.float32(4/np.pi)
    radius = np.hypot(x,y)
    front = np.flatnonzero(z>.75)
    return dict(score=Score(), voice=Hero("voice",320,1100), t=0., note=8., kick=8.,
                snap=8., hammer=0., hand=1, start=0, low=0., dent=0., touch=0.,
                cold=0., taps=0, phase=0., arc=arc, rim=abs(arc), x=x, y=y,
                r=radius-.8+.53*depth, depth=depth, front=front, a=arc[front],
                rear=np.where(z>.75,1.,np.where(z>-.75,.45,.19)).astype(np.float32),
                grain=np.sin(47*radius+4*depth).astype(np.float32),
                top=np.flatnonzero((y>.76)&cube.rails))


def band(d,w):
    return np.clip(.5+32*(w-abs(d)),0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",320,1100), t=0., note=8., kick=8., snap=8.,
                 hand=1, start=0, low=0., dent=0., touch=0., cold=0., taps=0, phase=0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    if s.drop:
        v["start"] = e.beats
    n = e.beats-v["start"]
    turn = -1 if n//8%2 else 1
    mode = s.scene%4
    v["kick"] = 0. if e.kick or s.drop or f.pad["strike"].pressed else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["hand"] *= -1
    v["note"] += b
    if h.note or f.pad["strike"].pressed:
        v["taps"] += 1
        side = 1 if v["taps"]%2 else -1
        v.update(note=0.,hammer=side*(.45+3.04*(1-h.pitch)))
    k,p,t = v["kick"],v["snap"],v["t"]
    release = np.clip((12-s.since)/3,0.,1.)
    go = max(release,s.drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.11))
    low = v["low"]
    v["phase"] += b*(.07+.36*low)*turn
    # The fingers travel half the perimeter in the build. Stay closed long
    # enough to see the rim reverse before the ringing starts again.
    before = np.clip(1-s.togo/24,0.,1.)
    hold = f.pad["pinch"].held
    want = max(before, float(hold), np.clip(1-s.since/3,0.,1.),
               .53*min(1.,s.calm/8)*(1-release))
    v["touch"] += (want-v["touch"])*(1-np.exp(-b/.45))
    touch = v["touch"]
    v["cold"] += (max(float(hold),release,s.storm*(s.drops>0))-v["cold"])*(1-np.exp(-b/.65))
    cold = v["cold"]
    x,y,r = v["x"],v["y"],v["r"]
    # Bend the disc about a rotating axis. Its second vibration has two
    # stationary diameters, then four with the busier bass line.
    sway = v["phase"]
    u = x*np.float32(np.cos(sway))+y*np.float32(np.sin(sway))
    v["dent"] += ((.24*low+.09*e.thump)-v["dent"])*(1-np.exp(-b/.16))
    bend = u if mode in (0,3) else abs(u)-.55
    if mode>=2:
        bend = bend+.45*np.sin(3.14159*v["arc"]+sway)
    d = r+bend*np.float32(v["dent"]*f.knob["bend"])
    tilt = .31+.135*np.sin(.56*t)+.11*low
    edge = band(d-tilt,.052+.032*low)
    etch = band(d-tilt-.25,.029)*(v["grain"]>-.5)
    shell = (edge+.67*etch)*(.55+.32*go)*(.8+.2*v["grain"])
    # Separate crests travel at different speeds. The second overtakes
    # the first only on the answers in each sixteen.
    q = d if cold<.5 else 1.08-d
    wave = band(q+ .04-1.36*k,.080*f.knob["ring"])
    if n//16%2 or release:
        wave += .68*band(q+.38-1.52*k,.043*f.knob["ring"])
    # At the pinch a dark edge swallows the gong from the outside in.
    if s.since<1.5:
        line = 1.14-1.04*s.since
        cold = np.clip(.5+8*(d-line),0.,1.)
        shell *= 1-band(d-line,.08)
        wave = np.maximum(wave,band(d-line+.14,.108))
    bronze = shell*(1-cold)
    blue = shell*cold
    force = max(go,.68*float(f.pad["strike"].pressed),.24)
    impact = wave*force
    # Every clap throws the struck half away from the other half.
    split = abs(v["arc"]-v["hand"]*(1.9+.58*np.sin(sway)))
    slap = band(split-2.35*p,.30)*(v["depth"]<.67)*max(0.,1-p)*go
    cast = (1-.73*before**2)*s.light*(1+.10*release)
    weight = v["rear"]*cast
    for j in range(3):
        warm = bronze*c["bronze"][j]+impact*(1-cold)*c["pain"][j]
        cool = blue*c["relief"][j]+impact*cold*c["cold"][j]*.58
        rgb[:,j] += weight*(warm+cool+slap*(c["bronze"][j]*(1-cold)+c["relief"][j]*cold))
    # Hat catches the little suspension wires above the disc.
    i = v["top"]
    wires = abs(np.sin(14*(v["depth"][i]+x[i])+.4*turn))<.24
    hat = max(0.,1-abs(f.audio.beat-.51)*6)*min(1.,e.air*3)*go
    rgb[i] += c["brass"]*(wires*hat*.49*cast)[:,None]

    i,a = v["front"],v["a"]
    if touch>.035 or release:
        off = abs(a)-(.16+3.53*(1-touch)**1.45)
        hand = band(off,.26+.17*touch)
        nail = band(off+.21,.07)
        rgb[i] += ((hand*.58+nail*.18)*max(touch,release*.75)*s.hero_light)[:,None]*c["cold"]
    # A slim handle, a dark cut and the solid head of the mallet.
    strength = max(h.level,np.exp(-v["note"]/.32))
    pos = v["hammer"]+turn*.42*(1-strength)*np.sin(t*.7)
    delta = (a-pos+4)%8-4
    hit = band(delta,.245+.105*strength)
    shaft = band(delta+.73*turn,.34)*(v["depth"][i]<.055)
    rgb[i] *= (1-.87*band(delta,.54+.14*strength))[:,None]
    hammer = c["ice"] if v["cold"]>.47 else c["brass"]
    rgb[i] += hammer*((hit+.56*shaft)*(.57+.35*strength)*s.hero_light)[:,None]
    rgb *= min(1.,.12+f.energy*3.2)
