"""Common Ground. A slate pool and a copper pool climb each other's banks.
One wet filament bends over the doorway. The low singing tone sends a pearl
along it, dragging a little of one pool into the other. At the drop the levels
lock, the two colours become sea glass and the whole siphon runs. Next time
the exchange runs backwards, up both legs and out through the roof."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Common Ground (feat. Synkro)", "artist": "Tokyo Prose", "bpm": 130.01, "seconds": 306}
SWATCHES = {"slate": "#347bfd", "copper": "#ed6732", "brine": "#17d3c0", "pearl": "#dbffed"}
KNOBS = {"depth": Knob(1., .48, 1.4), "flow": Knob(1., .4, 2.1)}
PADS = {"pearl": Pad("fire", "pearl"), "balance": Pad("hold", "brine")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    # Signed length on the inverted U. Zero is the crown.
    u = np.where(y>=abs(x), x/np.maximum(y,.01), np.sign(x)*(2-y/np.maximum(abs(x),.01)))
    bow = np.flatnonzero((z>.73) & ((y>.73) | (abs(x)>.73)))
    # Use one outer chord for the thread and keep the other three for the water.
    cord = ((z>.94) & (np.maximum(abs(x),y)>.94) & ~cube.diagonals)
    basin = np.flatnonzero((y<.6) & (z>-.65) & ((y<-.72) | (z>.73)))
    roof = np.flatnonzero(cube.rails & (y>0) & (abs(z)<.75))
    return dict(score=Score(), voice=Hero("lead", 282, 550), a=a, bow=bow, u=u[bow],
                cord=cord[bow], basin=basin, roof=roof, grain=a.grain[basin],
                radius=np.hypot(1-abs(x[basin]),1-z[basin]),
                clock=0., low=0., sway=.16, speed=0., drops=[], bank=-1,
                jet=9., splash=9., turn=1, start=0, joined=0., note=9., pitch=.5)


def soft(d, w):
    return np.clip(1.22-abs(d)/w,0,1)


def render(f, rgb):
    v, c, a = f.state, f.colour, f.state["a"]
    if f.discontinuity:
        v.update(voice=Hero("lead",282,550), clock=0., low=0., sway=.16, speed=0.,
                 drops=[], bank=-1, jet=9., splash=9., turn=1, start=0, joined=0., note=9.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, joined=1., sway=0., speed=0., jet=0., splash=0.,
                 turn=-v["turn"], drops=[])
    n = e.beats-v["start"]
    pair, change, act = n//8%2, n//16%2, n//32%3
    surge = np.clip((12-s.since)/4, 0, 1)
    go = max(s.drive,surge)
    v["clock"] += db
    t = v["clock"]
    v["joined"] += (max(surge,.54*s.storm,float(f.pad["balance"].held))-v["joined"])*(1-np.exp(-db/.92))
    mix = v["joined"]
    v["low"] += (min(1.,max(e.rumble, f.audio.bass))-v["low"])*(1-np.exp(-db/.29))
    low = v["low"]
    v["jet"] = 0. if e.kick else v["jet"]+db
    v["splash"] = 0. if e.snap else v["splash"]+db
    k, r = v["jet"], v["splash"]
    # A damped pair of communicating vessels. Each note displaces water.
    v["note"] += db
    sing = h.note or (h.on and abs(v["pitch"]-h.pitch)>.21 and v["note"]>.38)
    if sing or f.pad["pearl"].pressed or s.drop:
        v.update(bank=-v["bank"], note=0., pitch=h.pitch)
        v["speed"] += .18*v["bank"]
        both = s.drop or (change and go>.52) or f.pad["pearl"].pressed
        for bank in (-1,1) if both else (v["bank"],):
            v["drops"].append([bank,0.,(.39+.55*h.pitch+.42*go),v["turn"]])
        v["drops"] = v["drops"][-3:]
    v["speed"] += db*(-.74*v["sway"]-.62*v["speed"]+.14*np.sin(t*.72))
    v["sway"] = np.clip(v["sway"]+db*v["speed"],-.33,.33)
    tilt = (1-mix)*(v["sway"]+.10*np.sin(t*.34))
    height = -.82+f.knob["depth"]*(.15+.34*low+.18*go+.29*mix)
    shrink = np.clip(s.togo/8,0,1)
    # Two differently coloured bowls. Reflected ripples race out on the kick.
    i = v["basin"]
    radius, y, x = v["radius"], a.y[i], a.x[i]
    side = np.sign(x)
    surface = height+tilt*side+.053*np.sin(side*3+t*1.4+radius*6)
    floor = y<-.74
    rim = surface-y
    spread = (.33+.28*low+.17*mix+.09*np.cos(t*.63+side)) * f.knob["depth"]
    body = np.clip((spread-radius)*13,0,1)*np.clip(12*rim,0,1)
    ripple = .5+.5*np.cos(radius*16-3*t+side*1.9)
    water = body*(.38+.48*go)*(.6+.28*ripple+.12*v["grain"])
    water *= np.where(floor & f.cube.diagonals[i],.19,1.)
    tint = np.where((x>0)[:,None],c["copper"],c["slate"])
    tint += mix*(c["brine"]-tint)
    pulse = soft(radius-1.26*k,.26)*floor*max(0.,1.32-k)
    crest = soft(rim,.085)*(~floor)
    pool = tint*(water+pulse*(.34+.69*go))[:,None]
    pool += c["pearl"]*((.4+.48*low)*crest+.34*go*pulse)[:,None]
    # The snare plucks the arch at the centre. Two ripples travel down to
    # the water, or meet overhead and run out along the depth rails.
    i = v["bow"]
    u = v["u"]
    gap = abs(u)
    span = np.maximum(0.,2-height-tilt*np.sign(u))
    wet = np.clip((span-gap)*10,0,1)
    spread = np.clip((t-2)*.11+mix+go*.17,0,1)
    line = np.clip((gap-span*(1-spread))*9+.6,0,1)*v["cord"]
    gleam = .5+.5*np.cos(u*3.12-t*(1+pair)*v["turn"])
    level = (.22+.18*go+.52*mix)*(.67+.33*gleam)
    bridge = c["pearl"]*(line*level*wet)[:,None]
    d = gap if (act==1) ^ change else span-gap
    arc = soft(d-2.35*r,.36)*wet*max(0.,1.24-.86*r)
    jet = soft(span-gap-k*1.65,.32)*wet*max(0.,1-k*.8)
    bridge += c["brine"]*((.22+.68*go)*arc)[:,None]+c["pearl"]*(jet*go*.58)[:,None]
    if go>.22:
        j = v["roof"]
        depth = .76-a.z[j]
        wave = soft(depth-r*1.75,.34)*max(0.,1.22-r)
        bead = soft(depth-.76-.49*np.sin(t*1.4+3*(a.x[j]>0)),.26)
        rgb[j] += c["brine"]*((wave*.73+bead*low*.64)*go)[:,None]
    if surge:
        # When the levels match the siphon becomes a continuous clear
        # column. Two bubbles of darkness travel through it in opposite legs.
        bubble = soft(gap-1.13-.94*np.cos(s.since*1.32),.24)
        bridge += c["brine"]*(wet*surge*(1-bubble)*.58)[:,None]
    shade = float((.16+.84*shrink)*s.light)
    rgb *= shade
    rgb[v["basin"]] += pool*shade
    # Pearls carry their bank's colour until they cross the crown.
    beads = np.zeros_like(u)
    tails = np.zeros_like(u)
    for drop in v["drops"]:
        bank, q, pace, direction = drop
        q += db*pace*f.knob["flow"]*(.69+.42*go)
        drop[1] = q
        start = 2-height
        # On alternate drops a pair rises and parts along the two roof rails.
        offset = bank*(start-q)
        d = (u-offset)*bank
        fade = np.clip(((2*start if direction>0 else start+.12)-q)*3,0,1)
        if direction<0 and start-.25<q<start+1.62:
            j = v["roof"]
            out = soft(.76-a.z[j]-(q-start),.22)*(a.x[j]*bank>0)
            rgb[j] += c["pearl"]*(out*.84*s.hero_light)[:,None]
        np.maximum(beads,soft(d,.105+.062*h.level)*fade,out=beads)
        np.maximum(tails,np.clip(1-d/.44,0,1)*(d>0)*fade,out=tails)
    v["drops"] = [b for b in v["drops"] if b[1]<2*(2-height)]
    tint = np.where((u>0)[:,None],c["slate"],c["copper"])
    bridge *= shade
    bridge += (tint*(tails*.66)[:,None]+c["pearl"]*(beads*1.15)[:,None])*s.hero_light*(.43+.57*shrink)
    rgb[i] += bridge
    rgb *= min(1.,.2+3.4*f.energy)
