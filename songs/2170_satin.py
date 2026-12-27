"""Superstar struts the catwalk. A silver clasp skips a step on each syllable,
the blue shoulders arrive late, the much longer train pools in pleats underfoot.
Kicks flick the hem up, claps snap a silver seam down the opposite shoulder.
On the bass return the clasp plants itself on a front corner and winds the
fabric into a glittering column. On the reprise it spins a second one in reverse.
In the long hush only the clasp and the breathing folds beneath it remain."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "10 Superstar", "artist": "", "bpm": 128.0, "seconds": 255}
SWATCHES = {"velvet": "#0920b9", "satin": "#007fff", "sheen": "#00efd9", "silver": "#e4faff"}
KNOBS = {"train": Knob(1., .48, 1.45), "strut": Knob(1., .4, 1.9)}
PADS = {"twirl": Pad("fire", "silver"), "duet": Pad("toggle", "sheen")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Distance along the catwalk in edges, zero in front of the singer.
    scale = np.maximum(abs(x),abs(z))
    a,b = x/scale,z/scale
    u = .5*np.where(b>=abs(a),a,np.where(a>=abs(b),2-b,np.where(b<=-abs(a),4-a,b-2)))
    upright = cube.posts | (cube.corners & (abs(y)<np.minimum(abs(x),abs(z))))
    i,j,p = (np.flatnonzero(mask) for mask in (~upright & (y>0),~upright & (y<0),upright))
    lane = np.arctan2(z[p]-.91*np.sign(z[p]), x[p]-.91*np.sign(x[p]))/TAU
    return dict(score=Score(), hero=Hero("voice",260,1260), roof=i, floor=j, post=p,
                top=u[i], bottom=u[j], up=cube.xyz01[p,1], lane=lane, side=np.sign(x[p]),
                front=z[p]>0, grain=cube.rng.random(len(p)).astype(np.float32),
                walk=0., step=0., shoulder=0., hem=0., clock=0., spin=99., anchor=1,
                kick=9., snap=9., hand=1, turns=0, low=0., quick=0., slow=0., peak=.001)


def trace(rgb, i, colour, strength):
    k = np.flatnonzero(strength>.01)
    rgb[i[k]] += strength[k,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",260,1260),spin=99.,kick=9.,snap=9.,quick=0.,slow=0.,
                 peak=.001,turns=0,clock=0.,step=0.,walk=0.,hem=0.,shoulder=0.,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    t = v["clock"]
    # This cut has no phrase grid. Compare a beat's body with the last two bars.
    wave = f.audio.wave
    rms = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    for name,span in (("quick",.78),("slow",7.),("low",.19)):
        v[name] += ((e.rumble if name=="low" else rms)-v[name])*(1-np.exp(-b/span))
    v["peak"] = max(v["quick"],v["peak"]*np.exp(-b/180))
    surge = (t>20 and v["quick"]>1.36*v["slow"] and v["quick"]>.78*v["peak"]
             and e.drive>.68 and (e.kick or e.beat))
    v["spin"] += b
    if ((s.drop or surge or e.drop) and v["spin"]>20) or f.pad["twirl"].pressed:
        v.update(spin=0., turns=v["turns"]+1, anchor=1 if v["shoulder"]>=0 else -1)
    spin = v["spin"]
    wrap = min(1.,max(0.,(12-spin)/3))
    pair = f.pad["duet"].active or (v["turns"]>0 and v["turns"]%2==0)
    go = max(wrap, s.drive*min(1.,1.55*v["quick"]/v["peak"]))
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["hand"] *= -1
    if h.note or e.beat:
        v["step"] += (.11 if h.note else .063)*f.knob["strut"]*(.45+.55*go)
    v["walk"] += (v["step"]-v["walk"])*(1-np.exp(-b/.12))
    march = v["walk"]+.027*t
    pos = .59*(1-2*abs(march%2-1))
    if (s.scene%3==1 and go>.5):
        pos += .19*np.sin(t*.8)
    pos = pos*(1-wrap)+wrap*v["anchor"]*(.5+.105*np.sin(np.pi*spin))
    for name,target,delay in (("shoulder",pos,.64),("hem",v["shoulder"],2.45)):
        v[name] += (target-v[name])*(1-np.exp(-b/delay))
    low = v["low"]
    length = f.knob["train"]
    note = max(np.exp(-h.since/s.span/.38),h.level)
    shy = 1-.32*note
    # Wide scalloped train. The trailing point clings to the last corner after the turn.
    i,u = v["floor"],v["bottom"]
    d = abs((u-v["hem"]+.34*np.cos(np.pi*march)+2)%4-2)
    ripple = np.cos(13*d-2.5*t+1.6*low)
    skirt = (d < (.25+.32*go+.29*low+.14*wrap)*length)*(ripple>-.22)
    trace(rgb,i,c["velvet"],skirt*(.44+.37*go+.27*ripple))
    trace(rgb,i,c["satin"],skirt*(ripple>.52)*(.32+.5*low))
    heel = abs(abs((u-v["hem"]+2)%4-2)-.15-1.34*v["kick"])
    trace(rgb,i,c["sheen"],(heel<.098)*max(0.,1-v["kick"])*go)
    # Each half of the drape folds differently. A spin gathers the wide train onto one post.
    i,y,side = v["post"],v["up"],v["side"]
    fav = side*v["shoulder"]>0
    pinned = (side==v["anchor"]) | pair
    reach = np.where(v["front"],1.,.29*go)
    fold = (1.34+.48*(e.beats//16%2))*y+.41*side+.15*v["lane"]-.14*t+.26*side*low
    fold += .35*side*v["shoulder"] + .13*np.sin(8*y+1.7*t)
    coil = 2.45*y+v["lane"]-.57*spin*(side if pair else v["anchor"])
    pleat = np.cos(TAU*fold)*(1-wrap)+wrap*np.cos(TAU*coil)
    amount = np.where(fav,.94,.33+.21*go)*(1-wrap)+wrap*np.where(pinned,1.12,.28)
    fabric = reach*amount*(pleat>.65-.29*go-.69*wrap)*(.58+.37*go)
    trace(rgb,i,c["satin"],fabric)
    trace(rgb,i,c["sheen"],fabric*np.clip((pleat-.69)*3.3,0,1))
    trace(rgb,i,c["silver"],(v["grain"]>.60)*(pleat>.52)*wrap*reach*pinned)
    heel = y-1.45*v["kick"]
    trace(rgb,i,c["satin"],(abs(heel)<.125)*(fav | (wrap>.2))*go*reach*max(0.,1-v["kick"]))
    seam = abs(y-1+1.56*v["snap"])
    trace(rgb,i,c["silver"],(seam<.103)*(side==v["hand"])*reach*go*.87)
    i,u = v["roof"],v["top"]
    cape = abs((u-v["shoulder"]+2)%4-2)
    trace(rgb,i,c["velvet"],((cape<(.18+.23*go)*length) & (abs(u-pos)>.18))*(.7+.32*low))
    trace(rgb,i,c["sheen"],(abs(cape-.24-.25*low)<.047)*(.4+.5*go))
    rgb *= s.light*shy*(.58+.31*go+.63*wrap)*(.28+.72*min(1.,max(0.,s.togo/8)))
    # Facets of the clasp. The voice throws a pair of silver rays along the collar.
    d = abs(u-pos)
    if pair:
        d = np.minimum(d,abs(u+pos))
    trace(rgb,i,c["satin"],(d<.081+.057*note)*(.72+.25*note)*s.hero_light)
    trace(rgb,i,c["silver"],((d<.037+.033*note)+.75*(abs(d-.09-.14*note)<.024)*note)
          *(.74+.56*note)*s.hero_light)
    if wrap:
        # The turn pulls the free edge away from the floor into a spiral of silver piping.
        i = v["post"]
        piping = (abs(pleat+.18)<.32)*pinned*v["front"]
        trace(rgb,i,c["silver"],piping*wrap)
        trace(rgb,v["floor"],c["sheen"],(drape(v["bottom"],v["anchor"],spin)<.11)*wrap)
    rgb *= min(1.,.17+3.6*f.energy)


def drape(u,side,spin):
    return abs(abs(u-side*.5)-.75*(.5+.5*np.cos(np.pi*spin)))
