"""Fever in a split hotpot. Cream on the left, rolling red oil on the right.
Every pitched cry inflates a hollow pink blister on the front. Kicks lift the
broth, snares burst against the lid. At the drop the black divider comes out
and a whirlpool eats the cream. Next time the whole pot boils over from above."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Fever - Chris.SU Remix", "artist": "Black Sun Empire, Chris.SU", "bpm": 174.0, "seconds": 342}
SWATCHES = {"stock": "#ffdfad", "oil": "#ff1204", "chilli": "#b3001c",
            "steam": "#ff3986", "skin": "#ffe5e7"}
KNOBS = {"stir": Knob(1., .2, 2.), "blister": Knob(1., .6, 1.55)}
PADS = {"boil over": Pad("fire", "oil"), "swap bowls": Pad("toggle", "stock")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    a = np.arctan2(x,z)
    rims = []
    for sign in (-1,1):
        i = np.flatnonzero((cube.rails | cube.corners) & (sign*y>0) & (z>-.35))
        rims.append((i, a[i], x[i], z[i], cube.diagonals[i], cube.corners[i],
                     np.where(z[i]>.59,1.,.49).astype(np.float32)))
    i = np.flatnonzero(cube.posts & (z>0))
    return dict(hero=Hero("lead",330,790), score=Score(), rims=rims,
                posts=(i,x[i],y[i],z[i],a[i]), t=0., spin=0., pop=9., kick=9.,
                overflow=99., note=9., side=1, pitch=.45, low=0., start=0, turn=1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",330,790), pop=9., kick=9., overflow=99.,
                 note=9., low=0., start=0, spin=0., t=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, spin=0.)
        if f.track and f.track.phrase:
            v["turn"] = max(1,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
        else:
            v["turn"] = s.drops
    n = e.beats-v["start"]
    second = v["turn"]%2==0
    v["overflow"] = 0. if (second and s.drop) or f.pad["boil over"].pressed else v["overflow"]+b
    over = min(1.,max(0.,(9-v["overflow"])/2))
    # The first chorus cue can be a full eight bars ahead of the heavy break.
    # Let the vortex wind down to a slit, then catch the bass again.
    reprise = not second and s.drops and 32<=s.since<41 and s.drive>.5
    rush = max(over,float(reprise),min(1.,max(0.,(12-s.since)/3)))
    go = max(s.drive,rush)
    mixed = max(rush,s.storm if s.drops and s.calm<5 else 0.)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["pop"] = 0. if e.snap or s.drop else v["pop"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    v["t"] += b*f.knob["stir"]
    t = v["t"]
    sign = -1 if f.pad["swap bowls"].active else 1
    v["spin"] += b*f.knob["stir"]*(.43+.56*low+1.3*rush)*mixed*(-1 if second ^ bool(n//16%2) else 1)
    angle = v["spin"]*mixed + .18*np.sin(t*.34)
    k,p = v["kick"],v["pop"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.32):
        v.update(side=-v["side"],note=0.,pitch=h.pitch)
    v["note"] += b
    # The black S through the broth. The cream breaks into islands in the vortex.
    i,a,x,z,lace,corner,depth = v["rims"][0]
    cross = sign*(np.sin(a-angle)+.17*np.sin(3*a+t*.23))
    oil = cross>-.74*mixed
    divider = np.abs(cross) > .155*(1-mixed)
    wave = np.cos((4+s.scene%3)*a-2.7*angle-t*.76+.55*z)
    surface = (wave>-.31-.28*low) | (oil & (wave>-.5)) | (rush>.6)
    skim = (~corner | (lace==oil) | (rush>.65))
    level = depth*divider*skim*surface*(.46+.28*go+.26*rush)
    soup = np.where(oil[:,None],c["oil"],c["stock"]*.76)*level[:,None]
    # Two opposed waves from a kick, and a necklace of beads on the crests.
    crest = np.clip((.36-np.abs(np.abs(x)-1.55*k))*11,0,1)*(k<.86)*(z>.55)
    soup += c["steam"]*(crest*divider*depth*(.35+.55*go))[:,None]
    soup += c["stock"]*((wave>.88)*oil*depth*divider*(.22+.47*low))[:,None]

    rgb[i] = soup
    # Steam curls round each upright at its own speed. A falling curtain on the second drop.
    i,x,y,z,a = v["posts"]
    height = (1+y)*.5
    u = height*(1-over)+(1-height)*over
    face = 1.
    hot = np.where(x*sign>0,1.,.28+.72*mixed)
    boil = .17+.14*min(1,s.opened//16/4)+.22*low+.15*rush
    swell = boil+.095*np.sin(a*3+angle*2+t*.51)+.25*e.thump*go
    body = np.clip(24*(swell-u),0,1)*face*hot
    fumes = c["chilli"]*(body*(.74+.48*low))[:,None]
    delta = u-.04-1.15*k
    fumes += c["oil"]*(np.clip(1.35-abs(delta)*6,0,1)*face*(.28+.82*go))[:,None]
    curl = np.sin(14*u-t*(.65+.13*x+.15*z)-angle+5*x+5*z)
    fumes += c["steam"]*((curl>.53)*(u>swell)*hot*face*(.29+.39*go+.21*e.air))[:,None]


    # Lid rings out from the corner hit by the last bubble.
    j,phi,xx,zz,diag,end,near = v["rims"][1]
    away = np.abs(xx-v["side"])+np.abs(1-zz)
    splash = np.clip(1.45-abs(away-2.75*p)*3.5,0,1)*max(0.,1-p*.71)
    lid = c["steam"]*(splash*near*(.48+.63*go))[:,None]
    bubbles = np.cos((3+n//8%3)*phi+angle*2+t*.56)
    froth = (bubbles>.63-.25*rush)*near*(~end | diag)*max(rush, min(1.,s.opened/24)*go)
    lid += c["oil"]*(froth*(.065+.53*go+.36*mixed))[:,None]
    if over:
        lid += c["steam"]*((bubbles<-.15)*near*over)[:,None]
    rgb[j] = lid
    dim = s.light*(.23+.77*min(1.,max(0.,s.togo/8)))

    if s.drops and not second and 24<s.since<32:
        dim *= 1-.79*(s.since-24)/8
    rgb *= dim
    age = v["note"]
    size = f.knob["blister"]*(.16+.18*min(1.,age*2)+.1*h.level)
    centre = -.53+.78*v["pitch"]+.54*min(1.,age/1.5)
    if over:
        centre = -centre
    gap = abs(y-centre)
    selected = ((x*v["side"]>0) | (rush>.4) | ((s.scene%3==2) & (mixed>.5))) & (z>0)
    film = np.clip((size-gap)*23,0,1)*selected
    rim = np.clip(1.3-abs(gap-size+.08)*13,0,1)*film
    heat = max(.33,h.level,np.exp(-age/.64))*s.hero_light
    fumes *= (dim*(1-film*.94))[:,None]
    rgb[i] = fumes + (c["steam"]*film[:,None]*.31+c["skin"]*rim[:,None])*heat
    rgb *= min(1.,3.5*f.energy)
