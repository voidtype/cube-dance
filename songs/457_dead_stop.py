"""An ice bar lowers a notch at a time above a line of red heads. They crouch,
then flatten into sparks under the first kick. In the break the bar hangs by its
ends. When the drums return, kick and snare throw the press between the stops,
the growl pulls its red teeth open and on the return two jaws close in opposition."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dead Limit - Simula Remix", "artist": "Noisia/The Upbeats/Simula",
        "bpm": 175.0, "seconds": 301}
SWATCHES = {"bar": "#cefcff", "steel": "#457196", "blood": "#bc0011",
            "hot": "#ff1911", "spark": "#ffb782"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # Two tracks bent over the nearest top and bottom beams. Their tips
    # meet at the middle of each beam when the ram reaches its stop.
    frame = np.flatnonzero(z>.80)
    track = np.where(abs(y)>abs(x), np.sign(y)*(2-abs(x)), y)[frame]
    columns = np.flatnonzero(g.post)
    soles = np.flatnonzero((y<-.8) & (z<.8))
    roof = np.flatnonzero((y>.8) & (z<.8))
    return dict(hero=Hero('bass', 48, 245), score=Score(), frame=frame,
                track=track, side=np.sign(x[frame]),
                columns=columns, y=y[columns], front=z[columns]>0,
                skew=np.sign(x[columns]*z[columns]), soles=soles, roof=roof,
                under=(1-z[soles])+.74*(1-abs(x[soles])),
                over=(1-z[roof])+.74*(1-abs(x[roof])), sparks=g.grain[soles],
                clock=0., kick=9., snap=9.,
                ram=1., target=1., velocity=0., grind=0., pressure=0., bite=9., hits=0)


def put(rgb, ids, tone, value):
    for j in range(3):
        rgb[ids,j] += value*tone[j]


def render(f, rgb):
    t,c = f.state,f.colour
    h = t['hero']
    s = t['score'].follow(f,h)
    e,db = s.ear,f.dt/s.span
    if f.discontinuity or s.drop:
        t.update(clock=0., kick=9., snap=9., ram=-.98 if s.drop else 1., target=-1. if s.drop else 1.,
                 velocity=0., grind=0., pressure=0., bite=9., hits=0)
    for k in ('clock','kick','snap','bite'):
        t[k] += db
    crush = np.clip((12-s.since)/3,0,1)
    go = max(crush,s.drive,.67*e.drive)
    block = int(t['clock']//8)
    tilt = block%2
    style = (block//4 + max(0,s.drops-1))%3
    pair = s.drops>=2 and block%4!=3 or (style==2 and block%4>=2)
    t['pressure'] += (min(1.,.67*e.rumble+.58*h.level)-t['pressure'])*(1-np.exp(-db*6))
    low = t['pressure']
    if h.note:
        t['bite'] = 0.
    bite = np.exp(-t['bite']*3.7)
    if e.snap and t['snap']>.78:
        t['snap'] = 0.
        t['target'] = .96
    if e.kick or s.drop:
        t['kick'] = 0.
        t['target'] = -.98
        t['hits'] += 1
    # A damped drive, with a hard physical stop. Half-time blows still get a
    # return stroke when there's no snare between kicks.
    if t['kick'] > .56 and t['target'] < 0:
        t['target'] = .89
    depth = max(crush,min(1.,s.storm*1.6),.54*go) if s.drops else .38*go
    notch = 1.-.24*(block%8) if s.togo>16 else -.86+.24*int(max(0.,s.togo)/4)
    if s.calm>5 and s.togo>16:
        notch = .64+.28*np.cos(t['clock']*.36)
    aim = notch*(1-depth) + depth*t['target']
    dt = min(.13,db)
    t['velocity'] = (t['velocity'] + (aim-t['ram'])*dt*143)*np.exp(-dt*10)
    t['ram'] = np.clip(t['ram']+t['velocity']*dt,-1.,1.)
    ram = t['ram']
    t['grind'] += db * (.12+.36*h.pitch+.21*bite) * (1 if block%4<2 else -1)
    phase = t['grind']
    spread = (.26 if tilt else .0)*np.sin(phase*4)*go
    # The bass opens a set of serrated jaws on the uprights. In the
    # breakdown their teeth shrink to dots ducking just under the bar.
    y = t['y']
    at = ram+spread*t['skew']
    rake = (at-y)*1.48 + phase*t['skew']
    tooth = abs(rake-np.floor(rake+.5))
    extent = .48 + go*(.68+low*1.12)
    alive = min(1.,3.2*f.energy)
    under = ((at-y > .11) & (at-y < extent))
    if s.drops and go>.4:
        under |= (abs(y-at) < .61+low*.88) | ((abs(y)> .54)&(low>.46))
    serrated = (tooth < .13+go*(.128+.088*low)) & under
    pressure = (.42+.58*t['front'])*(.52+.41*low+.32*bite)
    put(rgb,t['columns'], c['hot'], serrated*pressure)
    # The upper die leaves a red impression behind it. As the ram goes
    # down that impression splits and peels back along the side beams.
    if go>.2:
        peel = t['over']-.67*(1-ram)
        marks = (abs(peel)<.40+.15*low) & (abs(peel)>.09)
        put(rgb,t['roof'],c['blood'], marks*go*(.35+.34*low))
    # The blows race in opposite directions through the depth of the frame.
    sole = t['under']-2.75*t['kick']
    roof = 2.42-t['over']-3.22*t['snap']
    put(rgb,t['soles'],c['blood'],(abs(sole)<.58+.29*low)*go)
    put(rgb,t['soles'],c['spark'],((abs(sole)<.30)&(t['sparks']>.51))*go)
    put(rgb,t['roof'],c['steel'], (abs(roof)<.48+.18*crush)*go)
    # Compression waves meet along the front beams. In the gaps the crowd
    # can see individual heads sink and rise to the sound of the bass.
    d = t['track']
    across = np.maximum(abs(d)-1.,0.)
    foot = d<-.99
    head = d>.99
    beads = abs((across*3.8+phase)%1-.5)<.19+.125*low
    burn = np.clip(1.2-t['kick'],0,1)
    cut = np.clip(1.1-t['snap'],0,1)
    fire = abs(across-1.57*t['kick'])<.37
    frost = abs(1-across-1.9*t['snap'])<.31
    put(rgb,t['frame'],c['blood'],foot*beads*(.57+.45*low+.28*crush))
    put(rgb,t['frame'],c['hot'],foot*fire*go*(.62+.38*burn))
    put(rgb,t['frame'],c['bar'],head*frost*go*(.32+.24*cut))
    if go>.15:
        # Hot flecks gather opposite the active jaw. The lead opens the
        # gaps between them, leaving the clap a clear run down the middle.
        fragments = ((head & (ram<.2)) | (foot & (ram>-.2))) & ~beads
        put(rgb,t['frame'],c['hot'],fragments*go*(.23+.36*low)*(.5+.5*h.pitch))
        vents = (head if (block//2)%2 else foot) & (abs(across-.85*h.pitch)<.14+.22*bite)
        put(rgb,t['frame'],c['hot'],vents*go*(.47+.50*h.level))
    dim = min(1.,.23+.096*s.togo)
    rgb *= s.light*alive*dim
    # At either stop the ends fold along the rails until the two tips meet.
    piston = np.clip(ram+spread*t['side'],-1,1)
    extra = np.clip((abs(piston)-.68)*3.25,0,1)
    gap = np.maximum(abs(d-piston)-extra*((d*piston>0)&(abs(d)>1)),0)
    if pair and depth>.48:
        gap = np.minimum(gap,abs(d+piston*.77))
    width = .14+.14*go+.10*crush+.07*bite
    housing = (gap<width+.19) & (gap>width+.075)
    line = gap<width
    # A clean black gasket around each jaw separates it from the red teeth.
    rgb[t['frame']] *= np.where(gap<width+.075,.04,1.)[:,None]
    light = s.hero_light*alive*(.35+.65*dim)
    put(rgb,t['frame'],c['steel'],housing*light*(.38+.32*go))
    put(rgb,t['frame'],c['bar'],line*light*(.59+.14*go+.10*crush))
