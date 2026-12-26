"""A steel pocket organ across the lintel. A green stylus slides with the acid line,
trailing a black cord and a smear of charge. The kick drives copper plungers in from
below, the clap bites teeth out of the sides and the hats click two contacts together.
At the drop the pen skates past the last key and plays the posts and floor. On the
return a second nib writes the inverse of the first, like two channels on a scope."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "1800ANALOGACID", "artist": "SUAHN", "bpm": 120.0, "seconds": 148}
SWATCHES = {"steel": "#79bfd6", "tip": "#edffac", "acid": "#38ff00",
            "copper": "#ff5107", "contact": "#ffe19c", "oxide": "#0f8778"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    front = np.flatnonzero(z>.79)
    # Lintel centre = 0, right post = 1, floor = 2, left post = 3.
    u = np.where(abs(x)<abs(y), np.where(y>0, .5*x, 2-.5*x),
                 np.where(x>0, 1-.5*y, 3+.5*y))[front]
    k = np.floor(12*u+.5)
    key = (abs(12*u-k)<.314)
    posts = np.flatnonzero(g.post)
    base = np.flatnonzero((y<-.8) & (z<.8))
    high = np.flatnonzero((y>.8) & (z<.8))
    return dict(score=Score(), hero=Hero('lead', 270, 1220), filter=Hero('bass', 58, 420),
                front=front, u=u, key=key, slot=np.floor(u*96).astype(int)%384,
                rail=np.minimum(abs(u-2), np.minimum(abs(u), abs(4-u))),
                posts=posts, postY=y[posts], left=x[posts]<0, far=z[posts]<0,
                base=base, piston=(1-z[base])*.5+.48*(1-abs(x[base])), bank=x[base]>0,
                high=high, switch=abs(x[high])+.58*(1-z[high]), trace=np.zeros(384, np.float32),
                tick=0., position=0., target=0., pole=1, stroke=0, hand=0, kick=5., snap=5., hat=9.,
                air=0., sub=0., count=0, last=0.)


def write(rgb, ids, col, amount):
    for i in range(3):
        rgb[ids,i] += col[i]*amount


def render(f, rgb):
    t,c = f.state,f.colour
    h = t['hero']
    s = t['score'].follow(f,h)
    e, db = s.ear, f.dt/s.span
    filt = t['filter'].hear(f.audio,e,f.dt,s.span)
    if f.discontinuity or s.drop:
        t.update(tick=0., position=0., target=0., pole=1, stroke=0, hand=0, kick=5., snap=5.,
                 hat=9., air=0., sub=0., count=0, last=0.)
        t['trace'].fill(0)
    for name in ('tick','kick','snap','hat','last'):
        t[name] += db
    if e.kick or s.drop:
        t['kick'] = 0.
        t['count'] += 1
    if e.snap and t['snap'] > .72:
        t['snap'] = 0.
        t['hand'] ^= 1
    # Distinguish a bright off-beat from the attack of the kick.
    if t['hat'] > .32 and t['kick'] > .22 and e.air > max(.065,t['air']*1.17):
        t['hat'] = 0.
    t['air'] += (e.air-t['air'])*(1-np.exp(-db*5))
    t['sub'] += (min(1.,.75*e.rumble+.61*filt.level)-t['sub'])*(1-np.exp(-db*10))
    bass = t['sub']
    bell = np.clip((11-s.since)/3,0,1)
    go = max(s.drive, .7*e.drive, bell)
    block = int(t['tick']//8)
    mode = (block//4 + s.drops) % 3
    flip = block%2
    free = s.drops and (go>.37 or s.storm>.62) and s.togo>8
    dual = s.drops >= 2 and free and block%4 != 2
    # Read both the resonant peak and filter opening. Portamento is continuous,
    # with a new destination on each attack. On a long note follow the bend.
    pitch = min(1., .73*h.pitch + .39*filt.pitch)
    if h.note or (filt.note and t['last'] > .38 and not h.on) or s.drop:
        t['stroke'] += 1
        t['last'] = 0.
        if free:
            stride = (1, 1, -1, 2) if mode == 1 else (1, -1, 1, 1) if mode == 2 else (1, 2, -1, -1)
            t['pole'] = stride[(t['stroke']-1)%4] * (-1 if flip else 1)
            t['target'] += t['pole']
    if not free:
        t['target'] = 0.
    offset = (pitch-.44)*.78 + .055*np.sin(4*t['tick'])*h.shine
    aim = t['target'] + (offset if block%4<2 else -offset)
    before = t['position']
    if not free and abs(before)>2:
        before -= 4*round(before/4)
    t['position'] = pos = before + np.clip((aim-before)*(1-np.exp(-db*7)), -3.8*db, 3.8*db)
    trace = t['trace']
    trace *= np.exp(-db/(.31+.24*go))
    i,j = sorted((int(before*96), int(pos*96)))
    trace[np.arange(i-3,j+4)%384] = .73+.27*h.level
    # Keybed grows around the frame in banks. Every second bank mutes on the reply.
    u = t['u']
    bed = (u<.47) if not free else (t['rail'] < .46 if block%4 < 2 else t['rail'] > .54)
    if free and (bell or mode==2):
        bed = (t['rail'] < .45) | (t['rail']>.62)
    d = (u-pos+2)%4 - 2
    cord = (d*np.sign(pos-before+.00001)<0) & (abs(d)<.42)
    steel = t['key'] & bed & ~cord
    write(rgb,t['front'],c['steel'],steel*(.22+.20*go+.23*bell))
    # Each side is a row of opposed bass contacts. Open them to different lengths.
    y = t['postY']
    swap = t['left'] ^ bool(flip)
    comb = abs((y+.10)*2.5 - np.rint((y+.10)*2.5))
    top = np.where(swap,-y,y) if mode != 2 else abs(y)*2-1
    teeth = (top < - .63+1.36*bass+.36*bell) & (comb<.265)
    write(rgb,t['posts'],c['oxide'], teeth * (.33+.53*bass)*go)
    hand = t['left'] == bool(t['hand'])
    cut = abs(top - (1.18-2.72*t['snap']+.41*hand)) < .295
    cut &= (~t['far']) | hand
    write(rgb,t['posts'],c['contact'],cut*go*(.29+.39*hand))
    p = t['piston']
    active = (t['bank'] == bool(t['count']%2)) if block%4 < 2 else (p<1.5)
    plunge = abs(p-(1.36-1.8*t['kick']))
    write(rgb,t['base'],c['copper'], (plunge<.265+.14*bell)*(.25+.49*active)*go)
    # Each kick punches the bottom keyboard in from both ends.
    floor = abs(u-2)
    write(rgb,t['front'],c['copper'], ((floor<.49)&(floor> .42-.31*e.thump-.10*bell))*(.75*go))
    latch = abs(t['switch']-(1.81 if flip else .86))
    write(rgb,t['high'],c['steel'], (abs(latch-.79*min(t['hat'],1.))<.18)
          *min(1.,3*e.air+np.exp(-6*t['hat']))*go)
    alive = min(1.,f.energy*3)
    dim = min(1.,.22+.098*s.togo)
    rgb *= s.light*alive*dim*(1-.23*h.level)
    # Restore the black lead under the current stroke, then burn the tip into the keys.
    trail = trace[t['slot']]
    gap = abs(d)
    if dual:
        gap = np.minimum(gap,abs((u+pos)%4-2))
        trail = np.maximum(trail,trace[(192-t['slot'])%384])
    bright = s.hero_light*alive*(.48+.52*dim)
    size = .075+.052*h.level+.043*bell
    rgb[t['front']] *= np.where(gap<size+.05,.04,np.where(cord,.16,1.))[:,None]
    write(rgb,t['front'],c['acid'],np.maximum(trail,(gap<size)*1.24)*bright)
    write(rgb,t['front'],c['tip'],(gap<size*.44)*bright*(.65+.47*h.level))
