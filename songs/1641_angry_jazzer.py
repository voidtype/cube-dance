"""An angry trombonist. One gold U slides along the lintel, pulling short
on high notes and overshooting on low ones. A plum bell opens at the snare.
The slide comes off at the drop, bangs down the post and bounces on the floor.
The band plays on, passing it from hand to hand. The last solo throws two."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fred V - Angry Jazzer", "artist": "", "bpm": 174.0, "seconds": 150}
SWATCHES = {"brass": "#ffbd05", "polish": "#fffaa1", "plum": "#b009ff", "lip": "#ff39ad"}
KNOBS = {"reach": Knob(1, .55, 1.5), "bell": Knob(1, .6, 1.45)}
PADS = {"fling": Pad("fire", "brass"), "mute": Pad("hold", "lip")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)/1.3
    front = np.flatnonzero(z>.78)
    u,v = x[front],y[front]
    # Distance in edges round the audience face, starting above the bell.
    scale = np.maximum(abs(u),abs(v))
    u,v = u/scale, v/scale
    d = np.where(v>=abs(u),1+u,np.where(u>=abs(v),3-v,np.where(-v>=abs(u),5-u,7+v)))/2
    rim = np.minimum(abs(x[front]),abs(y[front]))
    tubes = ((scale>.935) == (z[front]>.935)) | (rim>.79)
    bells = [np.linalg.norm(cube.xyz-cube.corner_xyz[k],axis=1).astype(np.float32)/2.6 for k in (3,7,5,1)]
    feet = np.flatnonzero((y<-.78) & ~cube.posts)
    side = np.flatnonzero(cube.posts)
    return dict(score=Score(), hero=Hero("lead", 325, 865), face=(front,d,tubes),
                bells=bells, feet=(feet,x[feet],z[feet]), side=(side,x[side],y[side],z[side]),
                pitch=.45, target=.64, slide=.64, speed=0., note=9., flight=99.,
                kick=9., slap=9., start=0, hand=0, thrown=False, twin=False, pulse=0., clock=0.)


def draw(rgb, idx, color, amount):
    j = np.flatnonzero(amount>.01)
    rgb[idx[j]] += color*amount[j,None]


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("lead",325,865), note=9., flight=99., kick=9., slap=9.,
                 speed=0., start=0, hand=0, thrown=False, twin=False, pulse=0.)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    w["clock"] += b
    w["note"] += b
    w["flight"] += b
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+b
    w["slap"] = 0. if e.snap else w["slap"]+b
    if s.drop:
        w.update(start=e.beats, thrown=True, twin=s.drops>1, hand=0)
        if f.track and f.track.phrase:
            w["twin"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)>1
    n = e.beats-w["start"]
    if s.drop or f.pad["fling"].pressed or (w["thrown"] and e.beat and n%32==24 and s.drive>.65):
        w["flight"] = 0.
    if w["flight"]>7 and n%8==0 and e.beat and w["thrown"]:
        w["hand"] = (w["hand"]+1)%4
    age = w["flight"]
    flying = age<7
    wide = max(0.,min(1.,(10-age)/2))
    intro = f.track and f.track.phrase and f.track.phrase.kind=="intro"
    go = max(wide,s.drive*(.23 if intro else 1.))
    # The brass always plays the pitch. The little spring in the player's
    # arm gives each attack a kick, even on two notes of the same pitch.
    if h.note or (h.on and abs(h.pitch-w["pitch"])>.16 and w["note"]>.29):
        w.update(note=0.,pitch=h.pitch,target=1.04-.84*h.pitch)
        w["speed"] += 1.9 if h.pitch<.58 else -1.5
    target = w["target"] if h.on or w["note"]<1.35 else .33+.17*np.sin(w["clock"]*.68)
    for _ in range(3):
        dt = min(.035,b/3)
        w["speed"] += dt*(78*(target-w["slide"])-10*w["speed"])
        w["slide"] += dt*w["speed"]
    accent = max(np.exp(-w["note"]/.58),h.level)
    length = max(.24,min(1.17,w["slide"]*f.knob["reach"]))
    if f.pad["mute"].held:
        length *= .6
    kick,slap = w["kick"],w["slap"]
    w["pulse"] += (e.rumble-w["pulse"])*(1-np.exp(-b*8))
    low = w["pulse"]
    # Bass pushes the curved return pipe out along the floor and round
    # both far corners. The bass drum stamps two gold heels into the bend.
    i,x,z = w["feet"]
    u = np.where(z>.78, abs(x), np.where(z<-.78,3.9-abs(x),1.95-z))
    if n//16%2:
        u = np.where(u<1,1-u,u-1)
    bend = .23+1.14*low+.69*wide
    draw(rgb,i,c["plum"], ((u<bend)&(u>.35*bend)) *(.24+.47*low+.23*wide)*(.24+.76*go))
    draw(rgb,i,c["lip"], (abs(u-bend)<.095)*go*.89)
    if kick<.95:
        heel = abs(u-(.12+1.89*kick))<.32
        draw(rgb,i,c["brass"],heel*(1-kick)*(.32+.7*go))
    i,x,y,z = w["side"]
    # Spring-loaded keys on opposite sides. Bass works the stops and
    # kick hammers the lower one down to the heel.
    keys = y+.36*np.sign(x)*(1 if n//8%2 else -1)-.28*low
    back = np.where(z>0,1.,.36*(x>0))
    draw(rgb,i,c["plum"], (abs(keys)<.11+.165*low)*go*back*.73)
    if kick<1.1:
        draw(rgb,i,c["lip"], (abs(y+.84-.98*np.exp(-5*kick))<.29)*back*(1-kick*.86)*go)
    # Bell flares in three directions, with a hollow mouth and a pink rim.
    bell = w["hand"]
    if flying:
        bell = 0 if age<1.7 else 2
    flare = max(0.,1-slap/1.24)
    size = (.145+.17*accent+.29*flare+.18*wide)*f.knob["bell"]
    if f.pad["mute"].held:
        size = .11
    for j in ([bell,bell^1] if wide else [bell]):
        r = w["bells"][j]
        body = (r<size)&(r>.043)
        rgb[body] += c["plum"]*(.41+.37*accent+.18*wide)
        rgb[abs(r-size)<.057] += c["lip"]*(.44+.47*flare)
        if slap<.92:
            rgb[abs(r-.13-.93*slap)<.098] += c["lip"]*(1-slap)*(.54+.59*go)
    rgb *= s.light*(.22+.78*max(0.,min(1.,s.togo/8)))
    # Pull two polished tubes round a square, capped with a solid crook.
    i,d,tubes = w["face"]
    hand = w["hand"]
    start,way = hand,(1,1,1,1)[hand]
    if flying:
        start,way = 0,1
        if age<1:
            tip = 1.02+.46*age
        elif age<2:
            tip = 1.48+.57*(age-1)**2
        else:
            t = age-2
            tip = 2.05+.18*t-.48*abs(np.sin(t*np.pi*.91))*np.exp(-.48*t)
        length = .49+.27*length
    else:
        tip = length
    for copy in range(2 if w["twin"] and (flying or n//8%2) else 1):
        path = (way*(d-start) if not copy else 1-d)%4
        lag = tip-path
        bar = (lag>=0)&(lag<length)
        crook = abs(lag)<.085+.048*accent
        lit = (bar&tubes)|crook
        rgb[i[bar|crook]] *= .065
        draw(rgb,i,c["brass"],lit*(.71+.43*accent+.21*wide)*s.hero_light)
        draw(rgb,i,c["polish"],crook*(.51+.58*accent)*s.hero_light)
        if flying:
            draw(rgb,i,c["brass"], (lag>length)*(lag<length+.55)*(.55-(lag-length))*.77*s.hero_light)
    rgb *= min(1.,.13+3.2*f.energy)
