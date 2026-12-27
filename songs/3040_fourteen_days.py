"""Halcyon days. A straw nest rocks on a narrow pewter sea between two arrested
breakers. Grimm's syllables split the three eggs, one seam at a time. The sea
caves in at the drop and kingfisher wings unfold from the wreck, climbing both
front posts. The next clutch dives from above and skims the water in formation."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Halcyon (feat. Grimm)", "artist": "Hybrid Minds", "bpm": 175.0, "seconds": 341}
SWATCHES = {"reed": "#ffac35", "pearl": "#fff0cf", "sea": "#008e77",
            "foam": "#83ffe1", "wing": "#1853ff", "sky": "#24cfff", "tin": "#57849a"}
KNOBS = {"wingspan": Knob(1., .55, 1.55), "swell": Knob(1., .45, 1.5)}
PADS = {"hatch": Pad("fire", "sky"), "dive": Pad("hold", "wing")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    sides = cube.rails & (np.abs(z)<np.abs(x))
    # Either half of a face unrolls from 0 at the nest to 2 overhead.
    i = np.flatnonzero(~sides & ((z>0) | ((z<-.95) & cube.posts)))
    run = np.where(cube.posts, 1+.5*y, np.where(y<0, .5*abs(x), 2-.5*abs(x)))
    run[cube.corners] = np.where(y[cube.corners]>0, 1.5, .5)
    lane = np.zeros(cube.n, np.float32)
    for r in cube.runs:
        lane[r] = cube.rng.random()
    j = np.flatnonzero(sides)
    return dict(score=Score(), hero=Hero("voice",280,930), i=i, u=run[i], side=np.sign(x[i]),
                rear=z[i]<0, lane=lane[i], grain=cube.rng.random(len(i)).astype(np.float32),
                j=j, deep=(1-z[j])*.5, high=y[j]>0, left=x[j]<0,
                time=0., kick=8., slap=8., sing=8., launch=99., start=0, egg=0,
                pitch=.4, rock=0., gust=1, brood=0)


def band(d, r):
    return np.clip((r-np.abs(d))*62+.5,0,1)


def render(f, rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",280,930), kick=8., slap=8., sing=8., launch=99.,
                 egg=0, rock=0., time=0., start=0, brood=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    if s.drop or f.pad["hatch"].pressed:
        v.update(launch=0.,start=e.beats,brood=s.drops)
        if f.track and f.track.phrase and s.drop:
            v["brood"] = sum(q.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,q in enumerate(f.track.phrases) if q.time <= f.track.elapsed+.1)
    else:
        v["launch"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if e.snap:
        v["gust"] *= -1
    if h.note:
        v.update(egg=(v["egg"]+1)%3, sing=0., pitch=h.pitch)
    else:
        v["sing"] += b
    v["rock"] += b*(.22+.73*h.level)
    a,k,r = v["launch"],v["kick"],v["slap"]
    n = e.beats-v["start"]
    second = v["brood"]>=2
    flight = max(min(1.,max(0.,(12-a)/3)), s.storm if v["brood"] else 0.)
    quiet = f.track and f.track.phrase and f.track.phrase.kind in ("intro","bridge","break")
    drive = max(s.drive*(.24 if quiet else 1.),flight)
    note = np.exp(-v["sing"]/.55)
    i,u,side,rear,lane = (v[q] for q in ("i","u","side","rear","lane"))
    face = np.where(rear,.02+.27*drive,1.).astype(np.float32)
    sea = np.zeros((3,len(i)),np.float32)
    def paint(v,tone):
        for ch in range(3):
            sea[ch] += v*tone[ch]
    # The two frozen lips throw themselves towards the nest. After impact,
    # each bass surge rolls a new curl up behind the previous one.
    mode = (s.scene+int(second))%4
    lean = side*(.03,.21,-.14,.29)[mode]*np.sin(.75*t)*drive
    swell = f.knob["swell"]
    crest = 1.27+.10*lane + lean + drive*(.34*e.rumble-.27+.11*np.sin(t*1.57+rear*2))
    if a<3:
        crest = .09+1.36*abs(1-min(2.,a*.79))**1.4 + .075*lane
    thick = (.22+.08*drive+.075*e.rumble*drive+.2*(a<9))*swell
    depth = crest-u
    wall = np.clip((depth+.02)*30,0,1)*np.clip((thick-depth)*22,0,1)
    scallop = .76+.24*np.sin(depth*27+lane*5-drive*t*2.3)
    paint((wall*scallop*(.73+.58*drive)),c["sea"])
    edge = band(depth,.033+.033*drive)*(.47+.53*v["grain"])
    paint((edge*(.61+.32*drive)),c["foam"])
    # Kick lifts the keel, snare tears off a spout on alternate sides.
    surge = band(u-(.23+min(k,1.2)*.89), .095+.046*e.rumble)*max(0.,1-k/.99)
    paint((surge*(.24+.87*drive)),c["sky"])
    plume = band(u-(1.23+.76*min(1.,r)+.21*lane),.12)*(side==v["gust"])*max(0.,1-r)
    paint((plume*(.29+.65*drive)),c["foam"])
    # A thin unbroken waterline and woven straw. The seams separate on the voice.
    still = 1-min(1.,flight*1.45)
    offset = .092*np.sin(v["rock"])*side
    basket = u-offset
    paint(((u<.43)*(lane<.33)*.47*still),c["tin"])
    straw = band(basket,.224)*(.08+.82*np.sin(27*basket+lane*3+v["rock"])**2)
    paint((straw*still),c["reed"])
    seam = (basket*side-(v["egg"]-1)*.139)
    split = band(abs(seam)-.042*(1-note),.019+.021*h.level)
    sea *= (1-band(seam,.073)*still)
    paint((split*still*(.78+note)),c["pearl"])
    # Flight in the front plane. Every call fans three distinct primary feathers.
    # Across eight bars they bank together, cross, skim low and wheel overhead.
    if flight>.04 or f.pad["dive"].held:
        phase = t*(.79 if n//8%2 else 1.57)
        beat = np.sin(phase+side*(1.3 if n//16%2 else .0)+rear*1.7)
        height = (.92,1.25,.57,1.54)[mode]+beat*(.38,.51,.34,.28)[mode]
        height += side*(v["pitch"]-.5)*.55 + .19*note
        if a<6:
            height = .16+1.62*np.sin(min(1.,a/6)*np.pi*.75)+.09*side*np.sin(3*a)
        if second or f.pad["dive"].held:
            height = 2-height
        gap = u-height
        spread = f.knob["wingspan"]*(.10+.073*note+.05*h.level)
        feathers = np.maximum(band(gap+spread,.042),band(gap+2*spread,.033))
        strength = max(flight,float(f.pad["dive"].held))
        sea *= (1-.85*band(gap+spread,spread+.09)*strength)
        paint((feathers*strength),c["wing"])
        paint((band(gap,.076+.036*note)*strength*(.8+.47*h.level)),c["sky"])
        paint((band(gap-.028,.026)*strength*(.44+note)),c["pearl"])
    rgb[i] = (sea*face).T
    # Reflections towards the back. Kick displaces the surface in rings,
    # hats break it into glints, the snare pours over the upper side rails.
    j,d,high = v["j"],v["deep"],v["high"]
    water = band(d-.35-.12*np.sin(.48*t),.14+.05*e.rumble)*(~high)
    ripple = .52+.48*np.cos(d*29-2.2*t+v["left"]*2)**2
    rgb[j] += (water*ripple*(.43+.55*drive))[:,None]*c["tin"]
    rgb[j] += (band(d-min(1.,k),.16)*(~high)*max(0.,1-k)*drive)[:,None]*c["sky"]
    spray = band(d-.16-r*.8,.15)*max(0.,1-r)*high
    rgb[j] += (spray*drive)[:,None]*c["foam"]
    rgb[j] += (high*band(np.sin(25*d+v["left"]*2),.36)*e.air*drive)[:,None]*c["pearl"]
    if a<10:
        rgb[j] += (band(d-.4-.17*np.sin(a*2),.26)*(high==second)*min(1.,10-a))[:,None]*c["wing"]
    rgb *= (min(1.,.25+f.energy*3)*s.light*(.28+.72*min(1.,max(0.,s.togo/8))))
