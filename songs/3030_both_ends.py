"""Wasted Youth. Two little flames eat through one ivory candle from
opposite ends. Cat's voice pulls them high and shakes loose hanging drops
of wax. At the chorus the two tips kiss white and the whole candle goes
up in lilac smoke. The next time the smoke knots, then unravels backwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wasted Youth", "artist": "goddard., Cat Burns", "bpm": 174., "seconds": 147}
SWATCHES = {"wax": "#ffdfad", "gold": "#ff7400", "heart": "#fffdf2",
            "haze": "#6720ef", "lilac": "#ad58ff", "pearl": "#edbaff"}
KNOBS = {"Flame": Knob(1., .4, 1.7), "Curl": Knob(1., .2, 1.8)}
PADS = {"Blow out": Pad("fire","lilac"), "Relight": Pad("hold","gold")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Distance from the centre of the candle round either side of the frame.
    a = abs(x)
    u = np.where(y>a,a,np.where(-y>a,4-a,2-y))
    roof = np.flatnonzero((z>.75)&(y>.75))
    wax = np.flatnonzero((z>.75)&(a>.75)&(y>-.77))
    hoop = np.flatnonzero(abs(z)>.755)
    depth = np.flatnonzero(cube.rails & (a>.76) & (abs(z)<.755))
    edge = np.maximum(a,abs(y))
    return dict(score=Score(), hero=Hero("voice",300,1020), roof=roof, x=x[roof],
                ridge=y[roof]>.9, wax=wax, down=1-y[wax], bank=np.sign(x[wax]),
                bead=a[wax]>.88, hoop=hoop, q=u[hoop], hand=np.sign(x[hoop]),
                strand=(edge[hoop]>.88)*.26+(abs(z[hoop])>.89)*.14, near=z[hoop]>0,
                depth=depth, z=z[depth], upper=y[depth]>0, sign=np.sign(x[depth]),
                clock=0., drift=0., left=.86, voice=9., pitch=.4, blow=99., hit=9., clap=9.,
                side=1, breath=1, low=0., fall=[], start=0, verse=0, smoke=0.)


def add(rgb,i,tone,gain):
    j = np.flatnonzero(gain>.008)
    rgb[i[j]] += tone*gain[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,1020),fall=[],left=.86,voice=9.,blow=99.,hit=9.,
                 clap=9.,start=0,verse=0,smoke=0.,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,verse=s.drops)
        if f.track and f.track.phrase:
            v["verse"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span) or s.drops
    v["blow"] = 0. if s.drop or f.pad["Blow out"].pressed else v["blow"]+b
    age = v["blow"]
    if age==0:
        v.update(left=.03,drift=0.,smoke=1.,fall=[])
    second = v["verse"]>1
    n = e.beats-v["start"]
    act = (s.scene+2*second)%4
    flip = n//8%2
    v["clock"] += b
    t = v["clock"]
    v["voice"] += b
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    k,snap = v["hit"],v["clap"]
    if e.snap:
        v["side"] *= -1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["voice"]>.32):
        v.update(voice=0.,pitch=h.pitch,breath=-v["breath"])
    burst = max(np.exp(-v["voice"]/.47),h.level)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    bass = v["low"]
    full = min(1.,max(0.,(11-age)/3))
    go = max(full,s.drive)
    relight = f.pad["Relight"].held or s.togo<32 or (f.track and f.track.phrase and f.track.phrase.kind!="chorus")
    want = 0. if f.pad["Relight"].held else max(full,float(bool(v["verse"]) and not relight and s.calm<6))
    v["smoke"] += (want-v["smoke"])*(1-np.exp(-b/.87))
    smoke = v["smoke"]
    candle = 1-smoke
    if candle>.3:
        if s.togo<32:
            goal = .025+.77*(max(0.,s.togo)/32)**.84
            v["left"] += (goal-v["left"])*(1-np.exp(-b/.65))
        elif v["left"]<.15 or f.pad["Relight"].held:
            v["left"] = .86
        else:
            v["left"] = max(.34,v["left"]-b*(.0019+.005*h.level))
    # The bass rocks the pools of molten wax under the two wicks.
    # Their threads snap at different heights, leaving a bead in free fall.
    if (e.kick or e.snap or h.note) and candle>.22:
        v["fall"] = v["fall"][-3:]+[[0.,v["side"] if e.snap else v["breath"],.49+.32*bass]]
    i,d = v["wax"],v["down"]
    for bead in v["fall"]:
        bead[0] += b
        a,side,rate = bead
        pos = .12+rate*a*a
        gap = pos-d
        show = (v["bank"]==side)*max(0.,min(1.,(1.78-pos)*2))*candle
        add(rgb,i,c["wax"],(abs(gap)<.081)*show*.87)
        add(rgb,i,c["gold"],(gap>.085)*(gap<.47)*v["bead"]*show*.42)
    v["fall"] = [drop for drop in v["fall"] if drop[0]<1.85]
    add(rgb,i,c["gold"],(d<.19+.44*bass+.33*e.thump)*v["bead"]*candle*(.32+.54*go))

    # Three continuous filaments curl at different depths on the truss.
    # High notes pull one of them tight, low notes let the curls billow.
    i,u,hand = v["hoop"],v["q"],v["hand"]
    lane = v["strand"]
    near = v["near"]
    v["drift"] += b*(.22+.32*go+.18*bass)*(-1 if second ^ f.reverse else 1)
    drift = v["drift"]
    wind = v["side"]*.25*e.crack
    breath = hand*(.13+.29*burst)*np.sin(1.6*t+u*1.38)
    phase = (u if act!=1 else abs(u-1.84))*(.68+.12*(n//16%2))
    knot = 1. if act==2 else hand
    bend = np.sin(3.8*u+2.2*t*knot+lane*5)
    p = phase-drift + lane + (breath+wind*hand+.14*bend)*f.knob["Curl"]
    if act==3:
        p += hand*drift*.65
    r = abs(p-np.rint(p))
    fog = np.where(near,1.,.39*(hand==(1 if flip else -1)))
    power = smoke*(.64+.27*go+.33*full)
    add(rgb,i,c["haze"],(r<.192+.091*bass)*fog*power)
    add(rgb,i,c["lilac"],(r<.083+.03*full)*fog*power*(.63+.47*burst))
    # A kick scoops up a rolling skirt of smoke, the snare tears away
    # the outside edge. On the next eight they change ends.
    swell = abs((u if flip else 4-u)-k*3.25-.32-lane)
    add(rgb,i,c["haze"],(swell<.46)*go*fog*max(0.,1-k*.75))
    add(rgb,i,c["pearl"],(swell<.076)*go*fog*max(0.,.83-k*.56))
    fray = abs(u-1.02-1.86*snap+lane-.19*bend)
    add(rgb,i,c["lilac"],(fray<.37)*(hand==v["side"])*fog*go*max(0.,1.2-snap))
    # When the two flames go out, the bass catches in both rear posts
    # at the height of the last note, leaving a violet afterimage.
    echo = abs(u-(1.26+1.39*v["pitch"])+.3*hand*np.sin(t))
    add(rgb,i,c["haze"],(~near)*(echo<.17+.37*bass)*smoke*.57)
    # The leading curl crosses the corners and trails away behind the DJ.
    j,z = v["depth"],v["z"]
    wisp = z+.34*v["sign"]+np.sin(1.3*t+v["upper"]*2.6)
    add(rgb,j,c["haze"],(abs(wisp)<.32)*power)
    add(rgb,j,c["pearl"],(abs(wisp)<.072)*e.air*power)
    if full:
        lag = u-2.4*age if not second else abs(u-2)-1.36*age
        add(rgb,i,c["pearl"],(abs(lag)<.31)*near*full)
        add(rgb,i,c["lilac"],(abs(lag+.49)<.33)*fog*full)
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    # Vocal line in the smoke, pinned to a new height with each syllable.
    voice = abs(u-(.64+2.35*(1-v["pitch"]))-.26*bend)
    add(rgb,i,c["pearl"],(voice<.19+.18*burst)*(hand==v["breath"])*near*burst*smoke)
    # Leave a dark notch between the wax and each moving tongue of fire.
    i,x = v["roof"],v["x"]
    length = v["left"]
    end = abs(x)-length
    lick = (.11+.18*burst+.08*e.thump+.04*np.sin(4*t+np.sign(x)))*f.knob["Flame"]
    flame = (end>-.065) & (end<lick) & (v["ridge"] | (end<lick*.55))
    body = (end<-.10) & (v["ridge"] | (abs(x)<length*.65))
    add(rgb,i,c["wax"],body*candle*(.47+.31*h.level))
    add(rgb,i,c["gold"],flame*candle*(.8+.48*burst))
    add(rgb,i,c["heart"],(abs(end)<.058)*candle*burst)
    if age<.83:
        # Cut a widening pocket in the smoke so the instant of contact
        # is a single short white wick, even if a kick lands with it.
        rgb[i] *= max(0.,(age-.31)/.52)
    if age<1.1:
        add(rgb,i,c["heart"],(abs(x)<.103+.12*age)*1.6*(1.1-age))
    rgb *= s.hero_light*min(1.,.23+3*f.energy)
