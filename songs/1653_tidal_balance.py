"""Two worlds orbit on the crowd side. The large amber one and its blue
companion tug separate streams of dust out of a pearl caught between them.
The voice turns a bright crescent across that pearl. The kick knocks both
worlds out of orbit, the snare ejects a pair of shells and the sub stretches
their tails. The tides double when the bass returns. The pearl rolls over
just once, showing a blue underside. Next time the orbits run backwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Let It Be (DJ Marky & SPY Remix)", "artist": "Artificial Intelligence feat Steo", "bpm": 173.0, "seconds": 343}
SWATCHES = {"giant":"#ff6203", "dawn":"#ffbc36", "moon":"#184bff",
            "ice":"#38caff", "pearl":"#fff4d7"}
KNOBS = {"gravity":Knob(1,.35,1.85), "orbit":Knob(1,.3,2.)}
PADS = {"turn over":Pad("fire","pearl"), "repel":Pad("toggle","ice")}


def setup(cube):
    p = (cube.xyz/1.3).astype(np.float32)
    x,y,z = p.T
    worlds = []
    for sign in (-1,1):
        i = np.flatnonzero((x*sign>.02)&(z>.03))
        worlds.append((i,(x[i]-sign*.94)**2+(z[i]-.94)**2,y[i],x[i]*sign+z[i]))
    edge = np.flatnonzero((z>.8)&(y>.8)&cube.rails)
    # Arclength of each family of streamlines from the centre of the
    # front rails, round the side and into the wake behind the planets.
    post = cube.posts
    d = np.where(post, 1.+(1.-y)*.5, abs(x)+1-z)
    return dict(score=Score(), hero=Hero("voice",295,785), worlds=worlds, edge=edge,
                x=x[edge], y=y[edge], side=x>0, front=z>.75, post=post,
                d=d, lane=(.85*y+.52*x-.41*z), dust=cube.rng.random(cube.n).astype(np.float32),
                drift=0., phase=0., swing=.65, beat=9., shell=9., note=9., ray=.5, flip=1,
                pull=0., high=99., tides=0, start=0, power=0., base=0., rest=0., push=0.)


def draw(rgb,c,a,i=None):
    j = np.flatnonzero(a>.012)
    if j.size:
        w = a[j].astype(np.float32)
        if i is not None:
            j = i[j]
        for ch in range(3):
            rgb[j,ch] += c[ch]*w


def render(f,rgb):
    v,c = f.state,f.colour
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if f.discontinuity:
        v.update(beat=9.,shell=9.,note=9.,pull=0.,high=99.,tides=0,start=0,
                 base=0.,power=0.,rest=0.,push=0.,flip=1)
    # Most of this break is labelled verse. Listen for the actual
    # step up in level over a quiet stretch as well as the final chorus.
    wave = f.audio.wave
    level = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    v["power"] += (level-v["power"])*(1-np.exp(-b/.44))
    v["base"] += (v["power"]-v["base"])*(1-np.exp(-b/12))
    v["rest"] += b
    rising = v["power"]>1.58*max(.001,v["base"]) and v["rest"]>34 and v["high"]>38
    if s.drop or f.pad["turn over"].pressed or (rising and (e.kick or e.beat) and e.rumble>.36):
        v.update(high=0.,start=e.beats,tides=v["tides"]+1,flip=-v["flip"])
    else:
        v["high"] += b
    age = v["high"]
    tide = min(1.,max(0.,(13-age)/4))
    n = e.beats-v["start"]
    scene = n//32%4
    reply = n//8%2
    flip = v["flip"]
    waking = min(1.,v["rest"]/56) if not v["tides"] else 1.
    punch = max(s.drive*(.38+.62*waking),tide)
    v["pull"] += (e.rumble-v["pull"])*(1-np.exp(-b/.18))
    bass = v["pull"]
    v["beat"] = 0. if e.kick or age==0 else v["beat"]+b
    v["shell"] = 0. if e.snap else v["shell"]+b
    v["note"] += b
    if h.note:
        v.update(note=0.,ray=h.pitch)
    voice = max(h.level,np.exp(-v["note"]/.54))
    kick = max(0.,1-v["beat"]/.85)
    sn = v["shell"]
    way = -1 if f.pad["repel"].active else 1
    step = b*flip*f.knob["orbit"]*(.10+.26*punch+.14*tide)
    v["phase"] += step
    # Pull the smaller moon smoothly into resonance.
    v["swing"] += step*(1.31-.31*tide)
    v["swing"] += np.sin(v["phase"]-v["swing"])*min(1.,b*2.2)*tide
    phase = v["phase"]
    v["drift"] += b*way*f.knob["gravity"]*(.14+.35*punch+.37*bass+.32*tide)
    v["push"] += ((.33*kick+.13*bass)-v["push"])*(1-np.exp(-b/.12))
    life = min(1.,.32+f.energy*2.6)
    dim = .22+.78*min(1.,s.togo/8)
    # The dust breaks into two alternating streams, compressing as
    # they approach each pole. Snare shells cut across the spirals.
    d,lane = v["d"],v["lane"]
    along = d+.25*np.sin(3*lane+phase)+.10*lane
    if scene==1:
        along += .34*np.sin(d*3-phase)
    elif scene==2:
        along = abs(along-1.18)
    elif scene==3:
        along = d-.31*lane
    track = (1.07+.34*(n//16%2))*along-v["drift"]
    behind = track-np.floor(track)
    dust = v["dust"]
    width = .075+.082*punch+.094*bass+.125*tide
    trail = np.clip(1-behind/width,0,1)
    tail = trail*(dust<.48+.48*trail)*(.31+.56*punch+.29*tide)
    tail *= np.where(v["front"],1.,.64*waking)
    right = v["side"]
    draw(rgb,c["dawn"],tail*(~right))
    draw(rgb,c["ice"],tail*right)
    if tide:
        other = along+v["drift"]*.65
        sheet = abs(other-np.rint(other))<.09
        draw(rgb,c["pearl"],sheet*tide*(.29+.53*dust)*(~v["post"]))
    # Two bulging, striped bodies. They occasionally reach the rails
    # and flow round the corner. Their orbital periods only agree in the storm.
    for j,(i,off,y,rim) in enumerate(v["worlds"]):
        tone,hot = (c["moon"],c["ice"]) if j else (c["giant"],c["dawn"])
        theta = v["swing"] if j else phase
        pos = (.68+.23*(scene==2))*np.sin(theta)
        pos *= (-1 if j else 1)*(1-.6*v["push"])
        if scene==3 and j:
            pos = -pos
        radius = (.26 if j else .38)*(.58+.42*waking)+.12*bass+.135*tide+v["push"]*.27
        r = np.sqrt(off+(y-pos)**2)
        lat = (y-pos)*(.86 if j else 1)+.28*(rim-1.74)
        stripe = abs(lat+.16*np.sin(theta*2))<.043+.037*bass
        body = np.clip((radius-r)*34,0,1)
        rgb[i[body>.5]] *= .12
        draw(rgb,tone,body*(~stripe)*(.73+.31*kick+.25*tide),i)
        draw(rgb,hot,body*(lat>.09)*(.32+.29*kick),i)
        band = abs(r-radius-.087)<.046+.027*tide
        draw(rgb,hot,band*(.66+.31*punch),i)
        if sn<1.5:
            blast = abs(r-radius-.10-.97*sn)<(.114 if reply==j else .066)
            draw(rgb,hot,blast*min(1.,1.5-sn)*(.42+.67*punch),i)
        # A kick drives a dark gap and a bright shock front through each planet.
        cut = (y-pos)*(1-2*j)+radius-1.19*v["beat"]
        draw(rgb,c["pearl"],(abs(cut)<.105)*kick*(.35+.68*punch),i)
    rgb *= dim*s.light*(1-.21*voice)

    # Fixed point of the two pulls. The bass can't shift it, only a
    # turn of the tide can flip its dark and light hemispheres.
    i = v["edge"]
    u = v["x"]-.114
    angle = np.pi*min(1.,age/2.8)
    axis = -flip*(u*np.cos(angle)+(v["y"]-.925)*np.sin(angle))
    radius = .13+.13*voice+.06*tide
    disc = abs(u)<radius
    rgb[i[abs(u)<radius+.123]] *= .03
    draw(rgb,c["ice"],disc*(.52+.24*voice)*s.hero_light,i)
    draw(rgb,c["pearl"],disc*(axis>-.09*voice)*(.75+.58*voice)*s.hero_light,i)
    # Sung notes peel a pair of glints off the pearl.
    dist = abs(u)-radius-.07-v["note"]*(.51+.4*v["ray"])
    draw(rgb,c["pearl"],(abs(dist)<.059)*max(0.,1-v["note"])*s.hero_light,i)
    rgb *= life
