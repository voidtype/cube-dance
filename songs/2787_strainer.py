"""Snares, seen from underneath. Twenty steel coils chatter against a
white drumhead. A rusty strainer winds up the right post, bringing the
coils into step. At the drop the latch flies off and both ends lash down
to the floor, then spring up on the next roll. The second release goes
one end at a time, the last has two beds rebounding against each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Snares", "artist": "Joe Ford", "bpm": 172.0, "seconds": 342}
SWATCHES = {"skin": "#fff8e2", "zinc": "#80becb", "steel": "#35576d",
            "rust": "#c13809", "copper": "#ff6514"}
KNOBS = {"Tension": Knob(1., .55, 1.65), "Rattle": Knob(1., .25, 1.75)}
PADS = {"Release": Pad("fire", "copper"), "Rimshot": Pad("fire", "skin")}


def setup(cube):
    x, y, z = (cube.xyz/1.30).T.astype(np.float32)
    cap = np.flatnonzero((cube.rails|cube.corners)&(y>0))
    rim = np.flatnonzero((cube.rails|cube.corners)&(y<0))
    posts = np.flatnonzero(cube.posts)
    width = np.where(abs(x)<abs(z),x,z)
    slot = np.clip((x[cap]+1)*10,0,19.999)
    # Each of the twenty anchor points has its own phase and stiffness.
    return dict(score=Score(), hero=Hero("stab", 510, 1950), x=x, z=z, cap=cap,
                rim=rim, posts=posts, width=width, slot=slot, pin=slot.astype(int),
                down=.5*(1-y[posts]), twist=np.arctan2(abs(x[posts])-.91,abs(z[posts])-.91),
                frequency=np.linspace(3.3,6.8,20), phase=cube.rng.uniform(0,6.28,20),
                lash=99., hit=9., kick=9., roll=0., side=1, bass=0., wind=0.,
                t=0., index=0, start=0, buzz=0., prior=0., noise=0.)


def add(rgb, i, col, amount):
    j = np.flatnonzero(amount>.006)
    rgb[i[j]] += col*amount[j,None]


def render(f,rgb):
    d,c = f.state,f.colour
    if f.discontinuity:
        d.update(hero=Hero("stab",510,1950), lash=99., hit=9., kick=9., roll=0.,
                 t=0., index=0, start=0, bass=0., wind=0., buzz=0., prior=0., noise=0.)
    h = d["hero"]
    s = d["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    d["t"] += b
    d["lash"] += b
    if s.drop or f.pad["Release"].pressed:
        d.update(lash=0., start=e.beats, index=d["index"]+1, wind=0.)
        if s.drop and f.track and f.track.phrase:
            d["index"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.06)
    age, n = d["lash"], e.beats-d["start"]
    scene, block = n//32%4, n//8
    release = np.clip((12-age)/3,0,1)
    go = max(s.drive, release)
    t = d["t"]
    # Catch the small strokes in rolls between Listener's larger backbeats.
    # Only the impacted patch gets the white centre of a new hit.
    d["hit"] += b
    d["kick"] = 0. if e.kick or s.drop else d["kick"]+b
    d["roll"] *= np.exp(-b/1.5)
    sharp = h.level + .5*e.air
    small = (h.note or sharp-d["prior"]>.21) and e.air>.13 and d["hit"]>.21
    d["prior"] = sharp
    d["buzz"] *= np.exp(-b/.48)
    if e.snap or small or f.pad["Rimshot"].pressed or s.drop:
        d["roll"] = min(1.,d["roll"]+(.44 if d["hit"]<.64 else .12))
        d["side"] *= -1
        d["hit"] = 0.
        d["buzz"] = .68 if small and not e.snap and not s.drop else 1.
    hit, k = d["hit"], d["kick"]
    d["bass"] += (e.rumble-d["bass"])*(1-np.exp(-b/.13))
    low, roll = d["bass"], d["roll"]
    aim = max(e.lift,min(1.,s.opened/48)*.63) if age>16 else .15+.6*roll
    d["wind"] += (aim-d["wind"])*(1-np.exp(-b/.72))
    tension = min(1.,d["wind"]*f.knob["Tension"])
    spring = hit*(1.5+tension)
    recoil = d["buzz"]*np.cos(spring*5)
    d["noise"] += b*(.35+e.air+.85*d["buzz"])*f.knob["Rattle"]
    # The head is seen edge on. Each little coil jitters in its own
    # gap, then all snap straight as the strainer comes up.
    i = d["cap"]
    u, z, x = d["width"][i], d["z"][i], d["x"][i]
    motion = np.sin(d["noise"]*d["frequency"]+d["phase"])
    offset = .23*((1-tension)*motion+tension*recoil)
    coil = abs(d["slot"]-d["pin"]-.5-offset[d["pin"]])
    bank = (z>.71)
    bar = (coil<.165+.055*tension)&bank
    if age<10:
        bar &= (d["pin"]%2==block%2)
        if d["index"]>=3:
            bar &= abs(x)>.48
    add(rgb,i,c["zinc"],bar*(.47+.24*go+.22*d["buzz"]))
    # Left and right impacts travel across the taut head, leaving a
    # pronounced black notch between the stick and the wave it sent.
    origin = d["side"]*(.25+.41*(block%2))
    distance = abs(x-origin)
    ripple = abs(distance-1.86*hit)
    strike = (ripple<.155)&bank
    add(rgb,i,c["skin"],strike*d["buzz"]*1.24)
    wire = (abs(x)>.74)&(~bank)&(abs(z-.36*np.sin(.55*t))<.14+.28*low)
    add(rgb,i,c["steel"],wire*(.18+.44*go))
    add(rgb,i,c["copper"],wire*(abs(z+1-2*hit)<.24)*go)
    # A sliding copper throw-off. Under it the bass tightens a set of
    # threads. On release these become four long helical springs.
    i = d["posts"]
    x,z,y = d["x"][i], d["z"][i], d["down"]
    face = np.where(z>0,1.,.095+.12*release)
    latch = .75-.56*tension+.075*recoil
    if age<2:
        latch = .16+.61*min(1.,age*2)
    lever = (x>0)&(z>0)
    add(rgb,i,c["rust"],lever*(y>latch)*(y<latch+.24)*.88)
    add(rgb,i,c["copper"],lever*(abs(y-latch)<.063)*1.06)
    # Snare flexes the whole bed off the skin, not a brightness pulse.
    sag = .11+.155*low+.07*(1-tension)
    sag += d["buzz"]*(.14-.14*np.cos(5*spring))
    drop = d["index"]
    delay = .52*(x<0) if drop%2==0 else .0
    if age<10:
        phase = np.maximum(0,age-delay)
        loose = np.minimum(1.,phase*1.25)
        fall = .37+.58*loose**2-.27*np.maximum(0,np.sin((phase-.8)*3.14))*loose
        sag = np.maximum(sag,fall*(1-.32*roll))
    elif go>.4:
        sag = sag+.14*np.sin(t*1.45+x*(block%2)*1.55)**2
    # On the final release the springs split at the throw-off.
    # Copper rises from below to meet zinc halfway, then the two
    # banks part again, first together, then in contrary motion.
    split = drop>=3 and (age<12 or scene%2==1)
    if split:
        offset = np.where((x<0)&(age>4),np.pi,0.)
        contact = .5+.5*np.cos(np.pi*age+offset)
        sag = .17+.32*contact+.08*recoil
    pitch = 5.+tension*4.+.65*(scene==2)
    curl = y*pitch+.135*d["twist"]+d["noise"]*.45*np.sign(x)
    if block//2%2:
        curl -= y*pitch*(x<0)*2
    band = abs(curl-np.rint(curl))
    bed = (y<sag)&(band<.145+.045*go+.075*release)
    add(rgb,i,c["zinc"],bed*face*(.47+.34*go+.16*release))
    add(rgb,i,c["copper"],(abs(y-sag)<.048)*face*(.61+.32*go))
    add(rgb,i,c["skin"],(abs(y-sag+.09)<.046)*face*d["buzz"])
    if split:
        lower = (y>1-sag)&(band>.24)
        add(rgb,i,c["copper"],lower*face*(.69+.26*go))
        add(rgb,i,c["skin"],(abs(y-1+sag)<.046)*face*(.48+.46*contact))
    elif drop>=3 or scene==3:
        # A second bed, upside down, interleaves on the hard rolls.
        meet = (y>1-.6*sag)&(band>.36)&(x*d["side"]>0)
        add(rgb,i,c["rust"],meet*face*go)
    # Bottom hoop buckles at the kick, both free ends recoil. Bass
    # holds them apart until the next hit. Hats tick the side lugs.
    i = d["rim"]
    u,z = d["width"][i], d["z"][i]
    rad = abs(u)
    if scene==1:
        rad = abs(u-.23*d["side"])
    ring = abs(rad-(.13+.54*low))
    front = (z>.72)
    hammer = abs(rad-.91+min(1.,1.52*k))
    add(rgb,i,c["rust"],(ring<.15)*front*(.23+.75*go)*(1-.95*release))
    add(rgb,i,c["copper"],(hammer<.20)*go*max(0.,1-k)*np.where(z>.12,1.,.11))
    add(rgb,i,c["skin"],(hammer<.065)*front*go*max(0.,1-k))
    lug = (abs(z-.46)<.11)&~front
    add(rgb,i,c["zinc"],lug*e.air*go)
    if age<11:
        lash = abs(rad-abs(np.cos((age-.8)*1.9)))
        if split:
            lash = abs(rad-.48-.31*np.sin(age*np.pi))
        add(rgb,i,c["copper"],(lash<.25)*release*(z>-.12)*(.48 if split else 1.))
        add(rgb,i,c["skin"],(lash<.09)*front*release*.74)
    rgb *= s.light*(.23+.77*min(1.,s.togo/8))*(.81+.19*release)
    i = d["cap"]
    add(rgb,i,c["skin"],bank*(distance<.14)*d["buzz"]*s.hero_light)
    rgb *= min(1.,.08+3.2*f.energy)
