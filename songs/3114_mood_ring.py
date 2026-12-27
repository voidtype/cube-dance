"""Feel This Way. Yianna gives away a secret with every syllable. Amber, sea glass
and finally bruised violet swim under the silver claws of a black mood ring.
The bass forces a finger through it. At the break the jewel splits, leaking
indigo down the posts, and the band spins on its edge like a dropped coin.
Next time the two halves roll away from one another. On the last pass the
spilled colour climbs back up and the setting breaks open at the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Feel This Way - Spor Remix", "artist": "Nitepunk/Yianna/Spor", "bpm": 174.0, "seconds": 226}
SWATCHES = {"silver": "#daf4ff", "nerves": "#ff850b", "glass": "#00ffc1",
            "bruise": "#bd29ff", "ink": "#3913ff"}
KNOBS = {"wobble": Knob(1., .2, 1.6), "carats": Knob(1., .65, 1.32)}
PADS = {"split": Pad("fire", "bruise"), "invert": Pad("toggle", "glass")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    ring = (np.abs(x)+np.abs(z)>1.85) | (np.abs(y)>.965)
    stones = []
    for side,top in ((-1,1),(1,1),(1,-1),(-1,-1)):
        d = np.sqrt((x-side)**2 + 1.44*(y-top)**2 + 2*(z-1)**2)
        i = np.flatnonzero(d<1.28)
        stones.append((i,d[i],(side*x[i]-top*y[i]+.65*(1-z[i])),g.lane[i].astype(np.float32)))
    return dict(g=g, x=x,y=y,z=z, rim=ring, stones=stones, score=Score(), hero=Hero("voice",340,1050),
                clock=0., age=99., hit=99., clap=99., song=0, turn=0., pulse=99.,
                index=0, heat=0., bass=0., spill=0., spin=0., flip=1, start=0,
                floor=np.flatnonzero(cube.rails & (y<0)), posts=np.flatnonzero(cube.posts),
                rail=np.where(abs(x)<abs(z),x,z), depth=np.where(z>.6,1.,.46).astype(np.float32))


def paint(rgb, i, tone, light):
    j = np.flatnonzero(light>.006)
    rgb[i[j]] += light[j,None]*tone


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(age=99., hit=99., clap=99., song=0, pulse=99., index=0, heat=0., spill=0.,
                 start=0, hero=Hero("voice",340,1050))
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    x,y,z,g = a["x"],a["y"],a["z"],a["g"]
    a["clock"] += b
    if s.drop:
        a.update(song=s.drops, spin=0., start=e.beats)
        if f.track and getattr(f.track,"phrases",None):
            ps = f.track.phrases
            a["song"] = max(s.drops,sum(p.kind=="chorus" and (not i or ps[i-1].kind!="chorus")
                                        for i,p in enumerate(ps) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    a["age"] = 0. if s.drop or f.pad["split"].pressed else a["age"]+b
    a["hit"] = 0. if s.drop or e.kick else a["hit"]+b
    a["clap"] = 0. if e.snap else a["clap"]+b
    if e.snap:
        a["flip"] *= -1
    age,k,r = a["age"],a["hit"],a["clap"]
    burst = np.clip((11-age)/3,0,1)
    go = max(s.drive,burst)
    n = e.beats-a["start"]
    act = (s.scene+a["song"])%4
    upside = (a["song"]>=3 and s.storm>.55) ^ f.pad["invert"].active
    pair = a["song"]==2 and s.storm>.55
    target = max(burst,float(s.storm>.57 and s.drops>0))
    a["spill"] += (target-a["spill"])*(1-np.exp(-b/(.11 if target else 2)))
    spill = a["spill"]
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.18))
    low = a["bass"]
    a["pulse"] += b
    if h.note or (h.on and abs(h.pitch-a["heat"])>.22 and a["pulse"]>.34):
        a.update(pulse=0.,heat=h.pitch,index=a["index"]+1)
    voice = max(h.level,np.exp(-a["pulse"]/.48))
    a["turn"] += b*(.17+.62*go+low*.4)
    a["spin"] += b*f.knob["wobble"]*(.43+.52*go+.6*burst)
    t = a["spin"]
    # The band rolls from resting flat to upright, then wobbles on a corner.
    # Use the outside tubes as a fine silver hoop and the inside ones as its shadow.
    tilt = spill*(1.2+.64*np.sin(t*.77)) + .06*low
    yaw = t*(1 if act<2 else -1)
    d = np.sin(tilt)*(x*np.cos(yaw)+z*np.sin(yaw))+np.cos(tilt)*y
    off = (1-spill)*(.945-.06*e.thump) + spill*.26*np.sin(t*.44)
    gap = np.abs(d-off)
    if pair:
        gap = np.minimum(gap,np.abs(d- .95*x*np.sin(tilt)+.39))
    band = gap < .122+.026*spill+.023*e.thump
    if spill<.5:
        band &= (y>.971) & ~g.corner & (abs(x)+abs(z)>1.19)
    else:
        band &= (z>0) | a["rim"]
    j = np.flatnonzero(band)
    paint(rgb,j,c["silver"],(.21+.46*a["rim"][j])*(.52+.42*go)*a["depth"][j])
    # A finger pushes up into the ring, the bass squeezes its outline.
    # When broken, the same contour trails the falling liquid in long rivulets.
    i = a["posts"]
    u = y[i]*(-1 if upside else 1)
    side = np.sign(x[i])
    front = z[i]>0
    height = -.52+1.12*low+.23*np.sin(a["turn"]+side)+.24*e.thump
    finger = height-u
    paint(rgb,i,c["nerves"],(finger>=0)*(finger<.24+.32*low)*(1-spill)*(.27+.46*go)*front)
    paint(rgb,i,c["glass"],(abs(finger)<.072)*(1-spill)*(.44+low)*front)
    v = (1-u)*.5
    delay = (side>0)*(.46 if not pair else 0.) + .28*(~front)
    flow = (v - .55*a["turn"] + delay + .16*g.lane[i])%1.
    if n//16%2:
        flow = (2*flow+.17*side)%1.
    paint(rgb,i,c["ink"],(flow<.15+.33*low)*spill*(front | (side==a["flip"])) *a["depth"][i]*(.76+.42*low))
    paint(rgb,i,c["bruise"],(flow<.075)*spill*a["depth"][i])
    if age<3:
        fall = .77*age-v-delay
        paint(rgb,i,c["glass"],np.clip(1-abs(fall-.1)*3.3,0,1)*1.25)
    # Kick splashes the floor outwards. The snare sends a fracture across
    # the opposite shoulder, changing which half of the setting is loose.
    i = a["floor"]
    w = abs(a["rail"][i])
    if n//8%2:
        w = .9-w
    puddle = abs(w-min(.86,k*1.2))
    paint(rgb,i,c["ink"],(w<.11+low*.38)*(.22+.63*go)*(z[i]>.66))
    paint(rgb,i,c["glass"],(puddle<.185)*((z[i]>.5) | (spill>.5))*max(0.,1-k*.8)*(.23+.84*go))
    paint(rgb,i,c["silver"],(puddle<.055)*(z[i]>.65)*max(0.,1-k)*go)
    cut = g.gaps[:,7 if a["flip"]>0 else 3]*2
    if r<1.45:
        j = np.flatnonzero(abs(cut-.18-r*1.75)<.16)
        paint(rgb,j,c["bruise"] if not spill>.5 else c["glass"],a["depth"][j]*(1-r*.58)*(.32+.77*go))
    # The stone's colours enter from opposing sides of the oval. A black
    # fissure separates the facets. After the drop each voice throws a chip.
    build = np.clip(s.togo/8,0,1) if s.since>10 else 1.
    rgb *= s.light*(.18+.82*build)*(1-.22*voice)
    change = min(1.,a["clock"]/32) if not s.drops else 1.
    for m in range(2):
        i,rad,vein,lane = a["stones"][m+2*int(upside)]
        chosen = a["index"]%2==m
        size = (.59+.17*voice+.11*low)*f.knob["carats"]
        if m:
            size *= spill*(1 if pair else .65)
        if size<.1:
            continue
        d = rad/size
        mood = .36*np.sin(5*vein+1.6*a["turn"]+lane)+.32*d+.66*h.pitch+change-.68
        seam = np.abs(vein+.14*np.sin(13*rad+lane)-.09)
        mask = (d<.92)*(seam>.17*spill)*min(1.,change*3+.55*voice)
        light = (.36+.4*voice+.24*go+.35*burst)*(1 if chosen or m==0 else .68)
        paint(rgb,i,c["nerves"],mask*(mood<.21)*light)
        paint(rgb,i,c["glass"],mask*(mood>=.21)*(mood<.71)*light)
        paint(rgb,i,c["bruise"],mask*(mood>=.71)*light)
        paint(rgb,i,c["silver"],(abs(d-1)<.062)*(.53+.44*voice))
        if chosen or not m and spill<.1:
            ripple = abs(rad-.15-1.15*a["pulse"])
            paint(rgb,i,c["silver"],(ripple<.125)*np.exp(-a["pulse"]*.9)*1.35)
    if burst:
        # Broad paired shards, separated by a dark split down the lacing.
        i = a["posts"]
        mark = abs(y[i]-.36*np.cos(t)*np.sign(x[i]))
        paint(rgb,i,c["glass"],(mark<.31)*(mark>.07)*(z[i]>0)*burst*.86)
    rgb *= s.hero_light*(.36+.64*build)*min(1.,.14+f.energy*3.5)
