"""Gutterpunk in the rain. Under a sour tube a comb lifts a magenta crest,
one spike per syllable. Drips knock it flat. The kick stamps in a puddle
that reflects the crest, and the snare blows hairspray off its tips.
A passing lorry drenches the shelter from one side, then the other, then
both at once. The spikes come back twice as tall, bristling down the posts."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gutterpunk (feat. Bex Riley)", "artist": "Noisia/Bex Riley", "bpm": 127.98, "seconds": 471}
SWATCHES = {"dye": "#ff0072", "roots": "#950035", "tip": "#ffacda", "tube": "#e1ffb0",
            "water": "#80a4bc", "oil": "#334278"}
KNOBS = {"stiffness": Knob(1, .45, 1.65), "rain": Knob(1, .15, 2.)}
PADS = {"splash": Pad("fire", "water"), "comb": Pad("hold", "tip")}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz.astype(np.float32)/1.30).T
    # Unfold the arch. Distance across the truss gives each blade a sharp tip.
    roof = (y > .77) & (np.abs(z) > .77)
    posts = cube.posts | (cube.corners & ~roof)
    arch = np.flatnonzero(roof | posts)
    u = np.where(roof, x, np.sign(x)*(2-y))[arch]
    outer = np.clip((np.where(roof, y, abs(x))[arch]-.82)*5.5, 0, 1)
    sill = np.flatnonzero((y < -.77) & ~cube.posts)
    sides = np.flatnonzero(cube.rails & (y > 0) & (abs(x) > abs(z)))
    post = np.flatnonzero(cube.posts)
    return dict(score=Score(), hero=Hero("voice", 306, 1070), x=x, y=y, z=z,
                arch=arch, u=u, outer=outer, front=z[arch]>0, roof=roof[arch],
                post=post, sill=sill, sides=sides, grain=a.grain,
                lane=a.lane[post].astype(np.float32), flat=np.where(abs(x)<abs(z),x,z)[sill],
                hair=np.zeros(19,np.float32), tooth=9, dye=0., comb=0, age=99., slap=99.,
                boot=99., foot=1, wet=99., splash=0, wind=0., bass=0., start=0)


def paint(rgb, ix, tone, amount):
    j = np.flatnonzero(amount > .012)
    rgb[ix[j]] += amount[j,None]*tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",306,1070), age=99., slap=99., wet=99., boot=99.,
                 splash=0, comb=0, start=0, bass=0., wind=0.)
        v["hair"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v["start"] = e.beats
    if s.drop or f.pad["splash"].pressed:
        v.update(wet=0., splash=(s.drops-1)%3 if s.drop else (v["splash"]+1)%3)
        v["hair"][:] = 1.
    age = v["wet"]
    v["wet"] += b
    n = e.beats-v["start"]
    act = (n//32 + s.drops)%4
    fan = max(0., min(1., (10-age)/2))
    drive = max(s.drive,fan)
    full = max(fan, s.storm*drive)
    v["wind"] += b*(.34+.53*drive)*f.knob["rain"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.11))
    bass, t = v["bass"], v["wind"]
    v["boot"] += b
    if e.kick or s.drop:
        v["boot"],v["foot"] = 0.,-v["foot"]
    v["slap"] = 0. if e.snap else v["slap"]+b
    slap, boot = v["slap"],v["boot"]
    v["age"] += b
    # A centre part turns into a comb from one ear to the other.
    comb = f.pad["comb"].held
    if h.note or (h.on and abs(h.pitch-v["dye"])>.19 and v["age"]>.32) or (comb and v["age"]>.22):
        v["comb"] += 1
        step = v["comb"]%7
        if n//16%2:
            step = (3,4,2,5,1,6,0)[step]
        v["tooth"] = 6 + (6-step if n//8%2 else step)
        v["dye"],v["age"] = h.pitch,0.
        v["hair"][v["tooth"]] = 1.
        if full>.52:
            v["hair"][[step,18-step]] = .94
    v["hair"] *= np.exp(-b/(f.knob["stiffness"]*(3+6*full)))
    if e.beat and e.air>.06:
        v["hair"][(n*5)%19] *= .14

    # The reflection breaks into short waves in the oil. A boot heel drives
    # two bright rims apart, then the bass pulls the reflection back together.
    i, q = v["sill"], v["flat"]
    depth = np.where(v["z"][i]>.5,1.,.24)
    centre = .34*v["foot"] if n//8%2 else 0.
    gap = abs(q-centre)
    ripple = abs(gap-1.94*boot)
    sheen = np.cos((11+4*(act==3))*q+3*np.sin(3*q+2*t)+4*bass)
    paint(rgb,i,c["oil"],(sheen> .61-.38*bass)*depth*(.5+.6*drive))
    paint(rgb,i,c["dye"],(sheen>.76-.28*bass)*depth*(.12+.73*bass)*(.37+.63*drive))
    paint(rgb,i,c["water"],(ripple<.13+.09*drive)*depth*max(0.,1.25-1.4*boot))
    i = v["post"]
    # Rain on separate strips of glass. Offbeat hats catch the drops.
    lane = v["lane"]
    drip = (v["y"][i]*1.35+t*(1+lane)+lane*4)%1
    glint = e.air*max(0.,1-5*abs(f.audio.beat-.5))
    paint(rgb,i,c["water"],np.clip(1-drip/(.095+.045*drive),0,1)*(.42+glint)*f.knob["rain"])
    splash = abs(v["y"][i]+.95-1.7*boot)
    paint(rgb,i,c["oil"],(splash<.22)*max(0.,1.1-boot)*drive)
    i = v["sides"]
    spray = abs(v["z"][i]-.86+2.45*slap)
    paint(rgb,i,c["tip"],(spray<.29)*(.32+.68*v["grain"][i])*drive)
    paint(rgb,i,c["tube"],(abs(v["z"][i])<.43)*(.19+.56*e.crack))

    i, u, height = v["arch"], v["u"], v["outer"]
    # The tube occupies the inside rail. Snare spray shears the points.
    tilt = (.046*np.sin(3*t)+.085*e.crack)*(-1 if n//8%2 else 1)
    position = (u-tilt*height)*3.32+9
    index = np.clip(np.rint(position).astype(int),0,18)
    off = abs(position-index)
    hair = v["hair"][index]
    front = np.where(v["front"],1.,.22)
    extent = 1.02 + drive*(.48+.52*bass) + full*.86
    if act==2:
        extent += .39*np.sign(u)*np.sin(t*1.5)*drive
    if act==3:
        extent -= .44*drive*(np.sign(u)==v["foot"])
    reach = (abs(u)<extent) | (hair>.44)
    if s.opened<16 and not s.drops:
        reach &= (abs(u)<.88) | (hair>.54)
    # Space between bundles grows as the front moves from comb to fan.
    bundle = (index + n//2) % (3 if act in (1,2) else 4)
    if full>.48 and age>2:
        reach &= (bundle!=0) | (index==v["tooth"])
    reach &= v["front"] | ((bundle==1) & (drive>.45))
    high = .16+.28*drive+.28*full+.31*bass+.82*hair
    if comb:
        high = 1.3
    blade = (off < .35-.16*height) & reach & (height<high)
    tip = blade & (height> .63)
    paint(rgb,i,c["tube"],v["roof"]*(height<.16)*front*(.23+.32*e.crack)*(off>.37)*v['front'])
    paint(rgb,i,c["roots"],blade*front*(.53+.24*drive))
    paint(rgb,i,c["dye"],blade*front*(.34+.35*hair+.40*drive+.22*fan))
    paint(rgb,i,c["tip"],tip*front*(.13+.68*e.crack+.32*fan))
    # The wake has a curling grey lip and a broken tail. On the last
    # chorus two bow waves meet at the crown.
    if age<3.3:
        x,y,z = v["x"],v["y"],v["z"]
        delay = (x,-x,-abs(x))[v["splash"]]
        d = 1.63*age-.64-y-.54*delay+.21*z+.15*np.sin(10*x+4*age+3*z)
        wall = np.clip(1.1-d/.95,0,1)*(d>-.08)
        flatten = np.clip((.18-d)*4,0,1)*np.clip(age*5,0,1)
        rgb *= (1-.94*np.maximum(wall,flatten))[:,None]
        rgb += (wall*(.64+.44*v["grain"])*np.clip(.79+.45*z,0,1))[:,None]*c["water"]
    squeeze = min(1.,max(0.,s.togo/8))
    rgb *= s.light*(.24+.76*squeeze)
    # A new syllable turns one complete blade pale, even when the crest is wet.
    hit = max(np.exp(-v["age"]/.46),.70*h.level)
    lock = (index==v["tooth"]) & (off<.49) & v["front"]
    paint(rgb,i,c["tip"],lock*(.39+.95*hit)*s.hero_light)
    rgb *= min(1.,.14+3.6*f.energy)
