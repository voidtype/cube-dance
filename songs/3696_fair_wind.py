"""Everything Goes My Way. A little cream sail with a tomato pennant
tacks across the foot of the stage. Each sung syllable snaps the flag
out. One by one the four winds turn in its favour. A peach and navy
spinnaker pops open on the chorus, bowling the waves out of its way.
The second time a second sail opens on the opposite tack. The boat
comes back alone as the breeze dies."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Everything Goes My Way", "artist": "Metronomy", "bpm": 129.97, "seconds": 210}
SWATCHES = {"linen": "#fff0b7", "flag": "#ff2711", "breeze": "#6dacc9",
            "peach": "#ff8647", "navy": "#112e99", "sea": "#0482af"}
KNOBS = {"wind": Knob(1., .4, 1.8), "billow": Knob(1., .68, 1.26)}
PADS = {"tack": Pad("fire", "flag"), "hoist": Pad("hold", "peach")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Follow the little hull round both ends of the front beam, allowing
    # the sail to climb a post when the boat heels over on a turn.
    foot = np.flatnonzero((z>.71)&(y<.05))
    course = np.where(cube.posts, np.sign(x)*(2+y),x)
    high = np.flatnonzero((y>.76)&(z>-.65))
    floor = np.flatnonzero((y<-.76)&(z>-.8))
    posts = np.flatnonzero(cube.posts)
    front = np.flatnonzero(z>.46)
    along = np.where(abs(x)<.78,x,np.sign(x)*(2-z))
    rod = np.where(cube.posts,abs(x),abs(y))
    return dict(score=Score(), singer=Hero("voice",310,990), x=x,y=y,z=z,
                course=course[foot], foot=foot, high=high, floor=floor, posts=posts,
                rod=rod, front=front, along=along, t=0., sea=0., wind=np.zeros(4), draft=np.zeros(4),
                quarter=((x>0)+2*(z<0)).astype(int), bow=-.58, way=1, helm=0.,
                kick=9., slap=9., word=9., pitch=.42, call=1, open_sail=0.,
                second=False, start=0, roll=0., gust=0., wake=[])


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(singer=Hero("voice",310,990),kick=9.,slap=9.,word=9.,bow=-.58,
                 way=1,helm=0.,open_sail=0.,wake=[],start=0,second=False,gust=0.)
        v["wind"].fill(0)
        v["draft"].fill(0)
    h = v["singer"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    x,y,z = v["x"],v["y"],v["z"]
    if s.drop:
        v.update(start=e.beats, second=s.drops>=2, roll=0., open_sail=.63, gust=.88)
        if f.track and getattr(f.track,"phrases",None):
            v["second"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases)
                              if p.time <= (f.track.elapsed or 0)+.15)>1
    n = e.beats-v["start"]
    block = n//8 % 4
    act = s.scene%3
    pop = min(1., max(0.,(10-s.since)/2))
    go = max(pop,s.drive)
    breeze = f.knob["wind"]
    v["t"] += b*breeze
    t = v["t"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["word"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["word"]>.38):
        v.update(pitch=h.pitch,word=0.,call=-v["call"],gust=1.)
    v["gust"] *= np.exp(-b/.58)
    song = max(h.level, v["gust"])
    v["sea"] += (e.rumble-v["sea"])*(1-np.exp(-b/.15))
    low = v["sea"]
    # A tack changes the slope of the air at the four corners in order.
    # By the last bar all four are leaning in the direction of travel.
    hoist = f.pad["hoist"].held
    sailing = s.storm>.69 or hoist or pop>0
    v["open_sail"] += (float(sailing)-v["open_sail"])*(1-np.exp(-b/(.23 if sailing else 2.)))
    full = v["open_sail"]
    if f.pad["tack"].pressed:
        v["way"] *= -1
        v["roll"] += np.pi
    v["helm"] += (v["way"]-v["helm"])*(1-np.exp(-b/.38))
    v["bow"] += b*v["helm"]*breeze*(.104+.13*go+.11*song+.12*full)
    limit = 1.21+.2*(block%2)
    if abs(v["bow"])>limit:
        v["way"] = -int(np.sign(v["bow"]))
        v["bow"] = -v["way"]*limit
    bow,way = v["bow"],v["way"]
    v["roll"] += b*breeze*(.23+.19*full+.11*low)
    roll = v["roll"]
    if e.kick or s.drop:
        v["wake"] = v["wake"][-2:]+[[0.,bow]]
    i = v["posts"]
    for j in range(4):
        agree = s.togo<(16-4*j) or sailing
        want = way if agree else (-way if j<2 else (-1)**(j+block))
        v["wind"][j] += (want-v["wind"][j])*(1-np.exp(-b/.63))
    v["draft"] += .38*b*breeze*v["wind"]
    lean = v["wind"][v["quarter"][i]]
    air = y[i]*(1.18 if act!=2 else 1.76)+.22*x[i]-.21*z[i]-v["draft"][v["quarter"][i]]
    air += .61*(v["rod"][i]-.91)*lean+.15*np.sin(4*y[i]+t)
    trace = abs(air-np.rint(air))
    stripes = (trace<.085+.065*low)&((z[i]>0)|(go>.52))
    rgb[i[stripes]] += c["breeze"]*(.35+.41*go)
    rgb[i[trace<.034]] += c["linen"]*(.28+.46*e.air)
    # Wave crests walk out from each footfall. The trough follows the
    # bass and opens up under the bow while the sail is inflated.
    i = v["floor"]
    u = v["along"][i]
    sea = 1.32*u+.24*np.sin(3.5*u+.8*t)+t*(.21 if block<2 else -.23)
    foam = abs(sea-np.rint(sea))
    apart = abs(u-bow)>.24+.43*full
    wave = (foam<.13+.12*low)&apart
    rgb[i[wave]] += c["sea"]*(.44+.55*low)
    rgb[i[wave & (foam<.045)]] += c["breeze"]*.67
    for wake in v["wake"]:
        k,source = wake
        wake[0] += b
        dist = abs(u-source)-k*1.93
        crest = (abs(dist)<.26)&apart
        rgb[i[crest]] += c["breeze"]*max(0.,1.-.6*k)*(.58+.49*go)
        rgb[i[crest & (abs(dist)<.081)]] += c["linen"]*max(0.,1.-k)
    v["wake"] = [w for w in v["wake"] if w[0]<1.5]
    # Snare fills a windsock at the masthead. Then it snaps taut.
    i = v["high"]
    vane = way*v["along"][i]+1.07
    slip = v["slap"]
    flap = abs(vane-2.5*slip)
    rgb[i[flap<.33]] += c["breeze"]*max(0.,1.04-.72*slip)
    rgb[i[flap<.12]] += c["linen"]*max(0.,.84-.63*slip)
    tick = abs(np.sin(6.*vane+.84*t))
    rgb[i[(tick<.34)&(vane>.4)]] += c["navy"]*(.46+.55*low)

    # A curved, striped sail. Project the belly and its stitched outer
    # seam onto the front truss. The returning boat sails into its twin.
    i = v["front"]
    if full>.03:
        for j in range(1+int(v["second"])):
            side = -1 if j else 1
            centre = .83*np.cos(roll*.88) if not v["second"] else .79+.18*np.sin(roll)
            cx = side*centre
            cy = .29*np.cos(roll*1.31+2*j)+.22*(1-2*(block%2))
            dx = (x[i]-cx)*(1.07 if not v["second"] else 1.68)
            dy = (y[i]-cy)*.91
            belly = (1.02+.17*low+.16*pop)*full*f.knob["billow"]
            r = np.sqrt(dx*dx+dy*dy+1.47*(1-z[i])**2)
            inside = r<belly
            seam = abs(r-belly)<.075
            stripe = (dy+.44*dx*dx+.21*side*dx)*1.78+.19*np.sin(roll*2)
            if act==1:
                stripe = (dx-.48*dy*dy)*2.05
            elif act==2:
                stripe += .53*side*dx+.3*np.cos(roll)
            if v["second"] and act==0:
                # A pair of sails, with matching chevrons and a gap
                # between the bows so their seams never run together.
                stripe = (y[i]-.39*abs(x[i])+.14*np.sin(2*roll))*1.27
                inside &= abs(x[i])>.29
                seam &= abs(x[i])>.29
            elif not v["second"]:
                stripe *= .68
            panel = abs(stripe-np.rint(stripe))
            broad = inside & (panel<.265)
            blue = inside & (panel>.345)
            rgb[i[inside]] *= .07
            rgb[i[broad]] += c["peach"]*(.69+.26*pop+.14*song)
            rgb[i[blue]] += c["navy"]*(.87+.31*low)
            rgb[i[seam]] += c["linen"]*(.59+.33*song)
    rgb *= s.light*min(1., .22+.78*max(0.,s.togo)/8)
    # On different rods the sail has different widths. One slender
    # red pennant breaks free and climbs the mast on each syllable.
    i = v["foot"]
    astern = (bow-v["course"])*way
    length = .34+.27*(v["rod"][i]>.91)+.11*song
    canvas = (astern>0)&(astern<length)
    margin = (astern>-.27-.19*song)&(astern<length+.095)
    rgb[i[margin]] *= .07
    rgb[i[canvas]] = c["linen"]*(.78+.22*song)
    flag = (astern<0)&(astern>-.18-.19*song)
    rgb[i[flag]] = c["flag"]*(.79+.4*song)
    i = v["high"]
    stop = .68*(2*v["pitch"]-1)+.16*v["call"]
    tail = (x[i]-stop)*v["call"]+.075*np.sin(9*t+6*x[i])
    pennant = (tail>-.04)&(tail<.15+.39*song)&(z[i]>.76)
    rgb[i[pennant]] = c["flag"]*(.62+.71*song)
    rgb[i[pennant & (tail<.046)]] += c["linen"]*song
    rgb *= s.hero_light*min(1.,.09+3.9*f.energy)
