"""One Kind Of Blues. A pinprick in a chalk ceiling freezes a circular opening.
Each pitched attack knocks a new blue hole out through the front of the cloud.
Ice hangs in strips from its rim until the bass breaks through. The kick drops
it in slanting shafts and the snare shatters it across the floor. The next
storm falls from both directions and breaks in midair."""
import numpy as np
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": "One Kind Of Blues", "artist": "Lurch", "bpm": 175.0, "seconds": 312}
SWATCHES = {"chalk": "#ced5df", "cobalt": "#082aff", "ice": "#639fff", "glint": "#f3faff"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    roof = np.flatnonzero((y>0) & ~g.post & (z>-.75) & (~g.corner | cube.diagonals))
    base = np.flatnonzero((y<0) & ~g.post & (z>-.68) & (~g.corner | cube.diagonals))
    post = np.flatnonzero(g.post)
    # A small horizontal offset between adjacent strips keeps the fall oblique.
    skew = (np.abs(x[post])-.96)*.45 + (np.abs(z[post])-.96)*.28
    return dict(score=Score(), hero=Hero("lead",285,580), clock=0., start=0,
                kick=9., snap=9., bass=0., strikes=[], wind=1, hole=0.,
                roof=roof, x=x[roof], z=z[roof], rough=g.grain[roof]-.5,
                front=z[roof]>.74, crossing=cube.diagonals[roof],
                post=post, down=(1-y[post])*.5, shear=skew,
                drift=np.sign(x[post]), near=z[post]>0, fibre=g.lane[post].astype(np.float32),
                base=base, bank=np.sign(x[base]), surface=z[base]>.76,
                r=np.hypot(x[base],1-z[base]), chips=g.grain[base],
                lace=cube.diagonals[base], edge=~g.corner[base])


def stripe(d,w):
    return np.clip((w-np.abs(d))*64+.5,0,1)


def light(rgb,i,tone,value):
    j = np.flatnonzero(value > .006)
    if not j.size:
        return
    idx,p = i[j],value[j]
    for k in range(3):
        rgb[idx,k] += tone[k]*p


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(clock=0.,start=0,kick=9.,snap=9.,bass=0.,strikes=[],hole=0.,
                  hero=Hero("lead",285,580))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["clock"] += dt
    if s.drop:
        st["start"] = e.beats
    n = e.beats-st["start"]
    t = st["clock"]
    second = s.drops > 1
    style = (s.scene + 2*second)%4
    side = 1 if (n//8)%2 else -1
    slant = 1 if (n//16)%2 else -1
    burst = min(1.,max(0.,(12-s.since)*.25))
    alive = min(1.,f.energy*4)
    storm = min(1.,s.storm**1.7 + .22*burst)
    kind = f.track.phrase.kind if f.track and f.track.phrase else None
    mist = kind in ("intro", "down", "outro")
    if mist:
        storm *= .12
    go = max(storm,s.drive*min(1.,t/16))
    if mist:
        go *= .12
    elif kind == "up" and not s.drops:
        go *= .57
    build = min(1., .16+.84*max(0.,s.togo)/8)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    if e.snap:
        st["wind"] = -st["wind"]
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.18))
    bass,k,a = st["bass"],st["kick"],st["snap"]
    if h.note or s.drop:
        st["strikes"] = st["strikes"][-1:] + [[0.,1.45*(h.pitch-.5)]]
    # The aperture takes a bar at a time to open. Wind moves the hole, never the cloud.
    widening = min(1., (int(t//4)+1)/12)
    target = .12+.55*widening+.57*storm+.22*e.lift+.23*bass
    st["hole"] += (target-st["hole"])*(1-np.exp(-dt/(.18 if burst else 1.5)))
    x,z = st["x"],st["z"]
    cx = .38*np.sin(np.pi*t/16) if storm<=.6 else .36*side*np.cos(np.pi*s.since/4)
    cz = .81-.37*storm
    radius = np.sqrt((x-cx)**2+(z-cz)**2)
    gap = radius-st["hole"] + (.06+.10*e.air)*st["rough"]
    # A torn, thinning hem at the opening, with only scraps of white left on the drop.
    sheet = np.clip(gap*14,0,1)*np.clip((z+.2)*4,0,1)
    sheet *= np.where(st["crossing"],.38,1.)
    light(rgb,st["roof"],c["chalk"],sheet*(.19+.15*e.voice)*(1-.87*storm))
    edge = stripe(gap,.075+.035*bass)
    light(rgb,st["roof"],c["ice"],edge*(.57+.24*e.air))
    light(rgb,st["roof"],c["cobalt"],stripe(gap+.27,.10)*(.26+.72*go))
    light(rgb,st["roof"],c["glint"],stripe(x-.84*np.sin(np.pi*t/8),.038)*st["front"]*(1-storm))
    # Thin fingers of cloud stretch unevenly down each strand.
    p,near = st["post"],st["near"]
    y,lean = st["down"],st["drift"]
    sh = st["shear"]*slant
    veil = .10+.24*st["fibre"]+.115*lean*np.sin(np.pi*t/8)+.24*e.lift
    wisps = np.clip((veil-y-sh)*11,0,1)
    light(rgb,p,c["chalk"],wisps*near*(.37-.33*storm))
    light(rgb,p,c["ice"],stripe(y+sh-veil,.04)*near*(.42+.48*h.level)*(1-storm))

    # The first eight beats shed an entire cloud in sheets, each a beat behind the next.
    if burst > .01:
        delay = .13*lean+.18*(~near)
        fall = y+sh if not second else 2*np.minimum(y,1-y)+sh
        train = (fall+delay-s.since*1.13+.6)%1.2-.6
        light(rgb,p,c["cobalt"],stripe(train,.255)*burst)
        light(rgb,p,c["ice"],stripe(train+.24,.052)*burst)
    # Broken kick pattern. In the answer, the rear shaft folds back into the front.
    if go > .14:
        fall = y + sh + .13*side*lean + .08*(~near)
        if style == 1:
            fall = np.where(lean==slant,fall,1-fall)
        elif style == 2:
            fall = 2*np.abs(fall-.5)
        elif style == 3:
            fall = np.where(near,1-fall,fall)
        d = .06+1.32*k-fall
        shaft = np.clip(1-d/.48,0,1)*np.clip(32*d,0,1)
        light(rgb,p,c["cobalt"],shaft*go*1.28)
        light(rgb,p,c["ice"],stripe(d,.052)*go)
        # On the bass, the puddle spreads first one way and then the other.
        r = st["r"]
        swell = .25+.67*bass+.22*st["bank"]*slant+.19*storm
        water = stripe(r-swell,.095+.097*bass) * (st["edge"]|st["lace"])
        light(rgb,st["base"],c["cobalt"],water*go*(.62+.52*bass))
        line = .93-.36*bass+.14*lean*st["wind"]+.07*np.sin(np.pi*t/2)
        light(rgb,p,c["cobalt"],stripe(y-line+sh,.066+.048*bass)*go*np.where(near,1.,.56))
        # The snare throws a fork of frost out of that puddle.
        crack = r-1.64*a-.19*st["bank"]*st["wind"]
        shards = stripe(crack,.164)*(.42+.58*(st["chips"]>.32))
        light(rgb,st["base"],c["ice"],shards*go)
        spray = stripe(y+sh-1+1.24*a,.088)*(near | (lean==side))
        light(rgb,p,c["chalk"],spray*go*.87)
    rgb *= s.light*build*(1-.21*h.level)

    # Notes make separate expanding, glass-edged holes in the ceiling.
    for agepos in st["strikes"]:
        age,pos = agepos
        agepos[0] += dt
        if age > 2.3:
            continue
        rnote = np.sqrt((x-pos)**2+(z-.93)**2)-(.13+.76*age)
        power = np.exp(-age*1.05)*s.hero_light*(.52+.48*build)
        light(rgb,st["roof"],c["cobalt"],stripe(rnote,.177)*power*1.12)
        light(rgb,st["roof"],c["glint"],stripe(rnote+.072,.055)*power)
        ice = stripe(y+sh-.92*age+.22*np.abs(lean-pos),.078)
        light(rgb,p,c["ice"],ice*near*power)
    rgb *= alive*(1+.29*burst)
