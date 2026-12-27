"""A procession of ginger caterpillars on a white silk tightrope. Kele pulls
loops of silk out of the two front corners, each syllable tying a new knot.
At the hook one creature balks, the whole queue turns nose for tail in a
ripple and tumbles down to the grass. The next turn splits the file in two,
then the last one brings the garden up to meet it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Turn It Around", "artist": "Sub Focus/Kele", "bpm": 173.8, "seconds": 194}
SWATCHES = {"fur": "#ff6100", "sun": "#ffc02c",
            "thread": "#fffde1", "grass": "#55e108", "fern": "#079340"}


def setup(cube):
    g = Place(cube)
    # A single continuous coordinate round the roof, starting at the crowd's left.
    lap = np.zeros(cube.n, np.float32)
    for j, (a,b) in enumerate(((3,7),(7,6),(6,2),(2,3))):
        i, u = cube.route(a,b)
        lap[i] = j + np.where(g.corner[i], np.where(u < .5, .025, .975), u)
    roof = ~g.post & (g.y>0)
    floor = ~g.post & ~roof
    return dict(hero=Hero("voice",290,990), score=Score(), lap=lap,
                roof=roof, floor=floor, front=g.z>.76, post=g.post,
                down=1-g.up, grain=g.grain, side=np.sign(g.x),
                hedge=np.where(abs(g.z)>.78, abs(g.x),abs(g.z)),
                tuft=np.sin(49*g.x+36*g.z+g.grain*3), silk=g.lane>.52,
                clock=0., distance=0., sign=1, beat=0, stomp=9., clap=9.,
                advance=0., twine=[], voice=1, tension=0., bass=0.)


def step(x):
    return np.clip(x,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(clock=0., distance=0., sign=1, beat=0, stomp=9., clap=9.,
                  advance=0., twine=[], voice=1, tension=0., bass=0.)
    if s.drop:
        st["sign"] *= -1
        st["beat"] = e.beats
    st["stomp"] = 0. if e.kick else st["stomp"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    st["clock"] += dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt*11))
    st["tension"] += (h.shine-st["tension"])*(1-np.exp(-dt*.8))
    t, k, a = st["clock"],st["stomp"],st["clap"]
    block = (e.beats-st["beat"])//8
    big = min(1., max(0.,(17-s.since)/5))
    opening = not s.drops and e.beats<32
    go = max(big, s.drive*(.32 if opening else 1.))
    brake = min(1., max(0., (s.togo-.4)/7.6))
    bass = st["bass"]
    # Inch forward in two strokes per step. On the upstroke the backs arch.
    curl = .5+.5*np.cos(t*np.pi*2)
    pace = (.038+.123*go+.073*e.thump)*(.42+1.05*curl)*brake
    st["distance"] = (st["distance"]+dt*pace*st["sign"])%4
    st["advance"] = (st["advance"]+dt*(.068+.39*go+.16*bass)*brake)%1
    roof,floor,front,post = st["roof"],st["floor"],st["front"],st["post"]
    down,side,grain = st["down"],st["side"],st["grain"]
    # Each half-edge contains one creature. The head changes ends of
    # its body when the turn reaches it, before the feet catch up.
    lap = st["lap"]
    delay = (lap*2).astype(np.int32)*.32
    if s.drops == 2:
        delay = np.minimum(delay, 2.24-delay)
    mark = np.where(s.since < delay, -1., 1.).astype(np.float32)
    facing = st["sign"]*mark
    phase = (lap-st["distance"])*2
    if s.drops == 2 and block%4 < 2:
        phase = np.where(lap>2,(lap+st["distance"])*2,phase)
        facing = np.where(lap>2,-facing,facing)
    # Gravity takes the train at the front. The snare sends it up one
    # string while the other keeps spilling down. Later the sky and earth swap.
    invert = s.drops>=3 and block%2
    fall = 1-down if invert else down
    swing = side*(1 if block%2 else -1)
    trail = fall if s.drops<2 else np.where(swing>0,fall,1-fall)
    phase = np.where(post, (trail-st["advance"])*2 + .27*swing, phase)
    facing = np.where(post,1.,facing)
    walk = (phase-np.floor(phase)-.5)*facing
    length = .096+.049*curl+.046*bass+.05*big
    nap = .068*(grain-.5)
    fuzz = step((length+nap-abs(walk))*28)
    legs = .50+.50*(np.sin(walk*46+1.7*curl)>.05)
    head = step((.038-abs(walk-length+.018))*42)
    train = (lap<1.88) if block%2 else (lap>3.0)
    line = roof & (front | (go>.42) & (train | (big>.1) | (block%4==3)))
    line |= post & front & (go>.42) & ((swing>0) | (block%4>=2) | (big>.2))
    if go>.65 and (block%4==3 or big):
        line |= post & (swing<0)
    body = fuzz*legs*line
    nose = head*line
    silk = ((walk < -length) & (walk > -length-.13) & st["silk"] & line)*(.13+.23*st["tension"])
    # On the turn the silk unspools behind the leader.
    if big:
        turn = step(1-abs(s.since-delay)*1.5)
        silk += turn*roof*.44
        nose += step((.13-abs(fall-min(.94,s.since*.45)))*18)*post*big
    # Grass bends flat on the kick and springs back in a bow. In the last
    # chorus the bass brings the tips up the posts, over the descending file.
    gap = st["hedge"]
    tip = .22+.40*bass+.21*np.sin(.78*t+side*1.1)
    leaf = step((.125+.053*go-abs(gap-tip)+.087*st["tuft"])*19)
    bed = floor & (front | (go>.45) & ((swing>0) | (big>.3)))
    green = leaf*bed*(.40+.49*bass)
    stomp = step((.19-abs(gap-1+min(1.,k*1.36)))*14)*bed*step(1.28-k)*go
    shoot = step((.055+.18*e.thump+(.32 if s.drops>=3 else .12)*bass-(1-down))*20)
    green += shoot*post*(front | (big>.3))*go
    if big and s.drops>=2:
        # At each later turn the grass overtakes the file, starting on
        # opposing feet. A serrated edge follows the broad leaves upward.
        rise = (s.since*.5 + .42*(swing>0)) % 1.
        crest = 1-down-rise
        blades = step((.21-abs(crest+.05*st["tuft"]))*22)*post
        fringe = step((.067-abs(crest-.27))*30)*post
        stomp += (blades+.80*fringe)*big
        nose += step((.18-abs(gap-1+rise))*16)*floor*big
    # Snare snaps the slack taut in both hanging strings.
    snap = step((.093-abs(fall-1+min(1.,a*1.35)))*26)*post*(front | (big>.5))*step(1.1-a)*go
    silk += snap*.85
    if block%4>=2:
        silk += step((.06-abs(walk+.26))*32)*roof*e.air*.60
    force = min(1.,.36+2.2*f.energy)
    for i in range(3):
        rgb[:,i] += (body*c["fur"][i]*(.78+.25*go) + nose*c["sun"][i]
                     + silk*c["thread"][i] + green*c["fern"][i] + stomp*c["grass"][i])
    rgb *= force*s.light*(.26+.74*brake)*(1-.31*h.shine)
    # The sung line is a silk loop measured from a front corner down its
    # post and along the roof. It holds at the pitch, then slips free.
    if h.note:
        st["voice"] *= -1
        st["twine"] = [(st["voice"], h.pitch, 0.)]+st["twine"][:1]
    light = np.zeros_like(down)
    keep = []
    for j,(hand,p,age) in enumerate(st["twine"]):
        reach = .16+.53*p+.24*min(age,1)
        arc = np.where(post,down,lap if hand<0 else 1-lap)
        knot = step((.067+.028*h.level-abs(arc-reach))*40)
        loop = (post & (side==hand)) | roof
        light += knot*loop*front*max(0.,1.-age/1.4)
        age += dt*(.18 if j==0 and h.on else 1.34)
        if age<1.4:
            keep.append((hand,p,age))
    st["twine"] = keep
    rgb += light[:,None]*c["thread"]*s.hero_light*force*1.35
