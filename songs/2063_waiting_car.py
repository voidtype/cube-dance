"""Here For You. Amber hazards tick on a waiting getaway car. The grille
revs under them while street lamps go out in pairs and a voice appears
in the rear-view mirror. A door slams, both headlights tip up white and
the street flies backwards. After the second wait the car takes a bend,
banking from one headlight to the other with the bass.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Here For You - Bingo Players Remix", "artist": "Gorgon City/Laura Welsh/Bingo Players", "bpm": 128.0, "seconds": 299}
SWATCHES = {"hazard": "#ff6800", "beam": "#d6fbff", "street": "#008cbd",
            "smoke": "#717989", "tail": "#fa1204"}
KNOBS = {"throttle": Knob(1.,.3,2.), "focus": Knob(1.,.48,1.5)}
PADS = {"high beam": Pad("fire","beam"), "park": Pad("hold","hazard")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    deep = cube.rails & (np.abs(z)<np.abs(x))
    hood = (z>0) & ~deep
    i = np.flatnonzero(hood)
    j = np.flatnonzero(deep)
    k = np.flatnonzero(~hood & ~deep)
    # Distance to the nearest headlamp, including the bends in its glass.
    lens = np.sqrt((1-np.abs(x[i]))**2+(1+y[i])**2+(1-z[i])**2)
    return dict(hero=Hero("voice",310,880),score=Score(), t=0., beat=0., start=0,
                front=(i,x[i],y[i],lens,cube.posts[i],cube.diagonals[i],
                       cube.rails[i] & (y[i]<0),cube.rails[i] & (y[i]>0)),
                roads=(j,(1-z[j])*.5,np.sign(x[j]),y[j]>0),
                back=(k,x[k],y[k],cube.posts[k],cube.rails[k] & (y[k]<0)),
                travel=0., speed=0., ignition=99., gear=0, coast=0., waiting=False,
                rev=0., kick=9., clap=9., door=1, note=9., side=1, pitch=.5, wheel=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(t=0.,beat=0.,start=0,travel=0.,speed=0.,ignition=99.,gear=0,
                 coast=0.,waiting=False,rev=0.,kick=9.,clap=9.,note=9.,wheel=0.,
                 hero=Hero("voice",310,880))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["beat"] = 0. if e.beat else v["beat"]+b
    v["ignition"] += b
    v["coast"] = v["coast"]+b if s.drive<.38 else 0.
    if v["coast"]>8 and v["gear"]:
        v["waiting"] = True
    # On a cue into a later verse the driver is already out on the road.
    if not v["gear"] and f.track and f.track.phrase and not s.drop:
        past = [p.kind for p in f.track.phrases if p.time < f.track.phrase.time]
        if "chorus" in past:
            v["gear"] = max(1,past.count("bridge"))
    # There is a second getaway outside the marked chorus.
    if s.drop or (v["waiting"] and s.drive>.78 and (e.beat or e.kick)):
        v.update(gear=v["gear"]+1,start=e.beats,ignition=0.,waiting=False,travel=0.)
    if f.pad["high beam"].pressed:
        v["ignition"] = 0.
    age = v["ignition"]
    launch = min(1.,max(0.,(10-age)*.5))
    go = max(s.drive,launch)
    want = max(launch,go if v["gear"] and not v["waiting"] else 0.)
    if f.pad["park"].held:
        want = 0.
    v["speed"] += (want-v["speed"])*(1-np.exp(-b/(.18 if want else 1.35)))
    speed = float(v["speed"])
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["door"] *= -1
    v["note"] += b
    if h.note:
        v.update(side=-v["side"],pitch=h.pitch,note=0.)
    v["rev"] += (e.rumble-v["rev"])*(1-np.exp(-b/.12))
    rev = float(v["rev"])
    v["travel"] += b*f.knob["throttle"]*(.035+speed*(.56+.79*rev+.43*e.thump))
    road = float(v["travel"])
    n = e.beats-v["start"]
    turn = 1 if n//8%2 else -1
    lane = n//16%2
    scene = (n//32+v["gear"])%4
    steer = turn*(.21+.52*rev) if v["gear"]>1 else .35*turn*lane
    v["wheel"] += (steer-v["wheel"])*(1-np.exp(-b/.8))
    wheel = float(v["wheel"])
    alive = min(1.,.1+3.5*f.energy)
    build = min(1.,max(0.,s.togo/8))
    level = s.light*alive*(.19+.81*build)
    phase = (n+min(1.,v["beat"]))%2
    tick = min(1.,max(0.,(.87-phase)*5))
    i,x,y,d,post,cross,grille,roof = v["front"]
    # The engine grille opens from the centre with the sub and its
    # alternating chrome bars spring outwards on the kick.
    ax = np.abs(x)
    thrust = min(.94,.04+v["kick"]*1.44)
    piston = (np.abs(ax-thrust)<.23)*max(0.,1-v["kick"])*grille
    slots = (np.cos(29*x+turn*.62*e.thump)>.06) & (ax<.21+.65*rev)
    blue = grille*slots*(.45+.5*rev)+piston*(.55+.45*go)
    # Hazards give way to two hard cones of headlight. One gets
    # shorter as the driver leans into a turn.
    glass = (d<.38+.19*e.thump) & ((d>.105) | cross)
    amber = glass*(.26+.74*tick)*(1-speed)
    reach = (.46+.52*rev+.39*e.thump+.37*launch)*f.knob["focus"]
    cone = np.clip((reach*(1+wheel*x)-d)*12,0,1)*post
    beam = speed*(.9*glass+cone*(.39+.46*e.thump))
    # Bright reflections skim up through the beam, a dark band
    # immediately behind each one. During the bend they cross.
    sweep = np.abs(y+.86-1.76*((road*.72)%1)+wheel*x)
    beam *= np.where(post & (sweep<.24), .16, 1.)
    blue += (post & (sweep<.12))*speed*.86
    beam += max(0.,1-age*1.6)*glass
    # A snare slams a door from the top hinge down to the headlamp.
    hinge = np.abs(y-.76+min(1.7,2.6*v["clap"]))
    slam = (hinge<.37)*post*(x*v["door"]>0)*max(0.,1-v["clap"])
    blue += slam*(.55+.45*go)
    # Pools of amber go out, outermost first. Once moving, the
    # overhead lights slide past the windscreen in perspective.
    lamps = (np.cos(14*x)>.20) & (ax<build)
    amber += roof*lamps*(1-speed)*(.36+.38*e.air)
    reflection = np.cos(10*x+road*5*turn)
    blue += (reflection>.38)*roof*speed*(.51+.33*rev)
    shape = np.empty((len(i),3),np.float32)
    for a in range(3):
        shape[:,a] = (amber*c["hazard"][a]+blue*c["street"][a]+beam*c["beam"][a])*level
    # A word in the mirror, then its glint pitches down one side window.
    mirror = np.abs(x-.39*v["side"]*(1-v["pitch"]))
    glint = post & (x*v["side"]>0) & (np.abs(y-.7+v["note"]*.98)<.19)
    voice = max(h.level,np.exp(-v["note"]/.43))
    clear = (mirror<.18+.24*voice) & roof
    shape[clear] *= .23
    shape[clear | glint] += c["beam"]*((.32+.68*voice)*s.hero_light*alive)
    rgb[i] = shape

    j,z,sign,top = v["roads"]
    # Dashed lane markings and the long line of lamps overtaking
    # them. At the slam both sides of the street break loose together.
    stripe = np.cos((z-road)*(8 if lane else 13)+sign*wheel*4)
    skid = np.cos(7*(z-road*1.6)+sign*turn)
    line = ((stripe>.52) & ~top)*speed
    block = ((skid>.59) & top)*speed
    door = (sign==v["door"]) & (np.abs(z-max(0.,.89-v["clap"]*1.5))<.18)
    lamp = (np.cos(z*16)>.69) & (z<build) & top
    rgb[j] = (line[:,None]*c["beam"]*.62+block[:,None]*c["street"]*.85+
              door[:,None]*c["hazard"]*go+lamp[:,None]*c["hazard"]*(1-speed)*.39)*level
    k,x,y,post,low = v["back"]
    cloud = np.cos(9*y-2.15*v["t"]+x*2)
    exhaust = post & (y<-.12) & (cloud>.12) & (x*turn>0)
    tail = low & (np.abs(x)>.44+.22*(1-rev))
    reflection = post & (np.cos(8*y-6*road+3*x)>.61) & (x*turn>0 if scene%2 else y>.1)
    rgb[k] = (exhaust[:,None]*c["smoke"]*(.48+.35*rev)*(1-speed)+
              tail[:,None]*c["tail"]*(.28+.5*e.thump)+
              reflection[:,None]*c["street"]*speed*.58)*level
