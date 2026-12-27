"""Ready for the Weekend. The singer winds the next pink roller into a leaning
honey-blonde beehive. The kick rolls the loose ends in and a snare drives a
dark pin through the curls, silver hairspray following the comb.
The last pin lets a peacock bow fly open across the top. Its two ribbon ends
dance to the voice. On the return the bow comes up from under the whole do."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ready for the Weekend", "artist": "Calvin Harris/High Contrast", "bpm": 173.0, "seconds": 343}
SWATCHES = {"honey": "#ff9516", "glint": "#ffdc78", "roller": "#ff1676",
            "satin": "#008cff", "fold": "#02e1ee", "spray": "#ffe9fa"}
KNOBS = {"lean": Knob(1, 0, 2), "curl": Knob(1, .65, 1.45)}
PADS = {"bow": Pad("fire", "satin"), "spray": Pad("hold", "spray")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    post = np.flatnonzero(cube.posts)
    rail = np.flatnonzero(cube.rails & (z>-.64))
    side = np.abs(z[rail]) < np.abs(x[rail])
    return dict(score=Score(), hero=Hero("voice", 335, 1080), x=x, y=y, z=z,
                post=post, rail=rail, side=side, along=np.where(side,z[rail],x[rail]),
                trim=np.flatnonzero(cube.corners), lace=cube.diagonals,
                mist=cube.rng.random(cube.n).astype(np.float32),
                time=0., roll=0., press=9., pin=9., turn=1, call=0, pitch=.5,
                kick=9., show=99., bass=0., begin=0, look=0)


def lay(rgb, i, colour, light):
    j = np.flatnonzero(light > .005)
    rgb[i[j]] += colour * light[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",335,1080), time=0., roll=0., press=9., pin=9.,
                 kick=9., show=99., bass=0., call=0, begin=0, look=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["press"] += b
    v["show"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["pin"] = 0. if e.snap else v["pin"]+b
    if e.snap:
        v["turn"] *= -1
    if h.note or (h.on and abs(h.pitch-v["pitch"]) > .19 and v["press"]>.35):
        v.update(call=v["call"]+1, press=0., pitch=h.pitch)
    if s.drop:
        v.update(begin=e.beats, look=s.drops, roll=0.)
        if f.track and f.track.phrase:
            v["look"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    if s.drop or f.pad["bow"].pressed:
        v["show"] = 0.
    n = e.beats-v["begin"]
    act = (s.scene+v["look"])%4
    second = v["look"]>0 and v["look"]%2==0
    t, age, hit, pin = v["time"], v["show"], v["kick"], v["pin"]
    burst = min(1., max(0., (10-age)/2))
    go = max(s.drive, burst)
    voice = max(h.level, np.exp(-v["press"]/.44))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.15))
    bass = v["bass"]
    v["roll"] += b*(.12+.22*go+.61*bass+.24*voice)*f.knob["curl"]*(-1 if n//16%2 else 1)
    turn = v["roll"]
    bow = max(burst, s.storm*.95 if v["look"] and s.calm<5 else 0.)
    # The lower bow sweeps up the two posts, then the loops take turns
    # showing their lining as the whole head turns.
    low = second and age<2.
    lean = (.16+.1*go)*np.sin(t*(.55 if act==2 else .31))*f.knob["lean"]*(1-burst)
    swing = (.22+.26*(act==3))*np.sin(.78*t)*(1-burst)
    if age<2:
        swing = .18*np.sin(np.pi*age)
    i = v["post"]
    x, y, z = v["x"][i], v["y"][i], v["z"][i]
    front = z>0
    depth = np.where(front, 1., .36*go*(x*v["turn"]>0))
    # A coil wraps diagonally, with one broad dark gap between layers.
    tiers = 1.55+.48*(n//8%2)+.47*(act in (0,3))
    wind = y*tiers+turn+lean*x*2+.22*np.sign(x*z)
    ridge = abs(wind-np.rint(wind))
    height = min(.95, -.18+.008*s.opened+.42*go+.38*e.lift+.45*bow)
    bank = (y < height+lean*x) & (ridge < .105+.09*bass)
    grip = (abs(y-(.46*v["turn"]-.14*x))<.13) & (x*v["turn"]<1.2-2.8*min(pin,.85)) & (pin<.66)
    curl = bank*depth*(~grip)*(.46+.36*go+.18*e.thump)
    lay(rgb,i,c["honey"],curl)
    lay(rgb,i,c["glint"],(ridge<.048)*curl*.58)
    # Vocal roller with two pale rims. On alternate phrases the answering
    # roller hangs upside down on the other side.
    high = -.57+1.14*v["pitch"]+.12*np.sin(t*1.1)
    which = (x>0)==bool(v["call"]%2)
    d = abs(y-np.where(which,high, -high if n//8%2 else high-.24)-lean*x)
    tube = (d<.14+.12*voice)*front*(~grip)
    rgb[i[tube]] *= .12
    lay(rgb,i,c["roller"],tube*np.where(which, .66+.62*voice, .24+.5*voice))
    lay(rgb,i,c["spray"],tube*(d>.10+.12*voice)*voice*.82)
    tail = abs(y-(1.-min(1.,age*.65)*(.85+.66*voice+.37*x*np.sin(t)) if not low else -1.+age*.85))
    lay(rgb,i,c["satin"],(tail<.19+.15*burst)*front*bow*(~tube))
    lay(rgb,i,c["fold"],(tail<.065)*front*bow)
    if pin<.8:
        lay(rgb,i,c["glint"],(abs(y-.46*v["turn"]+.14*x)<.19)*(abs(x*v["turn"]-1+pin*3)<.42)*depth)

    i = v["rail"]
    a, side = v["along"], v["side"]
    top, near = v["y"][i]>0, v["z"][i]>0
    face = near & ~side
    # Loose ends spool in from the two bottom corners on each kick.
    dist = abs(a) if act!=2 else abs(a+.22*np.sign(v["x"][i]))
    spool = abs(dist-.84+1.65*min(.51,hit))
    foot = (~top)*np.where(face, 1., (.28+.42*go)*(v["x"][i]*v["turn"]>0))
    lay(rgb,i,c["roller"],foot*(spool<.22)*(hit<.84)*(.37+.68*go))
    lay(rgb,i,c["glint"],foot*(spool<.07)*(hit<.75)*.84)
    lock = abs(np.cos(5.1*a+turn*1.7))
    lay(rgb,i,c["honey"],foot*(lock<.25+.2*bass)*(.26+.6*bass))
    # The comb parts the crown, snare first, with spray on the high end.
    comb = abs(a-v["turn"]*(.8-1.9*min(.84,pin)))
    crown = top*np.where(face,1., .55*go*(v["x"][i]*v["turn"]<0))
    lay(rgb,i,c["honey"],crown*(lock>.84)*(1-.88*bow)*(.45+.39*go))
    lay(rgb,i,c["glint"],crown*(comb<.31)*max(0.,1-pin)*1.1)
    dust = 1. if f.pad["spray"].held else min(1., e.air*2.5)
    lay(rgb,i,c["spray"],top*(v["mist"][i]<.16*dust)*(np.sin(19*a-6*t)>-.15)*dust)
    # A knot, two hollow loops and doubled-over satin. At full stretch
    # the opened loops continue into the depth rails.
    loop = (top!=low)
    u = abs(a-swing)
    rim = .75+.14*np.sin(t*1.57)+.18*burst
    spread = np.where(side, (a>.62-.74*burst-.43*bass), near & (u<rim) & (u>.32))
    ribbon = loop & spread
    rgb[i[ribbon]] *= 1-.82*bow
    lay(rgb,i,c["satin"],ribbon*bow*(.81+.27*burst))
    lay(rgb,i,c["fold"],ribbon*bow*(abs(u-rim+.12)<.085)*.88)
    lay(rgb,i,c["fold"],loop*face*(u<.115)*bow*1.3)
    lay(rgb,i,c["satin"],(top==low)*side*(abs(a-.45*np.sin(1.57*t))<.34)*burst)
    i = v["trim"]
    front, top = v["z"][i]>0, v["y"][i]>0
    lay(rgb,i,c["satin"],front*(top!=low)*bow)
    lay(rgb,i,c["roller"],front*(top==low)*(.75*e.thump)*go)
    lay(rgb,i,c["spray"],v["lace"][i]*front*(top!=low)*max(e.crack, .48*burst)*.62)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*min(1.,.2+3*f.energy)
