"""Tell the earth, and nobody else. A teal barber darts to and fro above a hole
in the front sill. Each syllable puts gold under the soil. Separate reeds grow
from it and steal the words, their heads nodding together before the drop.
The secret gets out: a pair of long, gold-lined donkey ears unfolds around the
roof corners. The break sends the whisper racing up whole banks of reeds.
Second time the ears flick down, catching the gold as it rains back to earth.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tell You What I Did", "artist": "Pola & Bryson/Zitah", "bpm": 174.0, "seconds": 209}
SWATCHES = {"reed": "#00b899", "barber": "#23fff1", "gold": "#ffad0b", "silk": "#fff4ac", "soil": "#bf4707"}
KNOBS = {"sway": Knob(1., 0., 1.7), "ears": Knob(1., .45, 1.28)}
PADS = {"whisper": Pad("fire", "gold"), "twitch": Pad("hold", "barber")}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    post = np.flatnonzero(cube.posts)
    floor = np.flatnonzero((y < -.7) & ~cube.posts)
    top = np.flatnonzero((y > .7) & ~cube.posts)
    # Unroll each ear from the outer post round its elbow and along the brow.
    ear = np.flatnonzero((z > .7) & (y > -.25) & (cube.posts | (y > .7)))
    u = np.where(cube.posts[ear], y[ear] - .8, np.where(cube.corners[ear], 0., .8-abs(x[ear])))
    return dict(hero=Hero("voice", 320, 960), score=Score(), x=x, y=y, z=z, post=post, floor=floor,
                ear=ear, u=u, inner=(z[ear]<.9) | cube.diagonals[ear], top=top, grain=a.grain,
                lane=a.lane[post].astype(np.float32), lace=cube.diagonals,
                path=np.where(abs(z)>abs(x), x, z), t=0., gust=0., kick=5., snap=5.,
                voice=5., height=.45, side=1, look=0., start=0, reply=False)


def paint(rgb, i, col, w):
    j = np.flatnonzero(w > .01)
    rgb[i[j]] += col * w[j, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=5., snap=5., voice=5., gust=0., t=0., start=0, reply=False, hero=Hero("voice",320,960))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v["start"] = e.beats
        v["reply"] = s.drops % 2 == 0
        if f.track and f.track.phrase:
            v["reply"] = any(p.kind == "chorus" and p.time < f.track.phrase.time for p in f.track.phrases)
    n = e.beats-v["start"]
    v["t"] += b
    t = v["t"]
    burst = min(1., max(0., (12-s.since)/3))
    go = max(s.drive, burst)
    wind = max(burst, s.storm if s.drops else 0.)
    v["gust"] += b*(.31+go*(.48+.53*e.rumble))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if h.note or f.pad["whisper"].pressed:
        v.update(voice=0., side=-v["side"], height=.22+.52*h.pitch)
    else:
        v["voice"] += b
    k, a, talk = v["kick"], v["snap"], v["voice"]
    heat = max(np.exp(-talk/.72), h.level)
    v["look"] += (v["side"]*v["height"]-v["look"])*(1-np.exp(-b/.22))
    x,y,z = v["x"],v["y"],v["z"]
    back = v["reply"] ^ (s.scene%3==2)
    # A scoop in the earth: the lips spring apart on kicks. The sub
    # thickens the root system, leaving the centre of the hole unlit.
    i = v["floor"]
    d = abs(v["path"][i])
    near = z[i]>.7
    gap = .10+.36*np.exp(-k/.57)+.11*heat
    root = (d>gap)*(d<gap+.11+.235*e.rumble)
    ribs = .44+.56*(np.cos(21*d-3*v["gust"]+.6*x[i])>-.12)
    weight = np.where(near,.64+.29*go, (.08+.39*go)*(z[i]>.04))
    paint(rgb,i,c["reed"], root*ribs*weight)
    paint(rgb,i,c["soil"], (d<gap)*near*(y[i]<-.9)*(.25+.51*heat))
    paint(rgb,i,c["barber"], (abs(d-gap)<.053)*weight*(.44+.43*e.thump))
    paint(rgb,i,c["reed"], v["lace"][i]*(z[i]>0)*(.33+.35*go))
    # Four trusses of uneven stalks. A build stills the wind and brings
    # the seed heads into line. A kick drives a sap front all the way up.
    i = v["post"]
    lane, side, front = v["lane"], np.sign(x[i]), z[i]>0
    u = .5+.63*y[i]
    sync = max(e.lift,burst*.84)
    bend = np.sin(v["gust"]+side*(1.1 if n//8%2 else .24)+lane*2.7)
    high = .29+.20*go+.17*wind+.11*e.rumble
    tip = high+(1-sync)*(.24*(lane-.5)+.16*bend*f.knob["sway"])
    tip = np.clip(tip,.18,.99)
    plant = np.where(front,1.,(.06+.51*go)*(lane<.48))
    if not s.drops and s.opened < 24:
        plant *= np.where(front | (lane < s.opened/28), 1., .12)
    stem = (u<tip)*((lane<.25) | (np.sin(18*u+6*lane-v["gust"])>.82))
    paint(rgb,i,c["reed"], stem*plant*(.32+.36*go+.20*e.rumble))
    head = abs(u-tip)
    paint(rgb,i,c["gold"], (head<.069+.027*wind)*plant*(.62+.32*wind))
    sap = 1.38*k-u
    paint(rgb,i,c["barber"], np.clip(1-abs(sap)/.19,0,1)*plant*go*.69)
    # The snare blows a plume off one bank and across the rafters.
    i = v["top"]
    q = v["path"][i]*(-1 if n//8%2 else 1)
    if back:
        q = 2*abs(q)-.8
    gust = .36 + 1.88*a - (q+1)
    husk = np.clip(1-abs(gust)/.54,0,1)*(.48+.52*(v["grain"][i]>.38))
    paint(rgb,i,c["silk"], husk*(.14+.52*go)*np.where(z[i]>.65,1.,.53)*(z[i]>-.1))
    hiss = (np.cos(17*q-3*v["gust"])> .12)*(v["grain"][i]<.41)*(z[i]>.04)
    paint(rgb,i,c["gold"], hiss*(.21+.58*e.air)*wind)
    # Ears hinge round the corners. One folds before its partner every
    # backbeat, then both stand upright together on the downbeat.
    i, limb = v["ear"],v["u"]
    bend = (x[i]*v["side"]>0) if n//16%2 else (x[i]<0)
    twitch = max(e.crack, float(f.pad["twitch"].held))
    length = (.37+.12*e.rumble+.10*heat-.30*twitch*bend)*f.knob["ears"]
    if back:
        limb = -limb*.78
    part = (limb>-.18-.21*twitch)*(limb<length)
    strength = max(wind, float(f.pad["twitch"].held))
    paint(rgb,i,c["gold"],part*(~v["inner"])*strength*.65)
    paint(rgb,i,c["reed"],part*v["inner"]*strength*.75)
    paint(rgb,i,c["silk"],(abs(limb-length)<.07)*strength)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.17*heat)
    # The little barber and the words: travel underground, then speak
    # through one stem. The second chorus pours them down both stems.
    i = v["floor"]
    spot = abs(x[i]-v["look"])
    paint(rgb,i,c["barber"], (spot<.086)*(z[i]>.74)*(.65+.4*heat)*s.hero_light)
    paint(rgb,i,c["silk"], (abs(abs(x[i])-.13-1.2*talk)<.097)*(z[i]>.7)*s.hero_light*.62)
    i = v["post"]
    line = 1-u if back else u
    word = abs(line-min(.89,talk*1.36+.08))
    call = np.where(side==v["side"],1.,wind*.78)
    paint(rgb,i,c["silk"],(word<.119)*call*plant*max(heat,np.exp(-talk/1.1))*.92*s.hero_light)
    rgb *= min(.83,.22+2.5*f.energy)
