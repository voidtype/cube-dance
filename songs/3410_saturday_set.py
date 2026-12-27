"""Saturday at the salon. Four pink dryers clop down to the bass, little rows
of rollers showing underneath. Each syllable parts a pair of lipstick stripes
and sends a scrap of gossip across the mirrors. The break leaves the front
pair whispering under hot hoods. Time's up on the drop. The hoods fly off
and four sets of tight curls spring up and fork over the roof. Next time
the curls meet over the aisle, then unroll in big alternating hair tosses.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "I See Girls (Crazy) - Tom Neville Radio Edit", "artist": "Studio B., Tom Neville", "bpm": 127.0, "seconds": 181}
SWATCHES = {"chrome": "#ffe4eb", "dryer": "#ff3996", "heat": "#fa3111", "lips": "#ff1036",
            "lilac": "#af55ff", "copper": "#ff6819", "platinum": "#ffdc95", "jet": "#463bcc"}
KNOBS = {"curl": Knob(1., .55, 1.75), "jaw": Knob(1., .3, 1.5)}
PADS = {"toss": Pad("fire", "lilac"), "gossip": Pad("fire", "lips")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Continue each post over its two roof beams, sharing the corners at the fork.
    i = np.flatnonzero(cube.posts | (y > 0))
    j = (x[i] > 0).astype(int) + 2*(z[i] < 0)
    length = np.where(cube.posts, y, 2-np.minimum(abs(x), abs(z)))[i]
    floor = np.flatnonzero((y < 0) & ~cube.posts)
    rail = np.flatnonzero((y > .78) & (z > .78))
    return dict(score=Score(), hero=Hero("voice", 326, 877), i=i, j=j, length=length,
                twist=np.arctan2(abs(z[i])-.90, abs(x[i])-.90).astype(np.float32),
                outside=(abs(x[i])+abs(z[i])>1.87), front=(j<2), cross=cube.diagonals[i],
                floor=floor, dist=np.minimum(abs(x),abs(z))[floor], near=z[floor]>.75, side=(z[floor]>0)&(abs(x[floor])>.83),
                rail=rail, across=x[rail], jaw=np.zeros(4, np.float32), talk=0, words=[],
                clock=0., spring=0., toss=99., slap=99., clop=99., start=0, visit=0, low=0.)


def ink(rgb, i, tone, value):
    a = np.flatnonzero(value > .012)
    rgb[i[a]] += tone*value[a,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 326, 877), spring=0., toss=99., slap=99., clop=99.,
                 words=[], start=0, visit=0, talk=0, low=0.)
        v["jaw"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        v["start"] = e.beats
        v["visit"] = s.drops
        if f.track and f.track.phrase and f.track.elapsed is not None:
            phrases = f.track.phrases
            v["visit"] = sum(p.kind=="chorus" and (not k or phrases[k-1].kind!="chorus")
                             for k,p in enumerate(phrases) if p.time <= f.track.elapsed) or s.drops
    n = e.beats-v["start"]
    reply, pair = n//8%2, n//16%2
    act = (s.scene+v["visit"])%3
    v["clock"] += db*(0 if f.freeze else -1 if f.reverse else 1)
    t = v["clock"]
    v["clop"] = 0. if e.kick else v["clop"]+db
    v["slap"] = 0. if e.snap else v["slap"]+db
    v["toss"] = 0. if s.drop or f.pad["toss"].pressed else v["toss"]+db
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.16))
    low = v["low"]
    throw = max(0., min(1., (9-s.since)/1.5))
    manual = max(0., min(1., 4-v["toss"]))
    go = max(s.drive, throw, manual)
    heat = max(0., 1-s.togo/24)
    loose = max(manual, throw, float(s.storm>.62 and s.drive>.4 and heat==0))
    v["spring"] += (loose-v["spring"])*(1-np.exp(-db/(.24 if loose else 1.6)))
    free = v["spring"]
    k = min(1., v["clop"]*1.5)
    kick = (1-k)**2
    slap = max(0., 1-v["slap"]*1.3)

    # A call on one chair and the answer on the other. Long vowels stay open.
    v["jaw"] *= np.exp(-db/.44)
    if h.note or f.pad["gossip"].pressed:
        v["talk"] ^= 1
        who = v["talk"]
        v["jaw"][who] = 1.
        v["jaw"][3-who] = .68
        v["words"] = v["words"][-3:]+[[0., 1-2*who, .09+.17*h.pitch]]
    v["jaw"][v["talk"]] = max(v["jaw"][v["talk"]], h.level*.76)
    i, j, u, front = v["i"], v["j"], v["length"], v["front"]
    weight = np.array([1., 1., .48*go, .48*go], np.float32)[j]
    answer = ((j%2)==reply)
    weight *= front | (v["outside"] & (answer | (throw>.1)))
    tilt = np.sin(t*np.pi/4+np.arange(4)*1.62).astype(np.float32)[j]
    # Chrome bowls descend in two pairs. The rim pushes the rollers together.
    bottom = .26+.27*(1-go)+.12*tilt-.21*kick*(.38+.62*answer)-.12*low
    rim = bottom+(1.78-bottom)*free
    shell = u-rim
    hood = (shell>0)*(shell<.67)*weight*(1-free)
    ink(rgb,i,c["dryer"]*(1-heat)+c["heat"]*heat, hood*(.39+.26*low+.21*kick))
    ink(rgb,i,c["chrome"], hood*((shell<.12)+.54*((shell>.56)&(shell<.69))))
    ink(rgb,i,c["dryer"], v["cross"]*weight*(.42+.52*e.air)*(1-free))
    roll = ((u+.29)*6.7-.39*kick)%1
    ink(rgb,i,c["heat"], (u>-.30)*(u<bottom-.05)*(roll<.59)*weight*(1-free)*(.51+.34*low))

    # The sprung set. Unwinding past the fork makes the ends meet like a bow.
    if free>.01:
        age = v["toss"]
        lift = .30*np.sin(age*5.5)*np.exp(-age*.59)
        big = v["visit"]%2==0
        swing = (answer if act==1 else ~answer if act==2 else 1.)
        reach = 1.20+.23*low+.22*tilt+.42*slap*swing+.34*big+lift-.24*kick
        # One side bows to the other between the big unison answers.
        reach -= (1-throw)*(.57+.24*np.cos(t*1.57))*(~answer)*(.6+.4*pair)
        end = -.29+(reach+.29)*free
        twist = v["twist"]*.76*(1-2*pair)
        loops = (u+.30)*(13.5+2.6*act)*f.knob["curl"]/(end+.53)
        wave = np.sin(loops+twist-3.1*t*(1-2*reply)+1.4*slap)
        body = (u>-.30)*(u<end)*weight*free
        lock = (wave>.05)*body*(.81+.22*low+.15*kick)
        palette = np.array([c["lilac"], c["copper"], c["platinum"], c["jet"]])
        a = np.flatnonzero(lock>.01)
        rgb[i[a]] += palette[j[a]]*lock[a,None]
        ink(rgb,i,c["chrome"], body*((wave>.88)*.39+(u>end-.12)*.82))
        ink(rgb,i,c["dryer"], v["cross"]*weight*free*(answer | (throw>.1))*(.45+.45*slap))
    # Chair pedals kick out from the feet. The clap sends combs back in.
    d = v["dist"]
    feet = go*(v["near"]+.48*v["side"]*(slap>.2))
    ink(rgb,v["floor"],c["dryer"], feet*(abs(d-(.93-.75*k))<.16)*(.32+.68*kick))
    ink(rgb,v["floor"],c["heat"], feet*(d>1-.36*low)*(.42+.50*low))
    ink(rgb,v["floor"],c["chrome"], feet*(abs(d-(1-slap))<.27)*slap*((d*9)%1<.56))
    rgb *= s.light*(1-.72*max(0.,1-s.togo/8))*(1-.15*h.shine)

    # Lipstick with a black opening and one hard glint on the lower lip.
    mouth = v["jaw"][j]
    p = u+.57-.056*tilt
    gap = .025+.147*mouth*f.knob["jaw"]
    lip = np.abs(abs(p)-gap)
    shine = weight*s.hero_light
    ink(rgb,i,c["lips"], (lip<.068)*shine*(.67+.53*mouth))
    ink(rgb,i,c["chrome"], (lip<.05)*(p<0)*shine*mouth)
    for word in v["words"]:
        word[0] += db*(1.22+.60*go+heat)
        delta = v["across"]*word[1]+.89-word[0]
        ink(rgb,v["rail"],c["chrome"], (abs(delta)<word[2])*s.hero_light*.91)
        ink(rgb,v["rail"],c["lips"], (abs(delta+.33)<.086)*s.hero_light*.85)
    v["words"] = [w for w in v["words"] if w[0]<2.4]
    rgb *= .19+.81*min(1., f.energy*3.6)
