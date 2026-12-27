"""Knowing. A lone amber eye and its reflection in a two-way mirror.
The reflection follows every syllable a fraction late. Glimpses of long
blue coats behind the silver, first one, then two. At the drop the glass
goes clear and the observers are nose to nose with us. Next time their
reflections move first, and the eyes turn one by one towards the singer.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Knowing - Break Remix", "artist": "My Nu Leng, Charlie Bierman", "bpm": 172., "seconds": 301}
SWATCHES = {"coat":"#0055ef", "ice":"#39ceff", "glass":"#c9dfff", "eye":"#ff8b08"}
KNOBS = {"parallax": Knob(1.,0.,1.7), "silver": Knob(1.,.25,1.5)}
PADS = {"expose": Pad("fire","ice"), "look away": Pad("hold","eye")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    post = np.flatnonzero(cube.posts)
    rails = np.flatnonzero(cube.rails & (abs(z)>abs(x)))
    depth = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    corner = np.flatnonzero(cube.corners)
    # Each post has its own shoulders, collar and two separated legs.
    which = ((x[post]>0)*1 + (z[post]<0)*2)
    return dict(score=Score(), hero=Hero("voice",290,820), post=post, rails=rails,
                depth=depth, corner=corner, x=x, y=y, z=z, which=which,
                outer=abs(x[post])>.9, inner=abs(z[post])<.90,
                diagonal=cube.diagonals[corner], seen=np.zeros(4,np.float32),
                after=np.zeros((cube.n,3),np.float32),
                count=0, clock=0., expose=99., kick=99., slap=99., reveals=0,
                face=1, gaze=.08, copy=.08, note=99., look=0., start=0, bass=0.)


def paint(rgb,i,tone,light):
    j = np.flatnonzero(light>.012)
    rgb[i[j]] += tone*light[j,None]


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("voice",290,820), expose=99., kick=99., slap=99.,
                 note=99., start=0, count=0, reveals=0, gaze=.08, copy=.08, bass=0., look=0.)
        w["seen"].fill(0)
        w["after"].fill(0)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    w["clock"] += dt
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+dt
    w["slap"] = 0. if e.snap else w["slap"]+dt
    w["expose"] += dt
    w["note"] += dt
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-dt/.19))
    phrase = f.track.phrase if f.track else None
    if s.drop and (not phrase or phrase.kind=="chorus" or s.togo<.5):
        w["reveals"] += 1
        w.update(expose=0., start=e.beats)
    if f.pad["expose"].pressed:
        w.update(expose=0., start=e.beats)
    if h.note:
        w.update(note=0., gaze=.08+.84*(h.pitch-.4), count=w["count"]+1)
    w["copy"] += (w["gaze"]-w["copy"])*(1-np.exp(-dt/.31))
    if e.snap:
        w["face"] *= -1
    look = -1. if f.pad["look away"].held else w["face"]
    w["look"] += (look-w["look"])*(1-np.exp(-dt/.12))
    age = w["expose"]
    reveal = np.clip((13-age)/3,0,1)
    go = max(s.drive,reveal)
    n = e.beats-w["start"]
    # How far the interview has progressed. Turn the lights back down
    # whenever the low end falls away, even in a long loud verse.
    marked = w["reveals"]>0 and s.calm<5 and s.togo>8
    truth = max(reveal,go*(.57+.43*s.storm) if marked else 0.)
    pair = w["reveals"]>=2
    echo_first = pair and n//16%2==0
    witness = (n//8 + s.scene)%2
    side = 1 if witness else -1
    k,a,b = w["kick"],w["slap"],w["bass"]
    x,y,z = w["x"],w["y"],w["z"]
    hit = max(0.,1-k/.83)
    slap = max(0.,1-a/.87)
    tilt = f.knob["parallax"]*(.19*np.sin(.33*w["clock"])+.31*w["look"]*slap)
    # The room goes still in the first bars, then the mirror turns.
    go *= .43+.57*min(1.,s.opened/30+truth)
    # The pane hangs between front and rear. The bass bends it, while
    # the overhead strip and the desk lamp reflect on opposite sides.
    i = w["depth"]
    high = y[i]>0
    plane = tilt*x[i]+(.12+.34*b)*y[i]
    d = abs(z[i]-plane)
    silver = np.clip((.165+.105*b-d)*18,0,1)
    silver *= (1-truth)*f.knob["silver"]
    paint(rgb,i,c["glass"],silver*(.29+.41*go+.22*slap))
    run = np.where(high,a,k)
    ray = abs(z[i]-.81+2.15*np.minimum(.78,run))
    paint(rgb,i,c["ice"],(ray<.21)*np.clip(1.12-run,0,1)*go*(.68+.18*truth))
    # Two half-lamps. Kick forces the shutters apart under the table,
    # snare rips the strip light across the witness and back.
    i = w["rails"]
    near,top = z[i]>0,y[i]>0
    u = x[i]
    focus = np.where(near,1.,.07+.11*truth)
    slot = abs(u-.27*tilt)
    width = .22+.28*b+.12*go
    split = .12+.51*hit
    foot = np.clip((width*.46-abs(slot-split))*18,0,1)
    roof = abs(u-w["look"]*(.72-1.55*min(.9,a)))
    bar = np.clip((.16+.31*slap-roof)*24,0,1)
    lamp = np.where(top,bar*(.31+.69*slap),foot*(.56+.44*hit))*focus
    amber = (1-truth)*(.44+.51*go)
    paint(rgb,i,c["eye"],lamp*amber)
    paint(rgb,i,c["ice"],lamp*truth)
    paint(rgb,i,c["glass"],((slot<.16+.30*b)&top)*(.22+.25*go)*focus)
    # Fingers reach the glass at each corner. Only their diagonals
    # show through it until the room lights reverse.
    i = w["corner"]
    palm = np.where(y[i]>0,slap,hit)*go
    knock = (x[i]*w["look"]>0) | (y[i]<0)
    paint(rgb,i,c["ice"],palm*knock*(z[i]>0)*(.15+.34*truth))
    paint(rgb,i,c["glass"],w["diagonal"]*(z[i]>0)*(.1+.23*palm)*knock)
    # Independent observers. Head and shoulders stoop by different
    # amounts, their steps freeze into a single rank on the first drop.
    goal = np.array([.0,.0,.0,.0])
    goal[witness] = .08+.32*go
    goal[2+(1-witness)] = .15+.24*go
    if n//16%2 or w["reveals"]:
        goal[1-witness] = .09+.13*go
    goal[:2] += (1-goal[:2])*truth
    goal[2:] *= .64
    if pair:
        goal[2+witness] = max(goal[2+witness], .49*truth)
    w["seen"] += (goal-w["seen"])*(1-np.exp(-dt/(.045 if reveal else .66)))
    i,idx = w["post"],w["which"]
    rank = w["seen"][idx]
    offsets = np.array([0.,2.1,3.3,5.],np.float32)
    bend = (.07+.12*b)*np.sin(.73*w["clock"]+offsets)
    bend *= 1-reveal
    bend += .17*hit-.1*slap
    if pair:
        bend += np.array([.11,-.11,.07,-.07],np.float32)*w["look"]
    # Later they take turns crouching below the desk. A whole rank
    # steps sideways into the light on the second exposure.
    crouch = np.zeros(4,np.float32)
    if pair or (age>12 and marked):
        crouch[1-witness] = .24+.22*np.cos(1.57*age)
        crouch[2+witness] = .24-.22*np.cos(1.57*age)
    v = (y[i]+bend[idx]+crouch[idx]-.06*w["outer"])/(1-.53*crouch[idx])
    # A narrow sliver of a coat through the silver. The two eyes
    # should have nothing else behind them on this side of the glass.
    rank *= np.where((idx>=2) | w["outer"],1.,truth)
    rank *= np.where(idx>=2,.88,1.)
    head = abs(v-.55)<.135
    lapel = (v<.25)&(v>-.22-.14*b)
    legs = (v<-.54)&(v>-.78)&(~w["inner"])
    coat = (lapel | legs)*rank
    paint(rgb,i,c["coat"],coat*(.59+.4*b+.24*go))
    trim = (w["outer"] & lapel) | (abs(v-.22)<.068)
    paint(rgb,i,c["ice"],trim*rank*(.39+.58*truth))
    paint(rgb,i,c["ice"],head*rank*(.61+.38*go))
    paint(rgb,i,c["glass"],(abs(v-.59)<.04)*rank)
    rgb *= s.light*(.2+.8*np.clip(s.togo/8,0,1))*(1-.18*h.shine)
    # The near eye stays where the singer left it. Its double slides
    # into place late. When exposed it jumps into the observers' faces.
    lead = (x[i]*side>0) ^ echo_first
    pos = np.where(lead,w["gaze"],w["copy"])
    level = max(h.level,np.exp(-w["note"]/.47))
    pupil = abs(y[i]-pos)
    stare = (idx<2)*np.where(lead,1.,.50+.35*h.level)
    glint = (pupil<.085+.17*level)*stare*(.66+.55*level)*s.hero_light
    paint(rgb,i,c["eye"],glint*(1-truth))
    paint(rgb,i,c["glass"],(pupil<.05)*glint*(1-truth))
    mask = (idx==w["count"]%2)&(abs(v-.54)<.095+.124*level)
    paint(rgb,i,c["glass"],mask*truth*(.34+.68*level)*s.hero_light)
    rgb *= .28+.72*min(1.,3.6*f.energy)
    # A brief phosphor decay on the glass bridges rapid double hits.
    # The first exposure still has a hard leading edge.
    after = w["after"]
    np.minimum(rgb,1.,out=rgb)
    if age==0.:
        after[:] = rgb
    else:
        after += (rgb-after)*(1-np.exp(-dt/.19))
    rgb[:] = after
