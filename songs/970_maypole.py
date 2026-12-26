"""Eight dancers, four on each side of a maypole. Two scarlet ribbons pass
under two ice-white ones, twisting around the actual chords of each post.
The high hook tugs a knot out of the roof, the bass winds it tighter, and
the kick stamps two heels on the floor. At the drop they reverse and fling
the plait open. The second turn unpairs the dancers into a running figure eight.
"""
import numpy as np
from cube_dance.songkit import Score, Place, Hero

API = 1
SONG = {"title": "Dance", "artist": "Ben Nicky/Apollo", "bpm": 142.0, "seconds": 192}
SWATCHES = {"red": "#ff0029", "silk": "#dcefff", "shadow": "#800023",
            "glint": "#ffffff", "blue": "#2350ca"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    across = cube.rails & (abs(x)<.77)
    depth = cube.rails & ~across
    # Split the hoop at the midpoints of the horizontal beams. Each ribbon
    # travels around a corner instead of disappearing between beams.
    band = ~depth & ~cube.diagonals
    u = np.where(g.post, 2.-y, np.where(y>0,abs(x),4.-abs(x)))
    u = np.where(g.corner, np.where(y>0,1.,3.)+.5*(abs(x)-abs(y))*np.sign(y),u)
    lane = np.where(g.post,abs(x),abs(y))-.88
    twist = (.58*lane+.38*(abs(z)-.88))*np.sign(x)
    front = band & (z>0)
    rear = band & (z<0)
    # A pair of open loops from the front top centre down to each hip.
    fly = (front & (u<2.95))
    foot = across & (y<0)
    knots = cube.diagonals & (z>0)
    return dict(score=Score(), hook=Hero("lead",390,984), band=np.flatnonzero(band),
                along=u[band], lane=twist[band], hand=np.sign(x[band]), rear=rear[band],
                fly=np.flatnonzero(fly), arc=u[fly], wing=np.sign(x[fly]),
                floor=np.flatnonzero(foot), distance=abs(x[foot]), near=z[foot]>0,
                bows=np.flatnonzero(knots), opposite=(x[knots]*y[knots]>0),
                side=np.flatnonzero(depth), away=(.77-z[depth])/1.54, top=y[depth]>0,
                diagonal=x[depth]*y[depth]>0, step=9., clap=9., phase=.12, bob=0.,
                origin=0, notes=[], count=0, prior=0, low=0., pull=0.)


def colour(rgb, ix, hue, power):
    lit = np.flatnonzero(power>.004)
    v, p = power[lit].astype(np.float32),ix[lit]
    for k in range(3):
        rgb[p,k] += hue[k]*v


def render(f,rgb):
    a,c = f.state,f.colour
    h = a["hook"]
    s = a["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(step=9., clap=9., phase=.12, origin=0, notes=[], prior=0, low=0., pull=0., count=0)
        if f.track and f.track.elapsed is not None:
            a["prior"] = sum(l.kind=="chorus" and r.kind!="chorus" and r.time<=f.track.elapsed
                             for l,r in zip(f.track.phrases,f.track.phrases[1:]))
    if s.drop:
        a.update(phase=0., origin=e.beats, notes=[], step=0., clap=0.)
    n = max(0,e.beats-a["origin"])
    bar, scene = n//8%4,n//32%4
    visits = a["prior"]+s.drops
    spring = max(0.,min(1.,(12-s.since)/4))
    weight = max(s.drive,spring)
    life = min(1.,3.4*f.energy)
    a["step"] = 0. if e.kick else a["step"]+dt
    a["clap"] = 0. if e.snap else a["clap"]+dt
    a["low"] += (e.rumble-a["low"])*(1.-np.exp(-dt/.115))
    a["pull"] += (h.level-a["pull"])*(1.-np.exp(-dt/.22))
    a["bob"] += dt
    step,clap,bass,t = a["step"],a["clap"],a["low"],a["bob"]
    build = max(0.,1.-s.togo/24) if s.since>12 else 0.
    # The revellers pull in opposite directions until a heel-turn. A bass
    # accent winds up the cloth and changes its speed without a phase jump.
    direction = (-1 if visits%2 else 1)*(-1 if scene==2 else 1)
    speed = (.108+.245*weight+.105*bass+.085*(bar%2)+.20*spring)
    a["phase"] = (a["phase"] + direction*dt*speed) % 2
    hand,u = a["hand"],a["along"]
    # Moving the light across the three chords makes a physical over-under
    # crossing. The strand underneath has a black notch at the crossing.
    split = (visits>=2) != (bar>=2)
    turn = hand if split else 1.
    pitch = .5+.19*build+.055*bass-.105*spring
    lean = a["lane"]*(1.15+.62*a["pull"])
    bow = .11*np.sin(3.14*u + 1.57*t)*bass
    if scene in (1,3):
        bow += .12*np.sin(1.57*u-3.14*t)*hand
    p = pitch*u+lean+bow-a["phase"]*turn
    q = pitch*u-lean-bow+a["phase"]*turn+.5
    scarlet = np.abs(p-np.floor(p+.5))
    white = np.abs(q-np.floor(q+.5))
    over = ((np.floor(p+.5)+np.floor(q+.5)+bar) % 2)==0
    wide = .056+.032*weight+.025*spring-.018*build
    red = np.clip((wide*1.28-scarlet)*55+.5,0,1)
    silk = np.clip((wide*.81-white)*55+.5,0,1)
    red *= over | (white>wide+.026)
    silk *= ~over | (scarlet>wide*1.28+.027)
    visibility = np.where(a["rear"],.34*weight*(u>1.2)*(u<2.8),1.).astype(np.float32)
    brightness = visibility*(.61+.28*weight+.21*spring)
    colour(rgb,a["band"],c["red"],red*brightness)
    colour(rgb,a["band"],c["silk"],silk*brightness*(.48+.105*bass))
    # Heels stamp together then split, or hit the two ends of the rail
    # and run together on the answer.
    x = a["distance"]
    offset = abs((.77-x if bar%2 else x)-1.22*step)
    kick = np.clip((.22-offset)*13,0,1)
    colour(rgb,a["floor"],c["red"],kick*weight*(.65+.46*a["near"]))
    # A clap unspools a bow into a pair of tails. Low notes take up
    # the slack on the other pair. Hat ticks alternate the front crosses.
    back = a["away"]
    lead = a["diagonal"]==bool(n%2)
    if scene%2:
        lead = a["top"]==bool(bar%2)
    tail = np.clip((.193-abs(back-1.38*clap))*18,0,1)
    colour(rgb,a["side"],c["silk"],tail*weight*(.24+.48*lead))
    under = (back<.085+.48*bass) & ~lead
    colour(rgb,a["side"],c["shadow"],under*weight*(.71+.56*bass))
    tap = max(0.,1.-abs(f.audio.beat-.54)*6)*e.air
    cross = a["opposite"]==bool((n+scene)%2)
    colour(rgb,a["bows"],c["red"],cross*tap*weight)
    colour(rgb,a["bows"],c["silk"],(~cross)*np.exp(-clap/.29)*weight*.69)
    if spring:
        # Sashes fly free of the knot and trail over the side rails.
        burst = abs(back-.47-.33*np.sin(3.14*s.since))<.23
        colour(rgb,a["side"],c["red"],burst*spring*.93)
        colour(rgb,a["bows"],c["glint"],np.ones_like(cross)*.28*spring)
    rgb *= s.light*(1.-.79*build)*(.99-.28*h.shine+.22*spring)

    # Each new pitch fires its own knot. A white leading bead has a blue
    # underside, so it can be followed across both colours of ribbon.
    if h.note or s.drop:
        a["count"] += 1
        a["notes"] = a["notes"][-1:]+[[0.,float(h.pitch),(-1 if a["count"]%2 else 1),s.drop]]
    for knot in a["notes"]:
        age,note,side,big = knot
        pos = age*(1.42+.94*weight+.73*note)
        trail = pos-a["arc"]
        pair = 1. if big or bar==3 else np.where(a["wing"]==side,1.,.18)
        crest = np.clip((.123+.085*note-abs(trail))*20,0,1)
        loop = (trail>.20)*np.clip(1.-(trail-.20)/(.42+.28*note),0,1)
        colour(rgb,a["fly"],c["blue"],loop*pair*.86)
        colour(rgb,a["fly"],c["glint"],crest*pair*(.79+.19*h.level))
        knot[0] += dt
    a["notes"] = [k for k in a["notes"] if k[0]<2.65]
    rgb *= life*s.hero_light
