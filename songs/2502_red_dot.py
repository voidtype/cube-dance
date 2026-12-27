"""A cat and a laser pointer. Two lemon eyes close on a single red dot
along the front skirting board. The bass coils a striped tail. On each
vocal chop the paws land exactly where the dot used to be. In the gaps
the dot freezes and only the tail gives the game away. At the drop the
dot splits up the walls. Later the decoys cross on the roof, and finally
the cat takes a short cut and chases its own tail the other way."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Make You Wanna", "artist": "Ta-ku", "bpm": 130.5, "seconds": 149}
SWATCHES = {"dot":"#ff0013", "fur":"#6b27cd", "tabby":"#b079ff",
            "eyes":"#fff851", "claw":"#ffdade"}
KNOBS = {"tail":Knob(1.,.45,1.55), "skitter":Knob(1.,.45,1.7)}
PADS = {"pounce":Pad("fire","eyes"), "decoys":Pad("hold","dot")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Signed distance around the front from the middle of the floor.
    depth = cube.rails & (np.abs(z)<np.abs(x))
    u = np.where(cube.posts,np.sign(x)*(1+y*.5),np.where(y>0,np.sign(x)*(2-np.abs(x)*.5),x*.5))
    # Project each corner diagonally so an eye entering the lacing
    # stays visible all the way to the next straight section.
    corner = 1+.5*np.sign(y)+.5*(y-np.sign(y)*np.abs(x))
    u = np.where(cube.corners,np.sign(x)*corner,u)
    a = np.flatnonzero((z>.75)&~depth)
    rail = np.flatnonzero(depth)
    rear = np.flatnonzero((z<-.75)&~depth)
    return dict(score=Score(), hero=Hero("voice",285,960), front=a, path=u[a],
                rear=rear, echo=u[rear], rail=rail, distance=(1-z[rail])*.5,
                high=y[rail]>0, right=x[rail]>0, post=cube.posts[a],
                height=y[a], clock=0., spring=9., kick=9., swipe=9.,
                dot=.08, start=0, cat=-.35, leap=-.35, catch=.08, target=.08,
                facing=1, flip=1, count=0, low=0., game=0, claw=1, flare=9., pace=0.)


def wrap(d):
    return d-4*np.rint(d*.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,960), dot=.08, start=0, cat=-.35, leap=-.35,
                 catch=.08, target=.08, facing=1, flip=1, count=0, game=0, spring=9.,
                 kick=9., swipe=9., flare=9., low=0., pace=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["spring"] += b
    v["flare"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["swipe"] = 0. if e.snap else v["swipe"]+b
    if e.snap:
        v["claw"] *= -1
    if s.drop:
        v.update(game=s.drops, start=e.beats, dot=.05, cat=-.36, target=.05, flip=1)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["game"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+s.span*.3))
    n,game = e.beats-v["start"],v["game"]
    swap, back, scene = n//8%2,n//16%2,s.scene%3
    t,k,scratch = v["clock"],v["kick"],v["swipe"]
    launch = max(0.,min(1.,10-s.since))
    go = max(s.drive,launch)
    twins = max(launch,float(f.pad["decoys"].held),.74*s.storm*go*(game>0))
    v["low"] += (min(1.,1.3*e.rumble)-v["low"])*(1-np.exp(-b/.115))
    low = v["low"]
    thump = np.exp(-k/.29)
    v["pace"] += b*(.75+1.76*go+1.12*low)
    # Save the actual old position before moving the laser. The jump
    # cannot be steered once the hind feet have left the ground.
    jump = h.note or f.pad["pounce"].pressed or s.drop
    if jump:
        v["count"] += 1
        gap = wrap(v["dot"]-v["cat"])
        v["facing"] = 1 if gap>=0 else -1
        v.update(leap=v["cat"], catch=v["dot"], spring=0., flare=0.)
        if v["count"]%4==0 or (game>=3 and swap):
            v["flip"] *= -1
        stride = (.33+.58*h.pitch+.37*twins)*f.knob["skitter"]
        v["target"] = wrap(v["dot"]+stride*v["flip"])
    elif e.kick and v["spring"]>.45:
        v["target"] = wrap(v["target"]+v["flip"]*(.14+.22*go))
        v["flare"] = 0.
    if twins>.52:
        v["target"] = wrap(v["target"]+b*v["flip"]*(.42+thump*.49)*f.knob["skitter"])
    age = v["spring"]
    v["dot"] = wrap(v["dot"]+wrap(v["target"]-v["dot"])*(1-np.exp(-b/.092)))
    dot = v["dot"]+.026*np.sin(33*t)*e.air
    if age<.52:
        p = min(1.,age/.46)
        v["cat"] = wrap(v["leap"]+wrap(v["catch"]-v["leap"])*p*p*(3-2*p))
    else:
        gap = wrap(dot-v["cat"])
        if abs(gap)>.23:
            v["facing"] = 1 if gap>0 else -1
        move = max(0.,abs(gap)-.29)
        v["cat"] = wrap(v["cat"]+v["facing"]*min(move,b*(.16+.38*go+.56*twins)))
    face = v["facing"]
    i,u = v["front"],v["path"]
    rel = wrap(v["cat"]-u)*face
    # The rump wiggles before takeoff, then stretches into a long tail.
    wiggle = .058*np.sin(5.7*v["pace"])*(.3+.7*low)
    stretch = max(0.,1-abs(age-.23)*4)
    length = (.71+.39*low+.22*stretch)*f.knob["tail"]
    bands = (rel-.31+wiggle)/length
    fur = (rel>.075)&(rel<.44+wiggle+.15*stretch)
    tail = (bands>0)&(bands<1)
    rings = np.cos(bands*(25+scene*6)-v["pace"]*1.65)
    violet = fur*(.61+.32*low)+tail*(rings>-.28)*(.47+.38*go)
    pale = tail*(rings>.59)*(.53+.23*low)
    # The paws shoot past the eyes. The thump throws two red spots
    # out from the point of impact, even in the quieter verses.
    paws = np.abs(rel+.10+.23*stretch)
    pale += ((paws<.056)|((paws>.105)&(paws<.153)))*(.48+.5*np.exp(-age/.49))
    gap = np.abs(wrap(u-dot))
    streak = np.abs(gap-.09-1.27*k)
    red = (streak<.133)*max(0.,1.12-k*1.32)*(.34+.58*go)
    echo = -dot if game<2 else 2-dot if game==2 else dot+2
    decoy = np.abs(wrap(u-echo))
    red += twins*(decoy<.095+.105*thump)
    if launch or f.pad["decoys"].held:
        # Twin scratches up the walls, down on the final return.
        height = v["height"]*(-1 if game==3 else 1)
        lift = np.abs(height-1.61+2.5*abs((s.since%2)-1))
        red += twins*v["post"]*(lift<.37)*.83
    # Claws rake alternate pairs of depth rails, little pink tips on hats.
    j,q = v["rail"],v["distance"]
    pair = (v["right"]==(v["claw"]>0)) ^ (v["high"]&bool(swap))
    cut = q-1.47*scratch
    claws = ((np.abs(cut)<.11)|(np.abs(cut+.27)<.07))*pair*max(0.,1.12-scratch)
    hat = min(1.,3*e.air)*max(0.,1-abs(f.audio.beat-.49)*5)
    tuft = np.cos(q*24-v["pace"]*1.7)
    shade = (tuft>.35)*(v["high"]==bool(back))*(.25+.58*low)*go
    rgb[j] += c["fur"]*shade[:,None]
    rgb[j] += c["claw"]*((claws+.42*hat*(tuft<-.8))*(.35+.54*go))[:,None]
    rgb[j] += c["dot"]*((abs(q-.91+1.23*k)<.157)*go*(v['high']==bool(swap)))[:,None]
    j,q = v["rear"],v["echo"]
    # A shadow of the tail on the far wall. Decoys reverse behind it.
    behind = wrap(v["cat"]-q)*face
    ghost = (behind>0)&(behind<.25+.47*low)&(np.cos(behind*17)>.12)
    rgb[j] += c["fur"]*(ghost*go*.49)[:,None]
    rgb[j] += c["dot"]*((np.abs(wrap(q+echo))<.19)*twins)[:,None]
    rgb[i] += c["fur"]*violet[:,None]+c["tabby"]*pale[:,None]+c["dot"]*red[:,None]
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(.84+.23*launch)
    # A black mask round two gold eyes, then the one saturated laser dot.
    eye = np.abs(np.abs(rel)-.07)
    mask = np.abs(rel)<.16
    rgb[i[mask]] = c["eyes"]*((eye[mask]<.036+.014*h.level)*s.hero_light)[:,None]
    radius = .062+.045*np.exp(-v["flare"]/.36)
    spot = gap<radius+.056
    rgb[i[spot]] = c["dot"]*((gap[spot]<radius)*s.hero_light*1.35)[:,None]
    rgb[i[gap<.016]] += c["claw"]*(.44*s.hero_light)
    rgb *= min(1.,.25+3*f.energy)
