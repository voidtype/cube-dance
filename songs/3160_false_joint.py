"""Could This Be Real? Three beams in false perspective. Each has a
triangular mitre, a dark cut and a loose end that seems to join its
neighbour through the back. The lead nudges a glass marble downhill
over every gap. A kick telescopes the beams, the sub pries them apart
and a snare exposes the missing depth. On the drop the marble shoots
straight over the cut, taking the whole construction round with it.
The next time the far copy peels away and spins the opposite way."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Could This Be Real - Sub Focus DnB Remix", "artist": "Sub Focus", "bpm": 174.0, "seconds": 266}
SWATCHES = {"bone": "#ffedce", "brick": "#ff300d", "blue": "#163bff",
            "glass": "#00d6ff", "glint": "#f3ffff"}
KNOBS = {"gravity": Knob(1., .35, 1.85), "crack": Knob(1., .3, 1.45)}
PADS = {"leap": Pad("fire", "glass"), "inside out": Pad("toggle", "blue")}


def setup(cube):
    x,y,z = cube.xyz.astype('f').T
    # A mitre is two outer edges of the corner truss and just one
    # of its two diagonals. Leave the other half completely black.
    ax,ay = abs(x),abs(y)
    tri = np.zeros(cube.n,bool)
    # The production truss has inset strips. Measure the slope of
    # each whole run so we don't just clip its centre at the nominal seam.
    for run in cube.runs:
        if not cube.corners[run.start] or np.ptp(z[run])>.035:
            continue
        dx = ax[run][-1]-ax[run][0]
        dy = ay[run][-1]-ay[run][0]
        if abs(dx)>.07 and abs(dy)>.07:
            tri[run] = dx*dy<0
        elif abs(dx)>.07:
            tri[run] = ay[run].mean()>1.15
        elif abs(dy)>.07:
            tri[run] = ax[run].mean()>1.15
    corners = np.flatnonzero(cube.corners & tri)
    corner = np.where(x>0,np.where(y>0,2,1),np.where(y>0,3,0))
    # Project each strip to a perimeter with three equal spans.
    arc = np.where(ay>ax,np.where(y<0,1.3+x,6.5-x),
                   np.where(x>0,3.9+y,9.1-y))*(3/10.4)
    near = np.flatnonzero(cube.edges & (z>.98)&(np.minimum(ax,ay)<1.01))
    far = np.flatnonzero(cube.edges & (z<-.98)&(np.minimum(ax,ay)<1.01))
    wings = np.flatnonzero(cube.rails & (abs(z)<1.01)&(ax>.98))
    return dict(hero=Hero("lead",363,590),score=Score(),corner=corner[corners],hinge=corners,
                front=near,back=far,side=wings,depth=(1-z[wings])*.5,arm=corner[wings],
                arc=arc,outer=(np.maximum(ax,ay)>1.26),z=z,stone=.3,roll=0.,speed=0.,
                spin=0.,wish=0.,kick=9.,snap=9.,note=9.,pitch=.5,turn=0,age=99.,
                second=False,bass=0.,t=0.,first=0,hit=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",363,590),stone=.3,roll=0.,speed=0.,spin=0.,
                 wish=0.,kick=9.,snap=9.,note=9.,pitch=.5,turn=0,age=99.,
                 second=False,bass=0.,t=0.,first=0,hit=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(first=e.beats,second=s.drops>1)
        if f.track and f.track.phrase:
            v["second"] |= any(p.kind=="chorus" and p.time<f.track.phrase.time
                               for p in f.track.phrases)
    if s.drop or f.pad["leap"].pressed:
        v.update(age=0.,spin=0.,wish=0.,stone=2.86,roll=.64,turn=0)
    else:
        v["age"] += b
    n = e.beats-v["first"]
    age,second = v["age"],v["second"] ^ f.pad["inside out"].active
    burst = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,burst)
    v["t"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["turn"] = (v["turn"]+1)%3
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    v["note"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.145 and v["note"]>.3):
        v.update(note=0.,pitch=h.pitch,roll=v["roll"]+.18+.25*h.pitch,hit=v["hit"]+1)
    push = v["roll"]*(1-np.exp(-b/.16))
    v["roll"] -= push
    bass = v["bass"]
    way = -1 if second else 1
    # Always downhill. Speed picks up towards the low end of each
    # beam. The ball skips across the unlit space under its own steam.
    phase = (v["stone"]-v["spin"])%1
    v["speed"] += ((.062+.18*go+.19*phase+.22*bass)-v["speed"])*(1-np.exp(-b/.37))
    v["stone"] = (v["stone"]+way*(push+b*v["speed"])*f.knob["gravity"])%3
    if age<8:
        v["wish"] -= way*b*(.37 if second else .26)
    elif e.beat and go>.45 and n%2==0:
        v["wish"] += (.25 if n//8%2 else -.25)*(2 if s.scene%3==1 else 1)
    v["spin"] += (v["wish"]-v["spin"])*(1-np.exp(-b/.27))
    spin = v["spin"]+.09*np.sin(.73*v["t"])
    kick = np.exp(-v["kick"]/.34)
    clap = np.exp(-v["snap"]/.45)
    pull = np.clip(s.togo/8,0,1)
    note = max(np.exp(-v["note"]/.43),h.level*.82)
    light = s.light*(.22+.78*pull)*(1+.49*burst)
    open_ = (.10+.21*bass+.1*(1-go)) * f.knob["crack"]
    paint = np.stack([c["bone"]*.64,c["brick"],c["blue"]])
    if second:
        paint = paint[[2,0,1]]
    # Parallax. The loose end appears at the rear just as it leaves
    # the front, and slides out of register on a snare.
    for rear,i in enumerate((v["front"],v["back"])):
        p = v["arc"][i]
        q = (p-(spin if not rear or not second else -spin))%3
        index = q.astype(np.int32)%3
        along = q-index.astype("f")
        loose = index==v["turn"]
        gap = open_+.23*clap*loose-.095*kick
        limit = .79+.15*kick+.05*burst
        if rear:
            d = abs(along-.20*clap-.07)
            active = (d<.086+.17*burst)&(loose | (burst>.06) | ((n//16%2==1)&(index!=0)))
            power = active*(.37+.25*go+.22*burst)*go
            if second:
                index = (index+1)%3
        else:
            # Each front beam slides bodily into its joint on the
            # kick. In the pause just one complete beam remains.
            body = (along>gap)&(along<limit)
            toe = abs(along-limit-.072)<.032
            selected = index==v["hit"]%3
            strength = np.where(selected | (go>.39),1.,.38*v["outer"][i])
            power = (body*(.58+.22*bass+.28*kick)+toe*.81)*strength
            power *= np.where(v["outer"][i],1.,.72+.28*go)
        rgb[i] += paint[index]*(power*light)[:,None]
    # The three mitres. The missing fourth changes places with one
    # of them when the long side rolls over. Second time, a fourth
    # corner at the back makes the impossible join.
    i = v["hinge"]
    joint = (v["corner"]-int(np.floor(spin*4/3)))%4
    front = v["z"][i]>0
    seen = np.where(front,joint!=3,(joint==3)&(second or burst>.2))
    rgb[i] += paint[joint%3]*(seen*(.64+.44*kick+.26*clap)*light)[:,None]
    # Depth rails are exposed by the clap. The bass pushes the
    # broken ends forward while the far triangle is turning.
    i = v["side"]
    a = v["depth"]
    pair = v["arm"]%2==(v["turn"]%2)
    crack = abs(a-1.42*v["snap"])<.20
    reach = abs(a-(.8-.59*bass))<.128+.13*burst
    rgb[i] += light*((crack*pair*max(0.,1-v["snap"]))[:,None]*c["bone"]+
                     (reach*go*(~pair | (burst>.1)))[:,None]*c["blue"])
    # A dark socket travels with the ball. It bores right through
    # the masonry so the glass reads even over the bone beam.
    if second and burst:
        # The second marble rolls out from behind the first, crossing
        # through the joint as the two beams slide apart.
        i = v["back"]
        d = abs((v["stone"]+v["arc"][i]+1.5)%3-1.5)
        rgb[i] += ((d<.18)*burst*.82)[:,None]*c["glass"]
    for i in (v["front"],v["hinge"]):
        d = (way*(v["stone"]-v["arc"][i])+1.5)%3-1.5
        width = .088+.065*note+.049*burst
        mask = (abs(d)<width+.067)&(v["z"][i]>0)
        j = i[mask]
        r = d[mask]
        ball = abs(r)<width
        rgb[j] = ((ball[:,None]*c["glass"]*(.79+.48*note)+
                   (abs(r+.33*width)<.22*width)[:,None]*c["glint"])*s.hero_light*(.55+.45*pull))
    rgb *= min(1.,.14+f.energy*3)
