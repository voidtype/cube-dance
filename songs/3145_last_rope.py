"""Hold On. Eight amber hands tug at a ribbed pewter dirigible, two ropes to a post.
Each sung syllable pulls one hand up and sends a knot of light along the rope.
As the hull lifts they drop off in pairs of staggered falls, leaving one streak
straight through the roof. The ground shrinks to a teal runway. In flight the
survivor swings under the ship, then skates along its keel. On the return lift
the whole ship rolls over and the last rope whips out of the other corner.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hold On - Sub Focus Remix", "artist": "Rusko, Amber Coffman", "bpm": 174.0, "seconds": 267}
SWATCHES = {"amber":"#ff8305", "hand":"#ffed99", "hull":"#87aaca", "sea":"#00c6b1", "wire":"#246c84"}
KNOBS = {"heave":Knob(1,.25,1.5), "wind":Knob(1,0,2)}
PADS = {"let go":Pad("fire","amber"), "rescue":Pad("hold","hand")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = np.abs(x) > np.abs(z)
    d = np.where(side,z,x)
    rope = (x>0)*2 + (np.abs(x)>.87) + (z<0)*4
    return dict(hero=Hero("voice",330,860), score=Score(), x=x,y=y,z=z,d=d,
                top=np.flatnonzero(cube.rails & (y>0)), earth=np.flatnonzero(cube.rails & (y<0)),
                post=np.flatnonzero(cube.posts), joint=np.flatnonzero(cube.corners),
                rope=rope, diag=cube.diagonals, side=side, t=0., phase=0., count=0, start=0,
                gust=0., kick=9., crack=9., grip=np.full(8,10.), launch=99., second=False)


def paint(rgb,i,colour,v):
    on = np.flatnonzero(v>.012)
    if on.size:
        rgb[i[on]] += v[on,None]*colour


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",330,860),kick=9.,crack=9.,launch=99.,count=0,start=0,gust=0.,second=False)
        a["grip"][:] = 10
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["t"] += b
    t = a["t"]
    if s.drop or f.pad["let go"].pressed:
        a.update(launch=0.,start=e.beats)
        if s.drop:
            a["second"] = s.drops%2 == 0
            if f.track and getattr(f.track,"phrases",None):
                a["second"] = any(p.kind=="chorus" and p.time < (f.track.elapsed or 0)-20*s.span
                                  for p in f.track.phrases)
    else:
        a["launch"] += b
    age = a["launch"]
    launch = np.clip((10-age)/2,0,1)
    go = max(s.drive,launch)
    flying = (launch>0 or (s.drops and s.calm<5 and s.togo>28)) and not f.pad["rescue"].held
    n = e.beats-a["start"]
    act = (n//32 + 2*a["second"])%4
    flip = (n//8%2 == 1) ^ a["second"]
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["crack"] = 0. if e.snap else a["crack"]+b
    a["phase"] += b*(.36+.8*go+.65*e.rumble)*f.knob["wind"]
    a["grip"] += b
    if h.note:
        a["count"] += 1
        a["grip"][(1,2,0,3)[a["count"]%4]] = 0
        a["gust"] = 1.
    a["gust"] *= np.exp(-b/.62)
    pull = a["gust"]
    wind = a["phase"]
    lift = np.clip(1-s.togo/32,0,1) if not f.pad["rescue"].held else 0.
    x,y,z,d = a["x"],a["y"],a["z"],a["d"]
    k,snap = a["kick"],a["crack"]

    # Keel and ribs. A snare rolls the exposed metal from bow to stern.
    i = a["top"]
    u = d[i]*(-1 if flip else 1)
    mid = .24*np.sin(.57*wind)+.18*np.sin(t*.38)
    if flying and act in (1,3):
        u = np.where(a["side"][i],-u,u)
    reach = .52+.19*e.rumble+.16*lift+.23*launch
    keel = (abs(u-mid)<reach) & ((y[i]>.88) ^ (flying and act>=2))
    rib = (np.cos((u-mid)*18-wind)>.2) & (abs(u-mid)<reach+.13)
    depth = np.where(z[i]>.7,1.,.56*(a["side"][i] & ((x[i]>0)==flip) & (go>.45)))
    if not flying:
        depth *= (y[i]>.88) | rib
    paint(rgb,i,c["hull"],np.where(keel,.48+.28*h.level,.66*rib)*depth)
    slash = abs(u+1.05-2.65*snap)
    paint(rgb,i,c["sea"],(slash<.36)*(.35+.75*go)*depth)
    paint(rgb,i,c["hand"],(slash<.09)*go*depth)

    # The runway shortens into the distance. A pair of landing lights
    # breaks away on every low hit, fanning towards both front feet.
    i = a["earth"]
    r = abs(d[i])
    runway = .25+.51*e.rumble if flying else .67+.1*np.sin(t*.4)
    if launch:
        runway = .88-.65*min(1.,age/3)
    marks = (r<runway) & (np.cos(r*22-3*wind)>.0)
    paint(rgb,i,c["sea"],marks*(.31+.48*go)*(z[i]>.26))
    wheel = abs(r-1.36*k)
    paint(rgb,i,c["sea"],(wheel<.235)*(z[i]>-.3)*(.28+.78*go))
    paint(rgb,i,c["hand"],(wheel<.076)*(z[i]>.7)*go)

    # Moorings. Distinct heights even when the two men share a post.
    i = a["post"]
    j = a["rope"][i]
    u = (y[i]+.77)/1.54
    front = z[i]>0
    weight = np.where(front,1.,.46*(abs(x[i])>.87))
    if not flying:
        order = np.array([5,8,7,4,2,6,1,3])[j]
        fall = np.maximum(0.,lift*8-order)
        tug = .09*np.sin(.55*wind+2.3*j)+.10*(j%2)+.13*e.thump
        hand = .11+.46*lift+.22*lift**2+f.knob["heave"]*(tug+.24*np.exp(-a["grip"][j]/.76))
        hand = np.clip(hand,.04,.9)-.83*fall**2
        gap = u-hand
        paint(rgb,i,c["wire"],(gap>.07)*(fall==0)*(abs(z[i])>.9)*((gap<.29)|(gap>.48))*weight*(.58+.24*go))
        paint(rgb,i,c["amber"],(abs(gap)<.076)*weight*(.82+.32*pull))
        paint(rgb,i,c["hand"],(abs(gap-.035)<.027)*weight)
        knot = abs(gap-a["grip"][j]*.96)
        paint(rgb,i,c["hand"],(knot<.08)*front)
    else:
        # The one remaining hand shoots through the roof. After takeoff the
        # loose ends lash downwards in the slipstream in staggered waves.
        selected = (x[i]>0)==flip
        sweep = wind*.77 + (x[i]>0)*np.pi*(act%2) + (z[i]<0)*1.2
        gust = .5+.34*np.sin(sweep)+.09*np.sin(2*sweep)
        if act>=2:
            gust = abs(2*gust-1)
        stream = abs(u-gust)
        paint(rgb,i,c["sea"],(stream<.069+.116*e.rumble)*weight*(.42+.42*go)*(~selected|~front))
        paint(rgb,i,c["hull"],(abs(u-1+1.42*snap)<.146)*weight*go*(~selected|~front))
        rope = front & selected
        head = .20+age*.69 if age<1.55 else .47+.24*np.sin(wind*.69)+.25*h.pitch
        if age>=1.55:
            head += .13*pull*f.knob["heave"]
        gap = head-u
        tail = np.clip(1-gap/(.34+.25*e.rumble+.3*launch),0,1)*(gap>=0)
        paint(rgb,i,c["amber"],rope*tail*(1.1+.27*launch))
        paint(rgb,i,c["hand"],rope*(abs(gap)<.08+.06*pull)*1.2)
        if age<1.55 or act in (1,3) or h.note or pull>.12:
            i = a["top"]
            travel = (1 if flip else -1)*(1-2*np.clip((age-1.1)/1.1,0,1) if age<2.2 else .63*np.cos(.8*wind))
            paint(rgb,i,c["amber"],(abs(x[i]-travel)<.22+.18*pull)*(z[i]>.7)*(.78+.5*pull))

    # Cross braces tension in opposing pairs. The second launch inverts
    # the lit side of the hull, pulling the lower anchors up after it.
    i = a["joint"]
    fore,high = z[i]>0,y[i]>0
    cross = a["diag"][i]
    chosen = (x[i]>0)==flip
    taut = chosen ^ high ^ bool(n//16%2)
    paint(rgb,i,c["sea"],(~high)*((taut&cross)|((~taut)&(~cross)&(k<.48)))*(.19+.53*e.rumble+.32*e.thump)*fore)
    paint(rgb,i,c["hull"],high*((cross&taut)|((~taut)&(~cross)&(snap<.58)))*(.24+.56*e.crack+.22*go)*fore)
    paint(rgb,i,c["amber"],fore*chosen*(high==bool(flying))*(cross|bool(launch))*(.43+.66*pull+.49*launch))
    rgb *= s.light*(.18+.82*min(1.,s.togo/8))*(.21+.79*min(1.,f.energy*3))*(1+.32*launch)
