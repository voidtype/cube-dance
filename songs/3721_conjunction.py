"""Lady Love is the evening star courting a crescent. Each eight beats she climbs
nearer, her long rose train sparkling at each syllable. The bass pulls a plum
tide after her, the kick skips across its surface and claps send spray inland.
She slips behind the moon for exactly a bar. Only the rim blushes until she
breaks out of the horn and they sweep the roof together. Next eclipse there
are two horns facing one another and they part to let her through."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lady Love", "artist": "Oden & Fatzo, Camden Cox", "bpm": 126.0, "seconds": 174}
SWATCHES = {"plum": "#78117e", "blush": "#fc1657", "pearl": "#ffda91", "venus": "#ffedf4"}
KNOBS = {"Crescent": Knob(1, .6, 1.5), "Tide": Knob(1, .3, 1.6)}
PADS = {"Eclipse": Pad("fire", "blush"), "Twin": Pad("hold", "pearl")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Distance clockwise from the crown, measured round the square in half edges.
    r = np.maximum(abs(x), abs(y))
    u = np.where(abs(x)>abs(y), np.sign(x)*(2-y/r), np.where(y>0, x/r, 4-x/r))
    face = (abs(z)>.86) & (cube.corners | cube.posts | (abs(x)<abs(z)))
    i = np.flatnonzero(face)
    j = np.flatnonzero(~face)
    return dict(score=Score(), hero=Hero("voice", 300, 940), face=i, u=u[i], outer=r[i]>1,
                front=z[i]>0, lower=y[i]<0, post=cube.posts[i], up=y[i], depth=j, z=z[j],
                side=np.sign(x[j]), high=y[j]>0, lace=cube.diagonals[i],
                time=0., age=99., call=99., kick=99., snap=99., twirl=1, start=0, count=0,
                step=0., aim=0., note=.5)


def arc(u, centre):
    d = u-centre
    return abs(d-8*np.rint(d/8))


def draw(rgb, i, colour, strength):
    lit = np.flatnonzero(strength>.01)
    rgb[i[lit]] += strength[lit,None]*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(time=0., age=99., call=99., kick=99., snap=99., start=0, count=0,
                 step=0., aim=0., hero=Hero("voice",300,940))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["call"] += b
    if s.drop or f.pad["Eclipse"].pressed:
        v.update(age=0., start=e.beats, count=v["count"]+1, step=0., aim=0.)
        if s.drop and f.track and f.track.phrase:
            phrases = f.track.phrases
            v["count"] = max(s.drops, sum(p.kind=="chorus" and (not k or phrases[k-1].kind!="chorus")
                                         for k,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.15*s.span))
    if h.note:
        v.update(call=0., note=h.pitch, aim=v["aim"]+.16+.26*h.pitch)
    v["step"] += (v["aim"]-v["step"])*(1-np.exp(-b/.14))
    if e.snap:
        v["twirl"] *= -1
    t, age, n = v["time"], v["age"], e.beats-v["start"]
    debut = max(0., min(1., (13-age)/3))
    go = max(s.drive, debut)
    twin = v["count"]>=2 or f.pad["Twin"].held
    act = n//32%4
    way = -1 if twin else 1
    if n//16%2 and v["count"] and s.togo>=24:
        way *= -1
    eclipse = age<4
    voice = max(h.level, np.exp(-v["call"]/.32))
    # A night is a little rise and set. The last night ends at the dark limb.
    if age < 12:
        travel = np.clip((age-4)/8,0,1)
        moon = way*(-1+2*travel**.8)
        star = moon + way*(.90+.15*np.sin(travel*2*np.pi)+.42*np.exp(-abs(age-4)*2))
    elif s.togo < 24 or not v["count"] or s.calm>5:
        nights = min(3, n//8) if s.togo>=24 else max(0, 3-int(s.togo/8))
        moon = way*(-1+.30*np.sin(t*np.pi/4))
        star = moon-way*(3.85-.91*nights+.30*np.cos(t*np.pi/4))
    else:
        phase = np.pi*(age-12)/8
        if act == 0:
            moon = 1.34*np.cos(phase)
            star = moon + way*(1.12+.53*np.sin(2*phase))
        elif act == 1:
            moon = 1.05+.89*np.sin(phase)
            star = -moon-.36*np.sin(phase*2)
        elif act == 2:
            moon = 2.55*np.sin(phase/2)
            star = 4-moon+.38*np.sin(phase)
        else:
            moon = 1.38*np.cos(phase*2)
            star = -2.35*np.cos(phase)
    star += (.13+.22*go)*np.sin(v["step"]*2.6) + .32*(v["note"]-.5)
    # The tide has a bass-controlled waterline and bright kick ripples on the floor.
    i, u, front = v["face"], v["u"], v["front"]
    depth = np.where(front,1.,.32).astype(np.float32)
    sea = -.73 + (.17+.43*e.rumble)*f.knob["Tide"]+.23*np.sin(.8*t+1.7*u)
    water = v["post"] & (v["up"] < sea) & (front | (v["outer"] & (go>.65)))
    draw(rgb,i,c["plum"], water*depth*(.34+.63*go))
    ripple = arc(u,4)
    k = v["kick"]
    foam = np.clip((.28+.17*e.rumble-abs(ripple-.14-2.38*k))*17,0,1)*(front | v["outer"])
    draw(rgb,i,c["blush"],foam*depth*go*max(0.,1.1-k*.9))
    draw(rgb,i,c["pearl"],foam*(ripple>2.38*k+.25)*depth*go*max(0.,.8-k))
    # Reflected shafts break up with depth. The clap sends light from the front to the rear.
    j, z = v["depth"], v["z"]
    a = v["snap"]
    rings = abs(z-(.92-2.6*a))
    side = v["side"]*v["twirl"]
    high = v["high"]
    glint = np.sin(7*z + side*1.7 + t*(1.4+.5*(n//8%2))) > .94-.19*e.rumble
    draw(rgb,j,c["plum"],glint*(.25+.65*go)*np.where(high,.62,.95))
    draw(rgb,j,c["blush"],(rings<.31)*max(0.,1.-a)*go*((side>0)^high))
    draw(rgb,j,c["pearl"],(rings<.10)*max(0.,1.-a)*go*high)
    if debut:
        draw(rgb,j,c["blush"],high*(abs(z-.43*np.cos(age*1.57))<.35)*debut)
    rgb *= s.light*(.24+.76*min(1., max(0.,s.togo/8)))*(1-.19*voice)
    # The thin outside rail extends past the inner one at both ends of the crescent.
    for m in ([moon,-moon] if twin else [moon]):
        d = arc(u,m)
        reach = (.87+.19*e.thump+.08*debut)*f.knob["Crescent"]*(.76 if twin else 1.)
        limb = np.clip((reach*(.46+.54*v["outer"])-d)*22,0,1)
        veil = (.55+.28*go+.17*debut)*s.hero_light*min(1.,.32+s.togo/10)
        draw(rgb,i,c["plum"],(d<reach+.17)*(1-limb)*front*veil)
        draw(rgb,i,c["blush"] if eclipse else c["pearl"],limb*front*veil)
        draw(rgb,i,c["plum"],limb*(~front)*v["outer"]*(not twin)*veil*.55)
        if eclipse:
            draw(rgb,i,c["pearl"],limb*v["outer"]*(.55+.42*voice)*front*veil)
            draw(rgb,i,c["blush"],(d<reach+.21)*v["lace"]*depth*veil)
    if not eclipse:
        d = arc(u,star)
        blaze = max(voice,np.exp(-abs(age-4)*2))
        halo = np.clip(1-d/(.45+.32*blaze+.12*go),0,1)
        pin = np.clip((.10+.18*blaze-d)*32,0,1)
        draw(rgb,i,c["blush"],halo*front*s.hero_light*1.25)
        draw(rgb,i,c["venus"],pin*front*s.hero_light*(.74+.65*blaze))
        # The sung response fans out in two directions from Venus.
        echo = np.clip((.145-abs(d-.18-v["call"]*1.48))*20,0,1)
        draw(rgb,i,c["venus"],echo*front*max(0.,.86-v["call"])*s.hero_light)
    rgb *= min(1.,.14+3*f.energy)
