"""A theatre sign with a single letter. Five brass hits punch out five pieces of a
tangerine S, from its top right serif to its bottom left. The middle stroke jumps
the empty space between the posts. Bulbs on a plum backing become solid neon on
the chorus. The next chorus writes inwards from both serifs and the bridge leaves
just a bulb or two in each socket. A kick bounces the foot, a crack curls the cap."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Soul With A Capital 'S'", "artist": "Tower Of Power", "bpm": 119.05, "seconds": 298}
SWATCHES = {"neon":"#ff5712", "bulb":"#ffdf9b", "plum":"#9000e4", "foot":"#fd1474"}
KNOBS = {"bulb size":Knob(1.,.45,1.7), "swing":Knob(1.,0.,1.6)}
PADS = {"spell S":Pad("fire","bulb"), "neon":Pad("hold","neon")}
ORDER = ((0,1,2,3,4), (4,0,3,1,2), (2,1,3,0,4), (0,3,1,4,2))


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    front = (z>.77) & (cube.posts | cube.corners | (abs(x)<.78))
    i = np.flatnonzero(front)
    # Two hooks and short serifs. Signed distance along the letter, zero at
    # both ends of its missing crossbar, positive on the lower hook.
    post = cube.posts[i]
    high = y[i]>0
    a = np.where(post, -y[i],
                 np.where(high,-2-x[i],2-x[i]))
    serif = post & (x[i]*y[i]>0)
    a = np.where(serif, np.sign(-y[i])*(4-abs(y[i])), a).astype(np.float32)
    shape = (~serif) | (abs(y[i])>.75)
    # Caps overhang the corners slightly onto each side of the stage.
    ends = np.flatnonzero(cube.rails & (abs(x)>.79))
    back = np.flatnonzero((z<-.77) & ~cube.corners & (abs(x)<.76))
    return dict(score=Score(),hero=Hero("stab",360,1500),i=i, u=a, shape=shape,
                ends=ends, z=z[ends], upper=y[ends]>0, side=x[ends]>0, back=back, x=x[back],
                stagger=(cube.xyz[i,2]>1.19), t=0., tap=0, cap=9., foot=9., spell=99.,
                horns=np.zeros(5,np.float32), part=0, first=0, chorus=0, move=0.)


def light(rgb,i,col,amp):
    j = np.flatnonzero(amp>.003)
    rgb[i[j]] += col*amp[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",360,1500), cap=9.,foot=9.,spell=99.,tap=0,first=0,chorus=0,move=0.)
        v["horns"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(first=e.beats, tap=0, chorus=s.drops)
        if f.track and f.track.phrase:
            v["chorus"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["first"]
    act = (s.scene+v["chorus"])%4
    v["t"] += b
    v["foot"] = 0. if e.kick else v["foot"]+b
    v["cap"] = 0. if e.snap else v["cap"]+b
    v["spell"] = 0. if s.drop or f.pad["spell S"].pressed else v["spell"]+b
    age = v["spell"]
    show = min(1.,max(0.,(10-age)/2))
    go = max(show,s.drive)
    force = max(show,float(f.pad["neon"].held))
    live = min(1.,.19+3*f.energy)
    lean = min(1.,max(0.,s.togo/8))
    world = live*s.light*(.22+.78*lean)
    swing = f.knob["swing"]
    bass = min(1.,e.rumble)
    # On each brass attack, strike one of five lamps. Keep the struck
    # piece burning for the whole chord, the previous one cools to copper.
    v["horns"] *= np.exp(-b/.46)
    if h.note or s.drop:
        v["part"] = ORDER[(act+n//16)%4][v["tap"]%5]
        v["tap"] += 1
        v["horns"][v["part"]] = 1.
    v["horns"][v["part"]] = max(v["horns"][v["part"]], .65*h.level)
    i,u = v["i"],v["u"]
    d = abs(u)
    zone = np.clip(np.floor((u+3.25)/1.30).astype(int),0,4)
    horn = v["horns"][zone]
    # Bass tugs at both ends of the middle stroke, kick and snare fold
    # the two ends of the S further around the corners.
    reach = .015+.035*go+.035*force
    bounce = np.where(u<0,e.crack,e.thump)
    letter = v["shape"] & (d<3+reach+.11*bounce)
    centre = (d<.15+.18*bass) & letter
    # While the band trades fours, replace an entire hook with one
    # moving pool of light. The answering half keeps the dotted outline.
    trade = (s.storm>.61 and age>=10) or (not v["chorus"] and n//8%2 and go>.4)
    solo = (u>0) == bool((n//4+act)%2)
    if trade:
        focus = (1.58+1.16*np.sin(v["t"]*1.57)) if act%2 else (.51+v["part"]*.53)
        sweep = abs(d-focus)<.61+.18*bass
        letter &= ~solo | sweep | centre
    else:
        sweep = np.zeros_like(letter)
    v["move"] += (v["tap"]*.5-v["move"])*(1-np.exp(-b/.15))
    pitch = 3.3 if act<2 else 4.4
    rocking = swing*(.21*np.sin(v["t"]*1.55)+.22*bounce)*np.sign(u)
    phase = pitch*(d if n//8%2 else u)+rocking+v["move"]*(1 if n//16%2 else -1)
    sockets = abs(phase-np.rint(phase))
    radius = (.14+.053*go+.044*bass)*f.knob["bulb size"]
    bulbs = (sockets<radius)
    # The backing sits on the inner strips, visible between individual bulbs.
    backing = letter & ~v["stagger"] & ~bulbs
    light(rgb,i,c["plum"],backing*(.23+.41*go)*(1-force)*world)
    lit = letter & (bulbs | (force>.5) | (sweep & solo))
    light(rgb,i,c["neon"],lit*(.39+.33*go+.21*force+.09*bounce)*world)
    light(rgb,i,c["foot"],centre*(.25+.68*bass)*world)
    pass_over = np.where(u<0,1.,-1.)*(v["tap"]%2-.5)
    light(rgb,i,c["bulb"],(d<.1+.05*go)*centre*(.49+.37*pass_over)*world)
    # A row of footlights and an answering row of cymbal glints in the wings.
    j,z,upper = v["ends"],v["z"],v["upper"]
    age_end = np.where(upper,v["cap"],v["foot"])
    a = 1-z-2.36*age_end
    row = np.where(upper,v["side"],~v["side"])
    if n//8%2:
        row = ~row
    echoes = (abs(a)<.38)*np.clip(1.1-age_end,0,1)*(row | (force>.2))
    light(rgb,j,c["foot"],echoes*(.32+.67*go)*world)
    bassline = (abs(z-.43+.48*bass)<.18+.16*bass) & ~upper
    light(rgb,j,c["plum"],bassline*(.22+.67*go)*world)
    glints = upper & (abs(4*z-np.rint(4*z))<.11)
    light(rgb,j,c["bulb"],glints*min(.5,1.3*e.air)*go*world)
    j,x = v["back"],v["x"]
    light(rgb,j,c["plum"],(abs(abs(x)-.57*bass)<.15)*go*world*.55)
    # Backbeat cuts a single travelling slash into the top, kick into the foot.
    gap = np.where(u<0,d-3+2.8*v["cap"],d-1-2.8*v["foot"])
    light(rgb,i,c["foot"],(abs(gap)<.32)*letter*go*world*.83)
    # The marquee lights in one stroke, then from both ends, then the waist out.
    if age < 8:
        stroke = (u+3.5, 3.5-d, d, 3.5-u)[(v["chorus"]-1)%4]
        period = 7. if v["chorus"]%4 in (0,1) else 3.5
        band = (age*.5*period-stroke)%period
        light(rgb,i,c["bulb"],letter*np.clip(1-band/(.24*period),0,1)*.84*world)
    light(rgb,i,c["bulb"],v["shape"]*horn*(.57+.23*bulbs)*s.hero_light*live*(.57+.43*lean))
