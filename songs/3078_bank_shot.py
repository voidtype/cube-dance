"""Games on purple baize. The tune strikes a pearl cue ball on a table stood
on end. It banks off a cushion and the impulse runs down a line of striped
balls. The bass opens the pocket mouths and a snare blows chalk off the rim.
The rack slides up the right post. At the break the two halves part company,
one diving into a tunnel while the other runs backwards round the cushions.
Later the spin changes, two balls play a double and the pockets spit them back.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Games - DJ Marky Remix", "artist": "Mat Zo/DJ Marky", "bpm": 175.0, "seconds": 229}
SWATCHES = {"pearl":"#fff4d9", "solid":"#ff1965", "stripe":"#ff933a",
            "baize":"#6624ef", "chalk":"#ed94ff"}
KNOBS = {"spin":Knob(1,.4,1.7), "pockets":Knob(1,.55,1.38)}
PADS = {"break":Pad("fire","solid"), "backspin":Pad("hold","stripe")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    r = np.maximum(abs(x),abs(y))
    # Distance along the cushions from the top left, in table widths.
    u = np.where(abs(x)>abs(y),np.where(x>0,1.5-.5*y/r,3.5+.5*y/r),
                 np.where(y>0,.5+.5*x/r,2.5-.5*x/r))
    i = np.flatnonzero(z>.79)
    j = np.flatnonzero(abs(z)<=.79)
    rear = np.flatnonzero(z<-.79)
    order = i[np.argsort(u[i])]
    strip = np.concatenate((u[order]-4,u[order],u[order]+4))
    return dict(strip=strip, led=np.tile(order,3),score=Score(), hero=Hero("lead",320,1050), i=i, u=u[i],
                j=j, depth=(.8-z[j])*.625, pair=(x[j]*y[j]>0),
                rear=rear, back=u[rear], rail=(r[i]>.96)&~cube.corners[i],
                fleck=cube.rng.random(i.size).astype(np.float32),
                marble=np.arange(7)*.55+.5, speed=np.zeros(7), spark=np.zeros(7),
                number=2, low=0., kick=9., snare=9., breakage=99., note=9.,
                turn=0, start=0, side=False, pitch=.5, who=0)


def delta(d):
    return d-4*np.rint(d*.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,1050),number=2,kick=9.,snare=9.,breakage=99.,
                 note=9.,low=0.,start=0,turn=0)
        v["marble"][:] = np.arange(7)*.55+.5
        v["speed"].fill(0)
        v["spark"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snare"] = 0. if e.snap else v["snare"]+b
    v["breakage"] += b
    v["note"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.22))
    low = min(1.,v["low"])
    at,vel,glint = v["marble"],v["speed"],v["spark"]
    if s.drop or f.pad["break"].pressed:
        v.update(breakage=0.,turn=v["turn"]+1,number=7,start=e.beats)
        at[:] = 1+np.array([0,-.19,.19,-.38,.38,-.57,.57])
        vel[:] = np.array([.91,-.96,.85,-1.17,1.14,-1.54,1.52])*(-1 if v["turn"]%2==0 else 1)
        glint[:] = .8
    n = e.beats-v["start"]
    age = v["breakage"]
    burst = min(1.,max(0.,(12-age)/4))
    go = max(s.drive,burst)
    scene = (s.scene+max(0,v["turn"]-1))%4
    side = -1 if (n//8%2) ^ f.reverse else 1
    if f.pad["backspin"].held:
        side *= -1
    if e.snap:
        v["side"] = not v["side"]
        v["who"] = int(np.rint(at[0]))%4
    # One note, one strike. An accented high note takes a bank the other way.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["note"]>.27):
        v.update(note=0., pitch=h.pitch)
        vel[0] = side*(.48+.68*h.pitch+.37*go)*(-1 if h.pitch>.69 else 1)
        glint[0] = 1.
        if scene==2 and go>.6:
            vel[1],glint[1] = -.95*vel[0],.85
    if age>12:
        wanted = 2 if s.calm>5 else 3+int(s.opened>16)+int(s.drops>0)
        if v["number"]<wanted and (e.kick or e.beat):
            k = v["number"]
            at[k],vel[k] = (v["who"]+2)%4,side*.75
            v["number"] += 1
        elif v["number"]>wanted and e.snap:
            v["number"] -= 1
    count = v["number"]
    if e.kick and age>.8:
        q = 1+n%(count-1)
        vel[q] = (.68+.52*low)*side
        glint[q] = .7
    # Short substeps keep two fast balls from passing through one another.
    # Exchange normal velocities, then separate the centres by one diameter.
    steps = max(1,min(12,int(b*f.knob["spin"]*16)+1))
    for _ in range(steps):
        at[:count] = (at[:count]+vel[:count]*b*f.knob["spin"]/steps)%4
        order = np.argsort(at[:count])
        for a,m in zip(order,np.roll(order,-1)):
            gap = (at[m]-at[a])%4
            if gap<.20:
                at[a] -= (.2-gap)*.5
                at[m] += (.2-gap)*.5
                if vel[a]>vel[m]:
                    vel[m],vel[a] = .97*vel[a],.97*vel[m]
                    glint[m] = .94
    vel *= np.exp(-b/(1.1+1.1*go))
    glint *= np.exp(-b/.49)
    i,u = v["i"],v["u"]
    k,slap = v["kick"],v["snare"]
    # Bass pulls the purple rubber lips away from four black holes.
    hole = abs(u-np.rint(u))
    size = (.095+.152*low)*f.knob["pockets"]
    lip = (abs(hole-size)<.048)*(.34+.48*low)*(.4+.6*go)
    rail = v["rail"]*(hole>size+.14)*(.18+.19*go)
    pocket = int(v["who"])
    puff = abs(delta(u-pocket))
    if n//16%2:
        puff = np.minimum(puff,2-puff)
    powder = (abs(puff-.11-1.37*slap)<.27)*(v["fleck"]>.32)*max(0.,1-.84*slap)
    rubber = np.maximum(rail,lip)
    for channel in range(3):
        rgb[i,channel] = c["baize"][channel]*rubber+c["chalk"][channel]*(powder*go*.49)
    # Kick sends a pair through the return tunnels. On the break, the
    # escaping rack follows in quick succession, first near, then far.
    j,z = v["j"], v["depth"]
    path = np.where(v["pair"]==v["side"],z,1-z)
    shot = path-1.57*k+.06
    cloth = (abs(z-.5)<.042+.112*low)
    rgb[j] = (cloth*go*(.29+.27*low))[:,None]*c["baize"]
    rgb[j] += (np.clip((.18-abs(shot))*16,0,1)*go)[:,None]*c["solid"]
    rgb[j] += ((abs(shot)<.036)*go*.76)[:,None]*c["stripe"]
    if burst:
        d = z*1.45-age*1.14+.26*v["pair"]
        rgb[j] += ((abs(d-np.rint(d))<.145)*burst*.71)[:,None]*c["stripe"]
    if go>.4:
        # Return balls echo the front with a half table offset.
        back = v["back"]
        gap = abs(delta(back+at[1]+.5))
        rgb[v["rear"]] = ((np.minimum(gap,2-gap)<.138)*go*.62)[:,None]*c["solid"]
    # Draw the cue back across the top rail and bring the rack into its path.
    lined = np.clip((16-s.togo)/10,0,1) if age>10 else 0.
    aim = at[0]+delta(.46-at[0])*lined
    direction = np.sign(vel[0]) if abs(vel[0])>.08 and not lined else 1
    line = direction*delta(u-aim)
    dots = (line>.15)&(line<1.14)&(abs(9*line-np.rint(9*line))<.15)
    rgb[i[dots]] = c["pearl"]*(.36+.27*h.level)
    if lined:
        tip = .29-.39*lined*min(1.,s.togo*2)
        stick = delta(u-tip)
        rgb[i[(stick<0)&(stick>-.71)]] = c["stripe"]*lined*.6
        rgb[i[abs(stick)<.037]] = c["chalk"]*lined
    # Draw cue last so the shot always reads, even in a crowded rack.
    for a in range(count-1,-1,-1):
        centre = aim if not a else at[a]+delta(1+(a-2)*.22-at[a])*lined
        strip = v["strip"]
        centre %= 4
        lo,hi = np.searchsorted(strip,(centre-.48,centre+.48))
        d = strip[lo:hi]-centre
        size = .078+.009*go+.008*burst if a else .106+.018*h.level
        behind = -d*np.sign(vel[a])
        trail = .025+min(.22,.165*abs(vel[a]))*(1-lined)
        tail = np.clip(1-(behind-size)/trail,0,1)*(behind>size)
        body = abs(d)<size
        paint = c["solid"] if a%2 else c["stripe"] if a else c["pearl"]
        stripe = (abs(d)<.032) & (a%2==0) if a else abs(d)<.066
        shine = stripe*.28+(abs(d+.055)<.026)*glint[a]*.46
        light = body*(.62+.14*glint[a]+.10*burst if a else .79+.10*h.level)
        lit = np.flatnonzero((abs(d)<size+.032) | (tail>.03))
        rgb[v["led"][lo:hi][lit]] = paint*(light[lit]+tail[lit]*.38)[:,None]+c["pearl"]*shine[lit,None]
    rgb *= min(1.,.2+f.energy*3)*s.light*(.16+.84*np.clip(s.togo/9,0,1))
