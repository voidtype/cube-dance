"""Two disco platforms, each with a goldfish in the clear heel. The kick
changes feet, the bass twists the snakeskin and the clap flips the silver
buckles. The fish keep swimming through every step, rocked by a delayed
wave. The break crouches low. On the drop the boots jump clear, leaving
two weightless tanks of turquoise before the soles slam the floor flat."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Disco Matters (Original Mix)", "artist": "Phazed Groove", "bpm": 120.0, "seconds": 344}
SWATCHES = {"fish": "#ff5800", "glass": "#00dccc", "chrome": "#d1ebff",
            "skin": "#9f380e", "fin": "#ffb00d", "deep": "#006c80"}
KNOBS = {"Strut": Knob(1,.3,1.5), "Swim": Knob(1,.25,2)}
PADS = {"Jump": Pad("fire","glass"), "Click heels": Pad("hold","fish")}

# Weight of the left and right feet at the start of each step.
STEPS = ((1,-1,1,-1,1,1,-1,0), (1,0,-1,0,1,-1,0,0), (1,1,-1,-1,1,-1,1,-1),
         (0,1,0,1,0,-1,0,-1), (1,-1,-1,1,-1,1,1,-1), (1,0,1,-1,0,-1,1,0))


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # A single bent axis from toe to cuff. Negative distances run along the floor.
    leg = (z>.84) & (cube.posts | cube.corners | ((y<0)&(abs(x)<abs(z))))
    boots = []
    for sign in (-1,1):
        i = np.flatnonzero(leg & (x*sign>=0))
        toe = cube.rails[i] & (y[i]<0)
        height = np.where(toe, abs(x[i])-1, np.where(cube.corners[i], abs(x[i])-1 + (y[i]+1)*.6, y[i]+1))
        height[cube.corners[i] & (y[i]>0)] = 1+y[i][cube.corners[i] & (y[i]>0)]
        boots.append((i, height, (abs(x[i])>1).astype(np.float32), z[i]>1, cube.diagonals[i]))
    floor = np.flatnonzero(~leg & (y<-.8) & ~cube.posts)
    roof = np.flatnonzero(~leg & (y>.8) & ~cube.posts)
    back = np.flatnonzero(cube.posts & (z<0))
    return dict(boots=boots, floor=floor, roof=roof, back=back, x=x, y=y, z=z,
                front_floor=np.flatnonzero(leg & cube.rails & (y<0)),
                rim=np.where(abs(x)<abs(z),x,z), score=Score(), h=Hero("lead",295,540),
                clock=0., jump=99., kick=99., snap=99., step=0, begin=0, flip=1,
                swim=0., glide=0., splash=np.zeros(2), ring=0., call=99., pitch=.5)


def bar(d,w):
    return np.clip((w-abs(d))*28+.5,0,1)


def paint(rgb,i,tone,power):
    j = np.flatnonzero(power>.008)
    rgb[i[j]] += tone*power[j,None]


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(clock=0., jump=99., kick=99., snap=99., step=0, begin=0, swim=0.,
                 glide=0., ring=0., call=99., h=Hero("lead",295,540))
        v["splash"][:] = 0
    h = v["h"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["clock"] += b
    v["kick"] += b
    v["snap"] += b
    v["jump"] += b
    v["call"] += b
    if s.drop or f.pad["Jump"].pressed:
        v.update(jump=0.,begin=e.beats,step=0)
    n = e.beats-v["begin"]
    phrase = (n//32+3*s.drops)%len(STEPS)
    if e.kick or s.drop:
        v["kick"] = 0.
        v["step"] += 1
    if e.snap:
        v.update(snap=0., flip=-v["flip"])
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.22 and v["call"]>.31):
        v.update(call=0.,pitch=h.pitch,ring=v["ring"]+.85+1.3*h.pitch)
    v["glide"] += (v["ring"]-v["glide"])*(1-np.exp(-b/.18))
    k, a, j, t = v["kick"], v["snap"], v["jump"], v["clock"]
    rise = min(1.,max(0.,(s.togo-1)/10))
    impact = max(0., min(1., (10-j)/2))
    go = max(s.drive,impact)
    # Squat, jump, hang on the offbeat, fall. A second smaller hop follows the landing.
    leap = min(1.,j*2.2,max(0.,(4-j)*1.6))**.8
    leap += .46*max(0.,1-abs(j-5.5)*2)
    who = STEPS[phrase][v["step"]%8]*(-1 if n//8%2 else 1)
    if f.pad["Click heels"].held:
        who = 0
    both = who==0
    spin = n//16%2
    voice = max(h.level,np.exp(-v["call"]/.35))
    v["swim"] += b*f.knob["Swim"]*(.76+.54*h.level)
    # Heels knock on the front, toes point away along the side rails.
    i = v["floor"]
    z, x = v["z"][i], v["x"][i]
    away = 1-z + np.maximum(0.,.88-abs(x))
    side = (x*who>=0)
    toe = (away<.45+.8*e.rumble+.32*e.thump)*side
    paint(rgb,i,c["skin"],toe*go*(1-leap)*.92)
    paint(rgb,i,c["chrome"],bar(away-2.9*k,.26)*go*max(0.,1.-k)*(1-leap))
    # The landing travels all the way round the plinth in a single beat.
    land = j-4
    if 0 <= land < 1.4:
        front = v["front_floor"]
        surge = land*3.4 - (1-abs(v["x"][front]))
        paint(rgb,front,c["glass"],np.clip((surge+.2)*15,0,1)*np.clip(1-surge/1.3,0,1))
        paint(rgb,front,c["chrome"],bar(surge,.19))
        wave = 4.9*land-away
        paint(rgb,i,c["glass"],np.clip((wave+.35)*12,0,1)*np.clip(1-wave/2.6,0,1))
        paint(rgb,i,c["chrome"],bar(wave,.32))
    # Clap catches a pair of moving buckles. Hats pick out their holes.
    i = v["roof"]
    z, u = v["z"][i], v["rim"][i]
    clasp = abs(u) if spin else u*v["flip"]
    slide = min(1.,a*1.8)
    centre = .12+.7*slide if spin else -.7+1.4*slide
    paint(rgb,i,c["chrome"],bar(clasp-centre,.25)*max(0.,1.-a)*go*(z>-.64))
    punch = abs(np.sin(12*u))>.76
    paint(rgb,i,c["deep"],punch*(z>.86)*(.36+.6*go))
    paint(rgb,i,c["glass"],punch*min(1.,2*e.air)*go*(z>.86)*max(0.,1-abs(f.audio.beat-.5)*4))
    # Faint wet footprints upstage, left and right responding in canon.
    i = v["back"]
    y, x = v["y"][i], v["x"][i]
    heel = -.46+.34*np.cos(.8*t+x*1.5)+.38*e.rumble
    paint(rgb,i,c["deep"],bar(y-heel,.19+.13*e.rumble)*go*.84)
    if impact:
        paint(rgb,i,c["glass"],bar(y+heel,.28)*impact*.65)
    rgb *= (.25+.75*rise)*s.light
    for num,(i,u,outer,near,cross) in enumerate(v["boots"]):
        sign = 2*num-1
        up = who==sign or both
        step = np.sin(np.pi*min(1.,k*1.25))**2
        if phrase in (1,4):
            step = abs(np.sin(np.pi*min(1.,k)*2))**2
        stride = .81 if n%8 in (3,7) else .54
        lift = (.29 if both else stride)*step*up*go*rise*f.knob["Strut"]
        lift += leap*(.89 if s.drops<2 else 1.14)
        if f.pad["Click heels"].held:
            lift += .19*(1+np.cos(t*np.pi*2))
        v["splash"][num] += (lift-v["splash"][num])*(1-np.exp(-b/.45))
        lag = v["splash"][num]
        # Three rows of offset diamonds wind around the calf as the bass twists.
        calf = u-lift
        length = .78+(.36+.56*e.rumble+.16*spin)*rise+.27*impact
        skin = (calf>.34)&(calf<length)
        pattern = 11*calf + outer*2.5 + near*1.1 + sign*(3*e.rumble+.72*t)
        scales = np.sin(pattern) > .09-.34*e.rumble
        weight = (.35+.65*go)*s.light*(.3+.7*rise)
        paint(rgb,i,c["skin"],skin*scales*weight*(.85+.36*e.thump))
        paint(rgb,i,c["chrome"],skin*(np.sin(pattern)<-.73)*near*weight*(.35+.56*e.crack))
        buckle = bar(calf-length+.045,.065)+bar(calf-.44-.58*min(a*1.7,1.),.084)*max(0.,1.-a)
        paint(rgb,i,c["chrome"],buckle*weight*(.68+.42*e.crack))
        # A clear block with a loose, slanted waterline. The fish are late to lift.
        tank = .5*lift+.5*lag
        slosh = .08*np.sin(2.8*t+num)+.19*(lift-lag)*sign
        glass = bar(u-tank+.04,.39+.14*leap)
        pool = glass*(u<tank+.18+slosh+.08*outer)
        sole = bar(u-tank+.44,.057)
        glint = (.66+.34*go)*min(1.,.36+rise)*s.light
        swim = v["swim"]*(1+.19*num)+2.4*num+v["glide"]*.32
        pos = tank-.09+.27*np.sin(swim)+.06*np.sin(2*swim)+.17*leap
        if f.pad["Click heels"].held:
            pos -= .24
        d = u-pos
        fish = bar(d,.075+.06*voice)
        tail = bar(d+.17*np.sign(np.cos(swim)),.05)*(outer>0)
        paint(rgb,i,c["deep"],glass*(1-fish)*glint*.76)
        paint(rgb,i,c["glass"],pool*(1-fish)*glint*(.44+.35*leap+.18*cross))
        paint(rgb,i,c["chrome"],sole*glint*(.45+.54*e.thump))
        # A separate flick of the fins on each lead attack.
        paint(rgb,i,c["fish"],(fish+tail*.8)*s.hero_light*(.94+.55*voice))
        if lift<.25:
            toe = (u<-.53)&(u>-.85-.14*e.rumble)
            paint(rgb,i,c["skin"],toe*weight*(.34+.64*e.rumble))
            paint(rgb,i,c["chrome"],bar(u+.82+.13*e.rumble,.06)*weight*e.thump)
        paint(rgb,i,c["fin"],bar(d,.034)*s.hero_light*voice)
        if impact:
            paint(rgb,i,c["glass"],bar(u-.25-1.58*leap,.19)*impact*(1-fish)*s.light)
    rgb *= min(1.,.16+f.energy*3)
