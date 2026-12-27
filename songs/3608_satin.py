"""Why Don't You pay up? Each clarinet attack loosens another finger of a pearl
opera glove. A blue follow spot catches it slipping, then it snaps back up the arm.
The drop pulls the glove clean off, flicks it round the proscenium and spills
the brass change. Next time a second glove catches it and they trade places."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Why Don't You - Radio Edit", "artist": "Gramophonedzie", "bpm": 125.0, "seconds": 170}
SWATCHES = {"oyster": "#fff1d9", "satin": "#e1a590", "smoke": "#357acd",
            "spot": "#7ecaff", "coin": "#ffa619", "brass": "#d55a04"}
KNOBS = {"tug": Knob(1, .25, 1.45), "tip": Knob(1, .4, 1.65)}
PADS = {"whip": Pad("fire", "oyster"), "payout": Pad("hold", "coin")}


def setup(cube):
    x, y, z = cube.xyz01.T
    a, b, d = (np.abs(q-.5) for q in (x,y,z))
    upright = cube.posts | (cube.corners & (b <= a) & (b <= d))
    across = ~upright & (a <= d)
    front = (z > .5) & (upright | across)
    # Four edge lengths from bottom left, clockwise as seen from the floor.
    face = np.where(upright, np.where(x<.5,y,3-y), np.where(y>.5,1+x,4-x))
    roof = np.where(across, np.where(z>.5,x,3-x), np.where(x>.5,2-z,3+z))
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    rails = ~upright & (y>.5)
    return dict(frames=[(np.flatnonzero(front), q[front]) for q in (face,(3-face)%4)],
                ring=(np.flatnonzero(rails), roof[rails]), hero=Hero("lead",310,1420), score=Score(), x=x, y=y, z=z, roof=roof, lane=lane,
                hem=np.flatnonzero(~upright & (y<.5)), arch=np.flatnonzero(~upright & (y>.5)),
                poles=np.flatnonzero(upright & (z>.5)), count=0, age=9., kick=9., slap=9.,
                whip=99., roll=0., clock=0., hand=0, origin=0, act=0, low=0.)


def add(rgb, i, colour, power):
    j = np.flatnonzero(power > .01)
    rgb[i[j]] += colour * power[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",310,1420), count=0, age=9., kick=9., slap=9.,
                 whip=99., roll=0., hand=0, origin=0, act=0, low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["clock"] += dt
    v["age"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.16))
    if h.note:
        v["count"] += 1
        v["age"] = 0.
    if s.drop or f.pad["whip"].pressed:
        v.update(whip=0., origin=e.beats, count=0, hand=1-v["hand"])
        if s.drop:
            v["act"] = s.drops
            if f.track and getattr(f.track,"phrases",None):
                v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.15)
    else:
        v["whip"] += dt
    w, t, n = v["whip"], v["clock"], e.beats-v["origin"]
    pair = v["act"]%2 == 0 and v["act"]>0
    side = bool(v["hand"] ^ (n//16%2))
    flying = w<8 or (s.storm>.6 and s.drive>.4 and s.drops and n//8%2)
    fan = max(0.,min(1.,10-w))
    drive = max(s.drive, fan)
    bass, k, clap = v["low"], v["kick"], v["slap"]
    flash = np.exp(-v["age"]/.38)
    tug = v["count"]%6
    pull = (.054*tug+.13*flash)*f.knob["tug"] + .16*e.lift
    v["roll"] += (pull-v["roll"])*(1-np.exp(-dt/(.11 if pull>v["roll"] else .24)))
    # Change in two pockets. The low end opens the purses, each kick
    # tosses the coins up the posts. On the drop they spill into the wings.
    i = v["hem"]
    r = v["roof"][i]
    pay = max(fan, float(f.pad["payout"].held))
    travel = .24*np.sin(t*np.pi/4) + (.08 if n//8%2 else 0.)
    gap = np.abs(r%1-.5-travel)
    edge = r.astype(int)%4
    open_ = (edge==0) | ((edge==1+2*side) & (drive>.42)) | ((edge!=2) & (pay>.1))
    radius = (.14+.19*bass+.075*pay)*f.knob["tip"]
    coin = np.abs(gap*6-np.rint(gap*6))
    light = np.where(edge==0,1.,.53+.27*pay)*open_*(gap<radius)
    add(rgb,i,c["brass"],light*(coin<.32)*(.55+.46*bass))
    add(rgb,i,c["coin"],light*(coin<.18)*(.52+.42*e.thump))
    i = v["poles"]
    y, x = v["y"][i], v["x"][i]
    left = x<.5
    height = min(1.,k)*4*max(0.,1-k)*(.46+.38*drive)
    toss = np.abs(y-height*(1-.21*(left!=side)))
    add(rgb,i,c["coin"],(toss<.09+.035*pay)*(k<1)*(.25+.69*drive))
    # The blue follow spot tracks the lowering wrist. Its twin in the
    # wings only opens with the band. The clap pulls the curtains apart.
    wrist = .88-v["roll"]+.08*np.sin(t*.87)
    if flying:
        wrist = .5+.37*np.cos(w*np.pi*(1 if pair else .5))
    cone = np.abs(y-np.where(left==side,wrist,1-wrist))
    add(rgb,i,c["smoke"],(cone<.10+.13*bass+.04*fan)*.84)
    add(rgb,i,c["spot"],(cone<.05)*(.55+.42*flash))
    i = v["arch"]
    r = v["roof"][i]
    d = np.abs((r-.5+2)%4-2)
    wing = np.abs(d-min(1.85,.14+clap*1.73))
    add(rgb,i,c["spot"],(wing<.20)*(max(0.,1-clap)*(.35+.65*drive)))
    fringe = np.abs(8*r-np.rint(8*r))<.155
    add(rgb,i,c["smoke"],fringe*(d<.49+.48*drive)*(.32+.55*e.air+.12*fan))
    rgb *= s.light*(.28+.72*np.clip(s.togo/8,0,1))*(1-.26*flash)
    # Continuous satin with a hard double cuff, a running highlight and
    # five independently shortened fingertips on the outer truss strips.
    def glove(path, behind, length, power):
        j = np.flatnonzero((behind>=0) & (behind<length))
        i = path[j]
        u, lane = behind[j]/length, v["lane"][i]
        finger = (5*lane).astype(int)
        cut = .035+.09*(finger<tug)+.032*np.abs(2-finger)
        sheen = .5+.5*np.cos(13*u-3*t+lane*3)
        fabric = (u>cut) & (u<.81)
        tip = (u>cut) & (u<cut+.16)
        cuff = (u>.86) & (u<.95)
        silk = (fabric*(.29+.37*sheen)+cuff*.82)*power
        rgb[i] *= .27
        rgb[i] += c["satin"]*silk[:,None]
        rgb[i] += c["oyster"]*((tip*(.55+.8*flash)+fabric*sheen**4*(.32+.32*h.level)
                                  +(u>.975)+cuff*.32)*power)[:,None]
        rgb[i] += c["coin"]*(((u>.82)&(u<.85))*power)[:,None]
    path,q = v["frames"][side]
    power = s.hero_light*(.82+.18*drive+.26*fan)
    if flying:
        # A lap of the arch, down to the footlights, then a catch.
        head = 1.18 + (w%4) + .15*flash
        glove(path,(head-q)%4,1.13+.22*bass,power)
        if pair and (v["act"]==2 or w%4>1):
            glove(path,(head+q-3)%4,.86,power*.84)
        ring,r = v["ring"]
        glove(ring, (1.04+1.5*w-r)%4,.76,.82*power)
    else:
        glove(path,1.1-v["roll"]-q,1.12-v["roll"]*.75,power)
        if drive>.5 and (pair or n//8%2):
            glove(path,q-1.93-.32*h.pitch,1.02,.72*power)
    rgb *= min(1.,.22+3*f.energy)
