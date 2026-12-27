"""Pursuit. Brass and white gold start half a lap apart on black boards.
The low grind banks the turns up the posts. Each metallic bark takes a bite
out of the gap and leaves its tooth hanging from the gantry. They touch at
the front stripe and the track kicks upright. One long blade runs the face,
shedding gold filings. On the return it cuts in reverse, right through the roof."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pursuit", "artist": "Gesaffelstein", "bpm": 109.0, "seconds": 247}
SWATCHES = {"brass": "#c77909", "gilt": "#ffb900", "white": "#fff1bc", "iron": "#934408"}
KNOBS = {"gearing": Knob(1., .45, 1.65), "bank": Knob(1., .25, 1.55)}
PADS = {"overtake": Pad("fire","white"), "brake": Pad("hold","brass")}


def lap(a,b):
    d = np.maximum(abs(a),abs(b))
    a, b = a/d, b/d
    return np.where(b>=abs(a), a, np.where(a>=abs(b), 2-b,
                    np.where(-b>=abs(a), 4-a, 6+b))).astype(np.float32)


def setup(cube):
    x, y, z = cube.xyz.T
    track = []
    for on, a, b in ((y<-.98,x,z), (z>.98,x,-y), (y>.98,x,z)):
        i = np.flatnonzero(on)
        track.append((i,lap(a[i],b[i]),cube.diagonals[i],z[i]>.98))
    j = np.flatnonzero(cube.posts)
    return dict(hero=Hero("lead", 360, 1190), score=Score(), track=track, post=j,
                height=y[j], side=np.sign(x[j]), near=z[j]>0, outer=abs(x[j])>1.16,
                pitch=.5, strike=9., kick=9., snap=9., spin=0., gain=0., gap=4.,
                start=0, caught=99., again=False, teeth=np.zeros(7,np.float32),
                lead=0, pull=0., bass=0., flip=1, sprint=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",360,1190), strike=9., kick=9., snap=9., spin=0., gain=0.,
                 gap=4., start=0, caught=99., again=False, pull=0., sprint=0., bass=0.)
        v["teeth"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["caught"] += dt
    if s.drop or f.pad["overtake"].pressed:
        again = s.drops%2==0
        if s.drop and f.track and f.track.phrase:
            again = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                        for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12)>1
        v.update(caught=0., start=e.beats, again=again, spin=1. if not again else -1.,
                 gap=0., gain=0., sprint=1.)
    age = v["caught"]
    n = e.beats-v["start"]
    hard = max(0., min(1.,(11-age)/3))
    go = max(s.drive, hard)
    act, swap = (n//32+2*v["again"])%4, n//8%2
    solo = age < 12 or v["sprint"] and s.calm<5 and s.togo>24
    if not solo:
        v["sprint"] = 0.
    direction = (-1 if v["again"] else 1)*(-1 if f.reverse else 1)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["strike"] += dt
    if e.snap:
        v["flip"] *= -1
    v["teeth"] *= np.exp(-dt/.68)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["strike"]>.22):
        tooth = min(6,max(0,int(h.pitch*7)))
        if tooth == v["lead"]:
            tooth = (tooth + (2 if swap else 5))%7
        v.update(lead=tooth, pitch=h.pitch, strike=0.)
        v["teeth"][tooth] = 1.
        v["pull"] += .25+.21*h.pitch
        if not solo:
            v["gain"] = min(2.1, v["gain"]+.052)
    low = min(1.,max(f.audio.bass,e.rumble))
    v["bass"] += (low-v["bass"])*(1-np.exp(-dt/.13))
    bass = v["bass"]
    shove = v["pull"]*(1-np.exp(-dt/.14))
    v["pull"] -= shove
    pace = (.24+.38*go+.26*bass+.29*e.thump)*(1.33 if solo else .79)
    if solo and act==3:
        pace *= .6 if n%4<2 else 1.55
    if not f.freeze:
        v["spin"] += direction*(pace*dt+shove)*f.knob["gearing"]*(.14 if f.pad["brake"].held else 1.)
    if not solo:
        near = min(1.,max(0.,s.togo/24))
        goal = 1.06+(2.94-v["gain"])*near
        v["gap"] += (goal-v["gap"])*(1-np.exp(-dt/.75))
        if s.togo<2:
            v["spin"] += (((-1 if s.drops else 1)-v["spin"]+4)%8-4)*(1-np.exp(-dt/.32))
    spin = v["spin"]
    # The boards are struck from below. Split rows on each post slope
    # into the bend as the bass leans on it, alternating every two bars.
    i, y, side = v["post"], v["height"], v["side"]
    bank = np.sin(.7854*spin)*side
    bank *= (1 if not swap else -1)*f.knob["bank"]
    lift = min(1.,v["kick"]*1.55)
    height = -.72+1.07*bass+.38*bank+.23*(v["outer"]-.5)*side
    if solo and act==1:
        height *= side
    d = y-height
    bend = (d<0)&(d>-.26-.48*bass)
    boards = (np.cos(16*d-1.8*side)>.06) | (d>-.15)
    leg = abs(y+1.-lift*(1.4+.54*bank))
    tread = (leg<.27)*max(0.,1-v["kick"]**2*1.4)
    k = np.where(v["near"],1.,.38 if n//16%2 or hard else .08)*(.22+.78*go)
    posts = (k*(bend*boards*.68+tread*.67))[:,None]*c["brass"]
    posts += (k*(leg<.082)*tread*.72)[:,None]*c["white"]
    # Lap positions on the two outer uprights. Even when both riders
    # are behind the booth you can watch the two markers draw level.
    if not solo:
        for sign, offset, tone in ((-1,v["gap"],"gilt"),(1,0.,"white")):
            meter = ((direction*spin-offset+3)%8)/4-1
            stripe = v["near"] & v["outer"] & (side==sign)
            posts[stripe] *= .16
            posts[stripe & (abs(y-meter)<.23)] = c[tone]*.94
    # A clap throws the timing gate sideways. It crosses the posts
    # before the next kick, and tears into two in the last straight.
    j, u, cross, front = v["track"][2]
    t = v["snap"]
    gate = abs(u*v["flip"]-2.9*(min(1.,t*1.48)-.5))
    if swap:
        gate = abs(abs(u)-min(2.,t*3.3))
    clap = (gate<.43)*max(0.,1-t)*go
    rgb[j] += c["gilt"]*(clap*.93)[:,None]
    posts += c["gilt"]*((abs(y-.99+2.8*t)<.22)*k*(side==v["flip"])*max(0.,1-t))[:,None]
    rgb[i] = posts
    # Timing marks on the boards reveal the other half of the lap.
    i, u, cross, front = v["track"][0]
    tick = abs(u*2-np.rint(u*2))<.105
    rgb[i] += (tick*(~cross)*(.23+.48*go)*(.58+.42*e.thump))[:,None]*c["iron"]
    rgb *= 1-.28*h.shine
    if not solo:
        riders = np.zeros((len(i),3),np.float32)
        for offset, tone, power in ((v["gap"],"brass",.92),(0.,"white",.78)):
            lag = ((spin-u)*direction-offset+.15)%8-.15
            length = .86+.26*bass
            body = (lag>0)&(lag<length)
            shoe = (lag>length+.13)&(lag<length+.31)
            riders += c[tone]*((body+shoe*.52)*power)[:,None]
            riders += c["gilt"]*((lag<.14)&(lag>0))[:,None]*.44
        rgb[i] += riders
    else:
        # Touching wheels. A single honed edge climbs off the floor.
        # Its bright tip is followed by three chips of diminishing size.
        for lane in (1, 2 if v["again"] else 0):
            i, u, cross, front = v["track"][lane]
            q = spin if lane==1 else (2-spin if v["again"] else spin)
            sign = -direction if lane==2 else direction
            lag = ((q-u)*sign+.07)%8-.07
            length = 1.34+.67*bass+.81*hard+.37*e.thump
            if lane!=1:
                length *= .85 if hard else .52
            blade = (lag>=0)&(lag<length)
            cut = np.maximum(0.,lag-length)
            chips = (cut<1.64)&(cut>.1)&(np.cos(cut*12)>cut*.52)
            main = (blade*(1-.43*np.clip(lag/length,0,1))+chips*.53)
            scale = (.72+.28*hard) if lane==1 else .31+.42*hard
            edge = (main*scale)[:,None]*c["gilt"]
            edge += (blade*(lag<.46+.26*hard)*scale)[:,None]*c["white"]*.83
            if lane==1 and (act==2 or hard):
                edge += (cross*chips*.78)[:,None]*c["white"]
            rgb[i] += edge
    build = np.clip(s.togo/8,.18,1.) if s.since>12 else 1.
    rgb *= s.light*build
    # Pitched steel teeth. Their placement remembers the last few
    # attacks. One stays out as long as the distortion sings.
    j, u, cross, front = v["track"][2]
    x = np.clip(u,-1.,1.)*3.5+3.5
    tooth = np.clip(x.astype(int),0,6)
    v["teeth"][v["lead"]] = max(v["teeth"][v["lead"]],h.level*.85)
    live = v["teeth"][tooth]*front*(abs(x-tooth-.5)<.35)
    rgb[j] += (live*s.hero_light)[:,None]*c["white"]
    rgb *= min(1.,.12+3.6*f.energy)
