"""A wrecking ball of sugar glass. A chain pays out overhead and a hollow
blush globe swings low over the floor. Miley's voice catches in its rim. Each
brush with the right-hand wall adds another fault to the glass.
On the chorus the ball shatters against perfectly intact concrete. Four beats
later a hairline shoots up the wall and the courses collapse, one after another.
The second fall buckles from the top. The last one brings both walls down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wrecking Ball", "artist": "Miley Cyrus", "bpm": 120.0, "seconds": 221}
SWATCHES = {"glass": "#ff5486", "edge": "#ff123f", "glint": "#fff0e9",
            "slate": "#495386", "dust": "#b3a8cf"}
KNOBS = {"Arc": Knob(1., .46, 1.28), "Gravity": Knob(1., .6, 1.8)}
PADS = {"Smash": Pad("fire", "glass"), "Hoist": Pad("hold", "dust")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    face = np.flatnonzero(z>.76)
    # Unwrap the frame from the impact site, positive down the right wall.
    u = np.where(abs(x)>abs(y),np.where(x>0,-y,4+y),np.where(y>0,6+x,2-x))%8
    rail = np.flatnonzero(cube.rails & (abs(z)<.76))
    wall = np.flatnonzero((abs(x)>.77) & (abs(z)>.77))
    high = np.flatnonzero((y>.77)&(abs(z)>.77))
    low = np.flatnonzero((y<-.77)&(abs(z)>.77))
    lane = np.zeros(cube.n,np.float32)
    for part in cube.runs:
        lane[part] = cube.rng.random()
    return dict(score=Score(), hero=Hero("voice",315,1040), x=x,y=y,z=z, u=u,
                face=face, wall=wall, high=high, low=low, rail=rail, lane=lane,
                front=np.where(z>.77,1.,.18).astype(np.float32),
                grain=cube.rng.random(cube.n).astype(np.float32),
                t=0., swing=0.,  last=0., chips=0, flash=9., note=9., pitch=.5,
                smack=9., kick=9., boom=99., number=0, bass=0., dust=0., start=0,
                rim=np.flatnonzero(abs(z)>.77), direction=1., hold=0.)


def add(rgb,i,c,a):
    mask = np.flatnonzero(a>.007)
    idx, values = i[mask],a[mask].astype(np.float32)
    for k in range(3):
        rgb[idx,k] += c[k]*values


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,1040),swing=0.,last=0.,chips=0,flash=9.,
                 note=9.,smack=9.,kick=9.,boom=99.,number=0,bass=0.,start=0,hold=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    v["boom"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["smack"] = 0. if e.snap else v["smack"]+dt
    v["flash"] += dt
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.33):
        v.update(note=0.,pitch=h.pitch,direction=-v["direction"])
    if s.drop or f.pad["Smash"].pressed:
        v.update(boom=0.,chips=0,start=e.beats,flash=0.)
        if s.drop:
            v["number"] = s.drops
            if f.track and f.track.phrase:
                v["number"] = max(s.drops,sum(p.kind=="chorus" and
                    (k==0 or f.track.phrases[k-1].kind!="chorus")
                    for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2*s.span))
    age,num = v["boom"],v["number"]
    # Re-form out of the debris in the verse.
    broken = age<12 or (age<96 and s.storm>.58 and s.drops>0)
    burst = min(1.,max(0.,(11-age)/3))
    drive = max(s.drive,burst)
    n = e.beats-v["start"]
    reply,fold,scene = n//8%2,n//16%2,n//32%3
    punch = np.exp(-v["kick"]/.37)
    note = max(np.exp(-v["note"]/.51),h.level*.8)
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1.-np.exp(-dt/.15))
    bass = v["bass"]
    v["hold"] += (f.pad["Hoist"].held-v["hold"])*(1-np.exp(-dt/.52))
    gravity = f.knob["Gravity"]
    t,x,y,z = v["t"],v["x"],v["y"],v["z"]
    # One natural swing every eight beats. When the deck announces the
    # chorus, phase-lock the last arc so it strikes at the word's attack.
    v["swing"] += dt*np.pi/4*(1.+.09*punch)
    if 0<s.togo<8:
        error = (-s.togo*np.pi/4-v["swing"]+np.pi)%(2*np.pi)-np.pi
        v["swing"] += error*(1.-np.exp(-dt/.52))
    radius = min(1.51,(.83+.32*drive+.16*bass+.31*e.lift+.24*v["hold"])*f.knob["Arc"])
    angle = radius*np.cos(v["swing"])
    if angle>1.08 and v["last"]<=1.08 and not broken:
        v.update(chips=min(5,v["chips"]+1),flash=0.)
    v["last"] = angle
    # Project the pendulum onto the lower edge and uprights so the hollow
    # sphere always intersects a real strip, even at the bottom of the arc.
    bx,by = np.sin(angle),-np.cos(angle)
    scale = .946/max(abs(bx),abs(by))
    bx,by = bx*scale,by*scale
    # Concrete with staggered mortar joints. The leading crack takes one
    # beat to run the length of the post before individual blocks slip.
    i = v["wall"]
    lane = v["lane"][i]
    side = x[i]>0
    height = (y[i]+1.)*.5
    joint = height*5+.08*lane
    course = np.minimum(4,np.floor(joint))
    show = side | ((num>=3) & broken)
    fall = np.zeros_like(height)
    split = 0.
    if broken:
        order = (4-course if num==2 else course)*.34+np.where(side,0.,.48)
        split = np.clip((age-4.)*1.14,0,1)
        fall = np.maximum(0.,age-4.88-order)**2*.77*gravity
    # Each block stays rigid and has its own release time. Keep the
    # joints open even when a falling block passes a stationary one.
    slip = joint
    solid = (slip%1>.17)
    if broken and 4.88<age<9:
        solid = np.zeros_like(side)
        slip = np.zeros_like(joint)
        for k in range(5):
            wait = (4-k if num==2 else k)*.34 + .48*(~side)
            offset = max(0.,age-4.88)
            local = joint-k+3.85*gravity*np.maximum(0.,offset-wait)**2
            passing = (local>.17)&(local<1.)
            slip[passing] = local[passing]
            solid |= passing
    elif broken and age>=9:
        solid = np.zeros_like(side)
    block = solid*show*v["front"][i]
    power = .52+.22*drive+.36*burst
    add(rgb,i,c["slate"],block*power)
    add(rgb,i,c["dust"],(slip%1>.89)*block*(.29+.35*bass))
    if split>0:
        fault = (height<split)*(lane<.42)*(fall<.36)*show
        add(rgb,i,c["glint"],fault*v["front"][i])
        add(rgb,i,c["glass"],(abs(height-split)<.095)*show*(fall<.18)*v["front"][i])
    # A kick scatters rubble on the floor. The clap cuts a notch in the
    # chain, whips the ends away and sends chips out along both side beams.
    i = v["low"]
    a = x[i]
    v["dust"] += dt*(.32+.62*bass)*gravity
    grit = v["grain"][i]
    heap = np.sin(8*a+v["dust"]+.52*grit)+.34*np.cos(19*a-2*t)
    mark = abs(a-v["direction"]*.23) if fold else abs(a)
    foot = abs(mark-1.14*min(1.,v["kick"]*1.78))
    gain = v["front"][i]
    add(rgb,i,c["slate"],(heap>.69-.64*bass)*gain*(.45+.54*drive))
    add(rgb,i,c["glass"],(foot<.23)*max(0.,1-v["kick"])*drive*gain)
    if broken and age>5:
        dust = np.clip((age-5.)/2,0,1)
        add(rgb,i,c["dust"],(grit>.52)*(heap>-.32)*dust*gain*.73)
    i = v["high"]
    a = x[i]
    reach = bx if not broken else .93*np.cos(.79*t)
    path = np.sign(reach)*(reach-a)
    link = (np.cos(25*path+.5*v["lane"][i])>-.16)
    chain = (path>-.12)*(path<abs(reach)+.17)*link
    add(rgb,i,c["dust"],chain*v["front"][i]*(.43+.38*drive))
    slap = v["smack"]
    add(rgb,i,c["glass"],(abs(abs(a)-1.65*slap)<.22)*max(0.,1-slap)*v["front"][i])
    i = v["rail"]
    ripple = abs(z[i]-.74+2.1*slap)
    add(rgb,i,c["dust"],(ripple<.22)*drive)
    add(rgb,i,c["slate"],(abs(z[i]-.31*np.sign(x[i]))<.095+.23*bass)*(.25+.62*drive))
    dim = .18+.82*np.clip(s.togo/8,0.,1.)
    rgb *= dim*s.light
    if not broken:
        # Clear centre, dark rose inner wall, drifting white reflection.
        i = v["face"]
        d = np.sqrt((x[i]-bx)**2+(y[i]-by)**2+(z[i]-.96)**2)
        size = .44+.12*note+.11*punch+.085*bass
        shell = abs(d-size)
        rgb[i[d<size+.19]] *= .13
        add(rgb,i,c["edge"],(shell<.19)*(shell>=.116)*(.72+.25*bass))
        add(rgb,i,c["glass"],(shell<.0666)*(.72+.21*note))
        shine = (x[i]-bx)*np.cos(angle)+(y[i]-by)*np.sin(angle)
        add(rgb,i,c["glint"],(shell<.066)*(shine*v["direction"]>0)*(.29+.71*note))
        cracks = (np.cos(24*shine+v["lane"][i]*4)>.96-.08*v["chips"])
        add(rgb,i,c["glint"],cracks*(d<size-.12)*(v["chips"]>0)*(.46+.47*note))
        add(rgb,i,c["glint"],(d<size+.04)*np.exp(-v["flash"]/.25))
    else:
        # Unequal splinters race away from the contact point. The outer
        # runs fly further. A syllable turns the sharp edge to the crowd.
        i = v["rim"]
        u = v["u"][i]
        pace = 1.66+.49*v["lane"][i]
        if num==2:
            u = (-u)%8
        elif num>=3:
            u = np.minimum(u,8-u)*2
        fly = np.minimum(age,3.5)*pace+v["dust"]*.49
        cut = u + (.37 if reply else -.37)*np.sin(u*2.36+t) if scene else u
        shard = np.cos((cut-fly)*np.pi*(1.+.25*fold))
        back = np.sin((cut+fly*.72)*np.pi*1.5)
        # The concrete stays visible behind the spray until it buckles.
        intact = (x[i]>.78) | ((num>=3) & (x[i]<-.78))
        clear = np.where(intact & (age<5.3),.14,1.)
        strength = np.where(z[i]>.76,1.,.08+.18*burst)*(.76+.21*burst)*clear
        add(rgb,i,c["edge"],(shard>.86-.31*bass)*strength)
        add(rgb,i,c["glass"],(back>.80-.20*burst)*strength)
        add(rgb,i,c["glint"],(shard>.99-.09*note)*(back<.05)*strength*note)
        if age<3.:
            impact = abs(np.minimum(u,8-u)-2.7*age)
            add(rgb,i,c["glint"],(impact<.35)*v["front"][i])
    rgb *= s.hero_light*(.41+.59*dim)*min(1.,.22+3*f.energy)
