"""Got To Give It Up. A man in a long plum suit stands stock still on the
left wall. His amber shoe betrays him on the cowbell. The motion catches
his knee, then his collar turns each time the falsetto calls him out.
Peach sleeves keep beckoning and gold skirts swish past. At the drop he
finally breaks at the hips, rolls over the top and lands on the other side.
Next time he slides across the floor. Finally his reflection joins the dance.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Got To Give It Up", "artist": "Marvin Gaye", "bpm": 123.28, "seconds": 248}
SWATCHES = {"suit": "#932252", "silk": "#ff986c", "shoe": "#ffb400", "collar": "#fff5bf"}
KNOBS = {"strut": Knob(1.,.45,1.7), "flared": Knob(1.,.55,1.55)}
PADS = {"cut loose": Pad("fire","shoe"), "partner": Pad("hold","silk")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # Lay a tailor's tape around the audience side. Zero is midway up
    # the left post. Keep each corner short so a cuff can turn cleanly.
    face = np.flatnonzero(z>.99)
    a,b = x[face],y[face]
    u = a/np.maximum(np.abs(a),np.abs(b))
    w = b/np.maximum(np.abs(a),np.abs(b))
    measure = np.where(np.abs(a)>=np.abs(b),np.where(a<0,w,4-w),np.where(b>0,2+u,6-u))
    hem = np.where(np.abs(a)>=np.abs(b),np.abs(a),np.abs(b))>1.15
    tape = measure.astype(np.float32)
    side = np.flatnonzero(cube.rails & ((z>.99) | ((z>-.99)&(np.abs(y)>1.15))))
    # Distances round the square dance floor and round the ceiling
    xx,zz = x[side],z[side]
    rail = np.where(np.abs(xx)<np.abs(zz),np.where(zz>0,xx,4-xx),np.where(xx>0,2-zz,6+zz))
    walls = np.flatnonzero((cube.posts | cube.corners) & ((z>0) | (cube.posts & (np.abs(x)<1.15))))
    return dict(hero=Hero("voice",308,1040),score=Score(),face=face,tape=tape, hem=hem,
                stripe=z[face]>1.15,lace=cube.diagonals[face], rail=rail.astype(np.float32),
                side=side, top=y[side]>0, fore=zz>.99, rail_gain=np.where(zz>.99,1.,.45).astype(np.float32),
                walls=walls, level=y[walls], front=z[walls]>.99, left=x[walls]<0,
                corner=cube.corners[walls],cross=cube.diagonals[walls],
                clock=0., dance=999., tap=9.,kick=9., clap=9., voice=9., count=0,
                ask=0.,low=0., step=0., floor=0., twist=0., act=0, start=0, bell=Hero("lead",665,1050))


def tint(dest,colour,strength):
    for channel in range(3):
        dest[:,channel] += strength*colour[channel]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(clock=0.,dance=999.,tap=9.,kick=9.,clap=9.,voice=9.,count=0,ask=0.,
                 low=0.,step=0.,floor=0.,twist=0.,act=0,start=0,
                 hero=Hero("voice",308,1040),bell=Hero("lead",665,1050))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    bell = v["bell"].hear(f.audio,e,f.dt,s.span)
    v["clock"] += b
    if s.drop:
        v.update(act=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            v["act"] = sum(q.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                           for i,q in enumerate(f.track.phrases) if q.time<=(f.track.elapsed or 0)+.06) or s.drops
    if s.drop or f.pad["cut loose"].pressed:
        v.update(dance=0.,step=0.,twist=0.)
    else:
        v["dance"] += b
    if h.note:
        v.update(voice=0.,count=v["count"]+1,ask=h.pitch)
    v["voice"] += b
    perc = any(event.kind=="perc" and event.strength>.36 for event in (f.audio.events or ()))
    v["tap"] = 0. if (bell.note or perc) and v["tap"]>.23 else v["tap"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.13))
    t,age,k,clap,low = v["clock"],v["dance"],v["kick"],v["clap"],v["low"]
    n,act = e.beats-v["start"],v["act"]
    first = np.clip((10-age)/2,0,1)
    go = max(s.drive,first)
    free = age<12 or (act and s.storm>.64 and s.togo>12)
    # In the long verses the rhythm gets in a joint at a time.
    knee = np.clip((s.opened-40)/34,0,1) if not act else 1.
    neck = np.clip((s.opened-96)/40,0,1) if not act else 1.
    tap = max(0.,1-v["tap"]/.51)
    step = np.sin(np.pi*tap)
    call = max(h.level*.72,np.exp(-v["voice"]/.42))
    kick = max(0.,1-k/.92)
    clapback = max(0.,1-clap/.91)
    pace = (.15+.35*go+.45*low)*f.knob["strut"]
    v["floor"] += b*pace*(1-2*(n//16%2))
    v["twist"] += b*(.8+1.65*go+.57*e.thump)
    # A two-step, then one long roll through the party. He straightens
    # on the opposite wall, with a little pause for a look over the collar.
    way = -1 if act==2 else 1
    if free:
        bar = (age*f.knob["strut"]) / (4 if act>=3 else 8)
        run = np.clip((bar%1-.085)/.65,0,1)
        pos = 4*(int(bar)+run*run*(3-2*run))
        v["step"] = (pos*way)%8
    else:
        v["step"] += ((4 if act%2 else 0)-v["step"])*(1-np.exp(-b/1.25))
    sway = np.sin(v["twist"])*(.035*knee+.20*free)*f.knob["strut"]
    # He steals a step, remembers he is being watched, and backs up.
    peek = neck*max(0.,np.sin(t*np.pi/8))**3 if not free else 0.
    centre = v["step"]+sway+.42*peek*(1 if act%2==0 else -1)
    body = v["tape"]-centre
    body -= np.rint(body/8)*8
    pair = (act>=3 and free) or f.pad["partner"].held
    if pair:
        other = v["tape"]+centre-4
        other -= np.rint(other/8)*8
        body = np.where(np.abs(other)<np.abs(body),-other,body)
    # The guests. Feet turn in pairs on the bass and split at the kick.
    r,rail,top = v["side"],v["rail"],v["top"]
    seams = rail-v["floor"]+.27*np.sin(2.2*rail+t*.81)
    spacing = 2 if n//32%2 else 1.6
    spin = np.abs(seams-spacing*np.rint(seams/spacing))
    fullness = (.12+.15*low+.12*first)*f.knob["flared"]
    skirts = np.clip((fullness-spin)*16,0,1)
    floor = np.zeros((len(r),3),np.float32)
    weight = v["rail_gain"]*(.32+.56*go+.26*first)
    tint(floor,c["shoe"],skirts*~top*weight)
    trim = np.abs(spin-fullness)<.071
    tint(floor,c["silk"],trim*~top*weight)
    heels = np.abs(np.abs(rail-2*np.rint(rail/2))-(1-kick)*1.13)<.25
    tint(floor,c["collar"],heels*~top*kick*go*(.36+.48*v["fore"]))
    # A falsetto note crooks a peach sleeve. The arm reaches towards
    # his wall and folds back on itself with a gap at the elbow.
    elbow = 1.42-2.18*min(1.,v["voice"]*.94)
    turn = -1 if v["count"]%2 else 1
    reach = np.abs(rail*turn-elbow)
    sleeve = (reach<.53+.27*v["ask"]) & (reach>.11)
    tint(floor,c["silk"],top*sleeve*(.42+.58*call)*(.51+.49*v["fore"]))
    tint(floor,c["shoe"],top*trim*weight*(.35+.55*first))
    rgb[r] = floor

    # Partygoers on the walls slide out of the way as he passes.
    w,y = v["walls"],v["level"]
    partner = np.where(v["left"],1.,-1.)
    lift = .53*np.sin(t*.86+partner*1.28)+.34*e.thump
    band = np.abs(y-lift)
    blurs = (band<.14+.19*low) & ~v["corner"]
    glow = (.22+.55*go+.2*first)*np.where(v["front"],1.,.56)
    guests = np.zeros((len(w),3),np.float32)
    tint(guests,c["silk"],blurs*glow)
    snare = (np.abs(np.abs(y)-.94*clapback)<.22)*clapback
    tint(guests,c["shoe"],snare*go*(.42+.58*v["front"]))
    cross = v["cross"] & ((y*partner>0)==bool(n//4%2))
    tint(guests,c["shoe"],cross*glow*(.27+.65*e.crack))
    if first:
        tint(guests,c["silk"],(~v["cross"]&v["corner"]&v["front"])*first*(.46+.34*low))
    rgb[w] = guests
    rgb *= s.light*(.21+.79*np.clip(s.togo/8,0,1))

    # Cut a moving space around the suit. Hip, knee and shoulder each
    # change from the inner rod to the outer one at a different instant.
    i = v["face"]
    around = rgb[i]
    around *= np.clip((np.abs(body)-1.13)*8,0,1)[:,None]
    lane = v["hem"]
    bend = (body<-.15)&(body>-.63)&(step*knee>.35)
    hip = (np.abs(body+.04)<.35)&(sway>0)&bool(free)
    shoulder = (body>.21)&(call*neck>.36)
    cut = (lane ^ bend ^ hip ^ shoulder) | (v["stripe"] & bool(free))
    suit = (np.abs(body)<.86)&cut&~v["lace"]
    cuff = (np.abs(body-.26-.13*neck*call)<.07)&~lane
    belt = (np.abs(body+.04-sway*.56)<.067+.095*low)&bool(free)
    collar = (np.abs(body-.77-.08*call)<.068)&(lane==bool(v["count"]%2))
    # One shoe kicks away from the wall along the bottom beam, then
    # pops up a little higher each time the knee bends.
    toe_at = -.91+(.24+.19*knee)*step
    if not free and n//8%2:
        toe_at = -.96-.41*step
    toe = np.abs(body-toe_at)<.092+.085*tap
    around *= (1-.87*toe[:,None])
    brim = (np.abs(body-.94)<.07)&~v["lace"]
    tint(around,c["suit"],(suit&~toe)*(.86+.36*go+.43*first))
    tint(around,c["silk"],cuff*(.57+.38*call)+belt*.95)
    tint(around,c["collar"],collar*(.4+.65*call)+toe*step*.31)
    tint(around,c["shoe"],toe*(.86+.57*tap)+brim*(.42+.42*call))
    rgb[i] = around*(.34+.66*s.hero_light)
    rgb *= min(1.,.20+3.4*f.energy)
