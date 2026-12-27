"""Higher. Hammer a peg, lift a ladder, climb another storey. The white
helmet ratchets upwards with the high calls while the amber streets shrink
below. At the drop he vaults onto the lip of the chimney, kicks both boots
over his head and holds a handstand in a gale. Balance, a walk around
the rim, a rope descent and a new climb. The second stack leans the other
way and he cartwheels from corner to corner.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Higher", "artist": "Mampi Swift", "bpm": 174.0, "seconds": 339}
SWATCHES = {"brick": "#ed2c06", "kiln": "#ff730e", "town": "#ffb431",
            "wind": "#65a7c0", "chalk": "#fffbe4"}
KNOBS = {"sway": Knob(1.,.12,1.8), "height": Knob(1.,.52,1.65)}
PADS = {"vault": Pad("fire","chalk"), "gale": Pad("hold","wind")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    floor = np.flatnonzero((y<0)&~g.post)
    post = np.flatnonzero(g.post)
    rim = np.flatnonzero((y>0)&~g.post)
    # Signed distance along the front lip, turning round its ends.
    top = np.sign(x[rim])*(abs(x[rim])+np.maximum(0,.88-z[rim]))
    street = np.where(abs(x[floor])<abs(z[floor]), x[floor],z[floor])
    return dict(x=x,y=y,z=z,post=post,rim=rim,floor=floor,top=top,street=street,
                g=g,outer=abs(x[post])>.91,rail=(z[post]>.9),
                slant=.74*x+.37*z+y, cross=.74*x-.37*z-y,
                hero=Hero("lead",325,860),score=Score(), peg=0., foot=0., step=0,
                tilt=0.,k=9.,sn=9.,time=0.,start=0,  note=9.,
                 toss=99., wind=1, pitch=.48, zoom=0., round=0, hand=0)


def light(rgb, i, tint, amt):
    j = np.flatnonzero(amt>.006)
    if j.size:
        rgb[i[j]] += tint*amt[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,860),peg=0.,foot=0.,step=0,tilt=0.,k=9.,sn=9.,
                 time=0.,start=0,note=9.,toss=99.,round=0,zoom=0.,hand=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["toss"] += dt
    v["note"] += dt
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["sn"] = 0. if e.snap or s.drop else v["sn"]+dt
    if e.snap:
        v["wind"] *= -1
    if s.drop:
        v.update(start=e.beats, round=s.drops,zoom=0.)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["round"] = sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                             for j,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)+.2*s.span) or s.drops
    n = e.beats-v["start"]
    second = v["round"]>=2
    summit = s.drops and (s.storm>.53 or s.since<16)
    mode = ((0,1,3,2,1,0,2,3) if second else (0,1,2,3,1,3,0,2))[s.scene%8] if summit else 3
    if s.drop or f.pad["vault"].pressed or (summit and e.beat and n%16==0 and mode==0 and v["toss"]>8):
        v["toss"] = 0.
    if v["toss"]<5:
        mode = 0
    if e.beat and n%32==0 and mode==3:
        v.update(step=0, peg=0.)
    if h.note or (h.on and v["note"]>.34 and abs(v["pitch"]-h.pitch)>.19):
        v.update(note=0.,pitch=h.pitch,hand=1-v["hand"])
        v["step"] += 1
    if e.kick:
        v["step"] += 1
    t = v["time"]
    v["zoom"] += dt*(.35+.65*s.drive)
    hot = max(0.,min(1.,(10-s.since)/2))
    drive = max(hot,s.drive)
    force = max(drive,e.rumble*.78)
    read = min(1.,max(0.,s.togo/8))
    sway = f.knob["sway"]
    v["tilt"] += ((e.rumble-.35)*(.27 if n//8%2 else -.27)*sway-v["tilt"])*(1-np.exp(-dt/.18))
    lean = v["tilt"]+.056*np.sin(1.68*t)*sway
    note = max(h.level,np.exp(-v["note"]/.45))
    side = 1 if (n//32+second)%2 else -1
    tick = min(1.,v["k"])
    if mode==3:
        goal = min(1., (v["step"]%24)/21*f.knob["height"])
        if s.togo<16:
            goal = max(goal,1-s.togo/32)
        v["peg"] += (goal-v["peg"])*(1-np.exp(-dt/.24))
        v["foot"] = -.71+1.48*v["peg"]
    elif mode==2:
        # Drop hand over hand, accelerating, then a sharp stop on the rope.
        p = (n%8+tick)/8
        v["foot"] = .74-1.45*min(1.,1.4*p**1.65)+.12*e.thump
    else:
        v["foot"] = .75
    foot = v["foot"]
    # Streets fall away from his feet, kicked outward by the break.
    i = v["floor"]
    q = v["street"]
    square = max(.15,1-(foot+.74)*.56)
    line = abs(q*4.3-np.rint(q*4.3))
    lamplight = (line<.135)*(abs(q)<square+.08)
    punch = abs(q)-1.5*v["k"]
    front = np.where(v["z"][i]>.65,1.,.34*(v["z"][i]>-.12))
    light(rgb,i,c["town"],lamplight*front*(.31+.48*square))
    light(rgb,i,c["kiln"],(abs(punch)<.245)*front*(.2+.8*force))
    light(rgb,i,c["brick"],(abs(punch+.38)<.095)*front*drive)
    # A chimney in courses of alternating length. The bass torques the
    # mortar lines, a kick drives a column of hot air through the stack.
    i = v["post"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    home = (x*side>0)&(z>0)
    neighbour = (x*side<0)&(z>0)
    rising = v["zoom"]*(.18 if mode==3 else -.09)
    seam = (y+lean*x*(1+y)+rising)*(2.3+.5*(n//16%2)) + .46*v["outer"]
    block = abs(seam-np.rint(seam))
    strength = np.where(home,.91,np.where(neighbour,.81*drive,.09*drive))
    light(rgb,i,c["brick"],(block<.102+.096*e.rumble)*strength)
    air = y+1-2.82*v["k"]+.43*lean*x
    light(rgb,i,c["kiln"],np.clip(1.4-abs(air)*2.7,0,1)*(.25+.75*force)*np.where(z>0,1.,.09))
    if mode in (2,3):
        climber = home if mode==3 else (home if not n//8%2 else neighbour)
        rung = abs(y*5-np.rint(y*5))<.16
        span = (y<=foot+.26)&(y>=foot-.67)
        ladder = (v["rail"] & v["outer"]) | rung
        if mode==2:
            ladder = (v["outer"]&~v["rail"]) & (y>=foot)
        light(rgb,i,c["town"],climber*ladder*(span if mode==3 else True)*.88)
        peg = (abs(y-foot-.14)<.092) & (z>0)
        light(rgb,i,c["chalk"],peg*(.24+.76*e.crack)*climber)
    # Long oblique gusts, then a counter gust off the far wall.
    gust = min(1.,max(float(f.pad["gale"].held),float(summit),drive*.64))
    if gust:
        plane = v["slant"] if v["wind"]>0 else v["cross"]
        wind = plane+1.87-4.1*v["sn"]
        steel = np.clip(1.36-abs(wind)*5.3,0,1)*gust
        rgb += (steel*(.095+.9*(v["z"]>-.24)))[:,None]*c["wind"]
        if summit or f.pad["gale"].held:
            cut = v["cross"] if v["wind"]>0 else v["slant"]
            dist = cut*.56-.33*t
            stripe = abs(dist-np.rint(dist))<.062
            rgb += (stripe*(.46+.42*e.air)*(.09+.91*(v["z"]>-.14)))[:,None]*c["wind"]
    # Rim bricks, turning into an overhang on the last two rungs.
    i,u = v["rim"],v["top"]
    lip = abs(u*2.9+lean-np.rint(u*2.9+lean))<.225
    band = (abs(u)<1.16) if summit else (abs(u-side)<.27+.64*(foot+.8)*.5)
    light(rgb,i,c["brick"],lip*band*(.48+.38*force))
    if hot:
        light(rgb,i,c["kiln"],(abs(u)<1.58)*(abs(u)>1.14)*(~lip)*hot*.76)
    rgb *= s.light*(.16+.84*read)*(1-.26*note)
    # Helmet and boots. Pivot about one hand, legs in a V on the two
    # beams meeting in that corner. Every call swaps the lead boot.
    shine = s.hero_light*(.54+.46*read)
    if mode in (2,3):
        i = v["post"]
        d = y-foot
        head = climber & (abs(d)<.11+.08*note)
        rgb[i[head]] = c["chalk"]*shine*(.88+.35*note)
        light(rgb,i,c["town"],climber*(abs(d+.24-.12*v["hand"])<.052)*shine)
    else:
        hand = v["hand"]*2-1
        p = v["toss"]
        if mode==0:
            cross = .5-.5*np.cos(np.pi*min(1.,max(0.,(p-1)/2)))
            pivot = side*.91*(1-2*cross) if p<3 else -.91*side
            if p>4 or second and p>2:
                pivot = side*np.cos(t*np.pi/(4 if second else 8))
            stretch = .31+.42*min(1.,p*1.6)+.21*note
        else:
            pivot = round(4*np.sin(t*np.pi/8))*.25+lean
            stretch = .21+.23*note
        gap = u-pivot
        boots = abs(abs(gap)-stretch*(1+.29*hand*np.sign(gap)))
        rgb[i[(boots<.23)|(abs(gap)<.29)]] *= .11
        light(rgb,i,c["town"],(boots<.145)*shine)
        light(rgb,i,c["wind"],(boots<.065)*shine*note)
        head = abs(gap)<.135+.15*note
        rgb[i[head]] = c["chalk"]*shine*(.92+.34*note)
        if second and n//8%2:
            light(rgb,i,c["chalk"],(abs(u+pivot)<.075)*shine*.52)
    rgb *= min(1.,.23+3*f.energy)
