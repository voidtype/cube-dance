"""Losing It. Two red tail lamps and a cream caravan trying to stay
between the lines. The horn jerks the lamps, every kick overcorrects the
steering and bass lengthens the skid. The hitch spits yellow and snaps.
The van goes broadside, revolving flat around the frame. Next time it rolls
wheels up, still signalling, shedding a door and a stack of plates.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Losing It", "artist":"FISHER", "bpm":125.0, "seconds":248}
SWATCHES = {"body":"#ffdeae","stop":"#ff0612","trail":"#b4050c","spark":"#ffac00","plate":"#fff5dc"}
KNOBS = {"sway":Knob(1.,.25,1.55),"skid":Knob(1.,.35,1.6)}
PADS = {"unhook":Pad("fire","spark"),"handbrake":Pad("hold","stop")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # The lamps can slide round a corner onto the bumper or up a pillar.
    # Length along either half of the outline, measured from the tow ball.
    post = abs(x)>abs(y)
    u = np.where(post,2+y,np.where(y>0,4-abs(x),abs(x)))
    i = np.flatnonzero((z>.74)&(np.maximum(abs(x),abs(y))>.73))
    # One outside trim strip on each panel, with the corners mitred.
    outer = (z>.96) & (np.maximum(abs(x),abs(y))>.96)
    inner = (z>.96) & ~outer
    deck = np.flatnonzero((abs(y)>.77)&(np.maximum(abs(x),abs(z))>.73))
    road = np.flatnonzero(cube.rails & (abs(x)>abs(z)) & (y<0))
    arc = np.where(abs(z)>abs(x),np.where(z>0,x,4-x),np.where(x>0,2-z,6+z))
    j = np.flatnonzero(cube.posts)
    return dict(hero=Hero("lead",275,490),score=Score(),i=i,u=u[i],side=np.sign(x[i]),
                outer=outer[i],inner=inner[i],diag=cube.diagonals[i],
                deck=deck,arc=arc[deck],top=y[deck]>0,near=z[deck]>.71,
                road=road,z=z[road],j=j,y=y[j],right=np.sign(x[j]),front=z[j]>0,
                time=0.,angle=0.,pull=0.,kick=9.,slap=9.,lift=99.,start=0,
                direction=1.,door=1.,pitch=.4,horn=9.,spin=0.,edition=0,slip=0.,
                rumble=0.,tail=np.zeros(len(i),np.float32),rattle=0.)


def add(rgb,i,c,v):
    j = np.flatnonzero(v>.012)
    rgb[i[j]] += c*v[j,None]


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",275,490),angle=0.,pull=0.,kick=9.,slap=9.,lift=99.,
                 start=0,horn=9.,spin=0.,edition=0,slip=0.,rumble=0.,rattle=0.)
        a["tail"].fill(0)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["time"] += b
    a["lift"] += b
    if s.drop:
        a.update(start=e.beats,edition=s.drops)
        if f.track and f.track.phrase:
            a["edition"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                     for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    if s.drop or f.pad["unhook"].pressed:
        a.update(lift=0.,spin=0.,pull=3.5*a["direction"])
    n = e.beats-a["start"]
    age = a["lift"]
    loose = min(1.,max(0.,(11-age)/3))
    go = max(loose,s.drive)
    act = (s.scene+a["edition"])%4
    flip = a["edition"]%2==0 and a["edition"]>0
    k = a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    sn = a["slap"] = 0. if e.snap else a["slap"]+b
    if e.snap:
        a["door"] *= -1
    a["horn"] += b
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.23 and a["horn"]>.24):
        a.update(horn=0.,pitch=h.pitch)
        a["pull"] += (1 if h.pitch>.45 else -1)*1.24
        a["rattle"] = 1.
    a["rattle"] *= np.exp(-b/.42)
    horn = max(.76*h.level,a["rattle"])
    a["rumble"] += (e.rumble-a["rumble"])*(1-np.exp(-b/.125))
    bass = a["rumble"]
    # Forced swing with a little less damping as the hitch works loose.
    # Opposite steering lock on each kick, then twice to the same side.
    build = max(e.lift,min(1.,s.opened/96)*.36)
    if e.kick or s.drop:
        if not (n//8%2 and n%4==3):
            a["direction"] *= -1
        a["pull"] += a["direction"]*(.66+1.32*go+1.75*build)
    brake = f.pad["handbrake"].held
    if not f.freeze:
        pieces = max(1,int(np.ceil(b/.05)))
        dt = b/pieces
        for part in range(pieces):
            a["pull"] -= dt*(10*a["angle"]+(2.45-1.05*build)*a["pull"])
            a["angle"] += dt*a["pull"]
        a["spin"] += b*(1.34+.68*bass+.35*horn)*(-1 if flip^f.reverse else 1)*(.22 if brake else 1)
    # In the drumless rise the trailer still swings, each pass wider.
    coast = (1-go)*(.14+.98*build)*np.sin(a["time"]*1.57)
    lean = np.tanh((a["angle"]*1.36+coast)*f.knob["sway"])*(.51+.31*go+.29*build)
    upside = flip and age<16
    if a["edition"]>=3 and age<16:
        upside = (int(age/2)%2==1)^flip

    # The trailer. The lean transfers the two trims from outside to inside.
    # The lamps ride on the tilted axle and can skid clear round the corners.
    i,side = a["i"],a["side"]
    u = 4-a["u"] if upside else a["u"]
    tilt = u-side*lean
    trim = np.where((side*lean>.16) ^ (u>2.8),a["inner"],a["outer"])
    shell = trim & (tilt<3.92) & (tilt>.19) & ~a["diag"]
    if act==2 and go>.5:
        shell &= abs(tilt-2)>.35*bass
    add(rgb,i,c["body"],shell*(.35+.21*go+.19*e.thump)*(1-.91*loose))
    # A black seam at the hitch. The kick compresses a chrome bumper.
    bumper = abs(tilt-.66*min(1.,k*1.86))
    add(rgb,i,c["plate"],(bumper<.29)*(k<.72)*(.26+.48*go))
    if age<3.:
        shrapnel = abs(u-.08-1.59*age)
        rgb[i[shrapnel<.47]] *= .12
        add(rgb,i,c["spark"],(shrapnel<.55)*np.clip(1.37-age*.46,0,1))
        add(rgb,i,c["plate"],(shrapnel<.093)*.67)
    # Road markings accelerate under the wheels. The second lane slips
    # a half space on the off-beat hats.
    a["slip"] += b*(.36+.73*go+.68*bass)
    loc = a["z"]*1.43-a["slip"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else a["time"]%1
    hat = min(1.,3*e.air)*max(0.,1-abs(phase-.51)*4)
    line = abs(loc-np.rint(loc))
    add(rgb,a["road"],c["body"],(line<.093+.085*bass)*(.25+.39*go))
    add(rgb,a["road"],c["spark"],(line>.399)*hat*.85)

    # A door swings out on a clap. A stack of plates bounces off the
    # opposite pillar and continues into the back after the hitch breaks.
    j,y = a["j"],a["y"]
    if upside:
        y = -y
    active = a["right"]==a["door"]
    door = abs(y-.81+1.73*min(1.,sn*1.45)**2)
    add(rgb,j,c["body"],(door<.48)*active*a["front"]*max(0.,1-sn)*(.43+.47*go))
    bounce = y+1.-1.68*abs(np.cos(a["time"]*1.57))
    plates = (abs(bounce)<.098)|(abs(bounce-.24)<.072)|(abs(bounce-.46)<.056)
    add(rgb,j,c["plate"],plates*~active*(.22+.42*go)*(a["front"]|bool(loose)))

    # A broadside presents its full cream flank then wheels away, leaving
    # a second, shorter red track on the lower deck.
    loose = max(loose,.72*s.storm if act in (1,3) and s.drops and go>.5 else 0.)
    if loose:
        d,p = a["deck"],a["arc"]
        cap = a["top"]^upside
        gap = p-a["spin"]-np.where(cap,.12,-.17)
        gap -= 8*np.rint(gap/8)
        if a["edition"]>=3 or n//16%2:
            gap = abs(gap)-1.92
        panel = abs(gap)<np.where(cap,1.26,.82)
        end = abs(abs(gap)-1.06)<.25
        gain = loose*np.where(a["near"],1.,.61)
        add(rgb,d,c["body"],panel*cap*gain*.86)
        add(rgb,d,c["stop"],panel*~cap*gain*.94)
        add(rgb,d,c["spark"],end*gain*(.56+.39*e.thump))
    rgb *= s.light*(.19+.81*min(1.,s.togo/8))
    # Each new horn note kicks the pair up the pillars in unison. Bass
    # stretches the red streaks. Keep the red heads clear of the cream trim.
    target = 1.04+.66*horn+.19*bass+.33*np.sin(a["spin"])*loose
    dist = abs(tilt-target)
    bed = np.clip((.215+.156*bass+.106*horn-dist)*20,0,1)
    a["tail"] *= np.exp(-b/((.17+.31*go+.29*bass)*f.knob["skid"]))
    np.maximum(a["tail"],bed,out=a["tail"])
    red = a["tail"]*(.6+.4*go)
    rgb[i] *= (1-.96*red)[:,None]
    add(rgb,i,c["trail"],red*s.light*.8)
    add(rgb,i,c["stop"],bed*(.75+.63*horn+.39*brake)*s.hero_light)
    add(rgb,i,c["plate"],(dist<.107)*horn*s.hero_light*.64)
    rgb *= min(1.,.17+3*f.energy)
