"""Levitate. A lilac figure rises from purple velvet. Her two ends hang
at exactly the same height on the near posts and quiver on the lead.
A brass hoop passes over and under her, end to end. The cloth whips away
on the drop. The afterimage stands on end and shoots through the ceiling.
Each return changes the trick: mirror twins, somersaults, a figure falling
upside down, then a whole flight of ghosts through the spinning hoop."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Levitate", "artist": "Spor, Evol Intent, Ewun", "bpm": 173.0, "seconds": 397}
SWATCHES = {"velvet": "#5300c9", "silk": "#9d39ff", "aura": "#d78fff",
            "ghost": "#ffeaff", "brass": "#ff8b22", "glint": "#ffe19a"}
KNOBS = {"height": Knob(0., -.52, .52), "hoop pace": Knob(1., .28, 2.)}
PADS = {"vanish": Pad("fire", "ghost"), "invert": Pad("toggle", "silk")}


def setup(cube):
    g = Place(cube)
    # Angular measure in the front plane. A straight rod passing through
    # the centre always has two tips touching the frame, even on a turn.
    near = np.flatnonzero(g.z>.78)
    far = np.flatnonzero(g.z<-.78)
    side = np.flatnonzero((abs(g.z)<.78) & cube.rails)
    return dict(g=g, hero=Hero("lead",300,840), score=Score(), near=near, far=far,
                side=side, faces=[(i,np.arctan2(g.y[i],g.x[i]).astype(np.float32)) for i in (near,far)],
                pleat=(g.lane*3.6+g.x*9+g.z*5).astype(np.float32),
                time=0., hoop=0., lift=-.86, pitch=.4, hit=9., kick=9., flick=9., spin=0.,
                wanted=0., hand=1, start=0, act=0, flight=99., low=0.)


def paint(rgb,i,tone,power):
    j = np.flatnonzero(power>.025)
    if j.size:
        rgb[i[j]] += power[j,None]*tone


def render(f, rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",300,840),time=0.,hoop=0.,lift=-.86,pitch=.4,hit=9.,
                 kick=9.,flick=9.,spin=0.,wanted=0.,hand=1,start=0,act=0,flight=99.,low=0.)
    g,h = a["g"],a["hero"]
    s = a["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    a["time"] += dt
    a["flight"] += dt
    if s.drop or f.pad["vanish"].pressed:
        a.update(flight=0.,act=max(1,s.drops),start=e.beats,spin=0.,wanted=0.,hoop=0.)
        if s.drop and f.track and f.track.phrase:
            a["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
    t,flight,n = a["time"],a["flight"],e.beats-a["start"]
    act = (a["act"]-1)%5
    burst = max(0.,min(1.,(11-flight)/3))
    go = max(s.drive,burst)
    flying = burst>0 or (s.drops and s.storm>.52 and s.calm<4)
    invert = (-1 if f.pad["invert"].active else 1)*(-1 if flying and act==3 else 1)
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+dt
    a["flick"] = 0. if e.snap else a["flick"]+dt
    a["hit"] += dt
    if h.note or (h.on and a["hit"]>.28 and abs(h.pitch-a["pitch"])>.18):
        a.update(hit=0., pitch=h.pitch)
        a["wanted"] += a["hand"]*(.26+.57*h.pitch)
    if e.snap:
        a["hand"] *= -1
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-dt/.12))
    a["spin"] += (a["wanted"]-a["spin"])*(1-np.exp(-dt/.14))
    a["hoop"] += dt*f.knob["hoop pace"]*(.28+.48*go+.49*e.thump)
    voice = max(.76*h.level,np.exp(-a["hit"]/.46))
    k,snap,low = a["kick"],a["flick"],a["low"]
    target = -.81+min(1.,t/14)*(.84+.42*a["pitch"])+f.knob["height"]
    a["lift"] += (target-a["lift"])*(1-np.exp(-dt/.74))
    level = np.clip(a["lift"]+.06*voice*np.sin(12*t)+.18*e.thump,-.85,.83)
    # Velvet hangs in scalloped folds. Kick billows out a pleat, snare
    # tugs one end sharply and sends a crease from hand to hand.
    i = a["near"]
    x,y = g.x[i], g.y[i]*invert
    phase = a["pleat"][i]+1.8*t+.61*np.sin(4*t+x*3)
    fold = .5+.5*np.cos(phase)
    hem = -.63+.22*low+.34*e.thump+.19*fold
    if flying:
        hem = -.96+.20*fold+.08*low
    drape = (y<hem) & (fold>.23)
    if flight<2:
        drape &= x*a["hand"]>flight*1.75-1
    paint(rgb,i,c["velvet"],drape*(.57+.38*go))
    paint(rgb,i,c["silk"],drape*fold**3*(.4+.58*low))
    # The hoop is edge-on. Gilded crescents above and below curve
    # round the end posts as it reaches the limit of each pass.
    center = .86*np.sin(a["hoop"])
    tilt = (.115+.145*go)*np.cos(a["hoop"])
    if flying and (n//16%2 or act in (2,4)):
        tilt += .39*np.sin(a["spin"]+t*.82)
    for side,(j,angle) in enumerate(a["faces"]):
        xx,yy = g.x[j],g.y[j]*invert
        off = abs(xx-center-tilt*yy)
        metal = np.clip((.145+.071*voice-off)*16,0,1)
        if side:
            metal *= (abs(yy)>.8)*(.12+.35*go)
        else:
            # Near rim comes in front of the drapery and behind the
            # suspended figure. Keep a black hairline outside the brass.
            rim = (abs(yy)>.78) & (off<.235+.06*voice)
            metal *= .60
            metal[rim] = 0.
        paint(rgb,j,c["brass"],metal)
        paint(rgb,j,c["glint"],(off<.055)*metal*(.47+.45*e.air))
    # Two curtain tassels tear out into depth on the backbeat.
    j = a["side"]
    rip = abs(g.z[j]-(.86-1.97*snap))
    paint(rgb,j,c["silk"],np.clip((.38-rip)*9,0,1)*(.42+.58*go))
    paint(rgb,j,c["velvet"],(abs(g.z[j])<.14+.39*low)*go*(g.y[j]*invert<0))
    crease = abs(x*a["hand"]+1-2.4*snap)
    paint(rgb,i,c["aura"],(crease<.29)*(abs(y)>.75)*(.16+.64*go))
    if k<1.13:
        # A visible kick of air under the trick, splitting as it rises.
        push = np.clip((.29-abs(y+1.12-2.22*k))*9,0,1)*(abs(x)>.7)
        paint(rgb,i,c["silk"],push*(.36+.63*go))
    rgb *= (.21+.79*min(1.,max(s.togo/8,0.)))*s.light*(1-.27*voice)

    # Pale ends share an exact height until the cloth is pulled.
    if not flying:
        delta = abs(y-level)
        body = np.clip((.26+.23*low-delta)*8,0,1)
        paint(rgb,i,c["silk"],body*(.64+.31*voice)*s.hero_light)
        paint(rgb,i,c["ghost"],(delta<.09+.09*voice)*(.65+.57*voice)*s.hero_light)
        # The high note peels a second, thinner image off the first.
        paint(rgb,i,c["aura"],(abs(y-level+.25+.34*voice)<.065)*voice*s.hero_light)
    else:
        pivot = min(1.,flight/1.35)
        phi = 1.57*pivot**2
        # Hand over hand rotations after the initial release.
        turn = max(0.,flight-1.35)
        phi += min(1.,turn)*a["spin"]+turn*(.19,.32,.59,.23,.43)[act]
        phi += .49*np.sin(turn*(1.55 if n//8%2 else .82))*low
        if s.scene%3==1:
            phi += .8*e.thump
        if s.scene%3==2:
            phi = 1.57+.97*np.sin(phi)
        for side,(j,angle) in enumerate(a["faces"]):
            power = (1. if not side else .27+.41*burst)*s.hero_light
            theta = angle*invert-(phi if not side else -phi)
            delta = abs(np.sin(theta))
            width = .21+.15*low+.135*burst+.09*voice
            veil = np.clip((width-delta)*9,0,1)
            paint(rgb,j,c["silk"],veil*power)
            paint(rgb,j,c["ghost"],(delta<.098+.112*voice)*power*(.66+.49*voice))
            if act in (1,4) or n//8%2:
                twin = abs(np.sin(angle*invert+phi+.42))
                paint(rgb,j,c["aura"],np.clip((.22-twin)*10,0,1)*power*.84)
        # Successive images lift off the stage and burst through the roof.
        if burst or act==4:
            yfall = (y*.5-flight*.48)%1
            trail = np.clip((.23-yfall)*8,0,1)*(abs(x)>.74)
            paint(rgb,i,c["aura"],trail*(.68+.32*burst))
            paint(rgb,a["side"],c["silk"],
                  (g.y[a["side"]]*invert>0)*(abs(g.z[a["side"]])<.65)*burst*.89)
    # Let the ghost pass over the near rim only during its ascent.
    gap = abs(x-center-tilt*y)
    brass = rim & (gap<.145+.055*voice)
    occlude = .22 if flying and flight<1.5 else .94
    rgb[i[rim]] *= 1-occlude
    rgb[i[brass]] += c["brass"]*occlude*s.light
    rgb[i[brass & (gap<.04)]] += c["glint"]*.57*occlude*s.light
    rgb *= min(1.,.09+3.5*f.energy)
