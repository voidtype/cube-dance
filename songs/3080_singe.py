"""Fire. A cotton web feeds through a row of blue gas jets and up over
the roof. Every sung attack opens a valve. Loose fibres catch on the hats.
The rollers drag and the fabric browns. At the drop they seize and a hole
eats its way up the cloth. Next time two holes burn towards one another."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Fire", "artist": "Matrix & Futurebound, Max Marshall", "bpm": 174., "seconds": 182}
SWATCHES = {"calico": "#ffefd0", "toast": "#ac4a0c", "gas": "#0048ff",
            "core": "#00faff", "ember": "#f32d00", "fire": "#ff8a03"}
KNOBS = {"Feed": Knob(1., .3, 2.), "Gas": Knob(1., .35, 1.65)}
PADS = {"Scorch": Pad("fire","fire"), "Rewind": Pad("toggle","gas")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Lengths of cloth around the rollers, starting just above the front jets.
    run = np.where(abs(z)>=abs(y),np.where(z>0,1+y,5-y),
                   np.where(y>0,3-z,7+z))
    # Leave just the outside threads lit on the return run.
    web = np.flatnonzero((abs(x)>.76) & ((z>.75) | (cube.rails & (y>0))
                                        | (cube.posts & (z<-.89))))
    teeth = np.flatnonzero((z>.755)&(y<-.755))
    roller = np.flatnonzero((z>.755)&(y>.755))
    return dict(score=Score(),hero=Hero("voice",335,1080), web=web, u=run[web],
                bank=np.sign(x[web]), outer=abs(x[web])>.9, strand=(a.lane[web]-.5).astype(np.float32),
                fuzz=a.grain[web], facing=z[web]>.74, teeth=teeth, jet=x[teeth],
                roller=roller, top=x[roller], axle=y[roller]>.87, feed=0., low=0., speed=0.,
                clock=0., kick=9., snap=9., side=1, syllable=9., pitch=.4, valve=0,
                flash=99., start=0, burn=0., pass_no=0, sparks=9., last=0.)


def lay(rgb,i,tone,l):
    j = np.flatnonzero(l>.009)
    if not j.size:
        return
    p,g = i[j],l[j].astype(np.float32,copy=False)
    for ch in range(3):
        rgb[p,ch] += tone[ch]*g


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("voice",335,1080),feed=0.,low=0.,speed=0.,kick=9.,snap=9.,
                 syllable=9.,flash=99.,start=0,burn=0.,pass_no=0,sparks=9.,last=0.)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        w.update(pass_no=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            w["pass_no"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+s.span*.3) or s.drops
    w["flash"] = 0. if s.drop or f.pad["Scorch"].pressed else w["flash"]+b
    age = w["flash"]
    n = e.beats-w["start"]
    twin = w["pass_no"]>=2
    act = (s.scene+int(twin))%4
    mirror = n//8%2
    surge = min(1.,max(0.,(12-age)/4))
    go = max(surge,s.drive)
    drag = max(0.,1-s.togo/28.)
    w["clock"] += b
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+b
    w["snap"] = 0. if e.snap else w["snap"]+b
    if e.snap:
        w["side"] *= -1
    w["sparks"] = 0. if e.air>w["last"]+.032 else w["sparks"]+b
    w["last"] = e.air
    w["syllable"] += b
    if h.note or (h.on and abs(h.pitch-w["pitch"])>.21 and w["syllable"]>.28):
        w.update(syllable=0.,pitch=h.pitch,valve=(w["valve"]+1)%2)
    k,slap,t = w["kick"],w["snap"],w["clock"]
    w["low"] += (e.rumble-w["low"])*(1-np.exp(-b/.14))
    bass = float(w["low"])
    voice = max(h.level,np.exp(-w["syllable"]/.48))
    jet = (.24+.72*voice)*f.knob["Gas"]
    goal = max(surge,s.storm*(w["pass_no"]>0)*(s.togo>28))
    w["burn"] = 1. if age==0 else goal+(w["burn"]-goal)*np.exp(-b/1.7)
    burn = float(w["burn"])
    speed = (.23+.36*go+.19*bass)*(1-.96*drag)*min(1.,max(0.,(age-5)/3))
    w["speed"] += (speed-w["speed"])*(1-np.exp(-b/.18))
    way = -1 if f.pad["Rewind"].active ^ f.reverse else 1
    w["feed"] += way*w["speed"]*b*f.knob["Feed"]
    feed = float(w["feed"])
    # A broad warp and a fine, offset selvedge. Every second length
    # goes over the top a little ahead of its neighbour.
    i,u,hand = w["web"],w["u"],w["bank"]
    lane,outer = w["strand"],w["outer"]
    off = u-feed+.19*lane + .19*hand*(n//16%2)
    stitch = (off*(.68 if act!=3 else .92))%1
    band = (stitch<.32+.10*bass) | ((stitch>.56)&(stitch<.61)&outer)
    focus = np.where(w["facing"],1.,np.where((u<4.1)&(hand==(1 if mirror else -1)),.61,.31)).astype(np.float32)
    # Flame front in material coordinates. An empty gap opens, leaving
    # a rough edge on each side. At the second drop light both ends.
    wind = .11*np.sin(9*u+3*t+lane*4)+.15*lane+.07*np.sin(4*t+hand)
    if age<6:
        front = min(4.8,.33+.76*age)
        gap = u-front+wind-.17*hand
        if twin:
            gap = np.minimum(u,4.7-u)-front*.55+wind
            gap = np.where(u>4.7,u-4.7+wind,gap)
        # Two torn lips only a short distance apart. The tail keeps
        # burning as air comes through the opening.
        gap = abs(gap+.45)-.45
    else:
        centre = (feed+.46*hand*(1 if mirror else -1))%2.16
        gap = abs((u-centre+wind+1.08)%2.16-1.08)-.44-.09*bass
        if act==2:
            gap += .18*hand
    hole = gap<0
    if age<6:
        band = band | (u<2.06)
    cloth = band*focus*(1-hole*burn)*(.4+.19*go)*(1-.55*burn)
    lay(rgb,i,c["calico"]*(1-drag)+c["toast"]*drag,cloth)
    # Kick lifts the woven band out of the furnace. Pressure on the
    # bass stretches a blue shoulder above the ports, staggered left/right.
    along = np.where(u>7.7,u-8,u)
    shoulder = .14+.36*bass+.14*hand*np.sin(t*1.5)
    lay(rgb,i,c["gas"],(along<shoulder)*(along>-.17)*(.47+.49*go))
    kick = abs(along-2.66*k-.06-.18*lane)
    lay(rgb,i,c["core"],(kick<.139)*go*max(0.,1.1-k))
    lay(rgb,i,c["gas"],(abs(kick-.27)<.046)*go*max(0.,1-k))
    # A shower of individually tipped hairs just ahead of the jets.
    hairs = abs(along-.72-.57*min(1.,w["sparks"]))<.68
    lay(rgb,i,c["fire"],hairs*(w["fuzz"]>.88)*min(1.,3*e.air)*np.exp(-w["sparks"]/.37))
    # Scalloped fire consumes the edges of the hole. The char falls
    # away behind it, leaving black windows through the upright fabric.
    if burn>.02:
        rim = abs(gap)
        show = focus*burn
        lay(rgb,i,c["ember"],(rim<.27+.10*bass)*show)
        lay(rgb,i,c["fire"],(rim<.13)*show)
        lay(rgb,i,c["calico"],(rim<.059)*show)
        if surge:
            flame = abs((u+.28*hand-.68*age+wind+.84)%1.68-.84)
            lay(rgb,i,c["ember"],(flame<.35)*focus*surge)
            lay(rgb,i,c["fire"],(flame<.15)*focus*surge)
    # Snare slams the roller left or right, leaving diagonal scorch
    # marks on the outside of the turning cylinder.
    i,x = w["roller"],w["top"]
    stripe = np.cos(14*x+6*feed+2.3*w["axle"])>.55
    pinch = abs(x*w["side"]+.89-2.1*slap)
    lay(rgb,i,c["toast"] if drag>.5 else c["calico"],stripe*(.28+.29*bass)*(1-.74*burn))
    lay(rgb,i,c["fire"],(pinch<.31)*max(0.,1.2-slap)*go)
    lay(rgb,i,c["ember"],stripe*burn*(.62+.36*e.crack))
    # The gap must cut through the sparks and roller as well as the cloth.
    if burn>.1:
        rgb[w["web"][gap<-.21]] *= 1-burn
    if surge:
        # A brief crown of fire takes the top roller as the feed locks.
        lay(rgb,i,c["fire"],(np.cos(8*x-2.3*t)>.03)*surge*.88)
    rgb *= s.light*(1-.39*drag)*(.18+.82*min(1.,max(0.,s.togo/8)))
    # Nine gas ports. Pitch opens a valve and its neighbour, changing
    # banks on every syllable. The answering jet licks up a front post.
    i,x = w["teeth"],w["jet"]
    ix = np.rint(4*x)
    port = abs(x*4-ix)
    bank = 1 if w["valve"] else -1
    valve = bank*(1+round(3*w["pitch"]))
    strong = abs(ix-valve)<=1
    lay(rgb,i,c["gas"],(port<.215)*(.33+.39*bass))
    lay(rgb,i,c["core"],(port<.355)*strong*jet)
    lay(rgb,i,c["calico"],(port<.15)*strong*voice)
    tongue = along+.17*lane
    plume = (tongue>.04)&(tongue<.18+jet*(.52+.74*w["pitch"]))&(hand==bank)
    lay(rgb,w["web"],c["core"],plume*jet*(.38+.62*outer)*(1-burn*(gap<-.14)))
    rgb *= s.hero_light*min(1.,.22+3*f.energy)
