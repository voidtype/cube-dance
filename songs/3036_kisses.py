"""Lovesick plays XOXO on the four front corner trusses. The voice types a
kiss or a hug, matching keys pull a strand of blackcurrant taffy between them.
The break chops those strands into sweets. At the chorus four Xs strike at once
and send the game through the frame to four answering Os."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lovesick", "artist": "High Contrast", "bpm": 173.0, "seconds": 434}
SWATCHES = {"kiss": "#ff0052", "hug": "#ffdda8", "gum": "#9f19fb", "plum": "#630ba1",
            "sugar": "#ff88b8"}
KNOBS = {"stretch": Knob(1.,.55,1.4), "bite": Knob(.35,.08,.68)}
PADS = {"XXXX": Pad("fire","kiss"), "OOOO": Pad("hold","hug")}


def setup(cube):
    # Clockwise around the crowd. Each key has an X in its lacing and an O
    # in its outside square. Keep the metal between the two completely dark.
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    corner = np.where(y>0, x>0, np.where(x>0,2,3)).astype(int)
    trim = np.flatnonzero(cube.corners)
    front = np.flatnonzero(cube.edges & (z>.76))
    depth = np.flatnonzero(cube.rails & (abs(z)<.76))
    edge = np.where(cube.posts,np.where(x>0,1,3),np.where(y>0,0,2))[front]
    u = np.choose(edge,[x[front],-y[front],-x[front],y[front]])*.646+.5
    return dict(score=Score(), hero=Hero("voice",315,1390), trim=trim, key=corner[trim],
                cross=cube.diagonals[trim], rear=z[trim]<0, front=front, u=u, edge=edge,
                depth=depth, channel=corner[depth], d=.5-z[depth]*.646,
                keys=np.array([1,0,0,1]), ink=np.zeros(4,np.float32), delay=np.zeros(4,np.float32),
                clock=0., hit=9., cut=9., note=9., game=99., at=0, typed=0, start=0,
                tug=0., stretch=0., snap=0, pitch=.5, slot=-1)


def bar(x,r):
    return np.clip(.5+55*(r-np.abs(x)),0,1)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",315,1390),hit=9.,cut=9.,note=9.,game=99.,clock=0.,
                 tug=0.,stretch=0.,typed=0,start=0,at=0,slot=-1)
        a["keys"][:] = [1,0,0,1]
        a["ink"][:] = a["delay"][:] = 0
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["clock"] += b
    a["game"] += b
    a["hit"] = 0. if s.drop or e.kick else a["hit"]+b
    a["cut"] = 0. if e.snap else a["cut"]+b
    a["note"] += b
    a["ink"] *= np.exp(-b/1.45)
    a["delay"] *= np.exp(-b/2.7)
    keys = a["keys"]
    if s.drop or f.pad["XXXX"].pressed:
        a.update(game=0.,start=e.beats,at=0,typed=0)
        keys[:] = 1
        a["ink"][:] = 1
    game = a["game"]
    n = e.beats-a["start"]
    sweep = min(1.,max(0.,(11-game)/3))
    drive = max(s.drive,sweep)
    act = (s.scene+2*s.drops)%4
    mirror = n//8%2
    if e.snap:
        a["snap"] += 1
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.23 and a["note"]>.42):
        # Corner order changes from pairs across to pairs down and diagonal.
        order = ((0,1,3,2),(0,3,1,2),(1,3,2,0),(3,0,1,2))[act]
        turn = a["typed"]
        p = order[(turn if not mirror else -turn)%4]
        a.update(at=p, note=0., typed=turn+1, pitch=h.pitch)
        if game>1.6:
            keys[p] = (turn//2 + (h.pitch>.53) + n//16)%2
        a["ink"][p] = 1.
        a["delay"][p] = 1.
    if f.pad["OOOO"].held:
        keys = np.zeros(4,int)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else a["hit"]%1.
    slot = int(4*phase)
    if slot!=a["slot"]:
        a["slot"] = slot
        if slot and e.rumble>.18:
            a["tug"] += (1-2*mirror)*(.09+.29*e.rumble)
    a["stretch"] += (a["tug"]-a["stretch"])*(1-np.exp(-b/.09))
    # Taffy stretches from the keys. A pair that matches seals in the middle.
    # Every new syllable dents the next side down to the pitch of the voice.
    i,u,w = a["front"],a["u"],a["edge"]
    gap = np.minimum(u,1-u)
    key = np.where(u<.5,w,(w+1)%4)
    match = (keys==np.roll(keys,-1))[w]
    pulse = a["ink"][key]
    pull = (.11+.06*drive+.13*e.rumble+.14*pulse)*f.knob["stretch"]
    pull = np.where(match,.52,pull*.82)
    pinch = .17*np.sin(a["clock"]*.76+w*1.57)*(1-drive)
    distance = gap+pinch*gap
    cells = (u if n//16%2 else gap)*((3,4,5,2)[act])+np.where(w%2==0,1.,-1.)*a["stretch"]
    bite = np.abs(cells-np.rint(cells))<f.knob["bite"]*.5
    gum = (distance<pull)*(~bite | (gap<.07) | (game<1.2))
    # The keys leave room for the next word. At first only one pair
    # joins, then the open side switches with the direction of pull.
    if not sweep:
        if (not s.drops and s.opened<24) or s.calm>5:
            gum &= (w%2==mirror) & (gap<.27)
        else:
            gum &= w!=((n//8+act)%4)
    tone = np.where(keys[key,None]>0,c["kiss"],c["gum"])
    rgb[i] = tone*(gum*(.32+.33*drive+.24*pulse))[:,None]
    # Bass pulls at the centre. The kick drives opposed punches in from
    # the sides, then the snare shears across the other pair in one stroke.
    m = abs(u-.5)
    pinch = bar(m-.13*e.rumble,.034+.04*e.rumble)
    rgb[i] += (pinch*drive*((w%2==n//8%2))*(.40+.52*e.rumble))[:,None]*c["plum"]
    vertical = w%2==1
    k,r = a["hit"],a["cut"]
    if k<1:
        hammer = bar(m-.46*min(1.,k*1.9)**.6,.11+.056*e.thump)
        rgb[i] += (hammer*(vertical==bool(act%2))*(1-k)*(.21+.64*drive))[:,None]*c["sugar"]
    if r<1:
        cut = u if a["snap"]%2 else 1-u
        rip = bar(cut-min(1.,r*1.45),.17)*(vertical!=bool(act%2))
        rgb[i] += (rip*(1-r)*(.18+.62*drive))[:,None]*c["hug"]
    # A fresh key stamps its colour out along both adjoining strands.
    q = a["note"]
    if q<1.4:
        to = np.where(w==a["at"],u,np.where((w+1)%4==a["at"],1-u,9))
        stamp = bar(to-.65*q,.12+.085*a["pitch"])
        rgb[i] += (stamp*(1-q/1.4))[:,None]*(c["sugar"] if keys[a["at"]] else c["hug"])
    # The far board replies. Each lane carries the last key's negative.
    j,d,p = a["depth"],a["d"],a["channel"]
    if drive>.08:
        phase2 = d*2.2-a["stretch"]-.5*(p%2)
        link = bar(phase2-np.rint(phase2),.11+.06*e.rumble)
        lane = (p%2==((n//2+mirror)%2)) | (a["delay"][p]>.62)
        rgb[j] += (link*lane*drive*(.46+.4*e.rumble))[:,None]*c["gum"]
        hats = bar(d*6-np.rint(d*6),.125)*max(0.,1-5*abs(phase-.5))
        rgb[j] += (hats*e.air*drive)[:,None]*c["hug"]
        if sweep:
            return_trip = abs((game%2)-1)
            trip = bar(d-1+return_trip,.245)
            rgb[j] += (trip*sweep)[:,None]*c["kiss"]
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))
    # No blended symbols. A black gap around each lace makes X and O legible.
    i,p,back = a["trim"],a["key"],a["rear"]
    mark = (keys[p]>0)^back
    hot = np.where(back,(.03*drive+.25*a["delay"][p]*drive+.48*sweep),
                   .41+.18*drive+.5*a["ink"][p]+.32*sweep)
    if f.pad["OOOO"].held:
        hot[~back] = 1.
    hot *= (a["cross"]==mark)*s.hero_light
    rgb[i] = np.where(mark[:,None],c["kiss"],c["hug"])*hot[:,None]
    rgb *= min(1.,.18+3*f.energy)
