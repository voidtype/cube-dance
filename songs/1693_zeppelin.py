"""A striped tangerine market goes dark under a zeppelin. The lead lights
one bank of gondola windows at a time. Four turbines spin up and the silver
hull dives nose first into the frame. It banks hard at the next bass return
and finally rolls right over, with the stalls hanging upside down above it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Zeppelin - Original Mix", "artist": "Culture Shock", "bpm": 174.0, "seconds": 293}
SWATCHES = {"citrus": "#ff5802", "sail": "#fff2d7", "alloy": "#7292aa",
            "glass": "#02dcff", "engine": "#00689c"}
KNOBS = {"bank": Knob(1., .15, 1.75), "propellers": Knob(1., .25, 2.25)}
PADS = {"dive": Pad("fire","glass"), "invert": Pad("toggle","citrus")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(z>.77)
    markets = []
    for top in (False,True):
        j = np.flatnonzero(cube.rails & ((y>0)==top) & (z>-.73))
        u = np.where(z[j]>.8,x[j],np.sign(x[j])*(2-z[j]))
        markets.append((j,u,z[j]))
    # The propellers turn around the three stems of each front corner.
    j = np.flatnonzero((z>.18)&(g.arm<.94))
    axis = np.abs(cube.xyz[j]-cube.corner_xyz[g.near[j]]).argmax(1)
    return dict(score=Score(), hero=Hero("lead",290,750), x=x, y=y, z=z, fore=i,
                markets=markets, engines=j, radius=g.arm[j], blade=axis.astype(np.float32)/3,
                exhaust=[(j[z<.8],u[z<.8]>0,z[z<.8]) for j,u,z in markets],
                diag=cube.diagonals[j], left=x[j]<0, top=y[j]>0, clock=0., since=999.,
                start=0, flights=0, angle=0., note=9., bank=0, pitch=.45, aimed=0.,
                kick=9., snap=9., boost=0., turn=0., low=0., quiet=0., armed=False)


def light(rgb,i,colour,a):
    on = np.flatnonzero(a>.008)
    if on.size:
        idx,val = i[on],a[on].astype(np.float32)
        for k in range(3):
            rgb[idx,k] += colour[k]*val


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",290,750),clock=0.,since=999.,start=0,flights=0,
                 angle=0.,note=9.,bank=0,pitch=.45,aimed=0.,kick=9.,snap=9.,boost=0.,
                 turn=0.,low=0.,quiet=0.,armed=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["since"] += b
    v["quiet"] = v["quiet"]+b if s.drive<.36 else 0.
    if v["quiet"]>6:
        v["armed"] = True
    # Both big bass returns follow a short break. The deck calls the
    # first a verse and the second a bridge, neither is marked chorus.
    deck = f.track
    cue, due, number, loud = False, s.togo, 0, False
    if deck and deck.phrase:
        p = deck.phrase
        prev = next((k for k in reversed(deck.phrases) if k.time<p.time),None)
        if prev:
            if p.name=="Verse 5" and prev.kind=="bridge":
                number = 2
            elif p.kind=="bridge" and prev.name=="Verse 1":
                number = 3
        loud = p.name in ("Verse 5","Verse 6") or number==3
        cue = bool(number and deck.elapsed is not None and 0<=deck.elapsed-p.time<s.span*1.5)
        nxt = deck.next_phrase
        if nxt and deck.next_phrase_in is not None and ((p.kind=="bridge" and nxt.name=="Verse 5")
                or (p.name=="Verse 1" and nxt.kind=="bridge")):
            due = min(due,deck.next_phrase_in/s.span)
    heard = f.energy>.12 and (e.kick or e.beat and e.rumble>.32)
    dive = s.drop or f.pad["dive"].pressed or (v["since"]>24 and heard and
            (cue or (not deck and v["armed"] and e.drive>.76)))
    if dive:
        v.update(since=0.,start=e.beats,flights=number or v["flights"]+1,armed=False,angle=0.)
    v["kick"] = 0. if dive or e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.32):
        v.update(note=0.,bank=(v["bank"]+1)%5,pitch=h.pitch)
    age = v["since"]
    n = e.beats-v["start"]
    hand,roll,act = n//8%2,n//16%2,(n//32+v["flights"])%4
    inv = bool(f.pad["invert"].active) ^ (v["flights"]>=3 and not roll and age<96)
    direction = 1-2*hand
    surge = min(1.,max(0.,(12-age)/4))
    go = max(s.drive,surge)
    v["boost"] += (max(surge,go*(1 if loud else s.storm))-v["boost"])*(1-np.exp(-b/.9))
    boost = max(v["boost"],surge)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    v["turn"] += b*(.12+.28*go+.2*low)
    v["angle"] += b*(.12+.49*go+.29*e.thump)*f.knob["propellers"]
    t = v["turn"]
    k,a = v["kick"],v["snap"]
    # The shadow sweeps in from behind the awnings. The kick folds each
    # canvas up one panel and the clap shakes the light fringe loose.
    j,u,z = v["markets"][int(inv)]
    edge = .63*np.sin(t*.56)+.13*np.sin(2*u)+.72*boost+.6*(1-min(1.,due/12))
    shade = np.clip((z-edge)*6,0,1)
    fold = .28*min(1.,k*3)*direction
    stripe = (u*(2.2+.45*roll)+fold+.21*np.sin(t))%1
    cloth = (stripe<.49)*(.41+.4*go+.13*e.thump)
    light(rgb,j,c["citrus"],cloth*shade)
    light(rgb,j,c["sail"],(stripe>.81)*shade*(.25+.32*e.crack))
    if k<.92:
        seam = abs(abs(u)-1.78*k)
        light(rgb,j,c["citrus"],np.clip(1.6-4*seam,0,1)*go*(1-k))
    if age<3:
        rgb *= min(1.,age*.38)
    # Oblique cross sections of an ellipsoid. The shallow approach becomes
    # a dive, followed by a roll that brings its ribs down alternate posts.
    i = v["fore"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    if inv:
        y = -y
    bank = (.15+.42*boost)*np.sin(t*.62)+.15*e.crack
    if age<4:
        bank = (.52 if v["flights"]%2 else -.81)*np.cos(age*.93)
    if act==3:
        bank += .34*np.sin(t*1.3)
    theta = bank*f.knob["bank"]
    cs,sn = np.cos(theta),np.sin(theta)
    cy = .85-.76*boost+.16*np.cos(.87*t)
    if age<2:
        cy = .83-1.2*np.sin(age*1.31)
    centre = .29*np.sin(t*.47)
    along = cs*(x-centre)+sn*(y-cy)
    across = cs*(y-cy)-sn*(x-centre)
    radius = .49+.18*boost+.24*low
    skin = (along/1.61)**2 + (across/radius)**2 + ((z-.91)*1.7)**2
    hull = np.clip((1.17-skin)*6,0,1)
    ribs = abs((along*(2.35+.47*roll)+.24*t*direction)%1-.5)
    rim = np.clip(1.36-abs(1-skin)*6.8,0,1)
    light(rgb,i,c["alloy"],hull*(.035+.69*(ribs<.14))*(.65+.4*go))
    light(rgb,i,c["glass"],rim*(.26+.39*boost))
    # On snare hits a riveted joint runs out from the belly to the nose.
    if a<1.12:
        joint = np.clip(1.5-abs(along-direction*(2.1*a-.86))*4.4,0,1)
        light(rgb,i,c["sail"],joint*go*(1-a*.83)*(.22+.44*hull))
    if age<3:
        # Show the keel passing down the posts ahead of the propellers.
        keel = abs(y-1.18+.94*age-.26*x*sn)
        light(rgb,i,c["glass"],np.clip(1.5-6*keel,0,1)*.85)
    j,r = v["engines"],v["radius"]
    pair = (v["top"]^v["left"]) == bool(hand)
    firing = np.where(pair, e.thump,e.crack)
    rotor = (v["blade"]+(.42 if act==2 else .7)*r+np.where(pair,1.,-1.)*v["angle"])%1
    blade = (rotor<.25+.17*low)&(r<.34+.39*low+.22*firing)
    light(rgb,j,c["engine"],blade*go*(.52+.36*low))
    light(rgb,j,c["citrus"], (r<.22+.55*firing)*go*(.31+.34*firing)*((pair^v['diag'])| (surge>.5)))
    if surge:
        light(rgb,j,c["glass"],(abs(r-.28-.51*((age/2)%1))<.16)*surge*.67)
    # Engine exhaust travels down the depth rails, picking out only the
    # shoulder opposite the working pair of rotors.
    for roof,(j,right,z) in enumerate(v['exhaust']):
        plume = right==bool(roof^hand)
        trail = abs(z-.83+1.43*(k if roof else a))
        light(rgb,j,c["glass"],plume*np.clip(1.4-trail*2.4,0,1)*go*.62)
        light(rgb,j,c["engine"],plume*(z>.12-.79*low)*go*.61)
    rgb *= s.light*(.15+.85*min(1.,max(0.,due/8)))
    # On a sustained note the gondola holds its place. The next note
    # changes carriage, roof to side as the ship banks.
    voice = max(h.level,np.exp(-v["note"]/.38))
    target = (v["bank"]-2)*.36 + (v["pitch"]-.5)*.23
    v["aimed"] += (target-v["aimed"])*(1-np.exp(-b/.07))
    j,u,z = v["markets"][int(not inv)]
    window = abs(u-v["aimed"])
    full = (window<.36)*(z>.75)
    rgb[j[full]] *= .18
    light(rgb,j,c["glass"],full*(.4+.37*voice)*s.hero_light)
    light(rgb,j,c["sail"],full*(abs(window-.15)<.054)*voice*.79*s.hero_light)
    rgb *= min(1.,.15+3*f.energy)
