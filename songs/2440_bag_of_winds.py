"""Odyssey. A bronze sail inches towards the lamp at Ithaca on every note.
Above it the oxhide bag swells with the bass. Each clap tugs at the silver
binding until only one turn remains. At the drop four winds escape and blow
the ship all the way back. Next time the winds cross, then turn to a waterspout.
In the lull the silver rope is wound up again and the journey starts over."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Odyssey", "artist": "OVERWERK", "bpm": 128.01, "seconds": 277}
SWATCHES = {"hide":"#bb320e", "bronze":"#ff7722", "lamp":"#ffe089",
            "silver":"#c8daee", "gale":"#039bff", "deep":"#003cbd"}
KNOBS = {"canvas":Knob(1,.5,1.65), "squall":Knob(1,.4,1.65)}
PADS = {"untie":Pad("fire","silver"), "port":Pad("toggle","bronze")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz.astype('f')/1.3).T
    # Elliptical leather belly hanging against the front. Its neck
    # gathers to a point above the centre of the beam.
    a = np.flatnonzero((z>.74)&(y>-.71))
    hull = np.flatnonzero((z>.76)&(y<-.77))
    uprights = np.flatnonzero(cube.posts|cube.corners)
    rail = np.flatnonzero(cube.rails&(abs(z)<.76))
    return dict(score=Score(), hero=Hero("lead",315,860), x=x,y=y,z=z, bag=a,
                hull=hull,post=uprights,rail=rail, lane=g.lane.astype('f'),
                lace=cube.diagonals,
                roof=np.flatnonzero((y>.78)&(z>.76)), wind=0., knot=0., sail=-.75,
                start=0, chapter=0, t=0.,low=0.,kick=9.,slap=9.,snap=1,note=9.,
                pitch=.5, billow=0., voyage=0., burst=99., turn=0.)


def paint(rgb,i,tone,w):
    j = np.flatnonzero(w>.009)
    if j.size:
        rgb[i[j]] += tone*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,860),wind=0.,knot=0.,sail=-.75,start=0,chapter=0,
                 low=0.,kick=9.,slap=9.,note=9.,billow=0.,voyage=0.,burst=99.,turn=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,chapter=s.drops,burst=99.,turn=0.,voyage=0.)
        if f.track and f.track.phrase:
            v["chapter"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1)
    v["burst"] = 0. if f.pad["untie"].pressed else v["burst"]+dt
    age = min(s.since,v["burst"])
    chapter = v["chapter"]
    n = e.beats-v["start"]
    fan = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,fan)
    opened = max(fan, s.storm if s.drops and s.storm>.62 and s.togo>16 else 0.)
    v["wind"] += (opened-v["wind"])*(1-np.exp(-dt/(.11 if opened else 1.5)))
    gale = v["wind"]
    bound = 1-gale
    v["t"] += dt
    t = v["t"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    if e.snap:
        v["snap"] *= -1
    k,slap = v["kick"],v["slap"]
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-dt/.12))
    bass = v["low"]
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.24):
        v.update(note=0., pitch=h.pitch)
        v["billow"] += .21+.27*h.pitch
        if not opened:
            v["voyage"] += .007+.005*h.pitch
    voice = max(np.exp(-v["note"]/.39),.77*h.level)
    v["turn"] += dt*(.67+.65*go+1.04*bass)*f.knob["squall"]
    twist = v["turn"]
    if not opened:
        v["voyage"] += dt*.0019
    near = max(0.,min(1.,(32-s.togo)/25))
    v["knot"] += (max(near,min(.75,v["voyage"]*.60))-v["knot"])*(1-np.exp(-dt/.8))
    # Leather around a moving pocket of trapped air, with a dark seam.
    if bound>.04:
        i = v["bag"]
        x,y = v["x"][i],v["y"][i]
        sway = .14*np.sin(t*.41)+.12*v["snap"]*e.crack
        centre = .17+.14*np.sin(t*.29)+.18*near
        radius = .927+.176*bass+.109*e.thump+.042*np.sin(v["billow"])
        r = np.hypot((x-sway)*.94,(y-centre)*1.27)
        edge = r-radius
        skin = (edge<.015)&(edge>-.226)&(abs(edge+.138)>.027)
        paint(rgb,i,c["hide"],skin*bound*(.53+.41*go))
        paint(rgb,i,c["bronze"],(abs(edge)<.049)*bound*(.52+.38*bass))
        # Three turns slide apart. The snare pulls one end of the rope taut.
        u = x+.31*(1-y)*v["snap"]+.055*np.sin(t*1.2+y*5)
        turns = 3-int(v["knot"]*2.85)
        d = abs(u-.14*np.sin(t*.59)-.26*e.crack*v["snap"])
        pitch = .152+.16*v["knot"]
        cord = (abs(d-pitch*np.rint(d/pitch))<.046)&(d<(turns-.4)*pitch)&(y>.79)
        paint(rgb,i,c["silver"],cord*bound*(.53+.36*e.crack))
        end = abs(y-.62+.48*v["knot"]+1.15*slap)
        paint(rgb,i,c["silver"],(end<.225)*(x*v["snap"]>0)*max(0.,1.19-slap)*bound*.72)

    # Kicks burst out of the bag's two shoulders. The first four winds
    # unroll from there together. Opposite pairs reverse on later escapes.
    i = v["post"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    front = z>0
    depth = np.where(front,1.,.34).astype('f')
    side = np.sign(x)
    kick = abs(.83-y-2.06*k)
    paint(rgb,i,c["bronze"]*bound+c["gale"]*gale,(kick<.195+.066*bass)*depth*max(0.,1.25-1.45*k)*(.4+.38*go))
    if gale>.025:
        opposition = chapter==2 or n//16%2
        axis = y*np.sign(x*z) if opposition else y
        phase = axis*(1.04+.24*(s.scene%2)) + twist + v["lane"][i]*.19
        if chapter>=3:
            phase += .51*np.sin(twist*1.3+x*1.7+z*.87)
        elif n//8%2:
            phase += .28*side
        crest = phase-np.floor(phase)
        band = (.206+.156*bass+.086*fan)
        froth = np.clip(1-crest/band,0,1)
        paint(rgb,i,c["gale"],(crest<band)*depth*gale*(.54+.37*froth))
        paint(rgb,i,c["silver"],(crest<.096)*depth*gale*(.46+.37*voice))
        paint(rgb,i,c["deep"],(abs(crest-.74)<.053)*depth*gale*.77)
        surge = abs(1-axis-age*1.67)
        paint(rgb,i,c["silver"],(surge<.35)*depth*max(0.,1.15-age*.74)*.71)
        # The two broken ends of the cord whip about over the sea.
        i = v["roof"]
        x = v["x"][i]
        loose = abs(abs(x)-.13-.73*abs(np.sin(.87*twist)))
        paint(rgb,i,c["gale"],(loose<.194)*gale*.78)
        paint(rgb,i,c["silver"],(loose<.081)*gale*(.55+.32*e.crack))
        rip = abs(x*v["snap"]+.9-2.9*slap)
        paint(rgb,i,c["silver"],(rip<.25)*gale*max(0.,1-slap)*.81)

    # Oars dig in on the low end. The hat gives each blade a silver tip.
    i = v["rail"]
    z,y = v["z"][i],v["y"][i]
    row = z*1.47+np.sign(v["x"][i])*.21-.56*bass+.38*np.sin(t*.96)
    mark = abs(row-np.rint(row))
    hat = max(0.,1-abs(f.audio.beat-.51)*5)*min(1.,4*e.air)
    paint(rgb,i,c["hide"]*bound+c["deep"]*gale,(mark<.075+.059*bass)*(.32+.54*go)*np.where(y<0,1.,.61))
    paint(rgb,i,c["silver"],(mark<.053)*hat*.71)
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))

    # Home is a single crossed lantern. The sail pitches up note by note,
    # keeping a dark strip of water between it and the nearest wave.
    i = v["hull"]
    home = (-1 if f.pad["port"].active else 1)
    x = v["x"][i]*home
    if opened:
        target = -.78+.26*(1+np.sin(.93*twist))+.21*voice
        if age<1.5:
            target = .72-1.46*min(1.,age/1.31)**.7
    else:
        target = -.77+1.33*max(near,min(.88,v["voyage"]))+.085*voice
    v["sail"] += (target-v["sail"])*(1-np.exp(-dt/.14))
    tack = x-v["sail"]
    size = (.173+.20*voice+.07*v["pitch"])*f.knob["canvas"]
    water = np.sin(8*x+twist*1.25+.54*v["billow"])
    bright = s.hero_light
    paint(rgb,i,c["deep"],(water>.49)*(abs(tack)>size+.075)*(.31+.53*go)*bright)
    rgb[i[x>.815]] *= .08
    paint(rgb,i,c["lamp"],(x>.817)*v["lace"][i]*bright*(.52+.34*e.thump))
    sail = (tack>-.94*size)&(tack<.56*size)
    rgb[i[sail]] *= .08
    paint(rgb,i,c["bronze"],sail*bright*(.71+.33*voice))
    paint(rgb,i,c["lamp"],(abs(tack-.32*size)<.066)*bright*(.46+.48*voice))
    paint(rgb,i,c["silver"],(abs(tack+.94*size)<.081)*bright*voice)
    rgb *= min(1.,.17+f.energy*3.5)
