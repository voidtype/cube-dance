"""Fighting Fire. A tall windblown front on the left, a line of little
hand-lit fires on the right, one match for each syllable. Each kick feeds
the wildfire and a snare throws embers ahead of it. When the two fires
meet they fork up the posts and die at the crown. On the return the wind
turns, and the collision runs down from the canopy to the blackened ground."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Fighting Fire - Loadstar remix", "artist":"Breakage feat. Jess Mills, Breakage, Jess Mills",
        "bpm":172.1, "seconds":294}
SWATCHES = {"brush":"#ff5300", "coal":"#b71d00", "match":"#ffbf19",
            "white":"#fff2c5", "smoke":"#54755e"}
KNOBS = {"wind":Knob(1.,.3,1.9), "fuel":Knob(1.,.5,1.4)}
PADS = {"strike":Pad("fire","match"), "turn wind":Pad("toggle","brush")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(z>.13)
    # Distance from the centre of the firebreak, round either side to the crown.
    ax = abs(x[i])
    d = np.where(cube.posts[i],2+y[i],np.where(y[i]<0,ax,4-ax))
    return dict(hero=Hero("voice",280,875), score=Score(),
                bush=(i,d,np.sign(x[i]),z[i],g.lane[i].astype(np.float32),
                      g.grain[i],cube.diagonals[i],cube.corners[i]),
                t=0., gust=0., age=99., kick=9., snap=9., match=9., pitch=.5,
                since=99., start=0, burns=0, verse=False, waiting=False,
                low=0., hot=np.zeros(7,np.float32), spot=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",280,875), age=99., kick=9., snap=9., match=9.,
                 since=99., start=0, burns=0, verse=False, waiting=False, low=0.,spot=0)
        v["hot"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    track = f.track
    marked = track and track.phrase
    # Rekordbox calls the heavy passage Verse 6, sometimes over several phrases.
    verse = bool(marked and track.phrase.name=="Verse 6")
    togo = 99.
    if marked and not verse and track.next_phrase and track.next_phrase.name=="Verse 6":
        if track.next_phrase_in is not None:
            togo = track.next_phrase_in/s.span
    if verse and not v["verse"] and v["since"]>24:
        v["waiting"] = True
    v["verse"] = verse
    hit = verse and v["waiting"] and (e.beat or e.kick or e.rumble>.46) and f.energy>.1
    if not verse:
        v["waiting"] = False
    if hit or s.drop or (not marked and e.drop and v["since"]>32):
        v.update(age=0.,since=0.,start=e.beats,burns=v["burns"]+1,waiting=False)
        if marked and track.elapsed is not None:
            # Each new vocal verse resets the fire line, even after a cue.
            v["burns"] = max(1,sum(p.name=="Verse 1" for p in track.phrases
                                   if p.time<=track.elapsed))
    else:
        v["age"] += b
        v["since"] += b
    if f.pad["strike"].pressed:
        v["age"] = 0.
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["match"] += b
    v["hot"] *= np.exp(-b/3.)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["match"]>.36):
        v.update(match=0.,pitch=h.pitch,spot=(v["spot"]+1)%7)
        v["hot"][v["spot"]] = 1.
    n = e.beats-v["start"]
    age,k,p = v["age"],v["kick"],v["snap"]
    flare = min(1.,max(0.,(11-age)/3))
    quiet = bool(marked and track.phrase.name in ("Intro","Verse 1"))
    go = max(flare,s.drive*(.47 if quiet else 1.))
    second = v["burns"]>=2
    build = max(0.,min(1.,1-togo/24))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.15))
    low = v["low"]
    v["t"] += b
    v["gust"] += b*(.68+1.63*go+low)*f.knob["wind"]
    t,w = v["t"],v["gust"]
    i,d,side,z,lane,grain,diag,end = v["bush"]
    face = np.where(z>.7,1.,.46).astype(np.float32)
    left = side>0 if second ^ f.pad["turn wind"].active else side<0
    # Two fronts advancing across the road. One long flame with a torn trailing edge,
    # and a low hand-set front in seven separate sections.
    spread = .5+.5*np.sin(.23*t+low)
    gap = (.79-.48*spread-.18*go)*(1-build) if age>3 else 0.
    wind = .29*np.sin(11*lane+4*d-w)+.17*np.sin(7*d+4*z-1.64*w)
    reach = (1.18+.44*go+.56*low+.55*e.thump+wind)*f.knob["fuel"]
    if quiet:
        reach *= .68
    elif n//16%2:
        reach += .41*np.sin(1.7*w)
    off = d-gap
    heat = np.clip((reach-off)*1.8,0,1)*np.clip(off*13,0,1)
    tongue = np.cos(6*d-w+lane*5)+.4*np.sin(13*d+.78*w)
    blaze = heat*left*(tongue>-.71+.42*off)*(~end|diag|(tongue>.57))
    coals = (off>0) & (off<reach) & (grain>.76) & left
    if n//8%2 and not quiet:
        blaze = np.maximum(blaze, left*(off>0)*(off<reach*.54)*.86)
    fire = blaze*(.68+.34*go+.21*flare)
    out = c["brush"]*fire[:,None]+c["coal"]*(coals*.63)[:,None]
    # A kick sends a hot curl up the flank and round onto the roof.
    kick = np.clip(1.4-abs(d-gap-3.3*k)*2.55,0,1)*left
    out += c["match"]*(kick*(.28+.66*go))[:,None]
    # Sharp break hits blow a fan of glowing twigs over the gap.
    scatter = (.35+.65*go)*np.clip(1.2-abs(d-3.8+2.43*p+wind)*2.1,0,1)*(grain>.3)
    out += c["brush"]*(scatter*(.31+.65*go))[:,None]
    # Smoke remains behind the flame as it loses its fuel.
    ash = (d>2.3) & (np.sin(4*d-t*.6+lane*8)>.13) & (grain>.32)
    out += c["smoke"]*(ash*(.39+.38*e.air))[:,None]
    # The collision forks from the centre, then collapses into two charred stubs.
    if flare:
        wave = 4-d if second else d
        edge = age*1.93
        shell = np.clip((1.08-abs(wave-edge))*3.,0,1)
        if age<3.:
            out *= np.clip(1.3-.63*(edge-wave),.13,1)[:,None]
            out += c["white"]*shell[:,None]
        else:
            # Glowing branches break away from the crown in alternate gusts.
            branch = np.cos(6*wave+lane*3+w*1.31)
            out += c["brush"]*((branch>.1)*(wave>1.45)*flare*.91)[:,None]
            out += c["match"]*((branch>.8)*diag*flare*.64)[:,None]
    dim = .12+.88*min(1.,max(0.,togo/8))**1.5
    out *= dim*s.light*(.69 if quiet else 1.)
    # Seven separate match heads tucked into the lee of the wind.
    path = (d-gap)*(5.4 if quiet else 4.45 if n//8%2 else 3.7)
    cell = np.clip(path.astype(int),0,6)
    wick = (path-cell>.06)&(path-cell<.86)&(~left)
    fresh = (cell==v["spot"])*max(h.level,np.exp(-v["match"]/.63))
    hand = (.25+.25*go+.31*low+.42*v["hot"][cell])*(.82+.18*np.sin(w+lane*6))
    if quiet:
        hand *= .65
        wick &= (cell<=v["spot"]) | (v["hot"][cell]>.4)
    elif age<3:
        hand *= .23
    hand *= .36+.64*min(1.,max(0.,togo/4))
    out += (c["match"]*(hand*wick)[:,None]+c["white"]*(fresh*wick)[:,None])*s.hero_light
    rgb[i] = out*(face*min(1.,f.energy*4.2))[:,None]
