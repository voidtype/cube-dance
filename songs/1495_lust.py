"""Two apartment towers in the last sun. The singer switches on a room in
one tower and its lover answers across the street. With each kick the violet
shadows come closer. When they touch they turn crimson and race up each other's
walls. Next time the roofs meet first. The last embrace closes from both ends."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lust - Break Remix", "artist": "Jaguar Skills, Chords, Matti Roots, Break", "bpm": 171.0, "seconds": 303}
SWATCHES = {"sun": "#ff9609", "blind": "#dd5003", "room": "#fff2b2",
            "long": "#6614fb", "touch": "#ff0033", "lip": "#ff6180"}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # The walk from the middle of the street up either wall to the roof.
    along = np.where(abs(y)<abs(x), 2+y, np.where(y>0,4-abs(x),abs(x)))
    wall = np.flatnonzero(cube.posts)
    floor = (y[wall]+.83)*4.2
    skyline = np.floor(floor).astype(int)
    windows = ((floor-skyline)<.61) & (abs(y[wall])<.8)
    alley = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    face = np.flatnonzero(z>.77)
    return dict(score=Score(), hero=Hero("voice",290,920), x=x,y=y,z=z,
                wall=wall, floor=skyline, windows=windows,
                face=face, walk=along[face], alley=alley,
                kick=9., clap=9., side=1, t=0., lean=0., reach=0., low=0.,
                start=0, verse=0, notes=[], roof=np.flatnonzero((y>.79)&(z>.79)),
                sill=cube.diagonals[face])


def put(rgb,i,col,light):
    a = np.flatnonzero(light>.012)
    rgb[i[a]] += light[a,None]*col


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",290,920), kick=9., clap=9., side=1, t=0.,
                  lean=0., reach=0., low=0., start=0, verse=0, notes=[])
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats,verse=s.drops)
        if f.track and f.track.phrase:
            st["verse"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                      for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12))
    n = e.beats-st["start"]
    act, mirror, swap = s.scene%4, n//16%2, 1-2*(n//8%2)
    st["t"] += db
    t,age,verse = st["t"],s.since,st["verse"]
    embrace = min(1.,max(0.,(12-age)/4))
    drive = max(embrace,s.drive)
    night = verse and (s.calm<5 or embrace)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+db
    st["clap"] = 0. if e.snap else st["clap"]+db
    k,clap = st["kick"],st["clap"]
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-db/.16))
    bass = st["low"]
    # One facade in sunlight, one with the blinds drawn. The pattern of
    # occupied floors changes at the ends of the vocal phrases.
    i = st["wall"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    floors = st["floor"]
    sun = (x*swap>0)
    room = st["windows"]
    shade = (floors+mirror+(x>0)+n//4)%3
    width = .78 if night else .44+.33*min(1.,s.opened/48)
    visible = (z>0) | ((x*swap<0) & (drive>.42) & (shade==1))
    # The shadow of the opposite building picks off the floors in steps.
    # Keep one tower tall while sunlight slides down the other.
    stair = np.floor(2.9+2.85*np.sin(np.pi*t/8.))
    if not night:
        visible &= sun | (floors<=stair)
        put(rgb,i,c["sun"], (floors==stair)*room*(z>0)*(~sun)*.86)
    put(rgb,i,c["sun"], room*visible*(abs(y)<width)*(shade!=0)*
        np.where(z>0,.42+.35*sun,.29)*(.84+.16*np.sin(y*5+t*.7)))
    put(rgb,i,c["blind"],room*visible*(shade==0)*(z>0)*(.35+.45*bass))
    # A snare flings the slats wide from one roof towards the other.
    i = st["roof"]
    x = st["x"][i]
    bar = abs(x*swap+1-min(2.,clap*3.8))
    snap = max(0.,1.-clap)*(.32+.68*drive)
    put(rgb,i,c["sun"],(bar<.51)*snap)
    put(rgb,i,c["room"],(bar<.17)*snap*.85)
    # Side streets in perspective. Bass pushes the shadow into the distance,
    # hats make a row of little reflected windows in the top rails.
    i = st["alley"]
    z,y,x = st["z"][i],st["y"][i],st["x"][i]
    lim = .18+.68*bass
    tiles = abs(z*3-np.rint(z*3))<.20
    put(rgb,i,c["long"],(y<0)*(z>.78-1.4*lim)*(z<.72)*(.33+.61*drive)*((x*swap<0)|(z>.38)))
    phase = f.audio.beat if f.audio.beat_confidence>.4 else k%1.
    hat = max(0.,1.-abs(.5-phase)*4)*min(1.,e.air*3)
    put(rgb,i,c["sun"],tiles*(y>0)*(z>-.45)*(.19+.66*hat)*(x*swap>0))
    if embrace:
        put(rgb,i,c["touch"],(y*swap>0)*(abs(z)<.63)*embrace)

    # Two fingers of shadow, one on either side of an ever narrower gap.
    # The towers remain upright while the shadows lean with the low end.
    i = st["face"]
    u,x = st["walk"],st["x"][i]
    st["lean"] += (swap*(bass-.38)-st["lean"])*(1-np.exp(-db/.23))
    if e.kick:
        st["reach"] = min(.86,st["reach"]+.046)
    if s.calm>3:
        st["reach"] *= np.exp(-db/11)
    press = min(1.,max(0.,1.-s.togo/32))
    toe = max(.035,.78-.52*max(st["reach"],press)-.16*bass-.15*e.thump)
    offset = .19*st["lean"]*np.sign(x)
    d = u
    if night and (verse==2 or act==2):
        d = 4.-u
    elif night and verse>=3:
        d = np.minimum(u,4.-u)
    if night:
        # At contact the seam travels up in four beats, hangs, then unwinds.
        reach = 2. if verse>=3 and act!=2 else 4.
        if age<8:
            at = reach*min(1.,age/4.) if age<4 else reach*(1.-.8*((age-4)/4.)**2)
            spread = .64+.23*bass
        else:
            swing = np.sin(np.pi*t/(4 if act in (0,3) else 8))
            at = .44+(.31+.23*swing)*reach+.45*bass
            spread = (.21 if verse>=3 else .31)+.25*bass
            if mirror:
                at += .42*np.sign(x)*swap
        centre = d-at-offset
        overlap = abs(centre)<spread
        shadow = (abs(centre)<spread+(.36 if verse>=3 else .51)) & ~overlap
        rgb[i] *= np.where(overlap|shadow,.09,1.)[:,None]
        put(rgb,i,c["long"],shadow*(.53+.40*drive))
        put(rgb,i,c["touch"],overlap*(.78+.32*bass))
        put(rgb,i,c["lip"],(abs(centre)<.08+.14*e.thump)*(.58+.4*embrace))
    else:
        shadow = (u>toe+offset)&(u<1.18+.37*bass)
        rgb[i] *= np.where(shadow,.10,1.)[:,None]
        put(rgb,i,c["long"],shadow*(.58+.36*bass))
        put(rgb,i,c["sun"],(abs(u-toe-offset)<.069)*.88)
    # Kick drives a second sharp heel down the street. The crossed laces
    # switch on briefly where the shoes leave the pavement.
    heel = abs(u-(1.-min(1.,k*1.94)))
    put(rgb,i,c["touch"] if night else c["blind"],(heel<.29)*max(0.,1.18-k)*drive)
    put(rgb,i,c["sun"],st["sill"]*(u<1.35)*e.thump*drive*.8)
    rgb *= s.light*(.14+.86*min(1.,max(0.,s.togo/8)))*(.76+.24*drive)

    # Every syllable picks a floor. One gold window answers the other
    # half a beat later, even across a pitch change in the meantime.
    for note in st["notes"]:
        if note is not st["notes"][-1] or not h.on or note[0]<.54:
            note[0] += db
    if h.note:
        st["side"] *= -1
        st["notes"] = st["notes"][-3:] + [[0.,st["side"],int(round(6*h.pitch))]]
    st["notes"] = [a for a in st["notes"] if a[0]<1.8]
    i = st["wall"]
    x,z = st["x"][i],st["z"][i]
    lights = np.zeros_like(x)
    for age,sign,level in st["notes"]:
        for echo in (0,1):
            lag = age-.5*echo
            if lag<0:
                continue
            side = sign*(1-2*echo)
            floor = 6-level if echo and mirror else level
            target = (x*side>0)&(z>0)&(floors==floor)
            lights[target] = np.maximum(lights[target],min(1.,1.65*np.exp(-lag/.54)))
    rgb[i] *= (1.-lights[:,None])
    put(rgb,i,c["room"],lights*s.hero_light)
    rgb *= min(1.,.20+3.6*f.energy)
