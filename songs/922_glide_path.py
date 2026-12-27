"""The Approach (Reprise). Blind landing through amber radio beams. The high
tone steers the localizer and the sub tilts the glide slope. Their four ends
hunt around the windscreen until they lock dead centre. One suspension bounce,
then the beams cut out and a runway rushes underneath. Brake discs go cherry red,
wing lights shear through the mist and white piano keys turn into red stop bars."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"The Approach (Reprise)","artist":"Noisia","bpm":100.0,"seconds":119}
SWATCHES = {"amber":"#ffa32b", "pale":"#ffdb89", "lamp":"#fffaff",
            "brake":"#fb0921", "fog":"#882039"}
KNOBS = {"bank":Knob(1.,0.,1.9), "speed":Knob(1.,.35,1.9)}
PADS = {"align":Pad("hold","pale"), "bump":Pad("fire","brake")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Use the whole windscreen, including the wire lacing at its four corners.
    glass = np.flatnonzero((z>.97)&(cube.posts|cube.corners|(abs(x)<=1.001)))
    side = cube.rails & (abs(z)<=1.001) & (abs(x)>1.)
    floor = np.flatnonzero(side & (y<0))
    wing = np.flatnonzero(side & (y>0))
    return dict(score=Score(),tone=Hero("lead",365,704),glass=glass, floor=floor, wing=wing,
                x=x,y=y,z=z,posts=np.flatnonzero(cube.posts),lace=cube.diagonals,
                corners=np.flatnonzero(cube.corners), rail=np.flatnonzero(cube.rails&(z>.98)),
                time=0.,roll=0.,steer=0.,glide=.6,low=0.,pitch=.5,hit=9.,
                snap=9.,kick=9.,bounce=99.,travel=0.,hand=1,start=0,ground=False,
                heat=0.,note=0)


def put(rgb,i,col,v):
    j = np.flatnonzero(v>.006)
    rgb[i[j]] += v[j,None]*col


def render(f,rgb):
    m,c = f.state,f.colour
    if f.discontinuity:
        m.update(tone=Hero("lead",365,704),time=0.,roll=0.,steer=0.,glide=.6,low=0.,
                 pitch=.5,hit=9.,snap=9.,kick=9.,bounce=99.,travel=0.,hand=1,
                 start=0,ground=False,heat=0.,note=0)
    h = m["tone"]
    s = m["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    m["time"] += b
    t = m["time"]
    m["hit"] += b
    if h.note or (h.on and abs(h.pitch-m["pitch"])>.17 and m["hit"]>.24):
        m.update(hit=0.,pitch=h.pitch,note=m["note"]+1)
    if s.drop:
        m.update(start=e.beats,ground=True,travel=0.,heat=1.)
    if f.track and f.track.phrase and f.track.phrase.kind=="outro":
        m["ground"] = True
    ground = m["ground"]
    m["bounce"] = 0. if s.drop or f.pad["bump"].pressed else m["bounce"]+b
    m["kick"] = 0. if e.kick or s.drop else m["kick"]+b
    m["snap"] = 0. if e.snap else m["snap"]+b
    if e.snap:
        m["hand"] *= -1
    m["low"] += (e.rumble-m["low"])*(1-np.exp(-b/.19))
    m["heat"] += (m["low"]-m["heat"])*(1-np.exp(-b/2.2))
    n = e.beats-m["start"]
    block,rev = n//8%2,n//16%2
    low,heat,k,a = m["low"],m["heat"],m["kick"],m["snap"]
    bounce = m["bounce"]
    tyre = min(1.,max(0.,(10-s.since)/2))
    power = max(s.drive,tyre)
    strike = max(h.level,np.exp(-m["hit"]/.28))
    closing = min(1.,max(0.,(32-s.togo)/28))
    near = 1. if ground else max(closing,1.-np.exp(-t/46))
    # A pair of projected lines. With the heel of the plane down, the first
    # cuts both posts at different heights and the second misses the centre.
    hunting = (1.-closing)*(not f.pad["align"].held)
    bank = (.32*np.sin(t*.38)+.12*np.cos(t*.71)+.09*e.crack)*hunting*f.knob["bank"]
    steer = (.39*np.sin(t*.65)+.72*(m["pitch"]-.45))*hunting
    glide = (.58*np.cos(t*.30)+.53*(low-.4))*hunting
    for key,target,lag in (("roll",bank,.38),("steer",steer,.21),("glide",glide,.61)):
        m[key] += (target-m[key])*(1-np.exp(-b/lag))
    i = m["glass"]
    x,y = m["x"][i],m["y"][i]
    if not ground or bounce<.8 or f.pad["align"].held:
        r = m["roll"]
        # Tip the horizon on impact, then snuff both beams.
        hop = .75*np.sin(np.pi*min(1.,bounce/.8)) if ground else 0.
        level = abs(y*np.cos(r)-x*np.sin(r)-m["glide"]+hop)
        course = abs(x*np.cos(r)+y*np.sin(r)-m["steer"])
        w = .18+.13*power+.071*strike
        beam = np.minimum(course,level)
        strength = 1. if not ground or f.pad["align"].held else max(0.,1.-bounce/.8)
        window = np.clip((w-beam)*25,0,1)
        ticks = (abs(beam-w-.12)<.05)&(abs(x)+abs(y)<1.94)
        put(rgb,i,c["amber"],(window*.69+ticks*.59)*strength)
        put(rgb,i,c["pale"],(level<.078+.064*low)*strength*(.59+.32*low))
        put(rgb,i,c["lamp"],(course<.076+.054*strike)*strike*strength)
    # Perspective runway lights. Compress their spacing at the vanishing
    # point and widen the gap between the rows as the plane gets close.
    m["travel"] += b*f.knob["speed"]*(.25+.48*near+.77*power+.38*low)
    travel = m["travel"]
    i = m["floor"]
    u,x = m["z"][i],m["x"][i]
    q = 2.5*np.log(1.52+u)-travel
    dist = abs(q-np.rint(q))
    spots = dist<(.065+.098*near+.063*e.thump)
    weight = (.24+.56*near)*(.68+.32*u)
    red = ground and (s.scene%3==2 or rev)
    put(rgb,i,c["brake" if red else "lamp"],spots*weight)
    # Wing beacons travel inwards on the snare. The hat glints on the
    # opposite leading edge, across the full depth of the frame.
    i = m["wing"]
    u,x = m["z"][i],m["x"][i]
    d = abs(u-.9+min(2.,2.4*a))
    wing = x*m["hand"]>0
    put(rgb,i,c["lamp"],(d<.41)*wing*max(0.,.87-a)*(.35+.58*power))
    put(rgb,i,c["brake"],(abs(u+.53)<.22)*(~wing)*min(1.,e.air*3.4)*power)
    # Approach markers, then the pairs of rectangular threshold stripes.
    # Stripes run out from the centre as the kick throws the wheels apart.
    i = m["rail"]
    x,y = m["x"][i],m["y"][i]
    bottom = y<0
    radius = abs(x)
    if not ground:
        outside = abs(radius-(.17+.54*near+.17*e.thump))
        put(rgb,i,c["lamp"],bottom*(outside<.053+.109*near)*(.24+.48*near))
        put(rgb,i,c["fog"],(~bottom)*(abs(radius-.85)<.13)*(.28+.47*power))
    else:
        phase = min(1.,k*1.75)
        axle = .18+.6*(1-phase if block else phase)
        skid = abs(radius-axle)
        teeth = np.cos(19*x+np.sign(x)*travel*1.5)>.02
        put(rgb,i,c["brake"],bottom*(skid<.37)*(.54+.45*e.thump))
        put(rgb,i,c["lamp"],bottom*teeth*(.42+.43*tyre))
        # Overhead marker board: one chevron per tone. The final third
        # of the run replaces the white centre line with stop bars.
        aim = (m["pitch"]-.5)*1.48
        gap = abs(x-aim) if not rev else abs(radius-abs(aim))
        put(rgb,i,c["brake" if red else "fog"],(~bottom)*(gap<.28+.09*low)*(.68+.25*strike))
        put(rgb,i,c["lamp"],(~bottom)*(gap<.16)*strike)
    # Shock struts and brakes. Compress on kick, chatter on the high
    # tone, let the heat trail off up the posts on release.
    i = m["posts"]
    x,y,z = m["x"][i],m["y"][i],m["z"][i]
    side = np.sign(x)
    if ground:
        jump = 1.19*np.sin(np.pi*min(1.,bounce/1.6))
        strut = -.77+.47*low+.42*min(1.,k*1.63)+jump
        if rev:
            strut += .29*np.sin(1.7*t)*side
        delta = y-strut
        glow = (.47+.51*power)*np.where(z>0,1.,.46)
        put(rgb,i,c["brake"],(abs(delta)<.23+.27*heat)*glow)
        put(rgb,i,c["lamp"],(abs(delta)<.075+.093*e.thump)*glow*(.3+.57*e.thump))
        cloud = abs(y+.72-1.8*a-.2*side)
        put(rgb,i,c["lamp"],(cloud<.26)*glow*max(0.,.7-a))
        if tyre:
            smoke = (abs(y-.67-.21*np.sin(1.4*t+side))<.24)&(abs(delta)>.49)
            put(rgb,i,c["lamp"],smoke*glow*tyre*.56)
    else:
        lift = abs(y+.84-1.18*min(1.,k*1.5)+.14*side)
        put(rgb,i,c["amber"],(lift<.19)*power*np.where(z>0,.47,.29)*max(0.,1.-k))
    # Alternating navigation lamps fold towards the threshold on approach.
    i = m["corners"]
    x,y,z = m["x"][i],m["y"][i],m["z"][i]
    active = (x*m["hand"]>0)^(y>0)
    if ground:
        put(rgb,i,c["brake"],(z>0)*(y<0)*(~m["lace"][i])*(.47+.45*low))
        put(rgb,i,c["lamp"],(z>0)*m["lace"][i]*(active|bool(tyre))*(.29+.31*tyre+.19*e.crack))
        put(rgb,i,c["fog"],(z<0)*active*(~m["lace"][i])*power*.54)
    else:
        put(rgb,i,c["brake"],(z>0)*active*m["lace"][i]*(.31+.4*low))
        put(rgb,i,c["fog"],(z>0)*(~active)*(~m["lace"][i])*(.20+.44*power))
    # Let the instruments come out of the dark before the beat arrives.
    fade = 1. if ground else .32+.68*min(1.,t/23)
    rgb *= fade*s.light*max(.24,min(1.,s.togo/8))*min(1.,.22+3.1*f.energy)
