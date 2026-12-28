"""Poker Face. An octopus can change its colour but its eyes give it away.
A pair of pale, black-slit eyes darts with every syllable. Eight wine red arms
tap out a bluff in rows of suckers on the glass. One tries the top seam.
On the downbeat it pours through a pinhole and the tank rocks, leaving a blue
impression of each arm. Next time the two halves escape in opposite directions.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Poker Face", "artist": "Lady Gaga", "bpm": 119.0, "seconds": 237}
SWATCHES = {"wine": "#ae0036", "cup": "#ff3162", "tank": "#075aff",
            "foam": "#09caff", "eye": "#ffedbc"}
KNOBS = {"reach": Knob(1, .6, 1.42), "rock": Knob(1, .1, 1.6)}
PADS = {"escape": Pad("fire", "foam"), "wink": Pad("hold", "eye")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x, g.y, g.z
    # Four limbs on the front, four pointing into the tank behind them.
    axis = np.argmin(np.abs(cube.xyz), axis=1)
    side = axis == 2
    arm = np.where(side, 4 + 2*(x>0) + (y>0),
                   np.where(axis == 1, 2*(x>0), 1 + 2*(y<0)))
    u = np.where(side, 1-z, np.where(axis == 1, 1-y, 1+x*np.sign(y)))*.5
    front = (z>.74) & ~side
    eyes = np.flatnonzero(cube.posts & (z>0))
    return dict(score=Score(), hero=Hero("voice",300,1110), arm=arm, u=u,
                front=front, side=side, eyes=eyes, x=x, y=y, z=z,
                depth=np.where(front,1.,np.where(side,.72,.085)).astype('f'),
                holes=[g.gaps[:,i].astype('f') for i in (7,3)],
                bottom=(y<-.74)&~cube.posts, top=(y>.74)&~cube.posts,
                rail=np.where(side,z,x), clock=0., kick=8., slap=8., age=99.,
                note=9., look=.5, hand=1, beat=0, grasp=np.zeros(8,'f'),
                phases=np.arange(8,dtype='f')*2.39, home=0)


def put(rgb, tone, level):
    i = np.flatnonzero(level>.008)
    a = level[i]
    for channel in range(3):
        rgb[i,channel] += tone[channel]*a


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,1110),clock=0.,kick=8.,slap=8.,age=99.,
                 note=9.,look=.5,hand=1,beat=0,home=0)
        v["grasp"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,d = s.ear,f.dt/s.span
    v["clock"] += d
    v["age"] += d
    v["note"] += d
    v["kick"] = 0. if e.kick else v["kick"]+d
    v["slap"] = 0. if e.snap else v["slap"]+d
    if s.drop or f.pad["escape"].pressed:
        v.update(age=0.,home=e.beats,kick=0.)
    n = e.beats-v["home"]
    age,t = v["age"],v["clock"]
    surge = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,surge)
    live = min(1.,.23+3*f.energy)
    pull = min(1.,max(0.,(8-s.togo)/8))
    split = s.drops>0 and s.drops%2==0
    turn = (s.scene+s.drops)%3
    arm,u,x,y = v["arm"],v["u"],v["x"],v["y"]
    depth = v["depth"]
    v["grasp"] *= np.exp(-d/.64)
    if h.note or (h.on and v["note"]>.28 and abs(h.pitch-v["look"])>.21):
        v.update(note=0.,look=h.pitch,hand=-v["hand"])
        finger = (0,2,1,3,6,4,5,7)[v["beat"]%8]
        v["beat"] += 1
        v["grasp"][finger] = 1.
    tell = max(np.exp(-v["note"]/.38),h.level*.76)
    # Arms extend independently until the voice attracts them to the same seam.
    phase = v["phases"]
    feel = np.sin(phase + t*(.78+.11*(np.arange(8)%4)))
    if turn == 1:
        feel = np.cos(1.57*t+phase%3)
    if n//16%2:
        u = np.where((arm<4)&(arm!=1),1-u,u)
    q = v["grasp"][arm]
    reach = (.23+.11*go+.15*feel[arm]+.15*e.rumble+.28*q)*f.knob["reach"]
    gap = v["holes"][0 if s.drops%2==0 else 1]
    if pull:
        reach = reach*(1-pull)+pull*(1.07-gap*.84)
    if split and age<8:
        gap = np.minimum(*v["holes"])
    if age<2:
        reach = .78 - .23*gap
        u = (gap+age*.68)%1
    cups = u*(6 if n//8%2 else 5)-.6*np.sin(phase[arm]+t*1.43)-.35*q
    rim = np.abs(cups-np.rint(cups))
    # Mantle contracts towards the hole. The drained glass carries an inverted print.
    mask = (u<reach) & (v["front"] | (v["side"] & ((arm%2==n//8%2) | (q>.22) | (surge>.3))))
    wet = min(1.,max(0.,(age-1.5)*.5))*min(1.,max(0.,(17-age)/5))
    flush = np.clip((gap+age*.95-1.47)*6,0,1) if age<2 else wet
    flesh = mask*depth*(.42+.48*go+.24*q+.28*surge)
    skin = flesh*((rim<.174)|(u<.075)|(q>.61))
    put(rgb,c["wine"],skin*(1-flush))
    put(rgb,c["tank"],skin*flush)
    suck = flesh*((rim<.083)|(abs(u-reach)<.055))*(.55+.61*e.rumble+.4*q)
    put(rgb,c["cup"],suck*(1-flush))
    put(rgb,c["foam"],suck*flush)
    if age<3:
        ring = np.abs(gap-.09-.52*age)
        put(rgb,c["foam"],(ring<.20)*depth*1.2)
        put(rgb,c["eye"],(ring<.055)*depth*.9)
    # Water rocks across the posts. A kick pushes up two crests from
    # under the tank. The snare throws spray back along the lid.
    rock = (.13+.17*go+.39*wet)*np.sin(t*1.54)*f.knob["rock"]
    level = .14 + rock*(x if turn!=2 else v["z"]*x) + .18*e.rumble
    off = y-level
    post = f.cube.posts
    put(rgb,c["tank"],post*(abs(off)<.095+.105*e.rumble+.13*surge)*depth*(.55+.43*go))
    put(rgb,c["foam"],post*(abs(off-.095)<.049)*depth*(.5+.44*go))
    rail = v["rail"]
    k,a = v["kick"],v["slap"]
    if k<.85:
        crest = abs(abs(rail)-min(.93,k*1.6))
        put(rgb,c["tank"],v["bottom"]*(v["z"]>.12)*(crest<.235)*(.4+.75*go)*depth)
        put(rgb,c["foam"],v["bottom"]*(v["z"]>.12)*(crest<.108)*go*depth)
    if a<.87:
        spray = abs(rail*(1 if n//8%2 else -1)+.75-2.3*a)
        put(rgb,c["foam"],v["top"]*(v["z"]>.12)*(spray<.30)*depth*go)
        put(rgb,c["eye"],v["top"]*(v["z"]>.12)*(spray<.11)*depth*go*.75)
    rgb *= s.light*(1-.72*pull)*(1-.22*tell)*(1+.29*surge)
    # Black pupils jump between lids, so even repeated pitches have a distinct tell.
    i = v["eyes"]
    gaze = .29+.52*(v["look"]-.5)+.10*np.sin(.55*t)
    if split and age<16:
        gaze *= np.sign(x[i])*np.cos(.785*age)
    dist = y[i]-gaze
    size = .12+.133*tell+.05*surge
    if f.pad["wink"].held:
        size = np.where(x[i]>0,.027,size)
    slit = abs(dist-.052*v["hand"])<.048
    iris = (abs(dist)<size)
    rgb[i[iris]] = 0
    rgb[i] += (iris*~slit*(.55+.75*tell)*s.hero_light)[:,None]*c["eye"]
    rgb *= live
