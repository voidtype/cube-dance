"""Freedom. A red boat lies on cracked mud, held down by a chain of brass links.
The vocal rocks the bow, the sea gets under the keel and the chain tears away.
The hull rides a green breaker to the roof. On the return the stern goes
first, the two ends pitching over one another in a cross sea."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Freedom - Sub Focus & Wilkinson", "artist": "Sub Focus, Wilkinson, Empara Mi", "bpm": 174.0, "seconds": 242}
SWATCHES = {"paint": "#ff2110", "mud": "#a04614", "brass": "#ffad39",
            "sea": "#02e89a", "deep": "#008173", "salt": "#fff5ca"}
KNOBS = {"roll": Knob(1, 0, 1.6), "draught": Knob(1, .55, 1.4)}
PADS = {"break free": Pad("fire", "sea"), "bow up": Pad("hold", "brass")}


def setup(cube):
    a = Place(cube)
    x,y,z = cube.xyz01.T
    # Unfold each half of the front square, keel to masthead. At each
    # corner the hull continues round onto the adjoining beam.
    side = cube.rails & (np.abs(a.x) > np.abs(a.z))
    frame = np.flatnonzero(~side)
    run = np.where(cube.posts, .5+y, np.where(y<.5, abs(x-.5), 2-abs(x-.5)))
    run[cube.corners] = np.where(y[cube.corners]<.5, .5, 1.5)
    water = np.flatnonzero(side)
    return dict(score=Score(), hero=Hero("voice", 300, 920), i=frame, d=run[frame],
                hand=np.sign(x[frame]-.5), front=z[frame]>.5, grain=a.grain[frame],
                j=water, depth=1-z[water], top=y[water]>.5, bank=np.sign(x[water]-.5),
                echo=(np.abs(cube.xyz[frame,2])>1.26), clock=0., kick=9., snap=9., free=99.,
                rock=0., voice=0., afloat=0., start=0, bow=1, low=0.)


def put(rgb,i,tone,power):
    j = np.flatnonzero(power>.01)
    rgb[i[j]] += tone*power[j,None]


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,920), clock=0., kick=9., snap=9., free=99.,
                 rock=0., voice=0., afloat=0., start=0, bow=1, low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["free"] += b
    if s.drop or f.pad["break free"].pressed:
        v.update(free=0., start=e.beats, afloat=1.)
    age = v["free"]
    n = e.beats-v["start"]
    cross = s.drops > 0 and s.drops%2 == 0
    launch = np.clip((10-age)/2,0,1)
    drive = max(s.drive, launch)
    v["afloat"] += (float(launch>0 or (s.drops and s.storm>.56 and s.calm<3))-v["afloat"])*(1-np.exp(-b/3))
    sail = v["afloat"]
    if h.note:
        v["bow"] *= -1
        v["voice"] = 1.
    v["voice"] = max(v["voice"]*np.exp(-b/.46), h.level*.75)
    v["rock"] += (v["voice"]-v["rock"])*(1-np.exp(-b/.18))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    bass = v["low"]
    t = v["clock"]
    kick = max(0.,1-v["kick"]/1.1)
    # The first heave takes two beats. Once free she rolls in eight,
    # then four, then plunges almost to the bed between waves.
    phase = age*np.pi/(4 if s.scene%3==0 else 2)
    swell = .5+.5*np.cos(phase-np.pi/2)
    lift = min(1., age/2)
    high = 1.56*(1-(1-lift)**2) if age<2 else .91+.66*swell
    if age>=8 and s.scene%3==2:
        high = .42+1.2*swell
    i,d,side,front = v["i"],v["d"],v["hand"],v["front"]
    weight = np.where(front, 1., v["echo"]*(.17+.2*drive))
    bow = -1 if cross else 1
    lean = .105+.12*v["rock"]+.07*np.sin(.39*t)
    lean += sail*(.23 if cross else .14)*np.sin(phase*2)
    if f.pad["bow up"].held:
        lean += .32
    centre = (.27+.09*e.lift+.08*v["rock"])*(1-sail) + sail*high
    centre += .17*kick*drive
    roll = lean*bow*f.knob["roll"]
    keel = np.clip(centre+side*roll-(~front)*.17*sail, .16, 1.78)
    if cross and age < 8:
        # The two ends take turns breaching on the second launch.
        keel = np.clip(keel - .66*(.5+.5*side*np.cos(age*np.pi/2)), .16, 1.78)
    off = d-keel
    width = (.17+.074*drive+.074*launch)*f.knob["draught"]
    # Flaking timbers, three bright brass strakes as the singer hauls.
    plank = np.clip((width-abs(off))*48,0,1)
    paint = (.54+.32*drive+.18*kick)*np.where(v["grain"]<.12*(1-sail),.18,1.)
    put(rgb,i,c["paint"],plank*weight*paint)
    if sail<.98:
        cracks = np.sin(34*d+side)*np.cos(13*d+side)>.17
        put(rgb,i,c["mud"],cracks*front*(d<.55)*(1-sail)*(.54+.23*e.thump))
        link = d-.47-.08*np.sin(2*t)-.15*v["rock"]
        put(rgb,i,c["brass"],(side==bow)*front*(link>=0)*(link<.68)*(link*10%1<.54)*(1-sail)*.8)
    # Deep water and a line of foam pressed against the bottom of the boat.
    depth = -off-width+.03
    sea = (.13+.22*bass+.11*kick+.14*launch)*(.45+.55*drive)
    foam = np.clip((sea*.56-abs(depth-sea*.5))*42,0,1)
    put(rgb,i,c["sea"],foam*weight*(.22+.62*sail+.25*drive))
    # Snare spray shoots clear of the gunwales and breaks up on the way.
    snap = v["snap"]
    if snap<1.3:
        gap = abs(off)-width-.76*snap
        spray = np.clip((.21-abs(gap))*16,0,1)*(.3+.7*(v["grain"]>.42))
        put(rgb,i,c["sea"],spray*(1.3-snap)*weight*(.28+.72*drive))
    if age<3:
        torn = abs(d-(.52+age*.73))
        put(rgb,i,c["brass"],(torn<.22)*front*((d*9)%1<.65)*(1-age/3))
    # Along the side beams the tide comes in from the back. Kick sends
    # the wake back out, bass widens each ridge. Hats pick out its froth.
    j,z,top,bank = v["j"],v["depth"],v["top"],v["bank"]
    surf = np.where(top, sail*(.5+.5*swell), 1-.44*sail)
    tide = .69-.38*e.lift-.22*np.sin(t*.48)
    put(rgb,j,c["deep"],(~top)*(z>tide)*(z<tide+.24)*(1-sail)*(.26+.48*bass))
    put(rgb,j,c["sea"],(~top)*(abs(z-tide)<.053)*(1-sail)*.86)
    run = z + bank*.09*np.sin(phase) if n//8%2 else z
    if n//16%2:
        run = np.where(bank==bow,run,1-run)
    ridge = abs((run*2.4-.48*t)%1-.5)
    put(rgb,j,c["deep"],(ridge<.09+.17*bass)*surf*drive*.97)
    put(rgb,j,c["salt"],(ridge<.042)*surf*drive*min(1.,2*e.air))
    if kick:
        put(rgb,j,c["sea"],(abs(z-1.32*v["kick"])<.24)*surf*drive*(.6+.4*kick))
    if launch:
        put(rgb,j,c["sea"],top*(ridge<.21)*launch*.77)
    rgb *= s.light*(.23+.77*np.clip(s.togo/8,0,1))
    # The voice rides on the front gunwale. Its bright end changes
    # sides on every syllable, the pitch changes the spacing of the ribs.
    rim = abs(off-width+.04)
    ribs = (abs(off)* (9+3*h.pitch))%1<.32
    call = (side==v["bow"])*v["voice"]
    put(rgb,i,c["brass"],ribs*plank*front*(.18+.76*call)*s.hero_light)
    put(rgb,i,c["salt"],(rim<.034+.07*call)*front*(.47+.65*call)*s.hero_light)
    rgb *= min(1.,.16+3.5*f.energy)
