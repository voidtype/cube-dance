"""Cool To Hate. Two yellow eyes watch a lime tumbler inch along a shelf.
A white paw tests it on each syllable. On the chorus it goes over the
edge, accelerates down the post and breaks into skipping green splinters.
Then the cat finds more shelves. The next chorus is a double demolition."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cool To Hate", "artist": "The Offspring", "bpm": 166.55, "seconds": 167}
SWATCHES = {"glass":"#98ff06", "bottle":"#00af55", "eye":"#ffb000",
            "sock":"#fff4d2", "stripe":"#ff5500"}
KNOBS = {"gravity": Knob(1,.55,1.65), "claws": Knob(1,.45,1.55)}
PADS = {"push": Pad("fire","glass"), "pounce": Pad("hold","eye")}


def setup(cube):
    x,y,z = cube.xyz01.T
    across = cube.rails & (abs(x-.5)<abs(z-.5))
    shelf = np.flatnonzero(across & (z>.5) & (y>.5))
    side = np.flatnonzero(cube.rails & ~across & (y>.5))
    floor = np.flatnonzero(cube.rails & (y<.5))
    post = np.flatnonzero(cube.posts)
    return dict(hero=Hero("voice",355,990), score=Score(), x=x, y=y, z=z,
                shelf=shelf, side=side, post=post, floor=floor, across=across[floor],
                corner=np.flatnonzero(cube.corners), lace=cube.diagonals, grain=cube.rng.random(cube.n),
                t=0., swat=9., kick=9., scratch=9., note=0, start=0, push=99., fall=99.,
                shards=[], paw=0., bass=0., look=1, struck=False, pair=False)


def add(rgb,i,tone,power):
    j = np.flatnonzero(power>.009)
    rgb[i[j]] += tone*power[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",355,990), t=0., swat=9., kick=9., scratch=9., note=0,
                 start=0, push=99., fall=99., shards=[], paw=0., bass=0., look=1, struck=False, pair=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["swat"] += b
    v["push"] += b
    v["fall"] += b*f.knob["gravity"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["scratch"] = 0. if e.snap else v["scratch"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    if h.note:
        v.update(swat=0., note=v["note"]+1)
    if s.drop:
        v.update(start=e.beats, push=0., note=0)
    n,t = e.beats-v["start"],v["t"]
    big = np.clip((10-v["push"])/2,0,1)
    go = max(s.drive,big,min(.64,f.energy*1.8))
    repeat = e.beat and s.drops and s.storm>.59 and n%(4 if s.scene%2 else 8)==0
    if s.drop or f.pad["push"].pressed or (repeat and v["fall"]>2.4):
        v.update(fall=0., struck=False, pair=bool(s.drops%2==0 or n//16%2),
                 look=(-1 if (s.drops+n//8)%2==0 else 1), note=0)
    age,look = v["fall"],v["look"]
    if age>=1.35 and not v["struck"]:
        v["struck"] = True
        v["shards"] = v["shards"][-1:]+[[0.,look,v["pair"]]]
    snap,kick = v["scratch"],v["kick"]
    bass = v["bass"]
    bat = max(np.exp(-v["swat"]/.39),.48*h.level,float(f.pad["pounce"].held))
    v["paw"] += (bat-v["paw"])*(1-np.exp(-b/.09))
    # A row of glasses on the side shelves. The bass rattles them
    # against each other, hats catching their rims.
    i = v["side"]
    z = v["z"][i]
    row = z*(3 if n//16%2 else 4)+.24*bass*np.sign(v["x"][i]-.5)
    edge = abs(row-np.rint(row))
    add(rgb,i,c["bottle"],(edge<.095+.08*bass)*(.23+.52*go+.22*big))
    add(rgb,i,c["glass"],(abs(edge-.23)<.05)*(.23+.62*e.air)*go)

    # A ginger tail lashes up one post. The other takes three long
    # parallel claw marks after every snare.
    i = v["post"]
    y = 1-v["y"][i]
    front = v["z"][i]>.5
    right = (v["x"][i]>.5)==(look>0)
    sway = .46+.20*np.sin(t*(.78 if n//8%2 else 1.57))+.18*bass
    ring = (y*5+.6*np.sin(t*1.53)+.45*e.thump)%1
    tail = (~right)*(y>sway-.24)*(y<sway+.27+.19*bass)
    add(rgb,i,c["stripe"],tail*(ring<.6)*np.where(front,.48+.49*go,.17*big))
    add(rgb,i,c["eye"],tail*(ring<.17)*front*(.31+.53*e.thump))
    scratch = (1.32*snap-y+.11*np.sign(v["x"][i]-.5))
    rake = (scratch>0)*(scratch<.48*f.knob["claws"])*((scratch*6.5)%1<.54)
    add(rgb,i,c["eye"],rake*right*go*np.where(front,.83,.18*big))

    # Where the kick lands, each half of the floor tips up its pile
    # of broken glass. Bass opens the gaps between the pieces.
    j = v["floor"]
    x,z = v["x"][j],v["z"][j]
    u = np.where(v["across"],abs(x-.5)*2,z)
    near = np.where(v["across"],z>.5,z>.36)
    grit = (u*(3.6+1.3*bass)+.21*np.sin(t*.8))%1
    mound = (u>.64-.39*bass)*(grit<.48)
    add(rgb,j,c["bottle"],mound*go*np.where(near,.93,.12))
    bump = abs(u-(.89-1.15*kick))
    add(rgb,j,c["glass"],(bump<.21)*go*np.where(near,.74,.10))
    add(rgb,j,c["sock"],(bump<.048)*go*near*.47)
    # Follow the tumbler, whose open centre stays black even in flight.
    if age<1.5:
        drop = (age/1.35)**2
        d = abs(y-drop)
        falling = front*(right | v["pair"])
        glass = (d<.16+.06*drop)*falling
        rgb[i[glass]] = 0
        add(rgb,i,c["glass"],glass*((d>.065) | (v["grain"][i]>.78))*.98)
        add(rgb,i,c["sock"],(d<.035)*falling*.78)
        add(rgb,i,c["bottle"],falling*(y<drop-.21)*(y>drop-.55)*.85)
    # The break runs along the front, round the side and back up in
    # progressively shorter bounds. Later blows cross in the middle.
    for chip in v["shards"]:
        a,hand,both = chip
        chip[0] += b
        dist = np.where(v["across"], x if hand<0 else 1-x,1-z)
        if both:
            dist = np.minimum(dist,1-dist)
        spread = abs(dist-.58*a)
        flake = ((dist*7+.4*a)%1<.52) | (v["grain"][j]>.66)
        add(rgb,j,c["glass"],(spread<.31+.12*a)*flake*near*max(0.,1.12-.36*a))
        ha = a%1.28
        arc = (1-y)-1.72*ha*(1.28-ha)*np.exp(-a*.68)
        add(rgb,i,c["glass"],(abs(arc)<.18)*front*(v["grain"][i]>.32)*max(0.,1-a/3.6))
    v["shards"] = [q for q in v["shards"] if q[0]<3.6]
    k = v["corner"]
    below = v["y"][k]<.5
    home = ((v["x"][k]>.5)==(look>0)) | v["pair"]
    pop = max(0.,1-abs(age-1.35)*1.55)
    add(rgb,k,c["glass"],below*home*pop)
    add(rgb,k,c["bottle"],v["lace"][k]*(v["z"][k]>.5)*go*(below | (home & (age<1.3)))*(.32+.56*bass))
    if big:
        add(rgb,k,c["glass"],(~below)*home*big*.85*max(0.,1-age))
        add(rgb,i,c["bottle"],(~front)*(ring>.57)*big*.63)
        add(rgb,j,c["glass"],(grit>.75)*big*.65)
    rgb *= s.light*(.21+.79*np.clip(s.togo/8,0,1))

    # Keep the two eyes isolated against black. Tiny shifts of the
    # pupils look towards the cup, then out at the crowd.
    i = v["shelf"]
    x = v["x"][i] if look>0 else 1-v["x"][i]
    peek = max(0.,1-abs(v["swat"]-.55)*3)
    eye = abs(abs(x-.274)-.091)
    gaze = abs(abs(x-.274-.016*(1-peek))-.091)
    add(rgb,i,c["eye"],(eye<.052)*(gaze>.009)*(.84+.15*peek)*s.hero_light)
    pos = .616+.021*min(8,v["note"]%10)+.025*v["paw"]
    if s.togo<12:
        pos = .73+.071*(1-s.togo/12)
    if age<2:
        pos = .94
    tip = .493+(pos-.64)*v["paw"]
    if age<.68:
        tip = .835-.45*age
    add(rgb,i,c["stripe"],(x>.455)*(x<tip)*.52*s.hero_light)
    add(rgb,i,c["sock"],(abs(x-tip)<.032+.02*bat)*(.46+.51*bat)*s.hero_light)
    if age>1.6:
        rim = abs(x-pos)
        add(rgb,i,c["glass"],(rim<.085)*(rim>.035)*.99*s.hero_light)
        add(rgb,i,c["bottle"],(rim<=.035)*(f.cube.xyz[i,1]<1.14)*.8*s.hero_light)
    rgb *= min(1.,.12+f.energy*3.5)
