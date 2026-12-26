"""A nickel starting crank swings over the front of a stubborn old motor.
Each heave gets further. A bark from the lead coughs a cloud of blue oil out
of the valves. On ignition the handle flies clear, the four conrods start
firing 1-3-4-2 and the riff blows blue flames straight out of the exhaust.
The next start engages the opposed bank of cylinders as well.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Crank It Up", "artist": "HI-LO", "bpm": 126.0, "seconds": 281}
SWATCHES = {"bore": "#b4320e", "spark": "#ffde62", "oil": "#063eff",
            "gas": "#539aff", "nickel": "#dfedda"}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz.T/1.3
    # A crooked lever across the top and down both cheeks of the radiator.
    j = np.flatnonzero((z>.81) & (g.post | (y>.8)))
    arc = np.where(y[j]>.8, x[j]*.5, np.sign(x[j])*(1-y[j]*.5))
    post = np.flatnonzero(g.post)
    fire = np.where(z>0, np.where(x<0,0,3), np.where(x<0,1,2))
    bottom = np.flatnonzero(cube.rails & (y<0))
    # Four short pistons in a row, with black gaps dead centre between them.
    bore = np.where(abs(x[bottom])<.82,x[bottom],z[bottom])
    q = np.clip((bore+.8)*2.5,0.,3.999).astype(int)
    rod = (bore+.8)*2.5-q
    roof = np.flatnonzero(cube.rails & (y>0))
    a = np.minimum(abs(x[roof]),abs(z[roof]))
    corners = np.flatnonzero(g.corner)
    return dict(score=Score(), hero=Hero("lead",315,945),
                lever=(j,arc), posts=(post,g.up[post],fire[post],z[post]>0,g.grain[post]),
                bores=(bottom, np.array([0,3,1,2])[q],rod,z[bottom]>.81),
                roof=(roof,a,z[roof]>.81,x[roof]>0),
                plugs=(corners,fire[corners],cube.diagonals[corners],y[corners]>0,z[corners]>0),
                t=0., count=0, kick=8., clap=8., fumes=[], start=0, shove=0., hand=1)


def stripe(d,w):
    return np.clip(1+(w-abs(d))*65,0,1)


def light(rgb,i,colour,alpha):
    for k in range(3):
        rgb[i,k] += colour[k]*alpha


def render(f,rgb):
    v,c = f.state,f.colour
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    if f.discontinuity:
        v.update(t=0.,count=0,kick=8.,clap=8.,fumes=[],start=0,shove=0.)
    if s.drop:
        v.update(t=0., start=e.beats, count=0, kick=0.)
    v["t"] += dt
    p, t = f.audio.beat, v["t"]
    n = e.beats-v["start"]
    block = n//8
    flip = (block//2+s.drops)%2
    bank = (s.scene+s.drops)%3
    rush = max(0.,min(1.,(13-s.since)/5))
    drive = max(s.drive,rush)
    run = s.drops and (s.storm>.59 or drive>.7 and s.togo>15)
    if e.kick:
        v["count"] += 1
        v["kick"] = 0.
    else:
        v["kick"] += dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    if h.note:
        v["hand"] *= -1
        v["shove"] = 1.
        v["fumes"] = [(0.,v["hand"],h.pitch)] + v["fumes"][:2]
    v["shove"] *= np.exp(-dt/.6)
    v["fumes"] = [(a+dt,side,pitch) for a,side,pitch in v["fumes"] if a<1.75]
    # The engine loads up in the middle four beats of each eight.
    load = (n%8 in (3,4,5,6))
    bass = min(1.,1.42*e.rumble)
    speed = 2 if bank==2 or (block%2 and load) else 1
    fire = (speed*v["count"]+int(speed*p))%4
    if flip:
        fire = 3-fire
    i,order,u,front = v["bores"]
    angle = (order-fire)*np.pi/2 - (speed*p%1)*np.pi/2
    shift = .5+.246*np.cos(angle)+.054*bass*np.sin(t*25)
    # Only the firing pair casts a reflection down the sides.
    active = front | ((order-fire)%2==0)
    wood = stripe(u-shift,.114+.07*bass+.039*rush)*active
    piston = (.42+.38*front+.18*(order==fire))
    light(rgb,i,c["bore"], wood*piston*(.38+.84*drive))
    edge = stripe(u-shift+.125,.04+.025*rush)*active
    light(rgb,i,c["spark"],edge*drive*(.40+.47*front+.32*e.thump))
    # The kick forces the rods apart. They retreat under compression.
    i,y,order,front,grain = v["posts"]
    k = min(1., v["kick"]*1.65)
    d = np.where((order-fire)%2==0,y,1-y)
    extension = .155+.38*(1-k)**2+.094*bass
    rod = (d<extension)*(d>.115)
    light(rgb,i,c["bore"],rod*drive*(.57+.42*front))
    light(rgb,i,c["spark"],stripe(d-extension,.036+.028*rush)*drive*(.45+.46*front))
    # Valve springs close on the snare, and the hats tick the lacing.
    i,u,front,right = v["roof"]
    gap = u-.78+1.56*v["clap"]
    clap = stripe(gap,.125)*(.27+.65*front)*(1-.59*int(bool(run)))
    light(rgb,i,c["nickel"],clap*drive)
    i,order,cross,top,front = v["plugs"]
    hat = max(0.,1-abs(p-.55)*4.7)*min(1.,3.1*e.air)
    light(rgb,i,c["gas"],top*(cross==(n%2))*(.42+.58*front)*hat)
    plug = (order==fire) | ((order-fire)%2==0 if s.drops>=2 else False)
    light(rgb,i,c["spark"],(~top)*plug*(front | cross)*drive*(.48+.52*e.thump))
    # A half-turn against a spring, with an abrupt kickback.
    j,arc = v["lever"]
    if not run or s.since < 1.5:
        length = 2 if drive>.45 else 4
        pull = (t/length)%1
        stroke = min(1.,pull/.8,(1-pull)/.2)
        reach = .85+.21*(int(t/length)%6)+.41*v["shove"]+.39*e.lift
        centre = (-1.1+reach*stroke)*(1 if flip else -1)
        if s.since<2:
            centre = -1.28+2*s.since
        lever = stripe(arc-centre,.285)
        grip = stripe(arc-centre-.45,.086)
        # A strip of unlit metal separates the handle from the rods.
        rgb[j] *= (1-.9*stripe(arc-centre,.61))[:,None]
        light(rgb,j,c["nickel"],lever*.69+grip)
        light(rgb,j,c["bore"],stripe(arc-centre+.43,.056))
    rgb *= s.light*(1-.2*h.shine)
    # The riff leaves a broken blue wake in the black space between rods.
    i,y,order,front,grain = v["posts"]
    for age,side,pitch in v["fumes"]:
        bank_side = (order>=2)==(side>0)
        spread = .088+.137*age
        r = y-.22-(.41+.33*pitch)*age
        envelope = stripe(r,spread)*max(0.,1-age/1.8)
        smoke = (.34+.66*(grain>.48*age))*envelope*(.19+.81*front)
        light(rgb,i,c["oil"],smoke*bank_side*s.hero_light)
    if run:
        # The long growl opens all the exhaust ports. Its leading edge is blue-white.
        i,u,front,right = v["roof"]
        open_valve = (.095+.22*load+.19*h.shine+.12*rush)
        throat = u if block%2 else .8-u
        vents = front | (right==(v["hand"]>0))
        flame = vents*(throat<open_valve)*(.43+.57*front)*(.45+.55*(right==(v["hand"]>0)))
        light(rgb,i,c["oil"],flame*(.87+.45*h.level)*s.hero_light)
        light(rgb,i,c["gas"],stripe(throat-open_valve,.062)*(.44+.56*front)*vents*s.hero_light)
    rgb *= min(1.,f.energy*3.8)*(.34+.66*np.clip(s.togo/9,0,1))*(1+.26*rush)
