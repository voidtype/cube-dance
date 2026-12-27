"""The Shadow Child edit of the caisson. Each syllable lets a hollow
pearl out of the seam in the chamber. The river crushes the last lamp
down to a slit. At the blowout the floor breaks in two and hinges up
in a pair of green geysers. The halves pump out of phase, lock together
and start driving water down from the top instead.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Deep Inside - Shadow Child Remix Edit", "artist": "Hardrive", "bpm": 125.01, "seconds": 145}
SWATCHES = {"lamp": "#ff8b05", "brass": "#ffd13c", "river": "#009b57",
            "jet": "#2aff90", "air": "#eefff3"}
KNOBS = {"pressure": Knob(1.,.48,1.48), "pearl": Knob(1.,.6,1.75)}
PADS = {"vent": Pad("fire","air"), "hinge": Pad("hold","lamp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Split the iron shell at the two hinges. Leave its corners attached
    # to the rams so that the lamps travel all the way into the joints.
    leg = cube.posts | cube.corners
    i = np.flatnonzero(leg)
    j = np.flatnonzero(cube.rails & (y<0))
    l = np.flatnonzero(cube.rails & (y>0))
    u = np.where(abs(x)<abs(z),x,z)
    m = np.flatnonzero(z>.70)
    return dict(h=Hero("voice",326,1175), score=Score(), legs=i, y=(1+y[i])*.5,
                side=np.sign(x[i]), near=z[i]>0, rods=~cube.diagonals[i],
                floor=j, u=u[j], front=z[j]>.69, back=z[j]<-.69,
                top=l, roof=u[l], mouth=z[l]>.69, m=m, hand=np.sign(x[m]),
                tube=np.where(abs(y[m])>abs(x[m]),np.where(y[m]>0,1.5-.5*abs(x[m]),
                              .5*abs(x[m])-.5),.5+.5*y[m]), t=0., sink=9., chop=9.,
                tilt=0., cut=1, air=[], jet=99., note=0, start=0, roofline=.17)


def coat(rgb, i, col, w):
    k = np.flatnonzero(w>.01)
    rgb[i[k]] += w[k,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("voice",326,1175), air=[], sink=9., chop=9., jet=99., tilt=0., start=0)
    h = v["h"]
    s = v["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    v["t"] += dt
    v["jet"] += dt
    v["sink"] = 0. if s.drop or e.kick else v["sink"]+dt
    v["chop"] += dt
    if e.snap:
        v.update(chop=0., cut=-v["cut"])
    if s.drop:
        v.update(jet=0.,start=e.beats,air=[])
    t, k, chop, age = v["t"],v["sink"],v["chop"],v["jet"]
    n = e.beats-v["start"]
    swap, act = 1-2*(n//8%2), (n//32)%4
    release = max(0.,min(1.,(11-age)/3))
    go = max(s.drive,release)
    pressure = f.knob["pressure"]
    squeeze = max(0.,min(1.,(12-s.togo)/11))
    power = (.44+.43*go+.13*release)*(1-.79*squeeze)
    # Swing two halves of the floor on an off-centre pivot. In the
    # breakdown, pressure pushes the ceiling nearly down to the planks.
    wet = s.storm if s.drops else 0.
    high = .18+.14*go+.18*wet-.035*((n//8)%3)
    v["roofline"] += ((high*(1-.72*squeeze))-v["roofline"])*(1-np.exp(-dt/.6))
    drive = np.exp(-k/.28)
    bend = (.13+.21*wet)*np.sin(t*np.pi*(.5 if act==0 else .25))*go
    if act==1:
        bend *= .15
    if f.pad["hinge"].held:
        bend = .31*swap
    v["tilt"] += (bend-v["tilt"])*(1-np.exp(-dt/.20))
    i,y,side = v["legs"],v["y"],v["side"]
    near, rods = v["near"], v["rods"]
    roof = v["roofline"]+v["tilt"]*side-.15*drive*go+.09*e.rumble*pressure
    if age<2:
        roof = roof+.65*np.maximum(0.,1.-abs(age-.31+side*.24))**2
    roof = np.clip(roof,.052,.95)
    gap = roof-y
    bright = power*np.where(near,1.,.37)
    # The lit edge of a moving iron plate, then black slots through
    # which you can see its ribs. Every kick drives it into the silt.
    ribs = (np.sin(y*36+side*1.5)>-.15)&rods
    chamber = (gap>0)&(ribs | (gap<.09))&near
    coat(rgb,i,c["lamp"],chamber*bright*(.65+.35*drive))
    coat(rgb,i,c["brass"],(abs(gap)<.039)*bright*near*(.7+.45*drive))
    # The heavy river sinks in scallops. The bass makes each wave
    # thicker. Clap jets punch holes through it on alternate sides.
    flow = y*2.9+t*.28+side*.085*swap
    if act==2:
        flow += .38*np.sin(1.57*t)*side
    water = (np.sin(flow*6.283)>.82-.32*e.rumble)&(gap<-.075)
    coat(rgb,i,c["river"],water*bright*(.58+.4*e.rumble)*near)
    blast = np.clip(1-abs(gap+chop*1.23)/.22,0,1)
    coat(rgb,i,c["jet"],blast*(side==v["cut"])*go*(near| (release>.4))*max(0.,1-chop))
    # A split seam in the floor. Clap pries alternating plates out,
    # bass slides the two cut edges apart, kick rings the brass feet.
    j,u = v["floor"],v["u"]
    r = abs(u)
    seam = r-.29*e.rumble*pressure
    plate = np.floor((u+1)*5.5)
    bite = (plate%3==(n//16+v["cut"])%3)&(chop<.43)
    light = power*np.where(v["front"],1.,.54)*(~v["back"])
    lamp = (seam>0)&~bite&v["front"]&((np.cos(u*26)>.04)|(release>.3))
    coat(rgb,j,c["lamp"],lamp*light*(.66+.42*e.rumble))
    coat(rgb,j,c["brass"],(abs(seam)<.076)*light)
    coat(rgb,j,c["brass"],(abs(r-1.43*k)<.22)*(~v["back"])*go*max(0.,1.05-k)*power)
    # The top vent shows a paired row of green pressure valves.
    l,w = v["top"],v["roof"]
    holes = np.cos(w*23+swap*1.2)>.16
    hat = max(0.,1-5*abs(f.audio.beat-.5))*min(1.,e.air*3)
    coat(rgb,l,c["river"],holes*v["mouth"]*power*(.33+.58*hat))
    coat(rgb,l,c["jet"],(abs(abs(w)-(.85-1.4*chop))<.19)*power*go*v["mouth"])
    if age<11:
        # One fault opens left to right, the second one answers it.
        p = (age*.5+.21*side*swap)%1
        fountain = (y<4*p*(1-p)) & (y>roof-.04) & rods
        coat(rgb,i,c["jet"],fountain*release*near*.89)
        coat(rgb,l,c["jet"],(np.sin(w*7+age*3)>.27)*release*.82*v["mouth"])
    # Vent into the side beams on the blowout only.
    if release:
        coat(rgb,l,c["river"],(abs(w-.65*np.sin(2.5*age))<.28)*release)
    rgb *= s.light*(1-.22*h.shine)
    # A syllable is a discrete air pocket with two luminous menisci.
    # Distant words travel on alternate posts. A held word opens both.
    if h.note or f.pad["vent"].pressed or s.drop:
        v["note"] += 1
        pair = f.pad["vent"].pressed or s.drop or n//16%2 or go<.45
        v["air"] = v["air"][-4:]+[[0.,.74+.27*h.pitch,0 if pair else 1-2*(v["note"]%2)]]
    m = v["m"]
    # Cut a dark centre into each bubble while it climbs.
    for bubble in v["air"]:
        bubble[0] += dt*bubble[1]
        a,_,which = bubble
        position = a-.13
        if act==3 and s.drops and not which:
            position = 1.35-a
        wide = (.064+.048*a)*f.knob["pearl"]
        dist = abs(v["tube"]-position)
        mask = (dist<wide)&((v["hand"]==which) if which else True)
        rgb[m[mask]] *= .16
        pearl = np.where(dist>.52*wide,1.,.025)*mask
        coat(rgb,m,c["air"],pearl*min(1.,(1.83-a)*4)*s.hero_light)
    v["air"] = [one for one in v["air"] if one[0]<1.83]
    rgb *= min(.95,.23+3*f.energy)
