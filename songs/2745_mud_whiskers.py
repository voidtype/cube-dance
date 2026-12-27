"""Feel Like. Four barbels feel their way through muddy water from a
bottom corner. Each clear note stretches one out and reveals a bottle,
a stone or a mossy stick at the tip. At the drop they go stiff, the big
olive catfish rolls into view and the snare throws a glittering copper
wake. Next time it shakes its head and dives down the other bank."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Feel Like (Extended Mix)", "artist": "curious mind ", "bpm": 175.0, "seconds": 181}
SWATCHES = {"silk":"#fff2c7", "olive":"#87d30d", "moss":"#488406", "glass":"#14aaff",
            "stone":"#ff9164", "mud":"#963b0d", "copper":"#ff6610"}
KNOBS = {"Whiskers": Knob(1,.56,1.48), "Silt": Knob(1,.15,1.55)}
PADS = {"Startle": Pad("fire","stone"), "Dive": Pad("hold","glass")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Distance round the front bank in edge lengths. The whiskers run
    # in two layers on the truss and go round the bends without jumping.
    wall = abs(x)>abs(y)
    u = np.where(wall,np.where(x>0,1.5+.5*y,3.5-.5*y),
                       np.where(y>0,2.5-.5*x,.5+.5*x))
    face = np.flatnonzero(z>.79)
    rest = np.flatnonzero(z<=.79)
    outer = np.maximum(abs(x),abs(y))>.935
    bed=np.flatnonzero((z<=.79) & (y<-.75))
    return dict(bed=bed, ripples=6*x[bed], bottom=5*z[bed], depth=(1-z[rest])*.5,
                bank_x=.13*x[rest], bank_y=.13*y[rest], glitter=9*z[rest]+3*y[rest],
                score=Score(), hero=Hero("lead",315,860), face=face, rest=rest,
                u=u[face], outer=outer[face], z=z, y=y, x=x, grain=cube.rng.random(cube.n).astype(np.float32),
                time=0., swim=0., kick=9., snap=9., low=0., leap=99., roll=0., note=9.,
                angle=0., taste=0, touch=np.zeros(4), turn=1, side=1, act=0, pos=.12,
                pitch=.5, found=[], start=0)


def paint(rgb,i,tone,value):
    j=np.flatnonzero(value>.009)
    index=i[j]
    scale=value[j].astype(np.float32,copy=False)
    for channel in range(3):
        rgb[index,channel]+=tone[channel]*scale


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,860), kick=9., snap=9., low=0., leap=99.,
                 note=9., found=[], start=0, pos=.12, turn=1, act=0)
        v["touch"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop or f.pad["Startle"].pressed:
        v.update(leap=0.,start=e.beats,act=v["act"]+1)
        v["turn"]=1 if v["act"]%2 else -1
        v["touch"][:]=1.
    v["time"]+=b
    v["leap"]+=b
    v["note"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["side"]*=-1
    age,k,a=v["leap"],v["kick"],v["snap"]
    n=e.beats-v["start"]
    t=v["time"]
    rush=min(1.,max(0.,(10-age)*.5))
    go=max(s.drive,rush)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.18))
    low=v["low"]
    # Head rests by the bed, swings across the front on a bass stroke,
    # then climbs each bank in turn. Steer clear of a full circular lap.
    v["swim"] += b*(.089+.23*go+.12*low)*f.knob["Whiskers"]**.5
    swim=v["swim"]
    if s.drop:
        v["angle"]=swim
    stroke=swim-v["angle"]
    bank=v["turn"]
    if v["act"]==2:
        target=.5+1.26*np.sin(stroke*.65+1.4)
    elif v["act"]>=3:
        target=.5+bank*(1.37*np.sin(stroke*.49)+.22*np.sin(2.4*stroke))
    else:
        target=.5+bank*(.57+.31*(n//16%2))*np.sin(swim*.69)
    if s.calm>3 or f.pad["Dive"].held:
        target=.12+.11*np.sin(swim*.85)
    elif not v["act"]:
        target=.18+.30*np.sin(swim*.88)
    if age<2:
        target=.5+bank*(age-.96)*.96
    v["pos"]+=(target-v["pos"])*(1-np.exp(-b/(.23 if rush else .65)))
    pos=v["pos"]+.05*np.sin(swim*3)*go
    i=v["face"]
    u=v["u"]
    off=u-np.float32(pos)
    off-=4*np.rint(off*.25)
    away=abs(off)
    layer=v["outer"]
    # The bass opens a dark mouth. Behind the lips three gill covers
    # lift separately. Each kick sends a gulp back under the chin.
    broad=.19+.18*go+.14*low+.25*rush
    rim=away/np.float32(broad)
    skin=(rim<1.) & (rim>.2+.12*low)
    gills=(rim>.47) & (np.sin(32*rim-5*low)>0.)
    flesh=skin*np.where(gills,.22,1.)*(.49+.52*go+.24*rush)
    paint(rgb,i,c["olive"],flesh)
    paint(rgb,i,c["moss"],(rim<1.24)*(rim>.94)*(.52+.48*low))
    paint(rgb,i,c["stone"],(abs(rim-.16-.1*low)<.068)*(.42+.4*low))
    gulp=abs(away-.12-1.15*k)<.125+.09*go
    paint(rgb,i,c["copper"],gulp*(rim>.62)*max(0.,1.-k)*(.33+.72*go))
    # The mud kicked up under the head fans out across the depth rails.
    j=v["rest"]
    y=v["y"][j]
    grain=v["grain"][j]
    depth=v["depth"]
    bed=v["bed"]
    eddy=.4*np.sin(v["ripples"]+2.4*swim)+.28*np.cos(v["bottom"]-1.1*swim)
    dust=grain>.55
    tail=abs((1-v["z"][bed])*.5-.13-.79*k)<.24
    mud=(v["grain"][bed]+eddy>.48)*(.31+.54*low)+tail*max(0.,1.-k)*.81
    paint(rgb,bed,c["mud"],mud*f.knob["Silt"]*(.36+.78*go))
    wake=abs(depth+v["side"]*v["bank_x"]+v["bank_y"]-1.08*a)<.22
    paint(rgb,j,c["copper"],wake*(.27+.73*dust)*go*max(0.,1.2-a)*f.knob["Silt"])
    if rush:
        glint=(grain>.56+.22*np.sin(v["glitter"]+4*t)) & (abs(y)>.77)
        paint(rgb,j,c["copper"],glint*rush*.86*f.knob["Silt"])
    # Four independently bending whiskers. A bright tip stays at the
    # contact while its discovery fades behind it like a short memory.
    v["touch"]*=np.exp(-b/.7)
    new=h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.28)
    if new:
        v.update(taste=(v["taste"]+(1 if h.pitch>.32 else -1))%4,note=0.,pitch=h.pitch)
        v["touch"][v["taste"]]=1.
    whisk=np.zeros_like(u)
    spark=np.zeros_like(u)
    for r in range(4):
        sign=1 if r%2 else -1
        outer=r<2
        curl=.23*np.sin(swim*(1.14+.17*r)+r*1.7)
        reach=(.56+.29*outer+curl+.34*v["touch"][r]+.22*go)*f.knob["Whiskers"]
        reach=reach*(1-rush)+rush*(1.58 if outer else 1.08)
        d=sign*off
        # Leave a clear lip and gill line even at maximum extension.
        reach=min(1.89,max(reach,broad+.19))
        root=broad*(.87 if outer else .56)
        stem=(d>root) & (d<reach-.085) & (layer==outer)
        whisk[stem]=(.25+.18*go+.28*v["touch"][r]+.10*rush)*(1-.43*d[stem]/reach)
        tip=abs(d-reach)
        spark=np.maximum(spark,(tip<.026+.036*v["touch"][r])*(.68+.39*v["touch"][r]))
        if new and r==v["taste"]:
            v["found"]=v["found"][-3:]+[[pos+sign*reach,0.,min(2,int(h.pitch*3))]]
    for item in v["found"]:
        item[1]+=b
        centre,old,kind=item
        dist=u-np.float32(centre)
        dist=abs(dist-4*np.rint(dist*.25))
        if kind==0:
            shape=(dist<.29) & (np.sin(dist*46)>-.32)
        elif kind==1:
            shape=(dist<.18) & ((dist>.08) | layer)
        else:
            shape=np.clip(1.6-6*dist,0,1)
        reveal=shape*np.exp(-old/1.05)
        whisk *= 1.-.94*reveal
        paint(rgb,i,c[("moss","glass","stone")[kind]],reveal*1.26)
    v["found"]=[item for item in v["found"] if item[1]<3]
    rgb*=s.light*min(1.,.15+.105*s.togo)*(1-.23*h.shine)
    whisk *= np.clip((rim-.6)*2.5,0,1)
    paint(rgb,i,c["silk"],np.maximum(whisk,spark)*s.hero_light*(.74+.26*min(1.,s.togo/8)))
    rgb*=min(1.,.16+3*f.energy)
