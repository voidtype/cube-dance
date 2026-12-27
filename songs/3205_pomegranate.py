"""A pomegranate slowly bleeding out. Two voices cut short pale seams
in the skin. A snare parts the seams. Kicks shake ruby seeds out in
clumps and the sub squeezes juice over the sill. Two halves tear apart
on the drop. The second cut goes across the first and the seeds fly up."""
import numpy as np
from cube_dance.songkit import Hero,Score
from cube_dance.program import Knob,Pad

API = 1
SONG = {"title":"Bleeding Out", "artist":"Visionobi/Zero T/Aaliyah Esprit", "bpm":174.0, "seconds":257}
SWATCHES = {"skin":"#a50621","ruby":"#ff0617","juice":"#9000d1","pith":"#ffb0a5"}
KNOBS = {"pressure":Knob(1.,.35,1.6),"seeds":Knob(1.,.55,1.6)}
PADS = {"split":Pad("fire","pith"),"upstream":Pad("toggle","juice")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    i=np.flatnonzero(z>.45)
    # Each seed falls on one cane of the truss. Unequal spacing leaves
    # wedges of black between pockets of flesh.
    j=np.flatnonzero(cube.posts)
    lane=np.zeros(cube.n,np.float32)
    for part in cube.runs:
        lane[part]=cube.rng.random()
    bottom=np.flatnonzero(cube.rails & (y<0))
    top=np.flatnonzero(cube.rails & (y>0))
    return dict(score=Score(),hero=Hero("voice",270,690),x=x,y=y,z=z,front=i,post=j,
                lane=lane,grain=cube.rng.random(cube.n).astype(np.float32),floor=bottom,roof=top,
                depth=(1-z[i])**2,flat=np.where(abs(x)>abs(z),z,x),
                kick=9.,snap=9.,note=9.,spin=0.,cut=0.,pitch=.4,breath=0.,
                age=99.,act=0,start=0,low=0.,stream=0.,hand=1,palm=1,waves=[],force=0.)


def lay(rgb,i,c,p):
    j=np.flatnonzero(p>.012)
    rgb[i[j]]+=c*p[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",270,690),kick=9.,snap=9.,note=9.,spin=0.,
                 cut=0.,pitch=.4,breath=0.,age=99.,act=0,start=0,low=0.,
                 stream=0.,hand=1,palm=1,waves=[],force=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop or f.pad["split"].pressed:
        v.update(age=0.,start=e.beats,act=v["act"]+1,spin=0.,force=1.)
    age=v["age"]
    v["age"]+=b
    n=e.beats-v["start"]
    act=(n//32+v["act"])%4
    cross=v["act"]>0 and v["act"]%2==0
    pour=max(0.,min(1.,(12-age)/4))
    go=max(s.drive,pour)
    v["force"]+=(go-v["force"])*(1-np.exp(-b/.78))
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.16))
    low=v["low"]
    force=v["force"]
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.4):
        v["pitch"],v["note"]=h.pitch,0.
        v["hand"]*=-1
        v["cut"]+=.21*v["hand"]+(.13 if n//8%2 else -.13)
    if e.kick or s.drop:
        v["kick"]=0.
        v["palm"]*=-1
        v["waves"]=v["waves"][-2:]+[[0.,v["palm"],.7+.3*low]]
    else:
        v["kick"]+=b
    v["snap"]=0. if e.snap or s.drop else v["snap"]+b
    clap=max(0.,1-v["snap"]/1.08)
    kick=max(0.,1-v["kick"]/1.12)
    voice=max(h.level,np.exp(-v["note"]/.48))
    v["breath"]+=(voice-v["breath"])*(1-np.exp(-b/.24))
    way=-1 if n//16%2 else 1
    v["spin"]+=b*way*(.035+.075*force+.13*low*force)
    v["stream"]+=b*(.15+.25*force+.34*low)
    # Juice spreads from both ends on sub notes. An irregular clear
    # channel runs between the first stain and the second.
    i=v["floor"]
    u,z=v["flat"][i],v["z"][i]
    width=min(1.1,(.18+.38*low+.14*kick)*f.knob["pressure"])
    edge=1-abs(u+.14*np.sin(2*v["spin"])+.12*v["lane"][i])
    drip=width-edge+.085*np.sin(14*u+4*v["stream"]+3*v["lane"][i])
    wet=(drip>0)&((drip<.20)|(drip>.39))&(z>-.77)
    pool=(.24+.56*force+.19*pour)*np.where(z>.4,1.,.52)
    lay(rgb,i,c["juice"],wet*pool)
    lay(rgb,i,c["ruby"],(abs(drip)<.06)*(z>-.77)*pool)
    for wave in v["waves"]:
        wave[0]+=b
        t,side,weight=wave
        ripple=abs(edge-1.45*(t-.79)+.19*side*u)
        if .6<t<1.95:
            lay(rgb,i,c["pith"],(ripple<.08)*(z>-.77)*weight*force*max(0.,1.76-t)*.65)
    v["waves"]=[w for w in v["waves"] if w[0]<1.95]
    # A deep cleft cracks the crown on each snare. The edges curl
    # away from each other until they run round onto the depth rails.
    i=v["roof"]
    u,z=v["flat"][i],v["z"][i]
    d=abs(u+.13*way)-.92*(1-clap)**2
    lay(rgb,i,c["ruby"],(abs(d)<.27)*clap*(.45+.55*go)*(z>-.55))
    lay(rgb,i,c["pith"],(abs(d)<.095)*clap*(z>0)*.8)
    lay(rgb,i,c["juice"],(abs(d-.29)<.12)*(z>-.55)*clap*go)
    # Slice a tilted fruit with a plane, then slide its two halves
    # away from the cut. A second cut rolls the split onto its side.
    i=v["front"]
    x,y=v["x"][i],v["y"][i]
    angle=v["spin"]+v["cut"]+1.571*cross
    if act==3:
        angle=.68*np.sin(angle)+1.571*cross
    a,beta=np.cos(angle),np.sin(angle)
    p=x*a+y*beta
    q=y*a-x*beta
    split=(.085+.21*clap*go+.14*force+.37*pour*min(1.,age/1.5))
    split*=f.knob["pressure"]
    radius=.88+.12*low+.06*voice+.12*pour
    half=abs(p)-split
    r=np.sqrt(half**2+(q*(1.13-.19*kick*go))**2+v["depth"]*.88)
    rind=(half>-.03)&(r<radius+.069)&(r>radius-.115)
    segments=np.sin(12*q+4*half+v["spin"]*3)
    flesh=(half>0)&(r<radius-.18)&(segments>.17)
    lay(rgb,i,c["skin"],rind*(.58+.38*force))
    lay(rgb,i,c["ruby"],flesh*(.45+.47*low))
    lay(rgb,i,c["juice"],(abs(r-radius)<.046)*(half>.015)*(.59+.38*pour))
    if pour:
        # The exposed face of the cut has a core of pale star-shaped pith.
        vein=(abs(half)<.125)&(abs(q)<1.03)
        lay(rgb,i,c["pith"],vein*pour*(.58+.32*clap))
        lay(rgb,i,c["ruby"],(abs(half)<.24)*(abs(q)<1.05)*pour*.76)
    # A staggered fall on each strip. The heavy verse keeps pouring
    # long after the marked chorus. Kicks release an entire chamber.
    j=v["post"]
    lane=v["lane"][j]
    reverse=(cross and (pour>0 or act==2))!=bool(f.pad["upstream"].active)
    height=v["y"][j]*(-1 if reverse else 1)
    if act==0 and not pour:
        height=height*np.sign(v["x"][j])
    front=v["z"][j]>0
    gap=height+.54*v["stream"]*(.72+lane*.41)+lane*3
    pip=abs(gap-.64*np.rint(gap/.64))
    mass=(.041+.052*low+.038*pour)*f.knob["seeds"]
    seed=(pip<mass)*(.14+.64*force+.22*pour)*np.where(front,1.,.09+.45*pour)
    lay(rgb,j,c["ruby"],seed)
    lay(rgb,j,c["pith"],seed*(pip<.034)*(v["grain"][j]>.45)*.83)
    for t,side,weight in v["waves"]:
        delta=height-1.04+1.57*t*t+.32*lane
        blob=(delta>-.18)&(delta<.34)&(abs(delta-.1)>.045)
        lead=(v["x"][j]*side>0)
        strength=blob*weight*go*np.where(front,1.,.48*lead)
        lay(rgb,j,c["juice"],strength*(.57+.41*lead))
        lay(rgb,j,c["pith"],strength*(delta<-.08)*.75)
    # Keep the space between the bowls black, even across the streams.
    # As the pressure drops off, a narrow slit remains in the skin.
    cleft=abs(p)<(.12+.21*force+.10*clap+.095*pour)
    rgb[i]*=(1-.97*cleft)[:,None]
    if not v["act"] and n<32:
        rgb[i]*=np.where(p>0,1.,.18+.35*n/32)[:,None]
    rgb*=s.light*(.18+.82*np.clip(s.togo/8,0,1))*(1-.24*voice)
    # On impact the outer skin recoils in two pieces along the four
    # side rails. A pearl of juice breaks loose at each torn end.
    if age<3.:
        for rail in (v["roof"],v["floor"]):
            side=abs(v["x"][rail])>abs(v["z"][rail])
            trail=v["z"][rail]-.83+age*.78
            amp=max(0.,1-age/3)*s.hero_light
            lay(rgb,rail,c["ruby"],side*(abs(trail)<.58)*amp)
            lay(rgb,rail,c["pith"],side*(abs(trail+.13)<.105)*amp)
        rim=abs(abs(p)-(.32+.39*min(1.,age)))
        lay(rgb,i,c["ruby"],(rim<.23)*amp)
        lay(rgb,i,c["pith"],(rim<.064)*amp*.85)
    # The voice cuts through. Moving the seam from one lobe to the other
    # leaves a stark slit, with the last syllable shining on its lip.
    seam=abs(q-(v["pitch"]-.5)*1.22-.11*np.sin(6*p+v["spin"]))
    chosen=(p*v["hand"]>0)|(pour>.6)
    lip=chosen&(seam<.23+.24*v["breath"])
    rgb[i]*=(1-.86*lip)[:,None]
    light=s.hero_light*(.48+.52*voice)
    lay(rgb,i,c["ruby"],lip*(seam>.16)*light)
    lay(rgb,i,c["pith"],chosen*(seam<.067+.072*voice)*light*1.14)
    rgb*=min(1.,.19+3.6*f.energy)
