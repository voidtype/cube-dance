"""Tuning VIP. Two nickel tines bow in and out over a blue U. A second,
slightly flat amber vibration comes and goes against them. Every clear tone
pins a bright node to the fork. At true pitch the two lines fuse and freeze.
When the break comes in, hammers strike from above and the fundamental
climbs from the heel. The next tuning inverts the fork, then splits it
into two opposing sets of harmonics."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Tuning VIP", "artist": "Dkay, Lee", "bpm": 174.0, "seconds": 334}
SWATCHES = {"nickel":"#74bbff", "steel":"#1343cf", "pure":"#e2f8ff",
            "flat":"#ff8706", "copper":"#b73702"}


def setup(cube):
    a=Place(cube)
    x,y,z=a.x,a.y,a.z
    post=cube.posts | cube.corners
    front=np.flatnonzero(post & (z>0))
    back=np.flatnonzero(post & (z<0))
    # The parallel strings on a truss are the inner and outer excursions
    # of the same tine. In the corner, carry the vibration across the X.
    lane=np.where(cube.diagonals,0.,np.sign(np.abs(x)-.89)).astype(np.float32)
    rails=[]
    for sign in (-1,1):
        i=np.flatnonzero(cube.rails & (y*sign>0))
        rails.append((i,np.abs(x[i]),z[i]>.78, np.abs(x[i])>.78))
    return dict(a=a,hero=Hero("lead",285,940),score=Score(),front=front,back=back,
                rails=rails,lane=lane,phase=0.,error=0.,age=9.,node=.51,
                swing=1,hit=9.,hammer=9.,low=0.,home=0,ring=0.,turn=0.,notes=[])


def add(rgb,i,ink,gain):
    j=np.flatnonzero(gain>.008)
    rgb[i[j]]+=gain[j,None]*ink


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,940),phase=0.,error=0.,age=9.,hit=9.,
                 hammer=9.,home=0,ring=0.,low=0.,notes=[])
    a,h=v["a"],v["hero"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    if s.drop:
        v.update(home=e.beats,error=0.,phase=0.,notes=[])
    n=e.beats-v["home"]
    cross=n//8%2
    octave=n//16%2
    mode=(s.scene+s.drops)%3
    lock=min(1.,max(0.,(10-s.since)/2))
    still=min(1.,max(0.,(2.1-s.since)/.38))
    inverted=s.drops==2 and (s.calm<6 or lock)
    power=max(s.drive,lock)
    go=power*(1-still)*(1. if s.drops else .58)
    alive=min(1.,.24+3*f.energy)
    level=max(.15,min(1.,s.togo/8))
    v["age"]+=dt
    if h.note or (h.on and abs(v["node"]-(.18+.64*h.pitch))>.21 and v["age"]>.33):
        v["age"]=0.
        v["node"]=.18+.64*h.pitch
        v["notes"]=v["notes"][-2:]+[[0.,v["node"]]]
    if e.snap:
        v["swing"]*=-1
    v["hit"]=0. if e.kick else v["hit"]+dt
    v["hammer"]=0. if e.snap else v["hammer"]+dt
    v["ring"]=max(h.level,e.crack*go,v["ring"]*np.exp(-dt/1.5))
    v["low"]+=(min(1.,max(e.rumble,f.audio.bass)*1.23)-v["low"])*(1-np.exp(-dt/.105))
    k,w,low=v["hit"],v["hammer"],v["low"]
    # A fast local displacement, with a much slower difference frequency.
    # The difference shrinks as the next tuning approaches.
    v["phase"]+=dt*(3.1+2.4*go+1.6*h.pitch)*(1-still)
    v["error"]+=dt*(.22+.47*low)*min(1.,max(0.,s.togo/32))*(1-lock)
    v["turn"]+=dt*(.32+.84*go)
    phi,err=v["phase"],v["error"]
    ring=v["ring"]
    i=v["front"]
    y=a.up[i] if not inverted else 1-a.up[i]
    side=np.sign(a.x[i])
    lane=v["lane"][i]
    bend=np.sin(phi+side*cross*1.57+2*y)
    # Non-overlapping moving lobes of a standing wave. A black node travels
    # farther down the shaft when the sub opens up.
    order=(1.5,2.5,3.5)[mode]+octave
    harmonic=np.sin(np.pi*(y*order+.32*low*side+.15*np.sin(v["turn"])))
    width=.27+.15*ring+.18*go
    vibrating=(np.abs(lane-bend*y)<width+.26) | ((np.abs(harmonic)>.68)&(lane*bend>=0))
    tine=vibrating & (np.abs(harmonic)>.46) & (y<.78+.22*ring)
    if still:
        tine=tine | (y<still)
    add(rgb,i,c["nickel"],tine*(.26+.14*ring+.16*power+.42*lock))
    add(rgb,i,c["pure"],still*(.75+.1*y))
    add(rgb,i,c["steel"],(lane<0)*(y<.26+.29*low)*(.39+.31*power)*(1-still))
    # Amber ghost of the fork slips through the nickel and dies on unison.
    flat=np.sin(phi-err+2*y+side*cross*1.57)
    beat=.5-.5*np.cos(err)
    ghost=(np.abs(lane-flat*y)<.53)&(~tine)&(y>.55)
    add(rgb,i,c["flat"],ghost*(.22+.61*beat)*(1-lock))
    j=v["back"]
    by=a.up[j] if not inverted else 1-a.up[j]
    pair=np.sin(np.pi*order*by+.5*err+.46*low)
    echo=(np.abs(pair)>.90)&(a.x[j]*(1 if cross else -1)>0)&(v["lane"][j]>=0)
    add(rgb,j,c["flat"],echo*(.21+.33*beat+.15*go)*(1-lock))
    if lock:
        add(rgb,j,c["nickel"],(by<.6+.25*still)*lock*.57)
    # A kick runs up the steel. The snare strikes one tip, sending a
    # reflected amber compression back down the opposite tine.
    distance=np.abs(y-1.51*k)
    hammer=np.abs(1-y-1.75*w)
    add(rgb,i,c["nickel"],(distance<.136)*go*.74)
    add(rgb,i,c["pure"],(distance<.057)*go)
    add(rgb,i,c["flat"],(hammer<.14)*(side*v["swing"]>0)*go*1.06)
    add(rgb,i,c["copper"],(hammer<.09)*(side*v["swing"]<0)*go*.92)
    # The heel is the base of the U. Two blue rails compress a black
    # cut in the middle on bass, and kick energy travels out to its ends.
    for top,(idx,x,near,deep) in enumerate(v["rails"]):
        z=a.z[idx]
        if top==int(inverted):
            cut=(.67-.52*low)*(1-lock)
            heel=near & (x>=cut)
            add(rgb,idx,c["steel"],heel*(.64+.34*power))
            add(rgb,idx,c["nickel"],heel*(.21+.44*low+.44*lock))
            add(rgb,idx,c["pure"],(np.abs(x-2.8*k)<.28)*near*go)
            grip=deep & (z>.73-.79*low)&(a.lane[idx]<.57)
            add(rgb,idx,c["steel"],grip*(.18+.43*power))
            add(rgb,idx,c["pure"],deep*(np.abs(z-.71+2.12*k)<.18)*go*.74)
        else:
            # Free ends curve around the lintel and leave a clean centre gap.
            tips=near & (x>.78-(.24+.26*ring)*(.5+.5*np.cos(phi))*(1-still))
            add(rgb,idx,c["nickel"],tips*(.48+.38*ring)*(1-still))
            swing=np.abs(a.x[idx]*v["swing"]+1-3.6*w)
            add(rgb,idx,c["flat"],(swing<.38)*near*go)
            teeth=np.sin(z*15+err)>0
            add(rgb,idx,c["flat"],teeth*deep*(z>.0)*min(1.,3*e.air)*go*.68)
    rgb*=level*s.light*(.61+.18*go+.41*lock)
    # Each note clamps a narrow, brilliant collar at the pitch heard.
    # Higher harmonics leave wider pairs of fainter rings as they decay.
    for note in v["notes"]:
        note[0]+=dt
        age,pos=note
        r=np.abs(y-pos)
        if s.drops>=3 or octave:
            r=np.minimum(r,np.abs(y-1+pos))
        if note is v["notes"][-1]:
            bright=max(.84*h.level,np.exp(-age/.44))
            collar=r<.038+.061*bright
            rgb[i[collar]]*=.23+.77*still
            add(rgb,i,c["pure"],collar*(.29+.83*bright)*(1-still)*s.hero_light*level)
        add(rgb,i,c["nickel"],(np.abs(r-.52*age)<.026)*.68*np.exp(-age/.54)*level*(1-still)*s.hero_light)
    v["notes"]=[q for q in v["notes"] if q[0]<1.85 or (q is v["notes"][-1] and h.on)]
    rgb*=alive
    # Reserve white for unison. Soft shoulders on the reflected waves
    # keep crossings from striking as a second flash on the same drum.
    ceiling=.70+.30*still
    np.minimum(rgb,ceiling,out=rgb)
