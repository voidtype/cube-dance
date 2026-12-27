"""An arcade chase on a faulty circuit board. A fork of acid green current
leaps ahead on the low bleeps, shorting out white contacts. Four red breaker
switches are closing in. Bass stretches the prongs, the kick clamps a pair
of switches and a snare blows one backwards down its cable. At the drop the
fork hits the big contact. Everything trips violet and the fork pursues the
switches. Next time it splits, folds back, then attacks from all four sides.
"""
import numpy as np
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Pacman - Ram Trilogy Remix", "artist": "Ed Rush, Ed Rush, Optical",
        "bpm": 174.71, "seconds": 439}
SWATCHES = {"arc":"#a2ff06","stud":"#edffe2","fuse":"#ff1646",
            "trip":"#6726ff","case":"#2142ae"}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Top left is the origin. One unit between successive breakers.
    horiz = abs(x)<abs(y)
    u = np.where(horiz,np.where(y>0,.5+.5*x,2.5-.5*x),
                 np.where(x>0,1.5-.5*y,3.5+.5*y))
    branch = np.rint(u).astype(int)%4
    track = []
    for side in (1,-1):
        i = np.flatnonzero(z*side>.76)
        track.append((i,u[i],branch[i],np.maximum(abs(x[i]),abs(y[i]))>.9,
                      cube.corners[i],cube.diagonals[i]))
    j = np.flatnonzero(abs(z)<=.76)
    return dict(score=Score(),hero=Hero("lead",285,590),track=track,
                cord=(j,.5-.64*z[j],branch[j]),start=0,age=9.,crack=9.,kick=9.,
                step=0,block=0,sign=1,pos=.25,push=0.,pitch=.5,act=0,
                low=0.,clock=0.,relay=0,button=0)


def put(rgb,i,tone,v):
    ix = np.flatnonzero(v>.008)
    if ix.size:
        rgb[i[ix]] += tone*v[ix,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",285,590),start=0,age=9.,crack=9.,kick=9.,
                  step=0,block=0,sign=1,pos=.25,push=0.,pitch=.5,act=0,
                  low=0.,clock=0.,relay=0,button=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["clock"] += b
    st["age"] += b
    st["kick"] += b
    st["crack"] += b
    if s.drop:
        st.update(act=s.drops,start=e.beats,pos=.5,step=0,push=0.,block=0,sign=1)
        if f.track and f.track.phrase:
            st["act"] = max(1,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                                   for i,p in enumerate(f.track.phrases)
                                   if p.time<=f.track.elapsed+.25*s.span))
    n = e.beats-st["start"]
    stage = (st["act"]-1+n//32)%4 if st["act"] else 0
    if st["block"]!=n//8:
        st["block"] = n//8
        st["sign"] *= -1
    way = st["sign"]
    if e.snap:
        st.update(crack=0.,relay=(st["relay"]+way)%4)
    if e.kick or s.drop:
        st.update(kick=0.,button=(st["button"]+1)%2)
    burst = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,burst)
    live = s.storm if st["act"] else 0.
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.17 and st["age"]>.26) or s.drop:
        st["age"] = 0.
        st["step"] += 1
        st["pitch"] = h.pitch
        st["push"] = min(.68,st["push"]+.19+.22*h.pitch)
    hop = st["push"]*(1-np.exp(-b/.115))
    st["push"] -= hop
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.14))
    low = st["low"]
    st["pos"] = (st["pos"]+way*(hop+b*(.045+go*(.14+.19*low))))%4
    # Line up on the large terminal at the top before a trip.
    if s.togo<6:
        st["pos"] += ((.5-st["pos"]+2)%4-2)*min(1.,b*5/max(.5,s.togo))
    at = st["pos"]
    note = np.exp(-st["age"]/.42)
    k,v = st["kick"],st["crack"]
    flash = np.exp(-v/.52)
    thud = np.exp(-k/.57)
    fuse = c["fuse"]*(1-live)+c["trip"]*live
    dim = min(1.,max(0.,s.togo/8))
    # Patch leads from front to rear. One travelling fault and a bass
    # return on the opposite line. On a trip all four discharge together.
    j,d,branch = st["cord"]
    active = (branch-st["relay"])%2==0
    delta = d-min(1.46,v*1.8)
    spark = np.clip((.34-abs(delta))*15,0,1)*(v<1.1)
    put(rgb,j,fuse,spark*active*(.44+.56*go))
    current = abs(d-.88+.69*low)<.095+.13*low
    put(rgb,j,c["case"],current*(~active)*go*.82)
    if burst:
        run = (d+s.since*.61+.25*branch)%1.
        put(rgb,j,c["trip"],(run<.42)*burst*.92)
        put(rgb,j,c["stud"],(run<.06)*burst*.54)
    # Four switches. Red blades reach along the rail in pairs. A snap
    # kicks one all the way back to the other end of its cable.
    for back,(i,u,branch,outer,box,diag) in enumerate(st["track"]):
        pair = branch%2==st["button"]
        struck = branch==st["relay"]
        distance = abs(u-np.rint(u))
        if back:
            blown = np.clip(1-abs(v-.56)*2.2,0,1)
            put(rgb,i,fuse,(distance<.24)*struck*blown*go*.76)
            put(rgb,i,c["case"],(distance<.18)*pair*diag*go*.65)
            continue
        blade = .11+.12*low+.17*thud
        if live>.5:
            # The circuit opens. The broken switches skid away from
            # the corners, leaving their empty cross braces behind.
            reach = min(1.,s.since*2.)*(.13+.14*low)
            switch = abs(distance-reach)<.065+.062*thud+.058*burst
        else:
            switch = distance<blade
        weight = (.34+.55*go)*(.42+.58*pair)
        # In the breakdown only the two switches ahead are armed.
        armed = ((branch-at)*way)%4 < 2.
        if go<.38 and not burst:
            switch &= armed | (~box)
        put(rgb,i,fuse,switch*(outer|pair)*weight)
        put(rgb,i,fuse,diag*(armed | (go>=.38))*(.22+.47*thud*pair+.27*burst))
        put(rgb,i,c["stud"],box*struck*diag*flash*.62)
        put(rgb,i,c["case"],box*(~diag)*((~armed) if go<.38 else (~pair))*(.33+.22*go))
        # Charge studs ahead of the fork. Each light goes out behind it.
        ahead = ((u-at)*way)%4
        stud = (abs(u*6-np.rint(u*6))<.092)&(~box)
        put(rgb,i,c["stud"],stud*(ahead<1.78+.7*go)*(.48+.34*e.air))
        if go>.45:
            # Snare burns a transverse path through the tripped switch.
            bar = struck & (distance<.31) & (~box) & (~outer)
            put(rgb,i,c["stud"],bar*flash*.79)
    rgb *= s.light*(.21+.79*dim)*(1-.2*note)
    i,u,branch,outer,box,diag = st["track"][0]
    # A two-prong plug. A solid heel and parallel tines separated by
    # the black inner chord. The white contacts advance on each bleep.
    if stage==1:
        gap = np.minimum((at-u)*way%4,(at+u-1)*way%4)
    elif stage==2:
        gap = ((at-u)*way)%2
    elif stage==3:
        gap = ((at-u)*way)%1
    else:
        gap = ((at-u)*way)%4
    length = (.38+.29*low+.16*note+.32*burst)*(1.,.8,.77,.54)[stage]
    prongs = outer if not n//16%2 else ~outer
    cut = (gap<length)&(prongs|(gap>length*(.47+.21*h.level)))
    slot = (gap<length+.068)
    rgb[i[slot]] *= .09
    put(rgb,i,c["arc"],cut*(.56+.21*h.level+.13*note+.08*burst)*s.hero_light)
    put(rgb,i,c["stud"],(gap<.067+.052*note)*prongs*(.61+.34*note)*s.hero_light)
    if s.togo<16:
        # Keep the terminal in front of the incoming plug until contact.
        pad = abs(u-.5)<.071+.095*(1-dim)
        put(rgb,i,c["stud"],pad*.91*s.hero_light)
    rgb *= min(1.,.09+3.8*f.energy)
