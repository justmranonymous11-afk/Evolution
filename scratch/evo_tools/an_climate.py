# own replica of sim-geo climate() (lib.rs:899-935) and insolation.rs, to see whether the heating is a start-up drift or the season
import math
B=12
DAY=16384; YEAR=32*DAY
def orbit(season,oy=0):
    ob=0.41+0.022*math.cos(2*math.pi*oy/41000); per=2*math.pi*oy/23000; ec=0.028+0.018*math.cos(2*math.pi*oy/100000)
    mean=2*math.pi*season-per; E=mean
    for _ in range(4): E-=(E-ec*math.sin(E)-mean)/(1-ec*math.cos(E))
    r=1-ec*math.cos(E); an=math.atan2(math.sqrt(1-ec*ec)*math.sin(E),math.cos(E)-ec)
    return math.asin(math.sin(ob)*math.sin(an+per)),1/(r*r)
def dm(o,s,S):
    d,i=o; a=s*math.sin(d); b=math.sqrt(max(0,1-s*s))*math.cos(d)
    h=math.pi if a>=b else 0. if a<=-b else math.acos(-a/b)
    return S*i*(h*a+b*math.sin(h))/math.pi
def alb(t,ice=0):
    s=1/(1+math.exp((t-272))); sc=min(1,max(0,ice/0.04)); return 0.27+0.2*min(1,s+0.15*sc*(1-s))
def run(days,co2=5.9e8,ch4=0.,season=True,start=None,B=12,oy=lambda d:0,sun=1361/(1+0.4*(1-3.5/4.57)),init=None):
    sl=[(b+.5)*2/B-1 for b in range(B)]
    T=init or [296-34*l*l for l in sl]
    g=0.46+0.070*math.log1p(co2/1e8)+0.035*math.log1p(ch4/8e6); em=1/(1+g); out=[]
    for d in range(days):
        if season is True: ins=[dm(orbit((d%32)/32,oy(d)),s,sun) for s in sl]
        else: ins=[sum(dm(orbit(k/32),s,sun) for k in range(32))/32 for s in sl]
        for _ in range(4):
            o=T[:]
            for b in range(B):
                t=o[b]; T[b]+=0.035*(ins[b]*(1-alb(t))-em*5.670374419e-8*t**4+2.8*(o[max(0,b-1)]+o[min(B-1,b+1)]-2*t))
        out.append(T[:])
    return sl,out
if __name__=='__main__':
    for nm,se in (('with season',True),('annual mean sun, no season',False)):
        sl,o=run(200,season=se)
        print(nm)
        for d in list(range(0,16))+[20,24,28,32,36,40,48,56,64,96,128,160,192]:
            T=o[d]; print('step at tick',d*DAY,'max %.1f'%max(T),'at sinlat %.2f'%sl[T.index(max(T))],'mean %.1f'%(sum(T)/len(T)),'S pole %.1f N pole %.1f'%(T[0],T[-1]), 'mean light-use %.3f'%(sum(math.exp(-((t-291)/23)**2) for t in T)/len(T)))
