"""Independent Decimal replay of the ordinary TYPE7 quad force."""
import json,sys
from decimal import Decimal as D,getcontext
getcontext().prec=80
j=json.load(open(sys.argv[1]));i=j['input'];d=lambda x:D.from_float(x) if isinstance(x,float) else D(x)
x=[[d(v) for v in row] for row in i['master']];vm=[[d(v) for v in row] for row in i['master_velocity']];p=list(map(d,i['secondary']));vs=list(map(d,i['secondary_velocity']));gap=d(i['gap']);k=d(i['pair_stiffness']);m=d(i['secondary_mass'])
dot=lambda a,b:sum(x*y for x,y in zip(a,b));sub=lambda a,b:[x-y for x,y in zip(a,b)]
def cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
clamp=lambda a:max(D(0),min(D(1),a))
o=[sum(row[n] for row in x)/4 for n in range(3)];barys=[];deltas=[];dist=[];pen=[]
for n in range(4):
 a=x[n];b=x[(n+1)%4];u=sub(a,o);v=sub(b,o);op=sub(o,p);s=cross(u,v);ca=cross(op,sub(a,p));cb=cross(op,sub(b,p));inv=1/max(dot(s,s),D('1e-30'));lb=-dot(s,cb)*inv;lc=dot(s,ca)*inv;iv=1/max(dot(v,v),D('1e-30'));iu=1/max(dot(u,u),D('1e-30'));hlb=lb*abs(lb)*iv;hlc=lc*abs(lc)*iu;la=1-lb-lc;edge=sub(b,a);ie=1/max(dot(edge,edge),D('1e-20'));hla=la*abs(la)*ie
 if la<0 and hla<=hlb and hla<=hlc:lb=clamp(dot(sub(b,p),edge)*ie);lc=1-lb
 elif lb<0 and hlb<=hlc and hlb<=hla:lb=D(0);lc=clamp(-dot(op,v)*iv)
 elif lc<0 and hlc<=hla and hlc<=hlb:lc=D(0);lb=clamp(-dot(op,u)*iu)
 delta=[p[t]-(o[t]+lb*u[t]+lc*v[t]) for t in range(3)];distance=dot(delta,delta).sqrt();barys.append([1-lb-lc,lb,lc]);deltas.append(delta);dist.append(distance);pen.append(max(D(0),gap-distance))
norm=[sum(pen[n]*deltas[n][t]/max(dist[n],D('1e-20')) for n in range(4)) for t in range(3)];ln=dot(norm,norm).sqrt();normal=[v/max(ln,D('1e-30')) for v in norm]
h0=sum(pen[n]*barys[n][0] for n in range(4))/4;w=[h0+pen[n]*barys[n][1]+pen[(n+3)%4]*barys[(n+3)%4][2] for n in range(4)];sw=sum(w);w=[v/max(sw,D('1e-20')) for v in w];rel=[vs[t]-sum(w[n]*vm[n][t] for n in range(4)) for t in range(3)];vn=dot(normal,rel)
c=max(-w[0],-w[2],min(-(w[0]-w[1]+w[2]-w[3])/4,w[1],w[3]));w=[w[0]+c,w[1]-c,w[2]+c,w[3]-c]
overlap=max(pen);remaining=gap-overlap;stiff=k*gap/max(remaining,D('1e-10'))/2;visc=2*stiff*m
if vn<0:visc/=max(remaining/gap,D('1e-10'))
coef=d(.05)*visc.sqrt()+d(.4*.4)*2*m*max(-vn,D(0))/max(remaining,D('1e-10'));scalar=stiff*overlap-coef*vn;force=[v*scalar for v in normal];masters=[[-v*t for v in force] for t in w]
def error(given):
 values=[*given['secondary_force'],*[v for row in given['master_forces'] for v in row]];ref=[*force,*[v for row in masters for v in row]]
 return max(abs(d(a)-b)/max(abs(d(a)),abs(b),D(1)) for a,b in zip(values,ref))
print(json.dumps(dict(remaining=str(remaining),normal_condition=str(sum(pen)/max(ln,D('1e-30'))),normal=[str(v) for v in normal],scalar=str(scalar),forces=[str(v) for v in force],native_error=str(error(j['native'])),independent_error=str(error(j['independent']))),indent=2))
