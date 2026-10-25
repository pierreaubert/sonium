#!/usr/bin/env python3
"""Independent high-precision rigid-sphere scattered-only Mie references.

For exp(-iwt), use outgoing h1=j+i*y and unit exp(ikz) incidence.
The Neumann condition gives a_l=j_l'(ka)/h_l'(ka); p_sc is
-sum (2l+1) i^l a_l h_l(kr) P_l(cos theta). Incident pressure is exact,
not a separately truncated series at the distant observer.
"""
import hashlib
import json
import math
from pathlib import Path
import mpmath as mp

HERE=Path(__file__).resolve().parent


def scattered(ka, terms, dps, angles, radius=.2, receiver_radius=2.4):
    with mp.workdps(dps):
        argument=mp.mpf(ka)
        kr=argument*mp.mpf(receiver_radius)/mp.mpf(radius)
        def spherical(order,z,kind):
            return mp.sqrt(mp.pi/(2*z))*(mp.besselj(order+mp.mpf('.5'),z) if kind=='j' else mp.bessely(order+mp.mpf('.5'),z))
        j=[spherical(l,argument,'j') for l in range(terms+1)]
        y=[spherical(l,argument,'y') for l in range(terms+1)]
        h=[spherical(l,kr,'j')+1j*spherical(l,kr,'y') for l in range(terms)]
        coefficients=[];boundary=[];denominator=[];unitarity=[]
        for l in range(terms):
            dj=-j[1] if l==0 else j[l-1]-(l+1)*j[l]/argument
            dy=-y[1] if l==0 else y[l-1]-(l+1)*y[l]/argument
            dh=dj+1j*dy
            a=dj/dh
            coefficients.append(-(2*l+1)*(1j**l)*a*h[l])
            boundary.append((2*l+1)*(dj-a*dh));denominator.append((2*l+1)*dj)
            unitarity.append(abs(abs(1-2*a)-1))
        values=[]
        for theta in angles:
            x=mp.cos(mp.mpf(theta));previous=mp.mpf(1);current=x
            total=coefficients[0]
            if terms>1: total+=coefficients[1]*current
            for l in range(2,terms):
                polynomial=((2*l-1)*x*current-(l-1)*previous)/l
                total+=coefficients[l]*polynomial
                previous,current=current,polynomial
            values.append(total)
        norm=lambda values:mp.sqrt(mp.fsum(abs(z)**2 for z in values))
        return values,max(unitarity),norm(boundary)/norm(denominator)


def build(kd):
    ka=kd/2
    angles=[.03+i*(math.pi-.06)/36 for i in range(37)]
    with mp.workdps(90):
        coarse,_,_=scattered(ka,60,80,angles)
        fine,unitarity,boundary=scattered(ka,80,80,angles)
        lower,_,_=scattered(ka,80,50,angles)
        norm=lambda values:mp.sqrt(mp.fsum(abs(z)**2 for z in values))
        terms_change=norm([a-b for a,b in zip(coarse,fine)])/norm(fine)
        precision_change=norm([a-b for a,b in zip(lower,fine)])/norm(fine)
        assert terms_change<mp.mpf('1e-20')
        assert precision_change<mp.mpf('1e-30')
        assert unitarity<mp.mpf('1e-60') and boundary<mp.mpf('1e-60')
        result={'schema':'sonium.cuda2-bem.independent-mie/v1','kD':kd,'ka':ka,'radius':.2,'receiver_radius':2.4,
                'angles':angles,'scattered':[[float(mp.re(z)),float(mp.im(z))] for z in fine],
                'terms':[60,80],'decimal_precisions':[50,80],'terms_relative_change':float(terms_change),
                'precision_relative_change':float(precision_change),'coefficient_unitarity_error':float(unitarity),
                'boundary_relative_residual':float(boundary),'mpmath_version':mp.__version__,
                'phasor':'exp(-i omega t), outgoing h^(1), unit peak pressure incidence',
                'reference_scope':'independent arbitrary-precision separated spherical scattered solution; exact incident field is not part of the truncated sum',
                'primary_sources':['https://dlmf.nist.gov/10.47','https://dlmf.nist.gov/10.51#E2','https://dlmf.nist.gov/10.60#E7'],
                'derivation':'Neumann condition applied mode by mode to the plane-wave expansion; coefficient formula derived here from the cited functions/identities',
                'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        path=HERE/f'b7-mie-kd{kd}.json';path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(path.name,'terms',float(terms_change),'precision',float(precision_change),flush=True)

if __name__=='__main__':
    for kd in [5,10,20,40,50]: build(kd)
