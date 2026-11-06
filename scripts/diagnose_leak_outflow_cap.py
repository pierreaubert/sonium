"""Measure source AIRBAGB1 energy-cap binding and its frozen-state release timestep."""
import argparse
import json
import math
from pathlib import Path

from audit_leak_gas_work import gases, internal
from diagnose_leak_capped_histories import source,native
from probe_leak_nodal_startup import PIN

PEXT=.00010135  # Original pinned MONVOL/AIRBAG1 card in kg/mm/ms.


def mixture(row):
    rate=row['outflow_mass_rate']
    if rate<=0.:raise ValueError('Positive observed porous mass flow required')
    temperature=row['gas_temperature'];volume=row['volume'];pressure=row['gas_pressure']
    rnm=pressure*volume/temperature
    species=gases();species=[species[0],*species]
    masses=[loss/rate*rnm/gas[1] for loss,gas in zip(row['outflow_mass_by_species'],species,strict=True)]
    if len(masses)!=6 or abs(math.fsum(masses)-row['gas_mass'])>1e-14:
        raise ValueError('Independent reconstruction of all gas species fails mass closure')
    cp=cv=enthalpy=0.
    for mass,(coefficients,constant) in zip(masses,species,strict=True):
        a,b,c,d,e,f=coefficients;t=temperature
        heat=a+b*t+c*t*t+d*t**3+e/(t*t)+f*t**4
        cp+=mass*heat;cv+=mass*(heat-constant)
        enthalpy+=mass*(internal((coefficients,constant),t)+constant*t)
    gamma=cp/cv;h=enthalpy/row['gas_mass']
    reported_h=row['outflow_nominal_energy_rate']/rate
    if not 1.<gamma<2. or abs(h-reported_h)/max(1.,abs(h))>2e-12:
        raise ValueError('Independent gas caloric reconstruction disagrees with observed enthalpy')
    return gamma,reported_h


def physical_flux(log_pressure_ratio,rt,gamma):
    """Stable unchoked isentropic mass flux per area at fixed composition/temperature."""
    if (any(type(v) not in (float,int) or not math.isfinite(v) for v in [log_pressure_ratio,rt,gamma])
            or log_pressure_ratio<0. or rt<=0. or gamma<=1.):
        raise ValueError('Finite positive unchoked gas parameters required')
    exponent=(gamma-1.)/gamma
    speed=math.sqrt(2.*rt/exponent*(-math.expm1(-exponent*log_pressure_ratio)))
    density=PEXT/rt*math.exp(exponent*log_pressure_ratio)
    return density*speed,speed


def release_timestep(mass_rate,volume,area,rt,gamma,h,upper_pressure):
    """Solve the frozen-state physical outlet pressure for the observed mass flux."""
    if (any(type(v) not in (int,float) or not math.isfinite(v) or v<=0.
            for v in [mass_rate,volume,area,rt,gamma,h,upper_pressure]) or gamma<=1. or upper_pressure<=PEXT):
        raise ValueError('Finite positive complete vent state above ambient required')
    target=mass_rate/area
    lo=0.;hi=math.log1p((upper_pressure-PEXT)/PEXT)
    critical=gamma/(gamma-1.)*math.log((gamma+1.)/2.)
    if hi>=critical:raise ValueError('Frozen release diagnostic admits only unchoked observations')
    # Source 1-pow arithmetic can round the observed uncapped flux slightly
    # above its stable evaluation at the same pressure. Bracket the independent
    # physical root adaptively instead of relaxing its convergence tolerance.
    while physical_flux(hi,rt,gamma)[0]<target:
        if hi>=critical:raise ValueError('Observed flow requires a choked flux solve')
        hi=min(critical,2.*hi)
    for _ in range(80):
        mid=(lo+hi)/2.
        if physical_flux(mid,rt,gamma)[0]<target:lo=mid
        else:hi=mid
    z=(lo+hi)/2.;flux,speed=physical_flux(z,rt,gamma)
    if abs(flux-target)/target>1e-12:
        raise ValueError('Frozen physical outlet flux solve did not converge')
    excess=PEXT*math.expm1(z)
    # AIRBAGB1 first cap: half the excess-pressure energy divided by outlet
    # enthalpy per completed interval. All quantities here are independently
    # reconstructed at the physical flux solution, not fitted to a history error.
    energy_limit=.5*excess*volume/((gamma-1.)*h*mass_rate)
    volume_limit=.5*volume/(area*speed)
    return dict(physical_required_overpressure=excess,physical_required_speed=speed,
                energy_cap_release_dt_ms=energy_limit,volume_cap_release_dt_ms=volume_limit,
                release_dt_ms=min(energy_limit,volume_limit))


def observe(row):
    required=['time','previous_dt','gas_temperature','volume','gas_pressure','gas_mass',
              'porous_open_area','exit_velocity','outflow_mass_rate','outflow_nominal_energy_rate']
    if any(type(row[k]) not in (float,int) or not math.isfinite(row[k]) for k in required):
        raise ValueError('Finite complete observed gas fields required')
    if (row['previous_dt']<0. or row['outflow_mass_rate']<0.
            or any(row[k]<=0. for k in ['gas_temperature','volume','gas_pressure','gas_mass','porous_open_area'])
            or any(type(v) not in (float,int) or not math.isfinite(v) or v<0.
                   for v in row['outflow_mass_by_species'])):
        raise ValueError('Positive physical gas geometry and nonnegative observed loss rates required')
    if row['previous_dt']==0. or row['outflow_mass_rate']==0.:return None
    gamma,h=mixture(row)
    p=row['gas_pressure'];rho=row['gas_mass']/row['volume'];dt=row['previous_dt'];area=row['porous_open_area']
    if p<=PEXT:raise ValueError('Positive outlet mass flow requires pressure above ambient')
    exit_density=rho*(PEXT/p)**(1./gamma)
    energy_cap=.5*(p-PEXT)*row['volume']/(gamma-1.)/(h*exit_density*area*dt)
    volume_cap=.5*row['volume']/(area*dt)
    critical=p*(2./(gamma+1.))**(gamma/(gamma-1.))
    if critical>=PEXT:raise ValueError('Original diagnostic encountered a choked point')
    # Reproduce source arithmetic only to admit the observed velocity. The
    # physical-flux inversion above uses independent stable logarithms instead.
    physical=math.sqrt(max(0.,2.*gamma/(gamma-1.)*p/rho*(1.-(PEXT/p)**((gamma-1.)/gamma))))
    predicted=min(physical,max(0.,min(energy_cap,volume_cap)))
    error=abs(predicted-row['exit_velocity'])/max(1.,abs(predicted),abs(row['exit_velocity']))
    if not math.isfinite(error) or error>2e-10:
        raise ValueError('Reconstructed original outlet velocity disagrees with native observation')
    release=release_timestep(row['outflow_mass_rate'],row['volume'],area,p/rho,gamma,h,p)
    return dict(time_ms=row['time'],completed_dt_ms=dt,energy_cap_velocity=energy_cap,
        physical_isentropic_velocity=physical,observed_exit_velocity=row['exit_velocity'],
        cap_is_binding=energy_cap<physical and energy_cap<volume_cap,
        normalized_velocity_error=error,**release)


def analyze(rows):
    records=[r for row in rows if (r:=observe(row)) is not None]
    if not records:raise ValueError('Nonempty actual source-matching outlet observations required')
    ordered=sorted(r['release_dt_ms'] for r in records)
    return dict(observations=len(records),energy_cap_binding_observations=sum(r['cap_is_binding'] for r in records),
        maximum_velocity_reconstruction_error=max(r['normalized_velocity_error'] for r in records),
        minimum_frozen_release=min(records,key=lambda r:r['release_dt_ms']),
        frozen_release_quantiles_ms={str(q):ordered[round(q*(len(ordered)-1))] for q in [0.,.1,.5,.9,1.]},
        samples=[min(records,key=lambda r:abs(r['time_ms']-t)) for t in [.1,1.,5.,10.,20.,30.,39.999]])


def audit(root):
    results={}
    for law,folder,name in [('law19','run2_LAW19_quads','run2_LAW19_quads'),('law58','law58','run2_LAW58_quads')]:
        case='LOIS/LEAK_MAT/'+name;run=root/law/'coarse'
        refs,source_job=source(root,run,case,Path('crates/sonium-qa/decks/leak_mat_original')/folder)
        _,native_job=native(run,case,refs)
        job=json.loads((run/'native/job.json').read_text())
        rows=[json.loads(line) for line in Path(job['history']).read_text().splitlines()]
        saved={key:rows[1][key] for key in ['time','previous_dt','gas_temperature','volume',
            'gas_pressure','gas_mass','porous_open_area','exit_velocity','outflow_mass_rate',
            'outflow_nominal_energy_rate','outflow_mass_by_species']}
        results[case]=dict(analysis=analyze(rows),source=source_job,native=native_job,
                           representative_observation=saved)
    return dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,source_response_drives_motion=False,
        results=results,scope='Pinned complete source/native coarse6.25e-5ms trajectories. Independent six-species '
        'caloric reconstruction measures AIRBAGB1 outlet energy-cap binding. Frozen-state unchoked flux '
        'inversion estimates when that cap releases for the observed flow, not a timestep that guarantees '
        'full coupled convergence. No physics, source references, thresholds or qualification claims changed.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path);args=parser.parse_args();result=audit(args.root)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({case:(r['analysis']['energy_cap_binding_observations'],r['analysis']['observations'],
                 r['analysis']['frozen_release_quantiles_ms']) for case,r in result['results'].items()})
