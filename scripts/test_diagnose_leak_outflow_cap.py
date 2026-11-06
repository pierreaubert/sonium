"""Validate the physical flux inversion and source outlet-cap diagnosis."""
import copy
import json
import math
from pathlib import Path
import unittest

from diagnose_leak_outflow_cap import PEXT,physical_flux,release_timestep,observe


class OutflowCapTests(unittest.TestCase):
    def test_frozen_physical_flux_inversion_matches_independent_isentropic_formula(self):
        gamma,rt=1.4,86100.
        for z in [1e-12,1e-7,.01]:
            flux,velocity=physical_flux(z,rt,gamma)
            area,volume,h=230000.,299000.,301350.
            mass_rate=flux*area
            result=release_timestep(mass_rate,volume,area,rt,gamma,h,PEXT*math.exp(max(.02,z)))
            self.assertAlmostEqual(result['physical_required_overpressure']/(PEXT*math.expm1(z)),1.,places=11)
            self.assertAlmostEqual(result['physical_required_speed']/velocity,1.,places=11)
            reservoir_pressure=PEXT*math.exp(z)
            density=reservoir_pressure/rt*math.exp(-z/gamma)
            self.assertAlmostEqual(density*velocity/flux,1.,places=14)

    def test_release_dt_switches_original_energy_cap_without_relaxing_tolerance(self):
        area,volume,rt,gamma,h=230000.,299000.,86100.,1.4,301350.
        flux,speed=physical_flux(1e-6,rt,gamma)
        rate=flux*area
        result=release_timestep(rate,volume,area,rt,gamma,h,PEXT*1.001)
        critical=result['energy_cap_release_dt_ms']
        for multiplier,binding in [(2.,True),(.5,False)]:
            dt=critical*multiplier
            excess=result['physical_required_overpressure']
            density=rate/(area*speed)
            cap=.5*excess*volume/((gamma-1.)*h*density*area*dt)
            self.assertEqual(cap<speed,binding)
            self.assertAlmostEqual(cap/speed,1./multiplier,places=12)

    def test_adaptive_bracket_handles_initial_pressure_guess_below_physical_root(self):
        gamma,rt=1.4,86100.
        flux,_=physical_flux(1e-6,rt,gamma)
        result=release_timestep(flux*230000.,299000.,230000.,rt,gamma,301350.,PEXT*(1.+1e-8))
        self.assertAlmostEqual(result['physical_required_overpressure']/(PEXT*math.expm1(1e-6)),1.,places=12)

    def test_nonfinite_negative_and_choked_inputs_are_rejected(self):
        for args in [(float('nan'),86100.,1.4),(0.,float('inf'),1.4),(-1.,86100.,1.4),(0.,86100.,1.)]:
            with self.subTest(args=args),self.assertRaises(ValueError):physical_flux(*args)
        for pressure in [PEXT,PEXT*.5,PEXT*10.]:
            with self.subTest(pressure=pressure),self.assertRaises(ValueError):
                release_timestep(.0001,299000.,230000.,86100.,1.4,301350.,pressure)

    def test_original_coarse_trajectory_has_dominant_cap_without_case_promotion(self):
        path=Path(__file__).resolve().parents[1]/'crates/sonium-qa/decks/leak_mat_original/outflow_cap_validation.json'
        data=json.loads(path.read_text())
        self.assertFalse(data['full_case_qualified']);self.assertFalse(data['physical_work_certified'])
        for r in data['results'].values():
            a=r['analysis'];self.assertEqual(a['observations'],40000)
            self.assertEqual(a['energy_cap_binding_observations'],39999)
            self.assertLess(a['maximum_velocity_reconstruction_error'],2e-10)
            self.assertLess(a['frozen_release_quantiles_ms']['0.0'],1e-6)
            self.assertGreater(a['frozen_release_quantiles_ms']['0.0'],1e-8)
            self.assertTrue(all(s['release_dt_ms']<s['completed_dt_ms'] for s in a['samples']))

    def test_corrupted_observed_species_mass_and_outlet_velocity_are_rejected(self):
        path=Path(__file__).resolve().parents[1]/'crates/sonium-qa/decks/leak_mat_original/outflow_cap_validation.json'
        data=json.loads(path.read_text())
        row=data['results']['LOIS/LEAK_MAT/run2_LAW19_quads']['representative_observation']
        for key,value in [('gas_mass',1.),('exit_velocity',1.),('previous_dt',-1.),('outflow_mass_rate',-1.)]:
            changed=copy.deepcopy(row);changed[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):observe(changed)


if __name__=='__main__':unittest.main()
