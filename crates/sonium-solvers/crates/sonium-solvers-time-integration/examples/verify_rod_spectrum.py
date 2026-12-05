"""Verify rod_amplification CSV against modal equilibrium and the damped analytic trajectory."""
import csv
import sys

import numpy as np


def check(records):
    columns = {}
    errors = {}
    print("rho,omega_dt,spectral_radius")
    for row in records:
        rho, h, zeta = (float(row[k]) for k in ("rho", "omega_dt", "zeta"))
        u, v, a = state = np.array([float(row[k]) for k in ("u", "dt_v", "dt2_a")])
        steps = int(row["steps"])
        if steps == 1:
            axis = int(row["axis"])
            columns.setdefault((rho, h), []).append(state)
            old_u, old_v, old_a = np.eye(3)[axis]
            am, af = (2*rho-1)/(rho+1), rho/(rho+1)
            g = 0.5 + af - am
            beta = 0.25*(1+af-am)**2
            # Weighted modal equilibrium plus both independent kinematic identities.
            np.testing.assert_allclose([(1-am)*a+am*old_a+h*h*((1-af)*u+af*old_u),
                                        u-old_u-old_v-(0.5-beta)*old_a-beta*a,
                                        v-old_v-(1-g)*old_a-g*a], 0, atol=1e-8)
        else:
            t = steps*h  # in units of 1/omega
            wd = np.sqrt(1-zeta*zeta)
            phase = t*wd
            exact = np.exp(-zeta*t)*np.array([np.cos(phase)+zeta/wd*np.sin(phase),
                                               -np.sin(phase)/wd])
            numerical = np.array([u,v/h])
            error = np.linalg.norm(exact-numerical)
            phase_error = np.angle(complex(*numerical)/complex(*exact))
            energy_error = abs(numerical @ numerical - exact @ exact)
            errors.setdefault(rho, []).append((error, abs(phase_error), energy_error))
            print(f"trajectory rho={rho} steps={steps} phase_error={phase_error:.6g} "
                  f"energy_error={energy_error:.6g}", file=sys.stderr)

    assert len(columns) == 25 and len(errors) == 5
    for (rho,h), cols in columns.items():
        radius = max(abs(np.linalg.eigvals(np.column_stack(cols))))
        assert radius <= 1+1e-9 and (h < 1000 or abs(radius-rho)<0.025)
        print(f"{rho},{h},{radius}")
    for sequence in errors.values():
        assert len(sequence) == 3
        for coarse, fine in zip(sequence, sequence[1:]):
            assert 3.5 < coarse[0]/fine[0] < 4.5 and fine[1] < coarse[1] and fine[2] < coarse[2]


if __name__ == "__main__":
    with open(sys.argv[1], newline="") as source:
        check(csv.DictReader(source))
