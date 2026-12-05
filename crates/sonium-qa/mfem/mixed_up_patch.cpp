// MFEM 4.5.2 independent Taylor-Hood linear-elasticity patch reference.
// Build: mpicxx -I/usr/include/hypre -O2 mixed_up_patch.cpp -lmfem -o mixed_up_patch
// Run: ./mixed_up_patch > mfem_mixed_up_patch.json
#include <mfem.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
void run(int n, double nu)
{
  using namespace mfem;

  Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::TRIANGLE, true);
  for (int i = 0; i < mesh.GetNV(); ++i) {
    double *x = mesh.GetVertex(i);
    const double scale = x[0] * (1.0 - x[0]) * x[1] * (1.0 - x[1]);
    x[0] += 1.1 * scale;
    x[1] -= 0.8 * scale;
  }
  const double mu = 3.0 / (2.0 * (1.0 + nu));
  const double compliance = (1.0 + nu) * (1.0 - 2.0 * nu) / (3.0 * nu);
  H1_FECollection displacement_elements(2, 2), pressure_elements(1, 2);
  FiniteElementSpace displacement_space(&mesh, &displacement_elements, 2);
  FiniteElementSpace pressure_space(&mesh, &pressure_elements);
  const int n_u = displacement_space.GetVSize(), n_p = pressure_space.GetVSize();

  ConstantCoefficient zero(0.0), shear(mu), pressure_mass(-compliance);
  BilinearForm a(&displacement_space), d(&pressure_space);
  MixedBilinearForm b(&displacement_space, &pressure_space);
  a.AddDomainIntegrator(new ElasticityIntegrator(zero, shear));
  b.AddDomainIntegrator(new VectorDivergenceIntegrator);
  d.AddDomainIntegrator(new MassIntegrator(pressure_mass));
  a.Assemble();
  a.Finalize();
  b.Assemble();
  b.Finalize();
  d.Assemble();
  d.Finalize();

  DenseMatrix stiffness(n_u + n_p);
  stiffness = 0.0;
  DenseMatrix shear_block, coupling, compliance_block;
  a.SpMat().ToDenseMatrix(shear_block);
  b.SpMat().ToDenseMatrix(coupling);
  d.SpMat().ToDenseMatrix(compliance_block);
  for (int i = 0; i < n_u; ++i)
    for (int j = 0; j < n_u; ++j) stiffness(i, j) = shear_block(i, j);
  for (int i = 0; i < n_p; ++i) {
    for (int j = 0; j < n_u; ++j)
      stiffness(i + n_u, j) = stiffness(j, i + n_u) = coupling(i, j);
    for (int j = 0; j < n_p; ++j) stiffness(i + n_u, j + n_u) = compliance_block(i, j);
  }

  VectorFunctionCoefficient exact_u(2, [compliance](const Vector &x, Vector &u) {
    u.SetSize(2);
    u[0] = x[1] * x[1] + compliance * x[0] * x[0];
    u[1] = x[0] * x[0];
  });
  FunctionCoefficient exact_p([](const Vector &x) { return 2.0 * x[0]; });
  VectorFunctionCoefficient force(2, [mu, compliance](const Vector &, Vector &f) {
    f.SetSize(2);
    f[0] = -mu * (2.0 + 4.0 * compliance) - 2.0;
    f[1] = -2.0 * mu;
  });
  GridFunction reference_u(&displacement_space), reference_p(&pressure_space);
  reference_u.ProjectCoefficient(exact_u);
  reference_p.ProjectCoefficient(exact_p);
  LinearForm load(&displacement_space);
  load.AddDomainIntegrator(new VectorDomainLFIntegrator(force));
  load.Assemble();
  Vector rhs(n_u + n_p);
  rhs = 0.0;
  for (int i = 0; i < n_u; ++i) rhs[i] = load[i];

  const auto constrain = [&](int index, double value) {
    for (int row = 0; row < rhs.Size(); ++row) {
      rhs[row] -= stiffness(row, index) * value;
      stiffness(row, index) = stiffness(index, row) = 0.0;
    }
    stiffness(index, index) = 1.0;
    rhs[index] = value;
  };
  Array<int> all_boundaries(mesh.bdr_attributes.Max()), boundary_dofs;
  all_boundaries = 1;
  displacement_space.GetEssentialTrueDofs(all_boundaries, boundary_dofs);
  for (const int dof : boundary_dofs) constrain(dof, reference_u[dof]);
  if (compliance == 0.0) constrain(n_u, reference_p[0]);

  DenseMatrixInverse inverse(stiffness);
  Vector solution(rhs.Size());
  inverse.Mult(rhs, solution);

  double displacement_error = 0.0, pressure_error = 0.0;
  for (int i = 0; i < n_u; ++i)
    displacement_error = std::max(displacement_error, std::abs(solution[i] - reference_u[i]));
  for (int i = 0; i < n_p; ++i)
    pressure_error = std::max(pressure_error, std::abs(solution[n_u + i] - reference_p[i]));
  GridFunction numerical_u(&displacement_space, solution.GetData());
  GridFunction numerical_p(&pressure_space, solution.GetData() + n_u);
  const IntegrationPoint &centroid = Geometries.GetCenter(Geometry::TRIANGLE);
  double balance = 0.0;
  for (int i = 0; i < mesh.GetNE(); ++i) {
    ElementTransformation *element = mesh.GetElementTransformation(i);
    element->SetIntPoint(&centroid);
    balance = std::max(balance, std::abs(numerical_u.GetDivergence(*element)
                                      - compliance * numerical_p.GetValue(i, centroid)));
  }
  if (!std::isfinite(displacement_error + pressure_error + balance)
      || displacement_error > 1e-10 || pressure_error > 1e-8 || balance > 1e-9)
    throw std::runtime_error("MFEM mixed patch did not reproduce the exact field");
  std::cout << "{\"cells_per_axis\":" << n << ",\"poisson\":" << nu
            << ",\"displacement_error\":" << displacement_error
            << ",\"pressure_error\":" << pressure_error
            << ",\"max_cell_balance\":" << balance << "}";
}
} // namespace

int main()
{
  std::cout << std::setprecision(17) << "{\"mfem_version\":\"4.5.2\",\"levels\":[";
  bool first = true;
  for (int n : {2, 3, 4})
    for (double nu : {0.49, 0.499999, 0.5}) {
      if (!first) std::cout << ",";
      first = false;
      run(n, nu);
    }
  std::cout << "]}\n";
}
