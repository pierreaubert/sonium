// MFEM 4.5.2 independent PEC H(curl) field reference.
// Build: mpicxx -I/usr/include/hypre -O2 maxwell_cavity.cpp -lmfem -o maxwell_cavity
// Run: ./maxwell_cavity > mfem_maxwell_cavity.json
#include <mfem.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace {
constexpr double pi = 3.14159265358979323846;

mfem::Mesh cube_mesh(int n)
{
  const auto node = [n](int i, int j, int k) {
    return (k * (n + 1) + j) * (n + 1) + i;
  };
  mfem::Mesh mesh(3, (n + 1) * (n + 1) * (n + 1), 6 * n * n * n);
  for (int k = 0; k <= n; ++k)
    for (int j = 0; j <= n; ++j)
      for (int i = 0; i <= n; ++i) mesh.AddVertex(1.0 * i / n, 1.0 * j / n, 1.0 * k / n);
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const int lo = node(i, j, k), hi = node(i + 1, j + 1, k + 1);
        const int ring[] = {node(i + 1, j, k), node(i + 1, j + 1, k),
                            node(i, j + 1, k), node(i, j + 1, k + 1),
                            node(i, j, k + 1), node(i + 1, j, k + 1)};
        for (int q = 0; q < 6; ++q) mesh.AddTet(lo, ring[q], ring[(q + 1) % 6], hi);
      }
  mesh.FinalizeTetMesh(1, 0, true);
  return mesh;
}

void electric_field(const mfem::Vector &point, mfem::Vector &field)
{
  field.SetSize(3);
  field = 0.0;
  field[2] = std::sin(pi * point[0]) * std::sin(pi * point[1]);
}

void forcing(const mfem::Vector &point, mfem::Vector &field)
{
  electric_field(point, field);
  field *= 2.0 * pi * pi - 1.0;
}

double solve(int n)
{
  auto mesh = cube_mesh(n);
  mfem::ND_FECollection collection(1, 3);
  mfem::FiniteElementSpace space(&mesh, &collection);
  mfem::Array<int> wall(mesh.bdr_attributes.Max()), essential;
  wall = 1;
  space.GetEssentialTrueDofs(wall, essential);

  mfem::GridFunction field(&space);
  field = 0.0;
  mfem::VectorFunctionCoefficient source(3, forcing), exact(3, electric_field);
  mfem::LinearForm rhs(&space);
  auto *load = new mfem::VectorFEDomainLFIntegrator(source);
  load->SetIntRule(&mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 7));
  rhs.AddDomainIntegrator(load);
  rhs.Assemble();

  mfem::ConstantCoefficient one(1.0), minus_one(-1.0);
  mfem::BilinearForm weak_form(&space);
  weak_form.AddDomainIntegrator(new mfem::CurlCurlIntegrator(one));
  weak_form.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(minus_one));
  weak_form.Assemble();
  mfem::OperatorPtr constrained;
  mfem::Vector solution, load_vector;
  weak_form.FormLinearSystem(essential, field, rhs, constrained, solution, load_vector);
  auto *sparse = constrained.As<mfem::SparseMatrix>();
  mfem::DenseMatrix dense;
  sparse->ToDenseMatrix(dense);
  mfem::DenseMatrixInverse inverse(dense);
  inverse.Mult(load_vector, solution);
  weak_form.RecoverFEMSolution(solution, rhs, field);

  const mfem::IntegrationRule *rules[mfem::Geometry::NUM_GEOMETRIES] = {};
  rules[mfem::Geometry::TETRAHEDRON] = &mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 12);
  return field.ComputeL2Error(exact, rules) / 0.5;
}
} // namespace

int main()
{
  std::cout << std::setprecision(17) << "{\"mfem_version\":\"4.5.2\",\"levels\":[";
  for (int n : {2, 3, 4}) {
    if (n > 2) std::cout << ",";
    std::cout << "{\"cells_per_axis\":" << n << ",\"relative_l2\":" << solve(n) << "}";
  }
  std::cout << "]}\n";
}
