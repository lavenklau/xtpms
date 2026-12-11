#include <gtest/gtest.h>

#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <OpenMesh/Core/IO/MeshIO.hh>
#include <Eigen/Dense>

#include "PeriodicMesh.h"
#include "MarchingCubes.h"
#include "PeriodicRemesh.h"
#include "AsymptoticConductivity.h"
#include "SymmetryPatch.h"

#ifndef XTPMS_TEST_STL_PATH
#define XTPMS_TEST_STL_PATH R"(tests/data/test_input.stl)"
#endif
// Minimum period-partner ratio; default 0 only checks I/O and non-empty periodize. Raise (e.g.
// 0.85) for stricter regression.
#ifndef XTPMS_TEST_STL_MIN_PARTNER_RATIO
#define XTPMS_TEST_STL_MIN_PARTNER_RATIO 0.0
#endif

namespace {

using Vec3d = xtpms::PeriodicTriMesh::Vec3d;

// Portable env set/clear (_putenv_s is MSVC-only; NSCC Linux needs setenv/unsetenv).
void xtpmsSetEnv(const char* key, const char* val) {
#if defined(_WIN32)
	_putenv_s(key, val ? val : "");
#else
	if (val && val[0] != '\0')
		setenv(key, val, 1);
	else
		unsetenv(key);
#endif
}

void meshBBox(const xtpms::DefaultTriMesh& mesh, Vec3d& outMin, Vec3d& outMax) {
	auto it = mesh.vertices_begin();
	outMin = outMax = mesh.point(*it);
	for (++it; it != mesh.vertices_end(); ++it) {
		const auto& p = mesh.point(*it);
		for (int i = 0; i < 3; ++i) {
			outMin[i] = std::min(outMin[i], p[i]);
			outMax[i] = std::max(outMax[i], p[i]);
		}
	}
}

struct Cell3 {
	std::int64_t x{};
	std::int64_t y{};
	std::int64_t z{};
};

struct Cell3Hash {
	std::size_t operator()(const Cell3& c) const noexcept {
		std::size_t h = static_cast<std::size_t>(c.x) * 73856093u;
		h ^= static_cast<std::size_t>(c.y) * 19349663u + 0x9e3779b9u + (h << 6) + (h >> 2);
		h ^= static_cast<std::size_t>(c.z) * 83492791u + 0x9e3779b9u + (h << 6) + (h >> 2);
		return h;
	}
};

bool operator==(const Cell3& a, const Cell3& b) {
	return a.x == b.x && a.y == b.y && a.z == b.z;
}

Cell3 cellOf(const Vec3d& p, double invCell) {
	return {static_cast<std::int64_t>(std::llround(static_cast<double>(p[0]) * invCell)),
			static_cast<std::int64_t>(std::llround(static_cast<double>(p[1]) * invCell)),
			static_cast<std::int64_t>(std::llround(static_cast<double>(p[2]) * invCell))};
}

bool nearAnyFaceOfBox(const Vec3d& p, const Vec3d& boxMin, const Vec3d& boxMax, double tol) {
	for (int i = 0; i < 3; ++i) {
		const double pi = static_cast<double>(p[i]);
		if (std::abs(pi - static_cast<double>(boxMin[i])) <= tol)
			return true;
		if (std::abs(pi - static_cast<double>(boxMax[i])) <= tol)
			return true;
	}
	return false;
}

bool isAxisPeriodDisplacement(const Vec3d& d, int axis, double periodLen, double tol) {
	if (!(periodLen > 0.0))
		return false;
	for (int i = 0; i < 3; ++i) {
		const double di = static_cast<double>(d[i]);
		if (i == axis) {
			if (std::abs(std::abs(di) - periodLen) > tol)
				return false;
		} else {
			if (std::abs(di) > tol)
				return false;
		}
	}
	return true;
}

void buildSpatialGrid(const std::vector<Vec3d>& pts,
					  double cell,
					  std::unordered_map<Cell3, std::vector<int>, Cell3Hash>& outGrid) {
	outGrid.clear();
	if (!(cell > 0.0))
		return;
	const double inv = 1.0 / cell;
	for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
		outGrid[cellOf(pts[i], inv)].push_back(i);
	}
}

bool findPartnerInCells(const Vec3d& p,
						const std::vector<Vec3d>& pts,
						const std::unordered_map<Cell3, std::vector<int>, Cell3Hash>& grid,
						int selfIdx,
						const std::array<double, 3>& periodLen,
						double tol,
						double invCell) {
	for (int ax = 0; ax < 3; ++ax) {
		const double L = periodLen[static_cast<size_t>(ax)];
		if (!(L > 0.0))
			continue;
		for (const double s : {-1.0, 1.0}) {
			Vec3d target{};
			for (int i = 0; i < 3; ++i) {
				if (i == ax) {
					target[i] = static_cast<double>(p[i]) + s * L;
				} else {
					target[i] = static_cast<double>(p[i]);
				}
			}
			const Cell3 c0 = cellOf(target, invCell);
			for (int dx = -1; dx <= 1; ++dx) {
				for (int dy = -1; dy <= 1; ++dy) {
					for (int dz = -1; dz <= 1; ++dz) {
						const Cell3 c{c0.x + dx, c0.y + dy, c0.z + dz};
						const auto it = grid.find(c);
						if (it == grid.end())
							continue;
						for (int j : it->second) {
							if (j == selfIdx)
								continue;
							Vec3d d{};
							for (int i = 0; i < 3; ++i) {
								d[i] = static_cast<double>(pts[static_cast<size_t>(j)][i]) -
									   static_cast<double>(p[i]);
							}
							if (isAxisPeriodDisplacement(d, ax, L, tol))
								return true;
						}
					}
				}
			}
		}
	}
	return false;
}

xtpms::DefaultTriMesh makeUnitCube() {
	using Point = xtpms::DefaultTriMesh::Point;
	using VH = xtpms::DefaultTriMesh::VertexHandle;
	xtpms::DefaultTriMesh mesh;
	std::array<VH, 8> v{};
	for (int i = 0; i < 8; ++i) {
		const double x = (i & 1) ? 1.0 : 0.0;
		const double y = (i & 2) ? 1.0 : 0.0;
		const double z = (i & 4) ? 1.0 : 0.0;
		v[static_cast<size_t>(i)] = mesh.add_vertex(Point(x, y, z));
	}
	mesh.add_face(v[0], v[1], v[2]);
	mesh.add_face(v[0], v[2], v[3]);
	mesh.add_face(v[4], v[6], v[5]);
	mesh.add_face(v[4], v[7], v[6]);
	mesh.add_face(v[0], v[3], v[7]);
	mesh.add_face(v[0], v[7], v[4]);
	mesh.add_face(v[1], v[5], v[6]);
	mesh.add_face(v[1], v[6], v[2]);
	mesh.add_face(v[0], v[4], v[5]);
	mesh.add_face(v[0], v[5], v[1]);
	mesh.add_face(v[3], v[2], v[6]);
	mesh.add_face(v[3], v[6], v[7]);
	return mesh;
}

xtpms::DefaultTriMesh makeOpenZQuad() {
	using Point = xtpms::DefaultTriMesh::Point;
	using VH = xtpms::DefaultTriMesh::VertexHandle;
	xtpms::DefaultTriMesh mesh;
	const VH a = mesh.add_vertex(Point(0.0, 0.0, 0.0));
	const VH b = mesh.add_vertex(Point(1.0, 0.0, 0.0));
	const VH c = mesh.add_vertex(Point(1.0, 1.0, 0.0));
	const VH d = mesh.add_vertex(Point(0.0, 1.0, 0.0));
	mesh.add_face(a, b, c);
	mesh.add_face(a, c, d);
	return mesh;
}

} // namespace

TEST(PeriodicMesh, OrthogonalWrapMatchesHalfPeriod) {
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(Vec3d(1.0, 2.0, 3.0));
	EXPECT_TRUE(mesh.isOrthogonalLattice());
	const Vec3d v(2.3, -5.1, 7.0);
	const Vec3d w = mesh.wrapVector(v);
	EXPECT_GE(static_cast<double>(w[0]), -1.0);
	EXPECT_LT(static_cast<double>(w[0]), 1.0);
	EXPECT_GE(static_cast<double>(w[1]), -2.0);
	EXPECT_LT(static_cast<double>(w[1]), 2.0);
	EXPECT_NEAR(static_cast<double>(mesh.latticeVolume()), 48.0, 1e-12);
}

TEST(PeriodicMesh, SkewLatticeWrapUsesBasisCoords) {
	xtpms::PeriodicTriMesh mesh;
	Eigen::Matrix3d A;
	A.col(0) = Eigen::Vector3d(2.0, 0.0, 0.0);
	A.col(1) = Eigen::Vector3d(0.5, 2.0, 0.0);
	A.col(2) = Eigen::Vector3d(0.0, 0.3, 2.0);
	mesh.setLattice(A);
	EXPECT_FALSE(mesh.isOrthogonalLattice());

	// a+b is a lattice vector: wrap should be ~0
	const Vec3d latticeVec(static_cast<xtpms::DefaultTriMesh::Scalar>(2.5),
						   static_cast<xtpms::DefaultTriMesh::Scalar>(2.0),
						   static_cast<xtpms::DefaultTriMesh::Scalar>(0.0));
	const Vec3d w0 = mesh.wrapVector(latticeVec);
	EXPECT_NEAR(static_cast<double>(w0.norm()), 0.0, 1e-10);

	// 0.6 a is outside [-0.5,0.5) in the a-coordinate -> wraps by -a
	const Vec3d v(static_cast<xtpms::DefaultTriMesh::Scalar>(1.2), 0.0, 0.0);
	const Vec3d w = mesh.wrapVector(v);
	EXPECT_NEAR(static_cast<double>(w[0]), -0.8, 1e-6);
	EXPECT_NEAR(static_cast<double>(w[1]), 0.0, 1e-6);

	const Vec3d p = mesh.wrapPoint(latticeVec);
	// a+b sits on the ξ_a=ξ_b=1 face; wrapPoint keeps the max face (does not map 1→0).
	EXPECT_NEAR(static_cast<double>(p[0]), 2.5, 1e-10);
	EXPECT_NEAR(static_cast<double>(p[1]), 2.0, 1e-10);
	EXPECT_NEAR(static_cast<double>(p[2]), 0.0, 1e-10);
}

TEST(PeriodicMeshPeriodize, UnitCube_MergeNonEmpty) {
	const xtpms::DefaultTriMesh src = makeUnitCube();
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(Vec3d(0.5, 0.5, 0.5));

	xtpms::PeriodizeOptions opt;
	opt.bboxPaddingWorld = 0.0;
	opt.bboxPaddingFraction = 0.0;

	mesh.periodizeFrom(src, opt);

	EXPECT_GT(mesh.n_vertices(), 0u);
	EXPECT_GT(mesh.n_faces(), 0u);
	EXPECT_LE(opt.resolvedBBoxMin[0], opt.resolvedBBoxMax[0]);
	EXPECT_LE(opt.resolvedBBoxMin[1], opt.resolvedBBoxMax[1]);
	EXPECT_LE(opt.resolvedBBoxMin[2], opt.resolvedBBoxMax[2]);
}

TEST(PeriodicMeshPeriodize, OpenQuad_MergeNonEmpty) {
	const xtpms::DefaultTriMesh src = makeOpenZQuad();
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(Vec3d(0.5, 0.5, 0.5));

	xtpms::PeriodizeOptions opt;
	opt.bboxPaddingWorld = 0.0;
	opt.bboxPaddingFraction = 0.0;

	mesh.periodizeFrom(src, opt);

	EXPECT_GT(mesh.n_vertices(), 0u);
	EXPECT_GT(mesh.n_faces(), 0u);
}

// ──────────────────────────────────────────────────────────
// mergePeriodBoundary unit tests
// ──────────────────────────────────────────────────────────

// Generic TPMS marching-cubes generator
using LevelSetFunc = std::function<double(double, double, double)>;

xtpms::DefaultTriMesh makeTPMSMC(const Vec3d& halfPeriod, const LevelSetFunc& func, int res = 24) {
	using namespace xtpms;
	const double Lx = 2.0 * static_cast<double>(halfPeriod[0]);
	const double Ly = 2.0 * static_cast<double>(halfPeriod[1]);
	const double Lz = 2.0 * static_cast<double>(halfPeriod[2]);
	const int nx = res, ny = res, nz = res;
	const int Np = res + 1;
	const double dx = Lx / nx, dy = Ly / ny, dz = Lz / nz;

	std::vector<LevelSetNode> nodes(static_cast<std::size_t>(Np * Np * Np));
	for (int k = 0; k <= nz; ++k) {
		for (int j = 0; j <= ny; ++j) {
			for (int i = 0; i <= nx; ++i) {
				const double x = i * dx, y = j * dy, z = k * dz;
				const int id = i + Np * (j + Np * k);
				nodes[static_cast<std::size_t>(id)] = {x, y, z, func(x, y, z)};
			}
		}
	}

	SparseVoxelCornerMap voxels;
	for (int k = 0; k < nz; ++k) {
		for (int j = 0; j < ny; ++j) {
			for (int i = 0; i < nx; ++i) {
				VoxelCornerNodeIndices c{};
				c[0] = static_cast<std::size_t>(i + Np * (j + Np * k));
				c[1] = static_cast<std::size_t>((i + 1) + Np * (j + Np * k));
				c[2] = static_cast<std::size_t>((i + 1) + Np * ((j + 1) + Np * k));
				c[3] = static_cast<std::size_t>(i + Np * ((j + 1) + Np * k));
				c[4] = static_cast<std::size_t>(i + Np * (j + Np * (k + 1)));
				c[5] = static_cast<std::size_t>((i + 1) + Np * (j + Np * (k + 1)));
				c[6] = static_cast<std::size_t>((i + 1) + Np * ((j + 1) + Np * (k + 1)));
				c[7] = static_cast<std::size_t>(i + Np * ((j + 1) + Np * (k + 1)));
				voxels[{static_cast<std::int32_t>(i),
						static_cast<std::int32_t>(j),
						static_cast<std::int32_t>(k)}] = c;
			}
		}
	}

	DefaultTriMesh mesh;
	ExtractMarchingCubesOptions mcOpts;
	mcOpts.weldSharedEdges = true;
	marchingCubesExtractToTriMesh(voxels, nodes, 0.0, mesh, mcOpts);
	return mesh;
}

xtpms::DefaultTriMesh makeGyroidMC(const Vec3d& halfPeriod, int res = 24) {
	const double Lx = 2.0 * static_cast<double>(halfPeriod[0]);
	const double Ly = 2.0 * static_cast<double>(halfPeriod[1]);
	const double Lz = 2.0 * static_cast<double>(halfPeriod[2]);
	return makeTPMSMC(
		halfPeriod,
		[Lx, Ly, Lz](double x, double y, double z) {
			double px = 2.0 * M_PI * x / Lx, py = 2.0 * M_PI * y / Ly, pz = 2.0 * M_PI * z / Lz;
			return std::sin(px) * std::cos(py) + std::sin(py) * std::cos(pz) +
				   std::sin(pz) * std::cos(px);
		},
		res);
}

xtpms::DefaultTriMesh makeSchwarzPMC(const Vec3d& halfPeriod, int res = 24) {
	const double Lx = 2.0 * static_cast<double>(halfPeriod[0]);
	const double Ly = 2.0 * static_cast<double>(halfPeriod[1]);
	const double Lz = 2.0 * static_cast<double>(halfPeriod[2]);
	return makeTPMSMC(
		halfPeriod,
		[Lx, Ly, Lz](double x, double y, double z) {
			// Schwarz P: cos(2π x/Lx) + cos(2π y/Ly) + cos(2π z/Lz) = 0
			return std::cos(2.0 * M_PI * x / Lx) + std::cos(2.0 * M_PI * y / Ly) +
				   std::cos(2.0 * M_PI * z / Lz);
		},
		res);
}

int countBoundaryEdges(const xtpms::DefaultTriMesh& mesh) {
	int count = 0;
	for (auto e_it = mesh.edges_begin(); e_it != mesh.edges_end(); ++e_it) {
		if (mesh.is_boundary(*e_it))
			++count;
	}
	return count;
}

TEST(MergePeriodBoundary, GyroidEqualPeriod_NoBoundaryEdges) {
	// Gyroid MC output -> after mergePeriodBoundary there should be no boundary edges
	const Vec3d hp(0.5, 0.5, 0.5);
	xtpms::DefaultTriMesh src = makeGyroidMC(hp, 16);
	ASSERT_GT(src.n_faces(), 0u);

	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(hp);
	// Assign src directly to mesh (skip periodizeFrom; test merge only)
	for (auto v_it = src.vertices_begin(); v_it != src.vertices_end(); ++v_it) {
		mesh.add_vertex(src.point(*v_it));
	}
	for (auto f_it = src.faces_begin(); f_it != src.faces_end(); ++f_it) {
		auto fv = src.cfv_iter(*f_it);
		int a = (*fv).idx();
		++fv;
		int b = (*fv).idx();
		++fv;
		int c = (*fv).idx();
		mesh.add_face(xtpms::PeriodicTriMesh::VertexHandle(a),
					  xtpms::PeriodicTriMesh::VertexHandle(b),
					  xtpms::PeriodicTriMesh::VertexHandle(c));
	}

	// MC meshes are not periodically closed at the boundary
	int bndBefore = countBoundaryEdges(mesh);
	EXPECT_GT(bndBefore, 0) << "MC output should have boundary edges before merge";

	xtpms::MergeBoundaryOptions opts;
	mesh.mergePeriodBoundary(opts);

	// Dump meshes before/after merge for visual inspection
	OpenMesh::IO::write_mesh(src, "gyroid_equal_before_merge.obj");
	OpenMesh::IO::write_mesh(mesh, "gyroid_equal_after_merge.obj");

	int bndAfter = countBoundaryEdges(mesh);
	EXPECT_EQ(bndAfter, 0)
		<< "After mergePeriodBoundary, mesh should be closed (no boundary edges)";
	EXPECT_GT(mesh.n_vertices(), 0u);
	EXPECT_GT(mesh.n_faces(), 0u);
}

TEST(MergePeriodBoundary, GyroidTriAxisPeriod_NoBoundaryEdges) {
	// Unequal half-periods on three axes
	const Vec3d hp(0.5, 0.7, 0.3);
	xtpms::DefaultTriMesh src = makeGyroidMC(hp, 16);
	ASSERT_GT(src.n_faces(), 0u);

	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(hp);
	for (auto v_it = src.vertices_begin(); v_it != src.vertices_end(); ++v_it) {
		mesh.add_vertex(src.point(*v_it));
	}
	for (auto f_it = src.faces_begin(); f_it != src.faces_end(); ++f_it) {
		auto fv = src.cfv_iter(*f_it);
		int a = (*fv).idx();
		++fv;
		int b = (*fv).idx();
		++fv;
		int c = (*fv).idx();
		mesh.add_face(xtpms::PeriodicTriMesh::VertexHandle(a),
					  xtpms::PeriodicTriMesh::VertexHandle(b),
					  xtpms::PeriodicTriMesh::VertexHandle(c));
	}

	OpenMesh::IO::write_mesh(src, "gyroid_triaxis_before_merge.obj");

	xtpms::MergeBoundaryOptions opts;
	mesh.mergePeriodBoundary(opts);

	OpenMesh::IO::write_mesh(mesh, "gyroid_triaxis_after_merge.obj");

	int bndAfter = countBoundaryEdges(mesh);
	EXPECT_EQ(bndAfter, 0) << "Tri-axis periodic mesh should be closed after merge";
	EXPECT_GT(mesh.n_faces(), 0u);
}

TEST(MergePeriodBoundary, GyroidPeriodizeAndMerge_Closed) {
	// Full pipeline: Gyroid MC -> periodizeFrom -> mergePeriodBoundary
	// Feed MC Gyroid into periodizeFrom to mimic a real use case
	const Vec3d hp(0.5, 0.5, 0.5);
	xtpms::DefaultTriMesh src = makeGyroidMC(hp, 12);
	ASSERT_GT(src.n_faces(), 0u);

	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(hp);

	xtpms::PeriodizeOptions popt;
	popt.mcCellsPerAxis = 20;
	popt.mcVoxelDilateLayers = 3;
	mesh.periodizeFrom(src, popt);
	ASSERT_GT(mesh.n_faces(), 0u);

	xtpms::MergeBoundaryOptions mopt;
	mesh.mergePeriodBoundary(mopt);

	OpenMesh::IO::write_mesh(mesh, "gyroid_periodize_merge.obj");

	int bndAfter = countBoundaryEdges(mesh);
	EXPECT_EQ(bndAfter, 0) << "periodize + merge should produce a closed mesh";
	EXPECT_GT(mesh.n_faces(), 0u);
}

TEST(PeriodicMeshPeriodize, StlPeriodizeSymmetry) {
	namespace fs = std::filesystem;
	const fs::path stlPath(XTPMS_TEST_STL_PATH);
	if (!fs::exists(stlPath)) {
		GTEST_SKIP() << "STL not found: " << stlPath.string();
	}

	xtpms::DefaultTriMesh src;
	if (!OpenMesh::IO::read_mesh(src, stlPath.string())) {
		GTEST_FAIL() << "OpenMesh::IO::read_mesh failed: " << stlPath.string();
	}
	ASSERT_GT(src.n_vertices(), 0u);
	ASSERT_GT(src.n_faces(), 0u) << "STL has vertices but no faces";

	Vec3d mn{};
	Vec3d mx{};
	meshBBox(src, mn, mx);
	const double ex = static_cast<double>(mx[0]) - static_cast<double>(mn[0]);
	const double ey = static_cast<double>(mx[1]) - static_cast<double>(mn[1]);
	const double ez = static_cast<double>(mx[2]) - static_cast<double>(mn[2]);
	ASSERT_GT(ex, 0.0);
	ASSERT_GT(ey, 0.0);
	ASSERT_GT(ez, 0.0);

	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(Vec3d(0.5 * ex, 0.5 * ey, 0.5 * ez));

	xtpms::PeriodizeOptions opt;
	opt.bboxPaddingWorld = 0.0;
	opt.bboxPaddingFraction = 0.0;

	mesh.periodizeFrom(src, opt);

	ASSERT_GT(mesh.n_vertices(), 0u);

	const fs::path objPath = stlPath.parent_path() / (stlPath.stem().string() + ".periodized.obj");
	if (!OpenMesh::IO::write_mesh(mesh, objPath.string())) {
		GTEST_FAIL() << "OpenMesh::IO::write_mesh failed: " << objPath.string();
	}

	const Vec3d boxMin(opt.resolvedBBoxMin[0], opt.resolvedBBoxMin[1], opt.resolvedBBoxMin[2]);
	const Vec3d boxMax(opt.resolvedBBoxMax[0], opt.resolvedBBoxMax[1], opt.resolvedBBoxMax[2]);
	const double extent = std::max({ex, ey, ez});
	const double tol = std::max(1e-4, 1e-3 * extent);
	const std::array<double, 3> periodLen = {opt.resolvedBBoxMax[0] - opt.resolvedBBoxMin[0],
											 opt.resolvedBBoxMax[1] - opt.resolvedBBoxMin[1],
											 opt.resolvedBBoxMax[2] - opt.resolvedBBoxMin[2]};

	std::vector<xtpms::PeriodicTriMesh::VertexHandle> cand;
	cand.reserve(mesh.n_vertices());
	for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
		if (mesh.is_boundary(*v_it))
			cand.push_back(*v_it);
	}
	if (cand.empty()) {
		for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
			if (nearAnyFaceOfBox(mesh.point(*v_it), boxMin, boxMax, tol)) {
				cand.push_back(*v_it);
			}
		}
	}
	ASSERT_FALSE(cand.empty()) << "no boundary or box-face vertices to check periodic pairing";

	std::vector<Vec3d> pts;
	pts.reserve(cand.size());
	for (const auto& vh : cand) {
		pts.push_back(mesh.point(vh));
	}

	const double cell = 4.0 * tol;
	const double invCell = 1.0 / cell;
	std::unordered_map<Cell3, std::vector<int>, Cell3Hash> grid;
	buildSpatialGrid(pts, cell, grid);

	int missing = 0;
	for (int i = 0; i < static_cast<int>(cand.size()); ++i) {
		if (!findPartnerInCells(
				pts[static_cast<size_t>(i)], pts, grid, i, periodLen, tol, invCell)) {
			++missing;
		}
	}

	const double ratio = 1.0 - static_cast<double>(missing) / static_cast<double>(cand.size());
	EXPECT_GE(ratio, static_cast<double>(XTPMS_TEST_STL_MIN_PARTNER_RATIO))
		<< "periodic partners missing for " << missing << " / " << cand.size()
		<< " boundary/box-face vertices (obj: " << objPath.string() << ")";
}

// ──────────────────────────────────────────────────────────
// Delaunay remesh unit tests
// ──────────────────────────────────────────────────────────

xtpms::PeriodicTriMesh makeClosedTPMS(const Vec3d& hp, const xtpms::DefaultTriMesh& src) {
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(hp);
	for (auto v_it = src.vertices_begin(); v_it != src.vertices_end(); ++v_it)
		mesh.add_vertex(src.point(*v_it));
	for (auto f_it = src.faces_begin(); f_it != src.faces_end(); ++f_it) {
		auto fv = src.cfv_iter(*f_it);
		int a = (*fv).idx();
		++fv;
		int b = (*fv).idx();
		++fv;
		int c = (*fv).idx();
		mesh.add_face(xtpms::PeriodicTriMesh::VertexHandle(a),
					  xtpms::PeriodicTriMesh::VertexHandle(b),
					  xtpms::PeriodicTriMesh::VertexHandle(c));
	}
	xtpms::MergeBoundaryOptions mopt;
	mesh.mergePeriodBoundary(mopt);
	return mesh;
}

xtpms::PeriodicTriMesh loadPeriodicMeshLikeCli(const xtpms::DefaultTriMesh& src, const Vec3d& hp) {
	xtpms::DefaultTriMesh work = src;
	Vec3d bmin, bmax;
	meshBBox(work, bmin, bmax);

	double tol = 1e-4 * std::min({static_cast<double>(bmax[0] - bmin[0]),
								  static_cast<double>(bmax[1] - bmin[1]),
								  static_cast<double>(bmax[2] - bmin[2])});
	for (auto v = work.vertices_begin(); v != work.vertices_end(); ++v) {
		auto p = work.point(*v);
		for (int i = 0; i < 3; ++i) {
			if (std::abs(static_cast<double>(p[i] - bmin[i])) < tol)
				p[i] = bmin[i];
			else if (std::abs(static_cast<double>(p[i] - bmax[i])) < tol)
				p[i] = bmax[i];
		}
		work.set_point(*v, p);
	}

	for (auto v = work.vertices_begin(); v != work.vertices_end(); ++v) {
		auto p = work.point(*v);
		for (int i = 0; i < 3; ++i)
			p[i] -= bmin[i];
		work.set_point(*v, p);
	}

	xtpms::PeriodicTriMesh mesh;
	Vec3d bboxHp;
	for (int i = 0; i < 3; ++i)
		bboxHp[i] = (bmax[i] - bmin[i]) / static_cast<xtpms::DefaultTriMesh::Scalar>(2.0);
	mesh.setHalfPeriod(bboxHp);
	for (auto v = work.vertices_begin(); v != work.vertices_end(); ++v)
		mesh.add_vertex(work.point(*v));
	for (auto f = work.faces_begin(); f != work.faces_end(); ++f) {
		auto fv = work.cfv_iter(*f);
		int a = (*fv).idx();
		++fv;
		int b = (*fv).idx();
		++fv;
		int c = (*fv).idx();
		mesh.add_face(xtpms::PeriodicTriMesh::VertexHandle(a),
					  xtpms::PeriodicTriMesh::VertexHandle(b),
					  xtpms::PeriodicTriMesh::VertexHandle(c));
	}
	mesh.mergePeriodBoundary();
	for (auto v = mesh.vertices_begin(); v != mesh.vertices_end(); ++v) {
		auto p = mesh.point(*v);
		for (int i = 0; i < 3; ++i) {
			double bsize = static_cast<double>(bmax[i] - bmin[i]);
			double t = (bsize > 1e-15) ? static_cast<double>(p[i]) / bsize : 0.0;
			p[i] = static_cast<xtpms::DefaultTriMesh::Scalar>(t * 2.0 * static_cast<double>(hp[i]));
		}
		mesh.set_point(*v, p);
	}
	mesh.setHalfPeriod(hp);
	return mesh;
}

xtpms::PeriodicTriMesh makeClosedGyroid(const Vec3d& hp, int res = 16) {
	return makeClosedTPMS(hp, makeGyroidMC(hp, res));
}

xtpms::PeriodicTriMesh makeClosedSchwarzP(const Vec3d& hp, int res = 16) {
	return makeClosedTPMS(hp, makeSchwarzPMC(hp, res));
}

static void writeParallelepipedWireframe(const Eigen::Matrix3d& A, const std::string& path) {
	std::ofstream out(path);
	ASSERT_TRUE(static_cast<bool>(out)) << "cannot write " << path;
	out << "# parallelepiped cell edges for overlay\n";
	const Eigen::Vector3d o = Eigen::Vector3d::Zero();
	const Eigen::Vector3d a = A.col(0);
	const Eigen::Vector3d b = A.col(1);
	const Eigen::Vector3d c = A.col(2);
	const Eigen::Vector3d corners[8] = {o, a, b, a + b, c, a + c, b + c, a + b + c};
	for (const auto& p : corners)
		out << "v " << p[0] << " " << p[1] << " " << p[2] << "\n";
	const int edges[12][2] = {
		{1, 2}, {1, 3}, {2, 4}, {3, 4}, {5, 6}, {5, 7}, {6, 8}, {7, 8}, {1, 5}, {2, 6}, {3, 7}, {4, 8}};
	for (const auto& e : edges)
		out << "l " << e[0] << " " << e[1] << "\n";
}

TEST(PeriodicMesh, SampleSkewGyroidWritesObj) {
	// Same path as `xtpms sample -e gyroid --lattice ...`: MC + merge on the unit cube, then x=Aξ.
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedGyroid(hp, 24);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_GT(mesh.n_faces(), 0u);

	Eigen::Matrix3d A;
	A.col(0) = Eigen::Vector3d(2.0, 0.0, 0.0);
	A.col(1) = Eigen::Vector3d(0.8, 1.6, 0.0);
	A.col(2) = Eigen::Vector3d(0.3, 0.4, 1.8);
	mesh.setLattice(A);
	mesh.transformVertices(A);

	EXPECT_FALSE(mesh.isOrthogonalLattice());
	EXPECT_EQ(countBoundaryEdges(mesh), 0) << "affine map must keep the mesh closed";
	EXPECT_NEAR(mesh.latticeVolume(), std::abs(A.determinant()), 1e-12);

	const Vec3d wa = mesh.wrapVector(Vec3d(static_cast<xtpms::DefaultTriMesh::Scalar>(A(0, 0)),
										   static_cast<xtpms::DefaultTriMesh::Scalar>(A(1, 0)),
										   static_cast<xtpms::DefaultTriMesh::Scalar>(A(2, 0))));
	EXPECT_NEAR(static_cast<double>(wa.norm()), 0.0, 1e-9);

	const std::string splitPath = "skew_gyroid_split.obj";
	const std::string fusedPath = "skew_gyroid_fused.obj";
	const std::string cellPath = "skew_gyroid_cell.obj";
	ASSERT_TRUE(mesh.saveUnitCell(splitPath, /*split=*/true));
	ASSERT_TRUE(mesh.saveUnitCell(fusedPath, /*split=*/false));
	writeParallelepipedWireframe(A, cellPath);

	std::cout << "Wrote " << splitPath << " (split parallelepiped cell), " << fusedPath
			  << " (fused), " << cellPath << " (cell wireframe overlay)\n"
			  << "  nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " det(A)=" << A.determinant() << "\n";
}

static Eigen::Matrix3d sampleSkewLattice() {
	Eigen::Matrix3d A;
	A.col(0) = Eigen::Vector3d(2.0, 0.0, 0.0);
	A.col(1) = Eigen::Vector3d(0.8, 1.6, 0.0);
	A.col(2) = Eigen::Vector3d(0.3, 0.4, 1.8);
	return A;
}

static xtpms::PeriodicTriMesh makeSkewClosedGyroid(int res = 16) {
	auto mesh = makeClosedGyroid(Vec3d(0.5, 0.5, 0.5), res);
	mesh.setLattice(sampleSkewLattice());
	mesh.transformVertices(mesh.lattice());
	return mesh;
}

// Same sequence as loadPeriodicMesh when --lattice is given and the OBJ has a boundary.
static void mergeSkewSplitLikeCli(xtpms::PeriodicTriMesh& mesh, const Eigen::Matrix3d& A) {
	mesh.setLattice(A);
	mesh.transformVertices(mesh.latticeInv());
	mesh.setHalfPeriod(Vec3d(0.5, 0.5, 0.5));
	mesh.mergePeriodBoundary();
	mesh.setLattice(A);
	mesh.transformVertices(A);
}

TEST(PeriodicMesh, MergeSkewSplitUnitCell) {
	const Vec3d hp(0.5, 0.5, 0.5);
	const Eigen::Matrix3d A = sampleSkewLattice();

	auto cube = makeClosedGyroid(hp, 24);
	ASSERT_EQ(countBoundaryEdges(cube), 0);
	cube.splitUnitCell();
	ASSERT_GT(countBoundaryEdges(cube), 0);
	cube.mergePeriodBoundary();
	EXPECT_EQ(countBoundaryEdges(cube), 0) << "orthogonal split+merge control";

	auto closed = makeClosedGyroid(hp, 24);
	closed.setLattice(A);
	closed.transformVertices(A);
	ASSERT_EQ(countBoundaryEdges(closed), 0);

	xtpms::PeriodicTriMesh split = closed;
	split.splitUnitCell();
	ASSERT_GT(countBoundaryEdges(split), 0) << "split unit cell should have boundary";

	mergeSkewSplitLikeCli(split, A);
	EXPECT_EQ(countBoundaryEdges(split), 0)
		<< "merge after A^{-1} should close the skew split cell";
	EXPECT_GT(split.n_faces(), 0u);
	EXPECT_FALSE(split.isOrthogonalLattice());

	const std::string splitPath = "skew_gyroid_split_roundtrip.obj";
	ASSERT_TRUE(closed.saveUnitCell(splitPath, /*split=*/true));

	xtpms::PeriodicTriMesh loaded;
	ASSERT_TRUE(OpenMesh::IO::read_mesh(loaded, splitPath));
	ASSERT_GT(countBoundaryEdges(loaded), 0);
	mergeSkewSplitLikeCli(loaded, A);
	EXPECT_EQ(countBoundaryEdges(loaded), 0) << "OBJ roundtrip + merge should stay closed";
}

TEST(SymmetryPatch, RebuildClosesPeriodicSeam) {
	const Vec3d hp(0.5, 0.5, 0.5);
	// Schwarz P has the mirror symmetry.  The gyroid does not: its nodes sit on the
	// mirror planes, and forcing the symmetry pinches those vertices.  Both must come
	// back closed, and a displacement must vanish on the mirror plane and the periodic faces.
	for (int which = 0; which < 2; ++which) {
		auto mesh = which == 0 ? makeClosedSchwarzP(hp, 16) : makeClosedGyroid(hp, 16);
		ASSERT_EQ(countBoundaryEdges(mesh), 0);
		ASSERT_TRUE(mesh.isOrthogonalLattice());

		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		sym.rebuild(mesh);

		EXPECT_EQ(countBoundaryEdges(mesh), 0)
			<< "mirroring the octant must leave a closed periodic cell";
		EXPECT_GT(sym.octantVertices(), 0);
		EXPECT_GT(mesh.n_faces(), 0u);
		EXPECT_TRUE(mesh.isOrthogonalLattice());

		std::vector<Eigen::Vector3d> field(mesh.n_vertices(), Eigen::Vector3d(1.0, 0.0, 0.0));
		sym.project(field);
		int constrained = 0;
		for (auto vh : mesh.vertices()) {
			const double x = static_cast<double>(xtpms::toEig(mesh.point(vh))[0]);
			const bool onPlane = std::abs(x - 0.5) < 1e-4 || x < 1e-4 || x > 1.0 - 1e-4;
			if (!onPlane)
				continue;
			++constrained;
			EXPECT_NEAR(field[static_cast<std::size_t>(vh.idx())][0], 0.0, 1e-9);
		}
		EXPECT_GT(constrained, 0);
	}
}

namespace {

double enclosedVolume(const xtpms::PeriodicTriMesh& mesh) {
	double vol = 0.0;
	for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
		Eigen::Vector3d p[3];
		int k = 0;
		for (auto vh : mesh.fv_range(*fit))
			p[k++] = xtpms::toEig(mesh.point(vh));
		const Eigen::Vector3d b = xtpms::toEig(mesh.wrapVector(xtpms::toOM(p[1] - p[0])));
		const Eigen::Vector3d c = xtpms::toEig(mesh.wrapVector(xtpms::toOM(p[2] - p[0])));
		vol += p[0].dot(b.cross(c)) / 6.0;
	}
	return vol;
}

int eulerChi(const xtpms::PeriodicTriMesh& mesh) {
	return static_cast<int>(mesh.n_vertices()) - static_cast<int>(mesh.n_edges()) +
		   static_cast<int>(mesh.n_faces());
}

xtpms::PeriodicTriMesh makeClosedAxisCylinders(const Vec3d& hp, double radius, int res) {
	const double Lx = 2.0 * static_cast<double>(hp[0]);
	const double Ly = 2.0 * static_cast<double>(hp[1]);
	const double Lz = 2.0 * static_cast<double>(hp[2]);
	const double r2 = radius * radius;
	auto src = makeTPMSMC(
		hp,
		[=](double x, double y, double z) {
			const double dx = x - 0.5 * Lx, dy = y - 0.5 * Ly, dz = z - 0.5 * Lz;
			const double cx = dy * dy + dz * dz;
			const double cy = dx * dx + dz * dz;
			const double cz = dx * dx + dy * dy;
			return std::min(cx, std::min(cy, cz)) - r2;
		},
		res);
	return makeClosedTPMS(hp, src);
}

double meanAbsSchwarzP(const xtpms::PeriodicTriMesh& mesh) {
	const double L = 2.0 * static_cast<double>(mesh.halfPeriod()[0]);
	double acc = 0.0;
	int n = 0;
	for (auto vh : mesh.vertices()) {
		const Eigen::Vector3d p = xtpms::toEig(mesh.point(vh));
		const double f = std::cos(2.0 * M_PI * p[0] / L) + std::cos(2.0 * M_PI * p[1] / L) +
						 std::cos(2.0 * M_PI * p[2] / L);
		acc += std::abs(f);
		++n;
	}
	return n > 0 ? acc / n : 0.0;
}

double meanAbsH(const xtpms::PeriodicTriMesh& mesh) {
	auto geom = xtpms::computeVertexGeometry(mesh);
	double acc = 0.0;
	const int n = static_cast<int>(mesh.n_vertices());
	for (int i = 0; i < n; ++i)
		acc += std::abs(geom.vrings[static_cast<std::size_t>(i)].H);
	return n > 0 ? acc / n : 0.0;
}

double medianAbsH(const xtpms::PeriodicTriMesh& mesh) {
	auto geom = xtpms::computeVertexGeometry(mesh);
	std::vector<double> h;
	h.reserve(mesh.n_vertices());
	for (std::size_t i = 0; i < mesh.n_vertices(); ++i)
		h.push_back(std::abs(geom.vrings[i].H));
	if (h.empty())
		return 0.0;
	const std::size_t mid = h.size() / 2;
	std::nth_element(h.begin(), h.begin() + static_cast<std::ptrdiff_t>(mid), h.end());
	return h[mid];
}

double meshArea(const xtpms::PeriodicTriMesh& mesh) {
	double area = 0.0;
	for (auto fh : mesh.faces()) {
		Eigen::Vector3d p[3];
		int k = 0;
		for (auto vh : mesh.fv_range(fh))
			p[k++] = xtpms::toEig(mesh.point(vh));
		area += 0.5 * (p[1] - p[0]).cross(p[2] - p[0]).norm();
	}
	return area;
}

double meshApac(xtpms::PeriodicTriMesh mesh) {
	if (mesh.n_faces() == 0 || countBoundaryEdges(mesh) > 0)
		return std::numeric_limits<double>::quiet_NaN();
	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d u;
	const Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, u);
	if (kA.hasNaN() || kA.isZero(0.0))
		return std::numeric_limits<double>::quiet_NaN();
	return kA.trace() / 3.0;
}

// Symmetric Hausdorff on vertex samples vs opposite face soup (periodic wrap).
double hausdorffVertToFaces(const xtpms::PeriodicTriMesh& a, const xtpms::PeriodicTriMesh& b) {
	double maxD = 0.0;
	std::vector<Eigen::Vector3d> tris;
	tris.reserve(b.n_faces() * 3);
	for (auto fh : b.faces()) {
		for (auto vh : b.fv_range(fh))
			tris.push_back(xtpms::toEig(b.point(vh)));
	}
	auto pointTriDist = [&](const Eigen::Vector3d& q, const Eigen::Vector3d& a0,
							const Eigen::Vector3d& a1, const Eigen::Vector3d& a2) {
		const Eigen::Vector3d w0 = xtpms::toEig(a.wrapVector(xtpms::toOM(a0 - q)));
		const Eigen::Vector3d w1 = xtpms::toEig(a.wrapVector(xtpms::toOM(a1 - q)));
		const Eigen::Vector3d w2 = xtpms::toEig(a.wrapVector(xtpms::toOM(a2 - q)));
		const Eigen::Vector3d e0 = w1 - w0, e1 = w2 - w0, v0 = -w0;
		const double d00 = e0.dot(e0), d01 = e0.dot(e1), d11 = e1.dot(e1);
		const double d20 = v0.dot(e0), d21 = v0.dot(e1);
		const double inv = 1.0 / (d00 * d11 - d01 * d01 + 1e-30);
		double v = (d11 * d20 - d01 * d21) * inv;
		double w = (d00 * d21 - d01 * d20) * inv;
		double u = 1.0 - v - w;
		if (u < 0 || v < 0 || w < 0) {
			auto edge = [](const Eigen::Vector3d& p, const Eigen::Vector3d& r) {
				const double t = std::clamp(p.dot(r) / (r.dot(r) + 1e-30), 0.0, 1.0);
				return (p - t * r).norm();
			};
			return std::min({edge(w0, w1 - w0), edge(w1, w2 - w1), edge(w2, w0 - w2)});
		}
		return (u * w0 + v * w1 + w * w2).norm();
	};
	for (auto vh : a.vertices()) {
		const Eigen::Vector3d q = xtpms::toEig(a.point(vh));
		double best = 1e9;
		for (std::size_t i = 0; i + 2 < tris.size(); i += 3)
			best = std::min(best, pointTriDist(q, tris[i], tris[i + 1], tris[i + 2]));
		maxD = std::max(maxD, best);
	}
	return maxD;
}

double hausdorffSym(const xtpms::PeriodicTriMesh& a, const xtpms::PeriodicTriMesh& b) {
	return std::max(hausdorffVertToFaces(a, b), hausdorffVertToFaces(b, a));
}

} // namespace

TEST(SymmetryPatch, RemeshRebuildStageProbe) {
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedAxisCylinders(hp, 0.34, 24);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_EQ(eulerChi(mesh), -4);

	// Warm start: one 1/8 rebuild so geometry matches the AAC loop's symmetric cell.
	{
		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		sym.rebuild(mesh);
	}
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_EQ(eulerChi(mesh), -4);

	const xtpms::PeriodicTriMesh preRemesh = mesh;
	double edgeSum = 0.0;
	int edgeCount = 0;
	for (auto eh : mesh.edges()) {
		auto he = mesh.halfedge_handle(eh, 0);
		edgeSum += mesh.wrapVector(mesh.point(mesh.to_vertex_handle(he)) -
								   mesh.point(mesh.from_vertex_handle(he)))
					   .norm();
		++edgeCount;
	}
	const double avgEdge = edgeCount > 0 ? edgeSum / edgeCount : 0.05;

	struct Row {
		const char* name;
		double apac, vol, area, meanH, haus;
		int chi, bnd, nv, nf;
	};
	std::vector<Row> rows;

	auto push = [&](const char* name, const xtpms::PeriodicTriMesh& m) {
		Row r;
		r.name = name;
		r.apac = meshApac(m);
		r.vol = enclosedVolume(m);
		r.area = meshArea(m);
		r.meanH = meanAbsH(m);
		r.haus = hausdorffSym(m, preRemesh);
		r.chi = eulerChi(m);
		r.bnd = countBoundaryEdges(m);
		r.nv = static_cast<int>(m.n_vertices());
		r.nf = static_cast<int>(m.n_faces());
		rows.push_back(r);
		std::cout << std::setprecision(8) << "[stage] " << name << " apac=" << r.apac
				  << " V=" << r.vol << " A=" << r.area << " chi=" << r.chi << " bnd=" << r.bnd
				  << " mean|H|=" << r.meanH << " Haus=" << r.haus << " nv=" << r.nv
				  << " nf=" << r.nf << "\n";
	};

	push("1_before_remesh", mesh);
	std::cout << "[stage] before_remesh mirrorCross="
			  << xtpms::countOrthoMirrorCrossEdges(mesh, 0, 1e-5) << "\n";

	xtpms::RemeshOptions ro;
	ro.outerIter = 1;
	ro.innerIter = 5;
	ro.adaptiveEps = 0.0;
	ro.targetLength = avgEdge;
	ro.minLength = avgEdge / 4.0;
	ro.lockOrthoSymPlanes = true;
	ro.orthoSymMode = 0;
	ASSERT_TRUE(xtpms::delaunayRemesh(mesh, ro));
	std::cout << "[stage] after_remesh mirrorCross="
			  << xtpms::countOrthoMirrorCrossEdges(mesh, 0, 1e-5) << "\n";
	const bool remeshOpened = countBoundaryEdges(mesh) > 0;
	push("2_after_remesh_raw", mesh);

	if (remeshOpened) {
		mesh.mergePeriodBoundary();
		push("2b_after_remesh_merge", mesh);
	}

	xtpms::PeriodicTriMesh afterRemesh = mesh;

	// Surgery on a copy so we can also measure remesh→rebuild without surgery.
	xtpms::PeriodicTriMesh withSurgery = mesh;
	xtpms::SurgeryOptions so;
	so.surgeryType = 2;
	so.singularityTol = 25.0;
	const bool didSurgery = withSurgery.surgery(so);
	if (didSurgery) {
		withSurgery.garbage_collection();
		withSurgery.removeNonPeriodicIslands();
		withSurgery.keepLargestComponent();
		push("3_after_surgery", withSurgery);
	} else {
		std::cout << "[stage] 3_after_surgery skipped (surgery returned false)\n";
	}

	// 4–6 on remesh-only path (no surgery): domain cut + 8-fold rebuild.
	{
		xtpms::PeriodicTriMesh m = afterRemesh;
		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		xtpms::SymRebuildStats st;
		sym.rebuild(m, &st);
		std::cout << std::setprecision(8) << "[stage] rebuild_stats domainA=" << st.domainArea
				  << " orbitA=" << st.orbitAreaBeforeWeld << " weldedA=" << st.weldedArea
				  << " finalA=" << st.finalArea << " domainF=" << st.domainFaces
				  << " orbitF=" << st.orbitFaces << " weldedF=" << st.weldedFaces
				  << " finalF=" << st.finalFaces << " rejected=" << st.rejected
				  << " bnd=" << st.boundaryEdges << " chi=" << st.chi
				  << " 8*domainA=" << (8.0 * st.domainArea) << "\n";
		if (st.domainMesh.n_faces() > 0) {
			const double dA = meshArea(st.domainMesh);
			std::cout << "[stage] 4_domain_mesh A=" << dA << " nf=" << st.domainMesh.n_faces()
					  << " bnd=" << countBoundaryEdges(st.domainMesh)
					  << " (AAC N/A on open patch)\n";
		}
		push("5_after_8fold_rebuild", m);
		{
			double minAng = 180.0, maxAsp = 0.0;
			int skinny15 = 0, n = 0;
			for (auto fh : m.faces()) {
				Eigen::Vector3d p[3];
				int k = 0;
				for (auto vh : m.fv_range(fh))
					p[k++] = xtpms::toEig(m.point(vh));
				const double e01 = (p[1] - p[0]).norm();
				const double e12 = (p[2] - p[1]).norm();
				const double e20 = (p[0] - p[2]).norm();
				const double longest = std::max({e01, e12, e20});
				const double shortest = std::min({e01, e12, e20});
				if (longest < 1e-15)
					continue;
				maxAsp = std::max(maxAsp, longest / std::max(shortest, 1e-15));
				auto ang = [&](int i) {
					const Eigen::Vector3d u = p[(i + 1) % 3] - p[i];
					const Eigen::Vector3d v = p[(i + 2) % 3] - p[i];
					const double c =
						std::clamp(u.dot(v) / (u.norm() * v.norm() + 1e-30), -1.0, 1.0);
					return std::acos(c) * 180.0 / M_PI;
				};
				const double aMin = std::min({ang(0), ang(1), ang(2)});
				minAng = std::min(minAng, aMin);
				if (aMin < 15.0)
					++skinny15;
				++n;
			}
			std::cout << "[stage] 5_quality n=" << n << " minAngle=" << minAng
					  << " skinny<15=" << skinny15 << " maxAspect=" << maxAsp
					  << " median|H|=" << medianAbsH(m) << "\n";
		}
		// Second rebuild of the already-symmetric cell (no remesh) — does cut/orbit of a
		// symmetry-rebuilt mesh restore a sane AAC?
		{
			xtpms::SymmetryPatch sym2;
			sym2.mode = xtpms::OrthoSymmetryMode::Eighth;
			sym2.rebuild(m);
			push("5b_second_rebuild", m);
		}
		push("6_final_for_ADC", m);
	}

	// Same rebuild after surgery, if surgery ran.
	if (didSurgery) {
		xtpms::PeriodicTriMesh m = withSurgery;
		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		xtpms::SymRebuildStats st;
		sym.rebuild(m, &st);
		std::cout << std::setprecision(8) << "[stage] surgery_rebuild_stats domainA=" << st.domainArea
				  << " orbitA=" << st.orbitAreaBeforeWeld << " weldedA=" << st.weldedArea
				  << " finalA=" << st.finalArea << " 8*domainA=" << (8.0 * st.domainArea)
				  << " chi=" << st.chi << " bnd=" << st.boundaryEdges << "\n";
		push("5s_after_surgery_rebuild", m);
	}

	ASSERT_FALSE(rows.empty());
	const double a0 = rows[0].apac;
	const double v0 = rows[0].vol;
	const double A0 = rows[0].area;
	std::cout << "[stage] baseline apac=" << a0 << " V=" << v0 << " A=" << A0 << "\n";
	for (std::size_t i = 1; i < rows.size(); ++i) {
		const auto& r = rows[i];
		const bool apacJump =
			std::isfinite(a0) && std::isfinite(r.apac) && std::abs(r.apac - a0) > 0.15;
		const bool volJump = std::abs(std::abs(r.vol) - std::abs(v0)) > 0.05 * std::abs(v0);
		const bool areaJump = std::abs(r.area - A0) > 0.15 * A0;
		if (apacJump || volJump || areaJump) {
			std::cout << "[stage] JUMP at " << r.name << " d_apac=" << (r.apac - a0)
					  << " d_V=" << (r.vol - v0) << " d_A=" << (r.area - A0) << "\n";
		}
	}
}

TEST(SymmetryPatch, AxisCylindersFlowTowardSchwarzP) {
	const Vec3d hp(0.5, 0.5, 0.5);
	const int res = 24;
	auto reference = makeClosedSchwarzP(hp, res);
	ASSERT_EQ(countBoundaryEdges(reference), 0);
	const double pVol = enclosedVolume(reference);
	const double pPhi = meanAbsSchwarzP(reference);
	const double pH = meanAbsH(reference);
	double pApac = 0.0;
	{
		auto geom = xtpms::computeVertexGeometry(reference);
		Eigen::MatrixX3d u;
		pApac = xtpms::solveAsymptoticConductivity(reference, geom, u).trace() / 3.0;
	}
	std::cout << "[cyl] reference P: chi=" << eulerChi(reference) << " V=" << pVol
			  << " APAC=" << pApac << " mean|phi|=" << pPhi << " mean|H|=" << pH << "\n";

	double bestR = 0.22, bestGap = 1e9;
	for (double r = 0.16; r <= 0.34; r += 0.02) {
		auto trial = makeClosedAxisCylinders(hp, r, 16);
		if (countBoundaryEdges(trial) != 0 || eulerChi(trial) != -4)
			continue;
		const double gap = std::abs(std::abs(enclosedVolume(trial)) - std::abs(pVol));
		std::cout << "[cyl] r=" << r << " V=" << enclosedVolume(trial) << " chi=" << eulerChi(trial)
				  << "\n";
		if (gap < bestGap) {
			bestGap = gap;
			bestR = r;
		}
	}

	auto mesh = makeClosedAxisCylinders(hp, bestR, res);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_EQ(eulerChi(mesh), -4) << "three axis cylinders must have the P-surface topology";
	const double v0 = enclosedVolume(mesh);
	const double phi0 = meanAbsSchwarzP(mesh);
	const double h0 = meanAbsH(mesh);
	double apac0 = 0.0;
	{
		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d u;
		apac0 = xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
	}
	std::cout << "[cyl] seed r=" << bestR << " V=" << v0 << " APAC=" << apac0
			  << " mean|phi|=" << phi0 << " mean|H|=" << h0 << " nv=" << mesh.n_vertices()
			  << "\n";

	const std::filesystem::path dir =
		std::filesystem::path(R"(c:\Users\zhangdi\source\repos\xtm\xtpms\artifacts\symmetry\cylinders_to_p)");
	std::filesystem::create_directories(dir);
	mesh.saveUnitCell((dir / "seed.obj").string(), /*split=*/true);
	reference.saveUnitCell((dir / "reference_p.obj").string(), /*split=*/true);

	double edgeSum = 0.0;
	int edgeCount = 0;
	for (auto eh : mesh.edges()) {
		auto he = mesh.halfedge_handle(eh, 0);
		edgeSum += mesh.wrapVector(mesh.point(mesh.to_vertex_handle(he)) -
								   mesh.point(mesh.from_vertex_handle(he)))
					   .norm();
		++edgeCount;
	}
	const double avgEdge = edgeCount > 0 ? edgeSum / edgeCount : 0.05;
	std::cout << "[cyl] remesh target edge " << avgEdge << "\n";

	auto triQuality = [](const xtpms::PeriodicTriMesh& m, const char* tag) {
		double minAng = 180.0, sumMin = 0.0, maxAspect = 0.0, sumAspect = 0.0;
		int n = 0, skinny30 = 0, skinny15 = 0;
		for (auto fh : m.faces()) {
			Eigen::Vector3d p[3];
			int k = 0;
			for (auto vh : m.fv_range(fh))
				p[k++] = xtpms::toEig(m.point(vh));
			const double e01 = (p[1] - p[0]).norm();
			const double e12 = (p[2] - p[1]).norm();
			const double e20 = (p[0] - p[2]).norm();
			const double longest = std::max({e01, e12, e20});
			const double shortest = std::min({e01, e12, e20});
			const double area = 0.5 * (p[1] - p[0]).cross(p[2] - p[0]).norm();
			if (longest < 1e-15 || area < 1e-18)
				continue;
			const double aspect = longest / std::max(shortest, 1e-15);
			auto ang = [&](int i) {
				const Eigen::Vector3d u = p[(i + 1) % 3] - p[i];
				const Eigen::Vector3d v = p[(i + 2) % 3] - p[i];
				const double c =
					std::clamp(u.dot(v) / (u.norm() * v.norm() + 1e-30), -1.0, 1.0);
				return std::acos(c) * 180.0 / M_PI;
			};
			const double aMin = std::min({ang(0), ang(1), ang(2)});
			minAng = std::min(minAng, aMin);
			sumMin += aMin;
			maxAspect = std::max(maxAspect, aspect);
			sumAspect += aspect;
			++n;
			if (aMin < 30.0)
				++skinny30;
			if (aMin < 15.0)
				++skinny15;
		}
		std::cout << "[cyl] quality[" << tag << "]: n=" << n << " minAngle=" << minAng
				  << " meanMinAngle=" << (n ? sumMin / n : 0.0) << " skinny<30=" << skinny30
				  << " skinny<15=" << skinny15 << " maxAspect=" << maxAspect
				  << " meanAspect=" << (n ? sumAspect / n : 0.0) << "\n";
	};
	triQuality(mesh, "seed");

	// AAC is the conductivity objective (apac = trace(kA)/3).  Do not switch the step
	// over to mean-curvature flow.
	xtpmsSetEnv("XTPMS_MCF_ONLY", "");
	xtpmsSetEnv("XTPMS_MCF_VOLUME", "");
	xtpmsSetEnv("XTPMS_MCF_VOL_TARGET", "");

	xtpms::TailorADCOptions opts;
	opts.objectiveType = "apac";
	opts.symmetryOrtho = true;
	opts.symmetryMode = xtpms::OrthoSymmetryMode::Eighth; // 1/8; Cubic48 tested separately
	// Remesh on.  Surgery every step after remesh spikes non-physical apac (~1.06) and can
	// hang in curvature loops on slivers; keep surgery available but start later / rarer.
	opts.enableRemesh = true;
	opts.remeshInterval = 5;
	opts.enableSurgery = true;
	opts.surgeryInterval = 10;
	opts.surgeryStartIter = 10;
	// 80 iters stops ~0.665 while still climbing (~6e-5/iter); allow reaching ~2/3.
	opts.maxIter = 200;
	opts.convergeTol = 1e-5;
	opts.remeshOpts.outerIter = 1;
	opts.remeshOpts.innerIter = 5;
	opts.remeshOpts.adaptiveEps = 0.0;
	opts.remeshOpts.targetLength = avgEdge;
	opts.remeshOpts.minLength = avgEdge / 4.0;
	opts.remeshOpts.failureDumpDir = dir.string();
	opts.maxStep = 0.05;
	opts.mcfWeight = 0.1;
	opts.preconditionStrength = 1.0;
	opts.outputDir = dir.string();
	opts.saveInterval = 20;
	opts.nfLimit = 200000;

	xtpms::tailorADC(mesh, opts);

	EXPECT_EQ(countBoundaryEdges(mesh), 0);
	EXPECT_EQ(eulerChi(mesh), -4);
	const double v1 = enclosedVolume(mesh);
	const double phi1 = meanAbsSchwarzP(mesh);
	const double h1 = meanAbsH(mesh);
	double apac1 = 0.0;
	{
		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d u;
		apac1 = xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
	}
	std::cout << "[cyl] after: V=" << v1 << " APAC=" << apac1 << " (seed " << apac0
			  << ") mean|phi|=" << phi1
			  << " (P " << pPhi << ") mean|H|=" << h1 << " (P " << pH
			  << ") nv=" << mesh.n_vertices() << "\n";
	mesh.saveUnitCell((dir / "result_remesh.obj").string(), /*split=*/true);
	mesh.saveUnitCell((dir / "final.obj").string(), /*split=*/true);
	triQuality(mesh, "remesh-on-final");
	{
		xtpms::PeriodicTriMesh noremesh;
		const auto noremeshPath = dir / "result_noremesh.obj";
		if (std::filesystem::exists(noremeshPath) &&
			OpenMesh::IO::read_mesh(noremesh, noremeshPath.string())) {
			noremesh.setHalfPeriod(hp);
			triQuality(noremesh, "remesh-off-result");
		}
	}

	// Characterization: remesh-on is unstable vs remesh-off; keep closed topology.
	EXPECT_EQ(countBoundaryEdges(mesh), 0);
	EXPECT_EQ(eulerChi(mesh), -4);
	std::cout << "[cyl] remesh-on vs P: apac_err=" << std::abs(apac1 - pApac)
			  << " phi_ratio=" << (phi0 > 0 ? phi1 / phi0 : 0.0) << "\n";
}

TEST(SymmetryPatch, Cubic48AxisCylindersFlowTowardSchwarzP) {
	const Vec3d hp(0.5, 0.5, 0.5);
	const int res = 24;
	auto reference = makeClosedSchwarzP(hp, res);
	double pApac = 0.0, pPhi = 0.0;
	{
		auto geom = xtpms::computeVertexGeometry(reference);
		Eigen::MatrixX3d u;
		pApac = xtpms::solveAsymptoticConductivity(reference, geom, u).trace() / 3.0;
		pPhi = meanAbsSchwarzP(reference);
	}
	auto mesh = makeClosedAxisCylinders(hp, 0.34, res);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_EQ(eulerChi(mesh), -4);
	const double phi0 = meanAbsSchwarzP(mesh);
	double apac0 = 0.0;
	{
		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d u;
		apac0 = xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
	}
	std::cout << "[cubic] seed APAC=" << apac0 << " mean|phi|=" << phi0 << " (P APAC=" << pApac
			  << ")\n";

	const std::filesystem::path dir = std::filesystem::path(
		R"(c:\Users\zhangdi\source\repos\xtm\xtpms\artifacts\symmetry\cylinders_to_p_cubic)");
	std::filesystem::create_directories(dir);
	mesh.saveUnitCell((dir / "seed.obj").string(), /*split=*/true);

	double edgeSum = 0.0;
	int edgeCount = 0;
	for (auto eh : mesh.edges()) {
		auto he = mesh.halfedge_handle(eh, 0);
		edgeSum += mesh.wrapVector(mesh.point(mesh.to_vertex_handle(he)) -
								   mesh.point(mesh.from_vertex_handle(he)))
					   .norm();
		++edgeCount;
	}
	const double avgEdge = edgeCount > 0 ? edgeSum / edgeCount : 0.05;

	xtpmsSetEnv("XTPMS_MCF_ONLY", "");
	xtpmsSetEnv("XTPMS_MCF_VOLUME", "");
	xtpmsSetEnv("XTPMS_MCF_VOL_TARGET", "");

	xtpms::TailorADCOptions opts;
	opts.objectiveType = "apac";
	opts.symmetryOrtho = true;
	opts.symmetryMode = xtpms::OrthoSymmetryMode::Cubic48;
	opts.enableRemesh = true;
	opts.remeshInterval = 5;
	opts.enableSurgery = true;
	opts.surgeryInterval = 10;
	opts.surgeryStartIter = 10;
	opts.maxIter = 200;
	opts.convergeTol = 1e-5;
	opts.remeshOpts.outerIter = 1;
	opts.remeshOpts.innerIter = 5;
	opts.remeshOpts.adaptiveEps = 0.0;
	opts.remeshOpts.targetLength = avgEdge;
	opts.remeshOpts.minLength = avgEdge / 4.0;
	opts.remeshOpts.failureDumpDir = dir.string();
	opts.maxStep = 0.05;
	opts.mcfWeight = 0.1;
	opts.preconditionStrength = 1.0;
	opts.outputDir = dir.string();
	opts.saveInterval = 20;
	opts.nfLimit = 200000;

	xtpms::tailorADC(mesh, opts);

	EXPECT_EQ(countBoundaryEdges(mesh), 0);
	EXPECT_EQ(eulerChi(mesh), -4);
	double apac1 = 0.0;
	const double phi1 = meanAbsSchwarzP(mesh);
	{
		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d u;
		apac1 = xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
	}
	std::cout << "[cubic] after: APAC=" << apac1 << " (seed " << apac0 << ") mean|phi|=" << phi1
			  << " (P " << pPhi << ") nv=" << mesh.n_vertices() << "\n";
	mesh.saveUnitCell((dir / "result_cubic.obj").string(), /*split=*/true);
	mesh.saveUnitCell((dir / "final.obj").string(), /*split=*/true);

	// Compare with 1/8 remesh-on result if present (unsplit OBJ; split files break periodize).
	const auto eighthPath = std::filesystem::path(
		R"(c:\Users\zhangdi\source\repos\xtm\xtpms\artifacts\symmetry\cylinders_to_p\final.obj)");
	if (std::filesystem::exists(eighthPath)) {
		xtpms::PeriodicTriMesh eighth;
		if (OpenMesh::IO::read_mesh(eighth, eighthPath.string())) {
			eighth.setHalfPeriod(hp);
			if (countBoundaryEdges(eighth) == 0 && eulerChi(eighth) == -4) {
				auto geom = xtpms::computeVertexGeometry(eighth);
				Eigen::MatrixX3d u;
				const double apac8 =
					xtpms::solveAsymptoticConductivity(eighth, geom, u).trace() / 3.0;
				std::cout << "[cubic] vs eighth remesh-on APAC=" << apac8
						  << " delta=" << (apac1 - apac8) << "\n";
			} else {
				std::cout << "[cubic] eighth final.obj not closed; skip APAC compare\n";
			}
		}
	}
	std::cout << "[cubic] Oh/48 final APAC=" << apac1 << " (P " << pApac << ")\n";
}

// Why does symmetry stall AAC at ~0.665 while no-sym reaches ~0.6666?
TEST(SymmetryPatch, SymmetryAacGapDiagnosis) {
	const Vec3d hp(0.5, 0.5, 0.5);
	const int res = 24;
	xtpmsSetEnv("XTPMS_MCF_ONLY", "");
	xtpmsSetEnv("XTPMS_MCF_VOLUME", "");
	xtpmsSetEnv("XTPMS_MCF_VOL_TARGET", "");
	xtpmsSetEnv("XTPMS_NO_SYM_PLANE_LOCK", "");

	auto seed0 = makeClosedAxisCylinders(hp, 0.34, res);
	ASSERT_EQ(countBoundaryEdges(seed0), 0);
	double edgeSum = 0.0;
	int edgeCount = 0;
	for (auto eh : seed0.edges()) {
		auto he = seed0.halfedge_handle(eh, 0);
		edgeSum += seed0.wrapVector(seed0.point(seed0.to_vertex_handle(he)) -
									 seed0.point(seed0.from_vertex_handle(he)))
					   .norm();
		++edgeCount;
	}
	const double avgEdge = edgeCount > 0 ? edgeSum / edgeCount : 0.05;
	std::cout << std::setprecision(10) << "[gap] seed avgEdge=" << avgEdge
			  << " nv=" << seed0.n_vertices() << " nf=" << seed0.n_faces()
			  << " AAC=trace(kA)/3  convergeTol=1e-3 histSize=50 maxIter=80"
			  << " remeshInterval=5 surgeryInterval=10 surgeryStart=10"
			  << " maxStep=0.05 mcfWeight=0.1  (no volume Lagrange; MCF_ONLY off)\n";

	auto meshApacKA = [&](xtpms::PeriodicTriMesh& m, Eigen::Matrix3d* kOut = nullptr) {
		auto geom = xtpms::computeVertexGeometry(m);
		Eigen::MatrixX3d u;
		const Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(m, geom, u);
		if (kOut)
			*kOut = kA;
		return kA.trace() / 3.0;
	};

	auto makeOpts = [&](bool sym, xtpms::OrthoSymmetryMode mode, const std::string& dir,
						bool remesh, int maxIter, double convergeTol) {
		xtpms::TailorADCOptions opts;
		opts.objectiveType = "apac";
		opts.symmetryOrtho = sym;
		opts.symmetryMode = mode;
		opts.enableRemesh = remesh;
		opts.remeshInterval = 5;
		opts.enableSurgery = true;
		opts.surgeryInterval = 10;
		opts.surgeryStartIter = 10;
		opts.maxIter = maxIter;
		opts.convergeTol = convergeTol;
		opts.stepTol = 1e-3;
		opts.maxStep = 0.05;
		opts.mcfWeight = 0.1;
		opts.preconditionStrength = 1.0;
		opts.nfLimit = 200000;
		opts.remeshOpts.outerIter = 1;
		opts.remeshOpts.innerIter = 5;
		opts.remeshOpts.adaptiveEps = 0.0;
		opts.remeshOpts.targetLength = avgEdge;
		opts.remeshOpts.minLength = avgEdge / 4.0;
		opts.outputDir = dir;
		opts.saveInterval = 40;
		opts.remeshOpts.failureDumpDir = dir;
		return opts;
	};

	auto runOne = [&](const char* tag, bool sym, xtpms::OrthoSymmetryMode mode, bool remesh,
					  int maxIter = 80, double convergeTol = 1e-3) {
		auto mesh = makeClosedAxisCylinders(hp, 0.34, res);
		const std::filesystem::path dir = std::filesystem::path(
			R"(c:\Users\zhangdi\source\repos\xtm\xtpms\artifacts\symmetry\aac_gap)") /
			tag;
		std::filesystem::create_directories(dir);
		auto opts = makeOpts(sym, mode, dir.string(), remesh, maxIter, convergeTol);
		std::cout << "[gap] RUN " << tag << " sym=" << sym << " remesh=" << remesh
				  << " maxIter=" << maxIter << " convergeTol=" << convergeTol
				  << " targetLen=" << avgEdge << "\n";
		const auto t0 = std::chrono::steady_clock::now();
		xtpms::tailorADC(mesh, opts);
		const double sec =
			std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		Eigen::Matrix3d kA;
		const double apac = meshApacKA(mesh, &kA);
		std::cout << std::setprecision(10) << "[gap] " << tag << " APAC=" << apac
				  << " kdiag=(" << kA(0, 0) << "," << kA(1, 1) << "," << kA(2, 2) << ")"
				  << " nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
				  << " chi=" << eulerChi(mesh) << " bnd=" << countBoundaryEdges(mesh)
				  << " remesh=" << remesh << " sym=" << sym << " runtime_s=" << sec << "\n";
		mesh.saveUnitCell((dir / "final.obj").string(), /*split=*/false);
		return mesh;
	};

	// Historical artifact first (the claimed ~0.6666 no-sym noremesh result).
	xtpms::PeriodicTriMesh histMesh;
	bool haveHist = false;
	{
		const auto hist = std::filesystem::path(
			R"(c:\Users\zhangdi\source\repos\xtm\xtpms\artifacts\symmetry\cylinders_to_p\result_noremesh.obj)");
		if (std::filesystem::exists(hist) && OpenMesh::IO::read_mesh(histMesh, hist.string())) {
			histMesh.setHalfPeriod(hp);
			Eigen::Matrix3d kA;
			const double apac = meshApacKA(histMesh, &kA);
			std::cout << std::setprecision(10) << "[gap] historical result_noremesh APAC=" << apac
					  << " kdiag=(" << kA(0, 0) << "," << kA(1, 1) << "," << kA(2, 2) << ")"
					  << " nv=" << histMesh.n_vertices() << " nf=" << histMesh.n_faces()
					  << " chi=" << eulerChi(histMesh) << " bnd=" << countBoundaryEdges(histMesh)
					  << "\n";
			haveHist = true;
		}
	}

	// (1) matched runs: same seed/edge/remesh/surgery/steps/AAC def
	auto noneRemesh = runOne("none_remesh", false, xtpms::OrthoSymmetryMode::Eighth, true);
	auto noneNoRemesh = runOne("none_noremesh", false, xtpms::OrthoSymmetryMode::Eighth, false);
	auto eighth = runOne("eighth_remesh", true, xtpms::OrthoSymmetryMode::Eighth, true);
	auto cubic = runOne("cubic_remesh", true, xtpms::OrthoSymmetryMode::Cubic48, true);
	// Longer / tighter stop: maxIter=80 was the "0.665 stall", not plane-lock/project.
	auto eighthLong =
		runOne("eighth_remesh_long", true, xtpms::OrthoSymmetryMode::Eighth, true, 200, 1e-5);
	auto cubicLong =
		runOne("cubic_remesh_long", true, xtpms::OrthoSymmetryMode::Cubic48, true, 200, 1e-5);
	auto noneLong =
		runOne("none_remesh_long", false, xtpms::OrthoSymmetryMode::Eighth, true, 200, 1e-5);

	// (2) symmetry error of no-sym finals + AAC after symmetrizing
	auto symErr = [&](const xtpms::PeriodicTriMesh& m, const char* tag) {
		xtpms::PeriodicTriMesh copy = m;
		Eigen::Matrix3d k0, k1;
		const double a0 = meshApacKA(copy, &k0);
		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		sym.rebuild(copy);
		const double a1 = meshApacKA(copy, &k1);
		const double haus = hausdorffSym(m, copy);
		std::cout << std::setprecision(10) << "[gap] symmetrize " << tag << " APAC " << a0
				  << " -> " << a1 << " d=" << (a1 - a0) << " Haus(before,after)=" << haus
				  << " nv " << m.n_vertices() << "->" << copy.n_vertices()
				  << " kdiag0=(" << k0(0, 0) << "," << k0(1, 1) << "," << k0(2, 2) << ")"
				  << " kdiag1=(" << k1(0, 0) << "," << k1(1, 1) << "," << k1(2, 2) << ")\n";
	};
	symErr(noneRemesh, "none_remesh");
	symErr(noneNoRemesh, "none_noremesh");
	if (haveHist)
		symErr(histMesh, "historical_noremesh");
	symErr(eighth, "eighth_remesh_control");

	// (3)+(4) projected sensitivity / plane-lock / orbit weights on warm 1/8 + Oh meshes
	auto projectProbe = [&](xtpms::OrthoSymmetryMode mode, const char* tag) {
		xtpms::PeriodicTriMesh m = makeClosedAxisCylinders(hp, 0.34, res);
		xtpms::SymmetryPatch sym;
		sym.mode = mode;
		sym.rebuild(m);
		auto geom = xtpms::computeVertexGeometry(m);
		Eigen::MatrixX3d ulist;
		Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(m, geom, ulist);
		auto sens = xtpms::computeSensitivity(m, geom, ulist);
		const int nv = static_cast<int>(m.n_vertices());
		double As = geom.vertexAreas.sum();
		for (int i = 0; i < nv; ++i) {
			double ai = geom.vertexAreas[i];
			if (ai > 1e-15) {
				sens.vSens.row(i) /= ai;
				sens.aSens[i] /= ai;
			}
		}
		auto kAv = xtpms::toVoigt(kA);
		kAv.tail<3>() /= 2.0;
		Eigen::VectorXd dfdvn =
			(sens.vSens / As - sens.aSens * kAv.transpose() / As) *
			Eigen::Vector3d(-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0);
		// Match tailorADC step construction (ADC normal + MCF), then project.
		std::vector<Eigen::Vector3d> raw(static_cast<std::size_t>(nv)), proj = raw;
		for (int i = 0; i < nv; ++i) {
			Eigen::Vector3d s = dfdvn[i] * geom.vertexNormals[static_cast<std::size_t>(i)];
			Eigen::Vector3d mcf = 0.1 * geom.vrings[static_cast<std::size_t>(i)].Lx;
			const double mcfNorm = mcf.norm();
			if (mcfNorm > 1.0)
				mcf *= 1.0 / mcfNorm;
			s += mcf;
			raw[static_cast<std::size_t>(i)] = s;
			proj[static_cast<std::size_t>(i)] = s;
		}
		sym.project(proj);

		const Eigen::Vector3d c = xtpms::toEig(hp);
		const Eigen::Vector3d period = 2.0 * c;
		double maxProjNrmM = 0, maxRawNrmM = 0, maxProjNrmP = 0, maxRawNrmP = 0;
		double maxDiff = 0, maxDiffInterior = 0;
		int nMirror = 0, nPeriod = 0, nInterior = 0, nCorner = 0;
		double sumDiffM = 0, sumDiffI = 0;
		for (auto vh : m.vertices()) {
			const int i = vh.idx();
			const Eigen::Vector3d p = xtpms::toEig(m.point(vh));
			const Eigen::Vector3d r = raw[static_cast<std::size_t>(i)];
			const Eigen::Vector3d q = proj[static_cast<std::size_t>(i)];
			const double diff = (r - q).norm();
			maxDiff = std::max(maxDiff, diff);
			int nM = 0, nP = 0;
			for (int a = 0; a < 3; ++a) {
				if (std::abs(p[a] - c[a]) <= 1e-5) {
					++nM;
					maxRawNrmM = std::max(maxRawNrmM, std::abs(r[a]));
					maxProjNrmM = std::max(maxProjNrmM, std::abs(q[a]));
				}
				if (std::abs(p[a]) <= 1e-5 || std::abs(p[a] - period[a]) <= 1e-5) {
					++nP;
					maxRawNrmP = std::max(maxRawNrmP, std::abs(r[a]));
					maxProjNrmP = std::max(maxProjNrmP, std::abs(q[a]));
				}
			}
			if (nM > 0) {
				++nMirror;
				if (nM >= 2)
					++nCorner;
				sumDiffM += diff;
			} else if (nP > 0) {
				++nPeriod;
			} else {
				++nInterior;
				sumDiffI += diff;
				maxDiffInterior = std::max(maxDiffInterior, diff);
			}
		}
		// Orbit hit counts via re-project bookkeeping: count verts per patch.
		std::map<int, int> hitHist;
		{
			// Infer patch ids by clustering projected equality among orbit — use rebuild maps
			// through a second project on unit basis to estimate hits from public API only:
			// compare |raw-proj| residual scale. Direct: recount from mesh by domain octant.
			xtpms::SymmetryPatch sym2 = sym;
			(void)sym2;
			std::map<int, int> counts;
			// patch index is not public per-vertex; approximate orbit size via identical
			// projected vectors among mirrors of each seed — skip, print octantVertices.
			hitHist[sym.octantVertices()] = 1;
		}
		std::cout << std::setprecision(10) << "[gap] project[" << tag << "]: nv=" << nv
				  << " nPatch=" << sym.octantVertices() << " nMirror=" << nMirror
				  << " nPeriod=" << nPeriod << " nInterior=" << nInterior
				  << " nMirrorEdgeOrCorner=" << nCorner << " max|raw_n|mirror=" << maxRawNrmM
				  << " max|proj_n|mirror=" << maxProjNrmM << " max|raw_n|period=" << maxRawNrmP
				  << " max|proj_n|period=" << maxProjNrmP << " max|raw-proj|=" << maxDiff
				  << " max|raw-proj|interior=" << maxDiffInterior
				  << " mean|raw-proj|mirror=" << (nMirror ? sumDiffM / nMirror : 0.0)
				  << " mean|raw-proj|interior=" << (nInterior ? sumDiffI / nInterior : 0.0)
				  << " APAC=" << (kA.trace() / 3.0) << "\n";

		if (mode == xtpms::OrthoSymmetryMode::Cubic48) {
			double maxDiag = 0, maxRawDiag = 0;
			int nDiag = 0;
			for (auto vh : m.vertices()) {
				const Eigen::Vector3d p = xtpms::toEig(m.point(vh)) - c;
				const Eigen::Vector3d r = raw[static_cast<std::size_t>(vh.idx())];
				const Eigen::Vector3d q = proj[static_cast<std::size_t>(vh.idx())];
				if (std::abs(p[0] - p[1]) <= 1e-5) {
					++nDiag;
					maxDiag = std::max(maxDiag, std::abs(q[0] - q[1]));
					maxRawDiag = std::max(maxRawDiag, std::abs(r[0] - r[1]));
				}
				if (std::abs(p[1] - p[2]) <= 1e-5) {
					++nDiag;
					maxDiag = std::max(maxDiag, std::abs(q[1] - q[2]));
					maxRawDiag = std::max(maxRawDiag, std::abs(r[1] - r[2]));
				}
				if (std::abs(p[0] - p[2]) <= 1e-5) {
					++nDiag;
					maxDiag = std::max(maxDiag, std::abs(q[0] - q[2]));
					maxRawDiag = std::max(maxRawDiag, std::abs(r[0] - r[2]));
				}
			}
			std::cout << std::setprecision(10) << "[gap] Oh diag[" << tag
					  << "]: nDiagHits=" << nDiag << " max|raw_i-raw_j|=" << maxRawDiag
					  << " max|proj_i-proj_j|=" << maxDiag << "\n";
		}
	};
	projectProbe(xtpms::OrthoSymmetryMode::Eighth, "eighth_seed");
	projectProbe(xtpms::OrthoSymmetryMode::Cubic48, "cubic_seed");
	// Also probe near the optimized eighth mesh
	{
		xtpms::PeriodicTriMesh m = eighth;
		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		sym.rebuild(m);
		auto geom = xtpms::computeVertexGeometry(m);
		Eigen::MatrixX3d ulist;
		Eigen::Matrix3d kA2 = xtpms::solveAsymptoticConductivity(m, geom, ulist);
		auto sens = xtpms::computeSensitivity(m, geom, ulist);
		const int nv = static_cast<int>(m.n_vertices());
		double As = geom.vertexAreas.sum();
		for (int i = 0; i < nv; ++i) {
			double ai = geom.vertexAreas[i];
			if (ai > 1e-15) {
				sens.vSens.row(i) /= ai;
				sens.aSens[i] /= ai;
			}
		}
		auto kAv = xtpms::toVoigt(kA2);
		kAv.tail<3>() /= 2.0;
		Eigen::VectorXd dfdvn =
			(sens.vSens / As - sens.aSens * kAv.transpose() / As) *
			Eigen::Vector3d(-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0);
		std::vector<Eigen::Vector3d> raw(static_cast<std::size_t>(nv)), proj = raw;
		for (int i = 0; i < nv; ++i) {
			raw[static_cast<std::size_t>(i)] =
				dfdvn[i] * geom.vertexNormals[static_cast<std::size_t>(i)];
			proj[static_cast<std::size_t>(i)] = raw[static_cast<std::size_t>(i)];
		}
		sym.project(proj);
		const Eigen::Vector3d c = xtpms::toEig(hp);
		double maxRawN = 0, maxProjN = 0, maxDiffI = 0;
		for (auto vh : m.vertices()) {
			const Eigen::Vector3d p = xtpms::toEig(m.point(vh));
			const Eigen::Vector3d r = raw[static_cast<std::size_t>(vh.idx())];
			const Eigen::Vector3d q = proj[static_cast<std::size_t>(vh.idx())];
			bool onM = false;
			for (int a = 0; a < 3; ++a) {
				if (std::abs(p[a] - c[a]) <= 1e-5) {
					onM = true;
					maxRawN = std::max(maxRawN, std::abs(r[a]));
					maxProjN = std::max(maxProjN, std::abs(q[a]));
				}
			}
			if (!onM)
				maxDiffI = std::max(maxDiffI, (r - q).norm());
		}
		std::cout << std::setprecision(10)
				  << "[gap] project[eighth_final]: max|raw_n|mirror=" << maxRawN
				  << " max|proj_n|mirror=" << maxProjN << " max|raw-proj|interior=" << maxDiffI
				  << "\n";
	}

	std::cout << std::setprecision(10) << "[gap] summary none_remesh=" << meshApacKA(noneRemesh)
			  << " none_noremesh=" << meshApacKA(noneNoRemesh)
			  << " eighth=" << meshApacKA(eighth) << " cubic=" << meshApacKA(cubic)
			  << " eighth_long=" << meshApacKA(eighthLong)
			  << " cubic_long=" << meshApacKA(cubicLong)
			  << " none_long=" << meshApacKA(noneLong) << "\n";
}

// Diagnose a dumped fine-remesh rebuild failure (load OBJ, measure, rebuild).
TEST(SymmetryPatch, DiagnoseFineRemeshRollback) {
	const Vec3d hp(0.5, 0.5, 0.5);
	const Eigen::Vector3d c = xtpms::toEig(hp);
	const Eigen::Vector3d period = 2.0 * c;
	struct Case {
		const char* path;
		xtpms::OrthoSymmetryMode mode;
		const char* tag;
	};
	const Case cases[] = {
		{R"(artifacts\symmetry\edge_sweep\1\8_s0.25\rollback_iter13_prerebuild.obj)",
		 xtpms::OrthoSymmetryMode::Eighth, "1/8_iter13"},
		{R"(artifacts\symmetry\edge_sweep\Oh\48_s0.25\rollback_iter10_prerebuild.obj)",
		 xtpms::OrthoSymmetryMode::Cubic48, "Oh_iter10"},
	};

	auto planeStats = [&](const xtpms::PeriodicTriMesh& m, const char* tag, double eps) {
		int nMir = 0, nPer = 0, nBoth = 0, nDiag = 0;
		double maxOffM = 0, maxOffP = 0, maxOffD = 0;
		for (auto vh : m.vertices()) {
			const Eigen::Vector3d p = xtpms::toEig(m.point(vh));
			bool mir = false, per = false;
			for (int a = 0; a < 3; ++a) {
				const double dm = std::abs(p[a] - c[a]);
				if (dm <= eps)
					mir = true;
				else
					maxOffM = std::max(maxOffM, (dm < 10 * eps) ? dm : 0.0);
				const double dp = std::min(std::abs(p[a]), std::abs(p[a] - period[a]));
				if (dp <= eps)
					per = true;
				else if (dp < 10 * eps)
					maxOffP = std::max(maxOffP, dp);
			}
			const double dxy = std::abs(p[0] - p[1]), dyz = std::abs(p[1] - p[2]);
			if (dxy <= eps || dyz <= eps)
				++nDiag;
			else {
				if (dxy < 10 * eps)
					maxOffD = std::max(maxOffD, dxy);
				if (dyz < 10 * eps)
					maxOffD = std::max(maxOffD, dyz);
			}
			if (mir)
				++nMir;
			if (per)
				++nPer;
			if (mir && per)
				++nBoth;
		}
		double maxEuc = 0, maxWrap = 0;
		int longEuc = 0;
		for (auto eh : m.edges()) {
			auto he = m.halfedge_handle(eh, 0);
			const Eigen::Vector3d a = xtpms::toEig(m.point(m.from_vertex_handle(he)));
			const Eigen::Vector3d b = xtpms::toEig(m.point(m.to_vertex_handle(he)));
			const double euc = (b - a).norm();
			const double wr =
				xtpms::toEig(m.wrapVector(m.point(m.to_vertex_handle(he)) -
										  m.point(m.from_vertex_handle(he))))
					.norm();
			maxEuc = std::max(maxEuc, euc);
			maxWrap = std::max(maxWrap, wr);
			if (euc > 0.5)
				++longEuc;
		}
		std::cout << std::setprecision(8) << "[diag] planeStats[" << tag << "] eps=" << eps
				  << " nMir=" << nMir << " nPer=" << nPer << " nBoth=" << nBoth
				  << " nDiag=" << nDiag << " maxNearOffM=" << maxOffM
				  << " maxNearOffP=" << maxOffP << " maxNearOffD=" << maxOffD
				  << " maxEucEdge=" << maxEuc << " maxWrapEdge=" << maxWrap
				  << " nEuc>0.5=" << longEuc << "\n";
	};

	for (const auto& ccase : cases) {
		if (!std::filesystem::exists(ccase.path)) {
			std::cout << "[diag] missing " << ccase.path << "\n";
			continue;
		}
		xtpms::PeriodicTriMesh m;
		ASSERT_TRUE(OpenMesh::IO::read_mesh(m, ccase.path));
		m.setHalfPeriod(hp);
		const int modeInt = (ccase.mode == xtpms::OrthoSymmetryMode::Cubic48) ? 1 : 0;
		const double A0 = meshArea(m), V0 = enclosedVolume(m);
		const int chi0 = eulerChi(m), bnd0 = countBoundaryEdges(m);
		const int cross0 = xtpms::countOrthoMirrorCrossEdges(m, modeInt, 1e-5);
		const int crossLoose = xtpms::countOrthoMirrorCrossEdges(m, modeInt, 1e-4);
		double apac0 = std::numeric_limits<double>::quiet_NaN();
		if (bnd0 == 0) {
			auto geom = xtpms::computeVertexGeometry(m);
			Eigen::MatrixX3d u;
			apac0 = xtpms::solveAsymptoticConductivity(m, geom, u).trace() / 3.0;
		}
		std::cout << std::setprecision(8) << "[diag] " << ccase.tag
				  << " BEFORE rebuild apac=" << apac0 << " V=" << V0 << " A=" << A0
				  << " chi=" << chi0 << " bnd=" << bnd0 << " mirrorCross=" << cross0
				  << " cross@1e-4=" << crossLoose << " nv=" << m.n_vertices()
				  << " nf=" << m.n_faces() << "\n";
		planeStats(m, (std::string(ccase.tag) + "_before").c_str(), 1e-5);

		// Stage probe on this mesh: remesh already done; optional surgery; rebuild.
		{
			xtpms::PeriodicTriMesh ms = m;
			xtpms::SurgeryOptions so;
			so.surgeryType = 2;
			so.singularityTol = 25.0;
			const bool did = ms.surgery(so);
			std::cout << "[diag] " << ccase.tag << " surgery=" << did
					  << " bnd=" << countBoundaryEdges(ms) << " chi=" << eulerChi(ms)
					  << " nv=" << ms.n_vertices() << "\n";
			if (did) {
				ms.garbage_collection();
				xtpms::SymmetryPatch symS;
				symS.mode = ccase.mode;
				xtpms::SymRebuildStats stS;
				symS.rebuild(ms, &stS);
				std::cout << "[diag] " << ccase.tag << " AFTER surgery+rebuild bnd="
						  << countBoundaryEdges(ms) << " chi=" << eulerChi(ms)
						  << " rejected=" << stS.rejected << "\n";
			}
		}

		xtpms::SymmetryPatch sym;
		sym.mode = ccase.mode;
		xtpms::SymRebuildStats st;
		sym.rebuild(m, &st);
		const int cross1 = xtpms::countOrthoMirrorCrossEdges(m, modeInt, 1e-5);
		double apac1 = std::numeric_limits<double>::quiet_NaN();
		if (countBoundaryEdges(m) == 0) {
			auto geom = xtpms::computeVertexGeometry(m);
			Eigen::MatrixX3d u;
			apac1 = xtpms::solveAsymptoticConductivity(m, geom, u).trace() / 3.0;
		}
		std::cout << std::setprecision(8) << "[diag] " << ccase.tag
				  << " AFTER rebuild apac=" << apac1 << " V=" << enclosedVolume(m)
				  << " A=" << meshArea(m) << " chi=" << eulerChi(m)
				  << " bnd=" << countBoundaryEdges(m) << " mirrorCross=" << cross1
				  << " domainA=" << st.domainArea << " orbitA=" << st.orbitAreaBeforeWeld
				  << " finalA=" << st.finalArea << " rejected=" << st.rejected
				  << " nv=" << m.n_vertices() << " nf=" << m.n_faces() << "\n";
		planeStats(m, (std::string(ccase.tag) + "_after").c_str(), 1e-5);

		// Boundary edge classification after failed rebuild
		if (countBoundaryEdges(m) > 0) {
			int bMir = 0, bPer = 0, bDiag = 0, bOther = 0;
			double maxBlen = 0;
			for (auto eh : m.edges()) {
				if (!m.is_boundary(eh))
					continue;
				auto he = m.halfedge_handle(eh, 0);
				const Eigen::Vector3d a = xtpms::toEig(m.point(m.from_vertex_handle(he)));
				const Eigen::Vector3d b = xtpms::toEig(m.point(m.to_vertex_handle(he)));
				const double len = (b - a).norm();
				maxBlen = std::max(maxBlen, len);
				bool mir = false, per = false, diag = false;
				for (int ax = 0; ax < 3; ++ax) {
					if (std::abs(a[ax] - c[ax]) <= 1e-4 && std::abs(b[ax] - c[ax]) <= 1e-4)
						mir = true;
					if ((std::abs(a[ax]) <= 1e-4 || std::abs(a[ax] - period[ax]) <= 1e-4) &&
						(std::abs(b[ax]) <= 1e-4 || std::abs(b[ax] - period[ax]) <= 1e-4))
						per = true;
				}
				if (std::abs(a[0] - a[1]) <= 1e-4 && std::abs(b[0] - b[1]) <= 1e-4)
					diag = true;
				if (std::abs(a[1] - a[2]) <= 1e-4 && std::abs(b[1] - b[2]) <= 1e-4)
					diag = true;
				if (mir)
					++bMir;
				else if (per)
					++bPer;
				else if (diag)
					++bDiag;
				else
					++bOther;
			}
			std::cout << "[diag] " << ccase.tag << " boundaryEdges mir=" << bMir
					  << " per=" << bPer << " diag=" << bDiag << " other=" << bOther
					  << " maxBlen=" << maxBlen << "\n";
		}
	}

	// Fresh fine remesh → rebuild stage probe (isolates remesh vs accumulated opt state).
	{
		std::cout << "[diag] === fresh fine remesh stage probe ===\n";
		auto mesh = makeClosedAxisCylinders(hp, 0.34, 24);
		xtpms::SymmetryPatch warm;
		warm.mode = xtpms::OrthoSymmetryMode::Eighth;
		warm.rebuild(mesh);
		const double avgEdge = 0.04213917589;
		const double tgt = avgEdge * 0.25;
		std::cout << "[diag] stage1 warm nv=" << mesh.n_vertices()
				  << " apac=" << meshApac(mesh) << " cross="
				  << xtpms::countOrthoMirrorCrossEdges(mesh, 0, 1e-5) << "\n";
		xtpms::RemeshOptions ro;
		ro.outerIter = 1;
		ro.innerIter = 5;
		ro.adaptiveEps = 0.0;
		ro.targetLength = tgt;
		ro.minLength = tgt / 4.0;
		ro.lockOrthoSymPlanes = true;
		ro.orthoSymMode = 0;
		ASSERT_TRUE(xtpms::delaunayRemesh(mesh, ro));
		std::cout << "[diag] stage2 remesh nv=" << mesh.n_vertices()
				  << " apac=" << meshApac(mesh) << " cross="
				  << xtpms::countOrthoMirrorCrossEdges(mesh, 0, 1e-5)
				  << " bnd=" << countBoundaryEdges(mesh) << " chi=" << eulerChi(mesh) << "\n";
		planeStats(mesh, "fresh_remesh", 1e-5);
		xtpms::PeriodicTriMesh afterRemesh = mesh;
		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		xtpms::SymRebuildStats st;
		sym.rebuild(mesh, &st);
		std::cout << std::setprecision(8) << "[diag] stage5 rebuild bnd="
				  << countBoundaryEdges(mesh) << " chi=" << eulerChi(mesh)
				  << " rejected=" << st.rejected << " domainA=" << st.domainArea
				  << " orbitA=" << st.orbitAreaBeforeWeld << " ratio="
				  << (st.domainArea > 0 ? st.orbitAreaBeforeWeld / st.domainArea : 0.0)
				  << " nv=" << mesh.n_vertices() << "\n";
		if (countBoundaryEdges(mesh) == 0)
			std::cout << "[diag] stage5 apac=" << meshApac(mesh) << "\n";

		// Oh path on same remeshed geometry
		xtpms::PeriodicTriMesh mc = afterRemesh;
		{
			xtpms::SymmetryPatch s8;
			s8.mode = xtpms::OrthoSymmetryMode::Eighth;
			s8.rebuild(mc); // ensure closed if previous failed? use afterRemesh copy
		}
		mc = afterRemesh;
		// Re-remesh with Oh locks from a warm Oh cell
		{
			auto moh = makeClosedAxisCylinders(hp, 0.34, 24);
			xtpms::SymmetryPatch wh;
			wh.mode = xtpms::OrthoSymmetryMode::Cubic48;
			wh.rebuild(moh);
			xtpms::RemeshOptions ro48 = ro;
			ro48.orthoSymMode = 1;
			ASSERT_TRUE(xtpms::delaunayRemesh(moh, ro48));
			std::cout << "[diag] Oh remesh nv=" << moh.n_vertices() << " cross="
					  << xtpms::countOrthoMirrorCrossEdges(moh, 1, 1e-5)
					  << " bnd=" << countBoundaryEdges(moh) << "\n";
			xtpms::SymmetryPatch s48;
			s48.mode = xtpms::OrthoSymmetryMode::Cubic48;
			xtpms::SymRebuildStats st48;
			s48.rebuild(moh, &st48);
			std::cout << "[diag] Oh rebuild bnd=" << countBoundaryEdges(moh)
					  << " chi=" << eulerChi(moh) << " rejected=" << st48.rejected
					  << " domainA=" << st48.domainArea
					  << " orbitA=" << st48.orbitAreaBeforeWeld << " ratio="
					  << (st48.domainArea > 0 ? st48.orbitAreaBeforeWeld / st48.domainArea : 0.0)
					  << "\n";
		}
	}
}

// Fine remesh target≈0.011 (avgEdge/4): must stay closed and climb AAC with maxIter=200.
TEST(SymmetryPatch, FineMesh0011Rerun) {
	const Vec3d hp(0.5, 0.5, 0.5);
	const int res = 24;
	xtpmsSetEnv("XTPMS_MCF_ONLY", "");
	xtpmsSetEnv("XTPMS_MCF_VOLUME", "");
	xtpmsSetEnv("XTPMS_MCF_VOL_TARGET", "");
	xtpmsSetEnv("XTPMS_NO_SYM_PLANE_LOCK", "");
	xtpmsSetEnv("XTPMS_LOG_PLANE_DRIFT", "1");

	auto seed = makeClosedAxisCylinders(hp, 0.34, res);
	ASSERT_EQ(countBoundaryEdges(seed), 0);
	double edgeSum = 0.0;
	int edgeCount = 0;
	for (auto eh : seed.edges()) {
		auto he = seed.halfedge_handle(eh, 0);
		edgeSum += seed.wrapVector(seed.point(seed.to_vertex_handle(he)) -
								   seed.point(seed.from_vertex_handle(he)))
					   .norm();
		++edgeCount;
	}
	const double avgEdge = edgeCount > 0 ? edgeSum / edgeCount : 0.05;
	const double tgt = avgEdge * 0.25; // ≈0.01053
	std::cout << std::setprecision(8) << "[fine0011] avgEdge=" << avgEdge << " target=" << tgt
			  << "\n";

	const xtpms::OrthoSymmetryMode modes[] = {xtpms::OrthoSymmetryMode::Eighth,
											  xtpms::OrthoSymmetryMode::Cubic48};
	const char* names[] = {"1/8", "Oh/48"};
	const std::filesystem::path outRoot = std::filesystem::path(
		R"(c:\Users\zhangdi\source\repos\xtm\xtpms\artifacts\symmetry\edge_sweep\fine0011)");
	std::filesystem::create_directories(outRoot);

	// Default: both 1/8 and Oh. XTPMS_FINE0011_OH_ONLY=1 skips Eighth (faster Oh debug).
	const int mi0 = (std::getenv("XTPMS_FINE0011_OH_ONLY") != nullptr) ? 1 : 0;
	for (int mi = mi0; mi < 2; ++mi) {
		auto mesh = makeClosedAxisCylinders(hp, 0.34, res);
		xtpms::TailorADCOptions opts;
		opts.objectiveType = "apac";
		opts.symmetryOrtho = true;
		opts.symmetryMode = modes[mi];
		opts.enableRemesh = true;
		opts.remeshInterval = 5;
		// Fine Oh: surgery seed-excision on ~10k faces can hang; plane-drift fix is the
		// acceptance target here. Cylinder-to-P tests still exercise surgery.
		opts.enableSurgery = false;
		opts.maxIter = 200;
		opts.convergeTol = 1e-5;
		opts.remeshOpts.outerIter = 1;
		opts.remeshOpts.innerIter = 5;
		opts.remeshOpts.adaptiveEps = 0.0;
		opts.remeshOpts.targetLength = tgt;
		opts.remeshOpts.minLength = tgt / 4.0;
		opts.maxStep = 0.05;
		opts.mcfWeight = 0.1;
		opts.preconditionStrength = 1.0;
		opts.nfLimit = 500000;
		const auto runDir = outRoot / names[mi];
		std::filesystem::create_directories(runDir);
		opts.outputDir = runDir.string();
		opts.remeshOpts.failureDumpDir = runDir.string();
		opts.saveInterval = 50;

		const auto t0 = std::chrono::steady_clock::now();
		xtpms::tailorADC(mesh, opts);
		const double sec =
			std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		const int bnd = countBoundaryEdges(mesh);
		const int chi = eulerChi(mesh);
		double apac = 0.0;
		if (bnd == 0) {
			auto geom = xtpms::computeVertexGeometry(mesh);
			Eigen::MatrixX3d u;
			apac = xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
		}
		std::cout << std::setprecision(8) << "[fine0011] mode=" << names[mi]
				  << " target=" << tgt << " APAC=" << apac << " nv=" << mesh.n_vertices()
				  << " nf=" << mesh.n_faces() << " chi=" << chi << " bnd=" << bnd
				  << " runtime_s=" << sec << "\n";
		mesh.saveUnitCell((runDir / "final.obj").string(), /*split=*/false);
		EXPECT_EQ(bnd, 0) << names[mi] << " must stay closed";
		EXPECT_EQ(chi, -4) << names[mi] << " topology";
		EXPECT_GT(apac, 0.66) << names[mi] << " should approach 2/3";
	}
	xtpmsSetEnv("XTPMS_LOG_PLANE_DRIFT", "");
}

// MCF+volume pipeline smoke: closed topology after a few Ortho-symmetric steps (no ADC).
TEST(SymmetryPatch, McfVolumeSmoke) {
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedAxisCylinders(hp, 0.34, 16);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_EQ(eulerChi(mesh), -4);

	xtpms::McfVolumeOptions opts;
	opts.maxIter = 8;
	opts.maxStep = 0.03;
	opts.mcfWeight = 0.1;
	opts.enableRemesh = true;
	opts.remeshInterval = 4;
	opts.remeshOpts.symmetry = xtpms::RemeshSymmetry::Ortho;
	opts.remeshOpts.outerIter = 1;
	opts.remeshOpts.innerIter = 3;
	opts.enableSurgery = false;
	opts.nfLimit = 200000;
	const auto outDir = std::filesystem::path(
		R"(c:\Users\zhangdi\source\repos\xtm\xtpms\artifacts\symmetry\mcf_volume_smoke)");
	std::filesystem::create_directories(outDir);
	opts.outputDir = outDir.string();
	opts.saveInterval = 8;

	xtpms::runMcfVolumeTPMS(mesh, opts);
	EXPECT_EQ(countBoundaryEdges(mesh), 0);
	EXPECT_EQ(eulerChi(mesh), -4);
	EXPECT_GT(mesh.n_faces(), 0u);
}

// Remesh target-edge sweep: same cylinder→P AAC at targetLength = avgEdge × {1, 1/2, 1/4}.
TEST(SymmetryPatch, EdgeLengthSweepAAC) {
	const Vec3d hp(0.5, 0.5, 0.5);
	const int res = 24;
	xtpmsSetEnv("XTPMS_MCF_ONLY", "");
	xtpmsSetEnv("XTPMS_MCF_VOLUME", "");
	xtpmsSetEnv("XTPMS_MCF_VOL_TARGET", "");
	xtpmsSetEnv("XTPMS_NO_SYM_PLANE_LOCK", "");

	auto seed = makeClosedAxisCylinders(hp, 0.34, res);
	ASSERT_EQ(countBoundaryEdges(seed), 0);
	double edgeSum = 0.0;
	int edgeCount = 0;
	for (auto eh : seed.edges()) {
		auto he = seed.halfedge_handle(eh, 0);
		edgeSum += seed.wrapVector(seed.point(seed.to_vertex_handle(he)) -
								   seed.point(seed.from_vertex_handle(he)))
					   .norm();
		++edgeCount;
	}
	const double avgEdge = edgeCount > 0 ? edgeSum / edgeCount : 0.05;
	const double defaultTarget =
		xtpms::defaultRemeshOptions(seed).targetLength;
	std::cout << std::setprecision(8) << "[sweep] seed avgEdge=" << avgEdge
			  << " defaultRemeshOptions.targetLength=" << defaultTarget
			  << " (meanPeriod*0.1) seed nv=" << seed.n_vertices()
			  << " nf=" << seed.n_faces() << "\n";

	for (int pRes : {16, 24, 32, 48}) {
		auto pref = makeClosedSchwarzP(hp, pRes);
		double edgeP = 0.0;
		int nE = 0;
		for (auto eh : pref.edges()) {
			auto he = pref.halfedge_handle(eh, 0);
			edgeP += pref.wrapVector(pref.point(pref.to_vertex_handle(he)) -
									 pref.point(pref.from_vertex_handle(he)))
						 .norm();
			++nE;
		}
		auto geom = xtpms::computeVertexGeometry(pref);
		Eigen::MatrixX3d u;
		const double ap =
			xtpms::solveAsymptoticConductivity(pref, geom, u).trace() / 3.0;
		std::cout << std::setprecision(8) << "[sweep] P res=" << pRes
				  << " avgEdge=" << (nE ? edgeP / nE : 0.0) << " nv=" << pref.n_vertices()
				  << " nf=" << pref.n_faces() << " APAC=" << ap << "\n";
	}

	const double scales[] = {1.0, 0.5, 0.25};
	const xtpms::OrthoSymmetryMode modes[] = {xtpms::OrthoSymmetryMode::Eighth,
											  xtpms::OrthoSymmetryMode::Cubic48};
	const char* modeNames[] = {"1/8", "Oh/48"};
	const std::filesystem::path outRoot = std::filesystem::path(
		R"(c:\Users\zhangdi\source\repos\xtm\xtpms\artifacts\symmetry\edge_sweep)");
	std::filesystem::create_directories(outRoot);

	for (int mi = 0; mi < 2; ++mi) {
		for (double sc : scales) {
			auto mesh = makeClosedAxisCylinders(hp, 0.34, res);
			const double tgt = avgEdge * sc;
			xtpms::TailorADCOptions opts;
			opts.objectiveType = "apac";
			opts.symmetryOrtho = true;
			opts.symmetryMode = modes[mi];
			opts.enableRemesh = true;
			opts.remeshInterval = 5;
			opts.enableSurgery = true;
			opts.surgeryInterval = 10;
			opts.surgeryStartIter = 10;
			opts.maxIter = 80;
			opts.remeshOpts.outerIter = 1;
			opts.remeshOpts.innerIter = 5;
			opts.remeshOpts.adaptiveEps = 0.0;
			opts.remeshOpts.targetLength = tgt;
			opts.remeshOpts.minLength = tgt / 4.0;
			opts.maxStep = 0.05;
			opts.mcfWeight = 0.1;
			opts.preconditionStrength = 1.0;
			opts.nfLimit = 500000;
			const auto runDir = outRoot / (std::string(modeNames[mi]) + "_s" +
										   std::to_string(sc).substr(0, 4));
			std::filesystem::create_directories(runDir);
			opts.outputDir = runDir.string();
			opts.remeshOpts.failureDumpDir = runDir.string();
			opts.saveInterval = 40;

			const auto t0 = std::chrono::steady_clock::now();
			xtpms::tailorADC(mesh, opts);
			const auto t1 = std::chrono::steady_clock::now();
			const double sec =
				std::chrono::duration<double>(t1 - t0).count();

			double apac = 0.0;
			{
				auto geom = xtpms::computeVertexGeometry(mesh);
				Eigen::MatrixX3d u;
				apac = xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
			}
			double edgeFin = 0.0;
			int nFin = 0;
			for (auto eh : mesh.edges()) {
				auto he = mesh.halfedge_handle(eh, 0);
				edgeFin += mesh.wrapVector(mesh.point(mesh.to_vertex_handle(he)) -
										   mesh.point(mesh.from_vertex_handle(he)))
							   .norm();
				++nFin;
			}
			std::cout << std::setprecision(8) << "[sweep] mode=" << modeNames[mi]
					  << " scale=" << sc << " targetLen=" << tgt
					  << " finalAvgEdge=" << (nFin ? edgeFin / nFin : 0.0)
					  << " nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
					  << " APAC=" << apac << " chi=" << eulerChi(mesh)
					  << " bnd=" << countBoundaryEdges(mesh) << " runtime_s=" << sec
					  << "\n";
			mesh.saveUnitCell((runDir / "final.obj").string(), /*split=*/false);
		}
	}
}

// Reproduce the remesh → sym.rebuild crack (no AAC loop) and dump the failing mesh.
TEST(SymmetryPatch, DumpCylinderRemeshRebuildFailure) {
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedAxisCylinders(hp, 0.34, 24);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);

	double edgeSum = 0.0;
	int edgeCount = 0;
	for (auto eh : mesh.edges()) {
		auto he = mesh.halfedge_handle(eh, 0);
		edgeSum += mesh.wrapVector(mesh.point(mesh.to_vertex_handle(he)) -
								   mesh.point(mesh.from_vertex_handle(he)))
					   .norm();
		++edgeCount;
	}
	const double avgEdge = edgeCount > 0 ? edgeSum / edgeCount : 0.05;

	xtpms::RemeshOptions ro;
	ro.outerIter = 1;
	ro.innerIter = 5;
	ro.adaptiveEps = 0.0;
	ro.targetLength = avgEdge;
	ro.minLength = avgEdge / 4.0;
	ro.lockOrthoSymPlanes = true;

	const std::filesystem::path mediaDir = std::filesystem::path(
		R"(c:\Users\zhangdi\AppData\Local\Cursor\AgentStores\cursor_agent_stores\bc-057c7ea2-4345-4112-bc07-21f76a00781e\files\media)");
	std::filesystem::create_directories(mediaDir);
	const std::filesystem::path failPath = mediaDir / "complex-edge-failure.obj";
	xtpmsSetEnv("XTPMS_SYM_FAIL_DUMP", failPath.string().c_str());

	auto remeshOnceRebuild = [&](xtpms::OrthoSymmetryMode mode, const char* tag) -> bool {
		auto m = makeClosedAxisCylinders(hp, 0.34, 24);
		xtpms::SymmetryPatch sym;
		sym.enabled = true;
		sym.mode = mode;
		// Match tailorADC: warm rebuild so remesh only micro-perturbs mirror verts.
		sym.rebuild(m);
		if (countBoundaryEdges(m) != 0 || eulerChi(m) != -4)
			return false;
		ro.orthoSymMode = (mode == xtpms::OrthoSymmetryMode::Cubic48) ? 1 : 0;
		std::cout << "[dump] " << tag << " after_warm mirrorCross="
				  << xtpms::countOrthoMirrorCrossEdges(m, ro.orthoSymMode, 1e-5) << "\n";
		if (!xtpms::delaunayRemesh(m, ro))
			return false;
		std::cout << "[dump] " << tag << " after_remesh mirrorCross="
				  << xtpms::countOrthoMirrorCrossEdges(m, ro.orthoSymMode, 1e-5) << "\n";
		EXPECT_EQ(xtpms::countOrthoMirrorCrossEdges(m, ro.orthoSymMode, 1e-5), 0)
			<< tag << " locked remesh must leave 0 periodic mirror-crossing edges";
		sym.rebuild(m);
		const int bnd = countBoundaryEdges(m);
		const int chi = eulerChi(m);
		std::cout << "[dump] " << tag << " remesh+rebuild bnd=" << bnd << " chi=" << chi
				  << " nv=" << m.n_vertices() << " nf=" << m.n_faces() << "\n";
		if (bnd != 0 || chi != -4)
			return false;
		// Second rebuild without remesh (AAC non-remesh iters).
		sym.rebuild(m);
		const int bnd2 = countBoundaryEdges(m);
		const int chi2 = eulerChi(m);
		std::cout << "[dump] " << tag << " rebuild-again bnd=" << bnd2 << " chi=" << chi2 << "\n";
		if (bnd2 == 0 && chi2 == -4)
			m.saveUnitCell((mediaDir / (std::string("remesh-rebuild-") + tag + ".obj")).string(),
						   /*split=*/true);
		return bnd2 == 0 && chi2 == -4;
	};

	xtpmsSetEnv("XTPMS_SYM_FAIL_DUMP", failPath.string().c_str());
	const bool eighthOk = remeshOnceRebuild(xtpms::OrthoSymmetryMode::Eighth, "eighth");
	xtpmsSetEnv("XTPMS_SYM_FAIL_DUMP", "");
	const bool cubicOk = remeshOnceRebuild(xtpms::OrthoSymmetryMode::Cubic48, "cubic48");
	std::cout << "[dump] eighth_close=" << eighthOk << " cubic48_close=" << cubicOk << "\n";
	EXPECT_TRUE(eighthOk || cubicOk) << "remesh+rebuild must close in Eighth or Cubic48";
	if (!eighthOk && !std::filesystem::exists(failPath)) {
		auto m = makeClosedAxisCylinders(hp, 0.34, 24);
		(void)xtpms::delaunayRemesh(m, ro);
		xtpmsSetEnv("XTPMS_SYM_FAIL_DUMP", failPath.string().c_str());
		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		sym.rebuild(m);
		xtpmsSetEnv("XTPMS_SYM_FAIL_DUMP", "");
	}
}

// Eighth rebuild must preserve χ/bnd on prerebuild dumps (and on a synthetic period-drift
// case). Documents the 1_8_fourier_013 failure: incomplete pe tags → L/0 under-weld →
// false manifold splits raising χ (−6→+2) or leaving bnd>0.
TEST(SymmetryPatch, EighthRebuildPreservesChiOnPeriodDrift) {
	const Vec3d hp(0.5, 0.5, 0.5);
	const Eigen::Vector3d period(1.0, 1.0, 1.0);
	auto mesh = makeClosedSchwarzP(hp, 24);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	const int chi0 = eulerChi(mesh);
	ASSERT_EQ(chi0, -4);

	xtpms::SymmetryPatch sym0;
	sym0.mode = xtpms::OrthoSymmetryMode::Eighth;
	sym0.rebuild(mesh);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_EQ(eulerChi(mesh), chi0);

	// Nudge period-face verts by remesh-scale float noise (≫0 would leave the planeEps
	// band and is not what plane-lock projection allows). Locks must still force pe.
	int nudged = 0;
	for (auto vh : mesh.vertices()) {
		Eigen::Vector3d p = xtpms::toEig(mesh.point(vh));
		bool onPer = false;
		for (int a = 0; a < 3; ++a) {
			if (std::abs(p[a]) <= 1e-8 || std::abs(p[a] - period[a]) <= 1e-8)
				onPer = true;
		}
		if (!onPer)
			continue;
		for (int a = 0; a < 3; ++a) {
			if (std::abs(p[a]) <= 1e-8)
				p[a] = 5e-6;
			else if (std::abs(p[a] - period[a]) <= 1e-8)
				p[a] = period[a] - 5e-6;
		}
		mesh.set_point(vh, xtpms::toOM(p));
		++nudged;
	}
	ASSERT_GT(nudged, 0);

	// Locks captured before the nudge (online remesh write-back analogue).
	const auto locks = sym0.exportRemeshLocks();
	ASSERT_EQ(locks.size(), mesh.n_vertices());
	int multiPe = 0;
	for (auto L : locks) {
		int nP = 0;
		for (int a = 0; a < 3; ++a)
			if (L & static_cast<xtpms::SymPlaneLock>(xtpms::kSymLockPx << a))
				++nP;
		if (nP >= 2)
			++multiPe;
	}
	std::cout << "[PeriodDrift] pre-nudge locks nv=" << locks.size()
			  << " multiAxisPe=" << multiPe << "\n";

	xtpms::PeriodicTriMesh meshGeom = mesh;
	xtpms::SymmetryPatch symGeom;
	symGeom.mode = xtpms::OrthoSymmetryMode::Eighth;
	xtpms::SymRebuildStats stGeom;
	symGeom.rebuild(meshGeom, &stGeom);
	std::cout << "[PeriodDrift] geometry-rebuild after nudge bnd="
			  << countBoundaryEdges(meshGeom) << " chi=" << eulerChi(meshGeom) << "\n";

	xtpms::SymmetryPatch sym1;
	sym1.mode = xtpms::OrthoSymmetryMode::Eighth;
	xtpms::SymRebuildStats st;
	sym1.rebuild(mesh, &st, &locks);
	EXPECT_EQ(countBoundaryEdges(mesh), 0) << "Eighth rebuild must close after period drift (with locks)";
	EXPECT_EQ(eulerChi(mesh), chi0) << "Eighth rebuild must preserve χ after period drift (with locks)";
	EXPECT_EQ(st.rejected, 0);
}

// rebuild(rebuild(x)) must be idempotent on an already-closed symmetric cell:
// same χ, bnd==0. Covers the 001 seed abort where discovery warm.rebuild closed
// the cell, then tailorADC's initial symmetrize rebuilt again without pe/mi locks
// and opened (bnd=3816, χ −10→−12).
TEST(SymmetryPatch, EighthRebuildIdempotentOnClosedCell) {
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedSchwarzP(hp, 24);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	const int chiSeed = eulerChi(mesh);
	ASSERT_EQ(chiSeed, -4);

	xtpms::SymmetryPatch sym0;
	sym0.mode = xtpms::OrthoSymmetryMode::Eighth;
	xtpms::SymRebuildStats st0;
	sym0.rebuild(mesh, &st0);
	ASSERT_EQ(countBoundaryEdges(mesh), 0) << "first rebuild must close";
	ASSERT_EQ(eulerChi(mesh), chiSeed);
	const int nv1 = static_cast<int>(mesh.n_vertices());
	const int nf1 = static_cast<int>(mesh.n_faces());
	const int chi1 = eulerChi(mesh);
	const auto locks = sym0.exportRemeshLocks();
	ASSERT_EQ(static_cast<int>(locks.size()), nv1);
	int nPe = 0, nMi = 0;
	for (auto L : locks) {
		if (L & static_cast<xtpms::SymPlaneLock>(xtpms::kSymLockPx | xtpms::kSymLockPy |
												   xtpms::kSymLockPz))
			++nPe;
		if (L & static_cast<xtpms::SymPlaneLock>(xtpms::kSymLockCx | xtpms::kSymLockCy |
												   xtpms::kSymLockCz))
			++nMi;
	}
	ASSERT_GT(nPe, 0) << "closed Eighth cell must tag period-face verts";
	ASSERT_GT(nMi, 0) << "closed Eighth cell must tag mirror-plane verts";
	std::cout << "[idempotent] after1 nv=" << nv1 << " nf=" << nf1 << " chi=" << chi1
			  << " peTagged=" << nPe << " miTagged=" << nMi << "\n";

	// (A) Explicit lock handoff — tailorADC / remesh path.
	{
		xtpms::PeriodicTriMesh m = mesh;
		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		xtpms::SymRebuildStats st;
		sym.rebuild(m, &st, &locks);
		EXPECT_EQ(countBoundaryEdges(m), 0) << "lock-handoff second rebuild must stay closed";
		EXPECT_EQ(eulerChi(m), chi1) << "lock-handoff second rebuild must preserve χ";
		EXPECT_EQ(static_cast<int>(m.n_vertices()), nv1);
		EXPECT_EQ(static_cast<int>(m.n_faces()), nf1);
		EXPECT_EQ(st.rejected, 0);
	}

	// (B) Bare rebuild(rebuild(x)) on the same mesh — v:inSymLock written by rebuild #1.
	{
		OpenMesh::VPropHandleT<std::uint16_t> prop;
		ASSERT_TRUE(mesh.get_property_handle(prop, "v:inSymLock"))
			<< "first rebuild must leave v:inSymLock on the mesh for idempotent re-entry";
		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		xtpms::SymRebuildStats st;
		sym.rebuild(mesh, &st); // no explicit locks
		EXPECT_EQ(countBoundaryEdges(mesh), 0) << "bare second rebuild must stay closed";
		EXPECT_EQ(eulerChi(mesh), chi1) << "bare second rebuild must preserve χ";
		EXPECT_EQ(static_cast<int>(mesh.n_vertices()), nv1);
		EXPECT_EQ(static_cast<int>(mesh.n_faces()), nf1);
		EXPECT_EQ(st.rejected, 0);
	}
}

TEST(SymmetryPatch, EighthRebuildPreservesChiOnPrerebuildDumps) {
	const Vec3d hp(0.5, 0.5, 0.5);
	const Eigen::Vector3d period(1.0, 1.0, 1.0);
	int chiExpect = -6; // overridden per dump from loaded mesh χ
	std::vector<std::filesystem::path> dumps;
	if (const char* dir = std::getenv("XTPMS_EIGHTH_DUMP_DIR")) {
		for (auto& e : std::filesystem::directory_iterator(dir)) {
			const auto name = e.path().filename().string();
			if (e.path().extension() == ".obj" && name.find("prerebuild") != std::string::npos &&
				name.find("_domain") == std::string::npos)
				dumps.push_back(e.path());
		}
		std::sort(dumps.begin(), dumps.end());
	}
	const auto localDir = std::filesystem::path("tests/data/symmetry_eighth");
	if (dumps.empty() && std::filesystem::exists(localDir)) {
		for (auto& e : std::filesystem::directory_iterator(localDir)) {
			if (e.path().extension() == ".obj" &&
				e.path().filename().string().find("_domain") == std::string::npos)
				dumps.push_back(e.path());
		}
	}
	if (dumps.empty()) {
		GTEST_SKIP() << "set XTPMS_EIGHTH_DUMP_DIR or add tests/data/symmetry_eighth/*.obj";
	}

	auto loadLocks = [](const std::filesystem::path& objPath, std::size_t nv)
		-> std::vector<std::uint16_t> {
		const auto lockPath = objPath.parent_path() /
							  (objPath.stem().string() + "_locks.txt");
		std::vector<std::uint16_t> locks;
		std::ifstream in(lockPath);
		if (!in)
			return locks;
		std::string line;
		while (std::getline(in, line)) {
			if (line.empty() || line[0] == '#')
				continue;
			locks.push_back(static_cast<std::uint16_t>(std::stoul(line)));
		}
		if (locks.size() != nv) {
			std::cout << "[eighth-dump] locks size " << locks.size() << " != nv " << nv
					  << " for " << lockPath << " — ignoring\n";
			locks.clear();
		}
		return locks;
	};

	for (const auto& path : dumps) {
		xtpms::PeriodicTriMesh mesh;
		ASSERT_TRUE(OpenMesh::IO::read_mesh(mesh, path.string())) << path;
		mesh.setHalfPeriod(hp);
		ASSERT_EQ(countBoundaryEdges(mesh), 0) << path;
		chiExpect = eulerChi(mesh);
		ASSERT_TRUE(chiExpect == -4 || chiExpect == -6 || chiExpect == -10)
			<< path << " unexpected chi=" << chiExpect;

		auto locks = loadLocks(path, mesh.n_vertices());
		const bool haveLocks = !locks.empty();
		std::cout << "[eighth-dump] " << path.filename().string()
				  << " nv=" << mesh.n_vertices() << " chi0=" << chiExpect
				  << (haveLocks ? " WITH locks" : " WITHOUT locks (geometry classify)") << "\n";

		// Classify pe coverage of locks (ridge second axis) when present.
		if (haveLocks) {
			int nPe = 0, nMultiPe = 0, nMirrorPe = 0;
			for (auto L : locks) {
				int nP = 0, nM = 0;
				for (int a = 0; a < 3; ++a) {
					if (L & static_cast<xtpms::SymPlaneLock>(xtpms::kSymLockPx << a))
						++nP;
					if (L & static_cast<xtpms::SymPlaneLock>(xtpms::kSymLockCx << a))
						++nM;
				}
				if (nP)
					++nPe;
				if (nP >= 2)
					++nMultiPe;
				if (nP && nM)
					++nMirrorPe;
			}
			std::cout << "[eighth-dump] lock peVerts=" << nPe << " multiAxisPe=" << nMultiPe
					  << " mirror∩period=" << nMirrorPe << "\n";
		}

		xtpms::PeriodicTriMesh meshGeom = mesh;
		xtpms::SymmetryPatch symGeom;
		symGeom.mode = xtpms::OrthoSymmetryMode::Eighth;
		xtpms::SymRebuildStats stGeom;
		symGeom.rebuild(meshGeom, &stGeom);
		const int bndGeom = countBoundaryEdges(meshGeom);
		const int chiGeom = eulerChi(meshGeom);
		std::cout << "[eighth-dump] geometry-rebuild bnd=" << bndGeom << " chi=" << chiGeom
				  << " rejected=" << stGeom.rejected << "\n";

		// Boundary-edge taxonomy on geometry rebuild (iter9: 292 slits).
		if (bndGeom > 0) {
			int missingPe = 0, notNearPeriod = 0, complexLikely = 0;
			constexpr double peEps = 1e-5;
			auto nearPeriod = [&](const Eigen::Vector3d& p) {
				for (int a = 0; a < 3; ++a) {
					if (std::abs(p[a]) <= peEps || std::abs(p[a] - period[a]) <= peEps)
						return true;
				}
				return false;
			};
			for (auto eh : meshGeom.edges()) {
				if (!meshGeom.is_boundary(eh))
					continue;
				auto he = meshGeom.halfedge_handle(eh, 0);
				auto va = meshGeom.from_vertex_handle(he);
				auto vb = meshGeom.to_vertex_handle(he);
				const Eigen::Vector3d a = xtpms::toEig(meshGeom.point(va));
				const Eigen::Vector3d b = xtpms::toEig(meshGeom.point(vb));
				const bool peA = nearPeriod(a), peB = nearPeriod(b);
				if (peA || peB)
					++missingPe;
				else
					++notNearPeriod;
				// Complex-edge leftovers often sit off period after failed add_face / disk-split.
				if (stGeom.rejected > 0 && !peA && !peB)
					++complexLikely;
			}
			std::cout << "[eighth-dump] bnd-taxonomy missingPeNear=" << missingPe
					  << " notNearPeriod=" << notNearPeriod
					  << " complexLikely(off-period,rejected>0)=" << complexLikely
					  << " rejectedFaces=" << stGeom.rejected << "\n";
		}

		xtpms::SymmetryPatch sym;
		sym.mode = xtpms::OrthoSymmetryMode::Eighth;
		xtpms::SymRebuildStats st;
		if (haveLocks)
			sym.rebuild(mesh, &st, &locks);
		else
			sym.rebuild(mesh, &st);
		EXPECT_EQ(countBoundaryEdges(mesh), 0) << path;
		EXPECT_EQ(eulerChi(mesh), chiExpect) << path;
		EXPECT_EQ(st.rejected, 0) << path;
		EXPECT_EQ(st.boundaryEdges, 0) << path;
		if (haveLocks) {
			std::cout << "[eighth-dump] lock-rebuild bnd=" << countBoundaryEdges(mesh)
					  << " chi=" << eulerChi(mesh) << " rejected=" << st.rejected << "\n";
		}
	}
}
TEST(SymmetryPatch, Cubic48RebuildClosesPeriodicSeam) {
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedSchwarzP(hp, 16);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	const double area0 = meshArea(mesh);
	double apac0 = 0.0;
	{
		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d u;
		apac0 = xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
	}

	xtpms::PeriodicTriMesh eighth = mesh;
	{
		xtpms::SymmetryPatch sym8;
		sym8.mode = xtpms::OrthoSymmetryMode::Eighth;
		sym8.rebuild(eighth);
	}
	const double area8 = meshArea(eighth);
	double apac8 = 0.0;
	{
		auto geom = xtpms::computeVertexGeometry(eighth);
		Eigen::MatrixX3d u;
		apac8 = xtpms::solveAsymptoticConductivity(eighth, geom, u).trace() / 3.0;
	}

	xtpms::SymmetryPatch sym;
	sym.mode = xtpms::OrthoSymmetryMode::Cubic48;
	sym.rebuild(mesh);

	EXPECT_EQ(countBoundaryEdges(mesh), 0) << "Oh/48 rebuild must close the periodic seam";
	EXPECT_EQ(eulerChi(mesh), -4);
	EXPECT_GT(sym.octantVertices(), 0);
	EXPECT_GT(mesh.n_faces(), 0u);
	const double area48 = meshArea(mesh);
	double apac48 = 0.0;
	{
		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d u;
		apac48 = xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
	}
	std::cout << std::setprecision(8) << "[cubic] P area0=" << area0 << " area8=" << area8
			  << " area48=" << area48 << " apac0=" << apac0 << " apac8=" << apac8
			  << " apac48=" << apac48 << "\n";
	EXPECT_NEAR(area48, area8, 0.05 * area8) << "Oh/48 welded area should match 1/8";
	EXPECT_NEAR(apac48, apac8, 0.05) << "Oh/48 AAC should match 1/8 on P";

	// Projected sensitivity: normal to axis mirrors vanishes; on x=y, fx==fy.
	std::vector<Eigen::Vector3d> field(mesh.n_vertices(), Eigen::Vector3d(1.0, 0.5, 0.25));
	sym.project(field);
	int mirrorHit = 0, diagHit = 0;
	for (auto vh : mesh.vertices()) {
		const Eigen::Vector3d q = xtpms::toEig(mesh.point(vh)) - Eigen::Vector3d(0.5, 0.5, 0.5);
		const auto &f = field[static_cast<std::size_t>(vh.idx())];
		for (int a = 0; a < 3; ++a) {
			if (std::abs(q[a]) < 1e-4 || std::abs(q[a] - 0.5) < 1e-4) {
				++mirrorHit;
				EXPECT_NEAR(f[a], 0.0, 1e-8);
			}
		}
		if (std::abs(q[0] - q[1]) < 1e-4 && q[0] > 1e-4 && q[1] > 1e-4) {
			++diagHit;
			EXPECT_NEAR(f[0], f[1], 1e-8);
		}
	}
	EXPECT_GT(mirrorHit, 0);
	EXPECT_GT(diagHit, 0);
}

TEST(PeriodicMesh, SetLatticeFlipsLeftHanded) {
	Eigen::Matrix3d A = sampleSkewLattice();
	ASSERT_GT(A.determinant(), 0.0);
	A.col(2) = -A.col(2);
	ASSERT_LT(A.determinant(), 0.0);

	xtpms::PeriodicTriMesh mesh;
	mesh.setLattice(A);
	EXPECT_GT(mesh.lattice().determinant(), 0.0);
	EXPECT_NEAR((mesh.lattice().col(0) - A.col(0)).norm(), 0.0, 1e-12);
	EXPECT_NEAR((mesh.lattice().col(1) - A.col(1)).norm(), 0.0, 1e-12);
	EXPECT_NEAR((mesh.lattice().col(2) + A.col(2)).norm(), 0.0, 1e-12);

	Eigen::Matrix3d B = A;
	EXPECT_TRUE(xtpms::PeriodicTriMesh::makeLatticeRightHanded(B));
	EXPECT_FALSE(xtpms::PeriodicTriMesh::makeLatticeRightHanded(B));
	EXPECT_GT(B.determinant(), 0.0);
}

TEST(DelaunayRemesh, SkewGyroidRemeshPreservesClosed) {
	auto mesh = makeSkewClosedGyroid(16);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_FALSE(mesh.isOrthogonalLattice());

	xtpms::RemeshOptions opts;
	opts.outerIter = 1;
	opts.innerIter = 3;
	ASSERT_TRUE(xtpms::delaunayRemesh(mesh, opts));
	EXPECT_EQ(countBoundaryEdges(mesh), 0) << "skew remesh should keep a closed periodic mesh";
	EXPECT_GT(mesh.n_faces(), 0u);
	EXPECT_FALSE(mesh.isOrthogonalLattice());
}

TEST(PeriodicMeshPeriodize, SkewGyroidPeriodizeFromClosed) {
	auto srcMesh = makeSkewClosedGyroid(12);
	ASSERT_EQ(countBoundaryEdges(srcMesh), 0);
	const Eigen::Matrix3d A = srcMesh.lattice();

	xtpms::PeriodicTriMesh mesh;
	mesh.setLattice(A);
	xtpms::PeriodizeOptions popt;
	popt.mcCellsPerAxis = 16;
	popt.mcVoxelDilateLayers = 3;
	mesh.periodizeFrom(srcMesh, popt);
	ASSERT_GT(mesh.n_faces(), 0u);
	EXPECT_FALSE(mesh.isOrthogonalLattice());

	mesh.mergePeriodBoundary();
	EXPECT_EQ(countBoundaryEdges(mesh), 0) << "skew periodizeFrom + merge should close";
	EXPECT_GT(mesh.lattice().determinant(), 0.0);
}

TEST(DelaunayRemesh, GyroidRemeshPreservesClosed) {
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedGyroid(hp);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_GT(mesh.n_faces(), 0u);

	int facesBefore = static_cast<int>(mesh.n_faces());

	xtpms::RemeshOptions opts;
	opts.outerIter = 1;
	opts.innerIter = 3;
	xtpms::delaunayRemesh(mesh, opts);

	EXPECT_GT(mesh.n_vertices(), 0u);
	EXPECT_GT(mesh.n_faces(), 0u);

	OpenMesh::IO::write_mesh(mesh, "gyroid_after_remesh.obj");
}

// scale=1 must reproduce array-11064900 densify sizing:
//   flat = 0.05·meanPeriod, minL = clamp(0.35·neck, 0.008·P, 0.0225·P), adaptEps=1.
// Struct default adaptiveEps must not leak the old 0.6 sentinel.
TEST(RemeshDefaults, ScaleOneMatchesArray11064900Semantics) {
	const Vec3d hp(0.5, 0.5, 0.5);
	auto pMesh = makeClosedSchwarzP(hp, 16);
	auto cyl = makeClosedAxisCylinders(hp, 0.34, 16);
	ASSERT_EQ(countBoundaryEdges(pMesh), 0);
	ASSERT_EQ(countBoundaryEdges(cyl), 0);

	EXPECT_DOUBLE_EQ(xtpms::RemeshOptions{}.adaptiveEps, 1.0);
	EXPECT_NEAR(xtpms::ohSkeletonCoarsenLength(1.0, 1.0), 0.08, 1e-14);
	EXPECT_NEAR(xtpms::ohSkeletonCoarsenLength(1.0, 2.0), 0.16, 1e-14);

	for (auto* mesh : {&pMesh, &cyl}) {
		const double meanPeriod = std::cbrt(mesh->latticeVolume());
		const double neck = xtpms::estimateMinNeckRadius(*mesh);
		const double expectMin =
			std::clamp(0.35 * neck, 0.008 * meanPeriod, 0.0225 * meanPeriod);
		const auto d1 = xtpms::defaultRemeshOptions(*mesh, 1.0);
		EXPECT_NEAR(d1.targetLength, 0.05 * meanPeriod, 1e-14);
		EXPECT_NEAR(d1.minLength, expectMin, 1e-14);
		EXPECT_DOUBLE_EQ(d1.adaptiveEps, 1.0);
		EXPECT_DOUBLE_EQ(d1.targetLengthScale, 1.0);

		const auto d2 = xtpms::defaultRemeshOptions(*mesh, 2.0);
		EXPECT_NEAR(d2.targetLength, 2.0 * d1.targetLength, 1e-14);
		EXPECT_NEAR(d2.minLength, 2.0 * d1.minLength, 1e-14);
		EXPECT_DOUBLE_EQ(d2.targetLengthScale, 2.0);

		// Unscaled overload / scale omitted ≡ scale 1.
		const auto d0 = xtpms::defaultRemeshOptions(*mesh);
		EXPECT_NEAR(d0.targetLength, d1.targetLength, 1e-14);
		EXPECT_NEAR(d0.minLength, d1.minLength, 1e-14);
	}

	// Remesh pass at scale=1 on coarse P MC: may refine toward flat=0.05; stay closed.
	{
		auto mesh = pMesh;
		const int nv0 = int(mesh.n_vertices());
		auto ro = xtpms::defaultRemeshOptions(mesh, 1.0);
		EXPECT_NEAR(ro.targetLength, 0.05, 1e-14);
		EXPECT_NEAR(ro.minLength,
					std::clamp(0.35 * xtpms::estimateMinNeckRadius(mesh), 0.008, 0.0225),
					1e-14);
		ro.outerIter = 2;
		ro.innerIter = 5;
		ASSERT_TRUE(xtpms::delaunayRemesh(mesh, ro));
		const int nv1 = int(mesh.n_vertices());
		std::cout << std::setprecision(17) << "[RemeshDefaults] P remesh scale=1 nv " << nv0
				  << "->" << nv1 << " flat=" << ro.targetLength << " min=" << ro.minLength
				  << "\n";
		EXPECT_EQ(countBoundaryEdges(mesh), 0);
		EXPECT_GT(nv1, 0);
	}

	// AAC/nv: scale=1 auto path (targetLength<0) == explicit 11064900 lengths.
	{
		auto runArm = [&](const char* tag, bool useScale) {
			auto mesh = cyl;
			xtpms::TailorADCOptions opts;
			opts.objectiveType = "apac";
			opts.enableRemesh = true;
			opts.remeshInterval = 5;
			opts.enableSurgery = false;
			opts.maxIter = 10;
			opts.maxStep = 0.05;
			opts.mcfWeight = 0.1;
			opts.convergeTol = 1e-5;
			opts.nfLimit = 300000;
			opts.remeshOpts.outerIter = 1;
			opts.remeshOpts.innerIter = 5;
			if (useScale) {
				opts.remeshOpts.targetLength = -1.0;
				opts.remeshOpts.minLength = -1.0;
				opts.remeshOpts.adaptiveEps = 1.0;
				opts.remeshOpts.targetLengthScale = 1.0;
			} else {
				const auto d = xtpms::defaultRemeshOptions(mesh); // 11064900 formula
				opts.remeshOpts.targetLength = d.targetLength;
				opts.remeshOpts.minLength = d.minLength;
				opts.remeshOpts.adaptiveEps = 1.0;
				opts.remeshOpts.targetLengthScale = 1.0;
			}
			double aac0 = 0.0;
			{
				auto geom = xtpms::computeVertexGeometry(mesh);
				Eigen::MatrixX3d u;
				aac0 = xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
			}
			const int nv0 = int(mesh.n_vertices());
			xtpms::tailorADC(mesh, opts);
			double aac1 = 0.0;
			{
				auto geom = xtpms::computeVertexGeometry(mesh);
				Eigen::MatrixX3d u;
				aac1 = xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
			}
			std::cout << std::setprecision(17) << "[RemeshDefaults] " << tag
					  << " flat=" << xtpms::defaultRemeshOptions(cyl, 1.0).targetLength
					  << " minL=" << xtpms::defaultRemeshOptions(cyl, 1.0).minLength
					  << " nv " << nv0 << "->" << mesh.n_vertices() << " AAC " << aac0 << "->"
					  << aac1 << "\n";
			return std::make_tuple(int(mesh.n_vertices()), aac1);
		};
		const auto [nvA, aacA] = runArm("scale1_auto", true);
		const auto [nvE, aacE] = runArm("explicit_11064900", false);
		EXPECT_EQ(nvA, nvE);
		EXPECT_NEAR(aacA, aacE, 1e-12);
	}
}

// ──────────────────────────────────────────────────────────
// Remesh + merge pipeline diagnostic tests
// ──────────────────────────────────────────────────────────

TEST(PipelineDiag, RemeshThenMerge_StepByStep) {
	const Vec3d hp(0.5, 0.7, 0.4);
	auto mesh = makeClosedGyroid(hp, 16);

	std::cout << "[step0] after makeClosedGyroid: nv=" << mesh.n_vertices()
			  << " nf=" << mesh.n_faces() << " boundary_edges=" << countBoundaryEdges(mesh) << "\n";
	ASSERT_EQ(countBoundaryEdges(mesh), 0) << "initial mesh should be closed";
	OpenMesh::IO::write_mesh(mesh, "diag_step0_closed.obj");

	// One remesh pass
	xtpms::RemeshOptions ropts;
	ropts.outerIter = 1;
	ropts.innerIter = 3;
	xtpms::delaunayRemesh(mesh, ropts);

	int bndAfterRemesh = countBoundaryEdges(mesh);
	std::cout << "[step1] after remesh: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " boundary_edges=" << bndAfterRemesh << "\n";
	OpenMesh::IO::write_mesh(mesh, "diag_step1_after_remesh.obj");

	if (bndAfterRemesh > 0) {
		std::cout << "[step1] remesh introduced " << bndAfterRemesh
				  << " boundary edges — need merge\n";

		// Inspect boundary vertex distribution
		int bndVerts = 0;
		for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
			if (mesh.is_boundary(*v_it))
				++bndVerts;
		}
		std::cout << "[step1] boundary vertices: " << bndVerts << "\n";

		// Attempt merge
		xtpms::MergeBoundaryOptions mopt;
		mesh.mergePeriodBoundary(mopt);

		int bndAfterMerge = countBoundaryEdges(mesh);
		std::cout << "[step2] after merge: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
				  << " boundary_edges=" << bndAfterMerge << "\n";
		OpenMesh::IO::write_mesh(mesh, "diag_step2_after_merge.obj");
	} else {
		std::cout << "[step1] mesh still closed after remesh — no merge needed\n";
	}

	// Simulate one normal-displacement step
	for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
		auto p = mesh.point(*v_it);
		p[2] += 0.001; // tiny displacement
		mesh.set_point(*v_it, p);
	}

	// Remesh again
	xtpms::delaunayRemesh(mesh, ropts);
	int bnd2 = countBoundaryEdges(mesh);
	std::cout << "[step3] after 2nd remesh: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " boundary_edges=" << bnd2 << "\n";
	OpenMesh::IO::write_mesh(mesh, "diag_step3_after_remesh2.obj");

	EXPECT_GT(mesh.n_faces(), 0u);
}

TEST(PipelineDiag, RemeshSizeStability) {
	const Vec3d hp(0.5, 0.7, 0.4);
	auto mesh = makeClosedGyroid(hp, 16);
	int nv0 = static_cast<int>(mesh.n_vertices());
	int nf0 = static_cast<int>(mesh.n_faces());
	{
		int E0 = static_cast<int>(mesh.n_edges());
		std::cout << "initial: nv=" << nv0 << " nf=" << nf0 << " ne=" << E0
				  << " euler=" << (nv0 - E0 + nf0) << " bnd=" << countBoundaryEdges(mesh) << "\n";
	}

	// Automatic targetLength
	xtpms::RemeshOptions ropts;
	ropts.outerIter = 1;
	ropts.innerIter = 3;
	xtpms::delaunayRemesh(mesh, ropts);
	std::cout << "auto remesh: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " bnd=" << countBoundaryEdges(mesh) << "\n";
	EXPECT_EQ(countBoundaryEdges(mesh), 0);
	OpenMesh::IO::write_mesh(mesh, "diag_remesh_auto.obj");

	// Fixed targetLength remesh x3; check Euler conservation and size stability
	mesh = makeClosedGyroid(hp, 16);
	int eulerInit = static_cast<int>(mesh.n_vertices()) - static_cast<int>(mesh.n_edges()) +
					static_cast<int>(mesh.n_faces());
	std::cout << "Euler initial = " << eulerInit << "\n";
	ropts.targetLength = 0.08;
	for (int i = 0; i < 3; ++i) {
		xtpms::delaunayRemesh(mesh, ropts);
		int bnd = countBoundaryEdges(mesh);
		int V = static_cast<int>(mesh.n_vertices());
		int E = static_cast<int>(mesh.n_edges());
		int F = static_cast<int>(mesh.n_faces());
		int euler = V - E + F;
		std::cout << "fixed remesh #" << i << ": nv=" << V << " nf=" << F << " euler=" << euler
				  << " bnd=" << bnd << "\n";
		EXPECT_EQ(bnd, 0) << "remesh should preserve closed mesh";
		EXPECT_EQ(euler, eulerInit) << "remesh should preserve Euler characteristic";
	}
	OpenMesh::IO::write_mesh(mesh, "diag_remesh_fixed3x.obj");
}

TEST(PipelineDiag, RemeshBoundaryDiagnostic) {
	// Test whether remesh creates boundary edges across resolutions/periods
	struct TestCase {
		Vec3d hp;
		int res;
		double targetLen;
	};
	std::vector<TestCase> cases = {
		{{0.5, 0.5, 0.5}, 12, 0.06},
		{{0.5, 0.5, 0.5}, 16, 0.04},
		{{0.5, 0.7, 0.4}, 12, 0.06},
		{{0.5, 0.7, 0.4}, 16, 0.05},
		{{0.3, 0.3, 0.3}, 16, 0.03},
	};

	for (std::size_t ci = 0; ci < cases.size(); ++ci) {
		auto& tc = cases[ci];
		auto mesh = makeClosedGyroid(tc.hp, tc.res);
		int bndBefore = countBoundaryEdges(mesh);
		int eulerBefore = static_cast<int>(mesh.n_vertices()) - static_cast<int>(mesh.n_edges()) +
						  static_cast<int>(mesh.n_faces());
		ASSERT_EQ(bndBefore, 0) << "case " << ci << " initial mesh not closed";

		xtpms::RemeshOptions ropts;
		ropts.outerIter = 1;
		ropts.innerIter = 3;
		ropts.targetLength = tc.targetLen;
		xtpms::delaunayRemesh(mesh, ropts);

		int bndAfter = countBoundaryEdges(mesh);
		int eulerAfter = static_cast<int>(mesh.n_vertices()) - static_cast<int>(mesh.n_edges()) +
						 static_cast<int>(mesh.n_faces());

		std::cout << "case " << ci << " hp=(" << tc.hp[0] << "," << tc.hp[1] << "," << tc.hp[2]
				  << ") res=" << tc.res << " tgtLen=" << tc.targetLen
				  << ": nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces() << " bnd=" << bndAfter
				  << " euler=" << eulerAfter << "\n";

		if (bndAfter > 0) {
			// Diagnostic: dump mesh for inspection
			std::string fname = "diag_remesh_bnd_case" + std::to_string(ci) + ".obj";
			OpenMesh::IO::write_mesh(mesh, fname);
			std::cout << "  -> saved " << fname << " for inspection\n";

			// Collect boundary statistics
			int bndVerts = 0;
			for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
				if (mesh.is_boundary(*v_it))
					++bndVerts;
			}
			std::cout << "  -> boundary verts=" << bndVerts << "\n";
		}

		EXPECT_EQ(bndAfter, 0) << "case " << ci << " remesh should not produce boundary edges";
		EXPECT_EQ(eulerAfter, eulerBefore) << "case " << ci << " Euler should be preserved";
	}
}

TEST(PipelineDiag, RemeshVisualCheck) {
	const Vec3d hp(0.5, 0.7, 0.4);
	auto mesh = makeClosedGyroid(hp, 16);
	mesh.saveUnitCell("remesh_vis_step0.obj");

	// Compute initial average edge length
	double totalEdgeLen = 0;
	int edgeCnt = 0;
	for (auto e_it = mesh.edges_begin(); e_it != mesh.edges_end(); ++e_it) {
		auto he = mesh.halfedge_handle(*e_it, 0);
		auto d = mesh.point(mesh.to_vertex_handle(he)) - mesh.point(mesh.from_vertex_handle(he));
		auto w = mesh.wrapVector(d);
		totalEdgeLen += w.norm();
		++edgeCnt;
	}
	double avgLen = totalEdgeLen / edgeCnt;
	std::cout << "step0: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " avgEdgeLen=" << avgLen << "\n";

	xtpms::RemeshOptions ropts;
	ropts.outerIter = 1;
	ropts.innerIter = 3;
	ropts.targetLength = avgLen;
	ropts.debugOutputDir = ".";

	// Run one remesh pass to dump per-substep debug meshes
	for (int i = 0; i < 1; ++i) {
		auto t0 = std::chrono::high_resolution_clock::now();
		xtpms::delaunayRemesh(mesh, ropts);
		auto t1 = std::chrono::high_resolution_clock::now();
		double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
		mesh.saveUnitCell("remesh_vis_step" + std::to_string(i + 1) + ".obj");
		std::cout << "step" << (i + 1) << ": nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
				  << " bnd=" << countBoundaryEdges(mesh) << " time=" << ms << "ms\n";
	}
	EXPECT_EQ(countBoundaryEdges(mesh), 0);
}

TEST(PipelineDiag, RemeshNonManifoldCheck) {
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedGyroid(hp, 16);
	xtpms::RemeshOptions ropts;
	ropts.outerIter = 1;
	ropts.innerIter = 3;
	ropts.targetLength = 0.06;

	xtpms::delaunayRemesh(mesh, ropts);

	// Check for non-manifold vertices
	int nonManifoldV = 0;
	for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
		// OpenMesh non-manifold cue: closed meshes should have no boundary vertices
		if (mesh.is_boundary(*v_it))
			++nonManifoldV;
	}
	std::cout << "after remesh: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " non-manifold=" << nonManifoldV << " bnd=" << countBoundaryEdges(mesh) << "\n";
	EXPECT_EQ(nonManifoldV, 0);
	EXPECT_EQ(countBoundaryEdges(mesh), 0);
}

TEST(AsymptoticConductivity, SensitivityFiniteDifference) {
	// Validate sensitivity on a periodic surface far from a TPMS
	// Strongly perturbed Schwarz P: cos(pi x)+cos(pi y)+cos(pi z) + 0.4*sin(2 pi x)sin(pi y) = 0
	const Vec3d hp(1.0, 1.0, 1.0);
	auto levelSet = [](double x, double y, double z) {
		double px = M_PI * x, py = M_PI * y, pz = M_PI * z;
		return std::cos(px) + std::cos(py) + std::cos(pz) + 0.4 * std::sin(2 * px) * std::sin(py);
	};
	auto src = makeTPMSMC(hp, levelSet, 40); // densify to res=40
	auto mesh = makeClosedTPMS(hp, src);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);

	// Remesh to improve mesh quality
	for (int round = 0; round < 3; ++round) {
		xtpms::RemeshOptions ropts;
		ropts.outerIter = 2;
		ropts.innerIter = 5;
		xtpms::delaunayRemesh(mesh, ropts);
		bool hasBnd = false;
		for (auto e_it = mesh.edges_begin(); e_it != mesh.edges_end() && !hasBnd; ++e_it)
			if (mesh.is_boundary(*e_it))
				hasBnd = true;
		if (hasBnd)
			mesh.mergePeriodBoundary();
	}
	ASSERT_EQ(countBoundaryEdges(mesh), 0);

	// Project onto the implicit level set along the normal via bisection
	{
		auto geomProj = xtpms::computeVertexGeometry(mesh);
		for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
			int vi = (*v_it).idx();
			Eigen::Vector3d p(static_cast<double>(mesh.point(*v_it)[0]),
							  static_cast<double>(mesh.point(*v_it)[1]),
							  static_cast<double>(mesh.point(*v_it)[2]));
			Eigen::Vector3d n = geomProj.vertexNormals[static_cast<std::size_t>(vi)];
			double f0 = levelSet(p[0], p[1], p[2]);
			// Bisection: find t such that levelSet(p + t*n) = 0
			double tlo = -0.1, thi = 0.1;
			double flo = levelSet(p[0] + tlo * n[0], p[1] + tlo * n[1], p[2] + tlo * n[2]);
			double fhi = levelSet(p[0] + thi * n[0], p[1] + thi * n[1], p[2] + thi * n[2]);
			if (flo * fhi < 0) {
				for (int iter = 0; iter < 50; ++iter) {
					double tmid = (tlo + thi) / 2.0;
					double fmid =
						levelSet(p[0] + tmid * n[0], p[1] + tmid * n[1], p[2] + tmid * n[2]);
					if (fmid * flo < 0) {
						thi = tmid;
						fhi = fmid;
					} else {
						tlo = tmid;
						flo = fmid;
					}
				}
				double t = (tlo + thi) / 2.0;
				mesh.set_point(*v_it,
							   Vec3d(static_cast<xtpms::DefaultTriMesh::Scalar>(p[0] + t * n[0]),
									 static_cast<xtpms::DefaultTriMesh::Scalar>(p[1] + t * n[1]),
									 static_cast<xtpms::DefaultTriMesh::Scalar>(p[2] + t * n[2])));
			} else if (std::abs(f0) > 1e-10) {
				// If the bisection bracket has no root, take a Newton step
				double gx = -M_PI * std::sin(M_PI * p[0]) +
							0.4 * 2 * M_PI * std::cos(2 * M_PI * p[0]) * std::sin(M_PI * p[1]);
				double gy = -M_PI * std::sin(M_PI * p[1]) +
							0.4 * std::sin(2 * M_PI * p[0]) * M_PI * std::cos(M_PI * p[1]);
				double gz = -M_PI * std::sin(M_PI * p[2]);
				Eigen::Vector3d grad(gx, gy, gz);
				double dn = grad.dot(n);
				if (std::abs(dn) > 1e-12) {
					double t = -f0 / dn;
					if (std::abs(t) < 0.1) {
						mesh.set_point(
							*v_it,
							Vec3d(static_cast<xtpms::DefaultTriMesh::Scalar>(p[0] + t * n[0]),
								  static_cast<xtpms::DefaultTriMesh::Scalar>(p[1] + t * n[1]),
								  static_cast<xtpms::DefaultTriMesh::Scalar>(p[2] + t * n[2])));
					}
				}
			}
		}
		// Check projection quality
		double maxErr = 0;
		for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
			auto p = mesh.point(*v_it);
			double f = levelSet(
				static_cast<double>(p[0]), static_cast<double>(p[1]), static_cast<double>(p[2]));
			maxErr = std::max(maxErr, std::abs(f));
		}
		std::cout << "After projection: max level set error = " << maxErr << "\n";
	}

	// saveUnitCell with per-vertex scalar field
	auto saveUnitCellWithScalar = [](const xtpms::PeriodicTriMesh& m,
									 const Eigen::VectorXd& scalar,
									 const std::string& filename) {
		const double L[3] = {
			2.0 * m.halfPeriod()[0], 2.0 * m.halfPeriod()[1], 2.0 * m.halfPeriod()[2]};
		const double hp[3] = {
			(double)m.halfPeriod()[0], (double)m.halfPeriod()[1], (double)m.halfPeriod()[2]};
		const int nv = (int)m.n_vertices();

		// Wrap original vertices into [0, L)
		std::vector<std::array<double, 3>> verts(nv);
		for (auto v = m.vertices_begin(); v != m.vertices_end(); ++v) {
			auto& p = m.point(*v);
			auto& vv = verts[(*v).idx()];
			for (int a = 0; a < 3; ++a) {
				double pi = (double)p[a];
				while (pi < -1e-8)
					pi += L[a];
				while (pi > L[a] + 1e-8)
					pi -= L[a];
				vv[a] = pi;
			}
		}

		// Unwrap face-by-face; record duplicated vertices and their original indices
		struct F3 {
			int v[3];
		};
		std::vector<F3> faces;
		std::vector<std::array<double, 3>> extraVerts;
		std::vector<int> extraOrigIdx; // original vertex index for each extra vertex

		for (auto f = m.faces_begin(); f != m.faces_end(); ++f) {
			auto fv = m.cfv_iter(*f);
			int idx[3];
			idx[0] = (*fv).idx();
			++fv;
			idx[1] = (*fv).idx();
			++fv;
			idx[2] = (*fv).idx();
			std::array<double, 3> p[3];
			p[0] = verts[idx[0]];
			for (int k = 1; k < 3; ++k) {
				p[k] = verts[idx[k]];
				for (int a = 0; a < 3; ++a) {
					double d = p[k][a] - p[0][a];
					if (d > hp[a])
						p[k][a] -= L[a];
					else if (d < -hp[a])
						p[k][a] += L[a];
				}
			}
			for (int a = 0; a < 3; ++a) {
				double c = (p[0][a] + p[1][a] + p[2][a]) / 3.0;
				while (c < 0) {
					for (int k = 0; k < 3; ++k)
						p[k][a] += L[a];
					c += L[a];
				}
				while (c > L[a]) {
					for (int k = 0; k < 3; ++k)
						p[k][a] -= L[a];
					c -= L[a];
				}
			}
			F3 face;
			for (int k = 0; k < 3; ++k) {
				bool moved = false;
				for (int a = 0; a < 3; ++a)
					if (std::abs(p[k][a] - verts[idx[k]][a]) > 1e-8) {
						moved = true;
						break;
					}
				if (moved) {
					face.v[k] = nv + (int)extraVerts.size();
					extraVerts.push_back(p[k]);
					extraOrigIdx.push_back(idx[k]);
				} else {
					face.v[k] = idx[k];
				}
			}
			faces.push_back(face);
		}

		// Write OBJ: v x y z r g b (vertex color = scalar mapped to colormap)
		// First compute scalar range
		double smin = scalar.minCoeff(), smax = scalar.maxCoeff();
		double srange = smax - smin;
		if (srange < 1e-30)
			srange = 1.0;
		auto mapColor = [&](double s) -> std::array<double, 3> {
			double t = (s - smin) / srange; // [0,1]
			// blue-white-red colormap
			if (t < 0.5)
				return {2 * t, 2 * t, 1.0};
			else
				return {1.0, 2 * (1 - t), 2 * (1 - t)};
		};

		std::ofstream ofs(filename);
		ofs << "# scalar range: " << smin << " " << smax << "\n";
		int totalV = nv + (int)extraVerts.size();
		for (int i = 0; i < nv; ++i) {
			auto c = mapColor(scalar[i]);
			ofs << "v " << verts[i][0] << " " << verts[i][1] << " " << verts[i][2] << " " << c[0]
				<< " " << c[1] << " " << c[2] << "\n";
		}
		for (int i = 0; i < (int)extraVerts.size(); ++i) {
			auto c = mapColor(scalar[extraOrigIdx[i]]);
			ofs << "v " << extraVerts[i][0] << " " << extraVerts[i][1] << " " << extraVerts[i][2]
				<< " " << c[0] << " " << c[1] << " " << c[2] << "\n";
		}
		for (auto& f : faces)
			ofs << "f " << f.v[0] + 1 << " " << f.v[1] + 1 << " " << f.v[2] + 1 << "\n";

		// Also write raw scalar txt (one value per vertex)
		std::string txtFile = filename.substr(0, filename.rfind('.')) + "_scalar.txt";
		std::ofstream tfs(txtFile);
		tfs << "# vertex_index original_index x y z scalar\n";
		for (int i = 0; i < nv; ++i)
			tfs << i << " " << i << " " << verts[i][0] << " " << verts[i][1] << " " << verts[i][2]
				<< " " << scalar[i] << "\n";
		for (int i = 0; i < (int)extraVerts.size(); ++i)
			tfs << nv + i << " " << extraOrigIdx[i] << " " << extraVerts[i][0] << " "
				<< extraVerts[i][1] << " " << extraVerts[i][2] << " " << scalar[extraOrigIdx[i]]
				<< "\n";
	};

	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d ulist;
	Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, ulist);
	double As = geom.vertexAreas.sum();
	const int nv = static_cast<int>(mesh.n_vertices());

	std::cout << "Perturbed surface: nv=" << nv << " nf=" << mesh.n_faces() << "\n";
	std::cout << "kA =\n" << kA << "\n";
	std::cout << "APAC = " << kA.trace() / 3.0 << "\n\n";

	// Compute sensitivity
	auto sens = xtpms::computeSensitivity(mesh, geom, ulist);
	auto kAv = xtpms::toVoigt(kA);
	kAv.tail<3>() /= 2.0;
	for (int i = 0; i < nv; ++i) {
		double ai = geom.vertexAreas[i];
		if (ai > 1e-15) {
			sens.vSens.row(i) /= ai;
			sens.aSens[i] /= ai;
		}
	}
	// Test both APAC and k00 objectives
	struct ObjCase {
		std::string name;
		std::string type;
	};
	std::vector<ObjCase> objCases = {{"APAC", "apac"}, {"k00", "k00"}};

	for (const auto& oc : objCases) {
		auto objRes = xtpms::evaluateADCObjective(oc.type, kA);
		Eigen::VectorXd dfdvn =
			(sens.vSens / As - sens.aSens * kAv.transpose() / As) * (-objRes.gradient);

		// Write sensitivity field onto the mesh
		saveUnitCellWithScalar(mesh, dfdvn, "perturbed_tpms_sens_" + oc.type + ".obj");
		std::cout << "Saved perturbed_tpms_sens_" << oc.type << ".obj"
				  << "  dfdvn: min=" << dfdvn.minCoeff() << " max=" << dfdvn.maxCoeff() << "\n";

		// vn field: smooth triply periodic function
		struct VnCase {
			std::string name;
			std::function<double(double, double, double)> fn;
		};
		std::vector<VnCase> vnCases = {
			{"sin*sin*sin",
			 [](double x, double y, double z) {
				 return std::sin(M_PI * x) * std::sin(M_PI * y) * std::sin(M_PI * z);
			 }},
			{"cos(2pi*x)",
			 [](double x, double y, double z) {
				 (void)y;
				 (void)z;
				 return std::cos(2 * M_PI * x);
			 }},
			{"uniform", [](double, double, double) { return 1.0; }},
		};

		double obj0 = xtpms::evaluateADCObjective(oc.type, kA).value;
		std::cout << "=== Objective: " << oc.name << " = " << obj0 << " ===\n";

		for (const auto& vc : vnCases) {
			Eigen::VectorXd vn(nv);
			for (int i = 0; i < nv; ++i) {
				auto pt = mesh.point(xtpms::PeriodicTriMesh::VertexHandle(i));
				vn[i] = vc.fn(static_cast<double>(pt[0]),
							  static_cast<double>(pt[1]),
							  static_cast<double>(pt[2]));
			}

			double dk_formula = 0;
			for (int i = 0; i < nv; ++i)
				dk_formula += vn[i] * dfdvn[i] * geom.vertexAreas[i];

			auto perturbObj = [&](double s) {
				xtpms::PeriodicTriMesh copy = mesh;
				for (auto v_it = copy.vertices_begin(); v_it != copy.vertices_end(); ++v_it) {
					int vi = (*v_it).idx();
					Eigen::Vector3d p(static_cast<double>(copy.point(*v_it)[0]),
									  static_cast<double>(copy.point(*v_it)[1]),
									  static_cast<double>(copy.point(*v_it)[2]));
					Eigen::Vector3d n = geom.vertexNormals[static_cast<std::size_t>(vi)];
					p += s * vn[vi] * n;
					copy.set_point(*v_it,
								   Vec3d(static_cast<xtpms::DefaultTriMesh::Scalar>(p[0]),
										 static_cast<xtpms::DefaultTriMesh::Scalar>(p[1]),
										 static_cast<xtpms::DefaultTriMesh::Scalar>(p[2])));
				}
				auto g = xtpms::computeVertexGeometry(copy);
				Eigen::MatrixX3d u;
				Eigen::Matrix3d k = xtpms::solveAsymptoticConductivity(copy, g, u);
				return xtpms::evaluateADCObjective(oc.type, k).value;
			};

			std::cout << "  vn=" << vc.name << "  formula=" << dk_formula << "\n";
			for (double stepFD : {1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 1e-4}) {
				double objP = perturbObj(stepFD);
				double objM = perturbObj(-stepFD);
				double dk_meshFD = (objP - objM) / (2.0 * stepFD);
				std::cout << "    step=" << stepFD << "  obj+=" << objP << "  obj-=" << objM
						  << "  meshFD=" << dk_meshFD << "\n";
			}
		}
	}
}

// ──────────────────────────────────────────────────────────
// Revolution surface helpers
// ──────────────────────────────────────────────────────────

// Revolution profile: R(x) is periodic in x and rotated about the x-axis
// xtpms domain [0, 2*hp]^3, physical domain [-hp, hp]
// level set: y² + z² - R(x)² = 0
struct RevolutionProfile {
	using Func = std::function<double(double)>;
	Func R;	 // radius profile R(x), x ∈ [-hp, hp]
	Func dR; // R'(x)

	// Analytic k11: 4 / I1 / I2
	// I1 = ∫_{-hp}^{hp} sqrt(1 + R'(x)²) / R(x) dx
	// I2 = ∫_{-hp}^{hp} R(x) * sqrt(1 + R'(x)²) dx
	double analyticK11(double hp, int nquad = 10000) const {
		double I1 = 0, I2 = 0;
		double dx = 2.0 * hp / nquad;
		for (int i = 0; i < nquad; ++i) {
			double x = -hp + (i + 0.5) * dx;
			double r = R(x);
			double dr = dR(x);
			double ds = std::sqrt(1.0 + dr * dr);
			I1 += ds / r * dx;
			I2 += r * ds * dx;
		}
		return 4.0 / I1 / I2;
	}

	// First variation of dk11 (analytic formula + numerical quadrature)
	// Given axisymmetric normal speed vn(x), dR(x) = vn(x) / sqrt(1+R'^2)
	//
	// k11 = 4 / (I1 * I2)
	// δk11 = -k11 * (δI1/I1 + δI2/I2)
	//
	// First variation of I = int f(R, R') dx:
	// δI = ∫ [∂f/∂R - d/dx(∂f/∂R')] * δR dx  (Euler-Lagrange)
	//
	// Integrand of I1: f1 = s/R, s = sqrt(1+R'^2):
	//   ∂f1/∂R = -s/R²
	//   ∂f1/∂R' = R'/(R*s)
	//   EL1(x) = -s/R² - d/dx[R'/(R*s)]
	//
	// Integrand of I2: f2 = R*s:
	//   ∂f2/∂R = s
	//   ∂f2/∂R' = R*R'/s
	//   EL2(x) = s - d/dx[R*R'/s]
	//
	double variationalDk11(double hp, const Func& vn, int nquad = 100000) const {
		double dx = 2.0 * hp / nquad;
		double I1 = 0, I2 = 0;

		// d/dx term via finite differences
		auto EL_term_R = [&](double x, double hd) {
			// df1/dR' at x: R'/(R*s)
			auto g1 = [&](double xx) {
				double rr = R(xx), dr = dR(xx);
				double ss = std::sqrt(1.0 + dr * dr);
				return dr / (rr * ss);
			};
			// df2/dR' at x: R*R'/s
			auto g2 = [&](double xx) {
				double rr = R(xx), dr = dR(xx);
				double ss = std::sqrt(1.0 + dr * dr);
				return rr * dr / ss;
			};
			double dg1dx = (g1(x + hd) - g1(x - hd)) / (2.0 * hd);
			double dg2dx = (g2(x + hd) - g2(x - hd)) / (2.0 * hd);
			return std::make_pair(dg1dx, dg2dx);
		};

		double dI1 = 0, dI2 = 0;
		double hd = dx * 0.5; // finite-difference step
		for (int i = 0; i < nquad; ++i) {
			double x = -hp + (i + 0.5) * dx;
			double r = R(x), dr = dR(x);
			double s = std::sqrt(1.0 + dr * dr);
			double deltaR = vn(x) / s; // δR(x) = vn(x) / sqrt(1+R'²)

			I1 += s / r * dx;
			I2 += r * s * dx;

			auto [dg1dx, dg2dx] = EL_term_R(x, hd);

			// EL1 = ∂f1/∂R - d/dx(∂f1/∂R') = -s/R² - dg1dx
			double EL1 = -s / (r * r) - dg1dx;
			// EL2 = ∂f2/∂R - d/dx(∂f2/∂R') = s - dg2dx
			double EL2 = s - dg2dx;

			dI1 += EL1 * deltaR * dx;
			dI2 += EL2 * deltaR * dx;
		}

		double k11 = 4.0 / I1 / I2;
		return -k11 * (dI1 / I1 + dI2 / I2);
	}

	// Cross-check: 1D FD of the variation formula
	double fdDk11(double hp, const Func& vn, double eps = 1e-7, int nquad = 100000) const {
		auto k11_at_eps = [&](double e) {
			auto R_e = [&](double x) {
				double dr = dR(x);
				return R(x) + e * vn(x) / std::sqrt(1.0 + dr * dr);
			};
			double I1 = 0, I2 = 0;
			double dx = 2.0 * hp / nquad;
			double hd = dx * 0.5;
			for (int i = 0; i < nquad; ++i) {
				double x = -hp + (i + 0.5) * dx;
				double r = R_e(x);
				// R_e' via finite differences
				double dr = (R_e(x + hd) - R_e(x - hd)) / (2.0 * hd);
				double s = std::sqrt(1.0 + dr * dr);
				I1 += s / r * dx;
				I2 += r * s * dx;
			}
			return 4.0 / I1 / I2;
		};
		return (k11_at_eps(eps) - k11_at_eps(-eps)) / (2.0 * eps);
	}

	// Project vertices onto exact surface (y-cy)^2+(z-cz)^2-R(x-cx)^2=0
	// Scale radially in (y,z) to the exact radius
	void projectToSurface(xtpms::PeriodicTriMesh& mesh, const Vec3d& halfPeriod) const {
		double cx = static_cast<double>(halfPeriod[0]);
		double cy = static_cast<double>(halfPeriod[1]);
		double cz = static_cast<double>(halfPeriod[2]);
		for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
			auto p = mesh.point(*v_it);
			double x = static_cast<double>(p[0]) - cx; // map into [-hp, hp]
			double y = static_cast<double>(p[1]) - cy;
			double z = static_cast<double>(p[2]) - cz;
			double r_current = std::sqrt(y * y + z * z);
			double r_exact = R(x);
			if (r_current > 1e-12) {
				double scale = r_exact / r_current;
				mesh.set_point(*v_it,
							   Vec3d(p[0],
									 static_cast<xtpms::DefaultTriMesh::Scalar>(y * scale + cy),
									 static_cast<xtpms::DefaultTriMesh::Scalar>(z * scale + cz)));
			}
		}
	}

	void projectToSurface(xtpms::DefaultTriMesh& mesh, const Vec3d& halfPeriod) const {
		double cx = static_cast<double>(halfPeriod[0]);
		double cy = static_cast<double>(halfPeriod[1]);
		double cz = static_cast<double>(halfPeriod[2]);
		for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
			auto p = mesh.point(*v_it);
			double x = static_cast<double>(p[0]) - cx;
			double y = static_cast<double>(p[1]) - cy;
			double z = static_cast<double>(p[2]) - cz;
			double r_current = std::sqrt(y * y + z * z);
			double r_exact = R(x);
			if (r_current > 1e-12) {
				double scale = r_exact / r_current;
				mesh.set_point(*v_it,
							   Vec3d(p[0],
									 static_cast<xtpms::DefaultTriMesh::Scalar>(y * scale + cy),
									 static_cast<xtpms::DefaultTriMesh::Scalar>(z * scale + cz)));
			}
		}
	}

	// Generate MC level-set mesh
	xtpms::DefaultTriMesh generateMC(const Vec3d& halfPeriod, int res) const {
		const double Lx = 2.0 * static_cast<double>(halfPeriod[0]);
		const double Ly = 2.0 * static_cast<double>(halfPeriod[1]);
		const double Lz = 2.0 * static_cast<double>(halfPeriod[2]);
		const double hpx = static_cast<double>(halfPeriod[0]);
		auto levelSet = [&](double x, double y, double z) {
			// Map x in [0, 2*hp] -> [-hp, hp]
			double xp = x - hpx;
			// Map y, z to be centered at 0
			double yp = y - static_cast<double>(halfPeriod[1]);
			double zp = z - static_cast<double>(halfPeriod[2]);
			double r = R(xp);
			return yp * yp + zp * zp - r * r;
		};
		return makeTPMSMC(halfPeriod, levelSet, res);
	}

	// Build a periodically closed mesh (optional projection onto exact surface)
	xtpms::PeriodicTriMesh generateClosed(const Vec3d& hp, int res, bool project = false) const {
		auto src = generateMC(hp, res);
		if (project)
			projectToSurface(src, hp);
		auto mesh = makeClosedTPMS(hp, src);
		if (project)
			projectToSurface(mesh, hp);
		return mesh;
	}
};

// ──────────────────────────────────────────────────────────
// minsurf reference implementation (copied), under namespace msf_ref
// ──────────────────────────────────────────────────────────
namespace msf_ref {

struct Compile1ring {
	double As = 0;
	Eigen::Vector3d nv{0, 0, 0};
	Eigen::Vector3d Lx{0, 0, 0};
	double H = 0, K = 0;
	double mass = 0;
	Compile1ring() = default;
	Compile1ring(const Eigen::Vector3d& o, const std::vector<Eigen::Vector3d>& ring) {
		Eigen::Vector3d Hv(0, 0, 0);
		double theta_sum = 0;
		int N = static_cast<int>(ring.size());
		std::vector<double> esq_inc(N), esq_opp(N);
		std::vector<double> cot_alpha(N), cot_beta(N), theta_v(N);
		for (int i = 0; i < N; i++) {
			esq_inc[i] = (ring[i] - o).squaredNorm();
			esq_opp[i] = (ring[(i + 1) % N] - ring[i]).squaredNorm();
		}
		for (int i = 0; i < N; i++) {
			double e_sq[] = {esq_inc[i], esq_inc[(i + 1) % N], esq_opp[i]};
			double cosA = (e_sq[0] + e_sq[2] - e_sq[1]) / 2 / std::sqrt(e_sq[0] * e_sq[2]);
			double cosB = (e_sq[1] + e_sq[2] - e_sq[0]) / 2 / std::sqrt(e_sq[1] * e_sq[2]);
			double cotA = cosA / std::sqrt(1 - cosA * cosA);
			double cotB = cosB / std::sqrt(1 - cosB * cosB);
			cot_alpha[(i + 1) % N] = cotA;
			cot_beta[i] = cotB;
			theta_v[i] = std::acos(std::clamp(
				(e_sq[0] + e_sq[1] - e_sq[2]) / 2 / std::sqrt(e_sq[0] * e_sq[1]), -1.0, 1.0));
		}
		for (int i = 0; i < N; i++) {
			Eigen::Vector3d a = ring[i] - o;
			Eigen::Vector3d b = ring[(i + 1) % N] - o;
			double e_sq[] = {esq_inc[i], esq_inc[(i + 1) % N], esq_opp[i]};
			theta_sum += theta_v[i];
			Eigen::Vector3d axb = a.cross(b);
			mass += axb.norm() / 2 / 3;
			nv += axb.normalized() * theta_v[i];
			Hv += (cot_alpha[i] + cot_beta[i]) / 2 * a;
			double cotA = cot_alpha[(i + 1) % N];
			double cotB = cot_beta[i];
			if (e_sq[0] + e_sq[1] >= e_sq[2] && e_sq[1] + e_sq[2] >= e_sq[0] &&
				e_sq[2] + e_sq[0] >= e_sq[1]) {
				As += cotA * e_sq[1] / 8 + cotB * e_sq[0] / 8;
			} else if (e_sq[0] + e_sq[1] < e_sq[2]) {
				As += axb.norm() / 4;
			} else {
				As += axb.norm() / 8;
			}
		}
		nv.normalize();
		K = (2 * M_PI - theta_sum) / As;
		Lx = Hv;
		H = Hv.norm() / As / 2;
		if (Hv.dot(nv) < 0)
			H *= -1;
	}
};

Eigen::Matrix3d face_frame(const Eigen::Matrix3d& tri) {
	Eigen::Vector3d n = (tri.col(1) - tri.col(0)).cross(tri.col(2) - tri.col(0)) / 2;
	Eigen::Vector3d e1 = (tri.col(1) - tri.col(0)).normalized();
	Eigen::Vector3d e2 = n.cross(e1).normalized();
	Eigen::Matrix3d fr;
	fr << e1, e2, n;
	return fr;
}

Eigen::Vector3d second_fundamental_form(const Eigen::Matrix3d& tri,
										const Compile1ring& v1,
										const Compile1ring& v2,
										const Compile1ring& v3) {
	double be12 = -(v2.nv - v1.nv).dot(tri.col(1) - tri.col(0));
	double be23 = -(v3.nv - v2.nv).dot(tri.col(2) - tri.col(1));
	double be31 = -(v1.nv - v3.nv).dot(tri.col(0) - tri.col(2));
	return {be12, be23, be31};
}

Eigen::Matrix3d strain_matrix_edge_stretch(const Eigen::Matrix3d& tri,
										   const Eigen::Vector3d& e1,
										   const Eigen::Vector3d& e2) {
	Eigen::Matrix<double, 3, 2> fram;
	fram << e1, e2;
	Eigen::Matrix3d tri1;
	tri1 << tri.col(1), tri.col(2), tri.col(0);
	Eigen::Matrix<double, 2, 3> d = fram.transpose() * (tri1 - tri);
	Eigen::Matrix3d A;
	A << d(0, 0) * d(0, 0), d(1, 0) * d(1, 0), d(0, 0) * d(1, 0), d(0, 1) * d(0, 1),
		d(1, 1) * d(1, 1), d(0, 1) * d(1, 1), d(0, 2) * d(0, 2), d(1, 2) * d(1, 2),
		d(0, 2) * d(1, 2);
	return A.inverse();
}

Eigen::Matrix2d fromvoigt(const Eigen::Vector3d& eps) {
	Eigen::Matrix2d E;
	E(0, 0) = eps[0];
	E(1, 1) = eps[1];
	E(0, 1) = eps[2] / 2;
	E(1, 0) = E(0, 1);
	return E;
}

Eigen::Matrix<double, 2, 3> scalar_gradient_matrix(const Eigen::Matrix3d& tri,
												   const Eigen::Matrix3d& fr) {
	Eigen::Matrix2d V;
	V << fr.leftCols(2).transpose() * (tri.col(1) - tri.col(0)),
		fr.leftCols(2).transpose() * (tri.col(2) - tri.col(0));
	Eigen::Matrix<double, 2, 3> S;
	S << -1, 1, 0, -1, 0, 1;
	return V.transpose().lu().solve(S);
}

Eigen::Vector<double, 6> voigt(const Eigen::Matrix3d& eps) {
	Eigen::Vector<double, 6> veps;
	for (int i = 0; i < 3; i++) {
		veps[i] = eps(i, i);
		veps[i + 3] = 2 * eps((i + 1) % 3, (i + 2) % 3);
	}
	return veps;
}

} // namespace msf_ref

// ──────────────────────────────────────────────────────────
// Revolution-surface ADC check: analytic k11 vs numerical
// ──────────────────────────────────────────────────────────

TEST(AsymptoticConductivity, RevolutionSurface_K11) {
	// Surface of revolution about x; periodic R(x); domain [-1,1]^3
	// Test convergence of several profiles across resolutions
	const Vec3d hp(1.0, 1.0, 1.0);

	struct TestCase {
		std::string name;
		RevolutionProfile profile;
	};

	std::vector<TestCase> cases;

	// Case 1: cylinder R(x) = 0.3 (constant)
	// k11 = 4 / (2/0.3) / (2*0.3) = 4 / 6.667 / 0.6 = 1.0
	// Indeed k11 = 4 / (int 1/R dx) / (int R dx) = 4 / (2/0.3) / (2*0.3) = 4/6.667/0.6 = 1.0
	cases.push_back({"cylinder_R0.3", {[](double) { return 0.3; }, [](double) { return 0.0; }}});

	// Case 2: mildly perturbed cylinder R(x) = 0.3 + 0.05*cos(pi*x)
	cases.push_back({"perturbed_cyl",
					 {[](double x) { return 0.3 + 0.05 * std::cos(M_PI * x); },
					  [](double x) { return -0.05 * M_PI * std::sin(M_PI * x); }}});

	// Case 3: larger perturbation R(x) = 0.3 + 0.12*cos(pi*x)
	cases.push_back({"wavy_cyl",
					 {[](double x) { return 0.3 + 0.12 * std::cos(M_PI * x); },
					  [](double x) { return -0.12 * M_PI * std::sin(M_PI * x); }}});

	// Case 4: catenoid-like R(x) = 0.2*cosh(x/0.2), truncated to be periodic
	// Cosine approximation: R(x) = 0.25 + 0.1*cos(pi*x)
	cases.push_back({"catenoid_approx",
					 {[](double x) { return 0.25 + 0.1 * std::cos(M_PI * x); },
					  [](double x) { return -0.1 * M_PI * std::sin(M_PI * x); }}});

	std::vector<int> resolutions = {16, 24, 32};

	for (const auto& tc : cases) {
		double k11_exact = tc.profile.analyticK11(1.0);
		std::cout << "\n=== " << tc.name << " ===\n";
		std::cout << "k11 analytic = " << k11_exact << "\n";

		for (int res : resolutions) {
			auto mesh = tc.profile.generateClosed(hp, res);
			if (countBoundaryEdges(mesh) > 0) {
				std::cout << "  res=" << res << " boundary edges present, skip\n";
				continue;
			}
			if (mesh.n_faces() == 0) {
				std::cout << "  res=" << res << " empty mesh, skip\n";
				continue;
			}

			auto geom = xtpms::computeVertexGeometry(mesh);
			Eigen::MatrixX3d ulist;
			Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, ulist);

			double k11_num = kA(0, 0);
			double err = std::abs(k11_num - k11_exact);
			double rel_err = err / std::abs(k11_exact);

			std::cout << "  res=" << res << " nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
					  << " k11_num=" << k11_num << " err=" << err << " rel=" << rel_err << "\n";
			std::cout << "  full kA diag: " << kA(0, 0) << " " << kA(1, 1) << " " << kA(2, 2)
					  << "\n";

			// Highest resolution should have acceptable accuracy
			if (res == resolutions.back()) {
				EXPECT_LT(rel_err, 0.1)
					<< tc.name << " k11 relative error too large at res=" << res;
			}
		}
	}
}

TEST(AsymptoticConductivity, RevolutionSurface_SensitivityCheck) {
	// Validate the sensitivity formula on a surface of revolution:
	// Prescribe axisymmetric normal speed vn(x) and compute dk11
	// Analytic: FD of the 1D integral formula
	// Numerical: from computeSensitivity
	const Vec3d hp(1.0, 1.0, 1.0);

	// Profile: R(x) = 0.3 + 0.05*cos(pi*x)
	RevolutionProfile prof{[](double x) { return 0.3 + 0.05 * std::cos(M_PI * x); },
						   [](double x) { return -0.05 * M_PI * std::sin(M_PI * x); }};

	// Normal velocity field (depends only on x; axisymmetric)
	struct VnField {
		std::string name;
		RevolutionProfile::Func vn;
	};
	std::vector<VnField> vnFields = {
		{"sin(pi*x)", [](double x) { return std::sin(M_PI * x); }},
		{"cos(2*pi*x)", [](double x) { return std::cos(2.0 * M_PI * x); }},
		{"1.0 (uniform)", [](double) { return 1.0; }},
	};

	// Multi-resolution convergence test
	std::vector<int> resolutions = {32};

	for (int res : resolutions) {
		auto mesh = prof.generateClosed(hp, res, true); // project onto exact surface
		if (countBoundaryEdges(mesh) > 0 || mesh.n_faces() < 100) {
			std::cout << "  res=" << res << " bad mesh, skip\n";
			continue;
		}

		// Remesh to remove degenerate triangles
		for (int round = 0; round < 3; ++round) {
			xtpms::RemeshOptions ropts;
			ropts.outerIter = 2;
			ropts.innerIter = 5;
			xtpms::delaunayRemesh(mesh, ropts);
			bool hasBnd = false;
			for (auto e_it = mesh.edges_begin(); e_it != mesh.edges_end() && !hasBnd; ++e_it)
				if (mesh.is_boundary(*e_it))
					hasBnd = true;
			if (hasBnd)
				mesh.mergePeriodBoundary();
		}
		// Project back onto the exact surface after remesh
		prof.projectToSurface(mesh, hp);

		if (countBoundaryEdges(mesh) > 0) {
			std::cout << "  res=" << res << " boundary after remesh, skip\n";
			continue;
		}

		// Dump mesh for inspection
		mesh.saveUnitCell("revolution_res" + std::to_string(res) + ".obj");
		OpenMesh::IO::write_mesh(mesh, "revolution_res" + std::to_string(res) + "_raw.obj");
		std::cout << "Saved revolution_res" << res << ".obj and _raw.obj\n";

		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d ulist;
		Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, ulist);
		double As = geom.vertexAreas.sum();
		const int nv = static_cast<int>(mesh.n_vertices());

		std::cout << "\n--- res=" << res << " nv=" << nv << " nf=" << mesh.n_faces()
				  << " k11=" << kA(0, 0) << " (exact=" << prof.analyticK11(1.0) << ") ---\n";

		// Compute sensitivity
		auto sens = xtpms::computeSensitivity(mesh, geom, ulist);
		for (int i = 0; i < nv; ++i) {
			double ai = geom.vertexAreas[i];
			if (ai > 1e-15) {
				sens.vSens.row(i) /= ai;
				sens.aSens[i] /= ai;
			}
		}
		auto kAv = xtpms::toVoigt(kA);
		kAv.tail<3>() /= 2.0;
		Eigen::Vector<double, 6> k11_grad = Eigen::Vector<double, 6>::Zero();
		k11_grad[0] = 1.0;
		Eigen::VectorXd dfdvn = (sens.vSens / As - sens.aSens * kAv.transpose() / As) * (-k11_grad);

		// -- First verify area derivative --
		auto sensRaw = xtpms::computeSensitivity(mesh, geom, ulist);
		{
			// Verify area derivative with uniform vn=1.0
			// Use raw A_sens (not divided by vertex area)
			double dAs_ana = 0;
			for (int i = 0; i < nv; ++i)
				dAs_ana += sensRaw.aSens[i]; // with vn=1 this is a plain sum

			// mesh FD: recompute area after perturbation
			for (double step : {1e-2, 1e-3}) {
				auto perturbArea = [&](double s) {
					xtpms::PeriodicTriMesh copy = mesh;
					for (auto v_it = copy.vertices_begin(); v_it != copy.vertices_end(); ++v_it) {
						int vi = (*v_it).idx();
						Eigen::Vector3d p(static_cast<double>(copy.point(*v_it)[0]),
										  static_cast<double>(copy.point(*v_it)[1]),
										  static_cast<double>(copy.point(*v_it)[2]));
						Eigen::Vector3d n = geom.vertexNormals[static_cast<std::size_t>(vi)];
						p += s * n; // uniform vn=1
						copy.set_point(*v_it,
									   Vec3d(static_cast<xtpms::DefaultTriMesh::Scalar>(p[0]),
											 static_cast<xtpms::DefaultTriMesh::Scalar>(p[1]),
											 static_cast<xtpms::DefaultTriMesh::Scalar>(p[2])));
					}
					auto g = xtpms::computeVertexGeometry(copy);
					return g.vertexAreas.sum();
				};
				double dAs_fd = (perturbArea(step) - perturbArea(-step)) / (2.0 * step);
				std::cout << "  Area deriv (vn=1): step=" << step << "  FD=" << dAs_fd
						  << "  analytic=" << dAs_ana
						  << "  ratio=" << (std::abs(dAs_fd) > 1e-12 ? dAs_ana / dAs_fd : 0)
						  << "\n";
			}
		}
		std::cout << "\n";

		// -- Verify sensitivity with analytic u0 --
		// u₀(x) = ∫_{-1}^x [s(ζ)/R(ζ) * c3 - 1] dζ, s=sqrt(1+R'²)
		// c3 = 2 / I1, I1 = ∫_{-1}^1 s/R dx
		{
			double I1_quad = 0;
			int nq = 100000;
			double dxq = 2.0 / nq;
			for (int i = 0; i < nq; ++i) {
				double x = -1.0 + (i + 0.5) * dxq;
				double r = prof.R(x), dr = prof.dR(x);
				I1_quad += std::sqrt(1.0 + dr * dr) / r * dxq;
			}
			double c3 = 2.0 / I1_quad;

			// Set column 0 of ulist from analytic u0
			Eigen::MatrixX3d ulist_analytic = ulist; // keep u1, u2 unchanged
			for (int i = 0; i < nv; ++i) {
				auto pt = mesh.point(xtpms::PeriodicTriMesh::VertexHandle(i));
				double xv = static_cast<double>(pt[0]) - 1.0; // map into [-1, 1]
				// u₀(xv) = ∫_{-1}^{xv} [s/R * c3 - 1] dζ
				double u0 = 0;
				int nstep = 10000;
				double dz = (xv + 1.0) / nstep;
				for (int j = 0; j < nstep; ++j) {
					double z = -1.0 + (j + 0.5) * dz;
					double rr = prof.R(z), dr = prof.dR(z);
					double ss = std::sqrt(1.0 + dr * dr);
					u0 += (ss / rr * c3 - 1.0) * dz;
				}
				ulist_analytic(i, 0) = u0;
			}
			// Subtract mean (same as the solver)
			ulist_analytic.col(0).array() -= ulist_analytic.col(0).mean();

			// Sensitivity with analytic u
			auto sens_ana_u = xtpms::computeSensitivity(mesh, geom, ulist_analytic);

			// Sensitivity with numerical u
			auto sens_num_u = xtpms::computeSensitivity(mesh, geom, ulist);

			// Compare v_sens k11 component (Voigt index 0)
			double vSens_k11_ana = 0, vSens_k11_num = 0;
			double aSens_sum = 0;
			for (int i = 0; i < nv; ++i) {
				vSens_k11_ana += sens_ana_u.vSens(i, 0); // vn=1 uniform
				vSens_k11_num += sens_num_u.vSens(i, 0);
				aSens_sum += sens_num_u.aSens[i];
			}

			// Compute dk11 from v_sens and A_sens (uniform vn=1)
			// dk11 = (-v_sens_00/As + k11 * A_sens/As) * (-1) ... per formula
			// For now compare raw v_sens
			std::cout << "  v_sens k11 (uniform vn=1):\n";
			std::cout << "    with analytic u₀: " << vSens_k11_ana << "\n";
			std::cout << "    with numeric u₀:  " << vSens_k11_num << "\n";
			std::cout << "    ratio: "
					  << (std::abs(vSens_k11_num) > 1e-15 ? vSens_k11_ana / vSens_k11_num : 0)
					  << "\n";

			// Also check the difference in u0 itself
			double u_diff = 0, u_norm = 0;
			for (int i = 0; i < nv; ++i) {
				double d = ulist_analytic(i, 0) - ulist(i, 0);
				u_diff += d * d;
				u_norm += ulist_analytic(i, 0) * ulist_analytic(i, 0);
			}
			std::cout << "    u₀ relative diff: " << std::sqrt(u_diff / (u_norm + 1e-30)) << "\n";

			// Full dk11 with analytic u
			// dk11/dvn = -v_sens_00/As + k11 * A_sens/As (per vertex, uniform vn=1, no Av divide)
			double dk11_formula_ana_u = (-vSens_k11_ana / As + kA(0, 0) * aSens_sum / As);
			double dk11_formula_num_u = (-vSens_k11_num / As + kA(0, 0) * aSens_sum / As);
			double dk11_var = prof.variationalDk11(1.0, [](double) { return 1.0; });

			std::cout << "    dk11 (analytic u): " << dk11_formula_ana_u << "\n";
			std::cout << "    dk11 (numeric u):  " << dk11_formula_num_u << "\n";
			std::cout << "    dk11 variational:  " << dk11_var << "\n";
			// mesh FD with step=1e-2
			auto perturbK11 = [&](double s) {
				xtpms::PeriodicTriMesh copy = mesh;
				for (auto v_it = copy.vertices_begin(); v_it != copy.vertices_end(); ++v_it) {
					int vi = (*v_it).idx();
					Eigen::Vector3d p(static_cast<double>(copy.point(*v_it)[0]),
									  static_cast<double>(copy.point(*v_it)[1]),
									  static_cast<double>(copy.point(*v_it)[2]));
					Eigen::Vector3d n = geom.vertexNormals[static_cast<std::size_t>(vi)];
					p += s * n;
					copy.set_point(*v_it,
								   Vec3d(static_cast<xtpms::DefaultTriMesh::Scalar>(p[0]),
										 static_cast<xtpms::DefaultTriMesh::Scalar>(p[1]),
										 static_cast<xtpms::DefaultTriMesh::Scalar>(p[2])));
				}
				auto g = xtpms::computeVertexGeometry(copy);
				Eigen::MatrixX3d u;
				Eigen::Matrix3d k = xtpms::solveAsymptoticConductivity(copy, g, u);
				return k(0, 0);
			};
			double dk11_meshFD = (perturbK11(1e-2) - perturbK11(-1e-2)) / (2e-2);
			std::cout << "    dk11 mesh FD:      " << dk11_meshFD << "\n\n";
		}

		for (const auto& vnf : vnFields) {
			Eigen::VectorXd vn_vec(nv);
			for (int i = 0; i < nv; ++i) {
				auto pt = mesh.point(xtpms::PeriodicTriMesh::VertexHandle(i));
				double x = static_cast<double>(pt[0]) - 1.0;
				vn_vec[i] = vnf.vn(x);
			}

			// dfdvn is per-vertex (already /Av); directional derivative needs area-weighted inner
			// product
			double dk11_formula_wrong = vn_vec.dot(dfdvn); // wrong: unweighted inner product
			double dk11_formula = 0;
			for (int i = 0; i < nv; ++i)
				dk11_formula += vn_vec[i] * dfdvn[i] * geom.vertexAreas[i]; // area-weighted
			double dk11_var = prof.variationalDk11(1.0, vnf.vn);

			double stepMesh = 1e-2;
			{ // single step
				auto perturbAll = [&](double s) {
					xtpms::PeriodicTriMesh copy = mesh;
					for (auto v_it = copy.vertices_begin(); v_it != copy.vertices_end(); ++v_it) {
						int vi = (*v_it).idx();
						Eigen::Vector3d p(static_cast<double>(copy.point(*v_it)[0]),
										  static_cast<double>(copy.point(*v_it)[1]),
										  static_cast<double>(copy.point(*v_it)[2]));
						Eigen::Vector3d n = geom.vertexNormals[static_cast<std::size_t>(vi)];
						p += s * vn_vec[vi] * n;
						copy.set_point(*v_it,
									   Vec3d(static_cast<xtpms::DefaultTriMesh::Scalar>(p[0]),
											 static_cast<xtpms::DefaultTriMesh::Scalar>(p[1]),
											 static_cast<xtpms::DefaultTriMesh::Scalar>(p[2])));
					}
					auto g = xtpms::computeVertexGeometry(copy);
					Eigen::MatrixX3d u;
					Eigen::Matrix3d k = xtpms::solveAsymptoticConductivity(copy, g, u);
					return k(0, 0);
				};
				double dk11_meshFD =
					(perturbAll(stepMesh) - perturbAll(-stepMesh)) / (2.0 * stepMesh);

				std::cout << "  vn=" << vnf.name << "  var=" << dk11_var
						  << "  meshFD=" << dk11_meshFD << "  formula=" << dk11_formula;
				if (std::abs(dk11_meshFD) > 1e-12)
					std::cout << "  f/mFD=" << dk11_formula / dk11_meshFD;
				if (std::abs(dk11_var) > 1e-12)
					std::cout << "  f/var=" << dk11_formula / dk11_var;
				std::cout << "\n";
			}
		}
	}
}

TEST(AsymptoticConductivity, CompareWithMinsurf) {
	// On the same face of the same mesh, compare intermediate quantities from xtpms vs minsurf ref
	const Vec3d hp(1.0, 1.0, 1.0);
	auto mesh = makeClosedSchwarzP(hp, 20);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);

	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d ulist;
	Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, ulist);

	// Build msf_ref::Compile1ring from 1-ring data
	auto toEig = [](const Vec3d& v) { return Eigen::Vector3d(v[0], v[1], v[2]); };
	auto makePeriodLocal = [&](const Vec3d& v) {
		Vec3d out = v;
		for (int a = 0; a < 3; ++a) {
			double period = 2.0 * hp[a];
			double vi = out[a];
			if (vi < -hp[a])
				vi += period;
			else if (vi > hp[a])
				vi -= period;
			out[a] = static_cast<xtpms::DefaultTriMesh::Scalar>(vi);
		}
		return out;
	};

	// Build msf_ref Compile1ring for each vertex
	int nv = static_cast<int>(mesh.n_vertices());
	std::vector<msf_ref::Compile1ring> msf_vrings(nv);
	for (int vid = 0; vid < nv; ++vid) {
		auto vh = xtpms::PeriodicTriMesh::VertexHandle(vid);
		Eigen::Vector3d center = toEig(mesh.point(vh));
		std::vector<Eigen::Vector3d> ring;
		// Use exactly the same 1-ring data as xtpms
		if (!mesh.is_boundary(vh)) {
			auto he_start = mesh.halfedge_handle(vh);
			auto he = he_start;
			do {
				auto vn = mesh.to_vertex_handle(he);
				ring.push_back(center + toEig(makePeriodLocal(mesh.point(vn) - mesh.point(vh))));
				he = mesh.opposite_halfedge_handle(mesh.prev_halfedge_handle(he));
			} while (he != he_start && ring.size() < 30);
		}
		msf_vrings[vid] = msf_ref::Compile1ring(center, ring);
	}

	// Compare the first few faces
	int checked = 0;
	int diffs = 0;
	for (auto f_it = mesh.faces_begin(); f_it != mesh.faces_end() && checked < 5;
		 ++f_it, ++checked) {
		auto fv = mesh.cfv_iter(*f_it);
		auto v0h = *fv;
		++fv;
		auto v1h = *fv;
		++fv;
		auto v2h = *fv;
		int i0 = v0h.idx(), i1 = v1h.idx(), i2 = v2h.idx();

		// Build period-wrapped triangle (both versions share the same tri)
		Eigen::Vector3d p0 = toEig(mesh.point(v0h));
		Eigen::Vector3d p1 = p0 + toEig(makePeriodLocal(mesh.point(v1h) - mesh.point(v0h)));
		Eigen::Vector3d p2 = p0 + toEig(makePeriodLocal(mesh.point(v2h) - mesh.point(v0h)));
		Eigen::Matrix3d tri;
		tri.col(0) = p0;
		tri.col(1) = p1;
		tri.col(2) = p2;

		// === xtpms version ===
		auto fr_x = xtpms::faceFrame(tri);
		auto be_x = xtpms::secondFundamentalFormEdge(
			tri, geom.vrings[i0], geom.vrings[i1], geom.vrings[i2]);
		auto Bn_x = xtpms::strainMatrixEdgeStretch(tri, fr_x.col(0), fr_x.col(1));
		Eigen::Vector3d bfv_x = Bn_x * be_x;
		auto bform_x = xtpms::fromVoigt3(bfv_x);
		auto G_x = xtpms::scalarGradientMatrix(tri, fr_x);

		// === msf_ref version ===
		auto fr_m = msf_ref::face_frame(tri);
		auto be_m =
			msf_ref::second_fundamental_form(tri, msf_vrings[i0], msf_vrings[i1], msf_vrings[i2]);
		auto Bn_m = msf_ref::strain_matrix_edge_stretch(tri, fr_m.col(0), fr_m.col(1));
		Eigen::Vector3d bfv_m = Bn_m * be_m;
		auto bform_m = msf_ref::fromvoigt(bfv_m);
		auto G_m = msf_ref::scalar_gradient_matrix(tri, fr_m);

		// u values
		Eigen::Matrix3d ue;
		ue.row(0) = ulist.row(i0);
		ue.row(1) = ulist.row(i1);
		ue.row(2) = ulist.row(i2);

		Eigen::Matrix<double, 2, 3> gu_x = G_x * ue;
		Eigen::Matrix<double, 2, 3> pw_x = fr_x.leftCols<2>().transpose();
		double H_x = bform_x.trace() / 2.0;
		Eigen::Matrix3d sens_x = (gu_x + pw_x).transpose() *
								 (bform_x - H_x * Eigen::Matrix2d::Identity()) * (gu_x + pw_x);

		Eigen::Matrix<double, 2, 3> gu_m = G_m * ue;
		Eigen::Matrix<double, 2, 3> pw_m = fr_m.leftCols<2>().transpose();
		double H_m = bform_m.trace() / 2.0;
		Eigen::Matrix3d sens_m = (gu_m + pw_m).transpose() *
								 (bform_m - H_m * Eigen::Matrix2d::Identity()) * (gu_m + pw_m);

		std::cout << "Face " << (*f_it).idx() << " (v" << i0 << ",v" << i1 << ",v" << i2 << "):\n";

		// Compare normals
		double nv_dot0 = geom.vrings[i0].nv.dot(msf_vrings[i0].nv);
		double nv_dot1 = geom.vrings[i1].nv.dot(msf_vrings[i1].nv);
		double nv_dot2 = geom.vrings[i2].nv.dot(msf_vrings[i2].nv);
		std::cout << "  nv dots: " << nv_dot0 << " " << nv_dot1 << " " << nv_dot2 << "\n";
		std::cout << "  As: xtpms=[" << geom.vrings[i0].As << "," << geom.vrings[i1].As << ","
				  << geom.vrings[i2].As << "] msf=[" << msf_vrings[i0].As << ","
				  << msf_vrings[i1].As << "," << msf_vrings[i2].As << "]\n";

		// Compare face frames
		double fr_dot = (fr_x.col(2).normalized()).dot(fr_m.col(2).normalized());
		std::cout << "  fr_n dot: " << fr_dot << "\n";

		// Compare be
		std::cout << "  be: xtpms=" << be_x.transpose() << " msf=" << be_m.transpose()
				  << " diff=" << (be_x - be_m).norm() << "\n";

		// Compare Bn
		std::cout << "  Bn diff: " << (Bn_x - Bn_m).norm() << "\n";

		// Compare bform
		std::cout << "  bform: xtpms=\n"
				  << bform_x << "\n    msf=\n"
				  << bform_m << "\n    diff=" << (bform_x - bform_m).norm() << "\n";

		// Compare G
		std::cout << "  G diff: " << (G_x - G_m).norm() << "\n";

		// Compare gu
		std::cout << "  gu diff: " << (gu_x - gu_m).norm() << "\n";

		// Compare pw
		std::cout << "  pw diff: " << (pw_x - pw_m).norm() << "\n";

		// Compare sens
		std::cout << "  sens trace: xtpms=" << sens_x.trace() << " msf=" << sens_m.trace() << "\n";
		std::cout << "  sens diff: " << (sens_x - sens_m).norm() << "\n";

		if ((be_x - be_m).norm() > 1e-10 || (Bn_x - Bn_m).norm() > 1e-10 ||
			(G_x - G_m).norm() > 1e-10 || (sens_x - sens_m).norm() > 1e-10) {
			++diffs;
		}
	}

	std::cout << "\nDifferences found in " << diffs << " / " << checked << " faces\n";
	EXPECT_EQ(diffs, 0);
}

TEST(Surgery, DiagnoseRingOrder) {
	// Check whether cvoh_iter order matches face-ring order
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedGyroid(hp, 16);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);

	// Take a few interior vertices; compare cvoh_iter order vs face traversal
	int checked = 0;
	for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end() && checked < 5; ++v_it) {
		if (mesh.is_boundary(*v_it))
			continue;
		auto vh = *v_it;

		// Method 1: cvoh_iter (current usage)
		std::vector<int> ring_voh;
		for (auto voh = mesh.cvoh_iter(vh); voh.is_valid(); ++voh)
			ring_voh.push_back(mesh.to_vertex_handle(*voh).idx());

		// Method 2: face traversal (CCW)
		std::vector<int> ring_face;
		auto he_start = mesh.halfedge_handle(vh); // one outgoing halfedge
		auto he = he_start;
		do {
			ring_face.push_back(mesh.to_vertex_handle(he).idx());
			// Advance to next outgoing: prev(opp(he))? or opp(next(he))?
			he = mesh.opposite_halfedge_handle(mesh.prev_halfedge_handle(he));
		} while (he != he_start && ring_face.size() < 20);

		bool same = (ring_voh == ring_face);
		std::cout << "v" << vh.idx() << " valence=" << mesh.valence(vh) << " voh=[";
		for (int v : ring_voh)
			std::cout << v << ",";
		std::cout << "] face=[";
		for (int v : ring_face)
			std::cout << v << ",";
		std::cout << "] same=" << same << "\n";

		// Compute Compile1ring H for both orderings
		auto buildRing = [&](const std::vector<int>& order) {
			Eigen::Vector3d center = Eigen::Vector3d(static_cast<double>(mesh.point(vh)[0]),
													 static_cast<double>(mesh.point(vh)[1]),
													 static_cast<double>(mesh.point(vh)[2]));
			std::vector<Eigen::Vector3d> ring;
			for (int vi : order) {
				auto diff = mesh.point(xtpms::PeriodicTriMesh::VertexHandle(vi)) - mesh.point(vh);
				auto wrapped = mesh.wrapVector(diff);
				ring.push_back(center + Eigen::Vector3d(static_cast<double>(wrapped[0]),
														static_cast<double>(wrapped[1]),
														static_cast<double>(wrapped[2])));
			}
			return xtpms::Compile1ring(center, ring);
		};

		auto cr_voh = buildRing(ring_voh);
		auto cr_face = buildRing(ring_face);
		std::cout << "  H_voh=" << cr_voh.H << " H_face=" << cr_face.H << " As_voh=" << cr_voh.As
				  << " As_face=" << cr_face.As << " Lx_voh=" << cr_voh.Lx.norm()
				  << " Lx_face=" << cr_face.Lx.norm() << "\n";
		// Print ring coordinates (check wrapping)
		if (checked == 0) {
			auto center = Eigen::Vector3d(static_cast<double>(mesh.point(vh)[0]),
										  static_cast<double>(mesh.point(vh)[1]),
										  static_cast<double>(mesh.point(vh)[2]));
			std::cout << "  center=(" << center.transpose() << ")\n";
			for (size_t ri = 0; ri < ring_voh.size(); ++ri) {
				auto diff =
					mesh.point(xtpms::PeriodicTriMesh::VertexHandle(ring_voh[ri])) - mesh.point(vh);
				auto wrapped = mesh.wrapVector(diff);
				Eigen::Vector3d p = center + Eigen::Vector3d(static_cast<double>(wrapped[0]),
															 static_cast<double>(wrapped[1]),
															 static_cast<double>(wrapped[2]));
				auto raw = mesh.point(xtpms::PeriodicTriMesh::VertexHandle(ring_voh[ri]));
				std::cout << "  ring[" << ri << "] v" << ring_voh[ri] << " raw=(" << raw[0] << ","
						  << raw[1] << "," << raw[2] << ") wrapped=(" << p.transpose() << ")"
						  << " dist=" << (p - center).norm() << "\n";
			}
		}

		++checked;
	}
}

TEST(Surgery, GyroidSurgerySmoke) {
	// Discrete curvature stats on MC Gyroid (MC is inexact; discrete H can be large)
	const Vec3d hp(0.5, 0.5, 0.5);
	for (int res : {16, 24, 32}) {
		auto m = makeClosedGyroid(hp, res);
		auto g = xtpms::computeVertexGeometry(m);
		double maxH = 0, sumH = 0;
		for (auto& vr : g.vrings) {
			maxH = std::max(maxH, std::abs(vr.H));
			sumH += std::abs(vr.H);
		}
		double avgH = sumH / m.n_vertices();
		std::cout << "res=" << res << " nv=" << m.n_vertices() << " maxH=" << maxH
				  << " avgH=" << avgH << "\n";
	}

	// Surgery test on remeshed Gyroid (better quality; more reasonable H)
	auto mesh = makeClosedGyroid(hp, 16);
	xtpms::RemeshOptions ropts;
	ropts.outerIter = 1;
	ropts.innerIter = 3;
	xtpms::delaunayRemesh(mesh, ropts);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	int nvBefore = static_cast<int>(mesh.n_vertices());

	auto geom = xtpms::computeVertexGeometry(mesh);
	double maxH = 0;
	for (auto& vr : geom.vrings)
		maxH = std::max(maxH, std::abs(vr.H));
	std::cout << "after remesh: nv=" << mesh.n_vertices() << " maxH=" << maxH << "\n";

	xtpms::SurgeryOptions opts;
	opts.singularityTol = 25.0;
	bool performed = mesh.surgery(opts);

	std::cout << "surgery performed=" << performed << "\n";
	EXPECT_FALSE(performed) << "Remeshed Gyroid should not need surgery (maxH=" << maxH << ")";
	EXPECT_EQ(static_cast<int>(mesh.n_vertices()), nvBefore);
	EXPECT_EQ(countBoundaryEdges(mesh), 0);
}

TEST(Surgery, SkewGyroidSurgerySmoke) {
	auto mesh = makeSkewClosedGyroid(16);
	xtpms::RemeshOptions ropts;
	ropts.outerIter = 1;
	ropts.innerIter = 3;
	ASSERT_TRUE(xtpms::delaunayRemesh(mesh, ropts));
	ASSERT_EQ(countBoundaryEdges(mesh), 0);

	xtpms::SurgeryOptions opts;
	opts.singularityTol = 25.0;
	mesh.surgery(opts);
	EXPECT_EQ(countBoundaryEdges(mesh), 0) << "surgery on skew gyroid should leave a closed mesh";
	EXPECT_GT(mesh.n_faces(), 0u);
	EXPECT_FALSE(mesh.isOrthogonalLattice());
}

TEST(Surgery, NeckMesh_SurgeryAndFill) {
	namespace fs = std::filesystem;
	const fs::path meshPath(R"(tests/data/neck.obj)");
	if (!fs::exists(meshPath)) {
		GTEST_SKIP() << "neck.obj not found";
	}

	xtpms::DefaultTriMesh src;
	ASSERT_TRUE(OpenMesh::IO::read_mesh(src, meshPath.string()));

	const Vec3d hp(5.0, 5.0, 5.0);
	auto mesh = makeClosedTPMS(hp, src);
	std::cout << "neck: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " bnd=" << countBoundaryEdges(mesh) << "\n";
	mesh.saveUnitCell("neck_before_surgery.obj");

	// Remesh first to improve mesh quality
	xtpms::RemeshOptions ropts;
	ropts.outerIter = 1;
	ropts.innerIter = 3;
	xtpms::delaunayRemesh(mesh, ropts);

	auto geom = xtpms::computeVertexGeometry(mesh);
	double maxH = 0;
	for (auto& vr : geom.vrings)
		maxH = std::max(maxH, std::abs(vr.H));
	std::cout << "after remesh: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " maxH=" << maxH << " bnd=" << countBoundaryEdges(mesh) << "\n";

	// surgery (lower threshold to trigger neck excision)
	xtpms::SurgeryOptions sopts;
	sopts.singularityTol = 5.0;
	bool performed = mesh.surgery(sopts);

	std::cout << "surgery: performed=" << performed << " nv=" << mesh.n_vertices()
			  << " nf=" << mesh.n_faces() << " bnd=" << countBoundaryEdges(mesh) << "\n";
	mesh.saveUnitCell("neck_after_surgery.obj");

	EXPECT_GT(mesh.n_faces(), 0u);
	if (performed) {
		// Most faces should remain after surgery
		EXPECT_GT(mesh.n_faces(), 1000u);
	}
}

TEST(Surgery, GyroidLowThreshold_SurgeryAndFill) {
	// After remesh, low-threshold surgery to test CGAL hole fill + bilaplacian fairing
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedGyroid(hp, 16);
	xtpms::RemeshOptions ropts;
	ropts.outerIter = 1;
	ropts.innerIter = 3;
	xtpms::delaunayRemesh(mesh, ropts);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	int nfBefore = static_cast<int>(mesh.n_faces());

	auto geom = xtpms::computeVertexGeometry(mesh);
	double maxH = 0;
	for (auto& vr : geom.vrings)
		maxH = std::max(maxH, std::abs(vr.H));
	std::cout << "before surgery: maxH=" << maxH << " nf=" << nfBefore << "\n";

	mesh.saveUnitCell("surgery_before.obj");

	xtpms::SurgeryOptions opts;
	opts.singularityTol = 5.0;
	bool performed = mesh.surgery(opts);

	mesh.saveUnitCell("surgery_after.obj");

	std::cout << "surgery: performed=" << performed << " nv=" << mesh.n_vertices()
			  << " nf=" << mesh.n_faces() << " bnd=" << countBoundaryEdges(mesh) << "\n";

	// Low threshold deletes many faces; just ensure the mesh is not emptied
	EXPECT_GT(mesh.n_faces(), 0u) << "Surgery should not delete all faces";
}

TEST(Surgery, ExportMergedSplitSingularity) {
	namespace fs = std::filesystem;
	const char* envPath = std::getenv("XTPMS_SURGERY_MESH");
	if (envPath == nullptr || envPath[0] == '\0') {
		GTEST_SKIP() << "Set XTPMS_SURGERY_MESH to an OBJ path to run this test";
	}
	const fs::path meshPath(envPath);
	if (!fs::exists(meshPath)) {
		GTEST_SKIP() << "Mesh not found: " << meshPath.string();
	}

	xtpms::DefaultTriMesh src;
	ASSERT_TRUE(OpenMesh::IO::read_mesh(src, meshPath.string()));

	const Vec3d hp(1.0, 1.0, 1.0);
	auto mesh = loadPeriodicMeshLikeCli(src, hp);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);

	const fs::path outDir = fs::path("artifacts/surgery/befsur0004");
	fs::create_directories(outDir);

	const std::string splitObj = (outDir / "merged_split.obj").string();
	const std::string splitSing = (outDir / "merged_split_singularity.txt").string();
	ASSERT_TRUE(mesh.saveSplitUnitCellWithSingularity(splitObj, splitSing, 2));

	auto fusedGeom = xtpms::computeVertexGeometry(mesh);
	double fusedMax = 0.0, fusedAvg = 0.0;
	for (auto& vr : fusedGeom.vrings) {
		fusedMax = std::max(fusedMax, std::abs(vr.H));
		fusedAvg += std::abs(vr.H);
	}
	fusedAvg /= static_cast<double>(mesh.n_vertices());

	std::ifstream singIn(splitSing);
	ASSERT_TRUE(singIn.good());
	int singLines = 0;
	double singMax = 0.0, singSum = 0.0;
	std::string line;
	while (std::getline(singIn, line)) {
		if (line.empty())
			continue;
		const double v = std::stod(line);
		singMax = std::max(singMax, v);
		singSum += v;
		++singLines;
	}

	xtpms::DefaultTriMesh splitMesh;
	ASSERT_TRUE(OpenMesh::IO::read_mesh(splitMesh, splitObj));
	EXPECT_EQ(singLines, static_cast<int>(splitMesh.n_vertices()))
		<< "singularity txt lines must match split OBJ vertex count";

	std::cout << "merged fused: nv=" << mesh.n_vertices() << " bnd=" << countBoundaryEdges(mesh)
			  << " fusedMaxH=" << fusedMax << " fusedAvgH=" << fusedAvg << "\n";
	std::cout << "split export: nv=" << splitMesh.n_vertices() << " singLines=" << singLines
			  << " singMax=" << singMax
			  << " singAvg=" << (singLines > 0 ? singSum / singLines : 0.0) << "\n";
	std::cout << "saved: " << splitObj << "\n       " << splitSing << "\n";
}

TEST(Surgery, DiagnoseSingularityAtBoundary) {
	namespace fs = std::filesystem;
	const char* envPath = std::getenv("XTPMS_SURGERY_MESH");
	if (envPath == nullptr || envPath[0] == '\0') {
		GTEST_SKIP() << "Set XTPMS_SURGERY_MESH to an OBJ path to run this test";
	}
	const fs::path meshPath(envPath);
	if (!fs::exists(meshPath)) {
		GTEST_SKIP() << "Mesh not found: " << meshPath.string();
	}

	xtpms::DefaultTriMesh src;
	ASSERT_TRUE(OpenMesh::IO::read_mesh(src, meshPath.string()));

	const Vec3d hp(1.0, 1.0, 1.0);
	auto mesh = loadPeriodicMeshLikeCli(src, hp);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);

	const double L[3] = {2.0 * hp[0], 2.0 * hp[1], 2.0 * hp[2]};
	const double faceTol = 1e-3;

	auto onDomainFace = [&](const Vec3d& p) {
		for (int i = 0; i < 3; ++i) {
			const double pi = static_cast<double>(p[i]);
			if (std::abs(pi) < faceTol || std::abs(pi - L[i]) < faceTol)
				return true;
		}
		return false;
	};

	auto singMeasure = xtpms::computeSingularityMeasure(mesh, 2);
	auto geom = xtpms::computeVertexGeometry(mesh);

	auto buildRingWrap = [&](xtpms::PeriodicTriMesh::VertexHandle vh) {
		Eigen::Vector3d center(static_cast<double>(mesh.point(vh)[0]),
							   static_cast<double>(mesh.point(vh)[1]),
							   static_cast<double>(mesh.point(vh)[2]));
		std::vector<Eigen::Vector3d> ring;
		if (mesh.is_boundary(vh)) {
			for (auto voh = mesh.cvoh_iter(vh); voh.is_valid(); ++voh) {
				Vec3d ev =
					mesh.wrapVector(mesh.point(mesh.to_vertex_handle(*voh)) - mesh.point(vh));
				ring.push_back(center + Eigen::Vector3d(ev[0], ev[1], ev[2]));
			}
		} else {
			auto he_start = mesh.halfedge_handle(vh);
			auto he = he_start;
			do {
				Vec3d ev = mesh.wrapVector(mesh.point(mesh.to_vertex_handle(he)) - mesh.point(vh));
				ring.push_back(center + Eigen::Vector3d(ev[0], ev[1], ev[2]));
				he = mesh.opposite_halfedge_handle(mesh.prev_halfedge_handle(he));
			} while (he != he_start && ring.size() < 30);
		}
		return xtpms::Compile1ring(center, ring);
	};

	struct Entry {
		int vi;
		double sing;
		double H;
		double K;
		double singWrap;
		bool onFace;
		int valence;
		Vec3d pos;
	};
	std::vector<Entry> entries;
	entries.reserve(mesh.n_vertices());
	for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
		const int vi = (*v_it).idx();
		const auto& vr = geom.vrings[static_cast<std::size_t>(vi)];
		const double disc = std::abs(vr.H * vr.H - vr.K);
		const double sqrtDisc = std::sqrt(disc);
		const double singWrap = std::max(std::abs(vr.H + sqrtDisc), std::abs(vr.H - sqrtDisc));
		const auto crWrap = buildRingWrap(*v_it);
		const double discW = std::abs(crWrap.H * crWrap.H - crWrap.K);
		const double sqrtDiscW = std::sqrt(discW);
		const double singFromWrapRing =
			std::max(std::abs(crWrap.H + sqrtDiscW), std::abs(crWrap.H - sqrtDiscW));
		entries.push_back({vi,
						   singMeasure[static_cast<std::size_t>(vi)],
						   vr.H,
						   vr.K,
						   singFromWrapRing,
						   onDomainFace(mesh.point(*v_it)),
						   static_cast<int>(mesh.valence(*v_it)),
						   mesh.point(*v_it)});
		(void)singWrap;
	}

	std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
		return a.sing > b.sing;
	});

	int highOnFace = 0, highInterior = 0;
	const double highThr = 100.0;
	double sumAsFace = 0, sumAsInt = 0;
	int cntFace = 0, cntInt = 0;
	for (const auto& e : entries) {
		const auto& vr = geom.vrings[static_cast<std::size_t>(e.vi)];
		if (e.onFace) {
			sumAsFace += vr.As;
			++cntFace;
		} else {
			sumAsInt += vr.As;
			++cntInt;
		}
		if (e.sing < highThr)
			continue;
		if (e.onFace)
			++highOnFace;
		else
			++highInterior;
	}

	std::cout << "fused mesh nv=" << mesh.n_vertices() << " highSing(>" << highThr
			  << ") onFace=" << highOnFace << " interior=" << highInterior << "\n";
	std::cout << "avg As onFace=" << (cntFace ? sumAsFace / cntFace : 0)
			  << " interior=" << (cntInt ? sumAsInt / cntInt : 0) << " (nv face=" << cntFace
			  << " int=" << cntInt << ")\n";
	std::cout << "top10 fused singularity (makePeriod ring via computeVertexGeometry):\n";
	for (int i = 0; i < 10 && i < static_cast<int>(entries.size()); ++i) {
		const auto& e = entries[static_cast<std::size_t>(i)];
		std::cout << "  #" << i << " v" << e.vi << " sing=" << e.sing
				  << " singWrapRing=" << e.singWrap << " H=" << e.H << " K=" << e.K
				  << " val=" << e.valence << " onFace=" << e.onFace << " pos=(" << e.pos[0] << ","
				  << e.pos[1] << "," << e.pos[2] << ")\n";
	}

	// split export: where is max singularity in OBJ vertex order?
	xtpms::DefaultTriMesh splitMesh;
	const fs::path outDir = fs::path("artifacts/surgery/befsur0004");
	const std::string splitObj = (outDir / "merged_split.obj").string();
	const std::string splitSing = (outDir / "merged_split_singularity.txt").string();
	ASSERT_TRUE(mesh.saveSplitUnitCellWithSingularity(splitObj, splitSing, 2));
	ASSERT_TRUE(OpenMesh::IO::read_mesh(splitMesh, splitObj));

	std::vector<double> splitSingVals;
	{
		std::ifstream in(splitSing);
		std::string line;
		while (std::getline(in, line)) {
			if (!line.empty())
				splitSingVals.push_back(std::stod(line));
		}
	}
	ASSERT_EQ(splitSingVals.size(), splitMesh.n_vertices());

	int maxSplitVi = 0;
	for (int i = 1; i < static_cast<int>(splitSingVals.size()); ++i) {
		if (splitSingVals[static_cast<std::size_t>(i)] >
			splitSingVals[static_cast<std::size_t>(maxSplitVi)])
			maxSplitVi = i;
	}
	const auto maxPos = splitMesh.point(splitMesh.vertex_handle(maxSplitVi));
	std::cout << "split max singularity v" << maxSplitVi
			  << " val=" << splitSingVals[static_cast<std::size_t>(maxSplitVi)] << " pos=("
			  << maxPos[0] << "," << maxPos[1] << "," << maxPos[2] << ")\n";
	bool splitOnFace = onDomainFace(maxPos);
	std::cout << "split max on domain face=" << splitOnFace << "\n";

	// dump neighbor geometry for top fused outlier
	if (!entries.empty()) {
		const int topVi = entries[0].vi;
		const auto topVh = mesh.vertex_handle(topVi);
		std::cout << "top v" << topVi << " neighbors:\n";
		for (auto voh = mesh.cvoh_iter(topVh); voh.is_valid(); ++voh) {
			const int ni = mesh.to_vertex_handle(*voh).idx();
			const auto np = mesh.point(mesh.vertex_handle(ni));
			const auto raw = np - mesh.point(topVh);
			const auto mp = xtpms::PeriodicTriMesh::Vec3d(static_cast<double>(raw[0]),
														  static_cast<double>(raw[1]),
														  static_cast<double>(raw[2]));
			(void)mp;
			std::cout << "  n" << ni << " pos=(" << np[0] << "," << np[1] << "," << np[2]
					  << ") rawDiff=(" << raw[0] << "," << raw[1] << "," << raw[2] << ")\n";
		}
	}
}

TEST(Surgery, ExternalMeshFromEnv) {
	namespace fs = std::filesystem;
	const char* envPath = std::getenv("XTPMS_SURGERY_MESH");
	if (envPath == nullptr || envPath[0] == '\0') {
		GTEST_SKIP() << "Set XTPMS_SURGERY_MESH to an OBJ path to run this test";
	}
	const fs::path meshPath(envPath);
	if (!fs::exists(meshPath)) {
		GTEST_SKIP() << "Mesh not found: " << meshPath.string();
	}

	xtpms::DefaultTriMesh src;
	ASSERT_TRUE(OpenMesh::IO::read_mesh(src, meshPath.string()));

	const Vec3d hp(1.0, 1.0, 1.0);
	auto mesh = loadPeriodicMeshLikeCli(src, hp);
	const int bndBefore = countBoundaryEdges(mesh);
	const int nfBefore = static_cast<int>(mesh.n_faces());
	std::cout << "external mesh: nv=" << mesh.n_vertices() << " nf=" << nfBefore
			  << " bnd=" << bndBefore << "\n";

	// Singularity uses intrinsic Delaunay flips on a connectivity copy (see
	// computeSingularityMeasure)
	auto sing = xtpms::computeSingularityMeasure(mesh, 2);
	double maxSing = 0.0, avgSing = 0.0;
	for (double s : sing) {
		maxSing = std::max(maxSing, s);
		avgSing += s;
	}
	if (!sing.empty())
		avgSing /= static_cast<double>(sing.size());
	std::cout << "before surgery (IDT singularity): maxSing=" << maxSing << " avgSing=" << avgSing
			  << "\n";

	const fs::path outDir = fs::path("artifacts/surgery") / meshPath.stem();
	fs::create_directories(outDir);
	const std::string beforePath = (outDir / "before_surgery.obj").string();
	const std::string holesPath = (outDir / "after_excision_holes.obj").string();
	const std::string preFairPath = (outDir / "after_fill_pre_fair.obj").string();
	const std::string filledPath = (outDir / "after_fill.obj").string();
	ASSERT_TRUE(mesh.saveUnitCell(beforePath));

	xtpms::SurgeryOptions opts;
	opts.singularityTol = 25.0;
	opts.surgeryType = 2;
	opts.preFillDumpPath = holesPath;			// excised mesh with holes, before CGAL fill
	opts.postFillPreFairDumpPath = preFairPath; // filled, before bilaplacian
	bool performed = mesh.surgery(opts);
	if (!performed) {
		std::cout << "default tol=25 did not trigger surgery, retry tol=5\n";
		opts.singularityTol = 5.0;
		performed = mesh.surgery(opts);
	}

	std::cout << "surgery: performed=" << performed << " nv=" << mesh.n_vertices()
			  << " nf=" << mesh.n_faces() << " bnd=" << countBoundaryEdges(mesh) << "\n";

	ASSERT_TRUE(mesh.saveUnitCell(filledPath, /*split=*/false));
	std::cout << "saved:\n  " << beforePath << "\n  " << holesPath << "  (with holes, pre-fill)"
			  << "\n  " << preFairPath << "  (filled, before bilaplacian)"
			  << "\n  " << filledPath << "  (after bilaplacian fair)\n";
	if (performed) {
		EXPECT_GT(mesh.n_faces(), 0u);
		EXPECT_EQ(countBoundaryEdges(mesh), 0) << "surgery should leave a closed mesh";
		EXPECT_TRUE(fs::exists(holesPath));
		EXPECT_TRUE(fs::exists(preFairPath));
		EXPECT_TRUE(fs::exists(filledPath));
	} else {
		EXPECT_GT(mesh.n_faces(), 0u);
	}
}

// ──────────────────────────────────────────────────────────
// ADC unit tests
// ──────────────────────────────────────────────────────────

TEST(AsymptoticConductivity, GyroidSolveADC) {
	const Vec3d hp(0.5, 0.5, 0.5);
	auto mesh = makeClosedGyroid(hp);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);

	auto geom = xtpms::computeVertexGeometry(mesh);
	EXPECT_EQ(geom.cotWeights.size(), mesh.n_edges());
	EXPECT_EQ(geom.vertexNormals.size(), mesh.n_vertices());
	EXPECT_GT(geom.vertexAreas.sum(), 0.0);

	Eigen::MatrixX3d ulist;
	Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, ulist);

	// kA should be symmetric positive semi-definite with diagonals in (0, 1)
	std::cout << "kA =\n" << kA << "\n";
	for (int i = 0; i < 3; ++i) {
		EXPECT_GT(kA(i, i), 0.0) << "kA diagonal should be positive";
		EXPECT_LT(kA(i, i), 1.0) << "kA diagonal should be < 1";
	}
	// Symmetry
	for (int i = 0; i < 3; ++i) {
		for (int j = 0; j < i; ++j) {
			EXPECT_NEAR(kA(i, j), kA(j, i), 1e-10) << "kA should be symmetric";
		}
	}
}

TEST(AsymptoticConductivity, SkewGyroidSolveADC) {
	auto mesh = makeSkewClosedGyroid(16);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_FALSE(mesh.isOrthogonalLattice());

	auto geom = xtpms::computeVertexGeometry(mesh);
	EXPECT_EQ(geom.cotWeights.size(), mesh.n_edges());
	EXPECT_GT(geom.vertexAreas.sum(), 0.0);

	Eigen::MatrixX3d ulist;
	Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, ulist);
	ASSERT_TRUE(kA.allFinite());
	for (int i = 0; i < 3; ++i) {
		for (int j = 0; j < i; ++j)
			EXPECT_NEAR(kA(i, j), kA(j, i), 1e-8) << "kA should be symmetric";
	}
	Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(kA);
	ASSERT_EQ(eig.info(), Eigen::Success);
	EXPECT_GT(eig.eigenvalues().minCoeff(), 0.0) << "kA should be SPD on a closed TPMS";
}

TEST(AsymptoticConductivity, ObjectiveAPAC) {
	Eigen::Matrix3d kA = Eigen::Matrix3d::Identity() * 0.3;
	auto obj = xtpms::evaluateADCObjective("apac", kA);
	EXPECT_NEAR(obj.value, 0.3, 1e-10);
	EXPECT_NEAR(obj.gradient[0], 1.0 / 3.0, 1e-10);
	EXPECT_NEAR(obj.gradient[1], 1.0 / 3.0, 1e-10);
	EXPECT_NEAR(obj.gradient[2], 1.0 / 3.0, 1e-10);
}

TEST(AsymptoticConductivity, ObjectiveK00) {
	Eigen::Matrix3d kA;
	kA << 0.4, 0.01, 0.0, 0.01, 0.3, 0.0, 0.0, 0.0, 0.2;
	auto obj = xtpms::evaluateADCObjective("k00", kA);
	EXPECT_NEAR(obj.value, 0.4, 1e-10);
	EXPECT_NEAR(obj.gradient[0], 1.0, 1e-10);
	EXPECT_NEAR(obj.gradient[1], 0.0, 1e-10);
}

TEST(FundamentalForms, FaceFrame_UnitTriangle) {
	Eigen::Matrix3d tri;
	tri.col(0) = Eigen::Vector3d(0, 0, 0);
	tri.col(1) = Eigen::Vector3d(1, 0, 0);
	tri.col(2) = Eigen::Vector3d(0, 1, 0);
	auto fr = xtpms::faceFrame(tri);
	// e1 should be (1,0,0)
	EXPECT_NEAR(fr(0, 0), 1.0, 1e-10);
	EXPECT_NEAR(fr(1, 0), 0.0, 1e-10);
	EXPECT_NEAR(fr(2, 0), 0.0, 1e-10);
	// e2 should be (0,1,0)
	EXPECT_NEAR(fr(0, 1), 0.0, 1e-10);
	EXPECT_NEAR(fr(1, 1), 1.0, 1e-10);
	// n should be (0,0,0.5) (area vector)
	EXPECT_NEAR(fr(2, 2), 0.5, 1e-10);
}

TEST(FundamentalForms, Compile1ring_FlatPlane) {
	// Regular hexagonal 1-ring in a plane: H=0, K=0
	Eigen::Vector3d center(0, 0, 0);
	std::vector<Eigen::Vector3d> ring;
	for (int i = 0; i < 6; ++i) {
		double angle = i * M_PI / 3.0;
		ring.push_back(Eigen::Vector3d(std::cos(angle), std::sin(angle), 0));
	}
	xtpms::Compile1ring cr(center, ring);
	EXPECT_NEAR(cr.H, 0.0, 1e-10) << "Flat plane should have H=0";
	EXPECT_NEAR(cr.K, 0.0, 1e-2) << "Flat plane should have K=0";
	EXPECT_NEAR(cr.nv[2], 1.0, 1e-10) << "Normal should be (0,0,1)";
	EXPECT_GT(cr.As, 0.0) << "Area should be positive";
}

TEST(FundamentalForms, SecondFundamentalForm_Flat) {
	// Planar triangle + planar normals: II should be 0
	Eigen::Matrix3d tri;
	tri.col(0) = Eigen::Vector3d(0, 0, 0);
	tri.col(1) = Eigen::Vector3d(1, 0, 0);
	tri.col(2) = Eigen::Vector3d(0.5, 0.866, 0);
	// All vertex normals are (0,0,1)
	xtpms::Compile1ring v0, v1, v2;
	v0.nv = v1.nv = v2.nv = Eigen::Vector3d(0, 0, 1);
	auto be = xtpms::secondFundamentalFormEdge(tri, v0, v1, v2);
	EXPECT_NEAR(be[0], 0.0, 1e-10);
	EXPECT_NEAR(be[1], 0.0, 1e-10);
	EXPECT_NEAR(be[2], 0.0, 1e-10);
}

TEST(FundamentalForms, StrainMatrix_Invertible) {
	Eigen::Matrix3d tri;
	tri.col(0) = Eigen::Vector3d(0, 0, 0);
	tri.col(1) = Eigen::Vector3d(1, 0, 0);
	tri.col(2) = Eigen::Vector3d(0.5, 0.866, 0);
	auto fr = xtpms::faceFrame(tri);
	auto Bn = xtpms::strainMatrixEdgeStretch(tri, fr.col(0), fr.col(1));
	EXPECT_GT(std::abs(Bn.determinant()), 1e-10) << "Bn should be invertible";
}

TEST(FundamentalForms, Compile1ring_Sphere) {
	// 1-ring on a sphere: H ≈ 1/R, K ≈ 1/R^2
	const double R = 2.0;
	Eigen::Vector3d center(0, 0, R); // north pole
	std::vector<Eigen::Vector3d> ring;
	const double dphi = 0.1; // ~5.7 degrees
	for (int i = 0; i < 6; ++i) {
		double theta = i * M_PI / 3.0;
		ring.push_back(Eigen::Vector3d(R * std::sin(dphi) * std::cos(theta),
									   R * std::sin(dphi) * std::sin(theta),
									   R * std::cos(dphi)));
	}
	xtpms::Compile1ring cr(center, ring);
	// Sign of H depends on normal convention; on a sphere |H| = 1/R
	EXPECT_NEAR(std::abs(cr.H), 1.0 / R, 0.1) << "Sphere |mean curvature| should be ~1/R";
	EXPECT_NEAR(cr.K, 1.0 / (R * R), 0.1) << "Sphere Gauss curvature should be ~1/R^2";
}

TEST(AsymptoticConductivity, NonUniformPeriod_ADC) {
	// Gyroid with unequal periods; verify kA
	const Vec3d hp(0.5, 0.7, 0.4);
	auto mesh = makeClosedGyroid(hp, 20);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_GT(mesh.n_faces(), 100u);

	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d u;
	Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, u);
	double apac = kA.trace() / 3.0;

	std::cout << "=== Non-uniform period Gyroid (hp=" << hp[0] << "," << hp[1] << "," << hp[2]
			  << ") ===\n";
	std::cout << "kA =\n" << kA << "\n";
	std::cout << "APAC = " << apac << "\n";

	OpenMesh::IO::write_mesh(mesh, "gyroid_triaxis_adc.obj");

	// Gyroid APAC is theoretically 2/3; non-uniform periods may deviate due to discretization
	// Axis components should differ (unequal periods) while APAC stays near 2/3
	EXPECT_NEAR(apac, 2.0 / 3.0, 0.05) << "APAC should be near 2/3 for Gyroid";
	EXPECT_GT(kA(0, 0), 0.0);
	EXPECT_GT(kA(1, 1), 0.0);
	EXPECT_GT(kA(2, 2), 0.0);
	// Diagonals should not be identical under non-uniform periods
	EXPECT_GT(std::abs(kA(0, 0) - kA(1, 1)), 0.01) << "Non-uniform period should break isotropy";
	// Symmetry
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < i; ++j)
			EXPECT_NEAR(kA(i, j), kA(j, i), 1e-8);
}

TEST(AsymptoticConductivity, TailorAPAC_NonUniformPeriod) {
	// Unequal-period Gyroid optimized for apac with remesh + surgery
	const Vec3d hp(0.5, 0.7, 0.4);
	auto mesh = makeClosedGyroid(hp, 20);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_GT(mesh.n_faces(), 100u);

	// kA before optimization
	double apac_before;
	{
		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d u;
		Eigen::Matrix3d kA0 = xtpms::solveAsymptoticConductivity(mesh, geom, u);
		apac_before = kA0.trace() / 3.0;
		std::cout << "=== Before optimization ===\n";
		std::cout << "kA =\n" << kA0 << "\n";
		std::cout << "APAC = " << apac_before << "\n";
		mesh.saveUnitCell("tailor_apac_triaxis_before.obj");
	}

	// Optimize
	xtpms::TailorADCOptions opts;
	opts.objectiveType = "apac";
	opts.maxIter = 50;
	opts.maxStep = 1.0;
	opts.convergeTol = 1e-5;
	opts.stepTol = 1e-4;
	opts.mcfWeight = 0.1;

	opts.enableRemesh = true;
	opts.remeshOpts.outerIter = 1;
	opts.remeshOpts.innerIter = 5;
	opts.remeshOpts.adaptiveEps = 1.0;

	opts.enableSurgery = false;
	opts.outputDir = ".";
	opts.saveInterval = 10;

	xtpms::tailorADC(mesh, opts);

	// Use the last parameter set for follow-up checks
	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d u;
	Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, u);
	double apac_after = kA.trace() / 3.0;

	std::cout << "=== After optimization ===\n";
	std::cout << "kA =\n" << kA << "\n";
	std::cout << "APAC = " << apac_after << "\n";
	std::cout << "APAC change: " << apac_before << " -> " << apac_after << "\n";

	// Curvature distribution statistics
	{
		double maxH = 0, maxK = 0, maxTotalK = 0;
		double sumH = 0, sumK = 0, sumTotalK = 0;
		int nvv = static_cast<int>(mesh.n_vertices());
		for (int i = 0; i < nvv; ++i) {
			double H = geom.vrings[i].H;
			double K = geom.vrings[i].K;
			double totalK = 4 * H * H - 2 * K;
			maxH = std::max(maxH, std::abs(H));
			maxK = std::max(maxK, std::abs(K));
			maxTotalK = std::max(maxTotalK, std::abs(totalK));
			sumH += std::abs(H);
			sumK += std::abs(K);
			sumTotalK += std::abs(totalK);
		}
		std::cout << "\n=== Curvature stats ===\n";
		std::cout << "|H|:  max=" << maxH << " avg=" << sumH / nvv << "\n";
		std::cout << "|K|:  max=" << maxK << " avg=" << sumK / nvv << "\n";
		std::cout << "|4H²-2K|: max=" << maxTotalK << " avg=" << sumTotalK / nvv << "\n";

		// Adaptive target edge-length distribution
		double flatLen = opts.remeshOpts.targetLength;
		if (flatLen < 0) {
			double totalEdgeLen = 0;
			int edgeCnt = 0;
			for (auto e = mesh.edges_begin(); e != mesh.edges_end(); ++e) {
				auto he = mesh.halfedge_handle(*e, 0);
				auto ev =
					mesh.point(mesh.to_vertex_handle(he)) - mesh.point(mesh.from_vertex_handle(he));
				totalEdgeLen += ev.norm();
				++edgeCnt;
			}
			flatLen = totalEdgeLen / edgeCnt;
		}
		double epsDimless = 1.0 / opts.remeshOpts.adaptiveEps;
		const auto hp = mesh.halfPeriod();
		const double minHp = std::min(
			{static_cast<double>(hp[0]), static_cast<double>(hp[1]), static_cast<double>(hp[2])});
		double eps = epsDimless / minHp;
		double minTarget = 1e30, maxTarget = 0, sumTarget = 0;
		int edgeCnt2 = 0;
		for (auto e = mesh.edges_begin(); e != mesh.edges_end(); ++e) {
			// Simple estimate: average totalK of the two endpoints
			auto he = mesh.halfedge_handle(*e, 0);
			int v0 = mesh.from_vertex_handle(he).idx();
			int v1 = mesh.to_vertex_handle(he).idx();
			double H0 = geom.vrings[v0].H, K0 = geom.vrings[v0].K;
			double H1 = geom.vrings[v1].H, K1 = geom.vrings[v1].K;
			double avgTK = ((4 * H0 * H0 - 2 * K0) + (4 * H1 * H1 - 2 * K1)) / 2.0;
			double L = flatLen * eps / (std::sqrt(std::abs(avgTK)) + eps);
			minTarget = std::min(minTarget, L);
			maxTarget = std::max(maxTarget, L);
			sumTarget += L;
			++edgeCnt2;
		}
		std::cout << "flatLen=" << flatLen << " minHalfPeriod=" << minHp
				  << " epsDimless=" << epsDimless << " eps=" << eps << "\n";
		std::cout << "adaptive target: min=" << minTarget << " max=" << maxTarget
				  << " avg=" << sumTarget / edgeCnt2 << "\n";

		// Actual edge-length distribution
		double minEdge = 1e30, maxEdge = 0, sumEdge = 0;
		for (auto e = mesh.edges_begin(); e != mesh.edges_end(); ++e) {
			auto he = mesh.halfedge_handle(*e, 0);
			auto ev =
				mesh.point(mesh.to_vertex_handle(he)) - mesh.point(mesh.from_vertex_handle(he));
			double len = ev.norm();
			minEdge = std::min(minEdge, len);
			maxEdge = std::max(maxEdge, len);
			sumEdge += len;
		}
		std::cout << "actual edge len: min=" << minEdge << " max=" << maxEdge
				  << " avg=" << sumEdge / edgeCnt2 << "\n";
	}

	mesh.saveUnitCell("tailor_apac_triaxis_after.obj");

	// Post MCF smooth: run pure MCF for a few steps
	{
		std::cout << "\n=== Post MCF smooth ===\n";
		auto geomMcf = xtpms::computeVertexGeometry(mesh);
		for (int mcfIter = 0; mcfIter < 20; ++mcfIter) {
			double mcfStep = 0.01;
			double maxLx = 0;
			for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
				int vi = (*v_it).idx();
				Eigen::Vector3d lx(
					geomMcf.vrings[vi].Lx[0], geomMcf.vrings[vi].Lx[1], geomMcf.vrings[vi].Lx[2]);
				maxLx = std::max(maxLx, lx.norm());
				auto p = mesh.point(*v_it);
				mesh.set_point(
					*v_it,
					Vec3d(p[0] + static_cast<xtpms::DefaultTriMesh::Scalar>(mcfStep * lx[0]),
						  p[1] + static_cast<xtpms::DefaultTriMesh::Scalar>(mcfStep * lx[1]),
						  p[2] + static_cast<xtpms::DefaultTriMesh::Scalar>(mcfStep * lx[2])));
			}
			geomMcf = xtpms::computeVertexGeometry(mesh);
			Eigen::MatrixX3d uMcf;
			Eigen::Matrix3d kMcf = xtpms::solveAsymptoticConductivity(mesh, geomMcf, uMcf);
			double apacMcf = kMcf.trace() / 3.0;
			if (mcfIter % 5 == 0 || mcfIter == 19)
				std::cout << "  mcf iter=" << mcfIter << " APAC=" << apacMcf << " maxLx=" << maxLx
						  << "\n";
		}
		mesh.saveUnitCell("tailor_apac_triaxis_after_mcf.obj");
		auto geomFinal = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d uFinal;
		Eigen::Matrix3d kFinal = xtpms::solveAsymptoticConductivity(mesh, geomFinal, uFinal);
		std::cout << "  Final APAC after MCF = " << kFinal.trace() / 3.0 << "\n";
	}

	// splitUnitCell test
	{
		int nvBefore = static_cast<int>(mesh.n_vertices());
		int nfBefore = static_cast<int>(mesh.n_faces());
		int bndBefore = countBoundaryEdges(mesh);

		mesh.splitUnitCell();

		int nvAfter = static_cast<int>(mesh.n_vertices());
		int nfAfter = static_cast<int>(mesh.n_faces());
		int bndAfter = countBoundaryEdges(mesh);

		std::cout << "\n=== splitUnitCell ===\n";
		std::cout << "Before: nv=" << nvBefore << " nf=" << nfBefore << " bnd=" << bndBefore
				  << "\n";
		std::cout << "After:  nv=" << nvAfter << " nf=" << nfAfter << " bnd=" << bndAfter << "\n";

		OpenMesh::IO::write_mesh(mesh, "tailor_apac_triaxis_split.obj");
		std::cout << "Saved tailor_apac_triaxis_split.obj\n";

		EXPECT_GT(bndAfter, 0) << "splitUnitCell should produce boundary edges";
	}

	EXPECT_GT(apac_after, 0.5) << "APAC should remain reasonable";
	EXPECT_GT(mesh.n_faces(), 0u);
}

TEST(AsymptoticConductivity, TailorAPAC_PerturbedP) {
	// Triply periodic perturbation of Schwarz P: no longer a minimal surface
	const Vec3d hp(1.0, 1.0, 1.0);
	const double Lx = 2.0, Ly = 2.0, Lz = 2.0;
	auto src = makeTPMSMC(
		hp,
		[Lx, Ly, Lz](double x, double y, double z) {
			double px = 2.0 * M_PI * x / Lx, py = 2.0 * M_PI * y / Ly, pz = 2.0 * M_PI * z / Lz;
			// Schwarz P + triply periodic perturbation
			double base = std::cos(px) + std::cos(py) + std::cos(pz);
			double perturb =
				0.6 * std::sin(2 * px) * std::sin(py) + 0.5 * std::cos(3 * py) * std::sin(pz) +
				0.4 * std::sin(px) * std::cos(2 * pz) + 0.3 * std::sin(2 * px) * std::cos(2 * py) +
				0.35 * std::cos(px) * std::sin(3 * pz);
			return base + perturb;
		},
		24);
	auto mesh = makeClosedTPMS(hp, src);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_GT(mesh.n_faces(), 100u);

	// Before optimization
	double apac_before;
	{
		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d u;
		Eigen::Matrix3d kA0 = xtpms::solveAsymptoticConductivity(mesh, geom, u);
		apac_before = kA0.trace() / 3.0;
		std::cout << "=== Perturbed P Before optimization ===\n";
		std::cout << "kA =\n" << kA0 << "\n";
		std::cout << "APAC = " << apac_before << "\n";
		mesh.saveUnitCell("perturbed_p_before.obj");
	}

	// Optimize
	xtpms::TailorADCOptions opts;
	opts.objectiveType = "apac";
	opts.maxIter = 200;
	opts.maxStep = 0.3;
	opts.convergeTol = 1e-5;
	opts.stepTol = 1e-4;
	opts.preconditionStrength = 1.0;

	opts.enableRemesh = true;
	opts.remeshOpts.outerIter = 1;
	opts.remeshOpts.innerIter = 3;

	opts.enableSurgery = false;
	opts.mcfWeight = 0.1; // mean-curvature-flow regularization

	opts.outputDir = ".";
	opts.saveInterval = 1;

	xtpms::tailorADC(mesh, opts);

	// After optimization
	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d u;
	Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, u);
	double apac_after = kA.trace() / 3.0;

	std::cout << "=== Perturbed P After optimization ===\n";
	std::cout << "kA =\n" << kA << "\n";
	std::cout << "APAC = " << apac_after << "\n";
	std::cout << "APAC change: " << apac_before << " -> " << apac_after << "\n";

	mesh.saveUnitCell("perturbed_p_after.obj");

	EXPECT_GT(apac_after, apac_before - 0.01) << "APAC should improve or stay";
	EXPECT_GT(mesh.n_faces(), 0u);
}

TEST(AsymptoticConductivity, TailorAPAC_Rod3) {
	// Load rod3-2.obj from file; period [0,2]^3
	namespace fs = std::filesystem;
	const fs::path meshPath(R"(tests/data/rod3-2.obj)");
	if (!fs::exists(meshPath)) {
		GTEST_SKIP() << "rod3-2.obj not found: " << meshPath.string();
	}

	xtpms::DefaultTriMesh src;
	ASSERT_TRUE(OpenMesh::IO::read_mesh(src, meshPath.string()));
	ASSERT_GT(src.n_vertices(), 0u);

	const Vec3d hp(1.0, 1.0, 1.0); // half-period = 1, full period = 2
	// Dump original mesh (before merge)
	OpenMesh::IO::write_mesh(src, "rod3_raw.obj");

	auto mesh = makeClosedTPMS(hp, src);
	ASSERT_GT(mesh.n_faces(), 0u);
	std::cout << "rod3: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " bnd=" << countBoundaryEdges(mesh) << "\n";
	mesh.saveUnitCell("rod3_after_merge.obj");

	// Preprocess: smooth + remesh loop to fair junctions
	std::cout << "=== Pre-smoothing ===\n";
	for (int pre = 0; pre < 5; ++pre) {
		// MCF smooth
		auto geomPre = xtpms::computeVertexGeometry(mesh);
		double maxLx = 0;
		for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
			int vi = (*v_it).idx();
			auto& lx = geomPre.vrings[vi].Lx;
			double lxn = lx.norm();
			maxLx = std::max(maxLx, lxn);
			auto p = mesh.point(*v_it);
			double step = 0.05;
			mesh.set_point(*v_it,
						   Vec3d(p[0] + static_cast<xtpms::DefaultTriMesh::Scalar>(step * lx[0]),
								 p[1] + static_cast<xtpms::DefaultTriMesh::Scalar>(step * lx[1]),
								 p[2] + static_cast<xtpms::DefaultTriMesh::Scalar>(step * lx[2])));
		}
		// remesh
		xtpms::RemeshOptions ropts;
		ropts.outerIter = 1;
		ropts.innerIter = 5;
		ropts.targetLength = 2.0 * 0.15; // minPeriod * 0.15
		ropts.minLength = ropts.targetLength * 0.1;
		ropts.adaptiveEps = 1.0;
		xtpms::delaunayRemesh(mesh, ropts);
		bool hasBnd = false;
		for (auto e = mesh.edges_begin(); e != mesh.edges_end() && !hasBnd; ++e)
			if (mesh.is_boundary(*e))
				hasBnd = true;
		if (hasBnd)
			mesh.mergePeriodBoundary();

		std::cout << "  pre " << pre << ": nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
				  << " maxLx=" << maxLx << " bnd=" << countBoundaryEdges(mesh) << "\n";
	}
	mesh.saveUnitCell("rod3_pre_smoothed.obj");

	// Before optimization
	double apac_before;
	{
		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d u;
		Eigen::Matrix3d kA0 = xtpms::solveAsymptoticConductivity(mesh, geom, u);
		apac_before = kA0.trace() / 3.0;
		std::cout << "=== Rod3 Before optimization ===\n";
		std::cout << "kA =\n" << kA0 << "\n";
		std::cout << "APAC = " << apac_before << "\n";
	}

	// Optimize (same parameters as NonUniformPeriod)
	xtpms::TailorADCOptions opts;
	opts.objectiveType = "apac";
	opts.maxIter = 100;
	opts.maxStep = 1.0;
	opts.convergeTol = 1e-5;
	opts.stepTol = 1e-4;
	opts.mcfWeight = 0.1;

	opts.enableRemesh = true;
	opts.remeshOpts.outerIter = 1;
	opts.remeshOpts.innerIter = 5;
	opts.remeshOpts.adaptiveEps = 1.0;

	opts.enableSurgery = true;
	opts.surgeryInterval = 20;
	opts.surgeryStartIter = 40;
	opts.surgeryOpts.singularityTol = 50.0;

	opts.outputDir = ".";
	opts.saveInterval = 1;

	xtpms::tailorADC(mesh, opts);

	// After optimization
	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d u;
	Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, u);
	double apac_after = kA.trace() / 3.0;

	std::cout << "=== Rod3 After optimization ===\n";
	std::cout << "kA =\n" << kA << "\n";
	std::cout << "APAC = " << apac_after << "\n";
	std::cout << "APAC change: " << apac_before << " -> " << apac_after << "\n";

	mesh.saveUnitCell("rod3_after.obj");

	EXPECT_GT(apac_after, apac_before - 0.01);
	EXPECT_GT(mesh.n_faces(), 0u);
}

// Long-split midpoint between a Py-only and a Pz-only endpoint (neither on Py∩Pz,
// mid in the cell interior) must NOT inherit Py or Pz. Shared locks are empty;
// neither plane is strictly crossed (an endpoint lies on each), so the mid stays free.
//
// This is a lock-rule unit probe, not a closed-manifold remesh soak: a 2-face digon
// is enough. Default maxEuclideanEdgeFrac (~0.3) would reject the long Py–Pz edge
// at remesh_input_shift before any split runs — raise the guard for this test only.
TEST(DelaunayRemesh, LongSplitMidPyPzEndsGetsNoPlaneLock) {
	using Point = xtpms::PeriodicTriMesh::Point;
	using VH = xtpms::PeriodicTriMesh::VertexHandle;
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(Vec3d(0.5, 0.5, 0.5));

	// Edge from Py (y=0) to Pz (z=0); both off the Py∩Pz ridge (x-line at y=z=0).
	const VH vPy = mesh.add_vertex(Point(0.25, 0.0, 0.40));
	const VH vPz = mesh.add_vertex(Point(0.25, 0.60, 0.0));
	const VH vA = mesh.add_vertex(Point(0.85, 0.30, 0.30));
	const VH vB = mesh.add_vertex(Point(0.05, 0.30, 0.30));
	ASSERT_TRUE(mesh.add_face(vPy, vPz, vA).is_valid());
	ASSERT_TRUE(mesh.add_face(vPy, vB, vPz).is_valid());
	// Digon is intentionally open; remesh may warn on boundary edges.

	std::vector<xtpms::SymPlaneLock> locks(mesh.n_vertices(), 0);
	locks[static_cast<std::size_t>(vPy.idx())] = xtpms::kSymLockPy;
	locks[static_cast<std::size_t>(vPz.idx())] = xtpms::kSymLockPz;

	xtpms::RemeshOptions ro;
	ro.symmetry = xtpms::RemeshSymmetry::Ortho;
	ro.lockOrthoSymPlanes = true;
	ro.orthoSymMode = 0;
	ro.outerIter = 1;
	ro.innerIter = 1;
	ro.targetLength = 0.08; // force long-split of |Py–Pz| ≈ 0.67
	ro.minLength = 0.02;
	ro.splitRatio = 1.5;
	ro.collapseRatio = 0.1; // discourage collapse for this probe
	ro.adaptiveEps = 0.0;
	ro.maxEuclideanEdgeFracOfMinPeriod = 2.0; // allow long probe edge through input check
	ro.inheritedSymLocks = locks;

	std::vector<xtpms::SymPlaneLock> outLocks;
	ASSERT_TRUE(xtpms::delaunayRemesh(mesh, ro, &outLocks))
		<< "probe remesh must run (check maxEuclideanEdgeFrac / lock setup)";
	ASSERT_EQ(outLocks.size(), mesh.n_vertices());

	// Assert specifically: new interior verts (the long-split mid) carry neither Py nor Pz.
	int interiorNew = 0;
	int interiorWithPyOrPz = 0;
	for (auto vi = mesh.vertices_begin(); vi != mesh.vertices_end(); ++vi) {
		if (mesh.status(*vi).deleted())
			continue;
		const auto p = mesh.point(*vi);
		const auto L = outLocks[static_cast<std::size_t>(vi->idx())];
		const bool onPy = std::abs(static_cast<double>(p[1])) <= 1e-8 ||
						  std::abs(static_cast<double>(p[1]) - 1.0) <= 1e-8;
		const bool onPz = std::abs(static_cast<double>(p[2])) <= 1e-8 ||
						  std::abs(static_cast<double>(p[2]) - 1.0) <= 1e-8;
		if (!onPy)
			EXPECT_EQ(L & xtpms::kSymLockPy, 0) << "v" << vi->idx() << " p=(" << p << ")";
		if (!onPz)
			EXPECT_EQ(L & xtpms::kSymLockPz, 0) << "v" << vi->idx() << " p=(" << p << ")";
		if (!onPy && !onPz) {
			++interiorNew;
			if (L & (xtpms::kSymLockPy | xtpms::kSymLockPz))
				++interiorWithPyOrPz;
		}
	}
	EXPECT_GT(mesh.n_vertices(), 4u) << "long-split must insert at least one mid";
	EXPECT_GT(interiorNew, 0) << "need an interior mid to check lock inheritance";
	EXPECT_EQ(interiorWithPyOrPz, 0) << "interior long-split mid must not inherit Py|Pz";
}

// Eighth: locked vert must not cross/land on another plane — keep old b (no snap/OR).
TEST(SymPlaneLock, EighthPeLockedRefuseCrossOtherPeKeepsCoord) {
	const Eigen::Vector3d period(1.0, 1.0, 1.0);
	{
		// pe×pe: continuous cross of z=0 with Py lock.
		Eigen::Vector3d p0(0.5, 1.0, 0.01);
		Eigen::Vector3d p1(0.5, 1.0, -0.01);
		xtpms::SymPlaneLock L = xtpms::kSymLockPy;
		ASSERT_TRUE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[2], 0.01);
		EXPECT_EQ(L, xtpms::kSymLockPy);
	}
	{
		// pe×pe wrap hop that raw signs miss (0.0007 → 0.9999) but unfold sees.
		Eigen::Vector3d p0(0.859, 1.0, 0.000727);
		Eigen::Vector3d p1(0.859, 1.0, 0.999884);
		xtpms::SymPlaneLock L = xtpms::kSymLockPy;
		ASSERT_TRUE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[2], 0.000727) << "b coord kept; no side swap via wrap";
		EXPECT_EQ(p1[0], 0.859);
		EXPECT_EQ(L, xtpms::kSymLockPy) << "must not OR Pz (twins would co-locate)";
	}
	{
		// Exact land on z=0 also refused.
		Eigen::Vector3d p0(0.5, 1.0, 0.01);
		Eigen::Vector3d p1(0.5, 1.0, 0.0);
		xtpms::SymPlaneLock L = xtpms::kSymLockPy;
		ASSERT_TRUE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[2], 0.01);
	}
	{
		// Cubic/Oh48: pe faces are not mirror-equivalent — no refuse.
		Eigen::Vector3d p0(0.5, 1.0, 0.01);
		Eigen::Vector3d p1(0.5, 1.0, -0.01);
		xtpms::SymPlaneLock L = xtpms::kSymLockPy;
		EXPECT_FALSE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/false));
		EXPECT_EQ(p1[2], -0.01);
	}
	{
		// Same-side move: unchanged.
		Eigen::Vector3d p0(0.5, 1.0, 0.2);
		Eigen::Vector3d p1(0.5, 1.0, 0.1);
		xtpms::SymPlaneLock L = xtpms::kSymLockPy;
		EXPECT_FALSE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[2], 0.1);
	}
}

// pe×mi / mi×mi / mi×pe — same unfold+sign+keep-old-b contract as pe×pe (014 class).
// Cut axis must differ from the lock axis (b != a).
TEST(SymPlaneLock, EighthLockedRefuseCrossOtherPlaneCombos) {
	const Eigen::Vector3d period(1.0, 1.0, 1.0);
	const double c = 0.5;
	{
		// pe×mi: Py-locked vert crosses Cz (z=c).
		Eigen::Vector3d p0(0.25, 1.0, c + 0.01);
		Eigen::Vector3d p1(0.25, 1.0, c - 0.01);
		xtpms::SymPlaneLock L = xtpms::kSymLockPy;
		ASSERT_TRUE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[2], p0[2]);
		EXPECT_EQ(L, xtpms::kSymLockPy);
	}
	{
		// mi×mi: Cz-locked vert crosses Cy (014 marks: v14/v16 about y=c).
		Eigen::Vector3d p0(0.123, c + 0.0001, c);
		Eigen::Vector3d p1(0.123, c - 0.0001, c);
		xtpms::SymPlaneLock L = xtpms::kSymLockCz;
		ASSERT_TRUE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[1], p0[1]);
		EXPECT_EQ(p1[2], c);
		EXPECT_EQ(L, xtpms::kSymLockCz);
	}
	{
		// mi×pe: Cz-locked vert crosses Py@0 (other-axis pe).
		Eigen::Vector3d p0(0.3, 0.01, c);
		Eigen::Vector3d p1(0.3, -0.01, c);
		xtpms::SymPlaneLock L = xtpms::kSymLockCz;
		ASSERT_TRUE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[1], 0.01) << "keep old y; no cross of Py@0";
		EXPECT_EQ(L, xtpms::kSymLockCz);
	}
	{
		// mi×pe wrap: Cz lock, hop across y=0 via storage near L.
		Eigen::Vector3d p0(0.3, 0.0005, c);
		Eigen::Vector3d p1(0.3, 0.9995, c);
		xtpms::SymPlaneLock L = xtpms::kSymLockCz;
		ASSERT_TRUE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[1], 0.0005);
	}
	{
		// Free vert crossing Cy: refuse (013/014 class — no free straddle of mi).
		Eigen::Vector3d p0(0.123, c + 0.01, 0.4);
		Eigen::Vector3d p1(0.123, c - 0.01, 0.4);
		xtpms::SymPlaneLock L = 0;
		ASSERT_TRUE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[1], p0[1]);
	}
	{
		// Free vert wrap-hop across pe@0 (013: 3849 y=+1e-4 → L-eps).
		Eigen::Vector3d p0(0.987, 0.0001, 0.82);
		Eigen::Vector3d p1(0.987, 0.9999, 0.82);
		xtpms::SymPlaneLock L = 0;
		ASSERT_TRUE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[1], 0.0001) << "free must not wrap across pe";
	}
	{
		// Free same-side move: ok.
		Eigen::Vector3d p0(0.123, 0.2, 0.4);
		Eigen::Vector3d p1(0.123, 0.1, 0.4);
		xtpms::SymPlaneLock L = 0;
		EXPECT_FALSE(xtpms::refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true));
		EXPECT_EQ(p1[1], 0.1);
	}
}

// Near-Pz free vert must stay free through Eighth rebuild (no pe-stamp / snap).
// Reproduces 001 iter29 class: z = 1 - 7e-6 free next to Pz-locked verts.
TEST(SymmetryPatch, EighthNearPzFreeNotPeTagged) {
	using Point = xtpms::PeriodicTriMesh::Point;
	using VH = xtpms::PeriodicTriMesh::VertexHandle;
	const Vec3d hp(0.5, 0.5, 0.5);
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(hp);

	// Closed-ish patch in [0,1]^3 with one free vert hugging Pz@L.
	const VH v0 = mesh.add_vertex(Point(0.6f, 0.6f, 1.0f));   // Pz
	const VH v1 = mesh.add_vertex(Point(0.7f, 0.6f, 1.0f));   // Pz
	const VH v2 = mesh.add_vertex(Point(0.65f, 0.7f, 1.0f));  // Pz
	const VH vFree = mesh.add_vertex(Point(0.65f, 0.65f, 0.999993f)); // near Pz, free
	const VH vIn = mesh.add_vertex(Point(0.65f, 0.65f, 0.8f)); // interior
	mesh.add_face(v0, v1, vFree);
	mesh.add_face(v1, v2, vFree);
	mesh.add_face(v2, v0, vFree);
	mesh.add_face(v0, vIn, v1);
	mesh.add_face(v1, vIn, v2);
	mesh.add_face(v2, vIn, v0);
	mesh.add_face(vFree, vIn, v0);
	mesh.add_face(vFree, v1, vIn);
	mesh.add_face(vFree, v2, vIn);

	std::vector<std::uint16_t> locks(mesh.n_vertices(), 0);
	locks[static_cast<std::size_t>(v0.idx())] = xtpms::kSymLockPz;
	locks[static_cast<std::size_t>(v1.idx())] = xtpms::kSymLockPz;
	locks[static_cast<std::size_t>(v2.idx())] = xtpms::kSymLockPz;
	locks[static_cast<std::size_t>(vFree.idx())] = 0;
	locks[static_cast<std::size_t>(vIn.idx())] = 0;

	const Eigen::Vector3d freeBefore = xtpms::toEig(mesh.point(vFree));
	ASSERT_GT(freeBefore[2], 0.999);
	ASSERT_LT(freeBefore[2], 1.0);

	xtpms::SymmetryPatch sym;
	sym.mode = xtpms::OrthoSymmetryMode::Eighth;
	xtpms::SymRebuildStats st;
	sym.rebuild(mesh, &st, &locks);

	const auto outLocks = sym.exportRemeshLocks();
	ASSERT_EQ(outLocks.size(), mesh.n_vertices());

	// Every rebuilt vert that is not exactly on 0/L must not carry pe on that axis.
	int nearPzFree = 0;
	for (auto vh : mesh.vertices()) {
		if (mesh.status(vh).deleted())
			continue;
		const Eigen::Vector3d p = xtpms::toEig(mesh.point(vh));
		const auto Lbit = outLocks[static_cast<std::size_t>(vh.idx())];
		for (int a = 0; a < 3; ++a) {
			const double wa = p[a];
			const bool exactPe = (wa == 0.0 || wa == 1.0);
			const bool peBit =
				(Lbit & static_cast<std::uint16_t>(xtpms::kSymLockPx << a)) != 0;
			if (!exactPe) {
				EXPECT_FALSE(peBit) << "v" << vh.idx() << " ax=" << a << " p=" << p.transpose()
									<< " must not be pe-tagged off-plane";
				if (a == 2 && wa > 0.999 && wa < 1.0)
					++nearPzFree;
			}
		}
	}
	// Rebuild may move/orbit verts; at least confirm no off-plane pe tags (above).
	(void)nearPzFree;
	EXPECT_EQ(st.weldDupFaces, 0) << "near-pe free must not create pe-planar weld dups";
}

// Pe-planar domain triangle: pe-flip coset must be skipped (no emit+weldDup slit).
TEST(SymmetryPatch, EighthPePlanarFaceNoOrbitDup) {
	using Point = xtpms::PeriodicTriMesh::Point;
	using VH = xtpms::PeriodicTriMesh::VertexHandle;
	const Vec3d hp(0.5, 0.5, 0.5);

	// Crafted pe-planar face on Pz@L (all three verts Pz-locked) plus an interior apex.
	// Oriented as a tet so each edge has opposing halfedges. Stats fill before assembly.
	xtpms::PeriodicTriMesh craft;
	craft.setHalfPeriod(hp);
	const VH a = craft.add_vertex(Point(0.60f, 0.60f, 1.0f));
	const VH b = craft.add_vertex(Point(0.80f, 0.60f, 1.0f));
	const VH c = craft.add_vertex(Point(0.70f, 0.80f, 1.0f));
	const VH d = craft.add_vertex(Point(0.70f, 0.70f, 0.70f));
	auto addOriented = [&](VH x, VH y, VH z) {
		auto fh = craft.add_face(x, y, z);
		if (!fh.is_valid())
			fh = craft.add_face(x, z, y);
		ASSERT_TRUE(fh.is_valid()) << "failed to add face";
	};
	addOriented(a, b, c); // pe-planar
	addOriented(a, d, b);
	addOriented(b, d, c);
	addOriented(c, d, a);
	std::vector<std::uint16_t> craftLocks(craft.n_vertices(), 0);
	craftLocks[static_cast<std::size_t>(a.idx())] = xtpms::kSymLockPz;
	craftLocks[static_cast<std::size_t>(b.idx())] = xtpms::kSymLockPz;
	craftLocks[static_cast<std::size_t>(c.idx())] = xtpms::kSymLockPz;

	xtpms::SymmetryPatch symCraft;
	symCraft.mode = xtpms::OrthoSymmetryMode::Eighth;
	xtpms::SymRebuildStats stCraft;
	symCraft.rebuild(craft, &stCraft, &craftLocks);
	EXPECT_GT(stCraft.planarSkipped, 0)
		<< "pe-planar triangle must skip pe-flip coset copies";
	EXPECT_EQ(stCraft.weldDupFaces, 0)
		<< "pe-planar pe-flip copies must be skipped, not weldDup'd";

	// Closed seed regression: idempotent rebuild stays closed with no weld dups.
	auto mesh = makeClosedSchwarzP(hp, 24);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	const int chi0 = eulerChi(mesh);
	xtpms::SymmetryPatch sym0;
	sym0.mode = xtpms::OrthoSymmetryMode::Eighth;
	xtpms::SymRebuildStats st0;
	sym0.rebuild(mesh, &st0);
	ASSERT_EQ(countBoundaryEdges(mesh), 0);
	ASSERT_EQ(eulerChi(mesh), chi0);
	const auto locks = sym0.exportRemeshLocks();
	ASSERT_EQ(locks.size(), mesh.n_vertices());

	xtpms::SymmetryPatch sym1;
	sym1.mode = xtpms::OrthoSymmetryMode::Eighth;
	xtpms::SymRebuildStats st1;
	sym1.rebuild(mesh, &st1, &locks);
	EXPECT_EQ(countBoundaryEdges(mesh), 0);
	EXPECT_EQ(eulerChi(mesh), chi0);
	EXPECT_EQ(st1.rejected, 0);
	EXPECT_EQ(st1.weldDupFaces, 0);
}

// Phase2 unfolds free@z≈0 to z=L+ε. That copy must NOT be clamped onto L and pe-stamped
// (001 oct14 class). Edge/period-plane cuts may mint a new pe vert on the plane; the
// free copy keeps its off-plane identity (no pe bit, coord not forced to L).
TEST(SymmetryPatch, EighthOutsideFreePeriodCopyCutNotClamped) {
	using Point = xtpms::PeriodicTriMesh::Point;
	using VH = xtpms::PeriodicTriMesh::VertexHandle;
	const Vec3d hp(0.5, 0.5, 0.5);
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(hp);

	// One wrapping triangle pe@L — free@near0 (Phase2 copies free to z≈1.000007),
	// plus an interior apex so each edge has an opposite halfedge (OpenMesh tet).
	const VH vPe0 = mesh.add_vertex(Point(0.62, 0.62, 1.0));
	const VH vPe1 = mesh.add_vertex(Point(0.78, 0.62, 1.0));
	const VH vFree = mesh.add_vertex(Point(0.70, 0.68, 7.0e-6)); // near 0, FREE
	const VH vIn = mesh.add_vertex(Point(0.70, 0.68, 0.72));
	auto addOriented = [&](VH x, VH y, VH z) -> bool {
		auto fh = mesh.add_face(x, y, z);
		if (!fh.is_valid())
			fh = mesh.add_face(x, z, y);
		return fh.is_valid();
	};
	ASSERT_TRUE(addOriented(vPe0, vPe1, vFree));
	ASSERT_TRUE(addOriented(vPe0, vIn, vPe1));
	ASSERT_TRUE(addOriented(vPe1, vIn, vFree));
	ASSERT_TRUE(addOriented(vFree, vIn, vPe0));

	std::vector<std::uint16_t> locks(mesh.n_vertices(), 0);
	locks[static_cast<std::size_t>(vPe0.idx())] = xtpms::kSymLockPz;
	locks[static_cast<std::size_t>(vPe1.idx())] = xtpms::kSymLockPz;

	const double freeX = 0.70;
	const double freeY = 0.68;

	xtpms::SymmetryPatch sym;
	sym.mode = xtpms::OrthoSymmetryMode::Eighth;
	xtpms::SymRebuildStats st;
	sym.rebuild(mesh, &st, &locks);

	const auto outLocks = sym.exportRemeshLocks();
	ASSERT_EQ(outLocks.size(), mesh.n_vertices());

	int peCutsOnPlane = 0;
	for (auto vh : mesh.vertices()) {
		if (mesh.status(vh).deleted())
			continue;
		const Eigen::Vector3d p = xtpms::toEig(mesh.point(vh));
		const auto Lbit = outLocks[static_cast<std::size_t>(vh.idx())];
		for (int a = 0; a < 3; ++a) {
			const double wa = p[a];
			const bool exactPe = (wa == 0.0 || wa == 1.0);
			const bool peBit =
				(Lbit & static_cast<std::uint16_t>(xtpms::kSymLockPx << a)) != 0;
			if (peBit) {
				EXPECT_TRUE(exactPe)
					<< "pe-tagged vert must lie on exact 0/L, v" << vh.idx()
					<< " ax=" << a << " p=" << p.transpose();
			}
			if (!exactPe) {
				EXPECT_FALSE(peBit) << "off-plane vert must stay free of pe, v" << vh.idx()
									<< " ax=" << a << " p=" << p.transpose();
			}
		}
		// Free-copy clamp would place peZ exactly at the free's xy on z=L.
		const bool sameXy = std::hypot(p[0] - freeX, p[1] - freeY) < 1e-9;
		const bool peZ =
			(Lbit & static_cast<std::uint16_t>(xtpms::kSymLockPz)) != 0;
		EXPECT_FALSE(sameXy && p[2] == 1.0 && peZ)
			<< "free period-copy was clamped to pe@L at free xy (" << p.transpose()
			<< ") — want a new cut on the plane, not stamp of the copy";
		if (peZ && (p[2] == 0.0 || p[2] == 1.0))
			++peCutsOnPlane;
	}
	EXPECT_GT(peCutsOnPlane, 0) << "expected pe verts on the period plane after cut/rebuild";
	EXPECT_EQ(st.weldDupFaces, 0);
}
