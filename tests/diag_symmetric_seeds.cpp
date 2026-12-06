// Diagnostics for symmetric-seed early stops. Not a gtest — standalone main.
#include "AsymptoticConductivity.h"
#include "MarchingCubes.h"
#include "PeriodicMesh.h"
#include "PeriodicRemesh.h"
#include "SymmetryPatch.h"

#include <OpenMesh/Core/IO/MeshIO.hh>
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

using Vec3d = xtpms::PeriodicTriMesh::Vec3d;
using LevelSetFunc = std::function<double(double, double, double)>;

static std::filesystem::path outRoot() {
	return std::filesystem::path(
		R"(C:\Users\zhangdi\AppData\Local\Cursor\AgentStores\cursor_agent_stores)"
		R"(\bc-057c7ea2-4345-4112-bc07-21f76a00781e\files\media\symmetric-seeds\diag)");
}

static int eulerChi(const xtpms::PeriodicTriMesh& m) {
	return int(m.n_vertices()) - int(m.n_edges()) + int(m.n_faces());
}
static int countBnd(const xtpms::PeriodicTriMesh& m) {
	int n = 0;
	for (auto e : m.edges())
		if (m.is_boundary(e))
			++n;
	return n;
}
static double meanEdge(const xtpms::PeriodicTriMesh& m) {
	double s = 0;
	int n = 0;
	for (auto e : m.edges()) {
		auto he = m.halfedge_handle(e, 0);
		s += (m.point(m.to_vertex_handle(he)) - m.point(m.from_vertex_handle(he))).norm();
		++n;
	}
	return n ? s / n : 0;
}
static double minPeriodEdge(const xtpms::PeriodicTriMesh& m) {
	double mn = 1e300;
	for (auto e : m.edges()) {
		auto he = m.halfedge_handle(e, 0);
		const double L = m.wrapVector(m.point(m.to_vertex_handle(he)) -
									  m.point(m.from_vertex_handle(he)))
							 .norm();
		mn = std::min(mn, double(L));
	}
	return mn;
}
static double maxPeriodEdge(const xtpms::PeriodicTriMesh& m) {
	double mx = 0;
	for (auto e : m.edges()) {
		auto he = m.halfedge_handle(e, 0);
		const double L = m.wrapVector(m.point(m.to_vertex_handle(he)) -
									  m.point(m.from_vertex_handle(he)))
							 .norm();
		mx = std::max(mx, double(L));
	}
	return mx;
}

static int countDegenerateFaces(const xtpms::PeriodicTriMesh& m, double areaEps = 1e-14) {
	int n = 0;
	for (auto f : m.faces()) {
		int idx[3], k = 0;
		for (auto fv = m.cfv_iter(f); fv.is_valid() && k < 3; ++fv)
			idx[k++] = fv->idx();
		if (k < 3) {
			++n;
			continue;
		}
		using VH = xtpms::PeriodicTriMesh::VertexHandle;
		Eigen::Vector3d e1 =
			xtpms::toEig(m.wrapVector(m.point(VH(idx[1])) - m.point(VH(idx[0]))));
		Eigen::Vector3d e2 =
			xtpms::toEig(m.wrapVector(m.point(VH(idx[2])) - m.point(VH(idx[0]))));
		if (0.5 * e1.cross(e2).norm() < areaEps)
			++n;
	}
	return n;
}

static int countDuplicateFaceKeys(const xtpms::PeriodicTriMesh& m) {
	std::vector<std::array<int, 3>> keys;
	keys.reserve(m.n_faces());
	for (auto f : m.faces()) {
		std::array<int, 3> t{};
		int k = 0;
		for (auto fv = m.cfv_iter(f); fv.is_valid() && k < 3; ++fv)
			t[static_cast<std::size_t>(k++)] = fv->idx();
		std::sort(t.begin(), t.end());
		keys.push_back(t);
	}
	std::sort(keys.begin(), keys.end());
	int dups = 0;
	for (std::size_t i = 1; i < keys.size(); ++i)
		if (keys[i] == keys[i - 1])
			++dups;
	return dups;
}

// Angle between face normal and mirror-axis (0 = normal // axis = surface ⊥ mirror).
static void mirrorIncidenceStats(const xtpms::PeriodicTriMesh& m, int orthoMode, double eps,
								 std::ostream& out) {
	const Eigen::Vector3d c = xtpms::toEig(m.halfPeriod());
	const Eigen::Vector3d period = 2.0 * c;
	int nPlaneFaces = 0;
	double sumAbsCos = 0, maxAbsCos = 0;
	int nOblique = 0; // |n·e_axis| > cos(30°) ≈ 0.866 → angle to plane < 30°? 
	// Surface meets mirror: face has edge/verts on mirror. Measure |n · mirror_normal|.
	// |n·ê|=1 → surface parallel to mirror (bad grazing); =0 → meets at right angle.
	for (auto f : m.faces()) {
		int idx[3], k = 0;
		for (auto fv = m.cfv_iter(f); fv.is_valid() && k < 3; ++fv)
			idx[k++] = fv->idx();
		Eigen::Vector3d p[3];
		xtpms::SymPlaneLock L[3];
		for (int i = 0; i < 3; ++i) {
			p[i] = xtpms::toEig(m.point(xtpms::PeriodicTriMesh::VertexHandle(idx[i])));
			L[i] = 0;
			for (int a = 0; a < 3; ++a) {
				if (std::abs(p[i][a] - c[a]) <= eps)
					L[i] |= static_cast<xtpms::SymPlaneLock>(xtpms::kSymLockCx << a);
				if (std::abs(p[i][a]) <= eps || std::abs(p[i][a] - period[a]) <= eps)
					L[i] |= static_cast<xtpms::SymPlaneLock>(xtpms::kSymLockPx << a);
			}
		}
		// Face on centre-mirror a if all three verts have Cx<<a
		for (int a = 0; a < 3; ++a) {
			const auto bit = static_cast<xtpms::SymPlaneLock>(xtpms::kSymLockCx << a);
			if (!((L[0] & bit) && (L[1] & bit) && (L[2] & bit)))
				continue;
			Eigen::Vector3d e1 = xtpms::toEig(m.wrapVector(
				m.point(xtpms::PeriodicTriMesh::VertexHandle(idx[1])) -
				m.point(xtpms::PeriodicTriMesh::VertexHandle(idx[0]))));
			Eigen::Vector3d e2 = xtpms::toEig(m.wrapVector(
				m.point(xtpms::PeriodicTriMesh::VertexHandle(idx[2])) -
				m.point(xtpms::PeriodicTriMesh::VertexHandle(idx[0]))));
			Eigen::Vector3d n = e1.cross(e2);
			const double nn = n.norm();
			if (nn < 1e-18)
				continue;
			n /= nn;
			const double ac = std::abs(n[a]);
			sumAbsCos += ac;
			maxAbsCos = std::max(maxAbsCos, ac);
			++nPlaneFaces;
			if (ac > 0.5) // angle between n and mirror-normal > 60°? |n·ê|>0.5 → meeting angle acute
				++nOblique;
		}
		(void)orthoMode;
	}
	out << "  mirrorFaceFaces=" << nPlaneFaces
		<< " mean|n·ê|=" << (nPlaneFaces ? sumAbsCos / nPlaneFaces : 0)
		<< " max|n·ê|=" << maxAbsCos << " oblique(|n·ê|>0.5)=" << nOblique << "\n";
}

static void lockClassHist(const std::vector<xtpms::SymPlaneLock>& locks, std::ostream& out) {
	int hist[4] = {};
	for (auto L : locks) {
		const int c = static_cast<int>(xtpms::classifySymVert(L));
		hist[c]++;
	}
	out << "  locks Interior/Plane/Curve/Corner = " << hist[0] << "/" << hist[1] << "/"
		<< hist[2] << "/" << hist[3] << " (n=" << locks.size() << ")\n";
}

static xtpms::DefaultTriMesh makeTPMSMC(const Vec3d& hp, const LevelSetFunc& func, int res) {
	using namespace xtpms;
	const double Lx = 2 * double(hp[0]), Ly = 2 * double(hp[1]), Lz = 2 * double(hp[2]);
	const int Np = res + 1;
	const double dx = Lx / res, dy = Ly / res, dz = Lz / res;
	std::vector<LevelSetNode> nodes(std::size_t(Np * Np * Np));
	for (int k = 0; k <= res; ++k)
		for (int j = 0; j <= res; ++j)
			for (int i = 0; i <= res; ++i) {
				const double x = i * dx, y = j * dy, z = k * dz;
				nodes[std::size_t(i + Np * (j + Np * k))] = {x, y, z, func(x, y, z)};
			}
	SparseVoxelCornerMap voxels;
	for (int k = 0; k < res; ++k)
		for (int j = 0; j < res; ++j)
			for (int i = 0; i < res; ++i) {
				VoxelCornerNodeIndices c{};
				c[0] = std::size_t(i + Np * (j + Np * k));
				c[1] = std::size_t((i + 1) + Np * (j + Np * k));
				c[2] = std::size_t((i + 1) + Np * ((j + 1) + Np * k));
				c[3] = std::size_t(i + Np * ((j + 1) + Np * k));
				c[4] = std::size_t(i + Np * (j + Np * (k + 1)));
				c[5] = std::size_t((i + 1) + Np * (j + Np * (k + 1)));
				c[6] = std::size_t((i + 1) + Np * ((j + 1) + Np * (k + 1)));
				c[7] = std::size_t(i + Np * ((j + 1) + Np * (k + 1)));
				voxels[{std::int32_t(i), std::int32_t(j), std::int32_t(k)}] = c;
			}
	DefaultTriMesh mesh;
	ExtractMarchingCubesOptions mcOpts;
	mcOpts.weldSharedEdges = true;
	marchingCubesExtractToTriMesh(voxels, nodes, 0.0, mesh, mcOpts);
	return mesh;
}

static xtpms::PeriodicTriMesh makeClosed(const Vec3d& hp, const xtpms::DefaultTriMesh& src) {
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(hp);
	for (auto v = src.vertices_begin(); v != src.vertices_end(); ++v)
		mesh.add_vertex(src.point(*v));
	for (auto f = src.faces_begin(); f != src.faces_end(); ++f) {
		auto fv = src.cfv_iter(*f);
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
	return mesh;
}

struct Seed {
	const char* id;
	LevelSetFunc f;
};

static std::vector<Seed> makeSeeds(double L) {
	const double cx = 0.5 * L, cy = 0.5 * L, cz = 0.5 * L;
	auto d2edge = [L](double x, double y, double z) {
		auto w = [L](double t) {
			t = std::fmod(t, L);
			if (t < 0)
				t += L;
			return t;
		};
		x = w(x);
		y = w(y);
		z = w(z);
		const double dx0 = std::min(x, L - x), dy0 = std::min(y, L - y), dz0 = std::min(z, L - z);
		return std::min({dy0 * dy0 + dz0 * dz0, dx0 * dx0 + dz0 * dz0, dx0 * dx0 + dy0 * dy0});
	};
	auto d2per = [L](double x, double y, double z, double px, double py, double pz) {
		auto wrap = [L](double d) {
			d = std::fmod(d + 0.5 * L, L);
			if (d < 0)
				d += L;
			return d - 0.5 * L;
		};
		const double dx = wrap(x - px), dy = wrap(y - py), dz = wrap(z - pz);
		return dx * dx + dy * dy + dz * dz;
	};
	return {
		{"edge_frame",
		 [=](double x, double y, double z) { return d2edge(x, y, z) - 0.12 * 0.12; }},
		{"sphere_bcc",
		 [=](double x, double y, double z) {
			 return std::min(d2per(x, y, z, 0, 0, 0), d2per(x, y, z, cx, cy, cz)) - 0.48 * 0.48;
		 }},
		{"schwarz_d",
		 [=](double x, double y, double z) {
			 const double px = 2 * M_PI * x / L, py = 2 * M_PI * y / L, pz = 2 * M_PI * z / L;
			 return std::sin(px) * std::sin(py) * std::sin(pz) +
					std::sin(px) * std::cos(py) * std::cos(pz) +
					std::cos(px) * std::sin(py) * std::cos(pz) +
					std::cos(px) * std::cos(py) * std::sin(pz);
		 }},
		{"neovius",
		 [=](double x, double y, double z) {
			 const double cxv = std::cos(2 * M_PI * x / L);
			 const double cyv = std::cos(2 * M_PI * y / L);
			 const double czv = std::cos(2 * M_PI * z / L);
			 return 3 * (cxv + cyv + czv) + 4 * cxv * cyv * czv;
		 }},
		{"cyl_thick",
		 [=](double x, double y, double z) {
			 const double dx = x - cx, dy = y - cy, dz = z - cz;
			 const double r2 = 0.34 * 0.34;
			 return std::min({dy * dy + dz * dz, dx * dx + dz * dz, dx * dx + dy * dy}) - r2;
		 }},
	};
}

static void analyzeOne(const char* id, xtpms::PeriodicTriMesh seed, xtpms::RemeshSymmetry sym,
					   double targetLen, const std::filesystem::path& dir) {
	std::filesystem::create_directories(dir);
	std::ofstream report((dir / "report.txt").string());
	report << std::setprecision(8);
	std::cout << "\n==== " << id << " sym=" << int(sym) << " target=" << targetLen
			  << " ====\n";
	report << id << " sym=" << int(sym) << " target=" << targetLen << "\n";

	xtpms::SymmetryPatch warm;
	warm.enabled = true;
	warm.mode = xtpms::orthoModeFor(sym);
	xtpms::SymRebuildStats st0;
	warm.rebuild(seed, &st0);
	report << "seed after warm: nv=" << seed.n_vertices() << " nf=" << seed.n_faces()
		   << " chi=" << eulerChi(seed) << " bnd=" << countBnd(seed)
		   << " meanE=" << meanEdge(seed) << " minE=" << minPeriodEdge(seed)
		   << " maxE=" << maxPeriodEdge(seed) << " degF=" << countDegenerateFaces(seed)
		   << " dupF=" << countDuplicateFaceKeys(seed) << "\n";
	auto locks = warm.exportRemeshLocks();
	lockClassHist(locks, report);
	lockClassHist(locks, std::cout);
	mirrorIncidenceStats(seed, int(sym) == 2 ? 1 : 0, 1e-5, report);
	mirrorIncidenceStats(seed, int(sym) == 2 ? 1 : 0, 1e-5, std::cout);
	seed.saveUnitCell((dir / "seed.obj").string(), false);
	if (st0.domainFaces > 0)
		st0.domainMesh.saveUnitCell((dir / "domain_warm.obj").string(), false);

	xtpms::RemeshOptions ro;
	ro.symmetry = sym;
	ro.targetLength = targetLen;
	ro.minLength = targetLen / 4.0;
	ro.adaptiveEps = 0.0;
	ro.outerIter = 1;
	ro.innerIter = 5;
	ro.inheritedSymLocks = locks;
	ro.failureDumpDir = dir.string();
	ro.debugOutputDir = (dir / "remesh_steps").string();
	std::filesystem::create_directories(ro.debugOutputDir);

	auto mesh = seed;
	const int nvBefore = int(mesh.n_vertices());
	const bool remeshOk = xtpms::delaunayRemesh(mesh, ro);
	report << "after remesh: ok=" << remeshOk << " nv=" << nvBefore << "->" << mesh.n_vertices()
		   << " nf=" << mesh.n_faces() << " chi=" << eulerChi(mesh) << " bnd=" << countBnd(mesh)
		   << " meanE=" << meanEdge(mesh) << " minE=" << minPeriodEdge(mesh)
		   << " maxE=" << maxPeriodEdge(mesh) << " degF=" << countDegenerateFaces(mesh)
		   << " dupF=" << countDuplicateFaceKeys(mesh) << " mirrorCross="
		   << xtpms::countOrthoMirrorCrossEdges(mesh, int(sym) == 2 ? 1 : 0) << "\n";
	std::cout << "after remesh nv " << nvBefore << "->" << mesh.n_vertices()
			  << " chi=" << eulerChi(mesh) << " bnd=" << countBnd(mesh) << "\n";
	mesh.saveUnitCell((dir / "after_remesh.obj").string(), false);

	xtpms::SymmetryPatch symP;
	symP.enabled = true;
	symP.mode = xtpms::orthoModeFor(sym);
	xtpms::SymRebuildStats st1;
	const int chi0 = eulerChi(mesh);
	const int bnd0 = countBnd(mesh);
	symP.rebuild(mesh, &st1);
	report << "after rebuild: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
		   << " chi=" << eulerChi(mesh) << " (was " << chi0 << ") bnd=" << countBnd(mesh)
		   << " (was " << bnd0 << ") rejected=" << st1.rejected
		   << " domainFaces=" << st1.domainFaces << " degF=" << countDegenerateFaces(mesh)
		   << " dupF=" << countDuplicateFaceKeys(mesh) << "\n";
	std::cout << "after rebuild chi " << chi0 << "->" << eulerChi(mesh) << " bnd "
			  << bnd0 << "->" << countBnd(mesh) << "\n";
	mesh.saveUnitCell((dir / "after_rebuild.obj").string(), false);
	if (st1.domainFaces > 0)
		st1.domainMesh.saveUnitCell((dir / "domain_postremesh.obj").string(), false);

	// ADC probe
	if (countBnd(mesh) == 0 && mesh.n_faces() > 0) {
		auto geom = xtpms::computeVertexGeometry(mesh);
		Eigen::MatrixX3d u;
		auto kA = xtpms::solveAsymptoticConductivity(mesh, geom, u);
		report << "ADC: kA.isZero=" << kA.isZero(0.0) << " trace/3=" << (kA.trace() / 3.0)
			   << " hasNaN=" << kA.hasNaN() << "\n";
		std::cout << "ADC zero=" << kA.isZero(0.0) << " apac=" << (kA.trace() / 3.0) << "\n";
	} else {
		report << "ADC: skipped (open/empty)\n";
	}
}

int main() {
	const Vec3d hp(0.5, 0.5, 0.5);
	const double L = 1.0;
	auto seeds = makeSeeds(L);
	const int resolutions[] = {24, 40};
	std::filesystem::create_directories(outRoot());

	for (int res : resolutions) {
		for (const auto& s : seeds) {
			auto raw = makeClosed(hp, makeTPMSMC(hp, s.f, res));
			if (raw.n_faces() == 0 || countBnd(raw) > 0) {
				std::cout << "SKIP " << s.id << " res=" << res << " open/empty\n";
				continue;
			}
			const double avg = meanEdge(raw);
			const double defTarget = 0.1; // defaultRemeshOptions for unit cell

			// (b) edge_frame: compare avgEdge target vs default 0.1
			if (std::string(s.id) == "edge_frame") {
				analyzeOne(s.id, raw, xtpms::RemeshSymmetry::Ortho, avg,
						   outRoot() / (std::string(s.id) + "_r" + std::to_string(res) +
										"_avg_1_8"));
				analyzeOne(s.id, raw, xtpms::RemeshSymmetry::Ortho, defTarget,
						   outRoot() / (std::string(s.id) + "_r" + std::to_string(res) +
										"_def_1_8"));
				analyzeOne(s.id, raw, xtpms::RemeshSymmetry::Cubic, avg,
						   outRoot() / (std::string(s.id) + "_r" + std::to_string(res) +
										"_avg_Oh"));
			}

			// Failing cases under avgEdge (as in sweep)
			analyzeOne(s.id, raw, xtpms::RemeshSymmetry::Ortho, avg,
					   outRoot() / (std::string(s.id) + "_r" + std::to_string(res) + "_1_8"));
			analyzeOne(s.id, raw, xtpms::RemeshSymmetry::Cubic, avg,
					   outRoot() / (std::string(s.id) + "_r" + std::to_string(res) + "_Oh"));
		}
	}
	std::cout << "diag done → " << outRoot() << "\n";
	return 0;
}
