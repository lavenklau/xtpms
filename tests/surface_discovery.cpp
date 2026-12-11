// Surface discovery: random Oh/mmm-invariant seeds → AAC@200, classify vs known TPMS.
// Standalone (not gtest). Fixed RNG seeds for reproducibility. No commit expected.
#include "AsymptoticConductivity.h"
#include "MarchingCubes.h"
#include "PeriodicMesh.h"
#include "PeriodicRemesh.h"
#include "SymmetryPatch.h"
#include "VertexGeometry.h"

#include <OpenMesh/Core/IO/MeshIO.hh>
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

using Vec3d = xtpms::PeriodicTriMesh::Vec3d;
using LevelSetFunc = std::function<double(double, double, double)>;

std::filesystem::path mediaRoot() {
	if (const char* env = std::getenv("XTPMS_DISCOVERY_ROOT")) {
		std::filesystem::path p(env);
		// Allow pointing either at .../media or .../media/surface-discovery.
		if (p.filename() == "surface-discovery")
			return p.parent_path();
		return p;
	}
	return std::filesystem::path(
		R"(C:\Users\zhangdi\AppData\Local\Cursor\AgentStores\cursor_agent_stores)"
		R"(\bc-057c7ea2-4345-4112-bc07-21f76a00781e\files\media)");
}
std::filesystem::path outRoot() {
	if (const char* env = std::getenv("XTPMS_DISCOVERY_OUT"))
		return std::filesystem::path(env);
	return mediaRoot() / "surface-discovery";
}

// CLI surgery controls for all tailorADC paths (discovery / rerun / bench / …).
// Default off — matches prior hard-coded enableSurgery=false.
struct DiscoverySurgeryCli {
	bool enable = false;
	int startIter = 0;	 // --surgery-start → TailorADCOptions::surgeryStartIter
	int interval = 4;	 // --surgery-interval → TailorADCOptions::surgeryInterval
} g_discoverySurgery;

void applyDiscoverySurgery(xtpms::TailorADCOptions& opts) {
	opts.enableSurgery = g_discoverySurgery.enable;
	opts.surgeryStartIter = g_discoverySurgery.startIter;
	opts.surgeryInterval = g_discoverySurgery.interval;
	// Curvature threshold for excision: higher = gentler, only genuine spikes.
	if (const char* t = std::getenv("XTPMS_SURGERY_TOL")) {
		const double v = std::atof(t);
		if (v > 0.0)
			opts.surgeryOpts.singularityTol = v;
	}
}

// Unit-cell OBJ export with periodic seams cut (splitUnitCell), never welded across 0/L.
bool saveSplitUnitCell(const xtpms::PeriodicTriMesh& mesh, const std::filesystem::path& path) {
	return mesh.saveUnitCell(path.string(), /*split=*/true, /*splitEdges=*/true);
}

int countBnd(const xtpms::PeriodicTriMesh& m) {
	int n = 0;
	for (auto e : m.edges())
		if (m.is_boundary(e))
			++n;
	return n;
}
int eulerChi(const xtpms::PeriodicTriMesh& m) {
	return int(m.n_vertices()) - int(m.n_edges()) + int(m.n_faces());
}
int genusFromChi(int chi) { return 1 - chi / 2; }

double faceAreaSum(const xtpms::PeriodicTriMesh& m) {
	double A = 0;
	for (auto f : m.faces()) {
		int idx[3], k = 0;
		for (auto fv = m.cfv_iter(f); fv.is_valid() && k < 3; ++fv)
			idx[k++] = fv->idx();
		if (k < 3)
			continue;
		using VH = xtpms::PeriodicTriMesh::VertexHandle;
		Eigen::Vector3d e1 =
			xtpms::toEig(m.wrapVector(m.point(VH(idx[1])) - m.point(VH(idx[0]))));
		Eigen::Vector3d e2 =
			xtpms::toEig(m.wrapVector(m.point(VH(idx[2])) - m.point(VH(idx[0]))));
		A += 0.5 * e1.cross(e2).norm();
	}
	return A;
}

double meshApac(xtpms::PeriodicTriMesh& mesh) {
	if (mesh.n_faces() == 0 || countBnd(mesh) > 0)
		return std::numeric_limits<double>::quiet_NaN();
	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d u;
	return xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
}

xtpms::DefaultTriMesh makeTPMSMC(const Vec3d& hp, const LevelSetFunc& func, int res) {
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

xtpms::PeriodicTriMesh makeClosed(const Vec3d& hp, const xtpms::DefaultTriMesh& src) {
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

bool orbitExpand(xtpms::PeriodicTriMesh& mesh, xtpms::OrthoSymmetryMode mode,
				 xtpms::SymRebuildStats* st = nullptr) {
	xtpms::SymmetryPatch sym;
	sym.enabled = true;
	sym.mode = mode;
	sym.rebuild(mesh, st);
	return countBnd(mesh) == 0 && mesh.n_faces() > 0;
}

// ── curvature / shape descriptor ───────────────────────────
constexpr int kHistBins = 16;

struct ShapeDesc {
	int chi = 0;
	int genus = 0;
	double area = 0;
	double meanAbsH = 0;
	double rmsH = 0;
	double maxAbsH = 0;
	std::array<double, kHistBins> hist{};
};

ShapeDesc makeDesc(const xtpms::PeriodicTriMesh& mesh) {
	ShapeDesc d;
	d.chi = eulerChi(mesh);
	d.genus = genusFromChi(d.chi);
	d.area = faceAreaSum(mesh);
	auto geom = xtpms::computeVertexGeometry(mesh);
	const int nv = int(mesh.n_vertices());
	std::vector<double> Hs;
	Hs.reserve(nv);
	double sumA = 0, sumAbs = 0, sumSq = 0;
	for (int i = 0; i < nv; ++i) {
		// Clip wild discrete-H spikes from skinny triangles.
		const double H = std::clamp(geom.vrings[std::size_t(i)].H, -20.0, 20.0);
		const double A = geom.vertexAreas[i];
		if (!(A > 0) || !std::isfinite(H))
			continue;
		Hs.push_back(H);
		sumA += A;
		sumAbs += A * std::abs(H);
		sumSq += A * H * H;
		d.maxAbsH = std::max(d.maxAbsH, std::abs(H));
	}
	d.meanAbsH = sumA > 0 ? sumAbs / sumA : 0;
	d.rmsH = sumA > 0 ? std::sqrt(sumSq / sumA) : 0;
	// Dimensionless H*L with L=1; clip to [-8,8] for histogram.
	d.hist.fill(0);
	double wsum = 0;
	int hi = 0;
	for (int i = 0; i < nv; ++i) {
		const double H = std::clamp(geom.vrings[std::size_t(i)].H, -20.0, 20.0);
		const double A = geom.vertexAreas[i];
		if (!(A > 0) || !std::isfinite(H))
			continue;
		const double t = std::clamp(H, -8.0, 8.0);
		int bin = int(std::floor((t + 8.0) / 16.0 * kHistBins));
		bin = std::clamp(bin, 0, kHistBins - 1);
		d.hist[std::size_t(bin)] += A;
		wsum += A;
		++hi;
	}
	(void)hi;
	if (wsum > 0)
		for (auto& h : d.hist)
			h /= wsum;
	return d;
}

double histL1(const ShapeDesc& a, const ShapeDesc& b) {
	double s = 0;
	for (int i = 0; i < kHistBins; ++i)
		s += std::abs(a.hist[std::size_t(i)] - b.hist[std::size_t(i)]);
	return s;
}

// Scale-invariant-ish distance: genus mismatch penalty + area ratio + H hist + mean|H|.
double shapeDistance(const ShapeDesc& a, const ShapeDesc& b) {
	const double genusPen = 0.35 * std::abs(a.genus - b.genus);
	const double ar =
		(a.area > 1e-12 && b.area > 1e-12)
			? std::abs(std::log(a.area / b.area))
			: 1.0;
	const double hMean =
		std::abs(a.meanAbsH - b.meanAbsH) / std::max({a.meanAbsH, b.meanAbsH, 1e-3});
	const double hRms =
		std::abs(a.rmsH - b.rmsH) / std::max({a.rmsH, b.rmsH, 1e-3});
	return genusPen + 0.25 * ar + 0.9 * histL1(a, b) + 0.35 * hMean + 0.25 * hRms;
}

// ── RNG helpers ────────────────────────────────────────────
struct Rng {
	std::mt19937 gen;
	explicit Rng(std::uint32_t seed) : gen(seed) {}
	double uniform(double a, double b) {
		std::uniform_real_distribution<double> d(a, b);
		return d(gen);
	}
	int uniformInt(int a, int bInclusive) {
		std::uniform_int_distribution<int> d(a, bInclusive);
		return d(gen);
	}
	bool bernoulli(double p) {
		std::bernoulli_distribution d(p);
		return d(gen);
	}
};

// ── (a) Fourier invariant level sets ───────────────────────
// Cosines are even under x → L−x, so they respect centre mirrors.
// Oh: fully S3-symmetrized coefficients. mmm (1/8): independent axis coeffs.

LevelSetFunc makeFourierOh(Rng& rng, double L, double* isoOut) {
	// Bias toward a connected P-like carrier + handle-adding harmonics (reject multi-comp
	// later). Keep |iso| modest so the level set stays bicontinuous.
	const double a1 = rng.uniform(0.6, 1.4) * (rng.bernoulli(0.5) ? 1.0 : -1.0);
	const double a2 = rng.uniform(-0.55, 0.55);
	const double a3 = rng.uniform(-0.45, 0.45);
	const double a4 = rng.uniform(-0.5, 0.5); // 2-period P
	const double a5 = rng.uniform(-0.35, 0.35); // 3-period P
	const double a6 = rng.uniform(-0.4, 0.4); // cos2x cos2y +cyc
	const double a7 = rng.uniform(-0.35, 0.35); // cos x cos2y +cyc (Oh-symmetrized)
	const double iso = rng.uniform(-0.18, 0.18);
	*isoOut = iso;
	return [=](double x, double y, double z) {
		const double X = 2 * M_PI * x / L, Y = 2 * M_PI * y / L, Z = 2 * M_PI * z / L;
		const double cX = std::cos(X), cY = std::cos(Y), cZ = std::cos(Z);
		const double c2X = std::cos(2 * X), c2Y = std::cos(2 * Y), c2Z = std::cos(2 * Z);
		const double c3X = std::cos(3 * X), c3Y = std::cos(3 * Y), c3Z = std::cos(3 * Z);
		double f = 0;
		f += a1 * (cX + cY + cZ);
		f += a2 * (cX * cY + cY * cZ + cZ * cX);
		f += a3 * (cX * cY * cZ);
		f += a4 * (c2X + c2Y + c2Z);
		f += a5 * (c3X + c3Y + c3Z);
		f += a6 * (c2X * c2Y + c2Y * c2Z + c2Z * c2X);
		f += a7 * (cX * c2Y + cX * c2Z + cY * c2X + cY * c2Z + cZ * c2X + cZ * c2Y);
		return f - iso;
	};
}

LevelSetFunc makeFourierMmm(Rng& rng, double L, double* isoOut) {
	// Independent coeffs per axis / pair — still mirror-even via cosines.
	// Keep a dominant P-like term on each axis so the cell stays one component.
	double ax[3], a2[3], a3[3], apair[3], a2pair[3];
	for (int i = 0; i < 3; ++i) {
		ax[i] = rng.uniform(0.5, 1.3) * (rng.bernoulli(0.5) ? 1.0 : -1.0);
		a2[i] = rng.uniform(-0.45, 0.45);
		a3[i] = rng.uniform(-0.35, 0.35);
		apair[i] = rng.uniform(-0.5, 0.5);
		a2pair[i] = rng.uniform(-0.35, 0.35);
	}
	const double axyz = rng.uniform(-0.45, 0.45);
	const double iso = rng.uniform(-0.2, 0.2);
	*isoOut = iso;
	return [=](double x, double y, double z) {
		const double X = 2 * M_PI * x / L, Y = 2 * M_PI * y / L, Z = 2 * M_PI * z / L;
		const double c[3] = {std::cos(X), std::cos(Y), std::cos(Z)};
		const double c2[3] = {std::cos(2 * X), std::cos(2 * Y), std::cos(2 * Z)};
		const double c3[3] = {std::cos(3 * X), std::cos(3 * Y), std::cos(3 * Z)};
		double f = ax[0] * c[0] + ax[1] * c[1] + ax[2] * c[2];
		f += a2[0] * c2[0] + a2[1] * c2[1] + a2[2] * c2[2];
		f += a3[0] * c3[0] + a3[1] * c3[1] + a3[2] * c3[2];
		f += apair[0] * c[0] * c[1] + apair[1] * c[1] * c[2] + apair[2] * c[2] * c[0];
		f += a2pair[0] * c2[0] * c2[1] + a2pair[1] * c2[1] * c2[2] +
			 a2pair[2] * c2[2] * c2[0];
		f += axyz * c[0] * c[1] * c[2];
		return f - iso;
	};
}

// ── (b) Skeleton / tube networks in the fundamental domain ─
// Eighth FD: q_i >= 0 ⇒ p ∈ [L/2, L]^3 (centre = L/2).
// Tubes are defined on the full cell via orbit of segments under the mirror group,
// implemented as min distance to all mirrored segment images.

struct Seg {
	Eigen::Vector3d a, b;
	double r;
};

// Apply Oh/mmm group element on centred coords: (g·q)_i = s_i q[π(i)], matching SymmetryPatch.
Eigen::Vector3d applySignedPerm(Eigen::Vector3d p, const std::array<int, 3>& perm,
								const std::array<int, 3>& sign, double c) {
	Eigen::Vector3d q = p - Eigen::Vector3d(c, c, c);
	Eigen::Vector3d out;
	for (int i = 0; i < 3; ++i)
		out[i] = double(sign[std::size_t(i)]) * q[perm[std::size_t(i)]];
	return out + Eigen::Vector3d(c, c, c);
}

double distPointSeg(const Eigen::Vector3d& p, const Eigen::Vector3d& a,
					const Eigen::Vector3d& b, double L) {
	auto wrap = [L](Eigen::Vector3d v) {
		for (int i = 0; i < 3; ++i) {
			v[i] = std::fmod(v[i] + 0.5 * L, L);
			if (v[i] < 0)
				v[i] += L;
			v[i] -= 0.5 * L;
		}
		return v;
	};
	Eigen::Vector3d ab = wrap(b - a);
	Eigen::Vector3d ap = wrap(p - a);
	const double ab2 = ab.squaredNorm();
	double t = ab2 > 1e-18 ? ap.dot(ab) / ab2 : 0.0;
	t = std::clamp(t, 0.0, 1.0);
	return (ap - t * ab).norm();
}

LevelSetFunc makeSkeleton(Rng& rng, double L, bool cubicOh, int* nNodesOut, int* nSegsOut) {
	// Root cause of prior Oh48 skeleton starvation: the level set only orbited under the
	// 8 centre mirrors (mmm). makeFourierOh is Oh-invariant by construction; skeleton was
	// not, so Cubic48 orbitExpand/rebuild could not recover diagonal symmetry and every
	// Oh48 skeleton candidate failed validation. Fix: place the graph in the matching FD
	// and orbit segments under the same signed-permutation group SymmetryPatch uses
	// (8 for Eighth, 48 for Oh). Keep the Oh FD sparse so MC stays remeshable.
	const double c = 0.5 * L;
	const double lo = c, hi = L;
	const double mid = 0.5 * (lo + hi);

	auto clampOhFd = [c](Eigen::Vector3d p) {
		// Sort centred coords so 0 <= qx <= qy <= qz, then return to absolute coords.
		std::array<double, 3> q{{p.x() - c, p.y() - c, p.z() - c}};
		std::sort(q.begin(), q.end());
		return Eigen::Vector3d(c + q[0], c + q[1], c + q[2]);
	};

	std::vector<Eigen::Vector3d> nodes;
	if (cubicOh) {
		// Oh FD = octant ∩ {qx <= qy <= qz}. Keep this *minimal*: each FD tube is
		// copied 48× by the group orbit, so a fat random graph makes MC/remesh explode
		// (seen ~1e5 faces / login OOM). A short path centre → body → period face is
		// enough for a single periodic Oh network after orbit.
		nodes.emplace_back(lo, lo, lo);		// cell centre
		nodes.emplace_back(mid, mid, mid);	// body diagonal
		nodes.emplace_back(mid, mid, hi);	// +z period face (qx=qy<=qz)
		// Optional single interior node only — each FD tube is ×48 under Oh.
		if (rng.bernoulli(0.35))
			nodes.push_back(clampOhFd(Eigen::Vector3d(
				rng.uniform(lo + 0.10 * L, hi - 0.08 * L),
				rng.uniform(lo + 0.10 * L, hi - 0.08 * L),
				rng.uniform(lo + 0.10 * L, hi - 0.08 * L))));
	} else {
		// Eighth FD: q_i >= 0 ⇒ p ∈ [L/2, L]^3.
		nodes.emplace_back(lo, lo, lo);
		nodes.emplace_back(mid, lo, lo);
		nodes.emplace_back(lo, mid, lo);
		nodes.emplace_back(lo, lo, mid);
		nodes.emplace_back(mid, mid, lo);
		nodes.emplace_back(mid, lo, mid);
		nodes.emplace_back(lo, mid, mid);
		nodes.emplace_back(hi, mid, mid);
		nodes.emplace_back(mid, hi, mid);
		nodes.emplace_back(mid, mid, hi);
		nodes.emplace_back(hi, lo, lo);
		nodes.emplace_back(lo, hi, lo);
		nodes.emplace_back(lo, lo, hi);
		const int nInt = rng.uniformInt(2, 7);
		for (int i = 0; i < nInt; ++i) {
			nodes.emplace_back(rng.uniform(lo + 0.05 * L, hi - 0.02 * L),
							   rng.uniform(lo + 0.05 * L, hi - 0.02 * L),
							   rng.uniform(lo + 0.05 * L, hi - 0.02 * L));
		}
	}
	*nNodesOut = int(nodes.size());

	// Spanning tree + a few extras. Oh: also pin centre→period node so the 48-orbit
	// glues into one periodic network.
	std::vector<Seg> segs;
	std::vector<int> order(nodes.size());
	std::iota(order.begin(), order.end(), 0);
	std::shuffle(order.begin(), order.end(), rng.gen);
	// Oh: thick tubes so the 48-orbit merges into a remeshable network (not hair).
	const double rLo = cubicOh ? 0.12 * L : 0.07 * L;
	const double rHi = cubicOh ? 0.20 * L : 0.12 * L;
	for (std::size_t i = 1; i < order.size(); ++i) {
		const int u = order[i - 1], v = order[i];
		segs.push_back({nodes[std::size_t(u)], nodes[std::size_t(v)], rng.uniform(rLo, rHi)});
	}
	if (cubicOh) {
		// Always pin centre → period-face node (index 2). Orbit supplies ±x/±y/±z faces.
		segs.push_back({nodes[0], nodes[2], rng.uniform(0.11 * L, 0.15 * L)});
		segs.push_back({nodes[1], nodes[2], rng.uniform(0.10 * L, 0.14 * L)});
	} else {
		for (int pf : {7, 8, 9}) {
			segs.push_back({nodes[0], nodes[std::size_t(pf)], rng.uniform(0.07 * L, 0.11 * L)});
			segs.push_back({nodes[std::size_t(pf)], nodes[std::size_t(4 + (pf - 7))],
							rng.uniform(0.06 * L, 0.10 * L)});
		}
	}
	const int extra = cubicOh ? rng.uniformInt(0, 1) : rng.uniformInt(2, 6);
	for (int e = 0; e < extra; ++e) {
		const int u = rng.uniformInt(0, int(nodes.size()) - 1);
		const int v = rng.uniformInt(0, int(nodes.size()) - 1);
		if (u == v)
			continue;
		segs.push_back({nodes[std::size_t(u)], nodes[std::size_t(v)],
						rng.uniform(cubicOh ? 0.10 * L : 0.06 * L, cubicOh ? 0.15 * L : 0.11 * L)});
	}
	*nSegsOut = int(segs.size());

	static const std::array<int, 3> kPerms[6] = {{{0, 1, 2}}, {{0, 2, 1}}, {{1, 0, 2}},
												 {{1, 2, 0}}, {{2, 0, 1}}, {{2, 1, 0}}};
	const int nPerm = cubicOh ? 6 : 1;
	return [=](double x, double y, double z) {
		Eigen::Vector3d p(x, y, z);
		double dmin = 1e100;
		for (const auto& s : segs) {
			for (int pi = 0; pi < nPerm; ++pi) {
				for (int sbits = 0; sbits < 8; ++sbits) {
					const std::array<int, 3> sign{{(sbits & 1) ? 1 : -1, (sbits & 2) ? 1 : -1,
												   (sbits & 4) ? 1 : -1}};
					const Eigen::Vector3d a = applySignedPerm(s.a, kPerms[pi], sign, c);
					const Eigen::Vector3d b = applySignedPerm(s.b, kPerms[pi], sign, c);
					dmin = std::min(dmin, distPointSeg(p, a, b, L) - s.r);
				}
			}
		}
		return dmin; // negative inside tubes
	};
}

// ── known TPMS library ─────────────────────────────────────
struct KnownTPMS {
	const char* id;
	bool ohOk;
	bool eighthOk;
	LevelSetFunc f;
};

std::vector<KnownTPMS> knownLibrary(double L) {
	std::vector<KnownTPMS> out;
	auto push = [&](const char* id, bool oh, bool e8, LevelSetFunc f) {
		out.push_back({id, oh, e8, std::move(f)});
	};
	push("P", true, true, [=](double x, double y, double z) {
		return std::cos(2 * M_PI * x / L) + std::cos(2 * M_PI * y / L) +
			   std::cos(2 * M_PI * z / L);
	});
	push("P2", true, true, [=](double x, double y, double z) {
		return std::cos(4 * M_PI * x / L) + std::cos(4 * M_PI * y / L) +
			   std::cos(4 * M_PI * z / L);
	});
	push("P3", true, true, [=](double x, double y, double z) {
		return std::cos(6 * M_PI * x / L) + std::cos(6 * M_PI * y / L) +
			   std::cos(6 * M_PI * z / L);
	});
	push("Neovius", true, true, [=](double x, double y, double z) {
		const double cx = std::cos(2 * M_PI * x / L), cy = std::cos(2 * M_PI * y / L),
					 cz = std::cos(2 * M_PI * z / L);
		return 3 * (cx + cy + cz) + 4 * cx * cy * cz;
	});
	push("I-WP", true, true, [=](double x, double y, double z) {
		const double cx = std::cos(2 * M_PI * x / L), cy = std::cos(2 * M_PI * y / L),
					 cz = std::cos(2 * M_PI * z / L);
		const double c2x = std::cos(4 * M_PI * x / L), c2y = std::cos(4 * M_PI * y / L),
					 c2z = std::cos(4 * M_PI * z / L);
		return 2 * (cx * cy + cy * cz + cz * cx) - (c2x + c2y + c2z);
	});
	push("F-RD", true, true, [=](double x, double y, double z) {
		const double cx = std::cos(2 * M_PI * x / L), cy = std::cos(2 * M_PI * y / L),
					 cz = std::cos(2 * M_PI * z / L);
		const double c2x = std::cos(4 * M_PI * x / L), c2y = std::cos(4 * M_PI * y / L),
					 c2z = std::cos(4 * M_PI * z / L);
		return 4 * cx * cy * cz - (c2x * c2y + c2y * c2z + c2z * c2x);
	});
	// O,C-TO / OCTO Fourier approx (Frassek OCTO1; iso baked into +0.25).
	// Classic (cx+cy+cz)+(cx cy+…) at 0 is topologically P-like but far from minimal (AAC~0.38).
	push("OC-TO", true, true, [=](double x, double y, double z) {
		const double cx = std::cos(2 * M_PI * x / L), cy = std::cos(2 * M_PI * y / L),
					 cz = std::cos(2 * M_PI * z / L);
		return 0.6 * (cx * cy + cy * cz + cz * cx) - 0.4 * (cx + cy + cz) + 0.25;
	});
	push("D", false, false, [=](double x, double y, double z) {
		const double px = 2 * M_PI * x / L, py = 2 * M_PI * y / L, pz = 2 * M_PI * z / L;
		return std::sin(px) * std::sin(py) * std::sin(pz) +
			   std::sin(px) * std::cos(py) * std::cos(pz) +
			   std::cos(px) * std::sin(py) * std::cos(pz) +
			   std::cos(px) * std::cos(py) * std::sin(pz);
	});
	// Standard Schoen G (same as tests/makeGyroidMC). No axis mirrors — raw MC+merge only.
	push("G", false, false, [=](double x, double y, double z) {
		const double px = 2 * M_PI * x / L, py = 2 * M_PI * y / L, pz = 2 * M_PI * z / L;
		return std::sin(px) * std::cos(py) + std::sin(py) * std::cos(pz) +
			   std::sin(pz) * std::cos(px);
	});
	return out;
}

struct LibEntry {
	std::string id;
	ShapeDesc desc;
	double aac = std::numeric_limits<double>::quiet_NaN();
};

// Remesh sizing = defaultRemeshOptions only (flat=meanPeriod*0.1*scale, min=10%*flat,
// adaptEps=1). Scale is the sole knob (XTPMS_REMESH_SCALE / --remesh-scale).
struct AdaptiveSizing {
	double flatLen{0.1};
	double minLen{0.01};
	double adaptiveEps{1.0};
	double scale{1.0};
};

double remeshAdaptFromEnv() {
	if (const char* e = std::getenv("XTPMS_REMESH_ADAPTIVE")) {
		if (std::atof(e) <= 0.0)
			return 0.0;
	}
	return 1.0;
}

double remeshScaleFromEnv() {
	if (const char* e = std::getenv("XTPMS_REMESH_SCALE")) {
		const double s = std::atof(e);
		if (s > 0.0)
			return s;
	}
	return 1.0;
}

AdaptiveSizing chooseAdaptiveSizing(const xtpms::PeriodicTriMesh& mesh, double scale = 1.0) {
	const auto ro = xtpms::defaultRemeshOptions(mesh, scale);
	AdaptiveSizing s;
	s.flatLen = ro.targetLength;
	s.minLen = ro.minLength;
	s.adaptiveEps = (remeshAdaptFromEnv() > 0.0) ? ro.adaptiveEps : 0.0;
	s.scale = ro.targetLengthScale;
	return s;
}

// Leave targetLength < 0 so tailorADC applies defaultRemeshOptions(mesh, scale).
void applyDefaultRemeshOpts(xtpms::TailorADCOptions& opts, double scale,
				   const xtpms::PeriodicTriMesh& mesh) {
	// Resolve here: passing -1 makes tailorADC re-derive its own defaults, which
	// ignored the requested uniform size.
	const auto ro = xtpms::defaultRemeshOptions(mesh, scale);
	opts.remeshOpts.targetLength = ro.targetLength;
	opts.remeshOpts.minLength = ro.minLength;
	opts.remeshOpts.adaptiveEps = remeshAdaptFromEnv() * ro.adaptiveEps;
	opts.remeshOpts.targetLengthScale = scale;
}

bool warmRemeshOrbit(xtpms::PeriodicTriMesh& mesh, xtpms::OrthoSymmetryMode ortho,
					 xtpms::RemeshSymmetry remeshSym, const AdaptiveSizing& sizing,
					 int outerIter = 2) {
	xtpms::SymmetryPatch warm0;
	warm0.enabled = true;
	warm0.mode = ortho;
	warm0.rebuild(mesh, nullptr);
	xtpms::RemeshOptions ro;
	ro.symmetry = remeshSym;
	ro.targetLength = sizing.flatLen;
	ro.minLength = sizing.minLen;
	ro.adaptiveEps = sizing.adaptiveEps;
	ro.outerIter = std::max(1, outerIter);
	ro.innerIter = 5;
	ro.inheritedSymLocks = warm0.exportRemeshLocks();
	if (!xtpms::delaunayRemesh(mesh, ro))
		return false;
	return orbitExpand(mesh, ortho, nullptr);
}

// Back-compat wrapper used by library build (uniform-ish, still adaptive).
bool warmRemeshOrbit(xtpms::PeriodicTriMesh& mesh, xtpms::OrthoSymmetryMode ortho,
					 xtpms::RemeshSymmetry remeshSym, double flatLength) {
	AdaptiveSizing s;
	s.flatLen = flatLength;
	s.minLen = 0.1 * flatLength; // match defaultRemeshOptions min ratio
	s.adaptiveEps = 1.0;
	return warmRemeshOrbit(mesh, ortho, remeshSym, s);
}

xtpms::PeriodicTriMesh makeClosedRobust(const Vec3d& hp, const LevelSetFunc& f, int mcRes) {
	auto tryMerge = [&](int res) {
		return makeClosed(hp, makeTPMSMC(hp, f, res));
	};
	auto tryPeriodize = [&](int res) {
		xtpms::DefaultTriMesh src = makeTPMSMC(hp, f, res);
		xtpms::PeriodicTriMesh mesh;
		mesh.setHalfPeriod(hp);
		if (src.n_faces() == 0)
			return mesh;
		xtpms::PeriodizeOptions popts;
		popts.mcCellsPerAxis = std::max(res, 24);
		try {
			mesh.periodizeFrom(src, popts);
		} catch (...) {
			return xtpms::PeriodicTriMesh{};
		}
		return mesh;
	};
	// Prefer plain merge (matches makeClosedGyroid). Else periodizeFrom. Else other res.
	for (int res : {mcRes, 24, 40, mcRes + 1, 16}) {
		auto m = tryMerge(res);
		if (m.n_faces() > 0 && countBnd(m) == 0)
			return m;
		m = tryPeriodize(res);
		if (m.n_faces() > 0 && countBnd(m) == 0)
			return m;
	}
	return tryMerge(mcRes);
}

std::vector<LibEntry> buildLibrary(const Vec3d& hp, double L, int mcRes) {
	std::vector<LibEntry> lib;
	for (const auto& k : knownLibrary(L)) {
		xtpms::PeriodicTriMesh mesh = makeClosedRobust(hp, k.f, mcRes);
		if (mesh.n_faces() == 0 || countBnd(mesh) > 0) {
			std::cout << "[lib] SKIP " << k.id << " open/empty bnd=" << countBnd(mesh)
					  << " nf=" << mesh.n_faces() << "\n";
			continue;
		}
		auto remeshNone = [&]() {
			xtpms::RemeshOptions ro;
			ro.symmetry = xtpms::RemeshSymmetry::None;
			ro.targetLength = 0.05;
			ro.minLength = 0.01;
			ro.adaptiveEps = 1.0;
			ro.outerIter = 2;
			ro.innerIter = 5;
			return xtpms::delaunayRemesh(mesh, ro) && countBnd(mesh) == 0;
		};
		bool ok = true;
		if (k.ohOk) {
			ok = orbitExpand(mesh, xtpms::OrthoSymmetryMode::Cubic48) &&
				 warmRemeshOrbit(mesh, xtpms::OrthoSymmetryMode::Cubic48,
								 xtpms::RemeshSymmetry::Cubic, 0.05);
			if (!ok) {
				// Level set is Oh-even but MC/orbit may still fail — keep remesh-only sample.
				mesh = makeClosedRobust(hp, k.f, mcRes);
				ok = remeshNone();
				std::cout << "[lib] " << k.id << " Oh-orbit failed; remesh-only ok=" << ok
						  << "\n";
			}
		} else if (k.eighthOk) {
			ok = orbitExpand(mesh, xtpms::OrthoSymmetryMode::Eighth) &&
				 warmRemeshOrbit(mesh, xtpms::OrthoSymmetryMode::Eighth,
								 xtpms::RemeshSymmetry::Ortho, 0.05);
		} else {
			// D/G: remesh without symmetry locks.
			ok = remeshNone();
		}
		if (!ok) {
			std::cout << "[lib] SKIP " << k.id << " orbit/remesh failed\n";
			continue;
		}
		LibEntry e;
		e.id = k.id;
		e.desc = makeDesc(mesh);
		e.aac = meshApac(mesh);
		if (e.desc.genus < 0 || e.desc.chi > 2 ||
			!(e.aac > 0.05 && e.aac < 1.0 && std::isfinite(e.aac))) {
			std::cout << "[lib] SKIP " << k.id << " bad topology/aac chi=" << e.desc.chi
					  << " g=" << e.desc.genus << " aac=" << e.aac << "\n";
			continue;
		}
		lib.push_back(std::move(e));
		std::cout << "[lib] " << k.id << " chi=" << lib.back().desc.chi
				  << " g=" << lib.back().desc.genus << " area=" << lib.back().desc.area
				  << " |H|=" << lib.back().desc.meanAbsH << " aac=" << lib.back().aac
				  << "\n";
		saveSplitUnitCell(mesh, outRoot() / "library" / (std::string(k.id) + ".obj"));
	}
	return lib;
}

struct SampleRow {
	std::string id;
	std::string sym;	 // Oh48 | 1_8
	std::string family; // fourier | skeleton
	std::uint32_t rngSeed = 0;
	int attempt = 0;
	int chi0 = 0, chi1 = 0, g0 = 0, g1 = 0;
	double aac0 = 0, aac1 = 0;
	double area0 = 0, area1 = 0;
	double meanAbsH0 = 0, meanAbsH1 = 0, rmsH1 = 0, maxAbsH1 = 0;
	int iters = 0, safety = 0, rollbacks = 0;
	bool closed = false;
	double runtime = 0;
	std::string nearest;
	double nearestDist = 0;
	bool novel = false;
	int cluster = -1;
	int ncomp0 = 0, ncomp1 = 0;
	double targetLength = 0;
	int nv0 = 0, nv1 = 0;
	double neckRadius = 0;
	std::string splitStage;
	std::uint64_t scrubDupFires = 0, scrubDegFires = 0, scrubTinyFires = 0;
	std::uint64_t scrubDupDel = 0, scrubDegDel = 0, scrubTinyDel = 0;
};

int countRollbackDumps(const std::filesystem::path& dir) {
	if (!std::filesystem::exists(dir))
		return 0;
	int n = 0;
	for (auto& e : std::filesystem::directory_iterator(dir)) {
		const auto name = e.path().filename().string();
		if (name.find("rollback_iter") != std::string::npos &&
			name.find("_prerebuild.obj") != std::string::npos)
			++n;
	}
	return n;
}

bool acceptTopology(int genus) { return genus >= 4 && genus <= 25; }

int countPeriodicComponents(xtpms::PeriodicTriMesh& mesh) {
	if (mesh.n_faces() == 0)
		return 0;
	int bnd = countBnd(mesh);
	if (bnd > 0)
		mesh.mergePeriodBoundary();
	return mesh.countFaceComponents();
}

/// Robust min local thickness proxy: 5th percentile of 1/|H| over verts with |H| large
/// enough to be neck-like, clamped to edge-length scale.
double estimateMinNeckRadius(const xtpms::PeriodicTriMesh& mesh, double L) {
	auto geom = xtpms::computeVertexGeometry(mesh);
	std::vector<double> radii;
	radii.reserve(mesh.n_vertices());
	for (std::size_t i = 0; i < mesh.n_vertices(); ++i) {
		const double H = geom.vrings[i].H;
		const double A = geom.vertexAreas[static_cast<int>(i)];
		if (!(A > 0) || !std::isfinite(H))
			continue;
		const double ah = std::abs(H);
		if (ah < 1.0) // ignore flat regions (radius > 1)
			continue;
		radii.push_back(1.0 / ah);
	}
	double minEdge = L;
	for (auto eh : mesh.edges()) {
		const double len = mesh.calc_edge_length(eh);
		if (len > 1e-12)
			minEdge = std::min(minEdge, len);
	}
	if (radii.empty())
		return std::max(0.04 * L, 0.5 * minEdge);
	std::sort(radii.begin(), radii.end());
	const double r = radii[std::size_t(0.05 * double(radii.size()))];
	return std::clamp(r, 0.5 * minEdge, 0.25 * L);
}

double chooseTargetLength(double neckRadius, double L) {
	// Legacy uniform sizing (kept for --bench-adaptive uniform arm).
	const double def = 0.025 * L;
	const double featureCap = 0.25 * neckRadius;
	const double h = std::min(def, featureCap);
	return std::clamp(h, 0.018 * L, 0.03 * L);
}

bool loadUnitCellObj(const std::filesystem::path& path, const Vec3d& hp,
					 xtpms::PeriodicTriMesh& mesh) {
	xtpms::DefaultTriMesh tmp;
	OpenMesh::IO::Options ropt;
	if (!OpenMesh::IO::read_mesh(tmp, path.string(), ropt))
		return false;
	mesh = xtpms::PeriodicTriMesh{};
	mesh.setHalfPeriod(hp);
	for (auto v = tmp.vertices_begin(); v != tmp.vertices_end(); ++v)
		mesh.add_vertex(tmp.point(*v));
	for (auto f = tmp.faces_begin(); f != tmp.faces_end(); ++f) {
		auto fv = tmp.cfv_iter(*f);
		int a = (*fv).idx();
		++fv;
		int b = (*fv).idx();
		++fv;
		int c = (*fv).idx();
		mesh.add_face(xtpms::PeriodicTriMesh::VertexHandle(a),
					  xtpms::PeriodicTriMesh::VertexHandle(b),
					  xtpms::PeriodicTriMesh::VertexHandle(c));
	}
	// Split exports have open boundary seams at 0/L — fuse for closed periodic ops.
	if (countBnd(mesh) > 0)
		mesh.mergePeriodBoundary();
	return mesh.n_faces() > 0;
}

xtpms::RemeshSymmetry symFromTag(const std::string& tag) {
	if (tag == "Oh48")
		return xtpms::RemeshSymmetry::Cubic;
	if (tag == "1_8")
		return xtpms::RemeshSymmetry::Ortho;
	return xtpms::RemeshSymmetry::None;
}

xtpms::OrthoSymmetryMode orthoFromTag(const std::string& tag) {
	if (tag == "Oh48")
		return xtpms::OrthoSymmetryMode::Cubic48;
	return xtpms::OrthoSymmetryMode::Eighth;
}

int runRerunMode(const Vec3d& hp, double L, int mcRes, const std::vector<LibEntry>& lib) {
	const auto statusPath = outRoot() / "run_status.csv";
	const auto metricsPath = outRoot() / "metrics.csv";
	if (!std::filesystem::exists(statusPath) || !std::filesystem::exists(metricsPath)) {
		std::cerr << "rerun: missing run_status.csv or metrics.csv\n";
		return 2;
	}
	// statuses that need more work (skip converged_low / converged_ok / plateau_low)
	auto needsRerun = [](const std::string& s) {
		return s == "failed_aac0" || s == "aborted" || s == "maxiter_rising" ||
			   s == "maxiter_near23" || s == "early_stop_unclear";
	};

	struct StatusRow {
		std::string id, status;
	};
	std::vector<StatusRow> todo;
	{
		std::ifstream in(statusPath.string());
		std::string line;
		std::getline(in, line); // header
		while (std::getline(in, line)) {
			if (line.empty())
				continue;
			std::stringstream ss(line);
			std::string id, status;
			std::getline(ss, id, ',');
			std::getline(ss, status, ',');
			if (needsRerun(status))
				todo.push_back({id, status});
		}
	}
	std::cout << "[rerun] queued " << todo.size() << " samples\n";

	// Load existing metrics into map
	std::unordered_map<std::string, std::string> metricLines; // id -> full csv line without \n
	std::string metricsHeader;
	{
		std::ifstream in(metricsPath.string());
		std::getline(in, metricsHeader);
		std::string line;
		while (std::getline(in, line)) {
			if (line.empty())
				continue;
			const auto comma = line.find(',');
			metricLines[line.substr(0, comma)] = line;
		}
	}

	int maxIter = 1200;
	if (std::getenv("XTPMS_DISCOVERY_QUICK") != nullptr)
		maxIter = 40;
	if (const char* env = std::getenv("XTPMS_DISCOVERY_MAXITER")) {
		const int v = std::atoi(env);
		if (v > 0)
			maxIter = v;
	}
	for (const auto& item : todo) {
		const auto runDir = outRoot() / item.id;
		const auto seedPath = runDir / "seed.obj";
		const auto finalPath = runDir / "final.obj";
		// Continue from final if present and usable; hard failures restart from seed.
		std::filesystem::path startPath = seedPath;
		if (item.status != "failed_aac0" && std::filesystem::exists(finalPath))
			startPath = finalPath;
		if (!std::filesystem::exists(startPath)) {
			std::cout << "[rerun] SKIP " << item.id << " missing " << startPath << "\n";
			continue;
		}

		const std::string tag = item.id.rfind("Oh48", 0) == 0 ? "Oh48" : "1_8";
		xtpms::PeriodicTriMesh mesh;
		if (!loadUnitCellObj(startPath, hp, mesh)) {
			std::cout << "[rerun] SKIP " << item.id << " load failed\n";
			continue;
		}
		if (countBnd(mesh) > 0) {
			std::cout << "[rerun] SKIP " << item.id << " open mesh\n";
			continue;
		}

		const auto remeshSym = symFromTag(tag);
		const auto ortho = orthoFromTag(tag);
		// Unit-cell finals are already orbit-expanded; only expand open FD patches.
		// Re-orbiting a closed cell fails (Oh48_fourier_013 previously SKIP).
		const bool alreadyClosedCell = countBnd(mesh) == 0 && mesh.n_faces() > 200;
		if (remeshSym != xtpms::RemeshSymmetry::None && !alreadyClosedCell) {
			if (!orbitExpand(mesh, ortho, nullptr)) {
				std::cout << "[rerun] SKIP " << item.id << " orbit failed\n";
				continue;
			}
		} else if (alreadyClosedCell) {
			std::cout << "[rerun] " << item.id << " start is closed unit cell; skip orbit\n";
		}

		const int chi0 = eulerChi(mesh);
		const int g0 = genusFromChi(chi0);
		ShapeDesc d0 = makeDesc(mesh);
		double aac0 = meshApac(mesh);

		// Fresh history for this continuation
		std::error_code ec;
		std::filesystem::remove(runDir / "history.csv", ec);

		xtpms::TailorADCOptions opts;
		opts.objectiveType = "apac";
		opts.enableRemesh = true;
		opts.remeshInterval = 5;
		applyDiscoverySurgery(opts);
		opts.maxIter = maxIter;
		opts.convergeTol = 1e-5;
		opts.stepTol = 1e-3;
		opts.maxStep = 0.05;
		opts.mcfWeight = 0.1;
		opts.preconditionStrength = 1.0;
		opts.nfLimit = 300000;
		opts.remeshOpts.symmetry = remeshSym;
		opts.remeshOpts.outerIter = 1;
		opts.remeshOpts.innerIter = 5;
		const double neck = estimateMinNeckRadius(mesh, L);
		const double rscale = remeshScaleFromEnv();
		const AdaptiveSizing sizing = chooseAdaptiveSizing(mesh, rscale);
		applyDefaultRemeshOpts(opts, rscale, mesh);
		opts.outputDir = runDir.string();
		opts.remeshOpts.failureDumpDir = runDir.string();
		opts.saveInterval = maxIter;
		opts.logHistory = true;
		opts.abortOnComponentSplit = true;

		if (remeshSym != xtpms::RemeshSymmetry::None) {
			xtpms::SymmetryPatch warm;
			warm.enabled = true;
			warm.mode = ortho;
			warm.rebuild(mesh, nullptr);
			opts.remeshOpts.inheritedSymLocks = warm.exportRemeshLocks();
		}

		std::cout << "[rerun] " << item.id << " status=" << item.status << " from="
				  << startPath.filename().string() << " aac0=" << aac0 << " maxIter=" << maxIter
				  << " flat=" << sizing.flatLen << " minL=" << sizing.minLen
				  << " adaptEps=" << sizing.adaptiveEps << " scale=" << rscale << " neck=" << neck
				  << " nv=" << mesh.n_vertices() << "\n";
		const auto t0 = std::chrono::steady_clock::now();
		xtpms::tailorADC(mesh, opts);
		const double sec =
			std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

		const bool closed = countBnd(mesh) == 0 && mesh.n_faces() > 0;
		ShapeDesc d1 = closed ? makeDesc(mesh) : ShapeDesc{};
		double aac1 = closed ? meshApac(mesh) : 0.0;
		saveSplitUnitCell(mesh, runDir / "final.obj");
		saveSplitUnitCell(mesh, outRoot() / (item.id + "_final.obj"));

		std::string nearest = "?";
		double nearestDist = 1e100;
		if (closed) {
			for (const auto& e : lib) {
				const double dist = shapeDistance(d1, e.desc);
				if (dist < nearestDist) {
					nearestDist = dist;
					nearest = e.id;
				}
			}
		}
		const bool novel = closed && nearestDist > 0.55;

		std::ostringstream line;
		// Keep family/rng from old line if present
		std::string family = "?", rngSeed = "0", attempt = "0", cluster = "-1";
		if (auto it = metricLines.find(item.id); it != metricLines.end()) {
			std::stringstream old(it->second);
			std::string tok;
			std::vector<std::string> cols;
			while (std::getline(old, tok, ','))
				cols.push_back(tok);
			if (cols.size() > 4) {
				family = cols[2];
				rngSeed = cols[3];
				attempt = cols[4];
			}
			if (!cols.empty())
				cluster = cols.back();
		}
		line << std::setprecision(10) << item.id << "," << tag << "," << family << "," << rngSeed
			 << "," << attempt << "," << chi0 << "," << g0 << "," << aac0 << "," << d0.area << ","
			 << d0.meanAbsH << "," << (closed ? d1.chi : 0) << "," << (closed ? d1.genus : 0) << ","
			 << aac1 << "," << d1.area << "," << d1.meanAbsH << "," << d1.rmsH << "," << d1.maxAbsH
			 << "," << opts.completedIters << "," << opts.safetyRestoreCount << ","
			 << countRollbackDumps(runDir) << "," << (closed ? 1 : 0) << "," << sec << ","
			 << nearest << "," << nearestDist << "," << (novel ? 1 : 0) << "," << cluster;
		metricLines[item.id] = line.str();
		std::cout << "[rerun-done] " << item.id << " AAC=" << aac1 << " g=" << d1.genus
				  << " |H|=" << d1.meanAbsH << " iters=" << opts.completedIters << " t=" << sec
				  << "s\n";
	}

	// Rewrite metrics.csv
	{
		std::ofstream out(metricsPath.string());
		out << metricsHeader << "\n";
		for (const auto& kv : metricLines)
			out << kv.second << "\n";
	}
	std::cout << "[rerun] wrote updated metrics.csv\n";
	(void)L;
	(void)mcRes;
	return 0;
}

int runVerifySplit(const std::filesystem::path& inPath, const Vec3d& hp) {
	xtpms::PeriodicTriMesh mesh;
	if (!loadUnitCellObj(inPath, hp, mesh)) {
		std::cerr << "[verify-split] failed to load " << inPath << "\n";
		return 1;
	}
	const int bndClosed = countBnd(mesh);
	const int nv0 = int(mesh.n_vertices());
	const int nf0 = int(mesh.n_faces());
	const auto outDir = outRoot() / "_verify_split";
	std::filesystem::create_directories(outDir);
	const auto weldedPath = outDir / "welded.obj";
	const auto splitPath = outDir / "split.obj";
	mesh.saveUnitCell(weldedPath.string(), /*split=*/false);
	saveSplitUnitCell(mesh, splitPath);

	xtpms::DefaultTriMesh splitTmp;
	OpenMesh::IO::Options ropt;
	if (!OpenMesh::IO::read_mesh(splitTmp, splitPath.string(), ropt)) {
		std::cerr << "[verify-split] failed to re-read split OBJ\n";
		return 2;
	}
	int bndSplit = 0;
	for (auto e : splitTmp.edges())
		if (splitTmp.is_boundary(e))
			++bndSplit;
	std::cout << "[verify-split] in=" << inPath << " closed_bnd=" << bndClosed
			  << " nv=" << nv0 << " nf=" << nf0 << "\n"
			  << "[verify-split] welded=" << weldedPath << "\n"
			  << "[verify-split] split=" << splitPath << " nv=" << splitTmp.n_vertices()
			  << " nf=" << splitTmp.n_faces() << " boundary_edges=" << bndSplit << "\n";
	if (bndSplit <= 0) {
		std::cerr << "[verify-split] FAIL: expected boundary edges after splitUnitCell\n";
		return 3;
	}
	std::cout << "[verify-split] OK\n";
	return 0;
}

int runBenchAdaptive(const std::filesystem::path& seedPath, const Vec3d& hp, double L,
					 int maxIter) {
	xtpms::PeriodicTriMesh base;
	if (!loadUnitCellObj(seedPath, hp, base)) {
		std::cerr << "[bench-adaptive] load failed " << seedPath << "\n";
		return 1;
	}
	const double neck = estimateMinNeckRadius(base, L);
	const double rscale = remeshScaleFromEnv();
	const AdaptiveSizing adapt = chooseAdaptiveSizing(base, rscale);
	const double hUni = chooseTargetLength(neck, L);
	const auto remeshSym = xtpms::RemeshSymmetry::Cubic;
	const auto ortho = xtpms::OrthoSymmetryMode::Cubic48;

	auto runArm = [&](const char* tag, double flat, double minL, double aeps) {
		xtpms::PeriodicTriMesh mesh = base;
		// Remesh-only sizing pass (extra outer iters) so flat max can coarsen a
		// previously fine seed before ADC timing.
		{
			xtpms::SymmetryPatch warm0;
			warm0.enabled = true;
			warm0.mode = ortho;
			warm0.rebuild(mesh, nullptr);
			xtpms::RemeshOptions ro;
			ro.symmetry = remeshSym;
			ro.targetLength = flat;
			ro.minLength = minL;
			ro.adaptiveEps = aeps;
			ro.outerIter = 6;
			ro.innerIter = 5;
			ro.inheritedSymLocks = warm0.exportRemeshLocks();
			if (!xtpms::delaunayRemesh(mesh, ro) || !orbitExpand(mesh, ortho, nullptr)) {
				std::cout << "[bench-adaptive] " << tag << " remesh FAILED\n";
				return;
			}
		}
		const int nv0 = int(mesh.n_vertices());
		double aac0 = meshApac(mesh);
		xtpms::TailorADCOptions opts;
		opts.objectiveType = "apac";
		opts.enableRemesh = true;
		opts.remeshInterval = 5;
		applyDiscoverySurgery(opts);
		opts.maxIter = maxIter;
		opts.convergeTol = 1e-5;
		opts.stepTol = 1e-3;
		opts.maxStep = 0.05;
		opts.mcfWeight = 0.1;
		opts.preconditionStrength = 1.0;
		opts.nfLimit = 300000;
		opts.remeshOpts.symmetry = remeshSym;
		opts.remeshOpts.outerIter = 1;
		opts.remeshOpts.innerIter = 5;
		opts.remeshOpts.targetLength = flat;
		opts.remeshOpts.minLength = minL;
		opts.remeshOpts.adaptiveEps = aeps;
		const auto dir = outRoot() / (std::string("_bench_") + tag);
		std::filesystem::create_directories(dir);
		opts.outputDir = dir.string();
		opts.remeshOpts.failureDumpDir = dir.string();
		opts.logHistory = true;
		opts.abortOnComponentSplit = true;
		xtpms::SymmetryPatch warm;
		warm.enabled = true;
		warm.mode = ortho;
		warm.rebuild(mesh, nullptr);
		opts.remeshOpts.inheritedSymLocks = warm.exportRemeshLocks();
		const auto t0 = std::chrono::steady_clock::now();
		xtpms::tailorADC(mesh, opts);
		const double sec =
			std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		const double aac1 = meshApac(mesh);
		const int nv1 = int(mesh.n_vertices());
		saveSplitUnitCell(mesh, dir / "final.obj");
		std::cout << "[bench-adaptive] " << tag << " flat=" << flat << " minL=" << minL
				  << " adaptEps=" << aeps << " neck=" << neck << " nv0=" << nv0
				  << " nv1=" << nv1 << " aac0=" << aac0 << " aac1=" << aac1 << " t=" << sec
				  << "s\n";
	};

	std::cout << "[bench-adaptive] seed=" << seedPath << " maxIter=" << maxIter
			  << " neck=" << neck << " flat=" << adapt.flatLen << " minL=" << adapt.minLen
			  << " (legacyUniformH=" << hUni << ")\n";
	// Fair cost compare: same flat/min, adaptive on vs off (not the old fine uniform h).
	runArm("uniform", adapt.flatLen, adapt.minLen, 0.0);
	runArm("adaptive", adapt.flatLen, adapt.minLen, adapt.adaptiveEps);
	return 0;
}

struct SeedSpec {
	int task = 0;
	std::string id;
	std::string sym;
	std::string family;
	std::uint32_t rngSeed = 0;
	int attempt = 0;
	bool cubicOh = true;
	double iso = 0;
	int nNodes = 0;
	int nSegs = 0;
	int g0 = 0;
	double neck = 0;
	double maxStep = 0.05; // 10% of tasks use 0.02 (diversity probe)
};

std::filesystem::path seedManifestPath() { return outRoot() / "seed_manifest.csv"; }

// Bucket genus into diversity bins so g=12 does not monopolize the array.
int genusBin(int g) {
	if (g <= 5)
		return 5;
	if (g <= 7)
		return 7;
	if (g <= 9)
		return 9;
	if (g <= 12)
		return 12;
	if (g <= 15)
		return 15;
	if (g <= 21)
		return 21;
	return 24;
}

int runEnumSeeds(const Vec3d& hp, double L, int mcRes, int targetPerSym, int maxAttemptsFactor) {
	struct SymJob {
		const char* tag;
		xtpms::RemeshSymmetry remeshSym;
		xtpms::OrthoSymmetryMode ortho;
		bool cubicOh;
		std::uint32_t baseSeed;
	};
	const SymJob jobs[] = {
		{"Oh48", xtpms::RemeshSymmetry::Cubic, xtpms::OrthoSymmetryMode::Cubic48, true,
		 0x0D15C048u},
		{"1_8", xtpms::RemeshSymmetry::Ortho, xtpms::OrthoSymmetryMode::Eighth, false,
		 0x18E10018u},
	};
	// Per-sym quotas (cheap diversity fold-in from XAS-6 diagnosis):
	// 20 fourier + 20 skeleton; genus bins capped so mid-g=12 cannot fill all slots.
	const int famQuota = targetPerSym / 2; // 20
	const int perBinCap = std::max(3, targetPerSym / 5); // ~8
	std::vector<SeedSpec> specs;
	specs.reserve(std::size_t(targetPerSym * 2));
	int task = 0;
	for (const auto& job : jobs) {
		int accepted = 0;
		int nFourier = 0, nSkeleton = 0;
		std::unordered_map<int, int> binCount;
		const int maxAttempts = targetPerSym * maxAttemptsFactor * 2; // quotas need more tries
		std::unordered_map<std::string, int> nextIdx;
		for (int attempt = 0; attempt < maxAttempts && accepted < targetPerSym; ++attempt) {
			// Prefer under-filled family (not pure alternate) so skeleton reaches quota.
			bool needF = nFourier < famQuota;
			bool needS = nSkeleton < famQuota;
			bool useFourier = needF && (!needS || (attempt % 2 == 0));
			if (!needF && needS)
				useFourier = false;
			if (needF && !needS)
				useFourier = true;
			const std::uint32_t seed =
				job.baseSeed + std::uint32_t(attempt) * 9973u + (useFourier ? 17u : 91u);
			Rng rng(seed);
			LevelSetFunc f;
			double iso = 0;
			int nNodes = 0, nSegs = 0;
			std::string family = useFourier ? "fourier" : "skeleton";
			if (useFourier)
				f = job.cubicOh ? makeFourierOh(rng, L, &iso) : makeFourierMmm(rng, L, &iso);
			else
				f = makeSkeleton(rng, L, job.cubicOh, &nNodes, &nSegs);

			auto raw = makeClosed(hp, makeTPMSMC(hp, f, mcRes));
			if (raw.n_faces() == 0 || countBnd(raw) > 0)
				continue;
			if (countPeriodicComponents(raw) != 1)
				continue;
			xtpms::PeriodicTriMesh mesh = raw;
			if (!orbitExpand(mesh, job.ortho, nullptr))
				continue;
			if (countPeriodicComponents(mesh) != 1)
				continue;
			int chi0 = eulerChi(mesh);
			int g0 = genusFromChi(chi0);
			if (!acceptTopology(g0))
				continue;
			const int bin = genusBin(g0);
			if (binCount[bin] >= perBinCap) {
				// Soft reject: allow overflow only if we still need this family and
				// overall acceptance is lagging late in the attempt budget.
				if (accepted < targetPerSym * 3 / 4)
					continue;
			}
			const double neck = estimateMinNeckRadius(mesh, L);
			const AdaptiveSizing sizing = chooseAdaptiveSizing(mesh, remeshScaleFromEnv());
			if (!warmRemeshOrbit(mesh, job.ortho, job.remeshSym, sizing))
				continue;
			if (countPeriodicComponents(mesh) != 1)
				continue;
			chi0 = eulerChi(mesh);
			g0 = genusFromChi(chi0);
			if (!acceptTopology(g0) || mesh.n_faces() > 80000)
				continue;
			const int bin2 = genusBin(g0);
			if (binCount[bin2] >= perBinCap && accepted < targetPerSym * 3 / 4)
				continue;
			int& idx = nextIdx[family];
			++idx;
			++accepted;
			if (useFourier)
				++nFourier;
			else
				++nSkeleton;
			++binCount[bin2];
			++task;
			std::ostringstream idss;
			idss << job.tag << "_" << family << "_" << std::setw(3) << std::setfill('0') << idx;
			SeedSpec s;
			s.task = task;
			s.id = idss.str();
			s.sym = job.tag;
			s.family = family;
			s.rngSeed = seed;
			s.attempt = attempt;
			s.cubicOh = job.cubicOh;
			s.iso = iso;
			s.nNodes = nNodes;
			s.nSegs = nSegs;
			s.g0 = g0;
			s.neck = neck;
			// ~10% smaller step probe (task ids 10,20,... within each block of 10)
			s.maxStep = (task % 10 == 0) ? 0.02 : 0.05;
			specs.push_back(s);
			std::cout << "[enum] task=" << s.task << " " << s.id << " attempt=" << attempt
					  << " g0=" << g0 << " bin=" << bin2 << " fam=" << family
					  << " maxStep=" << s.maxStep << " neck=" << neck
					  << " nv=" << mesh.n_vertices() << "\n";
		}
		std::cout << "[enum] " << job.tag << " accepted=" << accepted
				  << " fourier=" << nFourier << " skeleton=" << nSkeleton << " bins:";
		for (auto& kv : binCount)
			std::cout << " g~" << kv.first << "=" << kv.second;
		std::cout << "\n";
	}
	const auto path = seedManifestPath();
	std::ofstream out(path.string());
	out << "task,id,sym,family,rngSeed,attempt,cubicOh,iso,nNodes,nSegs,g0,neck,maxStep\n";
	for (const auto& s : specs) {
		out << s.task << "," << s.id << "," << s.sym << "," << s.family << "," << s.rngSeed
			<< "," << s.attempt << "," << (s.cubicOh ? 1 : 0) << "," << std::setprecision(10)
			<< s.iso << "," << s.nNodes << "," << s.nSegs << "," << s.g0 << "," << s.neck
			<< "," << s.maxStep << "\n";
	}
	std::cout << "[enum] wrote " << specs.size() << " seeds -> " << path << "\n";
	return specs.size() == std::size_t(targetPerSym * 2) ? 0 : 2;
}

bool loadSeedSpec(int task, SeedSpec& out) {
	std::ifstream in(seedManifestPath().string());
	if (!in)
		return false;
	std::string line;
	std::getline(in, line); // header
	while (std::getline(in, line)) {
		if (line.empty())
			continue;
		std::stringstream ss(line);
		std::string tok;
		std::vector<std::string> c;
		while (std::getline(ss, tok, ','))
			c.push_back(tok);
		if (c.size() < 12)
			continue;
		if (std::atoi(c[0].c_str()) != task)
			continue;
		out.task = task;
		out.id = c[1];
		out.sym = c[2];
		out.family = c[3];
		out.rngSeed = static_cast<std::uint32_t>(std::stoul(c[4]));
		out.attempt = std::atoi(c[5].c_str());
		out.cubicOh = std::atoi(c[6].c_str()) != 0;
		out.iso = std::atof(c[7].c_str());
		out.nNodes = std::atoi(c[8].c_str());
		out.nSegs = std::atoi(c[9].c_str());
		out.g0 = std::atoi(c[10].c_str());
		out.neck = std::atof(c[11].c_str());
		out.maxStep = (c.size() > 12) ? std::atof(c[12].c_str()) : 0.05;
		if (!(out.maxStep > 0))
			out.maxStep = 0.05;
		return true;
	}
	return false;
}

// Parallel Slurm plan: task 1..80 → 20 fourier + 20 skeleton for each of Oh48 and 1_8.
// Each array task searches its own RNG stream locally (no serial enum prep).
bool planParallelTask(int taskId, SeedSpec& out) {
	if (taskId < 1 || taskId > 80)
		return false;
	const int t = taskId - 1;
	const int block = t / 20; // 0..3
	const int idx = (t % 20) + 1;
	out = SeedSpec{};
	out.task = taskId;
	out.maxStep = (idx % 10 == 0) ? 0.02 : 0.05;
	switch (block) {
	case 0:
		out.sym = "Oh48";
		out.family = "fourier";
		out.cubicOh = true;
		break;
	case 1:
		out.sym = "Oh48";
		out.family = "skeleton";
		out.cubicOh = true;
		break;
	case 2:
		out.sym = "1_8";
		out.family = "fourier";
		out.cubicOh = false;
		break;
	default:
		out.sym = "1_8";
		out.family = "skeleton";
		out.cubicOh = false;
		break;
	}
	std::ostringstream idss;
	idss << out.sym << "_" << out.family << "_" << std::setw(3) << std::setfill('0') << idx;
	out.id = idss.str();
	return true;
}

std::uint32_t parallelBaseSeed(bool cubicOh) {
	return cubicOh ? 0x0D15C048u : 0x18E10018u;
}

// Validate one RNG draw; on success fills mesh + topology fields on spec.
const char* tryBuildSeedMesh(SeedSpec& spec, const Vec3d& hp, double L, int mcRes,
							 xtpms::PeriodicTriMesh& mesh) {
	const auto remeshSym = symFromTag(spec.sym);
	const auto ortho = orthoFromTag(spec.sym);
	Rng rng(spec.rngSeed);
	LevelSetFunc f;
	double iso = 0;
	int nNodes = 0, nSegs = 0;
	if (spec.family == "fourier")
		f = spec.cubicOh ? makeFourierOh(rng, L, &iso) : makeFourierMmm(rng, L, &iso);
	else
		f = makeSkeleton(rng, L, spec.cubicOh, &nNodes, &nSegs);
	spec.iso = iso;
	spec.nNodes = nNodes;
	spec.nSegs = nSegs;

	auto raw = makeClosed(hp, makeTPMSMC(hp, f, mcRes));
	if (raw.n_faces() == 0 || countBnd(raw) > 0)
		return "mc_empty_or_bnd";
	// Bail only on extreme MC density (OOM risk); remesh handles ordinary Oh tube density.
	if (raw.n_faces() > 150000)
		return "mc_too_dense";
	if (countPeriodicComponents(raw) != 1)
		return "mc_multicomp";
	mesh = raw;
	const bool ohSkeleton = spec.cubicOh && spec.family == "skeleton";
	// Oh skeleton MC is already group-invariant; skip early Cubic48 rebuild (it only
	// densifies mirror locks). Fourier / 1_8 keep the standard orbit-then-warm path.
	if (!ohSkeleton) {
		if (!orbitExpand(mesh, ortho, nullptr))
			return "orbit_fail";
		if (countPeriodicComponents(mesh) != 1)
			return "orbit_multicomp";
	}
	int chi0 = eulerChi(mesh);
	int g0 = genusFromChi(chi0);
	if (!acceptTopology(g0))
		return "topo_pre";
	const double neck = estimateMinNeckRadius(mesh, L);
	const AdaptiveSizing sizing = chooseAdaptiveSizing(mesh, remeshScaleFromEnv());
	// Oh skeleton: MC is already group-invariant. Orbit-rebuild first (exact Oh cell),
	// then uniform-coarsen under Cubic locks at the same flat (h must not exceed flat).
	// adaptiveEps=0 only for this coarsen; ADC uses adaptEps=1 via defaultRemeshOptions.
	if (ohSkeleton) {
		if (!orbitExpand(mesh, ortho, nullptr))
			return "orbit_fail";
		if (countPeriodicComponents(mesh) != 1)
			return "orbit_multicomp";
		xtpms::SymmetryPatch warm0;
		warm0.enabled = true;
		warm0.mode = ortho;
		warm0.rebuild(mesh, nullptr);
		xtpms::RemeshOptions ro;
		ro.symmetry = xtpms::RemeshSymmetry::Cubic;
		ro.targetLength = sizing.flatLen;
		ro.minLength = sizing.minLen;
		ro.adaptiveEps = 0.0;
		ro.outerIter = 6;
		ro.innerIter = 5;
		ro.inheritedSymLocks = warm0.exportRemeshLocks();
		const int nfIn = int(mesh.n_faces());
		if (!xtpms::delaunayRemesh(mesh, ro))
			return "warm_fail";
		std::cout << "[seed] " << spec.id << " coarsen nf " << nfIn << "->" << mesh.n_faces()
				  << " h=" << ro.targetLength << "\n";
		if (!orbitExpand(mesh, ortho, nullptr))
			return "orbit_fail";
		if (countPeriodicComponents(mesh) != 1)
			return "warm_multicomp";
	} else {
		const int warmOuter = (int(mesh.n_faces()) > 40000) ? 4 : 2;
		if (!warmRemeshOrbit(mesh, ortho, remeshSym, sizing, warmOuter))
			return "warm_fail";
		if (countPeriodicComponents(mesh) != 1)
			return "warm_multicomp";
	}
	chi0 = eulerChi(mesh);
	g0 = genusFromChi(chi0);
	if (!acceptTopology(g0))
		return "topo_post";
	if (mesh.n_faces() > 80000)
		return "too_many_faces";
	spec.g0 = g0;
	spec.neck = neck;
	return nullptr;
}

int runOneTask(const SeedSpec& spec, const Vec3d& hp, double L, int mcRes, int maxIter,
			   const std::vector<LibEntry>& lib);

// Search RNG attempts for this task's (sym,family) slot, then run ADC.
int runOneTaskSearch(SeedSpec plan, const Vec3d& hp, double L, int mcRes, int maxIter,
					 const std::vector<LibEntry>& lib) {
	const int maxAttempts = 800;
	std::unordered_map<std::string, int> rejects;
	const std::uint32_t base = parallelBaseSeed(plan.cubicOh);
	const std::uint32_t famTag = (plan.family == "fourier") ? 17u : 91u;
	std::cout << "[task-search] " << plan.id << " sym=" << plan.sym << " fam=" << plan.family
			  << " maxAttempts=" << maxAttempts << "\n";
	for (int attempt = 0; attempt < maxAttempts; ++attempt) {
		SeedSpec spec = plan;
		spec.attempt = attempt;
		spec.rngSeed = base + std::uint32_t(plan.task) * 100003u +
					   std::uint32_t(attempt) * 9973u + famTag;
		xtpms::PeriodicTriMesh probe;
		const char* why = tryBuildSeedMesh(spec, hp, L, mcRes, probe);
		if (why) {
			++rejects[why];
			if (attempt < 5 || attempt % 50 == 0)
				std::cout << "[task-search] " << plan.id << " attempt=" << attempt
						  << " reject=" << why << "\n";
			continue;
		}
		std::cout << "[task-search] " << plan.id << " ACCEPTED attempt=" << attempt
				  << " g0=" << spec.g0 << " neck=" << spec.neck << " nv=" << probe.n_vertices()
				  << " nSegs=" << spec.nSegs << "\n";
		// Persist a one-line manifest shard for post-hoc merge (no shared lock).
		{
			std::ofstream shard((outRoot() / (plan.id + "_seed_spec.csv")).string());
			shard << "task,id,sym,family,rngSeed,attempt,cubicOh,iso,nNodes,nSegs,g0,neck,maxStep\n";
			shard << spec.task << "," << spec.id << "," << spec.sym << "," << spec.family << ","
				  << spec.rngSeed << "," << spec.attempt << "," << (spec.cubicOh ? 1 : 0) << ","
				  << std::setprecision(10) << spec.iso << "," << spec.nNodes << "," << spec.nSegs
				  << "," << spec.g0 << "," << spec.neck << "," << spec.maxStep << "\n";
		}
		return runOneTask(spec, hp, L, mcRes, maxIter, lib);
	}
	std::cout << "[task-search] " << plan.id << " EXHAUSTED rejects:";
	for (const auto& kv : rejects)
		std::cout << " " << kv.first << "=" << kv.second;
	std::cout << "\n";
	return 3;
}

int runOneTask(const SeedSpec& specIn, const Vec3d& hp, double L, int mcRes, int maxIter,
			   const std::vector<LibEntry>& lib) {
	SeedSpec spec = specIn;
	const auto remeshSym = symFromTag(spec.sym);
	const auto ortho = orthoFromTag(spec.sym);
	const auto runDir = outRoot() / spec.id;
	std::filesystem::create_directories(runDir);

	xtpms::PeriodicTriMesh mesh;
	xtpms::resetMeshScrubCounters();
	bool reusedSeed = false;
	if (std::getenv("XTPMS_DISCOVERY_REUSE_SEED") != nullptr &&
		std::filesystem::exists(runDir / "seed.obj")) {
		reusedSeed = loadUnitCellObj(runDir / "seed.obj", hp, mesh) && countBnd(mesh) == 0;
		if (reusedSeed)
			std::cerr << "[task] " << spec.id << " reusing " << (runDir / "seed.obj")
					  << " nv=" << mesh.n_vertices() << "\n";
	}
	if (!reusedSeed) {
		if (const char* why = tryBuildSeedMesh(spec, hp, L, mcRes, mesh)) {
			std::cerr << "[task] " << spec.id << " seed reject=" << why << "\n";
			return 3;
		}
	}
	const double rscale = remeshScaleFromEnv();
	const AdaptiveSizing sizing = chooseAdaptiveSizing(mesh, rscale);
	const int chi0 = eulerChi(mesh);
	const int g0 = genusFromChi(chi0);
	if (!reusedSeed)
	saveSplitUnitCell(mesh, runDir / "seed.obj");

	ShapeDesc d0 = makeDesc(mesh);
	double aac0 = meshApac(mesh);
	const int ncomp0 = countPeriodicComponents(mesh);
	const int nv0 = int(mesh.n_vertices());

	xtpms::TailorADCOptions opts;
	opts.objectiveType = "apac";
	opts.enableRemesh = true;
	opts.remeshInterval = 5;
	applyDiscoverySurgery(opts);
	opts.maxIter = maxIter;
	opts.convergeTol = 1e-5;
	opts.stepTol = 1e-3;
	opts.maxStep = spec.maxStep > 0 ? spec.maxStep : 0.05;
	opts.mcfWeight = 0.1;
	opts.preconditionStrength = 1.0;
	opts.nfLimit = 300000;
	opts.remeshOpts.symmetry = remeshSym;
	opts.remeshOpts.outerIter = 1;
	opts.remeshOpts.innerIter = 5;
	applyDefaultRemeshOpts(opts, rscale, mesh);
	opts.outputDir = runDir.string();
	opts.remeshOpts.failureDumpDir = runDir.string();
	opts.saveInterval = maxIter;
	opts.logHistory = true;
	opts.abortOnComponentSplit = true;
	xtpms::SymmetryPatch warm;
	warm.enabled = true;
	warm.mode = ortho;
	// Seeds are orbit-rebuilt before ADC; inherit plane locks so remesh stays exact Oh/1/8.
	warm.rebuild(mesh, nullptr);
	opts.remeshOpts.inheritedSymLocks = warm.exportRemeshLocks();

	std::cout << "[task] " << spec.id << " g0=" << g0 << " aac0=" << aac0
			  << " flat=" << sizing.flatLen << " minL=" << sizing.minLen
			  << " adaptEps=" << sizing.adaptiveEps << " scale=" << rscale
			  << " maxStep=" << opts.maxStep << " neck=" << spec.neck << " nv=" << nv0 << "\n";
	const auto t0 = std::chrono::steady_clock::now();
	xtpms::tailorADC(mesh, opts);
	const auto scrub = xtpms::meshScrubCountersSnapshot();
	const double sec =
		std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	const bool splitFail = opts.splitFailIter >= 0;
	const bool closed = !splitFail && countBnd(mesh) == 0 && mesh.n_faces() > 0;
	ShapeDesc d1 = closed ? makeDesc(mesh) : ShapeDesc{};
	double aac1 = closed ? meshApac(mesh) : std::numeric_limits<double>::quiet_NaN();
	saveSplitUnitCell(mesh, runDir / "final.obj");
	saveSplitUnitCell(mesh, outRoot() / (spec.id + "_final.obj"));

	std::string nearest = "?";
	double nearestDist = 1e100;
	if (closed) {
		for (const auto& e : lib) {
			const double dist = shapeDistance(d1, e.desc);
			if (dist < nearestDist) {
				nearestDist = dist;
				nearest = e.id;
			}
		}
	}
	const bool novel = closed && nearestDist > 0.55;
	const int ncomp1 = countPeriodicComponents(mesh);
	const int nv1 = int(mesh.n_vertices());

	std::ofstream metrics((runDir / "metrics_row.csv").string());
	metrics << std::setprecision(10);
	metrics << "id,sym,family,rngSeed,attempt,chi0,g0,aac0,area0,meanAbsH0,chi1,g1,aac1,"
			   "area1,meanAbsH1,rmsH1,maxAbsH1,iters,safety,rollbacks,closed,runtime_s,"
			   "nearest,nearestDist,novel,cluster,ncomp0,ncomp1,targetLength,nv0,nv1,"
			   "neckRadius,splitStage,scrubDupFires,scrubDegFires,scrubTinyFires,"
			   "scrubDupDel,scrubDegDel,scrubTinyDel\n";
	metrics << spec.id << "," << spec.sym << "," << spec.family << "," << spec.rngSeed << ","
			<< spec.attempt << "," << chi0 << "," << g0 << "," << aac0 << "," << d0.area << ","
			<< d0.meanAbsH << "," << (closed ? d1.chi : 0) << "," << (closed ? d1.genus : 0)
			<< "," << aac1 << "," << d1.area << "," << d1.meanAbsH << "," << d1.rmsH << ","
			<< d1.maxAbsH << "," << opts.completedIters << "," << opts.safetyRestoreCount
			<< "," << countRollbackDumps(runDir) << "," << (closed ? 1 : 0) << "," << sec
			<< "," << nearest << "," << nearestDist << "," << (novel ? 1 : 0) << ",-1,"
			<< ncomp0 << "," << ncomp1 << "," << sizing.flatLen << "," << nv0 << "," << nv1
			<< "," << spec.neck << "," << (splitFail ? opts.splitFailStage : "") << ","
			<< scrub.duplicateFires << "," << scrub.degenerateFires << ","
			<< scrub.tinyComponentFires << "," << scrub.duplicateFacesDeleted << ","
			<< scrub.degenerateFacesDeleted << "," << scrub.tinyComponentFacesDeleted << "\n";

	std::ofstream scrubLog((runDir / "scrub.csv").string());
	scrubLog << "id,dupFires,degFires,tinyFires,dupDel,degDel,tinyDel\n";
	scrubLog << spec.id << "," << scrub.duplicateFires << "," << scrub.degenerateFires << ","
			 << scrub.tinyComponentFires << "," << scrub.duplicateFacesDeleted << ","
			 << scrub.degenerateFacesDeleted << "," << scrub.tinyComponentFacesDeleted << "\n";

	std::cout << "[done] " << spec.id << " AAC=" << aac1 << " g " << g0 << "->"
			  << (closed ? d1.genus : 0) << " |H|=" << d1.meanAbsH << " ncomp " << ncomp0
			  << "->" << ncomp1 << " nv " << nv0 << "->" << nv1 << " near=" << nearest << "@"
			  << nearestDist << (novel ? " NOVEL" : "") << " scrubFires dup/deg/tiny="
			  << scrub.duplicateFires << "/" << scrub.degenerateFires << "/"
			  << scrub.tinyComponentFires << " t=" << sec << "s\n";
	return closed ? 0 : 4;
}

} // namespace

int main(int argc, char** argv) {
	// Standalone check: build a mesh straight from a dumped soup, with none of the
	// emit-time representative logic, and report how many add_face calls fail.
	if (argc >= 3 && std::string(argv[1]) == "--soup-test") {
		const std::string dir = argv[2];
		std::vector<Vec3d> P;
		std::vector<std::array<int, 3>> Fc;
		{
			std::ifstream in(dir + "/postweld_pos.txt");
			std::string line;
			while (std::getline(in, line)) {
				if (line.empty() || line[0] == '#')
					continue;
				std::istringstream ss(line);
				int id, oc;
				double x, y, z;
				ss >> id >> x >> y >> z >> oc;
				P.emplace_back(x, y, z);
			}
		}
		{
			std::ifstream in(dir + "/postweld_faces.txt");
			std::string line;
			while (std::getline(in, line)) {
				if (line.empty() || line[0] == '#')
					continue;
				std::istringstream ss(line);
				int id, a, b, c, g, d, q, det;
				ss >> id >> a >> b >> c >> g >> d >> q >> det;
				Fc.push_back({a, b, c});
			}
		}
		xtpms::PeriodicTriMesh m;
		std::vector<xtpms::PeriodicTriMesh::VertexHandle> vh;
		vh.reserve(P.size());
		for (const auto &p : P)
			vh.push_back(m.add_vertex(xtpms::DefaultTriMesh::Point(
				static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]))));
		int ok = 0, fail = 0, flip = 0;
		for (const auto &f : Fc) {
			auto h = m.add_face(vh[static_cast<std::size_t>(f[0])],
							   vh[static_cast<std::size_t>(f[1])],
							   vh[static_cast<std::size_t>(f[2])]);
			if (!h.is_valid()) {
				h = m.add_face(vh[static_cast<std::size_t>(f[0])],
							   vh[static_cast<std::size_t>(f[2])],
							   vh[static_cast<std::size_t>(f[1])]);
				if (h.is_valid())
					++flip;
			}
			if (h.is_valid())
				++ok;
			else
				++fail;
		}
		std::cout << "soup-test nv=" << P.size() << " nf=" << Fc.size() << " added=" << ok
				  << " failed=" << fail << " flipped=" << flip << "\n";
		return 0;
	}

	const Vec3d hp(0.5, 0.5, 0.5);
	const double L = 1.0;
	const int mcRes = 64; // resolve thin handles; adaptive flat~0.05
	const bool quick = std::getenv("XTPMS_DISCOVERY_QUICK") != nullptr;
	int maxIter = quick ? 20 : 200;
	if (const char* envMi = std::getenv("XTPMS_DISCOVERY_MAXITER")) {
		const int v = std::atoi(envMi);
		if (v > 0)
			maxIter = v;
	}
	const int targetPerSym = quick ? 4 : 40; // ~40 per symmetry (Fourier+skeleton mix)
	const int maxAttemptsFactor = 20;		 // single-comp + genus 4–25 is stricter
	bool doRerun = false;
	bool libOnly = false;
	bool confirmPinch = false;
	bool enumSeeds = false;
	bool verifySplit = false;
	bool benchAdaptive = false;
	int taskId = -1;
	std::string verifyPath;
	std::string benchPath;
	for (int i = 1; i < argc; ++i) {
		const std::string a = argv[i];
		if (a == "--rerun")
			doRerun = true;
		if (a == "--lib-only")
			libOnly = true;
		if (a == "--confirm-pinchoff")
			confirmPinch = true;
		if (a == "--enum-seeds")
			enumSeeds = true;
		if (a == "--verify-split") {
			verifySplit = true;
			if (i + 1 < argc && argv[i + 1][0] != '-')
				verifyPath = argv[++i];
		}
		if (a == "--bench-adaptive") {
			benchAdaptive = true;
			if (i + 1 < argc && argv[i + 1][0] != '-')
				benchPath = argv[++i];
		}
		if (a == "--task" && i + 1 < argc)
			taskId = std::atoi(argv[++i]);
		// Surgery: default off. --surgery enables; start/interval match main CLI names.
		if (a == "--surgery" || a == "--enable-surgery")
			g_discoverySurgery.enable = true;
		if (a == "--surgery-start" && i + 1 < argc)
			g_discoverySurgery.startIter = std::atoi(argv[++i]);
		if (a == "--surgery-interval" && i + 1 < argc)
			g_discoverySurgery.interval = std::atoi(argv[++i]);
	}
	if (const char* envTask = std::getenv("SLURM_ARRAY_TASK_ID")) {
		if (taskId < 0)
			taskId = std::atoi(envTask);
	}
	if (std::getenv("XTPMS_DISCOVERY_RERUN") != nullptr)
		doRerun = true;

	std::filesystem::create_directories(outRoot());
	std::filesystem::create_directories(outRoot() / "library");
	std::filesystem::create_directories(mediaRoot());

	std::cout << std::setprecision(8);
	std::cout << "surface_discovery maxIter=" << maxIter << " targetPerSym=" << targetPerSym
			  << " mcRes=" << mcRes << (doRerun ? " MODE=rerun" : "")
			  << (libOnly ? " MODE=lib-only" : "")
			  << (enumSeeds ? " MODE=enum-seeds" : "")
			  << (taskId > 0 ? (" MODE=task:" + std::to_string(taskId)) : "")
			  << " surgery=" << (g_discoverySurgery.enable ? "on" : "off")
			  << " surgeryStart=" << g_discoverySurgery.startIter
			  << " surgeryInterval=" << g_discoverySurgery.interval << "\n";

	if (verifySplit) {
		if (verifyPath.empty())
			verifyPath =
				(outRoot() / "Oh48_fourier_001" / "final.obj").string();
		return runVerifySplit(verifyPath, hp);
	}
	if (benchAdaptive) {
		if (benchPath.empty())
			benchPath = (outRoot() / "Oh48_fourier_001" / "seed.obj").string();
		const int benchIters = quick ? 20 : 40;
		return runBenchAdaptive(benchPath, hp, L, benchIters);
	}
	if (enumSeeds)
		return runEnumSeeds(hp, L, mcRes, targetPerSym, maxAttemptsFactor);

	if (confirmPinch) {
		// Re-run remesh/rebuild on the known pinch-off seeds; require ncomp==1.
		const char* ids[] = {"1_8_fourier_014", "1_8_fourier_039"};
		int fails = 0;
		for (const char* id : ids) {
			const auto seedPath = outRoot() / id / "seed.obj";
			xtpms::PeriodicTriMesh mesh;
			if (!loadUnitCellObj(seedPath, hp, mesh)) {
				std::cout << "[confirm] FAIL " << id << " load\n";
				++fails;
				continue;
			}
			const int n0 = countPeriodicComponents(mesh);
			const double neck = estimateMinNeckRadius(mesh, L);
			const double rscale = remeshScaleFromEnv();
			const AdaptiveSizing sizing = chooseAdaptiveSizing(mesh, rscale);
			std::cout << "[confirm] " << id << " seed_ncomp=" << n0 << " flat=" << sizing.flatLen
					  << " minL=" << sizing.minLen << " scale=" << rscale << " neck=" << neck
					  << " nv=" << mesh.n_vertices() << "\n";
			if (n0 != 1) {
				std::cout << "[confirm] FAIL " << id << " seed already multi\n";
				++fails;
				continue;
			}
			if (!warmRemeshOrbit(mesh, xtpms::OrthoSymmetryMode::Eighth,
								 xtpms::RemeshSymmetry::Ortho, sizing)) {
				std::cout << "[confirm] FAIL " << id << " warm remesh/orbit\n";
				++fails;
				continue;
			}
			const int n1 = countPeriodicComponents(mesh);
			std::cout << "[confirm] " << id << " after_warm_ncomp=" << n1
					  << " nv=" << mesh.n_vertices() << "\n";
			if (n1 != 1) {
				++fails;
				continue;
			}
			xtpms::TailorADCOptions opts;
			opts.objectiveType = "apac";
			opts.enableRemesh = true;
			opts.remeshInterval = 5;
			applyDiscoverySurgery(opts);
			opts.maxIter = 40;
			opts.convergeTol = 1e-5;
			opts.stepTol = 1e-3;
			opts.maxStep = 0.05;
			opts.mcfWeight = 0.1;
			opts.preconditionStrength = 1.0;
			opts.nfLimit = 300000;
			opts.remeshOpts.symmetry = xtpms::RemeshSymmetry::Ortho;
			opts.remeshOpts.outerIter = 1;
			opts.remeshOpts.innerIter = 5;
			applyDefaultRemeshOpts(opts, rscale, mesh);
			opts.abortOnComponentSplit = true;
			const auto confDir = outRoot() / (std::string(id) + "_confirm");
			std::filesystem::create_directories(confDir);
			opts.outputDir = confDir.string();
			opts.remeshOpts.failureDumpDir = confDir.string();
			opts.logHistory = true;
			xtpms::SymmetryPatch warm;
			warm.enabled = true;
			warm.mode = xtpms::OrthoSymmetryMode::Eighth;
			warm.rebuild(mesh, nullptr);
			opts.remeshOpts.inheritedSymLocks = warm.exportRemeshLocks();
			xtpms::tailorADC(mesh, opts);
			const int n2 = countPeriodicComponents(mesh);
			std::cout << "[confirm] " << id << " after_adc_ncomp=" << n2
					  << " splitStage=" << opts.splitFailStage
					  << " splitIter=" << opts.splitFailIter << " nv=" << mesh.n_vertices()
					  << "\n";
			if (n2 != 1 || opts.splitFailIter >= 0)
				++fails;
		}
		std::cout << "[confirm] done fails=" << fails << "\n";
		return fails == 0 ? 0 : 1;
	}

	auto loadLibraryFromDisk = [&]() {
		std::vector<LibEntry> lib;
		const auto libDir = outRoot() / "library";
		if (!std::filesystem::exists(libDir))
			return lib;
		for (auto& e : std::filesystem::directory_iterator(libDir)) {
			if (!e.is_regular_file() || e.path().extension() != ".obj")
				continue;
			xtpms::PeriodicTriMesh mesh;
			if (!loadUnitCellObj(e.path(), hp, mesh) || countBnd(mesh) > 0)
				continue;
			LibEntry le;
			le.id = e.path().stem().string();
			le.desc = makeDesc(mesh);
			le.aac = meshApac(mesh);
			lib.push_back(std::move(le));
			std::cout << "[lib-disk] " << lib.back().id << " g=" << lib.back().desc.genus
					  << " aac=" << lib.back().aac << "\n";
		}
		return lib;
	};

	if (taskId > 0) {
		auto lib = loadLibraryFromDisk();
		if (lib.empty()) {
			std::cout << "[task] library OBJs missing — building\n";
			lib = buildLibrary(hp, L, mcRes);
		}
		if (lib.empty()) {
			std::cerr << "[task] library empty\n";
			return 1;
		}
		SeedSpec spec;
		if (loadSeedSpec(taskId, spec))
			return runOneTask(spec, hp, L, mcRes, maxIter, lib);
		// No shared manifest: each Slurm array task generates+validates its own seed.
		if (!planParallelTask(taskId, spec)) {
			std::cerr << "[task] bad task id " << taskId << " (expected 1..80)\n";
			return 2;
		}
		return runOneTaskSearch(spec, hp, L, mcRes, maxIter, lib);
	}

	auto lib = buildLibrary(hp, L, mcRes);
	if (libOnly) {
		std::ofstream libCsv((outRoot() / "library" / "library.csv").string());
		libCsv << "id,chi,genus,area,meanAbsH,aac\n";
		for (const auto& e : lib)
			libCsv << e.id << "," << e.desc.chi << "," << e.desc.genus << "," << e.desc.area << ","
				   << e.desc.meanAbsH << "," << e.aac << "\n";
		std::cout << "[lib-only] entries=" << lib.size() << "\n";
		return lib.empty() ? 1 : 0;
	}
	if (doRerun)
		return runRerunMode(hp, L, mcRes, lib);
	if (lib.empty()) {
		std::cerr << "library empty — abort\n";
		return 1;
	}

	const auto metricsPath = outRoot() / "metrics.csv";
	const auto scrubPath = outRoot() / "scrub_counters.csv";
	const bool resumeMetrics = std::filesystem::exists(metricsPath);
	std::ofstream metrics(metricsPath.string(),
						  resumeMetrics ? std::ios::app : std::ios::trunc);
	if (!resumeMetrics) {
		metrics << "id,sym,family,rngSeed,attempt,chi0,g0,aac0,area0,meanAbsH0,chi1,g1,aac1,"
				   "area1,meanAbsH1,rmsH1,maxAbsH1,iters,safety,rollbacks,closed,runtime_s,"
				   "nearest,nearestDist,novel,cluster,ncomp0,ncomp1,targetLength,nv0,nv1,"
				   "neckRadius,splitStage,scrubDupFires,scrubDegFires,scrubTinyFires,"
				   "scrubDupDel,scrubDegDel,scrubTinyDel\n";
	}
	std::ofstream scrubLog(scrubPath.string(),
						   std::filesystem::exists(scrubPath) ? std::ios::app : std::ios::trunc);
	if (!std::filesystem::exists(scrubPath) || !resumeMetrics)
		scrubLog << "id,dupFires,degFires,tinyFires,dupDel,degDel,tinyDel\n";
	// Fix scrub header if file was empty of header after resume edge cases
	if (std::filesystem::exists(scrubPath) && std::filesystem::file_size(scrubPath) == 0)
		scrubLog << "id,dupFires,degFires,tinyFires,dupDel,degDel,tinyDel\n";

	std::vector<SampleRow> rows;
	rows.reserve(std::size_t(targetPerSym * 2));
	// Reload prior metrics rows so end-of-run clustering covers the full set.
	if (resumeMetrics) {
		std::ifstream in(metricsPath.string());
		std::string line;
		std::getline(in, line); // header
		while (std::getline(in, line)) {
			if (line.empty())
				continue;
			SampleRow r;
			std::stringstream ss(line);
			std::string tok;
			std::vector<std::string> c;
			while (std::getline(ss, tok, ','))
				c.push_back(tok);
			if (c.size() < 26)
				continue;
			r.id = c[0];
			r.sym = c[1];
			r.family = c[2];
			r.g0 = std::atoi(c[6].c_str());
			r.g1 = std::atoi(c[11].c_str());
			r.aac1 = std::atof(c[12].c_str());
			r.area1 = std::atof(c[13].c_str());
			r.meanAbsH1 = std::atof(c[14].c_str());
			r.rmsH1 = std::atof(c[15].c_str());
			r.closed = std::atoi(c[20].c_str()) != 0;
			r.novel = c.size() > 24 && std::atoi(c[24].c_str()) != 0;
			rows.push_back(r);
		}
		std::cout << "[resume] loaded " << rows.size() << " prior metrics rows\n";
	}

	struct SymJob {
		const char* tag;
		xtpms::RemeshSymmetry remeshSym;
		xtpms::OrthoSymmetryMode ortho;
		bool cubicOh;
		std::uint32_t baseSeed;
	};
	const SymJob jobs[] = {
		{"Oh48", xtpms::RemeshSymmetry::Cubic, xtpms::OrthoSymmetryMode::Cubic48, true,
		 0x0D15C048u},
		{"1_8", xtpms::RemeshSymmetry::Ortho, xtpms::OrthoSymmetryMode::Eighth, false,
		 0x18E10018u},
	};

	auto nextFreeIndex = [&](const char* tag, const std::string& family) {
		for (int i = 1; i <= targetPerSym * 2; ++i) {
			std::ostringstream idss;
			idss << tag << "_" << family << "_" << std::setw(3) << std::setfill('0') << i;
			if (!std::filesystem::exists(outRoot() / idss.str()))
				return i;
		}
		return targetPerSym + 1;
	};
	auto countCompleted = [&](const char* tag) {
		int n = 0;
		if (!std::filesystem::exists(outRoot()))
			return 0;
		for (auto& e : std::filesystem::directory_iterator(outRoot())) {
			if (!e.is_directory())
				continue;
			const auto name = e.path().filename().string();
			if (name.rfind(tag, 0) != 0)
				continue;
			if (std::filesystem::exists(e.path() / "final.obj") &&
				std::filesystem::exists(e.path() / "seed.obj"))
				++n;
		}
		return n;
	};

	for (const auto& job : jobs) {
		int accepted = countCompleted(job.tag);
		if (accepted > 0)
			std::cout << "[resume] " << job.tag << " already completed=" << accepted << "\n";
		const int maxAttempts = targetPerSym * maxAttemptsFactor;
		for (int attempt = 0; attempt < maxAttempts && accepted < targetPerSym; ++attempt) {
			const bool useFourier = (attempt % 2 == 0);
			const std::uint32_t seed = job.baseSeed + std::uint32_t(attempt) * 9973u +
									   (useFourier ? 17u : 91u);
			Rng rng(seed);

			LevelSetFunc f;
			double iso = 0;
			int nNodes = 0, nSegs = 0;
			std::string family = useFourier ? "fourier" : "skeleton";
			if (useFourier) {
				f = job.cubicOh ? makeFourierOh(rng, L, &iso) : makeFourierMmm(rng, L, &iso);
			} else {
				f = makeSkeleton(rng, L, job.cubicOh, &nNodes, &nSegs);
			}

			auto raw = makeClosed(hp, makeTPMSMC(hp, f, mcRes));
			if (raw.n_faces() == 0 || countBnd(raw) > 0)
				continue;
			// Hard reject multi-component MC cells (do not keepLargest).
			if (countPeriodicComponents(raw) != 1)
				continue;
			xtpms::PeriodicTriMesh mesh = raw;
			xtpms::SymRebuildStats st;
			if (!orbitExpand(mesh, job.ortho, &st))
				continue;
			if (countPeriodicComponents(mesh) != 1)
				continue;
			int chi0 = eulerChi(mesh);
			int g0 = genusFromChi(chi0);
			if (!acceptTopology(g0))
				continue;

			const double neck = estimateMinNeckRadius(mesh, L);
			const double rscale = remeshScaleFromEnv();
			const AdaptiveSizing sizing = chooseAdaptiveSizing(mesh, rscale);
			// Warm remesh → rebuild so tailorADC starts on default sizing.
			// Scrub counters cover warm remesh + ADC (guard should make cleanup rare).
			xtpms::resetMeshScrubCounters();
			if (!warmRemeshOrbit(mesh, job.ortho, job.remeshSym, sizing))
				continue;
			if (countPeriodicComponents(mesh) != 1)
				continue;
			chi0 = eulerChi(mesh);
			g0 = genusFromChi(chi0);
			if (!acceptTopology(g0) || mesh.n_faces() > 80000)
				continue;

			const int idx = nextFreeIndex(job.tag, family);
			if (idx > targetPerSym * 2)
				break;
			++accepted;
			std::ostringstream idss;
			idss << job.tag << "_" << family << "_" << std::setw(3) << std::setfill('0') << idx;
			const std::string id = idss.str();
			const auto runDir = outRoot() / id;
			std::filesystem::create_directories(runDir);
			saveSplitUnitCell(mesh, runDir / "seed.obj");

			ShapeDesc d0 = makeDesc(mesh);
			double aac0 = meshApac(mesh);
			const int ncomp0 = countPeriodicComponents(mesh);
			const int nv0 = int(mesh.n_vertices());

			xtpms::TailorADCOptions opts;
			opts.objectiveType = "apac";
			opts.enableRemesh = true;
			opts.remeshInterval = 5;
			applyDiscoverySurgery(opts);
			opts.maxIter = maxIter;
			opts.convergeTol = 1e-5;
			opts.stepTol = 1e-3;
			opts.maxStep = 0.05;
			opts.mcfWeight = 0.1;
			opts.preconditionStrength = 1.0;
			opts.nfLimit = 300000;
			opts.remeshOpts.symmetry = job.remeshSym;
			opts.remeshOpts.outerIter = 1;
			opts.remeshOpts.innerIter = 5;
			applyDefaultRemeshOpts(opts, rscale, mesh);
			opts.outputDir = runDir.string();
			opts.remeshOpts.failureDumpDir = runDir.string();
			opts.saveInterval = maxIter;
			opts.logHistory = true;
			opts.abortOnComponentSplit = true;

			xtpms::SymmetryPatch warm;
			warm.enabled = true;
			warm.mode = job.ortho;
			warm.rebuild(mesh, nullptr);
			opts.remeshOpts.inheritedSymLocks = warm.exportRemeshLocks();

			std::cout << "[run] " << id << " g0=" << g0 << " aac0=" << aac0
					  << " iso=" << iso << " nodes=" << nNodes << " segs=" << nSegs
					  << " flat=" << sizing.flatLen << " minL=" << sizing.minLen
					  << " adaptEps=" << sizing.adaptiveEps << " scale=" << rscale
					  << " neck=" << neck << " nv=" << nv0 << "\n";
			const auto t0 = std::chrono::steady_clock::now();
			xtpms::tailorADC(mesh, opts);
			const auto scrub = xtpms::meshScrubCountersSnapshot();
			const double sec =
				std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
					.count();

			const bool splitFail = opts.splitFailIter >= 0;
			const bool closed = !splitFail && countBnd(mesh) == 0 && mesh.n_faces() > 0;
			ShapeDesc d1 = closed ? makeDesc(mesh) : ShapeDesc{};
			double aac1 = closed ? meshApac(mesh) : std::numeric_limits<double>::quiet_NaN();
			saveSplitUnitCell(mesh, runDir / "final.obj");
			saveSplitUnitCell(mesh, outRoot() / (id + "_final.obj"));

			std::string nearest = "?";
			double nearestDist = 1e100;
			if (closed) {
				for (const auto& e : lib) {
					const double dist = shapeDistance(d1, e.desc);
					if (dist < nearestDist) {
						nearestDist = dist;
						nearest = e.id;
					}
				}
			}
			// Novel if far from all library entries. Threshold from library self-gaps
			// (~0.3–0.6 between distinct knowns); >0.55 is a practical cut.
			const bool novel = closed && nearestDist > 0.55;

			const int ncomp1 = countPeriodicComponents(mesh);
			const int nv1 = int(mesh.n_vertices());
			SampleRow row;
			row.id = id;
			row.sym = job.tag;
			row.family = family;
			row.rngSeed = seed;
			row.attempt = attempt;
			row.chi0 = chi0;
			row.g0 = g0;
			row.aac0 = aac0;
			row.area0 = d0.area;
			row.meanAbsH0 = d0.meanAbsH;
			row.chi1 = closed ? d1.chi : 0;
			row.g1 = closed ? d1.genus : 0;
			row.aac1 = aac1;
			row.area1 = d1.area;
			row.meanAbsH1 = d1.meanAbsH;
			row.rmsH1 = d1.rmsH;
			row.maxAbsH1 = d1.maxAbsH;
			row.iters = opts.completedIters;
			row.safety = opts.safetyRestoreCount;
			row.rollbacks = countRollbackDumps(runDir);
			row.closed = closed;
			row.runtime = sec;
			row.nearest = nearest;
			row.nearestDist = nearestDist;
			row.novel = novel;
			row.ncomp0 = ncomp0;
			row.ncomp1 = ncomp1;
			row.targetLength = sizing.flatLen;
			row.nv0 = nv0;
			row.nv1 = nv1;
			row.neckRadius = neck;
			row.splitStage = splitFail ? opts.splitFailStage : "";
			row.scrubDupFires = scrub.duplicateFires;
			row.scrubDegFires = scrub.degenerateFires;
			row.scrubTinyFires = scrub.tinyComponentFires;
			row.scrubDupDel = scrub.duplicateFacesDeleted;
			row.scrubDegDel = scrub.degenerateFacesDeleted;
			row.scrubTinyDel = scrub.tinyComponentFacesDeleted;
			rows.push_back(row);

			metrics << id << "," << job.tag << "," << family << "," << seed << "," << attempt
					<< "," << chi0 << "," << g0 << "," << std::setprecision(10) << aac0 << ","
					<< d0.area << "," << d0.meanAbsH << "," << row.chi1 << "," << row.g1 << ","
					<< aac1 << "," << d1.area << "," << d1.meanAbsH << "," << d1.rmsH << ","
					<< d1.maxAbsH << "," << row.iters << "," << row.safety << ","
					<< row.rollbacks << "," << (closed ? 1 : 0) << "," << sec << ","
					<< nearest << "," << nearestDist << "," << (novel ? 1 : 0) << ",-1,"
					<< ncomp0 << "," << ncomp1 << "," << sizing.flatLen << "," << nv0 << ","
					<< nv1 << "," << neck << "," << row.splitStage << ","
					<< scrub.duplicateFires << "," << scrub.degenerateFires << ","
					<< scrub.tinyComponentFires << "," << scrub.duplicateFacesDeleted << ","
					<< scrub.degenerateFacesDeleted << "," << scrub.tinyComponentFacesDeleted
					<< "\n";
			metrics.flush();
			scrubLog << id << "," << scrub.duplicateFires << "," << scrub.degenerateFires << ","
					 << scrub.tinyComponentFires << "," << scrub.duplicateFacesDeleted << ","
					 << scrub.degenerateFacesDeleted << "," << scrub.tinyComponentFacesDeleted
					 << "\n";
			scrubLog.flush();

			std::cout << "[done] " << id << " AAC=" << aac1 << " g " << g0 << "->" << row.g1
					  << " |H|=" << d1.meanAbsH << " ncomp " << ncomp0 << "->" << ncomp1
					  << " flat=" << sizing.flatLen << " nv " << nv0 << "->" << nv1
					  << " near=" << nearest << "@" << nearestDist << (novel ? " NOVEL" : "")
					  << (splitFail ? (" SPLIT@" + opts.splitFailStage) : "")
					  << " scrubFires dup/deg/tiny=" << scrub.duplicateFires << "/"
					  << scrub.degenerateFires << "/" << scrub.tinyComponentFires << " t=" << sec
					  << "s\n";
		}
		std::cout << "[sym] " << job.tag << " accepted=" << accepted << "/" << targetPerSym
				  << "\n";
	}

	// Cluster closed results by light descriptor distance (greedy).
	const double clusterThresh = 0.45;
	struct LightDesc {
		int genus;
		double area, meanAbsH, rmsH, aac;
	};
	std::vector<LightDesc> lights(rows.size());
	auto lightDist = [](const LightDesc& a, const LightDesc& b) {
		return 0.4 * std::abs(a.genus - b.genus) +
			   0.2 * std::abs(std::log((a.area + 1e-9) / (b.area + 1e-9))) +
			   0.25 * std::abs(a.meanAbsH - b.meanAbsH) /
				   std::max({a.meanAbsH, b.meanAbsH, 1e-3}) +
			   0.15 * std::abs(a.aac - b.aac);
	};
	for (std::size_t i = 0; i < rows.size(); ++i) {
		lights[i] = {rows[i].g1, rows[i].area1, rows[i].meanAbsH1, rows[i].rmsH1,
					 rows[i].aac1};
	}
	std::vector<int> clusterOf(rows.size(), -1);
	int nClusters = 0;
	for (std::size_t i = 0; i < rows.size(); ++i) {
		if (!rows[i].closed)
			continue;
		if (clusterOf[i] >= 0)
			continue;
		clusterOf[i] = nClusters;
		for (std::size_t j = i + 1; j < rows.size(); ++j) {
			if (!rows[j].closed || clusterOf[j] >= 0)
				continue;
			if (lightDist(lights[i], lights[j]) < clusterThresh)
				clusterOf[j] = nClusters;
		}
		++nClusters;
	}
	for (std::size_t i = 0; i < rows.size(); ++i)
		rows[i].cluster = clusterOf[i];

	// Rewrite metrics with cluster ids
	{
		std::ofstream m2((outRoot() / "metrics.csv").string());
		m2 << "id,sym,family,rngSeed,attempt,chi0,g0,aac0,area0,meanAbsH0,chi1,g1,aac1,"
			  "area1,meanAbsH1,rmsH1,maxAbsH1,iters,safety,rollbacks,closed,runtime_s,"
			  "nearest,nearestDist,novel,cluster,ncomp0,ncomp1,targetLength,nv0,nv1,"
			  "neckRadius,splitStage,scrubDupFires,scrubDegFires,scrubTinyFires,"
			  "scrubDupDel,scrubDegDel,scrubTinyDel\n";
		for (const auto& r : rows) {
			m2 << r.id << "," << r.sym << "," << r.family << "," << r.rngSeed << ","
			   << r.attempt << "," << r.chi0 << "," << r.g0 << "," << std::setprecision(10)
			   << r.aac0 << "," << r.area0 << "," << r.meanAbsH0 << "," << r.chi1 << ","
			   << r.g1 << "," << r.aac1 << "," << r.area1 << "," << r.meanAbsH1 << ","
			   << r.rmsH1 << "," << r.maxAbsH1 << "," << r.iters << "," << r.safety << ","
			   << r.rollbacks << "," << (r.closed ? 1 : 0) << "," << r.runtime << ","
			   << r.nearest << "," << r.nearestDist << "," << (r.novel ? 1 : 0) << ","
			   << r.cluster << "," << r.ncomp0 << "," << r.ncomp1 << "," << r.targetLength
			   << "," << r.nv0 << "," << r.nv1 << "," << r.neckRadius << "," << r.splitStage
			   << "," << r.scrubDupFires << "," << r.scrubDegFires << "," << r.scrubTinyFires
			   << "," << r.scrubDupDel << "," << r.scrubDegDel << "," << r.scrubTinyDel << "\n";
		}
	}

	// Summary for report writer
	std::ofstream sum((outRoot() / "summary.txt").string());
	sum << std::setprecision(8);
	sum << "maxIter=" << maxIter << " targetPerSym=" << targetPerSym
		<< " library=" << lib.size() << " clusters=" << nClusters << "\n";
	int nClosed = 0, nNovel = 0, nNear23 = 0;
	for (const auto& r : rows) {
		sum << r.id << "\t" << r.sym << "\t" << r.family << "\tg " << r.g0 << "->" << r.g1
			<< "\tAAC " << r.aac0 << "->" << r.aac1 << "\t|H|=" << r.meanAbsH1
			<< "\tnear=" << r.nearest << "@" << r.nearestDist
			<< (r.novel ? "\tNOVEL" : "") << "\tcluster=" << r.cluster << "\n";
		if (r.closed)
			++nClosed;
		if (r.novel)
			++nNovel;
		if (r.closed && std::abs(r.aac1 - 2.0 / 3.0) < 0.01)
			++nNear23;
	}
	sum << "closed=" << nClosed << " novel=" << nNovel << " aac~2/3=" << nNear23 << "\n";
	std::cout << "DONE closed=" << nClosed << " novel=" << nNovel << " aac~2/3=" << nNear23
			  << " clusters=" << nClusters << "\n";
	return rows.empty() ? 2 : 0;
}
