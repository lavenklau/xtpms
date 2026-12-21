#include "PeriodicRemesh.h"
#include "VertexGeometry.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <set>
#include <string>
#include <vector>

namespace xtpms {

namespace {

using Vec3d = PeriodicTriMesh::Vec3d;
using VH = PeriodicTriMesh::VertexHandle;
using EH = PeriodicTriMesh::EdgeHandle;
using HH = PeriodicTriMesh::HalfedgeHandle;
using FH = PeriodicTriMesh::FaceHandle;

Eigen::Vector3d cellCenter(const PeriodicTriMesh& m) {
	return toEig(m.halfPeriod()); // orthogonal: half-period == centre when origin at 0
}

Eigen::Vector3d cellPeriod(const PeriodicTriMesh& m) {
	const auto hp = toEig(m.halfPeriod());
	return 2.0 * hp;
}

SymPlaneLock tagVertPlanes(const Eigen::Vector3d& p, const Eigen::Vector3d& c,
						   const Eigen::Vector3d& period, double eps, bool cubic) {
	SymPlaneLock L = 0;
	for (int a = 0; a < 3; ++a) {
		if (std::abs(p[a] - c[a]) <= eps)
			L = static_cast<SymPlaneLock>(L | (kSymLockCx << a));
		if (std::abs(p[a]) <= eps || std::abs(p[a] - period[a]) <= eps)
			L = static_cast<SymPlaneLock>(L | (kSymLockPx << a));
	}
	if (cubic) {
		if (std::abs(p[0] - p[1]) <= eps)
			L = static_cast<SymPlaneLock>(L | kSymLockXY);
		else if (std::abs((p[0] - c[0]) + (p[1] - c[1])) <= eps)
			L = static_cast<SymPlaneLock>(L | kSymLockXYopp);
		if (std::abs(p[1] - p[2]) <= eps)
			L = static_cast<SymPlaneLock>(L | kSymLockYZ);
		else if (std::abs((p[1] - c[1]) + (p[2] - c[2])) <= eps)
			L = static_cast<SymPlaneLock>(L | kSymLockYZopp);
		if (std::abs(p[0] - p[2]) <= eps)
			L = static_cast<SymPlaneLock>(L | kSymLockXZ);
		else if (std::abs((p[0] - c[0]) + (p[2] - c[2])) <= eps)
			L = static_cast<SymPlaneLock>(L | kSymLockXZopp);
	}
	return L;
}

void projectVertPlanes(Eigen::Vector3d& p, SymPlaneLock L, const Eigen::Vector3d& c,
					   const Eigen::Vector3d& period) {
	for (int a = 0; a < 3; ++a) {
		if (L & (kSymLockCx << a))
			p[a] = c[a];
		if (L & (kSymLockPx << a))
			p[a] = (std::abs(p[a] - period[a]) <= std::abs(p[a])) ? period[a] : 0.0;
	}
	auto lockDiagEq = [&](int i, int j) {
		const double m = 0.5 * (p[i] + p[j]);
		p[i] = m;
		p[j] = m;
	};
	auto lockDiagOpp = [&](int i, int j) {
		// s_i=+1,s_j=-1: (p_i-c_i)=-(p_j-c_j)
		const double mi = p[i] - c[i], mj = p[j] - c[j];
		const double t = 0.5 * (mi - mj);
		p[i] = c[i] + t;
		p[j] = c[j] - t;
	};
	if (L & kSymLockXY)
		lockDiagEq(0, 1);
	if (L & kSymLockXYopp)
		lockDiagOpp(0, 1);
	if (L & kSymLockYZ)
		lockDiagEq(1, 2);
	if (L & kSymLockYZopp)
		lockDiagOpp(1, 2);
	if (L & kSymLockXZ)
		lockDiagEq(0, 2);
	if (L & kSymLockXZopp)
		lockDiagOpp(0, 2);
}

/// Axis + diagonal pe/mi bits that must not be silently dropped on collapse/split.
constexpr SymPlaneLock kSymLockAllPlanes =
	static_cast<SymPlaneLock>(kSymLockCx | kSymLockCy | kSymLockCz | kSymLockPx | kSymLockPy |
							  kSymLockPz | kSymLockXY | kSymLockYZ | kSymLockXZ | kSymLockXYopp |
							  kSymLockYZopp | kSymLockXZopp);

/// Feature-preserving collapse: no boundary-inward; curves stay on curve; corners fixed.
/// Never delete a pe/mi constraint that the survivor (vTo) does not already carry —
/// e.g. refuse collapsing a Pz vertex into a Py-only vertex (twins 21069/21071).
bool featureCollapseLocks(SymPlaneLock Lfrom, SymPlaneLock Lto, SymPlaneLock& Lkeep,
						  bool& freezeAtTo) {
	freezeAtTo = false;
	const SymVertClass cFrom = classifySymVert(Lfrom);
	const SymVertClass cTo = classifySymVert(Lto);
	if (cFrom == SymVertClass::Corner) {
		// Would delete the corner (from is removed by OpenMesh collapse along he).
		return false;
	}
	// Unique pe/mi on from would vanish with from — refuse (no eps merge onto to).
	if ((Lfrom & kSymLockAllPlanes) & ~Lto)
		return false;
	if (cTo == SymVertClass::Corner) {
		Lkeep = Lto;
		freezeAtTo = true;
		return true;
	}
	if (cFrom == SymVertClass::Interior && cTo == SymVertClass::Interior) {
		Lkeep = 0;
		return true;
	}
	if (cFrom == SymVertClass::Interior) {
		Lkeep = Lto;
		return true;
	}
	if (cTo == SymVertClass::Interior) {
		// Boundary from + interior to: keep on from's constraint (not inward).
		Lkeep = Lfrom;
		return true;
	}
	// Both constrained: survivor is vTo — keep all of Lto (do not strip to share).
	if (Lto != 0 && classifySymVert(Lto) != SymVertClass::Interior) {
		Lkeep = Lto;
		return true;
	}
	if (Lfrom == Lto) {
		Lkeep = Lfrom;
		return true;
	}
	return false;
}

// makePeriod, toEig, toOM are now in VertexGeometry.h/cpp

// Periodic edge length
double periodEdgeLength(const PeriodicTriMesh& m, EH eh) {
	HH he = m.halfedge_handle(eh, 0);
	Vec3d ev = m.wrapVector(m.point(m.to_vertex_handle(he)) - m.point(m.from_vertex_handle(he)));
	return ev.norm();
}

// Periodic edge midpoint (minsurf: eval_period_edge(he, 0.5))
Vec3d periodMidpoint(const PeriodicTriMesh& m, HH he) {
	const Vec3d& p0 = m.point(m.from_vertex_handle(he));
	Vec3d ev = m.wrapVector(m.point(m.to_vertex_handle(he)) - p0);
	return p0 + ev * 0.5;
}

// Periodic sector angle (minsurf: period_sector_angle)
double periodSectorAngle(const PeriodicTriMesh& m, HH he) {
	const Vec3d& a = m.point(m.from_vertex_handle(he));
	Vec3d ab = m.wrapVector(m.point(m.to_vertex_handle(he)) - a);
	Vec3d ac = m.wrapVector(m.point(m.to_vertex_handle(m.next_halfedge_handle(he))) - a);
	double la = ab.norm(), lb = ac.norm();
	if (la < 1e-15 || lb < 1e-15)
		return 0.0;
	double cosA = std::clamp(static_cast<double>(ab | ac) / (la * lb), -1.0, 1.0);
	return std::acos(cosA);
}

// Periodic face area
double periodFaceArea(const PeriodicTriMesh& m, FH fh) {
	auto fv = m.cfv_iter(fh);
	const Vec3d& p0 = m.point(*fv);
	++fv;
	Vec3d e1 = m.wrapVector(m.point(*fv) - p0);
	++fv;
	Vec3d e2 = m.wrapVector(m.point(*fv) - p0);
	return 0.5 * (e1 % e2).norm();
}

// Vertex normal
Vec3d vertexNormal(const PeriodicTriMesh& m, VH vh) {
	Vec3d n(0, 0, 0);
	for (auto voh = m.cvoh_iter(vh); voh.is_valid(); ++voh) {
		if (m.is_boundary(*voh))
			continue;
		double angle = periodSectorAngle(m, *voh);
		const Vec3d& p0 = m.point(m.from_vertex_handle(*voh));
		Vec3d e1 = m.wrapVector(m.point(m.to_vertex_handle(*voh)) - p0);
		Vec3d e2 = m.wrapVector(m.point(m.to_vertex_handle(m.next_halfedge_handle(*voh))) - p0);
		Vec3d fn = e1 % e2;
		double fnl = fn.norm();
		if (fnl > 1e-15)
			fn /= static_cast<DefaultTriMesh::Scalar>(fnl);
		n += fn * static_cast<DefaultTriMesh::Scalar>(angle);
	}
	double nl = n.norm();
	if (nl > 1e-15)
		n /= static_cast<DefaultTriMesh::Scalar>(nl);
	return n;
}

// Delaunay condition: unwrap all four diamond vertices to the same position before computing angles
bool isDelaunay(const PeriodicTriMesh& m, EH eh) {
	if (m.is_boundary(eh))
		return true;
	HH he0 = m.halfedge_handle(eh, 0);
	HH he1 = m.halfedge_handle(eh, 1);

	// Diamond: edge = (v0, v1), opposite vertices = (v2, v3)
	// v0 = from(he0), v1 = to(he0)
	// v2 = to(next(he0)),  v3 = to(next(he1))
	const Vec3d& p0 = m.point(m.from_vertex_handle(he0));
	Vec3d p1 = p0 + m.wrapVector(m.point(m.to_vertex_handle(he0)) - p0);
	Vec3d p2 = p0 + m.wrapVector(m.point(m.to_vertex_handle(m.next_halfedge_handle(he0))) - p0);
	Vec3d p3 = p0 + m.wrapVector(m.point(m.to_vertex_handle(m.next_halfedge_handle(he1))) - p0);

	// angle at v2 in triangle (v0, v1, v2)
	Vec3d e20 = p0 - p2, e21 = p1 - p2;
	double l20 = e20.norm(), l21 = e21.norm();
	if (l20 < 1e-15 || l21 < 1e-15)
		return true; // degenerate (zero-length) edge: skip flipping instead of feeding NaN to acos
	double cos2 = static_cast<double>(e20 | e21) / (l20 * l21);
	double a2 = std::acos(std::clamp(cos2, -1.0, 1.0));

	// angle at v3 in triangle (v1, v0, v3)
	Vec3d e30 = p0 - p3, e31 = p1 - p3;
	double l30 = e30.norm(), l31 = e31.norm();
	if (l30 < 1e-15 || l31 < 1e-15)
		return true;
	double cos3 = static_cast<double>(e30 | e31) / (l30 * l31);
	double a3 = std::acos(std::clamp(cos3, -1.0, 1.0));

	return (a2 + a3) <= M_PI + 1e-8;
}

// Circumcenter
Vec3d circumcenter(const Vec3d& p1, const Vec3d& p2, const Vec3d& p3) {
	double a = (p3 - p2).norm(), b = (p3 - p1).norm(), c = (p2 - p1).norm();
	double a2 = a * a, b2 = b * b, c2 = c * c;
	double w0 = a2 * (b2 + c2 - a2);
	double w1 = b2 * (c2 + a2 - b2);
	double w2 = c2 * (a2 + b2 - c2);
	double wsum = w0 + w1 + w2;
	if (std::abs(wsum) < 1e-30)
		return (p1 + p2 + p3) * (1.0 / 3.0);
	return p1 * (w0 / wsum) + p2 * (w1 / wsum) + p3 * (w2 / wsum);
}

void periodShift(PeriodicTriMesh& m) {
	m.periodShift();
}

// Collapse foldover check (minsurf: shouldCollapse)
// Check whether faces around the kept vertex flip after collapsing he to midpoint
bool shouldCollapse(const PeriodicTriMesh& m, HH he, const Vec3d& midpoint) {
	VH vKeep = m.to_vertex_handle(he);
	VH vRemove = m.from_vertex_handle(he);

	for (auto voh = m.cvoh_iter(vKeep); voh.is_valid(); ++voh) {
		if (m.is_boundary(*voh))
			continue;
		VH va = m.to_vertex_handle(*voh);
		VH vb = m.to_vertex_handle(m.next_halfedge_handle(*voh));
		if (va == vRemove || vb == vRemove)
			continue;

		Vec3d a = midpoint + m.wrapVector(m.point(va) - midpoint);
		Vec3d b = midpoint + m.wrapVector(m.point(vb) - midpoint);
		Vec3d n = (a - midpoint) % (b - midpoint);
		if (n.sqrnorm() < 1e-20)
			return false; // degenerate -> do not collapse
	}
	return true;
}

// Average edge length
double estimateAvgEdgeLength(const PeriodicTriMesh& m) {
	double total = 0;
	int cnt = 0;
	for (auto e = m.edges_begin(); e != m.edges_end(); ++e) {
		total += periodEdgeLength(m, *e);
		++cnt;
	}
	return (cnt > 0) ? total / cnt : 0.1;
}

// Curvature-adaptive target edge length (minsurf findTotalCurvatureTargetL, scale-normalized).
// averageK = mean of (4H²-2K) at two endpoints; √|averageK| has dimension 1/length.
// epsilon must share that dimension: eps = (1/adaptiveEps) / minHalfPeriod.
// L = flatLen * eps / (fabs(sqrt(averageK)) + eps)
double adaptiveTargetLength(const PeriodicTriMesh& m, EH eh, double flatLength, double epsilon) {
	HH he0 = m.halfedge_handle(eh, 0);
	VH v[2] = {m.from_vertex_handle(he0), m.to_vertex_handle(he0)};

	double averageK = 0;
	for (int s = 0; s < 2; ++s) {
		// Build 1-ring -> Compile1ring (exactly matching minsurf)
		Eigen::Vector3d center(static_cast<double>(m.point(v[s])[0]),
							   static_cast<double>(m.point(v[s])[1]),
							   static_cast<double>(m.point(v[s])[2]));
		std::vector<Eigen::Vector3d> ring;
		if (m.is_boundary(v[s])) {
			for (auto voh = m.cvoh_iter(v[s]); voh.is_valid(); ++voh) {
				Vec3d ev = m.wrapVector(m.point(m.to_vertex_handle(*voh)) - m.point(v[s]));
				ring.push_back(center + Eigen::Vector3d(ev[0], ev[1], ev[2]));
			}
		} else {
			HH he_start = m.halfedge_handle(v[s]);
			HH he = he_start;
			const int valence = static_cast<int>(m.valence(v[s]));
			ring.reserve(static_cast<std::size_t>(valence));
			const int maxSteps = 2 * valence + 100;
			for (int step = 0; step < maxSteps; ++step) {
				Vec3d ev = m.wrapVector(m.point(m.to_vertex_handle(he)) - m.point(v[s]));
				ring.push_back(center + Eigen::Vector3d(ev[0], ev[1], ev[2]));
				he = m.opposite_halfedge_handle(m.prev_halfedge_handle(he));
				if (he == he_start)
					break;
			}
		}
		if (ring.size() >= 3) {
			xtpms::Compile1ring vring(center, ring);
			averageK += (4.0 * vring.H * vring.H - 2.0 * vring.K);
		}
	}
	averageK /= 2.0;

	// Exactly matching minsurf: fabs(sqrt(averageK))
	double sqrtK = (averageK >= 0) ? std::sqrt(averageK) : std::sqrt(-averageK);
	double L = flatLength * epsilon / (sqrtK + epsilon);
	return L;
}

} // namespace

namespace {

// Orthogonal min-image wrap matching PeriodicTriMesh::wrapVector (floor of (d+hp)/period).
Eigen::Vector3d wrapDeltaOrtho(const Eigen::Vector3d& d, const Eigen::Vector3d& period) {
	Eigen::Vector3d out = d;
	for (int i = 0; i < 3; ++i) {
		const double step = period[i];
		if (!(step > 0.0))
			continue;
		const double hp = 0.5 * step;
		const double shifted = d[i] + hp;
		const double n = std::floor(shifted / step);
		out[i] = d[i] - n * step;
	}
	return out;
}

} // namespace

bool refuseLockedAcrossOtherPlane(const Eigen::Vector3d& p0, Eigen::Vector3d& p1,
								  SymPlaneLock L, const Eigen::Vector3d& period,
								  bool peAsMirror) {
	if (!peAsMirror)
		return false;
	// Unfolded landing: p0 + wrap(p1-p0). Raw storage can hop 0.0007→0.9999 without a
	// raw sign flip about 0 or L; the unfold still sees the true cross of the cut.
	const Eigen::Vector3d p1u = p0 + wrapDeltaOrtho(p1 - p0, period);
	const Eigen::Vector3d p1in = p1;
	auto refuseCuts = [&](int b, const double* cuts, int nCuts) {
		for (int ci = 0; ci < nCuts; ++ci) {
			const double cut = cuts[ci];
			const double s0 = p0[b] - cut;
			const double s1 = p1u[b] - cut;
			// Cross or land-from-off-plane. Already on plane (s0==0) and staying/leaving
			// is not a free-straddle creation via this refuse (locks handle section verts).
			const bool cross = (s0 != 0.0 && s1 != 0.0 && s0 * s1 < 0.0);
			const bool land = (s0 != 0.0 && s1 == 0.0);
			if (!cross && !land)
				continue;
			// Refuse: keep old b; do not snap onto the cut (mirror twins co-locate).
			p1[b] = p0[b];
			return;
		}
	};
	if (!L) {
		// Free: no crossing any pe {0,L} or centre mirror {c} on any axis.
		for (int b = 0; b < 3; ++b) {
			const double cuts[3] = {0.0, period[b], 0.5 * period[b]};
			refuseCuts(b, cuts, 3);
		}
		return p1 != p1in;
	}
	for (int a = 0; a < 3; ++a) {
		const bool peA = (L & static_cast<SymPlaneLock>(kSymLockPx << a)) != 0;
		const bool miA = (L & static_cast<SymPlaneLock>(kSymLockCx << a)) != 0;
		if (!peA && !miA)
			continue;
		for (int b = 0; b < 3; ++b) {
			if (b == a)
				continue;
			// pe@A forbids other-axis pe {0,L} and mi {c}; mi@A forbids the same set.
			const double cuts[3] = {0.0, period[b], 0.5 * period[b]};
			refuseCuts(b, cuts, 3);
		}
	}
	return p1 != p1in;
}

int countInPlaneLockedFaces(const PeriodicTriMesh& mesh,
							const std::vector<SymPlaneLock>& locks) {
	if (locks.size() != mesh.n_vertices())
		return -1;
	const SymPlaneLock planeBits = static_cast<SymPlaneLock>(
		kSymLockCx | kSymLockCy | kSymLockCz | kSymLockPx | kSymLockPy | kSymLockPz);
	int n = 0;
	for (auto fh : mesh.faces()) {
		if (mesh.status(fh).deleted())
			continue;
		SymPlaneLock share = planeBits;
		for (auto fv = mesh.cfv_iter(fh); fv.is_valid(); ++fv) {
			const std::size_t i = static_cast<std::size_t>(fv->idx());
			share = static_cast<SymPlaneLock>(share & locks[i]);
		}
		if (share)
			++n;
	}
	return n;
}

// ── delaunayRemesh (strictly following the minsurf procedure) ──

bool delaunayRemesh(PeriodicTriMesh& mesh, const RemeshOptions& opts, std::vector<SymPlaneLock>* outLocks) {
	mesh.request_vertex_status();
	mesh.request_edge_status();
	mesh.request_halfedge_status();
	mesh.request_face_status();

	const std::string dumpDir =
		!opts.failureDumpDir.empty()
			? opts.failureDumpDir
			: (!opts.debugOutputDir.empty() ? opts.debugOutputDir : std::string("."));
	const double maxFrac = opts.maxEuclideanEdgeFracOfMinPeriod;
	auto checkAfter = [&](const PeriodicTriMesh& before, const std::string& tag) -> bool {
		return PeriodicTriMesh::validateEuclideanEdgesOrDump(mesh, before, tag, dumpDir, maxFrac);
	};

	{
		PeriodicTriMesh before = mesh;
		periodShift(mesh);
		if (!checkAfter(before, "remesh_input_shift"))
			return false;
	}

	if (opts.innerIter <= 0)
		return true;

	double flatLen = opts.targetLength;
	if (flatLen < 0)
		flatLen = estimateAvgEdgeLength(mesh);
	double minLen = opts.minLength;
	if (minLen < 0 || minLen > flatLen)
		minLen = flatLen / 4.0;

	// Scale-normalize the dimensionless adaptiveEps so eps matches curvature (1/length).
	const double minHalfPeriod = 0.5 * mesh.minLatticeLength();
	const double adaptEpsDimless = (opts.adaptiveEps > 0) ? (1.0 / opts.adaptiveEps) : 0.0;
	const double adaptEps =
		(adaptEpsDimless > 0.0 && minHalfPeriod > 1e-30) ? (adaptEpsDimless / minHalfPeriod) : 0.0;
	const bool useAdaptive = (adaptEps > 0.0);

	// Target edge length per edge (adaptive or global). Unclamped formula matches minsurf /
	// pre-scale remesh; split/collapse already gate on minLen.
	auto edgeTargetLen = [&](EH eh) -> double {
		if (useAdaptive)
			return adaptiveTargetLength(mesh, eh, flatLen, adaptEps);
		return flatLen;
	};

	const bool dbg = !opts.debugOutputDir.empty();

	RemeshOptions remeshCfg = opts;
	applyRemeshSymmetryFlags(remeshCfg);
	const bool lockPlanes = remeshCfg.lockOrthoSymPlanes;
	const bool cubic = remeshCfg.orthoSymMode != 0;
	const Eigen::Vector3d c = cellCenter(mesh);
	const Eigen::Vector3d period = cellPeriod(mesh);

	// Optional near-zero face stage dump (XTPMS_DUMP_DEG_STAGES=1). Diagnostics only.
	const bool dumpDeg = (std::getenv("XTPMS_DUMP_DEG_STAGES") != nullptr);
	const char* dumpDegDirEnv = std::getenv("XTPMS_DUMP_DEG_DIR");
	const std::string dumpDegDir =
		dumpDegDirEnv ? std::string(dumpDegDirEnv)
					  : (!opts.debugOutputDir.empty() ? opts.debugOutputDir : dumpDir);
	double dumpDegMin = 1e-4 * flatLen * flatLen;
	if (const char* ma = std::getenv("XTPMS_DUMP_DEG_MINAREA")) {
		const double v = std::atof(ma);
		if (v > 0)
			dumpDegMin = v;
	}
	auto dumpDegStage = [&](const std::string& tag) {
		if (!dumpDeg)
			return;
		int nSmall = 0, nBoundaryEdges = 0;
		for (auto eh : mesh.edges())
			if (mesh.is_boundary(eh))
				++nBoundaryEdges;
		struct Hit {
			int fi;
			double area;
			Eigen::Vector3d cent;
			Eigen::Vector3d p[3];
			double lens[3];
			std::string tags;
		};
		std::vector<Hit> hits;
		hits.reserve(16);
		for (auto fh : mesh.faces()) {
			if (mesh.status(fh).deleted())
				continue;
			int idx[3], k = 0;
			Eigen::Vector3d p[3];
			for (auto fv = mesh.cfv_iter(fh); fv.is_valid() && k < 3; ++fv) {
				idx[k] = fv->idx();
				p[k] = toEig(mesh.point(*fv));
				++k;
			}
			if (k < 3)
				continue;
			Eigen::Vector3d e1 = toEig(mesh.wrapVector(toOM(p[1]) - toOM(p[0])));
			Eigen::Vector3d e2 = toEig(mesh.wrapVector(toOM(p[2]) - toOM(p[0])));
			const double area = 0.5 * e1.cross(e2).norm();
			if (!(area < dumpDegMin))
				continue;
			++nSmall;
			if (static_cast<int>(hits.size()) >= 12)
				continue;
			Hit h;
			h.fi = fh.idx();
			h.area = area;
			h.cent = (p[0] + p[1] + p[2]) / 3.0;
			h.p[0] = p[0];
			h.p[1] = p[1];
			h.p[2] = p[2];
			h.lens[0] = (p[1] - p[0]).norm();
			h.lens[1] = (p[2] - p[1]).norm();
			h.lens[2] = (p[0] - p[2]).norm();
			auto oneTag = [&](const Eigen::Vector3d& q) {
				std::string t;
				for (int ax = 0; ax < 3; ++ax) {
					if (std::abs(q[ax] - c[ax]) <= 2e-3)
						t += " m" + std::to_string(ax);
					if (std::abs(q[ax]) <= 2e-3 || std::abs(q[ax] - period[ax]) <= 2e-3)
						t += " p" + std::to_string(ax);
				}
				if (std::abs(q[0] - q[1]) <= 2e-3)
					t += " dxy";
				if (std::abs(q[1] - q[2]) <= 2e-3)
					t += " dyz";
				if (std::abs(q[0] - q[2]) <= 2e-3)
					t += " dxz";
				if (std::abs((q[0] - c[0]) + (q[1] - c[1])) <= 2e-3)
					t += " dxyo";
				if (std::abs((q[1] - c[1]) + (q[2] - c[2])) <= 2e-3)
					t += " dyzo";
				if (std::abs((q[0] - c[0]) + (q[2] - c[2])) <= 2e-3)
					t += " dxzo";
				return t;
			};
			h.tags = oneTag(p[0]) + " |" + oneTag(p[1]) + " |" + oneTag(p[2]);
			hits.push_back(h);
		}
		std::ofstream os(dumpDegDir + "/deg_stages.txt", std::ios::app);
		os << std::setprecision(10);
		os << "\n## stage=" << tag << " nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
		   << " bnd=" << nBoundaryEdges << " below=" << nSmall << " thresh=" << dumpDegMin
		   << "\n";
		for (const auto& h : hits) {
			os << "  f" << h.fi << " area=" << h.area << " cent=(" << h.cent[0] << ","
			   << h.cent[1] << "," << h.cent[2] << ") tags=" << h.tags << " lens=("
			   << h.lens[0] << "," << h.lens[1] << "," << h.lens[2] << ")\n";
			for (int i = 0; i < 3; ++i)
				os << "    p" << i << "=(" << h.p[i][0] << "," << h.p[i][1] << "," << h.p[i][2]
				   << ")\n";
		}
		std::cerr << "[deg-stage] " << tag << " below=" << nSmall << "\n";
	};
	OpenMesh::VPropHandleT<SymPlaneLock> lockProp;
	int nLocked = 0;
	// Prefer caller locks when sized to nv (ADC retags from coordinates before remesh /
	// rebuild). For Cubic, OR eps tags so diagonal images still get locked. Empty /
	// mismatched → pure coordinate tag (no cross-iteration exportRemeshLocks).
	const bool useInherited =
		lockPlanes && opts.inheritedSymLocks.size() == mesh.n_vertices();
	if (lockPlanes) {
		mesh.add_property(lockProp, "v:symPlaneLock");
		for (auto vi = mesh.vertices_begin(); vi != mesh.vertices_end(); ++vi) {
			SymPlaneLock L = 0;
			const Eigen::Vector3d p = toEig(mesh.point(*vi));
			if (useInherited) {
				L = opts.inheritedSymLocks[static_cast<std::size_t>(vi->idx())];
				if (cubic)
					L = static_cast<SymPlaneLock>(
						L | tagVertPlanes(p, c, period, opts.symPlaneTagEps, true));
			} else {
				L = tagVertPlanes(p, c, period, opts.symPlaneTagEps, cubic);
			}
			mesh.property(lockProp, *vi) = L;
			if (L)
				++nLocked;
		}
		std::cerr << "[remesh] sym-plane lock: tagged " << nLocked << "/" << mesh.n_vertices()
				  << " verts (mode=" << remeshCfg.orthoSymMode
				  << (useInherited ? " inherited" : " eps") << ")\n";
	}
	auto getLock = [&](VH vh) -> SymPlaneLock {
		if (!lockPlanes || !vh.is_valid() || mesh.status(vh).deleted())
			return 0;
		return mesh.property(lockProp, vh);
	};
	auto dbgSave = [&](const std::string& tag) {
		if (!dbg)
			return;
		mesh.saveUnitCell(opts.debugOutputDir + "/remesh_" + tag + ".obj");
		if (lockPlanes) {
			std::ofstream lk(opts.debugOutputDir + "/remesh_" + tag + "_locks.txt");
			lk << "# SymPlaneLock nv=" << mesh.n_vertices() << " tag=" << tag << "\n";
			for (auto vi = mesh.vertices_begin(); vi != mesh.vertices_end(); ++vi) {
				if (mesh.status(*vi).deleted())
					lk << "0\n";
				else
					lk << static_cast<unsigned>(getLock(*vi)) << "\n";
			}
		}
	};
	auto setLock = [&](VH vh, SymPlaneLock L) {
		if (!lockPlanes || !vh.is_valid())
			return;
		mesh.property(lockProp, vh) = L;
	};
	auto projectVH = [&](VH vh) {
		if (!lockPlanes || !vh.is_valid() || mesh.status(vh).deleted())
			return;
		const SymPlaneLock L = mesh.property(lockProp, vh);
		if (!L)
			return;
		Eigen::Vector3d p = toEig(mesh.point(vh));
		projectVertPlanes(p, L, c, period);
		mesh.set_point(vh, toOM(p));
	};
	auto projectAllLocked = [&]() {
		if (!lockPlanes)
			return;
		for (auto vi = mesh.vertices_begin(); vi != mesh.vertices_end(); ++vi)
			projectVH(*vi);
	};
	// Lock bit for centre-axis / diagonal plane `pl` used by edgeCrosses*.
	auto axisLockBit = [](int ax) -> SymPlaneLock {
		return static_cast<SymPlaneLock>(kSymLockCx << ax);
	};
	auto diagLockBit = [](int pl) -> SymPlaneLock {
		const SymPlaneLock bits[4] = {kSymLockXY, kSymLockYZ, kSymLockXYopp, kSymLockYZopp};
		return bits[pl];
	};
	// An endpoint locked to plane P lies on P by construction — that edge does not cross P.
	auto endpointLockedTo = [&](VH va, VH vb, SymPlaneLock bit) -> bool {
		return (getLock(va) & bit) != 0 || (getLock(vb) & bit) != 0;
	};
	// Periodic short segment a→a+wrap(b−a) strictly straddles centre mirror `ax`?
	auto edgeCrossesAxis = [&](VH va, VH vb, int ax) -> bool {
		if (endpointLockedTo(va, vb, axisLockBit(ax)))
			return false;
		const Eigen::Vector3d a = toEig(mesh.point(va));
		const Eigen::Vector3d b = toEig(mesh.point(vb));
		const Eigen::Vector3d bw = a + toEig(mesh.wrapVector(toOM(b) - toOM(a)));
		const double da = a[ax] - c[ax], db = bw[ax] - c[ax];
		if (std::abs(da) <= opts.symPlaneTagEps || std::abs(db) <= opts.symPlaneTagEps)
			return false;
		return da * db < 0.0;
	};
	auto edgeCrossesDiag = [&](VH va, VH vb, int pl) -> bool {
		if (!cubic)
			return false;
		if (endpointLockedTo(va, vb, diagLockBit(pl)))
			return false;
		const Eigen::Vector3d a = toEig(mesh.point(va));
		const Eigen::Vector3d b = toEig(mesh.point(vb));
		const Eigen::Vector3d bw = a + toEig(mesh.wrapVector(toOM(b) - toOM(a)));
		// pl 0,1: equal diags x=y / y=z (rebuild FD). pl 2,3: opposite-sign orbits.
		double da = 0.0, db = 0.0;
		if (pl == 0) {
			da = a[1] - a[0];
			db = bw[1] - bw[0];
		} else if (pl == 1) {
			da = a[2] - a[1];
			db = bw[2] - bw[1];
		} else if (pl == 2) {
			da = (a[0] - c[0]) + (a[1] - c[1]);
			db = (bw[0] - c[0]) + (bw[1] - c[1]);
		} else {
			da = (a[1] - c[1]) + (a[2] - c[2]);
			db = (bw[1] - c[1]) + (bw[2] - c[2]);
		}
		if (std::abs(da) <= opts.symPlaneTagEps || std::abs(db) <= opts.symPlaneTagEps)
			return false;
		return da * db < 0.0;
	};
	// Period face 0/L: strict opposite sides; endpoint already on that pe → not a cross.
	auto edgeCrossesPeriod = [&](VH va, VH vb, int ax) -> bool {
		const SymPlaneLock pBit = static_cast<SymPlaneLock>(kSymLockPx << ax);
		if (endpointLockedTo(va, vb, pBit))
			return false;
		const Eigen::Vector3d a = toEig(mesh.point(va));
		const Eigen::Vector3d b = toEig(mesh.point(vb));
		const Eigen::Vector3d bw = a + toEig(mesh.wrapVector(toOM(b) - toOM(a)));
		const double a0 = a[ax], a1 = bw[ax];
		auto straddles = [&](double cut) {
			const double da = a0 - cut, db = a1 - cut;
			if (!(da * db < 0.0))
				return false;
			const double t = da / (da - db);
			return t > 1e-8 && t < 1.0 - 1e-8;
		};
		return straddles(0.0) || straddles(period[ax]);
	};
	auto edgeWouldCross = [&](VH va, VH vb) -> bool {
		if (!lockPlanes)
			return false;
		for (int ax = 0; ax < 3; ++ax)
			if (edgeCrossesAxis(va, vb, ax))
				return true;
		for (int ax = 0; ax < 3; ++ax)
			if (edgeCrossesPeriod(va, vb, ax))
				return true;
		for (int pl = 0; pl < 4; ++pl)
			if (edgeCrossesDiag(va, vb, pl))
				return true;
		return false;
	};
	// Planes a free vertex must not cross: union of locks on its 1-ring (locked neighbours).
	auto neighborMirrorMask = [&](VH vh) -> SymPlaneLock {
		SymPlaneLock m = 0;
		for (auto voh = mesh.cvoh_iter(vh); voh.is_valid(); ++voh)
			m = static_cast<SymPlaneLock>(m | getLock(mesh.to_vertex_handle(*voh)));
		// Centre mirrors / diagonals always. Under Eighth (pe ≡ mirror) also pe locks.
		SymPlaneLock keep =
			static_cast<SymPlaneLock>(kSymLockCx | kSymLockCy | kSymLockCz | kSymLockXY |
									 kSymLockYZ | kSymLockXZ | kSymLockXYopp | kSymLockYZopp |
									 kSymLockXZopp);
		if (!cubic)
			keep = static_cast<SymPlaneLock>(keep | kSymLockPx | kSymLockPy | kSymLockPz);
		return static_cast<SymPlaneLock>(m & keep);
	};
	// Keep free verts on their side of neighbour-locked mirrors (clamp update, no snap-to-plane).
	// Sign test uses unfolded p0+wrap(p1-p0) so a 0/L wrap hop is not a blind spot.
	auto clampFreeVertToNeighborMirrors = [&](VH vh, const Eigen::Vector3d& p0,
											  Eigen::Vector3d& p1) {
		if (getLock(vh) != 0)
			return;
		const SymPlaneLock m = neighborMirrorMask(vh);
		if (!m)
			return;
		const Eigen::Vector3d p1u = p0 + toEig(mesh.wrapVector(toOM(p1) - toOM(p0)));
		for (int ax = 0; ax < 3; ++ax) {
			if (m & axisLockBit(ax)) {
				const double s0 = p0[ax] - c[ax];
				const double s1 = p1u[ax] - c[ax];
				if (s0 * s1 < 0.0)
					p1[ax] = p0[ax]; // refuse the crossing component; stay on same side
			}
			// Eighth: neighbour pe lock ⇒ free must not cross that pe face at 0 or L.
			const SymPlaneLock pBit = static_cast<SymPlaneLock>(kSymLockPx << ax);
			if (!cubic && (m & pBit)) {
				for (double cut : {0.0, period[ax]}) {
					const double s0 = p0[ax] - cut;
					const double s1 = p1u[ax] - cut;
					if (s0 != 0.0 && s1 != 0.0 && s0 * s1 < 0.0)
						p1[ax] = p0[ax];
				}
			}
		}
		auto clampDiag = [&](SymPlaneLock bit, int i, int j, bool opp) {
			if (!(m & bit))
				return;
			const double s0 =
				opp ? ((p0[i] - c[i]) + (p0[j] - c[j])) : (p0[j] - p0[i]);
			const double s1 =
				opp ? ((p1u[i] - c[i]) + (p1u[j] - c[j])) : (p1u[j] - p1u[i]);
			if (!(s0 * s1 < 0.0))
				return;
			// Zero the in-plane motion that flips the signed diag distance.
			if (opp) {
				// Keep (p_i-c_i)+(p_j-c_j) = s0: restore the sum, leave difference.
				const double sum = s0;
				const double diff = (p1[i] - c[i]) - (p1[j] - c[j]);
				p1[i] = c[i] + 0.5 * (sum + diff);
				p1[j] = c[j] + 0.5 * (sum - diff);
			} else {
				const double sum = p1[i] + p1[j];
				// Keep p_j - p_i = s0.
				p1[i] = 0.5 * (sum - s0);
				p1[j] = 0.5 * (sum + s0);
			}
		};
		clampDiag(kSymLockXY, 0, 1, false);
		clampDiag(kSymLockYZ, 1, 2, false);
		clampDiag(kSymLockXZ, 0, 2, false);
		clampDiag(kSymLockXYopp, 0, 1, true);
		clampDiag(kSymLockYZopp, 1, 2, true);
		clampDiag(kSymLockXZopp, 0, 2, true);
	};
	// Split remaining mirror/diagonal straddlers and lock the cut vertex.
	auto splitCrossingEdges = [&]() {
		if (!lockPlanes)
			return;
		std::vector<EH> bad;
		for (auto e = mesh.edges_begin(); e != mesh.edges_end(); ++e) {
			HH he = mesh.halfedge_handle(*e, 0);
			if (edgeWouldCross(mesh.from_vertex_handle(he), mesh.to_vertex_handle(he)))
				bad.push_back(*e);
		}
		for (EH eh : bad) {
			if (!eh.is_valid() || mesh.status(eh).deleted())
				continue;
			HH he = mesh.halfedge_handle(eh, 0);
			VH va = mesh.from_vertex_handle(he);
			VH vb = mesh.to_vertex_handle(he);
			const Eigen::Vector3d a = toEig(mesh.point(va));
			const Eigen::Vector3d b = toEig(mesh.point(vb));
			const Eigen::Vector3d bw = a + toEig(mesh.wrapVector(toOM(b) - toOM(a)));
			SymPlaneLock Lnew = 0;
			Eigen::Vector3d q = a;
			double bestT = 0.5;
			bool found = false;
			auto consider = [&](double da, double db, double tSnapAxis,
							   const Eigen::Vector3d& qCand, SymPlaneLock Lcand) {
				if (!(da * db < 0.0))
					return;
				const double t = da / (da - db);
				if (!found || std::abs(t - 0.5) < std::abs(bestT - 0.5)) {
					bestT = t;
					q = qCand;
					Lnew = Lcand;
					found = true;
					(void)tSnapAxis;
				}
			};
			for (int ax = 0; ax < 3; ++ax) {
				if (endpointLockedTo(va, vb, axisLockBit(ax)))
					continue;
				const double da = a[ax] - c[ax], db = bw[ax] - c[ax];
				if (!(da * db < 0.0))
					continue;
				const double t = da / (da - db);
				Eigen::Vector3d qc = a + t * (bw - a);
				qc[ax] = c[ax];
				consider(da, db, t, qc, axisLockBit(ax));
			}
			// Period faces 0/L (same bit as pe lock). Endpoint already on pe → skip.
			for (int ax = 0; ax < 3; ++ax) {
				const SymPlaneLock pBit =
					static_cast<SymPlaneLock>(kSymLockPx << ax);
				if (endpointLockedTo(va, vb, pBit))
					continue;
				const double a0 = a[ax], a1 = bw[ax];
				auto tryCut = [&](double cut) {
					const double da = a0 - cut, db = a1 - cut;
					if (!(da * db < 0.0))
						return;
					const double t = da / (da - db);
					if (t <= 1e-8 || t >= 1.0 - 1e-8)
						return;
					Eigen::Vector3d qc = a + t * (bw - a);
					qc[ax] = cut;
					consider(da, db, t, qc, pBit);
				};
				tryCut(0.0);
				tryCut(period[ax]);
			}
			// Signed Oh diagonal splits (eq + opposite). Prefer axis cuts when both apply.
			if (cubic) {
				struct DiagCut {
					int i, j;
					bool opp;
					SymPlaneLock bit;
				};
				const DiagCut diags[] = {{0, 1, false, kSymLockXY},
										{1, 2, false, kSymLockYZ},
										{0, 1, true, kSymLockXYopp},
										{1, 2, true, kSymLockYZopp}};
				for (const auto& d : diags) {
					if (endpointLockedTo(va, vb, d.bit))
						continue;
					const double da =
						d.opp ? ((a[d.i] - c[d.i]) + (a[d.j] - c[d.j]))
							  : (a[d.j] - a[d.i]);
					const double db =
						d.opp ? ((bw[d.i] - c[d.i]) + (bw[d.j] - c[d.j]))
							  : (bw[d.j] - bw[d.i]);
					if (!(da * db < 0.0))
						continue;
					const double t = da / (da - db);
					// Skip near-endpoint hits — leave those to rebuild SH / snap.
					if (t <= 1e-4 || t >= 1.0 - 1e-4)
						continue;
					Eigen::Vector3d qc = a + t * (bw - a);
					if (d.opp) {
						const double mi = qc[d.i] - c[d.i], mj = qc[d.j] - c[d.j];
						const double tt = 0.5 * (mi - mj);
						qc[d.i] = c[d.i] + tt;
						qc[d.j] = c[d.j] - tt;
					} else {
						const double m = 0.5 * (qc[d.i] + qc[d.j]);
						qc[d.i] = m;
						qc[d.j] = m;
					}
					consider(da, db, t, qc, d.bit);
				}
			}
			if (!found)
				continue;
			// Keep shared endpoint locks (e.g. pe on a period face) and OR the cut plane.
			Lnew = static_cast<SymPlaneLock>(Lnew | (getLock(va) & getLock(vb)));
			projectVertPlanes(q, Lnew, c, period);
			VH nv = mesh.split(eh, toOM(q));
			setLock(nv, Lnew);
			projectVH(nv);
		}
		mesh.garbage_collection();
		projectAllLocked();
	};
	// Tangential smooth update: zero normals to locked planes; corners get zero update.
	auto restrictUpdate = [&](VH vh, Vec3d& d) {
		if (!lockPlanes)
			return;
		const SymPlaneLock L = getLock(vh);
		if (!L)
			return;
		if (classifySymVert(L) == SymVertClass::Corner) {
			d = Vec3d(0, 0, 0);
			return;
		}
		for (int a = 0; a < 3; ++a) {
			if (L & static_cast<SymPlaneLock>((kSymLockCx << a) | (kSymLockPx << a)))
				d[a] = 0;
		}
		auto eq = [&](int i, int j) {
			const double t = 0.5 * (d[i] + d[j]);
			d[i] = t;
			d[j] = t;
		};
		auto opp = [&](int i, int j) {
			const double t = 0.5 * (d[i] - d[j]);
			d[i] = t;
			d[j] = -t;
		};
		if (L & kSymLockXY)
			eq(0, 1);
		if (L & kSymLockXYopp)
			opp(0, 1);
		if (L & kSymLockYZ)
			eq(1, 2);
		if (L & kSymLockYZopp)
			opp(1, 2);
		if (L & kSymLockXZ)
			eq(0, 2);
		if (L & kSymLockXZopp)
			opp(0, 2);
		if (classifySymVert(L) == SymVertClass::Curve) {
			// Two hard constraints already applied via axis/diag locks; residual is 1-D.
		}
	};

	dbgSave("0_input");
	dumpDegStage("0_input");

	for (int outer = 0; outer < opts.outerIter; ++outer) {
		const std::string outerTag = "remesh_o" + std::to_string(outer);

		// ── Phase 1: split long edges + collapse short edges ──
		{
			PeriodicTriMesh beforeSplit = mesh;
			// Split (single pass, iterate over snapshot)
			std::vector<EH> toSplit;
			for (auto e = mesh.edges_begin(); e != mesh.edges_end(); ++e) {
				double len = periodEdgeLength(mesh, *e);
				double tgt = edgeTargetLen(*e);
				if (len > tgt * opts.splitRatio && len > minLen)
					toSplit.push_back(*e);
			}
			for (EH eh : toSplit) {
				if (!eh.is_valid() || mesh.status(eh).deleted())
					continue;
				HH he = mesh.halfedge_handle(eh, 0);
				VH v0 = mesh.from_vertex_handle(he);
				VH v1 = mesh.to_vertex_handle(he);
				const SymPlaneLock L0 = getLock(v0), L1 = getLock(v1);
				Vec3d mid = periodMidpoint(mesh, he);
				if (lockPlanes) {
					// Mid inherits shared endpoint locks. Crossing cuts belong in
					// splitCrossingEdges — skip long-split when the edge would cross.
					if (edgeWouldCross(v0, v1)) {
						if (std::getenv("XTPMS_TRACE_LOCK_SPLIT")) {
							std::cerr << "[lock-split] long-split SKIP cross v" << v0.idx()
									  << "-v" << v1.idx() << " → splitCrossingEdges\n";
						}
						continue;
					}
					const SymPlaneLock Lshare = static_cast<SymPlaneLock>(L0 & L1);
					Eigen::Vector3d pm = toEig(mid);
					projectVertPlanes(pm, Lshare, c, period);
					mid = toOM(pm);
					VH nv = mesh.split(eh, mid);
					setLock(nv, Lshare);
					projectVH(nv);
				} else {
					mesh.split(eh, mid);
				}
			}
			mesh.garbage_collection();
			projectAllLocked();
			dumpDegStage(outerTag + "_after_long_split_proj");
			splitCrossingEdges();
			dumpDegStage(outerTag + "_after_splitCrossing");
			if (!checkAfter(beforeSplit, outerTag + "_split"))
				return false;
			dbgSave("1_after_split");

			PeriodicTriMesh beforeCollapse = mesh;
			// Collapse (single pass)
			std::vector<EH> toCollapse;
			for (auto e = mesh.edges_begin(); e != mesh.edges_end(); ++e) {
				if (mesh.status(*e).deleted())
					continue;
				double len = periodEdgeLength(mesh, *e);
				double tgt = edgeTargetLen(*e);
				if (len < tgt * opts.collapseRatio)
					toCollapse.push_back(*e);
			}
			// Split threshold (used to check whether collapse would produce overly long edges)
			double lmax = flatLen * opts.splitRatio;
			int collapsed = 0;
			for (EH eh : toCollapse) {
				if (!eh.is_valid() || mesh.status(eh).deleted())
					continue;
				HH he = mesh.halfedge_handle(eh, 0);
				if (!mesh.is_collapse_ok(he))
					continue;
				VH vTo = mesh.to_vertex_handle(he);
				VH vFrom = mesh.from_vertex_handle(he);
				SymPlaneLock Lkeep = 0;
				bool freezeAtTo = false;
				if (lockPlanes) {
					if (!featureCollapseLocks(getLock(vFrom), getLock(vTo), Lkeep, freezeAtTo))
						continue;
				}
				Vec3d mid = freezeAtTo ? mesh.point(vTo) : periodMidpoint(mesh, he);
				if (lockPlanes && !freezeAtTo) {
					Eigen::Vector3d pm = toEig(mid);
					projectVertPlanes(pm, Lkeep, c, period);
					mid = toOM(pm);
				}
				double heLen = periodEdgeLength(mesh, eh);
				// Aligned with minsurf: collapse should not produce neighbor edges longer than lmax
				// The merged vertex inherits both endpoints' 1-rings, so both are measured from
				// mid. If the longest one exceeds lmax, and the current edge is not extremely
				// short (> 5% minLen), skip
				{
					VH vKeep = vTo;
					VH vRemove = vFrom;
					double rmax = 0;
					const VH ends[2] = {vKeep, vRemove};
					for (int s = 0; s < 2; ++s) {
						const VH other = ends[1 - s];
						for (auto voh = mesh.cvoh_iter(ends[s]); voh.is_valid(); ++voh) {
							VH nb = mesh.to_vertex_handle(*voh);
							if (nb == other)
								continue;
							double d = mesh.wrapVector(mesh.point(nb) - mid).norm();
							rmax = std::max(rmax, d);
						}
					}
					if (rmax > lmax && heLen > 0.05 * minLen)
						continue;
				}
				if (!shouldCollapse(mesh, he, mid))
					continue;
				// Link guard: a regular interior edge has exactly two common neighbours,
				// one opposite vertex in each incident triangle. Only more than two
				// indicates an extra shared link that would create duplicate faces.
				{
					std::set<int> nFrom, nTo;
					for (auto voh = mesh.cvoh_iter(vFrom); voh.is_valid(); ++voh)
						nFrom.insert(mesh.to_vertex_handle(*voh).idx());
					for (auto voh = mesh.cvoh_iter(vTo); voh.is_valid(); ++voh)
						nTo.insert(mesh.to_vertex_handle(*voh).idx());
					int common = 0;
					for (int id : nFrom)
						if (nTo.count(id))
							++common;
					if (common > 2)
						continue;
				}
				mesh.collapse(he);
				mesh.set_point(vTo, mid);
				setLock(vTo, Lkeep);
				projectVH(vTo);
				++collapsed;
			}
			mesh.garbage_collection();
			projectAllLocked();
			dumpDegStage(outerTag + "_after_collapse_proj");
			// Collapse onto locked mirrors can leave opposite-winding digons (dup faces).
			mesh.removeDuplicateFaces();
			mesh.removeDegenerateFaces(1e-12);
			dumpDegStage(outerTag + "_after_collapse_scrub");
			splitCrossingEdges();
			dumpDegStage(outerTag + "_after_collapse_splitCrossing");
			if (!checkAfter(beforeCollapse, outerTag + "_collapse"))
				return false;
			dbgSave("2_after_collapse");
		}

		// ── Phase 2: fixDelaunay ──
		auto flipDelaunay = [&]() {
			std::queue<int> q;
			const std::size_t ne = mesh.n_edges();
			std::vector<bool> inQ(ne, true);
			for (std::size_t i = 0; i < ne; ++i)
				q.push(static_cast<int>(i));
			int maxFlips = static_cast<int>(mesh.n_vertices()) * 100;
			int flips = 0;
			while (!q.empty() && flips < maxFlips) {
				int eid = q.front();
				q.pop();
				if (static_cast<std::size_t>(eid) >= mesh.n_edges())
					continue;
				inQ[static_cast<std::size_t>(eid)] = false;
				EH eh(eid);
				if (!eh.is_valid() || mesh.status(eh).deleted())
					continue;
				if (mesh.is_boundary(eh))
					continue;
				if (!isDelaunay(mesh, eh)) {
					if (!mesh.is_flip_ok(eh))
						continue;
					HH h0 = mesh.halfedge_handle(eh, 0);
					HH h1 = mesh.halfedge_handle(eh, 1);
					// Skip flips that would introduce a periodic mirror-straddling edge.
					VH vOpp0 = mesh.to_vertex_handle(mesh.next_halfedge_handle(h0));
					VH vOpp1 = mesh.to_vertex_handle(mesh.next_halfedge_handle(h1));
					if (edgeWouldCross(vOpp0, vOpp1))
						continue;
					// Skip flips that would create an in-plane face (3 verts share pe/mi).
					if (lockPlanes) {
						VH va = mesh.from_vertex_handle(h0);
						VH vb = mesh.to_vertex_handle(h0);
						const SymPlaneLock planeBits = static_cast<SymPlaneLock>(
							kSymLockCx | kSymLockCy | kSymLockCz | kSymLockPx | kSymLockPy |
							kSymLockPz);
						auto faceShare = [&](VH x, VH y, VH z) {
							return static_cast<SymPlaneLock>(getLock(x) & getLock(y) &
															 getLock(z) & planeBits);
						};
						// After flip: faces (va,vOpp0,vOpp1) and (vb,vOpp0,vOpp1).
						if (faceShare(va, vOpp0, vOpp1) || faceShare(vb, vOpp0, vOpp1)) {
							if (std::getenv("XTPMS_TRACE_LOCK_SPLIT"))
								std::cerr << "[lock-split] flip SKIP in-plane face e" << eid
										  << "\n";
							continue;
						}
					}
					// Skip flips whose new edge is tiny (e.g. two nearly-coincident
					// mirror-locked verts) — that yields a digon / near-zero face.
					{
						const Vec3d p0 = mesh.point(vOpp0);
						const Vec3d d = mesh.wrapVector(mesh.point(vOpp1) - p0);
						if (d.norm() < 0.05 * minLen)
							continue;
					}
					int nb[4] = {mesh.edge_handle(mesh.next_halfedge_handle(h0)).idx(),
								 mesh.edge_handle(mesh.prev_halfedge_handle(h0)).idx(),
								 mesh.edge_handle(mesh.next_halfedge_handle(h1)).idx(),
								 mesh.edge_handle(mesh.prev_halfedge_handle(h1)).idx()};
					mesh.flip(eh);
					++flips;
					for (int n : nb) {
						if (n >= 0 && static_cast<std::size_t>(n) < mesh.n_edges() &&
							!inQ[static_cast<std::size_t>(n)]) {
							inQ[static_cast<std::size_t>(n)] = true;
							q.push(n);
						}
					}
				}
			}
		};

		{
			PeriodicTriMesh beforeFlip = mesh;
			flipDelaunay();
			dumpDegStage(outerTag + "_after_flip0");
			if (!checkAfter(beforeFlip, outerTag + "_flip0"))
				return false;
			dbgSave("3_after_flip");
		}

		// ── Phase 3: smooth + flip ──
		for (int inner = 0; inner < opts.innerIter; ++inner) {
			PeriodicTriMesh beforeSmooth = mesh;
			const std::size_t nv = mesh.n_vertices();
			std::vector<Vec3d> newPos(nv);

			for (auto vi = mesh.vertices_begin(); vi != mesh.vertices_end(); ++vi) {
				VH vh = *vi;
				newPos[static_cast<std::size_t>(vh.idx())] = mesh.point(vh);
				if (mesh.is_boundary(vh))
					continue;

				Vec3d updateDir(0, 0, 0);
				double totalArea = 0;
				const Vec3d& pv = mesh.point(vh);

				for (auto voh = mesh.cvoh_iter(vh); voh.is_valid(); ++voh) {
					if (mesh.is_boundary(*voh))
						continue;
					FH fh = mesh.face_handle(*voh);
					double fArea = periodFaceArea(mesh, fh);

					// Unwrap the three face vertices to the neighborhood of pv
					auto fvi = mesh.cfv_iter(fh);
					Vec3d fp0 = pv + mesh.wrapVector(mesh.point(*fvi) - pv);
					++fvi;
					Vec3d fp1 = pv + mesh.wrapVector(mesh.point(*fvi) - pv);
					++fvi;
					Vec3d fp2 = pv + mesh.wrapVector(mesh.point(*fvi) - pv);

					Vec3d center = mesh.is_boundary(fh) ? (fp0 + fp1 + fp2) * (1.0 / 3.0)
														: circumcenter(fp0, fp1, fp2);

					updateDir += (center - pv) * static_cast<DefaultTriMesh::Scalar>(fArea);
					totalArea += fArea;
				}

				if (totalArea > 1e-15) {
					updateDir /= static_cast<DefaultTriMesh::Scalar>(totalArea);
					Vec3d n = vertexNormal(mesh, vh);
					updateDir -=
						n * static_cast<DefaultTriMesh::Scalar>(static_cast<double>(updateDir | n));
					restrictUpdate(vh, updateDir);
					Vec3d np = pv + updateDir * 0.5;
					if (lockPlanes) {
						Eigen::Vector3d e0 = toEig(pv);
						Eigen::Vector3d ep = toEig(np);
						SymPlaneLock Lv = getLock(vh);
						projectVertPlanes(ep, Lv, c, period);
						// Free verts next to a locked mirror must not be smoothed across it —
						// that creates free–free straddlers which splitCrossingEdges then
						// turns into near-zero faces on the mirror.
						clampFreeVertToNeighborMirrors(vh, e0, ep);
						// Eighth: locked verts must not cross/land on another plane (unfolded).
						if (!cubic)
							refuseLockedAcrossOtherPlane(e0, ep, Lv, period, /*peAsMirror=*/true);
						np = toOM(ep);
					}
					newPos[static_cast<std::size_t>(vh.idx())] = np;
				}
			}
			for (auto vi = mesh.vertices_begin(); vi != mesh.vertices_end(); ++vi) {
				mesh.set_point(*vi, newPos[static_cast<std::size_t>((*vi).idx())]);
			}
			projectAllLocked();
			dumpDegStage(outerTag + "_after_smooth_proj" + std::to_string(inner));
			if (dumpDeg && lockPlanes) {
				int nCross = 0, nFreeFree = 0, nLockedEnd = 0;
				for (auto e = mesh.edges_begin(); e != mesh.edges_end(); ++e) {
					HH he = mesh.halfedge_handle(*e, 0);
					VH va = mesh.from_vertex_handle(he), vb = mesh.to_vertex_handle(he);
					bool cross = false, lockedEnd = false;
					for (int ax = 0; ax < 3; ++ax) {
						const bool lockEnd = endpointLockedTo(va, vb, axisLockBit(ax));
						const Eigen::Vector3d a = toEig(mesh.point(va));
						const Eigen::Vector3d b = toEig(mesh.point(vb));
						const Eigen::Vector3d bw =
							a + toEig(mesh.wrapVector(toOM(b) - toOM(a)));
						const double da = a[ax] - c[ax], db = bw[ax] - c[ax];
						if (!(da * db < 0.0))
							continue;
						if (std::abs(da) <= opts.symPlaneTagEps ||
							std::abs(db) <= opts.symPlaneTagEps)
							continue;
						cross = true;
						if (lockEnd)
							lockedEnd = true;
					}
					if (!cross)
						continue;
					++nCross;
					if (lockedEnd)
						++nLockedEnd;
					else if (getLock(va) == 0 && getLock(vb) == 0)
						++nFreeFree;
				}
				std::cerr << "[deg-stage] " << outerTag << "_smooth" << inner
						  << " geomCrossEdges=" << nCross << " freeFree=" << nFreeFree
						  << " lockedEnd=" << nLockedEnd << "\n";
			}
			splitCrossingEdges();
			dumpDegStage(outerTag + "_after_smooth_splitCrossing" + std::to_string(inner));
			if (!checkAfter(beforeSmooth, outerTag + "_smooth" + std::to_string(inner)))
				return false;
			dbgSave("4_smooth" + std::to_string(inner));
			PeriodicTriMesh beforeInnerFlip = mesh;
			flipDelaunay();
			dumpDegStage(outerTag + "_after_inner_flip" + std::to_string(inner));
			splitCrossingEdges();
			dumpDegStage(outerTag + "_after_inner_flip_splitCrossing" + std::to_string(inner));
			if (!checkAfter(beforeInnerFlip, outerTag + "_flip" + std::to_string(inner)))
				return false;
			dbgSave("5_flip" + std::to_string(inner));
		}
		// Twin fin probe: (1) any period-mirror ±δ pairs missing pe lock;
		// (2) pe-face-restricted: both on same pe face (exact 0/L + face lock),
		// mirror about another pe, both missing that pe lock (21093/21095 class).
		if (lockPlanes && std::getenv("XTPMS_TRACE_LOCK_SPLIT")) {
			int nTwin = 0, nPeFaceTwin = 0;
			for (auto vi = mesh.vertices_begin(); vi != mesh.vertices_end(); ++vi) {
				if (mesh.status(*vi).deleted())
					continue;
				const Eigen::Vector3d p = toEig(mesh.point(*vi));
				const SymPlaneLock Li = getLock(*vi);
				for (int ax = 0; ax < 3; ++ax) {
					const double z = p[ax];
					const double delta = (z < 0.5 * period[ax]) ? z : (period[ax] - z);
					if (delta < 1e-8 || delta > 0.05)
						continue;
					if (Li & static_cast<SymPlaneLock>(kSymLockPx << ax))
						continue; // properly pe-locked on mirror axis
					for (auto vj = mesh.vertices_begin(); vj != mesh.vertices_end(); ++vj) {
						if (vj->idx() <= vi->idx() || mesh.status(*vj).deleted())
							continue;
						const Eigen::Vector3d q = toEig(mesh.point(*vj));
						const SymPlaneLock Lj = getLock(*vj);
						if (Lj & static_cast<SymPlaneLock>(kSymLockPx << ax))
							continue;
						bool same = true;
						for (int k = 0; k < 3; ++k) {
							if (k == ax)
								continue;
							if (std::abs(p[k] - q[k]) > 1e-8) {
								same = false;
								break;
							}
						}
						if (!same)
							continue;
						const double zq = q[ax];
						const double zu = (z < 0.5 * period[ax]) ? z + period[ax] : z;
						const double zv = (zq < 0.5 * period[ax]) ? zq + period[ax] : zq;
						if (std::abs(zu + zv - 2.0 * period[ax]) > 1e-5)
							continue;
						++nTwin;
						// pe-face restricted: shared pe face lock + exact on that face.
						int faceAx = -1;
						for (int f = 0; f < 3; ++f) {
							if (f == ax)
								continue;
							const SymPlaneLock fBit =
								static_cast<SymPlaneLock>(kSymLockPx << f);
							if (!((Li & fBit) && (Lj & fBit)))
								continue;
							const bool on =
								(p[f] == 0.0 || p[f] == period[f]) && (p[f] == q[f]);
							if (!on)
								continue;
							faceAx = f;
							break;
						}
						if (faceAx >= 0) {
							++nPeFaceTwin;
							if (nPeFaceTwin <= 8)
								std::cerr << "[lock-split] pe-face twin after " << outerTag
										  << " faceAx=" << faceAx << " mirAx=" << ax
										  << " v" << vi->idx() << "/v" << vj->idx()
										  << " δ=" << delta << " p=(" << p[0] << "," << p[1]
										  << "," << p[2] << ") q=(" << q[0] << "," << q[1]
										  << "," << q[2] << ") locks=0x" << std::hex << Li
										  << "/0x" << Lj << std::dec << "\n";
						} else if (nTwin <= 4) {
							std::cerr << "[lock-split] twin after " << outerTag << " ax=" << ax
									  << " v" << vi->idx() << "/v" << vj->idx() << " δ=" << delta
									  << " locks=0x" << std::hex << Li << "/0x" << Lj
									  << std::dec << "\n";
						}
						break;
					}
				}
			}
			std::cerr << "[lock-split] " << outerTag << " pe-twin-pairs≈" << nTwin
					  << " pe-face-twins≈" << nPeFaceTwin << "\n";
		}
	}

	// Remove degree-3 vertices: use edge collapse instead (is_collapse_ok guarantees manifoldness)
	// The previous "delete_vertex + add_face" approach lacked topology checks and could leave holes
	// in non-manifold neighbor configurations
	{
		PeriodicTriMesh beforeDeg3 = mesh;
		// Collect a snapshot first to avoid modifying during iteration
		std::vector<VH> deg3Verts;
		for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
			if (mesh.status(*v_it).deleted())
				continue;
			if (mesh.valence(*v_it) == 3 && !mesh.is_boundary(*v_it))
				deg3Verts.push_back(*v_it);
		}
		int collapsed = 0, skipped = 0;
		for (VH vh : deg3Verts) {
			if (!vh.is_valid() || mesh.status(vh).deleted())
				continue;
			if (mesh.valence(vh) != 3)
				continue; // may have changed due to earlier collapses
			// Find an adjacent halfedge where is_collapse_ok holds, collapse from vh (keeping the
			// opposite vertex)
			HH chosen;
			for (auto voh = mesh.cvoh_iter(vh); voh.is_valid(); ++voh) {
				if (mesh.is_collapse_ok(*voh)) {
					chosen = *voh;
					break;
				}
			}
			if (chosen.is_valid()) {
				VH vTo = mesh.to_vertex_handle(chosen);
				VH vFrom = mesh.from_vertex_handle(chosen);
				SymPlaneLock Lkeep = 0;
				bool freezeAtTo = false;
				if (lockPlanes) {
					if (!featureCollapseLocks(getLock(vFrom), getLock(vTo), Lkeep, freezeAtTo)) {
						++skipped;
						continue;
					}
				}
				Vec3d mid = freezeAtTo ? mesh.point(vTo) : periodMidpoint(mesh, chosen);
				if (lockPlanes && !freezeAtTo) {
					Eigen::Vector3d pm = toEig(mid);
					projectVertPlanes(pm, Lkeep, c, period);
					mid = toOM(pm);
				}
				mesh.collapse(chosen);
				mesh.set_point(vTo, mid);
				setLock(vTo, Lkeep);
				projectVH(vTo);
				++collapsed;
			} else {
				++skipped; // no safe collapse direction, keep the deg-3 vertex
			}
		}
		if (skipped > 0)
			std::cerr << "[remesh] deg3 removal: collapsed=" << collapsed << " skipped=" << skipped
					  << " (non-manifold neighbors / feature lock)\n";
		mesh.garbage_collection();
		projectAllLocked();
		dumpDegStage("after_deg3");
		if (!checkAfter(beforeDeg3, "remesh_deg3"))
			return false;
	}

	if (lockPlanes) {
		projectAllLocked();
		dumpDegStage("after_final_projectAllLocked");
		const int cross =
			countOrthoMirrorCrossEdges(mesh, remeshCfg.orthoSymMode, opts.symPlaneTagEps);
		std::cerr << "[remesh] after sym-plane lock: mirrorCrossEdges=" << cross << "\n";
		// Write locks back before dropping the property. Without this, ADC keeps a
		// stale inheritedSymLocks (wrong nv after split) and the next remesh falls
		// back to eps tagging — losing multi-axis pe on ridges.
		if (outLocks) {
			outLocks->assign(mesh.n_vertices(), 0);
			for (auto vi = mesh.vertices_begin(); vi != mesh.vertices_end(); ++vi) {
				if (mesh.status(*vi).deleted())
					continue;
				(*outLocks)[static_cast<std::size_t>(vi->idx())] = getLock(*vi);
			}
			const int nIn = countInPlaneLockedFaces(mesh, *outLocks);
			std::cerr << "[remesh] inPlaneLockedFaces=" << nIn << "\n";
			int nOut = 0;
			for (SymPlaneLock L : *outLocks)
				if (L)
					++nOut;
			std::cerr << "[remesh] wrote back " << nOut << "/" << outLocks->size()
					  << " sym-plane locks\n";
		}
		mesh.remove_property(lockProp);
	} else if (outLocks) {
		outLocks->clear();
	}
	// Scrub digons / zero-area scraps and tiny pinched components left on mirrors.
	{
		const double h = (opts.targetLength > 0.0) ? opts.targetLength : 0.05;
		const double minFace = std::max(1e-12, 1e-4 * h * h);
		const double minComp = std::max(1e-10, 1e-3 * h * h);
		// First try to remove tiny triangles by a legal edge collapse. Deleting a
		// face from a closed sheet creates a hole by definition. A collapse keeps
		// the local disk intact when OpenMesh accepts the link and foldover checks.
		// Work one edge at a time because garbage_collection invalidates handles.
		int collapsedSmall = 0;
		for (int pass = 0; !lockPlanes && pass < 128; ++pass) {
			FH smallFace;
			for (auto fh : mesh.faces()) {
				if (periodFaceArea(mesh, fh) < minFace) {
					smallFace = fh;
					break;
				}
			}
			if (!smallFace.is_valid())
				break;
			PeriodicTriMesh beforeCollapse = mesh;
			std::vector<std::pair<double, HH>> candidates;
			for (auto h_it = mesh.cfh_iter(smallFace); h_it.is_valid(); ++h_it) {
				const double len = periodEdgeLength(mesh, mesh.edge_handle(*h_it));
				candidates.push_back({len, *h_it});
			}
			std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
				return a.first < b.first;
			});
			bool collapsed = false;
			int nBoundaryReject = 0, nLinkReject = 0, nFoldReject = 0, nLegal = 0;
			for (const auto& candidate : candidates) {
				HH edgeHe = candidate.second;
				for (int dir = 0; dir < 2 && !collapsed; ++dir) {
				HH he = dir == 0 ? edgeHe : mesh.opposite_halfedge_handle(edgeHe);
				if (!he.is_valid())
					continue;
				if (mesh.is_boundary(he)) {
					++nBoundaryReject;
					continue;
				}
				if (!mesh.is_collapse_ok(he)) {
					++nLinkReject;
					continue;
				}
				VH vTo = mesh.to_vertex_handle(he);
				VH vFrom = mesh.from_vertex_handle(he);
				Vec3d mid = periodMidpoint(mesh, he);
				if (!shouldCollapse(mesh, he, mid)) {
					++nFoldReject;
					continue;
				}
				// Guard against the duplicate-link case that can pass OpenMesh's
				// collapse test after periodic vertices have been welded.
				std::set<int> fromNbrs, toNbrs;
				for (auto voh = mesh.cvoh_iter(vFrom); voh.is_valid(); ++voh)
					fromNbrs.insert(mesh.to_vertex_handle(*voh).idx());
				for (auto voh = mesh.cvoh_iter(vTo); voh.is_valid(); ++voh)
					toNbrs.insert(mesh.to_vertex_handle(*voh).idx());
				int common = 0;
				for (int id : fromNbrs)
					if (toNbrs.count(id))
						++common;
				if (common > 2) {
					++nLinkReject;
					continue;
				}
				++nLegal;
				mesh.collapse(he);
				mesh.set_point(vTo, mid);
				mesh.garbage_collection();
				int bnd = 0;
				for (auto eh : mesh.edges())
					if (mesh.is_boundary(eh))
						++bnd;
				if (bnd != 0 || mesh.n_faces() == 0) {
					mesh = beforeCollapse;
					continue;
				}
				++collapsedSmall;
				collapsed = true;
				}
			}
			if (!collapsed) {
				if (std::getenv("XTPMS_TRACE_TINY_COLLAPSE"))
					std::cerr << "[remesh] tiny-face collapse blocked f=" << smallFace.idx()
							  << " area=" << periodFaceArea(mesh, smallFace)
							  << " candidates=" << candidates.size() << " legal=" << nLegal
							  << " boundary=" << nBoundaryReject << " link=" << nLinkReject
							  << " fold=" << nFoldReject << "\n";
				break;
			}
		}
		if (collapsedSmall > 0)
			std::cerr << "[remesh] collapsed " << collapsedSmall
					  << " tiny face edge(s) before final scrub\n";

		PeriodicTriMesh beforeFinalScrub = mesh;
		int boundaryBefore = 0;
		for (auto eh : mesh.edges())
			if (mesh.is_boundary(eh))
				++boundaryBefore;
		dumpDegStage("before_final_scrub");
		mesh.removeDuplicateFaces();
		mesh.removeDegenerateFaces(minFace);
		mesh.removeTinyAreaComponents(minComp);
		int boundaryAfter = 0;
		for (auto eh : mesh.edges())
			if (mesh.is_boundary(eh))
				++boundaryAfter;
		if (boundaryAfter > boundaryBefore) {
			std::cerr << "[remesh] final scrub would open the periodic cell (bnd " << boundaryBefore
					  << " -> " << boundaryAfter
					  << "); restoring pre-scrub mesh and retaining small faces\n";
			mesh = beforeFinalScrub;
		}
		dumpDegStage("after_final_scrub");
		const int nc = mesh.countFaceComponents();
		if (nc > 1)
			std::cerr << "[remesh] WARNING: still " << nc
					  << " face components after tiny-component scrub\n";
	}

	// Sanity check
	int bndEdges = 0;
	for (auto e = mesh.edges_begin(); e != mesh.edges_end(); ++e)
		if (mesh.is_boundary(*e))
			++bndEdges;
	if (bndEdges > 0)
		std::cerr << "WARNING: delaunayRemesh produced " << bndEdges << " boundary edges\n";
	return true;
}

int countOrthoMirrorCrossEdges(const PeriodicTriMesh& mesh, int orthoSymMode, double planeEps) {
	// Count edges whose *periodic* image (a → a+wrap(b−a)) strictly straddles a centre
	// mirror (or Oh diagonal). Endpoint-on-plane (side 0) does not count. Using raw
	// Euclidean endpoints without wrap falsely counts 0↔L seams as centre crossings.
	// Eighth: pe faces are mirrors too — also count strict straddles of pe @ 0/L
	// (endpoint within planeEps of the cut ⇒ on-plane, not a straddle; pe-locked
	// spokes to exact 0/L therefore do not inflate the count).
	const Eigen::Vector3d c = toEig(mesh.halfPeriod());
	const Eigen::Vector3d period = 2.0 * c;
	const bool cubic = orthoSymMode != 0;
	auto sideVal = [&](double d) {
		if (std::abs(d) <= planeEps)
			return 0;
		return d > 0.0 ? 1 : -1;
	};
	int cross = 0;
	for (auto eh : mesh.edges()) {
		HH he = mesh.halfedge_handle(eh, 0);
		const Eigen::Vector3d a = toEig(mesh.point(mesh.from_vertex_handle(he)));
		const Eigen::Vector3d b = toEig(mesh.point(mesh.to_vertex_handle(he)));
		const Eigen::Vector3d bw = a + toEig(mesh.wrapVector(toOM(b) - toOM(a)));
		bool hit = false;
		for (int ax = 0; ax < 3; ++ax) {
			if (sideVal(a[ax] - c[ax]) * sideVal(bw[ax] - c[ax]) < 0)
				hit = true;
		}
		if (!cubic) {
			for (int ax = 0; ax < 3; ++ax) {
				for (double cut : {0.0, period[ax]}) {
					const int s0 = sideVal(a[ax] - cut);
					const int s1 = sideVal(bw[ax] - cut);
					if (s0 == 0 || s1 == 0)
						continue;
					if (s0 * s1 < 0)
						hit = true;
				}
			}
		}
		if (cubic) {
			const double sidesA[4] = {a[1] - a[0],
									 a[2] - a[1],
									 (a[0] - c[0]) + (a[1] - c[1]),
									 (a[1] - c[1]) + (a[2] - c[2])};
			const double sidesB[4] = {bw[1] - bw[0],
									 bw[2] - bw[1],
									 (bw[0] - c[0]) + (bw[1] - c[1]),
									 (bw[1] - c[1]) + (bw[2] - c[2])};
			for (int pl = 0; pl < 4; ++pl) {
				if (sideVal(sidesA[pl]) * sideVal(sidesB[pl]) < 0)
					hit = true;
			}
		}
		if (hit)
			++cross;
	}
	return cross;
}

double maxEpsTaggedSymDrift(const PeriodicTriMesh& mesh, int orthoSymMode, double planeEps) {
	const Eigen::Vector3d c = cellCenter(mesh);
	const Eigen::Vector3d period = cellPeriod(mesh);
	const bool cubic = orthoSymMode != 0;
	double maxD = 0.0;
	for (auto vh : mesh.vertices()) {
		const Eigen::Vector3d p = toEig(mesh.point(vh));
		const SymPlaneLock L = tagVertPlanes(p, c, period, planeEps, cubic);
		if (!L)
			continue;
		Eigen::Vector3d q = p;
		projectVertPlanes(q, L, c, period);
		maxD = std::max(maxD, (q - p).cwiseAbs().maxCoeff());
	}
	return maxD;
}

std::vector<SymPlaneLock> retagSymPlaneLocksFromCoords(const PeriodicTriMesh& mesh,
													  int orthoSymMode, double planeEps) {
	const bool cubic = orthoSymMode != 0;
	const Vec3d hp = mesh.halfPeriod();
	const Vec3d c = hp;
	const Vec3d period(2.0 * hp[0], 2.0 * hp[1], 2.0 * hp[2]);
	const Eigen::Vector3d cE = toEig(c);
	const Eigen::Vector3d periodE = toEig(period);
	std::vector<SymPlaneLock> out(mesh.n_vertices(), 0);
	for (auto vh : mesh.vertices()) {
		const Vec3d p = mesh.point(vh);
		out[static_cast<std::size_t>(vh.idx())] =
			tagVertPlanes(toEig(p), cE, periodE, planeEps, cubic);
	}
	return out;
}

int makeIntrinsicDelaunay(PeriodicTriMesh& mesh) {
	mesh.request_edge_status();
	mesh.request_face_status();
	mesh.request_halfedge_status();
	mesh.request_vertex_status();

	std::queue<int> q;
	const std::size_t ne = mesh.n_edges();
	std::vector<bool> inQ(ne, true);
	for (std::size_t i = 0; i < ne; ++i)
		q.push(static_cast<int>(i));

	const int maxFlips = static_cast<int>(mesh.n_vertices()) * 100;
	int flips = 0;
	while (!q.empty() && flips < maxFlips) {
		const int eid = q.front();
		q.pop();
		if (static_cast<std::size_t>(eid) >= mesh.n_edges())
			continue;
		inQ[static_cast<std::size_t>(eid)] = false;
		EH eh(eid);
		if (!eh.is_valid() || mesh.status(eh).deleted())
			continue;
		if (mesh.is_boundary(eh))
			continue;
		if (isDelaunay(mesh, eh))
			continue;
		if (!mesh.is_flip_ok(eh))
			continue;

		HH h0 = mesh.halfedge_handle(eh, 0);
		HH h1 = mesh.halfedge_handle(eh, 1);
		const int nb[4] = {mesh.edge_handle(mesh.next_halfedge_handle(h0)).idx(),
						   mesh.edge_handle(mesh.prev_halfedge_handle(h0)).idx(),
						   mesh.edge_handle(mesh.next_halfedge_handle(h1)).idx(),
						   mesh.edge_handle(mesh.prev_halfedge_handle(h1)).idx()};
		mesh.flip(eh);
		++flips;
		for (int n : nb) {
			if (n >= 0 && static_cast<std::size_t>(n) < mesh.n_edges() &&
				!inQ[static_cast<std::size_t>(n)]) {
				inQ[static_cast<std::size_t>(n)] = true;
				q.push(n);
			}
		}
	}
	return flips;
}

} // namespace xtpms
