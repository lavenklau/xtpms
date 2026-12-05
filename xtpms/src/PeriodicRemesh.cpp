#include "PeriodicRemesh.h"
#include "VertexGeometry.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

namespace xtpms {

namespace {

using Vec3d = PeriodicTriMesh::Vec3d;
using VH = PeriodicTriMesh::VertexHandle;
using EH = PeriodicTriMesh::EdgeHandle;
using HH = PeriodicTriMesh::HalfedgeHandle;
using FH = PeriodicTriMesh::FaceHandle;

constexpr SymPlaneLock kLockCx = 0x01, kLockCy = 0x02, kLockCz = 0x04;
constexpr SymPlaneLock kLockPx = 0x08, kLockPy = 0x10, kLockPz = 0x20;
constexpr SymPlaneLock kLockXY = 0x40, kLockYZ = 0x80;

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
			L = static_cast<SymPlaneLock>(L | (kLockCx << a));
		if (std::abs(p[a]) <= eps || std::abs(p[a] - period[a]) <= eps)
			L = static_cast<SymPlaneLock>(L | (kLockPx << a));
	}
	if (cubic) {
		if (std::abs(p[0] - p[1]) <= eps)
			L = static_cast<SymPlaneLock>(L | kLockXY);
		if (std::abs(p[1] - p[2]) <= eps)
			L = static_cast<SymPlaneLock>(L | kLockYZ);
	}
	return L;
}

void projectVertPlanes(Eigen::Vector3d& p, SymPlaneLock L, const Eigen::Vector3d& c,
					   const Eigen::Vector3d& period) {
	for (int a = 0; a < 3; ++a) {
		if (L & (kLockCx << a))
			p[a] = c[a];
		if (L & (kLockPx << a))
			p[a] = (std::abs(p[a] - period[a]) <= std::abs(p[a])) ? period[a] : 0.0;
	}
	if (L & kLockXY) {
		const double m = 0.5 * (p[0] + p[1]);
		p[0] = m;
		p[1] = m;
	}
	if (L & kLockYZ) {
		const double m = 0.5 * (p[1] + p[2]);
		p[1] = m;
		p[2] = m;
	}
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

// ── delaunayRemesh (strictly following the minsurf procedure) ──

bool delaunayRemesh(PeriodicTriMesh& mesh, const RemeshOptions& opts) {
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

	// Target edge length per edge (adaptive or global)
	auto edgeTargetLen = [&](EH eh) -> double {
		if (useAdaptive)
			return adaptiveTargetLength(mesh, eh, flatLen, adaptEps);
		return flatLen;
	};

	const bool dbg = !opts.debugOutputDir.empty();
	auto dbgSave = [&](const std::string& tag) {
		if (dbg)
			mesh.saveUnitCell(opts.debugOutputDir + "/remesh_" + tag + ".obj");
	};

	RemeshOptions remeshCfg = opts;
	applyRemeshSymmetryFlags(remeshCfg);
	const bool lockPlanes = remeshCfg.lockOrthoSymPlanes;
	const bool cubic = remeshCfg.orthoSymMode != 0;
	const Eigen::Vector3d c = cellCenter(mesh);
	const Eigen::Vector3d period = cellPeriod(mesh);
	OpenMesh::VPropHandleT<SymPlaneLock> lockProp;
	int nLocked = 0;
	if (lockPlanes) {
		mesh.add_property(lockProp, "v:symPlaneLock");
		for (auto vi = mesh.vertices_begin(); vi != mesh.vertices_end(); ++vi) {
			const SymPlaneLock L =
				tagVertPlanes(toEig(mesh.point(*vi)), c, period, opts.symPlaneTagEps, cubic);
			mesh.property(lockProp, *vi) = L;
			if (L)
				++nLocked;
		}
		std::cerr << "[remesh] sym-plane lock: tagged " << nLocked << "/" << mesh.n_vertices()
				  << " verts (mode=" << remeshCfg.orthoSymMode << " eps=" << opts.symPlaneTagEps
				  << ")\n";
	}
	auto getLock = [&](VH vh) -> SymPlaneLock {
		if (!lockPlanes || !vh.is_valid() || mesh.status(vh).deleted())
			return 0;
		return mesh.property(lockProp, vh);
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
	// Periodic short segment a→a+wrap(b−a) strictly straddles centre mirror `ax`?
	auto edgeCrossesAxis = [&](VH va, VH vb, int ax) -> bool {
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
		const Eigen::Vector3d a = toEig(mesh.point(va));
		const Eigen::Vector3d b = toEig(mesh.point(vb));
		const Eigen::Vector3d bw = a + toEig(mesh.wrapVector(toOM(b) - toOM(a)));
		const double da = (pl == 0) ? (a[1] - a[0]) : (a[2] - a[1]);
		const double db = (pl == 0) ? (bw[1] - bw[0]) : (bw[2] - bw[1]);
		if (std::abs(da) <= opts.symPlaneTagEps || std::abs(db) <= opts.symPlaneTagEps)
			return false;
		return da * db < 0.0;
	};
	auto edgeWouldCross = [&](VH va, VH vb) -> bool {
		if (!lockPlanes)
			return false;
		for (int ax = 0; ax < 3; ++ax)
			if (edgeCrossesAxis(va, vb, ax))
				return true;
		for (int pl = 0; pl < 2; ++pl)
			if (edgeCrossesDiag(va, vb, pl))
				return true;
		return false;
	};
	// Split any remaining periodic mirror-straddlers and lock the cut vertex.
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
			for (int ax = 0; ax < 3; ++ax) {
				const double da = a[ax] - c[ax], db = bw[ax] - c[ax];
				if (!(da * db < 0.0))
					continue;
				const double t = da / (da - db);
				if (!found || std::abs(t - 0.5) < std::abs(bestT - 0.5)) {
					bestT = t;
					q = a + t * (bw - a);
					q[ax] = c[ax];
					Lnew = static_cast<SymPlaneLock>(kLockCx << ax);
					found = true;
				}
			}
			// Diagonals: do not insert split verts here — Oh diagonal SH + in-plane lock on
			// tagged x=y / y=z verts is enough; splitting diagonals in the full cell broke
			// Cubic48 rebuild (bnd≫0). Axis mirrors alone must stay crossing-free.
			if (!found)
				continue;
			projectVertPlanes(q, Lnew, c, period);
			VH nv = mesh.split(eh, toOM(q));
			setLock(nv, Lnew);
			projectVH(nv);
		}
		mesh.garbage_collection();
		projectAllLocked();
	};
	// Tangential smooth update: zero the components normal to locked planes.
	auto restrictUpdate = [&](VH vh, Vec3d& d) {
		if (!lockPlanes)
			return;
		const SymPlaneLock L = getLock(vh);
		if (!L)
			return;
		for (int a = 0; a < 3; ++a) {
			if (L & static_cast<SymPlaneLock>((kLockCx << a) | (kLockPx << a)))
				d[a] = 0;
		}
		// Diagonals: kill the differential across the plane (keep motion in-plane).
		if (L & kLockXY) {
			const double t = 0.5 * (d[0] + d[1]);
			d[0] = t;
			d[1] = t;
		}
		if (L & kLockYZ) {
			const double t = 0.5 * (d[1] + d[2]);
			d[1] = t;
			d[2] = t;
		}
	};

	dbgSave("0_input");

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
					Eigen::Vector3d pm = toEig(mid);
					// Inherit shared plane locks so the new vert stays on the seam.
					const SymPlaneLock Lnew = static_cast<SymPlaneLock>(L0 & L1);
					projectVertPlanes(pm, Lnew, c, period);
					mid = toOM(pm);
					VH nv = mesh.split(eh, mid);
					setLock(nv, Lnew);
					projectVH(nv);
				} else {
					mesh.split(eh, mid);
				}
			}
			mesh.garbage_collection();
			projectAllLocked();
			splitCrossingEdges();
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
				const SymPlaneLock Lkeep = static_cast<SymPlaneLock>(getLock(vTo) | getLock(vFrom));
				Vec3d mid = periodMidpoint(mesh, he);
				if (lockPlanes) {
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
				mesh.collapse(he);
				mesh.set_point(vTo, mid);
				setLock(vTo, Lkeep);
				projectVH(vTo);
				++collapsed;
			}
			mesh.garbage_collection();
			projectAllLocked();
			splitCrossingEdges();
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
						Eigen::Vector3d ep = toEig(np);
						projectVertPlanes(ep, getLock(vh), c, period);
						np = toOM(ep);
					}
					newPos[static_cast<std::size_t>(vh.idx())] = np;
				}
			}
			for (auto vi = mesh.vertices_begin(); vi != mesh.vertices_end(); ++vi) {
				mesh.set_point(*vi, newPos[static_cast<std::size_t>((*vi).idx())]);
			}
			projectAllLocked();
			splitCrossingEdges();
			if (!checkAfter(beforeSmooth, outerTag + "_smooth" + std::to_string(inner)))
				return false;
			dbgSave("4_smooth" + std::to_string(inner));
			PeriodicTriMesh beforeInnerFlip = mesh;
			flipDelaunay();
			splitCrossingEdges();
			if (!checkAfter(beforeInnerFlip, outerTag + "_flip" + std::to_string(inner)))
				return false;
			dbgSave("5_flip" + std::to_string(inner));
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
				mesh.collapse(chosen);
				++collapsed;
			} else {
				++skipped; // no safe collapse direction, keep the deg-3 vertex
			}
		}
		if (skipped > 0)
			std::cerr << "[remesh] deg3 removal: collapsed=" << collapsed << " skipped=" << skipped
					  << " (non-manifold neighbors)\n";
		mesh.garbage_collection();
		projectAllLocked();
		if (!checkAfter(beforeDeg3, "remesh_deg3"))
			return false;
	}

	if (lockPlanes) {
		projectAllLocked();
		const int cross =
			countOrthoMirrorCrossEdges(mesh, remeshCfg.orthoSymMode, opts.symPlaneTagEps);
		std::cerr << "[remesh] after sym-plane lock: mirrorCrossEdges=" << cross << "\n";
		mesh.remove_property(lockProp);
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
	const Eigen::Vector3d c = toEig(mesh.halfPeriod());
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
		if (cubic) {
			for (int pl = 0; pl < 2; ++pl) {
				const double da = (pl == 0) ? (a[1] - a[0]) : (a[2] - a[1]);
				const double db = (pl == 0) ? (bw[1] - bw[0]) : (bw[2] - bw[1]);
				if (sideVal(da) * sideVal(db) < 0)
					hit = true;
			}
		}
		if (hit)
			++cross;
	}
	return cross;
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
