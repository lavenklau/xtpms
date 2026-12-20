#pragma once

// Orthogonal-cell symmetry patches.
//
// Eighth (1/8): three mirrors through the cell centre → fundamental domain q_i >= 0.
// Cubic48 (Oh, 1/48): also the diagonal mirrors → 0 <= q_x <= q_y <= q_z (centred).
// Group elements are signed permutations: (g·q)_i = s_i q[π(i)].  Odd det flips faces.
//
// Design: topological SH cut (plane flags, exact plane coords), orbit index reduced by the
// stabilizer of each domain vertex, L/0 pairing from the orbit map (no coordinate-key weld).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>

#include "PeriodicMesh.h"
#include "VertexGeometry.h"

namespace xtpms {

enum class OrthoSymmetryMode {
	Eighth = 0,  // 1/8, three axis mirrors
	Cubic48 = 1, // Oh, 48 signed permutations
};

struct SymRebuildStats {
	double domainArea = 0.0;           // fundamental-domain triangle area
	double orbitAreaBeforeWeld = 0.0;  // group-orbit faces before L/0 pairing
	double weldedArea = 0.0;           // after L/0 face weld (pre-OpenMesh)
	double finalArea = 0.0;            // OpenMesh cell area
	int domainFaces = 0;
	int orbitFaces = 0;
	int weldedFaces = 0;
	int finalFaces = 0;
	int rejected = 0;
	int boundaryEdges = 0;
	int chi = 0;
	int groupSize = 0;
	int planarSkipped = 0; // mi/pe planar-face coset copies not emitted
	int weldDupFaces = 0;  // combinatorial duplicate faces dropped at L/0 weld
	/// Domain as an open mesh (world coords); for diagnostics only.
	PeriodicTriMesh domainMesh;
};

class SymmetryPatch {
public:
	bool enabled = false;
	OrthoSymmetryMode mode = OrthoSymmetryMode::Eighth;

	/// Cut the fundamental domain out of `mesh`, rebuild the full cell from the group
	/// orbit, and replace `mesh` by the rebuilt (exactly symmetric) mesh.
	/// `inheritedLocks` (optional): SymPlaneLock per mesh vertex (size == n_vertices).
	/// When provided, pe/mi(/diag bits ignored here) come from locks — not re-guessed
	/// from drifted coordinates. Remesh must write these back each pass.
	void rebuild(PeriodicTriMesh &mesh, SymRebuildStats *stats = nullptr,
				 const std::vector<std::uint16_t> *inheritedLocks = nullptr);

	/// Aggregate a per-vertex field onto the domain (summing over the group orbit) and
	/// expand it back so the field is group-invariant.
	void project(std::vector<Eigen::Vector3d> &field) const;

	/// Write exact mirror / period / diagonal coordinates for verts tagged at the last rebuild.
	/// Call after a displacement so plane-constrained verts cannot drift (float or residual step).
	void constrainToPlanes(PeriodicTriMesh &mesh) const;

	/// Max |coord − plane| over rebuild-tagged mirror/period/diagonal verts. 0 if no maps.
	double maxTaggedPlaneDrift(const PeriodicTriMesh &mesh) const;

	/// Max |step component| along locked axes for tagged verts (after project should be ~0).
	double maxTaggedStepNormal(const std::vector<Eigen::Vector3d> &field) const;

	/// Per-vertex remesh locks from the last rebuild (bit layout = SymPlaneLock in
	/// PeriodicRemesh.h). Prefer these over eps tagging. Empty if not rebuilt.
	std::vector<std::uint16_t> exportRemeshLocks() const;

	int octantVertices() const { return nPatch_; }

private:
	std::vector<Eigen::Vector3d> patchPos_; // domain vertex positions (centred)
	std::vector<int> patchOf_;              // full vertex -> domain vertex
	std::vector<Eigen::Vector3d> sign_;     // full vertex -> output signs s_i
	std::vector<std::array<int, 3>> perm_;  // full vertex -> π (out_i from π[i])
	std::vector<std::array<bool, 3>> onMirror_;
	std::vector<std::array<bool, 3>> onPeriodic_;
	std::vector<std::array<bool, 2>> onDiag_; // [0]=xy (x=y), [1]=yz (y=z)
	Eigen::Vector3d cellHalf_{0.5, 0.5, 0.5};
	int nPatch_ = 0;
};

namespace symmetry_detail {

struct GEl {
	std::array<int, 3> perm{{0, 1, 2}}; // (g·q)_i = sign[i] * q[perm[i]]
	std::array<int, 3> sign{{1, 1, 1}};
	int det = 1; // +1 even, -1 odd
};

inline int permParity(const std::array<int, 3> &p) {
	int inv = 0;
	for (int i = 0; i < 3; ++i)
		for (int j = i + 1; j < 3; ++j)
			if (p[static_cast<std::size_t>(i)] > p[static_cast<std::size_t>(j)])
				++inv;
	return inv & 1;
}

inline int gelDet(const GEl &g) {
	int s = g.sign[0] * g.sign[1] * g.sign[2];
	return (permParity(g.perm) ^ (s < 0 ? 1 : 0)) ? -1 : 1;
}

inline GEl makeGel(const std::array<int, 3> &perm, const std::array<int, 3> &sign) {
	GEl g;
	g.perm = perm;
	g.sign = sign;
	g.det = gelDet(g);
	return g;
}

inline Eigen::Vector3d applyGel(const GEl &g, const Eigen::Vector3d &q) {
	return {g.sign[0] * q[g.perm[0]], g.sign[1] * q[g.perm[1]], g.sign[2] * q[g.perm[2]]};
}

inline Eigen::Vector3d applyGelInv(const GEl &g, const Eigen::Vector3d &v) {
	// out[i] = s[i]*in[p[i]]  =>  in[j] = s[pinv[j]] * out[pinv[j]]
	int pinv[3];
	for (int i = 0; i < 3; ++i)
		pinv[g.perm[static_cast<std::size_t>(i)]] = i;
	return {g.sign[static_cast<std::size_t>(pinv[0])] * v[static_cast<std::size_t>(pinv[0])],
			g.sign[static_cast<std::size_t>(pinv[1])] * v[static_cast<std::size_t>(pinv[1])],
			g.sign[static_cast<std::size_t>(pinv[2])] * v[static_cast<std::size_t>(pinv[2])]};
}

inline GEl composeGel(const GEl &a, const GEl &b) {
	// (a∘b)(q) = a(b(q)): out[i] = a.s[i] * b.s[a.p[i]] * q[b.p[a.p[i]]]
	GEl c;
	for (int i = 0; i < 3; ++i) {
		const int ap = a.perm[static_cast<std::size_t>(i)];
		c.perm[static_cast<std::size_t>(i)] = b.perm[static_cast<std::size_t>(ap)];
		c.sign[static_cast<std::size_t>(i)] =
			a.sign[static_cast<std::size_t>(i)] * b.sign[static_cast<std::size_t>(ap)];
	}
	c.det = gelDet(c);
	return c;
}

inline int encodeGel(const GEl &g) {
	// perm index 0..5, signs 0..7
	static const int permId[6] = {
		/*012*/ 0, /*021 - handled below*/ -1, -1, -1, -1, -1};
	(void)permId;
	int pi = 0;
	const auto &p = g.perm;
	if (p[0] == 0 && p[1] == 1 && p[2] == 2)
		pi = 0;
	else if (p[0] == 0 && p[1] == 2 && p[2] == 1)
		pi = 1;
	else if (p[0] == 1 && p[1] == 0 && p[2] == 2)
		pi = 2;
	else if (p[0] == 1 && p[1] == 2 && p[2] == 0)
		pi = 3;
	else if (p[0] == 2 && p[1] == 0 && p[2] == 1)
		pi = 4;
	else
		pi = 5; // 2,1,0
	int s = 0;
	for (int a = 0; a < 3; ++a)
		if (g.sign[static_cast<std::size_t>(a)] > 0)
			s |= (1 << a);
	return pi * 8 + s;
}

inline GEl decodeGel(int id) {
	static const std::array<int, 3> perms[6] = {{{0, 1, 2}},
												{{0, 2, 1}},
												{{1, 0, 2}},
												{{1, 2, 0}},
												{{2, 0, 1}},
												{{2, 1, 0}}};
	const int pi = id / 8;
	const int sbits = id % 8;
	std::array<int, 3> sign{{(sbits & 1) ? 1 : -1, (sbits & 2) ? 1 : -1, (sbits & 4) ? 1 : -1}};
	return makeGel(perms[pi], sign);
}

inline std::vector<GEl> buildGroup(OrthoSymmetryMode mode) {
	std::vector<GEl> G;
	const int nPerm = (mode == OrthoSymmetryMode::Cubic48) ? 6 : 1;
	static const std::array<int, 3> perms[6] = {{{0, 1, 2}},
												{{0, 2, 1}},
												{{1, 0, 2}},
												{{1, 2, 0}},
												{{2, 0, 1}},
												{{2, 1, 0}}};
	for (int pi = 0; pi < nPerm; ++pi)
		for (int sbits = 0; sbits < 8; ++sbits) {
			std::array<int, 3> sign{
				{(sbits & 1) ? 1 : -1, (sbits & 2) ? 1 : -1, (sbits & 4) ? 1 : -1}};
			G.push_back(makeGel(perms[pi], sign));
		}
	return G;
}

} // namespace symmetry_detail

inline void SymmetryPatch::rebuild(PeriodicTriMesh &mesh, SymRebuildStats *stats,
								   const std::vector<std::uint16_t> *inheritedLocks) {
	if (stats)
		*stats = SymRebuildStats{};
	if (!mesh.isOrthogonalLattice()) {
		std::cerr << "[sym] ortho symmetry requires an orthogonal cell; rebuild skipped\n";
		return;
	}
	const Eigen::Vector3d half = toEig(mesh.halfPeriod());
	if (half.minCoeff() <= 0.0) {
		std::cerr << "[sym] half-period must be positive; rebuild skipped\n";
		return;
	}
	mesh.periodShift();
	const Eigen::Vector3d c = half;
	const Eigen::Vector3d period = 2.0 * half;
	cellHalf_ = half;

	// Attach locks BEFORE splitUnitCell. splitUnitCell inherits parent-edge shared
	// locks onto new period splits and copies locks across Phase-2 lattice images;
	// clear() would otherwise zero every bit and force a silent geometry fallback.
	//
	// Lock sources (first match wins):
	//   1) explicit inheritedLocks argument (remesh / tailorADC handoff)
	//   2) mesh property v:inSymLock left by a prior rebuild (idempotent rebuild(rebuild(x)))
	// Without either, pe/mi fall back to post-cut geometry: pe stamped on world 0/L,
	// mi only when q[a]==0 exactly — float round-trip off c then treats mirror verts
	// as ordinary and the second rebuild opens.
	std::vector<std::uint16_t> meshLockBuf;
	const std::vector<std::uint16_t>* locksIn = inheritedLocks;
	if (locksIn && locksIn->size() != mesh.n_vertices()) {
		std::cerr << "[sym] inheritedLocks size " << locksIn->size()
				  << " != n_vertices " << mesh.n_vertices()
				  << " — trying mesh v:inSymLock / geometry classify\n";
		locksIn = nullptr;
	}
	mesh.request_vertex_status();
	if (!locksIn) {
		OpenMesh::VPropHandleT<std::uint16_t> existing;
		if (mesh.get_property_handle(existing, "v:inSymLock")) {
			meshLockBuf.assign(mesh.n_vertices(), 0);
			bool any = false;
			for (auto vh : mesh.vertices()) {
				if (mesh.status(vh).deleted())
					continue;
				const std::uint16_t L = mesh.property(existing, vh);
				meshLockBuf[static_cast<std::size_t>(vh.idx())] = L;
				if (L)
					any = true;
			}
			if (any) {
				locksIn = &meshLockBuf;
				std::cerr << "[sym] using mesh v:inSymLock for pe/mi (" << mesh.n_vertices()
						  << " verts, pre-split)\n";
			}
		}
	}

	OpenMesh::VPropHandleT<std::uint16_t> inLockProp;
	bool useLockProp = false;
	if (locksIn && locksIn->size() == mesh.n_vertices()) {
		mesh.request_vertex_status();
		if (!mesh.get_property_handle(inLockProp, "v:inSymLock"))
			mesh.add_property(inLockProp, "v:inSymLock");
		for (auto vh : mesh.vertices())
			mesh.property(inLockProp, vh) =
				(*locksIn)[static_cast<std::size_t>(vh.idx())];
		useLockProp = true;
		if (inheritedLocks && inheritedLocks->size() == mesh.n_vertices())
			std::cerr << "[sym] using inheritedSymLocks for pe/mi (" << mesh.n_vertices()
					  << " verts, pre-split)\n";
	}

	mesh.request_face_status();
	mesh.request_edge_status();
	if (std::getenv("XTPMS_TRACE_PE499")) {
		// Pre-split ordered star of input verts 496–499 (cw face ring).
		for (int iv = 496; iv <= 499; ++iv) {
			if (iv >= static_cast<int>(mesh.n_vertices()))
				continue;
			auto vh = mesh.vertex_handle(iv);
			if (!vh.is_valid() || mesh.status(vh).deleted())
				continue;
			const auto p = toEig(mesh.point(vh));
			std::uint16_t Lbit = 0;
			if (useLockProp)
				Lbit = mesh.property(inLockProp, vh);
			int nFaces = 0;
			double zMin = 1e9, zMax = -1e9;
			int longZedges = 0;
			std::cerr << "[trace499] INPUT-RING v=" << iv << " world=(" << p[0] << ","
					  << p[1] << "," << p[2] << ") lock=0x" << std::hex << Lbit << std::dec
					  << " faces:";
			for (auto he : mesh.voh_range(vh)) {
				if (!he.is_valid() || mesh.is_boundary(he))
					continue;
				auto fh = mesh.face_handle(he);
				if (!fh.is_valid())
					continue;
				++nFaces;
				int opp[2] = {-1, -1};
				int oi = 0;
				for (auto fv : mesh.fv_range(fh)) {
					if (fv.idx() == iv)
						continue;
					if (oi < 2)
						opp[oi++] = fv.idx();
				}
				auto vo = mesh.to_vertex_handle(he);
				const auto q = toEig(mesh.point(vo));
				zMin = std::min(zMin, q[2]);
				zMax = std::max(zMax, q[2]);
				const auto w = toEig(mesh.wrapVector(toOM(q - p)));
				const bool longZ =
					std::abs((q - p)[2]) > 0.5 * period[2] && std::abs(w[2]) < 0.5 * period[2];
				if (longZ)
					++longZedges;
				std::cerr << " [" << nFaces - 1 << "]f" << fh.idx() << "=(" << iv << ","
						  << opp[0] << "," << opp[1] << ") spoke=" << vo.idx()
						  << " dz=" << (q[2] - p[2]) << " wrapZ=" << w[2]
						  << (longZ ? " LONG" : "");
			}
			std::cerr << " | starFaces=" << nFaces << " spokeZ=[" << zMin << "," << zMax
					  << "] longZ=" << longZedges << "\n";
		}
	}

	// ---- Phase A: period cut = same verified export path (splitUnitCell).
	// Yields an open mesh in [0,L]^3 with distinct 0-face and L-face copies.
	mesh.splitUnitCell(/*splitEdges=*/true);
	// clear() inside splitUnitCell drops property handles — rebind by name.
	if (useLockProp) {
		if (!mesh.get_property_handle(inLockProp, "v:inSymLock")) {
			std::cerr << "[sym] inSymLock missing after splitUnitCell — geometry classify\n";
			useLockProp = false;
		}
	}
	// Classify pe from locks + exact 0/L only. Phase2 may leave free period-copies
	// slightly outside [0,L] (e.g. z=L+7e-6). Do NOT clamp those onto L and pe-stamp
	// them (that minted fake pe verts like 001 oct14). Instead: split edges that
	// cross 0/L at the plane (new cut gets exact 0/L/c + locks), leave original
	// endpoints untouched, then drop faces that still touch an outside vert so the
	// outside scrap (and its free copy) is discarded with the clip.
	{
		constexpr std::uint16_t kLockPx = 0x008;
		constexpr std::uint16_t kLockCx = 0x001;
		if (!useLockProp) {
			mesh.request_vertex_status();
			if (!mesh.get_property_handle(inLockProp, "v:inSymLock"))
				mesh.add_property(inLockProp, "v:inSymLock");
			useLockProp = true;
		}
		mesh.request_edge_status();
		mesh.request_halfedge_status();
		mesh.request_face_status();

		auto getLock = [&](PeriodicTriMesh::VertexHandle vh) -> std::uint16_t {
			return mesh.property(inLockProp, vh);
		};
		auto setLock = [&](PeriodicTriMesh::VertexHandle vh, std::uint16_t Lbit) {
			mesh.property(inLockProp, vh) = Lbit;
		};
		auto outsideAxis = [&](double wa, int a) -> int {
			// -1 inside/on-plane, 0 outside below 0, 1 outside above L.
			if (wa < 0.0)
				return 0;
			if (wa > period[a])
				return 1;
			return -1;
		};

		int nOutsideCuts = 0;
		for (int axis = 0; axis < 3; ++axis) {
			std::vector<PeriodicTriMesh::EdgeHandle> toSplit;
			for (auto eit = mesh.edges_begin(); eit != mesh.edges_end(); ++eit) {
				if (mesh.status(*eit).deleted())
					continue;
				auto he = mesh.halfedge_handle(*eit, 0);
				auto v0 = mesh.from_vertex_handle(he);
				auto v1 = mesh.to_vertex_handle(he);
				if (!v0.is_valid() || !v1.is_valid() || mesh.status(v0).deleted() ||
					mesh.status(v1).deleted())
					continue;
				const double a0 = static_cast<double>(mesh.point(v0)[axis]);
				const double a1 = static_cast<double>(mesh.point(v1)[axis]);
				const int o0 = outsideAxis(a0, axis);
				const int o1 = outsideAxis(a1, axis);
				// Exactly one end strictly outside [0,L] ⇒ edge crosses 0 or L.
				if ((o0 < 0) == (o1 < 0))
					continue;
				toSplit.push_back(*eit);
			}
			for (auto eh : toSplit) {
				if (!eh.is_valid() || mesh.status(eh).deleted())
					continue;
				auto he = mesh.halfedge_handle(eh, 0);
				auto vFrom = mesh.from_vertex_handle(he);
				auto vTo = mesh.to_vertex_handle(he);
				if (!vFrom.is_valid() || !vTo.is_valid() || mesh.status(vFrom).deleted() ||
					mesh.status(vTo).deleted())
					continue;
				const Eigen::Vector3d p0 = toEig(mesh.point(vFrom));
				const Eigen::Vector3d p1 = toEig(mesh.point(vTo));
				const double a0 = p0[axis];
				const double a1 = p1[axis];
				const int o0 = outsideAxis(a0, axis);
				const int o1 = outsideAxis(a1, axis);
				if ((o0 < 0) == (o1 < 0))
					continue;
				const int oOut = (o0 >= 0) ? o0 : o1;
				const double cut = (oOut == 1) ? period[axis] : 0.0;
				const double denom = a1 - a0;
				if (std::abs(denom) < 1e-15)
					continue;
				double t = (cut - a0) / denom;
				// New cut at the plane — never snap an endpoint onto 0/L.
				if (t < 1e-6)
					t = 1e-6;
				else if (t > 1.0 - 1e-6)
					t = 1.0 - 1e-6;
				PeriodicTriMesh::Point cpt;
				for (int k = 0; k < 3; ++k)
					cpt[k] = static_cast<DefaultTriMesh::Scalar>((1.0 - t) * p0[k] +
																 t * p1[k]);
				cpt[axis] = static_cast<DefaultTriMesh::Scalar>(cut);
				std::uint16_t Lshare = static_cast<std::uint16_t>(
					(getLock(vFrom) & getLock(vTo)) |
					static_cast<std::uint16_t>(kLockPx << axis));
				// If the cut lands on another period / centre plane, lock it there too.
				for (int b = 0; b < 3; ++b) {
					if (b == axis)
						continue;
					const double b0 = p0[b];
					const double b1 = p1[b];
					const bool sharedPe =
						(getLock(vFrom) & getLock(vTo) &
						 static_cast<std::uint16_t>(kLockPx << b)) != 0;
					const bool exactPe =
						(b0 == b1 && (b0 == 0.0 || b0 == period[b]));
					const bool sharedMi =
						(getLock(vFrom) & getLock(vTo) &
						 static_cast<std::uint16_t>(kLockCx << b)) != 0;
					const bool exactMi = (b0 == b1 && b0 == c[b]);
					if (exactPe || sharedPe) {
						const bool atL =
							exactPe ? (b0 == period[b])
									: (0.5 * (b0 + b1) >= 0.5 * period[b]);
						cpt[b] = static_cast<DefaultTriMesh::Scalar>(atL ? period[b]
																		: 0.0);
						Lshare = static_cast<std::uint16_t>(
							Lshare | static_cast<std::uint16_t>(kLockPx << b));
					} else if (exactMi || sharedMi) {
						cpt[b] = static_cast<DefaultTriMesh::Scalar>(c[b]);
						Lshare = static_cast<std::uint16_t>(
							Lshare | static_cast<std::uint16_t>(kLockCx << b));
					}
				}
				// Exact centre-plane hit on the cut axis itself (rare for period cut).
				if (cut == c[axis])
					Lshare = static_cast<std::uint16_t>(
						Lshare | static_cast<std::uint16_t>(kLockCx << axis));
				auto nv = mesh.split(eh, cpt);
				setLock(nv, Lshare);
				++nOutsideCuts;
			}
		}
		if (nOutsideCuts > 0)
			std::cerr << "[sym] outside-period edge cuts=" << nOutsideCuts
					  << " (free copies left outside; not clamped to pe)\n";

		int nOutsideFaces = 0;
		for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
			if (mesh.status(*fit).deleted())
				continue;
			bool outside = false;
			for (auto vh : mesh.fv_range(*fit)) {
				const Eigen::Vector3d pw = toEig(mesh.point(vh));
				for (int a = 0; a < 3; ++a) {
					if (pw[a] < 0.0 || pw[a] > period[a]) {
						outside = true;
						break;
					}
				}
				if (outside)
					break;
			}
			if (outside) {
				mesh.delete_face(*fit, true);
				++nOutsideFaces;
			}
		}
		if (nOutsideFaces > 0) {
			mesh.garbage_collection();
			// GC compacts; rebind by name in case the handle was invalidated.
			if (!mesh.get_property_handle(inLockProp, "v:inSymLock"))
				mesh.add_property(inLockProp, "v:inSymLock");
			std::cerr << "[sym] dropped " << nOutsideFaces
					  << " faces touching verts outside [0,L]\n";
		}

		int nPe = 0;
		for (auto vh : mesh.vertices()) {
			if (mesh.status(vh).deleted())
				continue;
			auto p = mesh.point(vh);
			std::uint16_t Lbit = mesh.property(inLockProp, vh);
			// Exact 0/L only — never move free verts, never distance-snap.
			for (int a = 0; a < 3; ++a) {
				const double wa = static_cast<double>(p[a]);
				if (wa == 0.0 || wa == period[a])
					Lbit = static_cast<std::uint16_t>(
						Lbit | static_cast<std::uint16_t>(kLockPx << a));
			}
			mesh.property(inLockProp, vh) = Lbit;
			if (Lbit & 0x038)
				++nPe;
		}
		std::cerr << "[sym] period-cut open cell: nv=" << mesh.n_vertices()
				  << " peLocked=" << nPe << " (pe stamped on exact 0/L only)\n";
		if (std::getenv("XTPMS_TRACE_PE499")) {
			// Open-mesh star of surviving idx 499 and any pe_z@L verts near its xy.
			auto dumpOpenRing = [&](int iv, const char *tag) {
				if (iv < 0 || iv >= static_cast<int>(mesh.n_vertices()))
					return;
				auto vh = mesh.vertex_handle(iv);
				if (!vh.is_valid() || mesh.status(vh).deleted())
					return;
				const auto p = toEig(mesh.point(vh));
				std::cerr << "[trace499] OPEN-RING " << tag << " v=" << iv << " world=("
						  << p[0] << "," << p[1] << "," << p[2] << ") faces:";
				int n = 0;
				for (auto he : mesh.voh_range(vh)) {
					if (!he.is_valid() || mesh.is_boundary(he))
						continue;
					auto fh = mesh.face_handle(he);
					if (!fh.is_valid())
						continue;
					int opp[2] = {-1, -1}, oi = 0;
					for (auto fv : mesh.fv_range(fh)) {
						if (fv.idx() == iv)
							continue;
						if (oi < 2)
							opp[oi++] = fv.idx();
					}
					std::cerr << " [" << n++ << "]f" << fh.idx() << "=(" << iv << ","
							  << opp[0] << "," << opp[1] << ")";
				}
				std::cerr << " | n=" << n << "\n";
			};
			dumpOpenRing(499, "idx499");
			// 499 sits on pe_z: OPEN must keep both 499@L and 499@0 images. Their
			// faces (translate 0-image by +L on z) should union to INPUT's 8 once.
			const double tx = 0.859992, ty = 0.994985, tz = period[2];
			int vL = -1, v0 = -1;
			for (auto vh : mesh.vertices()) {
				if (mesh.status(vh).deleted())
					continue;
				const auto p = toEig(mesh.point(vh));
				if (std::hypot(p[0] - tx, p[1] - ty) > 1e-3)
					continue;
				if (std::abs(p[2] - tz) <= 1e-8)
					vL = vh.idx();
				else if (std::abs(p[2]) <= 1e-8)
					v0 = vh.idx();
			}
			if (vL >= 0)
				dumpOpenRing(vL, "499@L");
			if (v0 >= 0)
				dumpOpenRing(v0, "499@0");
			std::cerr << "[trace499] OPEN 499 images: vL=" << vL << " v0=" << v0
					  << " (union of rings should match INPUT 8 faces once)\n";
		}
	}

	// ---- Phase B: mirror clip at x/y/z=c — ordinary plane SH, no period wrap.
	// Keep [c,L]^3. New cut verts get mi; pe is inherited from stamped locks.
	std::vector<Eigen::Vector3d> oct;
	std::vector<std::array<bool, 3>> onMirror;
	std::vector<std::array<bool, 3>> onPeriodic;
	// Subset of onPeriodic: vertices that lie on an actual open boundary edge
	// of the cut fundamental patch. A periodic-plane interior vertex is not a
	// seam copy and must retain its own geometric degree of freedom.
	std::vector<std::array<bool, 3>> onPeriodicBoundary;
	// After splitUnitCell, OpenMesh vertex idx() can exceed n_vertices().
	int maxVIdx = 0;
	for (auto vh : mesh.vertices())
		maxVIdx = std::max(maxVIdx, vh.idx());
	std::vector<int> meshToOct(static_cast<std::size_t>(maxVIdx + 1), -1);

	// Mesh-edge cuts: share one SH vertex per (meshEdge, axis).
	struct MeshCutKey {
		int lo, hi, axis;
		bool operator<(const MeshCutKey &o) const {
			if (lo != o.lo)
				return lo < o.lo;
			if (hi != o.hi)
				return hi < o.hi;
			return axis < o.axis;
		}
	};
	// Cuts on edges between already-created octant verts (after prior clip axes).
	struct OctCutKey {
		int lo, hi, axis;
		bool operator<(const OctCutKey &o) const {
			if (lo != o.lo)
				return lo < o.lo;
			if (hi != o.hi)
				return hi < o.hi;
			return axis < o.axis;
		}
	};
	struct MixCutKey {
		int meshIdx, octId, axis;
		bool operator<(const MixCutKey &o) const {
			if (meshIdx != o.meshIdx)
				return meshIdx < o.meshIdx;
			if (octId != o.octId)
				return octId < o.octId;
			return axis < o.axis;
		}
	};
	std::map<MeshCutKey, int> meshCutCache;
	std::map<OctCutKey, int> octCutCache;
	std::map<MixCutKey, int> mixCutCache;

	// Provenance for each oct vert (debug duplicate pe ids without eps unify).
	struct OctOrigin {
		enum Kind : int { OrigMesh = 0, MeshCut = 1, OctCut = 2, MixCut = 3, LateNew = 4 };
		Kind kind = LateNew;
		int a = -1;	 // mesh idx / oct id / mesh idx
		int b = -1;	 // mesh idx / oct id / cut oct id
		int axis = -1;
		int meshFace = -1;
		int meshIdx = -1; // OrigMesh only
	};
	std::vector<OctOrigin> octOrigin;
	int clipFaceCounter = 0;

	// A domain vertex cannot be on q=0 and q=+/-half on the same axis. The
	// clipping caches can revisit a vertex through two boundary paths, so resolve
	// an impossible mi+pe combination from the coordinate that was constructed.
	auto resolveAxisFlagConflict = [&](Eigen::Vector3d &q, std::array<bool, 3> &mi,
									   std::array<bool, 3> &pe) {
		for (int a = 0; a < 3; ++a) {
			if (!mi[static_cast<std::size_t>(a)] || !pe[static_cast<std::size_t>(a)])
				continue;
			const double dMirror = std::abs(q[a]);
			const double dPeriodic = std::abs(std::abs(q[a]) - half[a]);
			if (dPeriodic <= dMirror)
				mi[static_cast<std::size_t>(a)] = false;
			else
				pe[static_cast<std::size_t>(a)] = false;
		}
	};

	auto forceFlags = [&](Eigen::Vector3d &q, std::array<bool, 3> &mi, std::array<bool, 3> &pe) {
		resolveAxisFlagConflict(q, mi, pe);
		for (int a = 0; a < 3; ++a) {
			if (mi[static_cast<std::size_t>(a)])
				q[a] = 0.0; // on mirror plane world=c
			// pe@L → +half (inside FD); pe@0 → -half (outside). Never fold 0-face
			// into L: that made OrigMesh pe@0/pe@L share one q and split domain links
			// (oct-dup 12903/12909 class → multi-fan → disk-splits).
			if (pe[static_cast<std::size_t>(a)])
				q[a] = (q[a] >= 0.0) ? half[a] : -half[a];
		}
	};

	auto orFlags = [&](int id, const std::array<bool, 3> &mi, const std::array<bool, 3> &pe) {
		for (int a = 0; a < 3; ++a) {
			onMirror[static_cast<std::size_t>(id)][static_cast<std::size_t>(a)] =
				onMirror[static_cast<std::size_t>(id)][static_cast<std::size_t>(a)] ||
				mi[static_cast<std::size_t>(a)];
			onPeriodic[static_cast<std::size_t>(id)][static_cast<std::size_t>(a)] =
				onPeriodic[static_cast<std::size_t>(id)][static_cast<std::size_t>(a)] ||
				pe[static_cast<std::size_t>(a)];
		}
		resolveAxisFlagConflict(oct[static_cast<std::size_t>(id)],
								onMirror[static_cast<std::size_t>(id)],
								onPeriodic[static_cast<std::size_t>(id)]);
		forceFlags(oct[static_cast<std::size_t>(id)], onMirror[static_cast<std::size_t>(id)],
				   onPeriodic[static_cast<std::size_t>(id)]);
	};

	auto newOct = [&](Eigen::Vector3d q, std::array<bool, 3> mi, std::array<bool, 3> pe,
					  OctOrigin origin) {
		forceFlags(q, mi, pe);
		const int id = static_cast<int>(oct.size());
		oct.push_back(q);
		onMirror.push_back(mi);
		onPeriodic.push_back(pe);
		origin.meshFace = clipFaceCounter;
		octOrigin.push_back(origin);
		return id;
	};

	auto origOct = [&](PeriodicTriMesh::VertexHandle vh, Eigen::Vector3d q,
					   std::array<bool, 3> mi, std::array<bool, 3> pe) {
		const int midx = vh.idx();
		if (midx >= 0 && midx < static_cast<int>(meshToOct.size()) &&
			meshToOct[static_cast<std::size_t>(midx)] >= 0) {
			const int id = meshToOct[static_cast<std::size_t>(midx)];
			orFlags(id, mi, pe);
			return id;
		}
		OctOrigin og;
		og.kind = OctOrigin::OrigMesh;
		og.meshIdx = midx;
		const int id = newOct(q, mi, pe, og);
		if (midx >= 0 && midx < static_cast<int>(meshToOct.size()))
			meshToOct[static_cast<std::size_t>(midx)] = id;
		return id;
	};

	struct PVert {
		int id = -1; // octant index once inside; exterior mesh verts stay -1
		PeriodicTriMesh::VertexHandle vh;
		Eigen::Vector3d q;
		std::array<bool, 3> mi{{false, false, false}};
		std::array<bool, 3> pe{{false, false, false}};
		bool fromMesh = true;
	};

	{
		int straddle = 0, allPos = 0, allNeg = 0;
		for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
			bool pos = false, neg = false;
			for (auto vh : mesh.fv_range(*fit)) {
				const double x = toEig(mesh.point(vh))[0] - c[0];
				if (x > 0.0)
					pos = true;
				if (x < 0.0)
					neg = true;
			}
			if (pos && neg)
				++straddle;
			else if (pos)
				++allPos;
			else
				++allNeg;
		}
		std::cerr << "[sym] pre-cut faces: straddleX=" << straddle << " allPos=" << allPos
				  << " allNeg=" << allNeg << " nv=" << mesh.n_vertices() << "\n";
	}

	std::vector<std::array<int, 3>> octFaces;
	int crossCount = 0, keepCount = 0;
	constexpr std::uint16_t kLockCx = 0x001, kLockPx = 0x008;
	// pe@0 +L fold into FD reverted: under Eighth, L is a mirror; pe@0+L lands at
	// L+δ outside the FD and overlaps mirror images of interior faces (v15:
	// pe0FoldFaces=1816, ratio≈5.16, χ=841). FD pe star must be the [c,L] half
	// after cutting faces that cross L along that mirror — not whole-face fold.
	for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
		++clipFaceCounter;
		std::vector<PVert> poly;
		// Mirror clip only: q = world - c, keep q >= 0. pe/mi from stamped locks
		// (period cut already separated 0/L). No wrapVector, no pe from soft distance.
		for (auto vh : mesh.fv_range(*fit)) {
			PVert v;
			v.vh = vh;
			v.fromMesh = true;
			const Eigen::Vector3d world = toEig(mesh.point(vh));
			v.q = world - c;
			std::uint16_t Lbit = 0;
			if (useLockProp && vh.is_valid() && !mesh.status(vh).deleted())
				Lbit = mesh.property(inLockProp, vh);
			for (int a = 0; a < 3; ++a) {
				const bool lockMi =
					(Lbit & static_cast<std::uint16_t>(kLockCx << a)) != 0;
				const bool lockPe =
					(Lbit & static_cast<std::uint16_t>(kLockPx << a)) != 0;
				if (lockMi || v.q[a] == 0.0) {
					v.mi[static_cast<std::size_t>(a)] = true;
					v.q[a] = 0.0;
				}
				if (lockPe) {
					v.pe[static_cast<std::size_t>(a)] = true;
					// 0-face pe is outside [c,L]; L-face pe stays at +half.
					v.q[a] = (world[a] >= c[a]) ? half[a] : -half[a];
				}
			}
			poly.push_back(v);
		}

		for (auto &v : poly) {
			bool inside = true;
			for (int a = 0; a < 3; ++a)
				if (v.q[a] < 0.0)
					inside = false;
			if (inside && v.fromMesh)
				v.id = origOct(v.vh, v.q, v.mi, v.pe);
		}

		for (int axis = 0; axis < 3 && !poly.empty(); ++axis) {
			std::vector<PVert> out;
			for (std::size_t i = 0; i < poly.size(); ++i) {
				PVert a = poly[i];
				PVert b = poly[(i + 1) % poly.size()];
				const double da = a.q[axis], db = b.q[axis];
				if (da >= 0.0) {
					++keepCount;
					if (da == 0.0)
						a.mi[static_cast<std::size_t>(axis)] = true;
					// Do not mint OrigMesh ids for pe@0 (q=-half on a pe axis) during
					// intermediate axis keeps — forceFlags used to fold those to +half
					// and collide with pe@L. Outside verts stay id=-1 until clipped away.
					bool outside = false;
					for (int aa = 0; aa < 3; ++aa)
						if (a.q[aa] < 0.0)
							outside = true;
					if (a.id < 0 && a.fromMesh && !outside)
						a.id = origOct(a.vh, a.q, a.mi, a.pe);
					else if (a.id < 0 && !outside) {
						OctOrigin og;
						og.kind = OctOrigin::LateNew;
						og.axis = axis;
						a.id = newOct(a.q, a.mi, a.pe, og);
					}
					out.push_back(a);
				}
				if ((da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0)) {
					++crossCount;
					const double t = da / (da - db);
					PVert q;
					q.fromMesh = false;
					q.q = a.q + t * (b.q - a.q);
					q.q[axis] = 0.0;
					q.mi[static_cast<std::size_t>(axis)] = true; // new mirror cut
					for (int o = 0; o < 3; ++o) {
						if (o == axis)
							continue;
						q.mi[static_cast<std::size_t>(o)] =
							a.mi[static_cast<std::size_t>(o)] &&
							b.mi[static_cast<std::size_t>(o)];
						// Inherit pe only when both ends share it.
						q.pe[static_cast<std::size_t>(o)] =
							a.pe[static_cast<std::size_t>(o)] &&
							b.pe[static_cast<std::size_t>(o)];
					}

					if (a.fromMesh && b.fromMesh) {
						MeshCutKey ck{std::min(a.vh.idx(), b.vh.idx()),
									  std::max(a.vh.idx(), b.vh.idx()), axis};
						auto it = meshCutCache.find(ck);
						if (it != meshCutCache.end()) {
							q.id = it->second;
							orFlags(q.id, q.mi, q.pe);
						} else {
							OctOrigin og;
							og.kind = OctOrigin::MeshCut;
							og.a = ck.lo;
							og.b = ck.hi;
							og.axis = axis;
							q.id = newOct(q.q, q.mi, q.pe, og);
							meshCutCache.emplace(ck, q.id);
						}
					} else if (!a.fromMesh && !b.fromMesh) {
						if (a.id < 0) {
							OctOrigin og;
							og.kind = OctOrigin::LateNew;
							og.axis = axis;
							a.id = newOct(a.q, a.mi, a.pe, og);
						}
						if (b.id < 0) {
							OctOrigin og;
							og.kind = OctOrigin::LateNew;
							og.axis = axis;
							b.id = newOct(b.q, b.mi, b.pe, og);
						}
						OctCutKey ck{std::min(a.id, b.id), std::max(a.id, b.id), axis};
						auto it = octCutCache.find(ck);
						if (it != octCutCache.end()) {
							q.id = it->second;
							orFlags(q.id, q.mi, q.pe);
						} else {
							OctOrigin og;
							og.kind = OctOrigin::OctCut;
							og.a = ck.lo;
							og.b = ck.hi;
							og.axis = axis;
							q.id = newOct(q.q, q.mi, q.pe, og);
							octCutCache.emplace(ck, q.id);
						}
					} else {
						const PVert &meshEnd = a.fromMesh ? a : b;
						PVert &cutEnd = a.fromMesh ? b : a;
						if (cutEnd.id < 0) {
							OctOrigin og;
							og.kind = OctOrigin::LateNew;
							og.axis = axis;
							cutEnd.id = newOct(cutEnd.q, cutEnd.mi, cutEnd.pe, og);
						}
						MixCutKey ck{meshEnd.vh.idx(), cutEnd.id, axis};
						auto it = mixCutCache.find(ck);
						if (it != mixCutCache.end()) {
							q.id = it->second;
							orFlags(q.id, q.mi, q.pe);
						} else {
							OctOrigin og;
							og.kind = OctOrigin::MixCut;
							og.a = ck.meshIdx;
							og.b = ck.octId;
							og.axis = axis;
							q.id = newOct(q.q, q.mi, q.pe, og);
							mixCutCache.emplace(ck, q.id);
						}
					}
					out.push_back(q);
				}
			}
			poly.swap(out);
		}
		if (poly.size() < 3)
			continue;
		for (auto &v : poly) {
			if (v.id < 0) {
				if (v.fromMesh)
					v.id = origOct(v.vh, v.q, v.mi, v.pe);
				else {
					OctOrigin og;
					og.kind = OctOrigin::LateNew;
					v.id = newOct(v.q, v.mi, v.pe, og);
				}
			}
		}
		for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
			const int a = poly[0].id, b = poly[i].id, d = poly[i + 1].id;
			if (a != b && b != d && a != d)
				octFaces.push_back({a, b, d});
		}
	}

	// Diagonal flags for Oh (x=y, y=z); Eighth leaves them false.
	// Cubic48: same period+axis-mirror two-phase, then diagonal clip below.
	std::vector<std::array<bool, 2>> onDiag(oct.size(), std::array<bool, 2>{{false, false}});

	std::cerr << "[sym] mirror-clip [c,L]^3: v=" << oct.size() << " f=" << octFaces.size()
			  << " meshCuts=" << meshCutCache.size() << " octCuts=" << octCutCache.size()
			  << " mixCuts=" << mixCutCache.size() << " cross=" << crossCount
			  << " keep=" << keepCount << " peFaceKeepSign=1\n";

	// Exact-duplicate oct positions (no eps): report provenance — pe-corner split root cause.
	{
		const char *kindName[] = {"OrigMesh", "MeshCut", "OctCut", "MixCut", "LateNew"};
		std::map<std::array<double, 3>, std::vector<int>> byPos;
		for (int i = 0; i < static_cast<int>(oct.size()); ++i) {
			const auto &q = oct[static_cast<std::size_t>(i)];
			byPos[{q[0], q[1], q[2]}].push_back(i);
		}
		int nDupGroups = 0, nDupVerts = 0;
		for (const auto &kv : byPos) {
			if (kv.second.size() < 2)
				continue;
			++nDupGroups;
			nDupVerts += static_cast<int>(kv.second.size());
			if (nDupGroups > 24)
				continue;
			std::cerr << "[sym] oct-dup group n=" << kv.second.size() << " q=(" << kv.first[0]
					  << "," << kv.first[1] << "," << kv.first[2] << ")\n";
			for (int id : kv.second) {
				const auto &og = octOrigin[static_cast<std::size_t>(id)];
				const auto &pe = onPeriodic[static_cast<std::size_t>(id)];
				const auto &mi = onMirror[static_cast<std::size_t>(id)];
				std::cerr << "[sym]   oct=" << id << " kind=" << kindName[og.kind]
						  << " a=" << og.a << " b=" << og.b << " axis=" << og.axis
						  << " meshFace=" << og.meshFace << " meshIdx=" << og.meshIdx
						  << " pe=(" << pe[0] << pe[1] << pe[2] << ") mi=(" << mi[0] << mi[1]
						  << mi[2] << ")";
				if (og.kind == OctOrigin::OrigMesh && og.meshIdx >= 0) {
					PeriodicTriMesh::VertexHandle vh(og.meshIdx);
					if (vh.is_valid() && og.meshIdx <= maxVIdx &&
						!mesh.status(vh).deleted()) {
						const Eigen::Vector3d wp = toEig(mesh.point(vh));
						std::uint16_t Lb = 0;
						if (useLockProp)
							Lb = mesh.property(inLockProp, vh);
						std::cerr << " meshWorld=(" << wp[0] << "," << wp[1] << "," << wp[2]
								  << ") lock=0x" << std::hex << Lb << std::dec;
					}
				}
				std::cerr << "\n";
			}
		}
		if (nDupGroups > 0)
			std::cerr << "[sym] oct-dup summary groups=" << nDupGroups
					  << " verts=" << nDupVerts << "\n";
	}

	// ---- 1b. Oh: further cut by diagonal mirrors to 0 <= x <= y <= z (centred).
	if (mode == OrthoSymmetryMode::Cubic48) {
		auto forceDiag = [&](int id) {
			auto &q = oct[static_cast<std::size_t>(id)];
			auto &d = onDiag[static_cast<std::size_t>(id)];
			if (d[0]) {
				const double m = 0.5 * (q[0] + q[1]);
				q[0] = m;
				q[1] = m;
			}
			if (d[1]) {
				const double m = 0.5 * (q[1] + q[2]);
				q[1] = m;
				q[2] = m;
			}
			forceFlags(q, onMirror[static_cast<std::size_t>(id)],
					   onPeriodic[static_cast<std::size_t>(id)]);
		};
		auto orDiag = [&](int id, const std::array<bool, 2> &d) {
			onDiag[static_cast<std::size_t>(id)][0] =
				onDiag[static_cast<std::size_t>(id)][0] || d[0];
			onDiag[static_cast<std::size_t>(id)][1] =
				onDiag[static_cast<std::size_t>(id)][1] || d[1];
			forceDiag(id);
		};
		struct DiagCutKey {
			int lo, hi, plane; // plane 0: x=y (keep y>=x), 1: y=z (keep z>=y)
			bool operator<(const DiagCutKey &o) const {
				if (lo != o.lo)
					return lo < o.lo;
				if (hi != o.hi)
					return hi < o.hi;
				return plane < o.plane;
			}
		};
		std::map<DiagCutKey, int> diagCutCache;
		auto clipDiag = [&](int plane) {
			std::vector<std::array<int, 3>> outFaces;
			outFaces.reserve(octFaces.size());
			for (const auto &f : octFaces) {
				struct DV {
					int id;
					Eigen::Vector3d q;
					std::array<bool, 3> mi;
					std::array<bool, 3> pe;
					std::array<bool, 2> di;
				};
				std::vector<DV> poly;
				for (int k = 0; k < 3; ++k) {
					const int id = f[static_cast<std::size_t>(k)];
					DV v;
					v.id = id;
					v.q = oct[static_cast<std::size_t>(id)];
					v.mi = onMirror[static_cast<std::size_t>(id)];
					v.pe = onPeriodic[static_cast<std::size_t>(id)];
					v.di = onDiag[static_cast<std::size_t>(id)];
					poly.push_back(v);
				}
				auto side = [&](const Eigen::Vector3d &q) {
					if (plane == 0)
						return q[1] - q[0]; // keep >= 0  (y >= x)
					return q[2] - q[1];     // keep >= 0  (z >= y)
				};
				// Keep a tiny diagonal endpoint snap: remesh locks x=y/y=z verts but does not
				// split residual diagonal straddles in the full cell (axis splits only).
				constexpr double diagTEps = 1e-4;
				for (std::size_t i = 0; i < poly.size(); ++i) {
					DV &a = poly[i];
					DV &b = poly[(i + 1) % poly.size()];
					const double da = side(a.q), db = side(b.q);
					if (!((da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0)))
						continue;
					const double t = da / (da - db);
					auto snapDiag = [&](DV &v) {
						v.di[static_cast<std::size_t>(plane)] = true;
						if (plane == 0) {
							const double m = 0.5 * (v.q[0] + v.q[1]);
							v.q[0] = m;
							v.q[1] = m;
						} else {
							const double m = 0.5 * (v.q[1] + v.q[2]);
							v.q[1] = m;
							v.q[2] = m;
						}
						forceFlags(v.q, v.mi, v.pe);
						orDiag(v.id, v.di);
					};
					if (t <= diagTEps)
						snapDiag(a);
					else if (t >= 1.0 - diagTEps)
						snapDiag(b);
				}
				std::vector<DV> clipped;
				for (std::size_t i = 0; i < poly.size(); ++i) {
					DV a = poly[i];
					DV b = poly[(i + 1) % poly.size()];
					const double da = side(a.q), db = side(b.q);
					if (da >= 0.0) {
						if (da == 0.0)
							a.di[static_cast<std::size_t>(plane)] = true;
						orDiag(a.id, a.di);
						clipped.push_back(a);
					}
					if ((da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0)) {
						const double t = da / (da - db);
						DV qv;
						qv.q = a.q + t * (b.q - a.q);
						qv.mi = {{false, false, false}};
						qv.pe = {{false, false, false}};
						qv.di = {{false, false}};
						for (int o = 0; o < 3; ++o) {
							qv.mi[static_cast<std::size_t>(o)] =
								a.mi[static_cast<std::size_t>(o)] && b.mi[static_cast<std::size_t>(o)];
							qv.pe[static_cast<std::size_t>(o)] =
								a.pe[static_cast<std::size_t>(o)] && b.pe[static_cast<std::size_t>(o)];
						}
						qv.di[0] = a.di[0] && b.di[0];
						qv.di[1] = a.di[1] && b.di[1];
						qv.di[static_cast<std::size_t>(plane)] = true;
						if (plane == 0) {
							const double m = 0.5 * (qv.q[0] + qv.q[1]);
							qv.q[0] = m;
							qv.q[1] = m;
						} else {
							const double m = 0.5 * (qv.q[1] + qv.q[2]);
							qv.q[1] = m;
							qv.q[2] = m;
						}
						forceFlags(qv.q, qv.mi, qv.pe);
						DiagCutKey ck{std::min(a.id, b.id), std::max(a.id, b.id), plane};
						auto it = diagCutCache.find(ck);
						if (it != diagCutCache.end()) {
							qv.id = it->second;
							orFlags(qv.id, qv.mi, qv.pe);
							orDiag(qv.id, qv.di);
						} else {
							OctOrigin og;
							og.kind = OctOrigin::OctCut;
							og.a = ck.lo;
							og.b = ck.hi;
							og.axis = plane;
							qv.id = newOct(qv.q, qv.mi, qv.pe, og);
							onDiag.push_back(qv.di);
							forceDiag(qv.id);
							diagCutCache.emplace(ck, qv.id);
						}
						clipped.push_back(qv);
					}
				}
				if (clipped.size() < 3)
					continue;
				for (std::size_t i = 1; i + 1 < clipped.size(); ++i) {
					const int a = clipped[0].id, b = clipped[i].id, d = clipped[i + 1].id;
					if (a != b && b != d && a != d)
						outFaces.push_back({a, b, d});
				}
			}
			octFaces.swap(outFaces);
		};
		clipDiag(0); // y >= x
		clipDiag(1); // z >= y
		std::cerr << "[sym] cubic FD (0<=x<=y<=z): v=" << oct.size() << " f=" << octFaces.size()
				  << " diagCuts=" << diagCutCache.size() << "\n";
	}

	nPatch_ = static_cast<int>(oct.size());
	patchPos_ = oct;
	onMirror_ = onMirror;
	onPeriodic_ = onPeriodic;
	onDiag_ = onDiag;

	auto triArea = [](const Eigen::Vector3d &a, const Eigen::Vector3d &b,
					  const Eigen::Vector3d &c0) {
		return 0.5 * (b - a).cross(c0 - a).norm();
	};
	// Drop near-zero domain faces before stats/orbit. Snapping onto mirror edges can
	// collapse a triangle onto the intersection line; orbiting that scrap creates
	// disconnected ribbons (χ=+2 islands) while total χ stays unchanged.
	{
		std::vector<std::array<int, 3>> kept;
		kept.reserve(octFaces.size());
		int degenerateSkipped = 0;
		for (const auto &f : octFaces) {
			const double a = triArea(oct[static_cast<std::size_t>(f[0])],
									 oct[static_cast<std::size_t>(f[1])],
									 oct[static_cast<std::size_t>(f[2])]);
			if (a <= 1e-14) {
				++degenerateSkipped;
				continue;
			}
			kept.push_back(f);
		}
		if (degenerateSkipped > 0)
			std::cerr << "[sym] skipped " << degenerateSkipped
					  << " near-zero-area domain faces before orbit\n";
		octFaces.swap(kept);
	}
	// Coordinate membership on 0/L is insufficient to decide a periodic weld.
	// Mark only vertices incident to an open patch edge lying in that period
	// plane. Interior edges on the plane may be tangential contacts and must not
	// be collapsed into the same vertex orbit.
	onPeriodicBoundary.assign(oct.size(), std::array<bool, 3>{{false, false, false}});
	{
		std::map<std::pair<int, int>, int> edgeCount;
		for (const auto &f : octFaces)
			for (int e = 0; e < 3; ++e) {
				int a = f[static_cast<std::size_t>(e)];
				int b = f[static_cast<std::size_t>((e + 1) % 3)];
				if (a > b)
					std::swap(a, b);
				++edgeCount[{a, b}];
			}
		for (const auto &kv : edgeCount) {
			if (kv.second != 1)
				continue;
			const int a = kv.first.first, b = kv.first.second;
			for (int axis = 0; axis < 3; ++axis) {
				if (!onPeriodic[static_cast<std::size_t>(a)][static_cast<std::size_t>(axis)] ||
					!onPeriodic[static_cast<std::size_t>(b)][static_cast<std::size_t>(axis)])
					continue;
				onPeriodicBoundary[static_cast<std::size_t>(a)][static_cast<std::size_t>(axis)] = true;
				onPeriodicBoundary[static_cast<std::size_t>(b)][static_cast<std::size_t>(axis)] = true;
			}
		}
	}
	int nPeriodicBoundaryVerts = 0;
	for (const auto &flags : onPeriodicBoundary)
		if (flags[0] || flags[1] || flags[2])
			++nPeriodicBoundaryVerts;
	std::cerr << "[sym] periodic cut-boundary verts=" << nPeriodicBoundaryVerts
			  << " / plane-tagged=" << oct.size() - nPeriodicBoundaryVerts << " internal-or-contact\n";
	// From this point on, a period flag means an actual cut-boundary copy.
	// Plane contact/interior vertices remain ordinary geometric DOFs and may
	// move away from 0/L during optimization.
	onPeriodic = onPeriodicBoundary;
	onPeriodic_ = onPeriodic;

	// pe/mi membership comes from the locksIn vector (ADC retags from coordinates
	// before each rebuild). Do not invent pe from open-silhouette / face majority.
	double domainArea = 0.0;
	for (const auto &f : octFaces)
		domainArea += triArea(oct[static_cast<std::size_t>(f[0])],
							  oct[static_cast<std::size_t>(f[1])],
							  oct[static_cast<std::size_t>(f[2])]);
	if (stats) {
		stats->domainArea = domainArea;
		stats->domainFaces = static_cast<int>(octFaces.size());
		stats->domainMesh.clear();
		stats->domainMesh.setHalfPeriod(mesh.halfPeriod());
		std::vector<PeriodicTriMesh::VertexHandle> dvhs;
		dvhs.reserve(oct.size());
		for (const auto &q : oct)
			dvhs.push_back(stats->domainMesh.add_vertex(
				DefaultTriMesh::Point(static_cast<float>(q[0] + c[0]),
									  static_cast<float>(q[1] + c[1]),
									  static_cast<float>(q[2] + c[2]))));
		for (const auto &f : octFaces)
			stats->domainMesh.add_face(dvhs[static_cast<std::size_t>(f[0])],
									   dvhs[static_cast<std::size_t>(f[1])],
									   dvhs[static_cast<std::size_t>(f[2])]);
	}

	if (const char *patchPath = std::getenv("XTPMS_SYM_PATCH")) {
		std::ofstream fh(patchPath);
		for (const auto &q : oct)
			fh << "v " << (q[0] + c[0]) << " " << (q[1] + c[1]) << " " << (q[2] + c[2]) << "\n";
		for (const auto &f : octFaces)
			fh << "f " << (f[0] + 1) << " " << (f[1] + 1) << " " << (f[2] + 1) << "\n";
	}

	// Fast probe dumps (splitUnitCell + octant). Env XTPMS_OCTANT_PROBE=1.
	// Early-return (skip orbit) only when TRACE_PE499 is unset — TRACE needs full weld.
	if (std::getenv("XTPMS_OCTANT_PROBE")) {
		// 1) Area breakdown: post-split open cell vs domain×8; pe / mi / overhang buckets.
		double inputArea = 0.0;
		for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
			auto fv = mesh.cfv_iter(*fit);
			Eigen::Vector3d a = toEig(mesh.point(*fv)); ++fv;
			Eigen::Vector3d b = toEig(mesh.point(*fv)); ++fv;
			Eigen::Vector3d cc = toEig(mesh.point(*fv));
			inputArea += 0.5 * (b - a).cross(cc - a).norm();
		}
		double areaPe = 0, areaMi = 0, areaOver = 0, areaInterior = 0;
		int nPe = 0, nMi = 0, nOver = 0, nInterior = 0;
		for (const auto &f : octFaces) {
			const Eigen::Vector3d &qa = oct[static_cast<std::size_t>(f[0])];
			const Eigen::Vector3d &qb = oct[static_cast<std::size_t>(f[1])];
			const Eigen::Vector3d &qc = oct[static_cast<std::size_t>(f[2])];
			const double atri = 0.5 * (qb - qa).cross(qc - qa).norm();
			bool pe = false, mi = false, over = false;
			for (int k = 0; k < 3; ++k) {
				const int id = f[static_cast<std::size_t>(k)];
				const auto &ppe = onPeriodic[static_cast<std::size_t>(id)];
				const auto &pmi = onMirror[static_cast<std::size_t>(id)];
				if (ppe[0] || ppe[1] || ppe[2])
					pe = true;
				if (pmi[0] || pmi[1] || pmi[2])
					mi = true;
				// Overhang past period L: world = q+c > period (from skip −L pe@L faces).
				const Eigen::Vector3d w = oct[static_cast<std::size_t>(id)] + c;
				for (int ax = 0; ax < 3; ++ax)
					if (w[ax] > period[ax] + 1e-8)
						over = true;
			}
			if (over) {
				areaOver += atri;
				++nOver;
			} else if (pe) {
				areaPe += atri;
				++nPe;
			} else if (mi) {
				areaMi += atri;
				++nMi;
			} else {
				areaInterior += atri;
				++nInterior;
			}
		}
		const double excess = domainArea * 8 - inputArea;
		std::cerr << "[octant-probe] domainArea=" << domainArea
				  << " domainArea*8=" << (domainArea * 8)
				  << " postSplitOpenArea=" << inputArea
				  << " ratio(domain*8/open)=" << ((inputArea > 0) ? (domainArea * 8 / inputArea) : 0.0)
				  << " excess=" << excess
				  << " domainFaces=" << octFaces.size() << " domainVerts=" << oct.size() << "\n";
		std::cerr << "[octant-probe] areaBuckets: peTouch n=" << nPe << " a=" << areaPe
				  << " | miTouch(no pe) n=" << nMi << " a=" << areaMi
				  << " | overhangPastL n=" << nOver << " a=" << areaOver
				  << " | interior n=" << nInterior << " a=" << areaInterior
				  << " | overhang*8=" << (areaOver * 8) << " (vs excess " << excess << ")\n";
		// Deficit vs |ratio-1|<1e-6: open faces wholly in [0,c) (lost to FD) vs
		// domain pe stubs that 8-copy would double-count on pe planes.
		double openLow = 0, openPe0 = 0, openPeL = 0, openCrossC = 0;
		double openPe0Only = 0, clipKeepSum = 0, clipLostSum = 0;
		int nLow = 0, nPe0 = 0, nPeL = 0, nCrossC = 0, nPe0Only = 0;
		struct DefFace {
			int id[3];
			double openA = 0, keepA = 0, lostA = 0;
			bool pe0 = false, peL = false, allLow = false, crossC = false;
			bool touch499orbit = false;
		};
		std::vector<DefFace> defFaces;
		auto clipKeepArea = [&](const Eigen::Vector3d pIn[3]) -> double {
			// Area of triangle kept by q=world-c >= 0 on all axes (FD [c,L]).
			std::vector<Eigen::Vector3d> poly = {pIn[0], pIn[1], pIn[2]};
			for (int axis = 0; axis < 3; ++axis) {
				std::vector<Eigen::Vector3d> out;
				for (std::size_t i = 0; i < poly.size(); ++i) {
					const Eigen::Vector3d &a = poly[i];
					const Eigen::Vector3d &b = poly[(i + 1) % poly.size()];
					const double da = a[axis] - c[axis], db = b[axis] - c[axis];
					if (da >= 0.0)
						out.push_back(a);
					if ((da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0)) {
						const double t = da / (da - db);
						Eigen::Vector3d q = a + t * (b - a);
						q[axis] = c[axis];
						out.push_back(q);
					}
				}
				poly.swap(out);
				if (poly.size() < 3)
					return 0.0;
			}
			double area = 0.0;
			for (std::size_t i = 1; i + 1 < poly.size(); ++i)
				area += 0.5 * (poly[i] - poly[0]).cross(poly[i + 1] - poly[0]).norm();
			return area;
		};
		for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
			Eigen::Vector3d p[3];
			int ids[3] = {-1, -1, -1};
			int k = 0;
			bool pe0 = false, peL = false;
			double amin[3] = {1e300, 1e300, 1e300}, amax[3] = {-1e300, -1e300, -1e300};
			for (auto vh : mesh.fv_range(*fit)) {
				p[k] = toEig(mesh.point(vh));
				ids[k] = vh.idx();
				std::uint16_t Lb = 0;
				if (useLockProp && vh.is_valid())
					Lb = mesh.property(inLockProp, vh);
				for (int a = 0; a < 3; ++a) {
					amin[a] = std::min(amin[a], p[k][a]);
					amax[a] = std::max(amax[a], p[k][a]);
					if ((Lb & static_cast<std::uint16_t>(0x008 << a)) && p[k][a] == 0.0)
						pe0 = true;
					if ((Lb & static_cast<std::uint16_t>(0x008 << a)) && p[k][a] == period[a])
						peL = true;
				}
				++k;
			}
			if (k != 3)
				continue;
			const double atri = 0.5 * (p[1] - p[0]).cross(p[2] - p[0]).norm();
			bool allLow = true, crossC = false;
			for (int a = 0; a < 3; ++a) {
				if (amax[a] >= c[a])
					allLow = false;
				if (amin[a] < c[a] && amax[a] > c[a])
					crossC = true;
			}
			const double keepA = clipKeepArea(p);
			const double lostA = atri - keepA;
			clipKeepSum += keepA;
			clipLostSum += lostA;
			if (allLow) {
				openLow += atri;
				++nLow;
			}
			if (crossC) {
				openCrossC += atri;
				++nCrossC;
			}
			if (pe0) {
				openPe0 += atri;
				++nPe0;
			}
			if (peL) {
				openPeL += atri;
				++nPeL;
			}
			if (pe0 && !peL) {
				openPe0Only += atri;
				++nPe0Only;
			}
			bool touch499orbit = false;
			for (int t = 0; t < 3; ++t) {
				const int id = ids[t];
				if (id == 496 || id == 497 || id == 498 || id == 499)
					touch499orbit = true;
				// pe@0 images of 499 created in Phase2 land at other idxs; mark via coords.
				if (std::abs(p[t][0] - 0.859992) < 1e-4 && std::abs(p[t][1] - 0.994985) < 1e-4 &&
					(std::abs(p[t][2] - 0.0) < 1e-8 || std::abs(p[t][2] - period[2]) < 1e-8))
					touch499orbit = true;
			}
			if (lostA > 1e-12 || (pe0 && !peL) || touch499orbit) {
				DefFace df;
				df.id[0] = ids[0];
				df.id[1] = ids[1];
				df.id[2] = ids[2];
				df.openA = atri;
				df.keepA = keepA;
				df.lostA = lostA;
				df.pe0 = pe0;
				df.peL = peL;
				df.allLow = allLow;
				df.crossC = crossC;
				df.touch499orbit = touch499orbit;
				defFaces.push_back(df);
			}
		}
		std::cerr << "[octant-probe] openSplit: allBelowC n=" << nLow << " a=" << openLow
				  << " | crossC n=" << nCrossC << " a=" << openCrossC
				  << " | pe0Touch n=" << nPe0 << " a=" << openPe0
				  << " | peLTouch n=" << nPeL << " a=" << openPeL
				  << " | pe0Only n=" << nPe0Only << " a=" << openPe0Only
				  << " | deficit(open-domain*8)=" << (-excess)
				  << " | pe0-peL areaDelta=" << (openPe0 - openPeL) << "\n";
		std::cerr << "[octant-probe] clipCheck: keepSum=" << clipKeepSum
				  << " lostSum=" << clipLostSum << " domainArea=" << domainArea
				  << " keep-domain=" << (clipKeepSum - domainArea)
				  << " | 1-ratio=" << (1.0 - ((inputArea > 0) ? (domainArea * 8 / inputArea) : 0.0))
				  << "\n";
		// Rank faces by area lost to [c,L] clip; these are the deficit sources if
		// their mirror images are not already represented in the FD.
		std::sort(defFaces.begin(), defFaces.end(),
				  [](const DefFace &a, const DefFace &b) { return a.lostA > b.lostA; });
		const int nDump = std::min(static_cast<int>(defFaces.size()), 25);
		std::cerr << "[octant-probe] deficitFaces top" << nDump << " by lostA (open-keep):\n";
		for (int i = 0; i < nDump; ++i) {
			const auto &df = defFaces[static_cast<std::size_t>(i)];
			std::cerr << "  [" << i << "] ids=(" << df.id[0] << "," << df.id[1] << "," << df.id[2]
					  << ") open=" << df.openA << " keep=" << df.keepA << " lost=" << df.lostA
					  << " pe0=" << (df.pe0 ? 1 : 0) << " peL=" << (df.peL ? 1 : 0)
					  << " allLow=" << (df.allLow ? 1 : 0) << " crossC=" << (df.crossC ? 1 : 0)
					  << " star499=" << (df.touch499orbit ? 1 : 0) << "\n";
		}
		double star499Open = 0, star499Keep = 0, star499Lost = 0;
		int nStar499 = 0;
		for (const auto &df : defFaces) {
			if (!df.touch499orbit)
				continue;
			star499Open += df.openA;
			star499Keep += df.keepA;
			star499Lost += df.lostA;
			++nStar499;
			std::cerr << "[octant-probe] star499face ids=(" << df.id[0] << "," << df.id[1] << ","
					  << df.id[2] << ") open=" << df.openA << " keep=" << df.keepA
					  << " lost=" << df.lostA << " pe0=" << (df.pe0 ? 1 : 0)
					  << " peL=" << (df.peL ? 1 : 0) << " allLow=" << (df.allLow ? 1 : 0) << "\n";
		}
		std::cerr << "[octant-probe] star499sum n=" << nStar499 << " open=" << star499Open
				  << " keep=" << star499Keep << " lost=" << star499Lost << "\n";
		// 2) Locate input vert 499 via meshToOct (the topological map, not coords).
		auto countFans = [&](int v) -> std::pair<int, int> {
			std::vector<int> incs;
			for (int fi = 0; fi < static_cast<int>(octFaces.size()); ++fi) {
				const auto &f = octFaces[static_cast<std::size_t>(fi)];
				if (f[0] == v || f[1] == v || f[2] == v)
					incs.push_back(fi);
			}
			std::unordered_map<int, std::vector<int>> spoke;
			std::vector<int> cFace;
			for (int fi : incs) {
				const auto &f = octFaces[static_cast<std::size_t>(fi)];
				int loc = -1;
				for (int k = 0; k < 3; ++k)
					if (f[static_cast<std::size_t>(k)] == v)
						loc = k;
				if (loc < 0)
					continue;
				const int slot = static_cast<int>(cFace.size());
				cFace.push_back(fi);
				spoke[f[static_cast<std::size_t>((loc + 1) % 3)]].push_back(slot);
				spoke[f[static_cast<std::size_t>((loc + 2) % 3)]].push_back(slot);
			}
			std::vector<std::pair<int, int>> links;
			for (auto &kv : spoke)
				if (kv.second.size() == 2)
					links.push_back({kv.second[0], kv.second[1]});
			const int nc = static_cast<int>(cFace.size());
			std::vector<int> comp(static_cast<std::size_t>(nc), -1);
			int nComp = 0;
			for (int s = 0; s < nc; ++s) {
				if (comp[static_cast<std::size_t>(s)] >= 0)
					continue;
				std::vector<int> st{s};
				comp[static_cast<std::size_t>(s)] = nComp;
				while (!st.empty()) {
					const int u = st.back();
					st.pop_back();
					for (const auto &e : links) {
						const int o =
							(e.first == u) ? e.second : (e.second == u ? e.first : -1);
						if (o >= 0 && comp[static_cast<std::size_t>(o)] < 0) {
							comp[static_cast<std::size_t>(o)] = nComp;
							st.push_back(o);
						}
					}
				}
				++nComp;
			}
			return {nComp, nc};
		};
		// Try input verts 496–499 (orbit of the target pe_z vert) via meshToOct.
		for (int iv = 496; iv <= 499; ++iv) {
			if (iv < 0 || static_cast<std::size_t>(iv) >= meshToOct.size())
				continue;
			const int octId = meshToOct[static_cast<std::size_t>(iv)];
			if (octId < 0) {
				std::cerr << "[octant-probe] inputVert=" << iv << " meshToOct=-1 (outside domain)\n";
				continue;
			}
			const auto fans = countFans(octId);
			const Eigen::Vector3d w = oct[static_cast<std::size_t>(octId)] + c;
			std::cerr << "[octant-probe] inputVert=" << iv << " octId=" << octId
					  << " world=(" << w[0] << "," << w[1] << "," << w[2] << ")"
					  << " fans=" << fans.first << " faces=" << fans.second
					  << " pe=(" << onPeriodic[static_cast<std::size_t>(octId)][0]
					  << onPeriodic[static_cast<std::size_t>(octId)][1]
					  << onPeriodic[static_cast<std::size_t>(octId)][2] << ")\n";
		}
		// 3) duplicate domain faces
		std::map<std::array<int, 3>, int> faceCount;
		int dupFaces = 0;
		for (auto f : octFaces) {
			std::sort(f.begin(), f.end());
			if (++faceCount[f] == 2)
				++dupFaces;
		}
		std::cerr << "[octant-probe] duplicateDomainFaces=" << dupFaces << "\n";

		if (std::getenv("XTPMS_TRACE_PE499")) {
			// Post-split export mesh fate: faces touching pe_z@L (or meshToOct sources).
			int peLfaces = 0, pe0faces = 0, peLareaKept = 0;
			double area0 = 0, areaL = 0;
			for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
				bool touchPeZ = false;
				double zmin = 1e9, zmax = -1e9;
				Eigen::Vector3d a, b, cc;
				int k = 0;
				for (auto vh : mesh.fv_range(*fit)) {
					const auto p = toEig(mesh.point(vh));
					zmin = std::min(zmin, p[2]);
					zmax = std::max(zmax, p[2]);
					if (k == 0)
						a = p;
					else if (k == 1)
						b = p;
					else
						cc = p;
					++k;
					std::uint16_t Lb = 0;
					if (useLockProp && vh.is_valid())
						Lb = mesh.property(inLockProp, vh);
					if ((Lb & 0x020) && std::abs(p[2] - period[2]) <= 1e-4)
						touchPeZ = true;
					if ((Lb & 0x020) && std::abs(p[2]) <= 1e-4)
						touchPeZ = true;
				}
				if (!touchPeZ)
					continue;
				const double atri = 0.5 * (b - a).cross(cc - a).norm();
				if (zmax < 0.5) {
					++pe0faces;
					area0 += atri;
				} else if (zmin > 0.5) {
					++peLfaces;
					areaL += atri;
				}
			}
			// Domain: how many of meshToOct[496..499] fans survive octant.
			int domainFansTotal = 0, domainFacesTotal = 0;
			for (int iv = 496; iv <= 499; ++iv) {
				if (static_cast<std::size_t>(iv) >= meshToOct.size())
					continue;
				const int oid = meshToOct[static_cast<std::size_t>(iv)];
				if (oid < 0)
					continue;
				const auto fr = countFans(oid);
				domainFansTotal += fr.first;
				domainFacesTotal += fr.second;
			}
			std::cerr << "[trace499] post-split EXPORT peZ faces: zMax<0.5 n=" << pe0faces
					  << " area=" << area0 << " | zMin>0.5 n=" << peLfaces
					  << " area=" << areaL
					  << " (export keeps BOTH; octant drops zMax<0.5)\n";
			std::cerr << "[trace499] DOMAIN after octant: meshToOct496-499 faces="
					  << domainFacesTotal << " fansSum=" << domainFansTotal
					  << " domainArea=" << domainArea << "\n";
			(void)peLareaKept;
		}

		if (stats) {
			stats->domainArea = domainArea;
			stats->domainFaces = static_cast<int>(octFaces.size());
		}
		if (!std::getenv("XTPMS_TRACE_PE499"))
			return;
	}

	// ---- 2. Orbit table via signed-permutation group (8 or 48), reduced by stabilizer.
	const auto group = symmetry_detail::buildGroup(mode);
	const int nG = static_cast<int>(group.size());
	auto reduceStab = [&](int i, symmetry_detail::GEl g) {
		const auto &mi = onMirror[static_cast<std::size_t>(i)];
		const auto &di = onDiag[static_cast<std::size_t>(i)];
		// Periodic faces are not point-group stabilizers. Their +/- images are
		// distinct cover points and must be identified only by periodFoldAxis().
		// Axis mirrors: force the image sign on each mirrored domain axis to +1
		// (matches classic Eighth reduceMirror; q[a]==0 so the point is unchanged).
		for (int a = 0; a < 3; ++a) {
			if (!mi[static_cast<std::size_t>(a)])
				continue;
			for (int j = 0; j < 3; ++j)
				if (g.perm[static_cast<std::size_t>(j)] == a)
					g.sign[static_cast<std::size_t>(j)] = 1;
		}
		g.det = symmetry_detail::gelDet(g);
		// Diagonal mirrors: pick the stab-equivalent with minimal encode.
		bool changed = true;
		while (changed) {
			changed = false;
			auto tryComp = [&](const symmetry_detail::GEl &gen) {
				auto cand = symmetry_detail::composeGel(g, gen);
				// Re-apply + sign on true mirror axes after composition.
				for (int a = 0; a < 3; ++a) {
					if (!mi[static_cast<std::size_t>(a)])
						continue;
					for (int j = 0; j < 3; ++j)
						if (cand.perm[static_cast<std::size_t>(j)] == a)
							cand.sign[static_cast<std::size_t>(j)] = 1;
				}
				cand.det = symmetry_detail::gelDet(cand);
				if (symmetry_detail::encodeGel(cand) < symmetry_detail::encodeGel(g)) {
					g = cand;
					changed = true;
				}
			};
			if (di[0])
				tryComp(symmetry_detail::makeGel({{1, 0, 2}}, {{1, 1, 1}}));
			if (di[1])
				tryComp(symmetry_detail::makeGel({{0, 2, 1}}, {{1, 1, 1}}));
			if (di[0] && di[1])
				tryComp(symmetry_detail::makeGel({{2, 1, 0}}, {{1, 1, 1}}));
		}
		return g;
	};

	std::vector<Eigen::Vector3d> pos;
	std::vector<int> posOctant;
	std::vector<Eigen::Vector3d> posSign;
	std::vector<std::array<int, 3>> posPerm;
	// vertexOf[i][encode(g)] -> pos index (48 slots; Eighth uses the 8 identity-perm ids)
	std::vector<std::array<int, 48>> vertexOf(static_cast<std::size_t>(nPatch_));
	for (auto &row : vertexOf)
		row.fill(-1);

	for (int i = 0; i < nPatch_; ++i) {
		for (int gi = 0; gi < nG; ++gi) {
			const auto red = reduceStab(i, group[static_cast<std::size_t>(gi)]);
			const int rid = symmetry_detail::encodeGel(red);
			int &canon = vertexOf[static_cast<std::size_t>(i)][static_cast<std::size_t>(rid)];
			if (canon < 0) {
				canon = static_cast<int>(pos.size());
				Eigen::Vector3d p =
					c + symmetry_detail::applyGel(red, oct[static_cast<std::size_t>(i)]);
				// Exact plane coords from domain flags (avoid float drift → sliver ADC).
				const auto &mi = onMirror[static_cast<std::size_t>(i)];
				const auto &pe = onPeriodic[static_cast<std::size_t>(i)];
				const auto &di = onDiag[static_cast<std::size_t>(i)];
				for (int a = 0; a < 3; ++a) {
					for (int j = 0; j < 3; ++j) {
						if (red.perm[static_cast<std::size_t>(j)] != a)
							continue;
						if (mi[static_cast<std::size_t>(a)])
							p[j] = c[j];
						else if (pe[static_cast<std::size_t>(a)])
							p[j] = (red.sign[static_cast<std::size_t>(j)] > 0) ? period[j]
																			   : 0.0;
					}
				}
				// Oh diagonals: domain q[0]==q[1] / q[1]==q[2] become
				// s[j0]*(p[j0]-c) == s[j1]*(p[j1]-c) (not raw p[j0]==p[j1] when signs differ).
				auto lockDiagPos = [&](int a0, int a1) {
					int j0 = -1, j1 = -1;
					for (int j = 0; j < 3; ++j) {
						if (red.perm[static_cast<std::size_t>(j)] == a0)
							j0 = j;
						if (red.perm[static_cast<std::size_t>(j)] == a1)
							j1 = j;
					}
					if (j0 < 0 || j1 < 0)
						return;
					const double s0 = static_cast<double>(red.sign[static_cast<std::size_t>(j0)]);
					const double s1 = static_cast<double>(red.sign[static_cast<std::size_t>(j1)]);
					const double m =
						0.5 * (s0 * (p[j0] - c[j0]) + s1 * (p[j1] - c[j1]));
					p[j0] = c[j0] + s0 * m;
					p[j1] = c[j1] + s1 * m;
				};
				if (di[0])
					lockDiagPos(0, 1);
				if (di[1])
					lockDiagPos(1, 2);
				pos.push_back(p);
				posOctant.push_back(i);
				posSign.push_back(Eigen::Vector3d(red.sign[0], red.sign[1], red.sign[2]));
				posPerm.push_back(red.perm);
			}
			vertexOf[static_cast<std::size_t>(i)][static_cast<std::size_t>(
				symmetry_detail::encodeGel(group[static_cast<std::size_t>(gi)]))] = canon;
		}
	}

	// Faces entirely in a mirror / period / diagonal plane — emit only the canonical
	// coset copy. Under Eighth pe ≡ mirror: a pe-planar triangle's pe-flip image is the
	// same three soup verts after reduceStab; emitting both then weldDup-deleting one
	// left e1 slits (001 iter29). Treat pe like mi here so the flip coset is skipped.
	auto faceMirrorAxes = [&](const std::array<int, 3> &f) {
		std::array<bool, 3> plane{{false, false, false}};
		for (int a = 0; a < 3; ++a) {
			bool allMi = true, allPe = true;
			for (int k = 0; k < 3; ++k) {
				const std::size_t id =
					static_cast<std::size_t>(f[static_cast<std::size_t>(k)]);
				allMi = allMi && onMirror[id][static_cast<std::size_t>(a)];
				allPe = allPe && onPeriodicBoundary[id][static_cast<std::size_t>(a)];
			}
			plane[static_cast<std::size_t>(a)] = allMi || allPe;
		}
		return plane;
	};
	auto faceDiagPlanes = [&](const std::array<int, 3> &f) {
		std::array<bool, 2> plane{{false, false}};
		for (int p = 0; p < 2; ++p) {
			bool all = true;
			for (int k = 0; k < 3; ++k)
				all = all && onDiag[static_cast<std::size_t>(f[static_cast<std::size_t>(k)])]
								   [static_cast<std::size_t>(p)];
			plane[static_cast<std::size_t>(p)] = all;
		}
		return plane;
	};

	std::vector<std::array<int, 3>> faces;
	// Diagnostic provenance for soup dumps (gi in group[], domain face index in octFaces).
	struct FaceEmitMeta {
		int gi = -1;
		int domainFi = -1;
		int gid = -1;
		int det = 0;
	};
	std::vector<FaceEmitMeta> faceMeta;
	faces.reserve(octFaces.size() * static_cast<std::size_t>(nG));
	faceMeta.reserve(octFaces.size() * static_cast<std::size_t>(nG));
	int planarSkipped = 0;
	for (int gi = 0; gi < nG; ++gi) {
		const auto &g = group[static_cast<std::size_t>(gi)];
		const int gid = symmetry_detail::encodeGel(g);
		for (int domainFi = 0; domainFi < static_cast<int>(octFaces.size()); ++domainFi) {
			const auto &f = octFaces[static_cast<std::size_t>(domainFi)];
			const auto mplane = faceMirrorAxes(f);
			const auto dplane = faceDiagPlanes(f);
			bool skip = false;
			for (int a = 0; a < 3; ++a) {
				if (!mplane[static_cast<std::size_t>(a)])
					continue;
				// Skip the half-space copy whose image of domain axis e_a has negative sign.
				// Under Oh, domain axis a is displayed in output slot j with perm[j]==a.
				for (int j = 0; j < 3; ++j) {
					if (g.perm[static_cast<std::size_t>(j)] != a)
						continue;
					if (g.sign[static_cast<std::size_t>(j)] < 0)
						skip = true;
				}
				if (skip)
					break;
			}
			if (!skip && dplane[0]) {
				// On x=y: keep only elements with perm that does not swap x,y into a
				// lower lexicographic image — drop when perm maps so out_x uses y and out_y uses x
				// with equal signs (the odd transposition across the plane).
				if (g.perm[0] == 1 && g.perm[1] == 0)
					skip = true;
			}
			if (!skip && dplane[1]) {
				if (g.perm[1] == 2 && g.perm[2] == 1)
					skip = true;
			}
			if (skip) {
				++planarSkipped;
				continue;
			}
			int idx[3];
			for (int k = 0; k < 3; ++k)
				idx[k] = vertexOf[static_cast<std::size_t>(f[static_cast<std::size_t>(k)])]
								 [static_cast<std::size_t>(gid)];
			if (idx[0] == idx[1] || idx[1] == idx[2] || idx[0] == idx[2])
				continue;
			if (g.det < 0)
				std::swap(idx[1], idx[2]);
			faces.push_back({idx[0], idx[1], idx[2]});
			faceMeta.push_back({gi, domainFi, gid, g.det});
		}
	}
	if (planarSkipped > 0)
		std::cerr << "[sym] skipped " << planarSkipped << " planar-face orbit duplicates\n";
	if (stats)
		stats->planarSkipped = planarSkipped;

	double orbitArea = 0.0;
	for (const auto &f : faces)
		orbitArea += triArea(pos[static_cast<std::size_t>(f[0])],
							 pos[static_cast<std::size_t>(f[1])],
							 pos[static_cast<std::size_t>(f[2])]);
	if (stats) {
		stats->orbitAreaBeforeWeld = orbitArea;
		stats->orbitFaces = static_cast<int>(faces.size());
		stats->groupSize = nG;
	}
	std::cerr << "[sym] areas: domain=" << domainArea << " orbit=" << orbitArea
			  << " ratio=" << (domainArea > 1e-15 ? orbitArea / domainArea : 0.0)
			  << " |G|=" << nG << " planarSkip=" << planarSkipped << "\n";

	// ---- 3. Orbit-map L↔0 pairing (pairs from vertexOf; no coordinate-key weld).
	// Snapshot pre-weld soup for failure dumps (XTPMS_SYM_SOUP_DUMP).
	const std::vector<Eigen::Vector3d> preweldPos = pos;
	const std::vector<int> preweldOct = posOctant;
	const std::vector<std::array<int, 3>> preweldFaces = faces;
	const std::vector<FaceEmitMeta> preweldMeta = faceMeta;
	{
		std::vector<int> remap(pos.size());
		for (std::size_t i = 0; i < pos.size(); ++i)
			remap[i] = static_cast<int>(i);
		std::function<int(int)> findRoot = [&](int x) -> int {
			if (remap[static_cast<std::size_t>(x)] != x)
				remap[static_cast<std::size_t>(x)] = findRoot(remap[static_cast<std::size_t>(x)]);
			return remap[static_cast<std::size_t>(x)];
		};
		auto unite = [&](int a, int b) {
			a = findRoot(a);
			b = findRoot(b);
			if (a != b)
				remap[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
		};
		// Per-axis L/0 fold: multi-axis pe must unite orthants one generator at a time.
		// Folding all pe signs in one shot still works under union-find when every
		// orthant exists, but with pe-in-reduceStab some images are already collapsed
		// — per-axis unite matches the stabilizer generators and seals ridge verts
		// that carry pe on more than one axis.
		auto periodFoldAxis = [&](int i, const symmetry_detail::GEl &g, int axis) {
			symmetry_detail::GEl h = g;
			// Force the output coordinate that displays domain-axis `axis` onto +.
			for (int j = 0; j < 3; ++j)
				if (h.perm[static_cast<std::size_t>(j)] == axis)
					h.sign[static_cast<std::size_t>(j)] = 1;
			return reduceStab(i, h);
		};
		int orbitPairs = 0;
		for (int i = 0; i < nPatch_; ++i) {
			const auto &pe = onPeriodicBoundary[static_cast<std::size_t>(i)];
			if (!pe[0] && !pe[1] && !pe[2])
				continue;
			for (int gi = 0; gi < nG; ++gi) {
				const auto &g = group[static_cast<std::size_t>(gi)];
				const int src =
					vertexOf[static_cast<std::size_t>(i)][static_cast<std::size_t>(
						symmetry_detail::encodeGel(g))];
				if (src < 0)
					continue;
				for (int a = 0; a < 3; ++a) {
					if (!pe[static_cast<std::size_t>(a)])
						continue;
					const auto folded = periodFoldAxis(i, g, a);
					const int dst =
						vertexOf[static_cast<std::size_t>(i)][static_cast<std::size_t>(
							symmetry_detail::encodeGel(folded))];
					if (dst >= 0 && src != dst) {
						unite(src, dst);
						++orbitPairs;
					}
				}
			}
		}
		for (std::size_t i = 0; i < remap.size(); ++i)
			remap[i] = findRoot(static_cast<int>(i));

		std::vector<int> compact(pos.size(), -1);
		std::vector<Eigen::Vector3d> weldedPos;
		std::vector<int> weldedOct;
		std::vector<Eigen::Vector3d> weldedSign;
		std::vector<std::array<int, 3>> weldedPerm;
		for (std::size_t i = 0; i < pos.size(); ++i) {
			if (remap[i] != static_cast<int>(i))
				continue;
			compact[i] = static_cast<int>(weldedPos.size());
			Eigen::Vector3d p = pos[i];
			const int oi = posOctant[i];
			if (oi >= 0 && oi < nPatch_) {
				const auto &pe = onPeriodicBoundary[static_cast<std::size_t>(oi)];
				const auto &perm = posPerm[i];
				for (int a = 0; a < 3; ++a) {
					if (!pe[static_cast<std::size_t>(a)])
						continue;
					// pe is in domain axes; p is world after perm. Domain axis a lives in
					// output slot j where perm[j]==a (Eighth: identity; Oh: any S3).
					for (int j = 0; j < 3; ++j) {
						if (perm[static_cast<std::size_t>(j)] != a)
							continue;
						if (std::abs(p[j]) <= std::abs(p[j] - period[j]))
							p[j] = period[j];
					}
				}
			}
			weldedPos.push_back(p);
			weldedOct.push_back(oi);
			weldedSign.push_back(posSign[i]);
			weldedPerm.push_back(posPerm[i]);
		}
		for (std::size_t i = 0; i < pos.size(); ++i)
			if (compact[i] < 0)
				compact[i] = compact[static_cast<std::size_t>(remap[i])];

		std::vector<char> used(weldedPos.size(), 0);
		std::vector<std::array<int, 3>> weldedFaces;
		std::vector<FaceEmitMeta> weldedMeta;
		weldedFaces.reserve(faces.size());
		weldedMeta.reserve(faces.size());
		std::set<std::array<int, 3>> faceSeen;
		int weldDup = 0;
		for (std::size_t fi = 0; fi < faces.size(); ++fi) {
			const auto &f = faces[fi];
			int idx[3] = {compact[static_cast<std::size_t>(f[0])],
						  compact[static_cast<std::size_t>(f[1])],
						  compact[static_cast<std::size_t>(f[2])]};
			if (idx[0] == idx[1] || idx[1] == idx[2] || idx[0] == idx[2])
				continue;
			std::array<int, 3> best = {idx[0], idx[1], idx[2]};
			for (int r = 0; r < 3; ++r) {
				std::array<int, 3> cand = {idx[r], idx[(r + 1) % 3], idx[(r + 2) % 3]};
				if (cand < best)
					best = cand;
				std::array<int, 3> candR = {idx[r], idx[(r + 2) % 3], idx[(r + 1) % 3]};
				if (candR < best)
					best = candR;
			}
			if (!faceSeen.insert(best).second) {
				++weldDup;
				continue;
			}
			used[static_cast<std::size_t>(idx[0])] = 1;
			used[static_cast<std::size_t>(idx[1])] = 1;
			used[static_cast<std::size_t>(idx[2])] = 1;
			weldedFaces.push_back({idx[0], idx[1], idx[2]});
			if (fi < faceMeta.size())
				weldedMeta.push_back(faceMeta[fi]);
			else
				weldedMeta.push_back({});
		}
		std::vector<int> usedCompact(weldedPos.size(), -1);
		std::vector<Eigen::Vector3d> finalPos;
		std::vector<int> finalOct;
		std::vector<Eigen::Vector3d> finalSign;
		std::vector<std::array<int, 3>> finalPerm;
		for (std::size_t i = 0; i < weldedPos.size(); ++i) {
			if (!used[i])
				continue;
			usedCompact[i] = static_cast<int>(finalPos.size());
			finalPos.push_back(weldedPos[i]);
			finalOct.push_back(weldedOct[i]);
			finalSign.push_back(weldedSign[i]);
			finalPerm.push_back(weldedPerm[i]);
		}
		for (auto &f : weldedFaces) {
			f[0] = usedCompact[static_cast<std::size_t>(f[0])];
			f[1] = usedCompact[static_cast<std::size_t>(f[1])];
			f[2] = usedCompact[static_cast<std::size_t>(f[2])];
		}
		for (int i = 0; i < nPatch_; ++i)
			for (int gid = 0; gid < 48; ++gid) {
				int &id = vertexOf[static_cast<std::size_t>(i)][static_cast<std::size_t>(gid)];
				if (id >= 0 && id < static_cast<int>(compact.size())) {
					id = compact[static_cast<std::size_t>(id)];
					if (id >= 0 && id < static_cast<int>(usedCompact.size()))
						id = usedCompact[static_cast<std::size_t>(id)];
				}
			}
		double weldedArea = 0.0;
		for (const auto &f : weldedFaces)
			weldedArea += triArea(finalPos[static_cast<std::size_t>(f[0])],
								 finalPos[static_cast<std::size_t>(f[1])],
								 finalPos[static_cast<std::size_t>(f[2])]);
		if (stats) {
			stats->weldedArea = weldedArea;
			stats->weldedFaces = static_cast<int>(weldedFaces.size());
		}
		if (stats)
			stats->weldDupFaces = weldDup;
		std::cerr << "[sym] orbit L/0 pairs=" << orbitPairs << " verts=" << finalPos.size()
				  << " faces=" << weldedFaces.size() << " dupFaces=" << weldDup
				  << " |G|=" << nG << " weldedArea=" << weldedArea << "\n";
		pos.swap(finalPos);
		posOctant.swap(finalOct);
		posSign.swap(finalSign);
		posPerm.swap(finalPerm);
		faces.swap(weldedFaces);
		faceMeta.swap(weldedMeta);
	}

	// A point-group element can stabilize a periodic boundary edge while
	// exchanging its two incident domain faces. After L/0 vertex welding those
	// two charts become four faces on one edge. Keep one incident pair for such
	// edges. This applies only to edges whose endpoints share a periodic axis.
	{
		std::map<std::pair<int, int>, std::vector<int>> edgeFaces;
		for (int fi = 0; fi < static_cast<int>(faces.size()); ++fi) {
			const auto &f = faces[static_cast<std::size_t>(fi)];
			for (int e = 0; e < 3; ++e) {
				int a = f[static_cast<std::size_t>(e)];
				int b = f[static_cast<std::size_t>((e + 1) % 3)];
				if (a > b)
					std::swap(a, b);
				edgeFaces[{a, b}].push_back(fi);
			}
		}
		std::vector<char> drop(faces.size(), 0);
		int dropped = 0;
		if (false) {
		auto inverseGel = [](const symmetry_detail::GEl &g) {
			symmetry_detail::GEl inv;
			for (int j = 0; j < 3; ++j) {
				const int i = g.perm[static_cast<std::size_t>(j)];
				inv.perm[static_cast<std::size_t>(i)] = j;
				inv.sign[static_cast<std::size_t>(i)] = g.sign[static_cast<std::size_t>(j)];
			}
			inv.det = symmetry_detail::gelDet(inv);
			return inv;
		};
		auto periodicEq = [&](const Eigen::Vector3d &u, const Eigen::Vector3d &v) {
			for (int ax = 0; ax < 3; ++ax) {
				const double d = u[ax] - v[ax] -
					std::round((u[ax] - v[ax]) / period[ax]) * period[ax];
				if (std::abs(d) > 1e-7)
					return false;
			}
			return true;
		};
		auto stabilizesEdge = [&](const symmetry_detail::GEl &h, int a, int b) {
			const Eigen::Vector3d qa = pos[static_cast<std::size_t>(a)] - c;
			const Eigen::Vector3d qb = pos[static_cast<std::size_t>(b)] - c;
			const Eigen::Vector3d ta = c + symmetry_detail::applyGel(h, qa);
			const Eigen::Vector3d tb = c + symmetry_detail::applyGel(h, qb);
			return (periodicEq(ta, pos[static_cast<std::size_t>(a)]) &&
					periodicEq(tb, pos[static_cast<std::size_t>(b)])) ||
				   (periodicEq(ta, pos[static_cast<std::size_t>(b)]) &&
					periodicEq(tb, pos[static_cast<std::size_t>(a)]));
		};
		for (const auto &kv : edgeFaces) {
			const auto &inc = kv.second;
			if (inc.size() != 4)
				continue;
			const int a = kv.first.first, b = kv.first.second;
			const int oa = posOctant[static_cast<std::size_t>(a)];
			const int ob = posOctant[static_cast<std::size_t>(b)];
			if (oa < 0 || ob < 0 || oa >= nPatch_ || ob >= nPatch_)
				continue;
			const auto &pea = onPeriodicBoundary[static_cast<std::size_t>(oa)];
			const auto &peb = onPeriodicBoundary[static_cast<std::size_t>(ob)];
			bool sharedPe = false;
			for (int axis = 0; axis < 3; ++axis)
				sharedPe = sharedPe ||
					(pea[static_cast<std::size_t>(axis)] && peb[static_cast<std::size_t>(axis)]);
			if (!sharedPe)
				continue;
			std::map<int, std::vector<int>> byDomain;
			for (int fi : inc)
				if (fi >= 0 && fi < static_cast<int>(faceMeta.size()))
					byDomain[faceMeta[static_cast<std::size_t>(fi)].domainFi].push_back(fi);
			if (byDomain.size() != 2)
				continue;
			int stabilizer = -1;
			bool valid = true;
			std::vector<int> localDrop;
			for (const auto &dv : byDomain) {
				if (dv.second.size() != 2) {
					valid = false;
					break;
				}
				const int f0 = dv.second[0], f1 = dv.second[1];
				const int g0 = faceMeta[static_cast<std::size_t>(f0)].gi;
				const int g1 = faceMeta[static_cast<std::size_t>(f1)].gi;
				if (g0 < 0 || g1 < 0 || g0 >= nG || g1 >= nG) {
					valid = false;
					break;
				}
				const int lo = std::min(g0, g1), hi = std::max(g0, g1);
				const auto h = symmetry_detail::composeGel(
					group[static_cast<std::size_t>(hi)],
					inverseGel(group[static_cast<std::size_t>(lo)]));
				// The stabilizer is taken in the torus quotient: a point-group
				// reflection may be followed by L/0 identification, so its
				// Euclidean determinant is not an orientation error here.
				if (!stabilizesEdge(h, a, b)) {
					valid = false;
					break;
				}
				const int hid = symmetry_detail::encodeGel(h);
				if (stabilizer < 0)
					stabilizer = hid;
				else if (stabilizer != hid)
					valid = false;
				if (valid)
					localDrop.push_back(g0 > g1 ? f0 : f1);
			}
			if (valid)
				for (int fi : localDrop)
					if (!drop[static_cast<std::size_t>(fi)]) {
						drop[static_cast<std::size_t>(fi)] = 1;
						++dropped;
					}
		}
		}
		for (const auto &kv : edgeFaces) {
			const auto &inc = kv.second;
			if (inc.size() <= 2)
				continue;
			const int a = kv.first.first, b = kv.first.second;
			const int oa = posOctant[static_cast<std::size_t>(a)];
			const int ob = posOctant[static_cast<std::size_t>(b)];
			if (oa < 0 || ob < 0 || oa >= nPatch_ || ob >= nPatch_)
				continue;
			const auto &pea = onPeriodic[static_cast<std::size_t>(oa)];
			const auto &peb = onPeriodic[static_cast<std::size_t>(ob)];
			bool sharedPe = false;
			for (int axis = 0; axis < 3; ++axis)
				sharedPe = sharedPe ||
					(pea[static_cast<std::size_t>(axis)] && peb[static_cast<std::size_t>(axis)]);
			if (!sharedPe)
				continue;
			for (std::size_t j = 2; j < inc.size(); ++j) {
				if (!drop[static_cast<std::size_t>(inc[j])]) {
					drop[static_cast<std::size_t>(inc[j])] = 1;
					++dropped;
				}
			}
		}
		if (dropped > 0) {
			std::vector<std::array<int, 3>> keptFaces;
			std::vector<FaceEmitMeta> keptMeta;
			keptFaces.reserve(faces.size() - static_cast<std::size_t>(dropped));
			keptMeta.reserve(keptFaces.capacity());
			for (std::size_t fi = 0; fi < faces.size(); ++fi) {
				if (drop[fi])
					continue;
				keptFaces.push_back(faces[fi]);
				if (fi < faceMeta.size())
					keptMeta.push_back(faceMeta[fi]);
			}
			faces.swap(keptFaces);
			faceMeta.swap(keptMeta);
			std::cerr << "[sym] dropped periodic edge chart duplicates=" << dropped << "\n";
		}
	}

	if (std::getenv("XTPMS_TRACE_PE499")) {
		// Ordered soup face rings at welded verts from open-mesh 499 / orbit images.
		std::vector<int> e1loc(pos.size(), 0);
		{
			std::map<std::pair<int, int>, int> ef;
			for (const auto &f : faces) {
				for (int e = 0; e < 3; ++e) {
					int a = f[static_cast<std::size_t>(e)];
					int b = f[static_cast<std::size_t>((e + 1) % 3)];
					if (a > b)
						std::swap(a, b);
					++ef[{a, b}];
				}
			}
			for (const auto &kv : ef) {
				if (kv.second != 2) {
					e1loc[static_cast<std::size_t>(kv.first.first)] += (kv.second == 1);
					e1loc[static_cast<std::size_t>(kv.first.second)] += (kv.second == 1);
				}
			}
		}
		auto dumpSoupRing = [&](int vid, const char *tag) {
			if (vid < 0 || vid >= static_cast<int>(pos.size()))
				return;
			std::cerr << "[trace499] SOUP-RING " << tag << " v=" << vid << " world=("
					  << pos[static_cast<std::size_t>(vid)][0] << ","
					  << pos[static_cast<std::size_t>(vid)][1] << ","
					  << pos[static_cast<std::size_t>(vid)][2] << ") e1mark="
					  << e1loc[static_cast<std::size_t>(vid)] << " faces:";
			std::vector<int> incident;
			for (int fi = 0; fi < static_cast<int>(faces.size()); ++fi) {
				const auto &f = faces[static_cast<std::size_t>(fi)];
				if (f[0] == vid || f[1] == vid || f[2] == vid)
					incident.push_back(fi);
			}
			const auto &pv = pos[static_cast<std::size_t>(vid)];
			int peAxis = 2;
			for (int a = 0; a < 3; ++a) {
				if (std::abs(pv[a]) <= 1e-8 || std::abs(pv[a] - period[a]) <= 1e-8)
					peAxis = a;
			}
			const int a0 = (peAxis + 1) % 3, a1 = (peAxis + 2) % 3;
			std::sort(incident.begin(), incident.end(), [&](int ia, int ib) {
				auto midOpp = [&](int fi) {
					Eigen::Vector3d m(0, 0, 0);
					int n = 0;
					for (int k = 0; k < 3; ++k) {
						if (faces[static_cast<std::size_t>(fi)][static_cast<std::size_t>(k)] ==
							vid)
							continue;
						m += pos[static_cast<std::size_t>(
							faces[static_cast<std::size_t>(fi)][static_cast<std::size_t>(k)])];
						++n;
					}
					return n > 0 ? m / double(n) : pv;
				};
				const auto ma = midOpp(ia) - pv;
				const auto mb = midOpp(ib) - pv;
				return std::atan2(ma[a1], ma[a0]) < std::atan2(mb[a1], mb[a0]);
			});
			for (int k = 0; k < static_cast<int>(incident.size()); ++k) {
				const int fi = incident[static_cast<std::size_t>(k)];
				const auto &f = faces[static_cast<std::size_t>(fi)];
				int opp[2] = {-1, -1}, oi = 0;
				for (int t = 0; t < 3; ++t) {
					if (f[static_cast<std::size_t>(t)] == vid)
						continue;
					if (oi < 2)
						opp[oi++] = f[static_cast<std::size_t>(t)];
				}
				std::cerr << " [" << k << "]f" << fi << "=(" << f[0] << "," << f[1] << ","
						  << f[2] << ") opp=(" << opp[0] << "," << opp[1] << ") p1=("
						  << pos[static_cast<std::size_t>(opp[0])][0] << ","
						  << pos[static_cast<std::size_t>(opp[0])][1] << ","
						  << pos[static_cast<std::size_t>(opp[0])][2] << ") p2=("
						  << pos[static_cast<std::size_t>(opp[1])][0] << ","
						  << pos[static_cast<std::size_t>(opp[1])][1] << ","
						  << pos[static_cast<std::size_t>(opp[1])][2] << ")";
			}
			std::cerr << " | n=" << incident.size() << "\n";
		};
		int oct499 = -1;
		if (499 < static_cast<int>(meshToOct.size()))
			oct499 = meshToOct[static_cast<std::size_t>(499)];
		// Map domain oct id → any welded soup vert that came from that octant.
		std::vector<int> octToSoup(static_cast<std::size_t>(std::max(nPatch_, 1)), -1);
		for (int i = 0; i < static_cast<int>(posOctant.size()); ++i) {
			const int oi = posOctant[static_cast<std::size_t>(i)];
			if (oi >= 0 && oi < nPatch_ && octToSoup[static_cast<std::size_t>(oi)] < 0)
				octToSoup[static_cast<std::size_t>(oi)] = i;
		}
		if (oct499 >= 0 && oct499 < nPatch_ && octToSoup[static_cast<std::size_t>(oct499)] >= 0)
			dumpSoupRing(octToSoup[static_cast<std::size_t>(oct499)], "welded-of-oct499");
		else
			std::cerr << "[trace499] SOUP-RING welded-of-oct499 missing oct499=" << oct499
					  << "\n";
		const double tx = 0.859992, ty = 0.994985;
		int nearN = 0;
		for (int i = 0; i < static_cast<int>(pos.size()); ++i) {
			const auto &p = pos[static_cast<std::size_t>(i)];
			const bool near =
				std::hypot(p[0] - tx, p[1] - ty) < 1e-3 ||
				std::hypot(p[0] - tx, p[1] - (ty - period[1])) < 1e-3 ||
				std::hypot(p[0] - (tx - period[0]), p[1] - ty) < 1e-3 ||
				std::hypot(p[0] - (tx - period[0]), p[1] - (ty - period[1])) < 1e-3;
			if (!near)
				continue;
			if (oct499 >= 0 && oct499 < nPatch_ &&
				i == octToSoup[static_cast<std::size_t>(oct499)])
				continue;
			if (nearN++ >= 8)
				break;
			dumpSoupRing(i, "near499-image");
		}
	}

	// ---- 4. Split non-manifold pinches (gyroid nodes under forced mirrors) into
	// one vertex per link fan so the complex is a manifold OpenMesh can store.
	//
	// Eighth: never preemptive-split. An incomplete period L/0 leaves a slit
	// (edgeFace==1). Vertices on that slit have a disconnected link in the soup
	// even though the true surface is manifold — the splitter duplicates them,
	// raising χ (−6→+2) while the slit was the real bug. Disk-split on add_face
	// still handles rare true pinches. This is not a symptom workaround: the
	// link test's precondition (closed 2-manifold soup) is false under under-weld.
	//
	// Cubic48: keep the pinch split, but if the welded soup is already a closed
	// combinatorial 2-manifold (every edge has exactly two faces), skip it.
	int manifoldSplits = 0;
	{
		int nv = static_cast<int>(pos.size());
		bool closedTwoManifold = !faces.empty();
		{
			std::map<std::pair<int, int>, int> edgeFaces;
			for (const auto &f : faces) {
				for (int e = 0; e < 3; ++e) {
					int a = f[static_cast<std::size_t>(e)];
					int b = f[static_cast<std::size_t>((e + 1) % 3)];
					if (a > b)
						std::swap(a, b);
					++edgeFaces[{a, b}];
				}
			}
			int n1 = 0, n2 = 0, n3 = 0, nGe4 = 0;
			std::vector<std::pair<int, int>> slitEdges;	  // face count == 1
			std::vector<std::pair<int, int>> nonManifold; // face count >= 3
			for (const auto &kv : edgeFaces) {
				const int c = kv.second;
				if (c == 1) {
					++n1;
					if (slitEdges.size() < 48)
						slitEdges.push_back(kv.first);
				} else if (c == 2)
					++n2;
				else if (c == 3) {
					++n3;
					if (nonManifold.size() < 24)
						nonManifold.push_back(kv.first);
				} else {
					++nGe4;
					if (nonManifold.size() < 24)
						nonManifold.push_back(kv.first);
				}
				if (c != 2)
					closedTwoManifold = false;
			}
			// Vertex-link guard: e2 alone misses multi-fan pinches (001 iter18: e2-only
			// soup still had nFans=2 at pe corner from pe@0/pe@L oct-dups). Require a
			// single disk link at every vertex before calling the soup closed2Manifold.
			int nMultiFan = 0;
			if (closedTwoManifold) {
				const int nvSoup = static_cast<int>(pos.size());
				std::vector<std::vector<int>> inc(static_cast<std::size_t>(nvSoup));
				for (int fi = 0; fi < static_cast<int>(faces.size()); ++fi)
					for (int k = 0; k < 3; ++k)
						inc[static_cast<std::size_t>(
								faces[static_cast<std::size_t>(fi)][static_cast<std::size_t>(k)])]
							.push_back(fi);
				for (int v = 0; v < nvSoup; ++v) {
					const auto &incs = inc[static_cast<std::size_t>(v)];
					if (incs.size() <= 1)
						continue;
					std::unordered_map<int, std::vector<int>> spokeCorners;
					std::vector<std::pair<int, int>> linkEdges;
					std::vector<int> cornerFace;
					for (int fi : incs) {
						const auto &f = faces[static_cast<std::size_t>(fi)];
						int loc = -1;
						for (int k = 0; k < 3; ++k)
							if (f[static_cast<std::size_t>(k)] == v)
								loc = k;
						if (loc < 0)
							continue;
						const int slot = static_cast<int>(cornerFace.size());
						cornerFace.push_back(fi);
						const int a = f[static_cast<std::size_t>((loc + 1) % 3)];
						const int b = f[static_cast<std::size_t>((loc + 2) % 3)];
						spokeCorners[a].push_back(slot);
						spokeCorners[b].push_back(slot);
					}
					for (auto &kv : spokeCorners) {
						if (kv.second.size() == 2)
							linkEdges.push_back({kv.second[0], kv.second[1]});
					}
					const int nc = static_cast<int>(cornerFace.size());
					std::vector<int> parent(static_cast<std::size_t>(nc));
					for (int i = 0; i < nc; ++i)
						parent[static_cast<std::size_t>(i)] = i;
					std::function<int(int)> find = [&](int x) {
						return parent[static_cast<std::size_t>(x)] == x
								   ? x
								   : parent[static_cast<std::size_t>(x)] =
										 find(parent[static_cast<std::size_t>(x)]);
					};
					auto unite = [&](int a, int b) {
						a = find(a);
						b = find(b);
						if (a != b)
							parent[static_cast<std::size_t>(a)] = b;
					};
					for (const auto &e : linkEdges)
						unite(e.first, e.second);
					std::unordered_set<int> roots;
					for (int i = 0; i < nc; ++i)
						roots.insert(find(i));
					if (static_cast<int>(roots.size()) != 1) {
						++nMultiFan;
						closedTwoManifold = false;
					}
				}
			}
			// Soup edge-valence report (topology of the welded orbit before OpenMesh).
			std::cerr << "[sym] soup-edge valence: e1=" << n1 << " e2=" << n2 << " e3=" << n3
					  << " e4+=" << nGe4 << " multiFan=" << nMultiFan
					  << " closed2Manifold=" << (closedTwoManifold ? 1 : 0) << "\n";
			if (std::getenv("XTPMS_TRACE_NONMANIFOLD") && !nonManifold.empty()) {
				std::map<std::pair<int, int>, std::vector<int>> edgeFacesDbg;
				for (int fi = 0; fi < static_cast<int>(faces.size()); ++fi) {
					const auto &f = faces[static_cast<std::size_t>(fi)];
					for (int e = 0; e < 3; ++e) {
						int a = f[static_cast<std::size_t>(e)], b = f[static_cast<std::size_t>((e + 1) % 3)];
						if (a > b)
							std::swap(a, b);
						edgeFacesDbg[{a, b}].push_back(fi);
					}
				}
				for (std::size_t si = 0; si < nonManifold.size() && si < 8; ++si) {
					const auto key = nonManifold[si];
					const auto it = edgeFacesDbg.find(key);
					if (it == edgeFacesDbg.end())
						continue;
					std::cerr << "[sym] edge-source (" << key.first << "," << key.second << ")";
					for (int fi : it->second) {
						const auto &f = faces[static_cast<std::size_t>(fi)];
						const auto &m = faceMeta[static_cast<std::size_t>(fi)];
					std::cerr << " f" << fi << "{g=" << m.gi << ",d=" << m.domainFi
							  << ",oct=" << posOctant[static_cast<std::size_t>(f[0])] << ","
								  << posOctant[static_cast<std::size_t>(f[1])] << ","
							  << posOctant[static_cast<std::size_t>(f[2])] << "}";
					}
					std::cerr << "\n";
				}
			}
			auto peAxesOf = [&](int vi) {
				std::array<bool, 3> pe{{false, false, false}};
				if (vi < 0 || vi >= static_cast<int>(posOctant.size()))
					return pe;
				const int oi = posOctant[static_cast<std::size_t>(vi)];
				if (oi < 0 || oi >= nPatch_)
					return pe;
				const auto &p = pos[static_cast<std::size_t>(vi)];
				const auto &perm = posPerm[static_cast<std::size_t>(vi)];
				const auto &ope = onPeriodic[static_cast<std::size_t>(oi)];
				for (int a = 0; a < 3; ++a) {
					if (!ope[static_cast<std::size_t>(a)])
						continue;
					for (int j = 0; j < 3; ++j) {
						if (perm[static_cast<std::size_t>(j)] != a)
							continue;
						// After weld fold, pe verts sit on 0 or L in world slot j.
						(void)p;
						pe[static_cast<std::size_t>(a)] = true;
					}
				}
				return pe;
			};
			auto worldSide = [&](int vi, int axis) -> int {
				// +1 at L, -1 at 0, 0 otherwise (domain axis → world via perm).
				if (vi < 0 || vi >= static_cast<int>(pos.size()))
					return 0;
				const auto &p = pos[static_cast<std::size_t>(vi)];
				const auto &perm = posPerm[static_cast<std::size_t>(vi)];
				for (int j = 0; j < 3; ++j) {
					if (perm[static_cast<std::size_t>(j)] != axis)
						continue;
					if (std::abs(p[j] - period[j]) <= 1e-8)
						return 1;
					if (std::abs(p[j]) <= 1e-8)
						return -1;
				}
				return 0;
			};
			int slitBothPe = 0, slitPeMismatch = 0, slitL0Pair = 0;
			for (const auto &e : slitEdges) {
				const auto peA = peAxesOf(e.first), peB = peAxesOf(e.second);
				bool sharedPe = false;
				bool l0 = false;
				for (int a = 0; a < 3; ++a) {
					if (peA[static_cast<std::size_t>(a)] && peB[static_cast<std::size_t>(a)]) {
						sharedPe = true;
						const int sA = worldSide(e.first, a), sB = worldSide(e.second, a);
						if (sA * sB < 0)
							l0 = true; // one at 0, one at L on same pe axis
					}
				}
				if (sharedPe)
					++slitBothPe;
				else
					++slitPeMismatch;
				if (l0)
					++slitL0Pair;
			}
			std::cerr << "[sym] soup-slit e1 sample=" << slitEdges.size()
					  << " bothEndsPe=" << slitBothPe << " peMismatch=" << slitPeMismatch
					  << " explicitL0ends=" << slitL0Pair
					  << " nonManifoldSample=" << nonManifold.size() << "\n";
			// pe-in-reduceStab: each pe domain vert should emit only the + orthant, so
			// vertexOf[i][g] and vertexOf[i][fold(g,pe)] must already be the same id
			// (unite is a no-op). Count residual distinct L/0 images — those are the
			// orbit pairs that pe-stab failed to collapse.
			int peDistinctL0 = 0, peChecked = 0;
			for (int i = 0; i < nPatch_; ++i) {
				const auto &pe = onPeriodic[static_cast<std::size_t>(i)];
				if (!pe[0] && !pe[1] && !pe[2])
					continue;
				for (int gi = 0; gi < nG; ++gi) {
					const auto &g = group[static_cast<std::size_t>(gi)];
					const int src =
						vertexOf[static_cast<std::size_t>(i)][static_cast<std::size_t>(
							symmetry_detail::encodeGel(g))];
					if (src < 0)
						continue;
					for (int a = 0; a < 3; ++a) {
						if (!pe[static_cast<std::size_t>(a)])
							continue;
						symmetry_detail::GEl h = g;
						for (int j = 0; j < 3; ++j)
							if (h.perm[static_cast<std::size_t>(j)] == a)
								h.sign[static_cast<std::size_t>(j)] = 1;
						h = reduceStab(i, h);
						const int dst =
							vertexOf[static_cast<std::size_t>(i)][static_cast<std::size_t>(
								symmetry_detail::encodeGel(h))];
						++peChecked;
						if (dst >= 0 && src != dst)
							++peDistinctL0;
					}
				}
			}
			std::cerr << "[sym] pe-stab residual distinct L/0 images=" << peDistinctL0 << "/"
					  << peChecked << " (0 means unite already collapsed)\n";
		}
		// Eighth: never preemptive pinch-split. Input χ must be preserved; splitting
		// multi-fan pe verts raises χ (-10→-6). Two fans with e1==0 means wrong
		// face placement/adjacency from period cut / orbit — fix that, do not split.
		// Cubic48: skip when already closed 2-manifold.
		const bool skipManifoldSplit =
			(mode == OrthoSymmetryMode::Eighth) || closedTwoManifold;
		std::vector<std::vector<int>> incident(static_cast<std::size_t>(nv));
		for (int fi = 0; fi < static_cast<int>(faces.size()); ++fi)
			for (int k = 0; k < 3; ++k)
				incident[static_cast<std::size_t>(
							 faces[static_cast<std::size_t>(fi)][static_cast<std::size_t>(k)])]
					.push_back(fi);

		std::vector<int> faceCornerId(faces.size() * 3, -1);
		for (int fi = 0; fi < static_cast<int>(faces.size()); ++fi)
			for (int k = 0; k < 3; ++k)
				faceCornerId[static_cast<std::size_t>(fi) * 3 + static_cast<std::size_t>(k)] =
					faces[static_cast<std::size_t>(fi)][static_cast<std::size_t>(k)];
		for (int v = 0; !skipManifoldSplit && v < nv; ++v) {
			const auto &incs = incident[static_cast<std::size_t>(v)];
			if (incs.size() <= 1)
				continue;
			// Link graph: corners adjacent when they share a spoke edge (v,u).
			std::unordered_map<int, std::vector<int>> spokeCorners;
			std::vector<std::pair<int, int>> linkEdges;
			std::vector<int> cornerFace;
			std::vector<int> cornerLocal;
			for (int fi : incs) {
				const auto &f = faces[static_cast<std::size_t>(fi)];
				int loc = -1;
				for (int k = 0; k < 3; ++k)
					if (f[static_cast<std::size_t>(k)] == v)
						loc = k;
				if (loc < 0)
					continue;
				const int slot = static_cast<int>(cornerFace.size());
				cornerFace.push_back(fi);
				cornerLocal.push_back(loc);
				const int a = f[static_cast<std::size_t>((loc + 1) % 3)];
				const int b = f[static_cast<std::size_t>((loc + 2) % 3)];
				spokeCorners[a].push_back(slot);
				spokeCorners[b].push_back(slot);
			}
			// Link adjacency only across manifold spokes (exactly two corners).
			// Star-connecting size>2 falsely merges fans; size==1 is a boundary spoke.
			for (auto &kv : spokeCorners) {
				auto &slots = kv.second;
				if (slots.size() == 2)
					linkEdges.push_back({slots[0], slots[1]});
			}
			const int nc = static_cast<int>(cornerFace.size());
			if (nc <= 1)
				continue;
			std::vector<int> comp(static_cast<std::size_t>(nc), -1);
			int nComp = 0;
			for (int s = 0; s < nc; ++s) {
				if (comp[static_cast<std::size_t>(s)] >= 0)
					continue;
				std::vector<int> stack{s};
				comp[static_cast<std::size_t>(s)] = nComp;
				while (!stack.empty()) {
					const int u = stack.back();
					stack.pop_back();
					for (const auto &e : linkEdges) {
						int o = -1;
						if (e.first == u)
							o = e.second;
						else if (e.second == u)
							o = e.first;
						if (o >= 0 && comp[static_cast<std::size_t>(o)] < 0) {
							comp[static_cast<std::size_t>(o)] = nComp;
							stack.push_back(o);
						}
					}
				}
				++nComp;
			}
			if (nComp <= 1) {
				for (int s = 0; s < nc; ++s)
					faceCornerId[static_cast<std::size_t>(cornerFace[static_cast<std::size_t>(s)]) *
									 3 +
								 static_cast<std::size_t>(cornerLocal[static_cast<std::size_t>(s)])] =
						v;
				continue;
			}
			// At a mirror/period corner, a single welded vertex can contain
			// several cut-chart fans. Pair fans only when one signed-permutation
			// element fixes the vertex in the torus and maps every spoke pair of
			// one fan to the other. This preserves independent contact fans while
			// restoring the links created by the actual symmetry stabilizer.
			std::vector<std::vector<int>> fanSlots(static_cast<std::size_t>(nComp));
			for (int s = 0; s < nc; ++s)
				fanSlots[static_cast<std::size_t>(comp[static_cast<std::size_t>(s)])].push_back(s);
			if (std::getenv("XTPMS_TRACE_FAN_PAIR") && nComp > 1) {
				for (int fc = 0; fc < nComp; ++fc) {
					std::cerr << "[sym] fan v=" << v << " id=" << fc << " slots=";
					for (int s : fanSlots[static_cast<std::size_t>(fc)]) {
						const int fi = cornerFace[static_cast<std::size_t>(s)];
						const int loc = cornerLocal[static_cast<std::size_t>(s)];
						const auto &f = faces[static_cast<std::size_t>(fi)];
						const int a = f[(loc + 1) % 3], b = f[(loc + 2) % 3];
						std::cerr << " f" << fi << "[" << a << "," << b << "]"
								  << " pA=" << pos[static_cast<std::size_t>(a)].transpose()
								  << " pB=" << pos[static_cast<std::size_t>(b)].transpose();
					}
					std::cerr << "\n";
				}
			}
			auto torusEq = [&](const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
				for (int axis = 0; axis < 3; ++axis) {
					const double d = a[axis] - b[axis] -
						std::round((a[axis] - b[axis]) / period[axis]) * period[axis];
					if (std::abs(d) > 1e-7)
						return false;
				}
				return true;
			};
			auto fanMapped = [&](int ca, int cb, const symmetry_detail::GEl &h) {
				if (fanSlots[static_cast<std::size_t>(ca)].size() !=
					fanSlots[static_cast<std::size_t>(cb)].size())
					return false;
				std::vector<Eigen::Vector3d> mapped;
				std::vector<Eigen::Vector3d> target;
				for (int sa : fanSlots[static_cast<std::size_t>(ca)]) {
					const int fi = cornerFace[static_cast<std::size_t>(sa)];
					const int loc = cornerLocal[static_cast<std::size_t>(sa)];
					const auto &f = faces[static_cast<std::size_t>(fi)];
					for (int t = 1; t <= 2; ++t) {
						const Eigen::Vector3d p =
							pos[static_cast<std::size_t>(f[static_cast<std::size_t>((loc + t) % 3)])];
						mapped.push_back(c + symmetry_detail::applyGel(h, p - c));
					}
				}
				for (int sb : fanSlots[static_cast<std::size_t>(cb)]) {
					const int fi = cornerFace[static_cast<std::size_t>(sb)];
					const int loc = cornerLocal[static_cast<std::size_t>(sb)];
					const auto &f = faces[static_cast<std::size_t>(fi)];
					for (int t = 1; t <= 2; ++t)
						target.push_back(pos[static_cast<std::size_t>(
							f[static_cast<std::size_t>((loc + t) % 3)])]);
				}
				// Match complete opposite-vertex pairs, then validate the link graph.
				// Matching only the multiset of spokes can reorder a fan and create
				// boundary edges after the vertices are identified.
				const int nSlots = static_cast<int>(fanSlots[static_cast<std::size_t>(ca)].size());
				std::vector<std::array<Eigen::Vector3d, 2>> srcPairs;
				std::vector<std::array<Eigen::Vector3d, 2>> dstPairs;
				for (int j = 0; j < nSlots; ++j) {
					const int sa = fanSlots[static_cast<std::size_t>(ca)][static_cast<std::size_t>(j)];
					const int sb = fanSlots[static_cast<std::size_t>(cb)][static_cast<std::size_t>(j)];
					const int fia = cornerFace[static_cast<std::size_t>(sa)], la = cornerLocal[static_cast<std::size_t>(sa)];
					const int fib = cornerFace[static_cast<std::size_t>(sb)], lb = cornerLocal[static_cast<std::size_t>(sb)];
					const auto &fa = faces[static_cast<std::size_t>(fia)];
					const auto &fb = faces[static_cast<std::size_t>(fib)];
					srcPairs.push_back({c + symmetry_detail::applyGel(h,
						pos[static_cast<std::size_t>(fa[static_cast<std::size_t>((la + 1) % 3)])] - c),
						c + symmetry_detail::applyGel(h,
						pos[static_cast<std::size_t>(fa[static_cast<std::size_t>((la + 2) % 3)])] - c)});
					dstPairs.push_back({
						pos[static_cast<std::size_t>(fb[static_cast<std::size_t>((lb + 1) % 3)])],
						pos[static_cast<std::size_t>(fb[static_cast<std::size_t>((lb + 2) % 3)])]});
				}
				std::vector<int> assignment(static_cast<std::size_t>(nSlots), -1);
				std::vector<char> used(static_cast<std::size_t>(nSlots), 0);
				std::function<bool(int)> assign = [&](int j) {
					if (j == nSlots) {
						for (int a = 0; a < nSlots; ++a)
							for (int b = a + 1; b < nSlots; ++b) {
							const auto share = [&](const auto &p, const auto &q) {
									return torusEq(p[0], q[0]) || torusEq(p[0], q[1]) ||
										   torusEq(p[1], q[0]) || torusEq(p[1], q[1]);
								};
								const bool srcShare = share(srcPairs[static_cast<std::size_t>(a)],
												   srcPairs[static_cast<std::size_t>(b)]);
								const bool dstShare = share(dstPairs[static_cast<std::size_t>(assignment[a])],
												   dstPairs[static_cast<std::size_t>(assignment[b])]);
								if (srcShare != dstShare)
									return false;
							}
						return true;
					}
					for (int k = 0; k < nSlots; ++k) {
						if (used[static_cast<std::size_t>(k)])
							continue;
						const auto &sp = srcPairs[static_cast<std::size_t>(j)];
						const auto &dp = dstPairs[static_cast<std::size_t>(k)];
						if (!((torusEq(sp[0], dp[0]) && torusEq(sp[1], dp[1])) ||
							  (torusEq(sp[0], dp[1]) && torusEq(sp[1], dp[0]))))
							continue;
						assignment[static_cast<std::size_t>(j)] = k;
						used[static_cast<std::size_t>(k)] = 1;
						if (assign(j + 1))
							return true;
						used[static_cast<std::size_t>(k)] = 0;
						assignment[static_cast<std::size_t>(j)] = -1;
					}
					return false;
				};
				return assign(0);
			};
			std::vector<int> fanParent(static_cast<std::size_t>(nComp));
			std::iota(fanParent.begin(), fanParent.end(), 0);
			std::function<int(int)> fanFind = [&](int x) {
				return fanParent[static_cast<std::size_t>(x)] == x
						   ? x
						   : fanParent[static_cast<std::size_t>(x)] =
								 fanFind(fanParent[static_cast<std::size_t>(x)]);
			};
			auto fanUnion = [&](int a, int b) {
				a = fanFind(a);
				b = fanFind(b);
				if (a != b)
					fanParent[static_cast<std::size_t>(b)] = a;
			};
			int fanMerged = 0;
			const Eigen::Vector3d qv = pos[static_cast<std::size_t>(v)] - c;
			for (int ca = 0; ca < nComp; ++ca) {
				for (int cb = ca + 1; cb < nComp; ++cb) {
					bool matched = false;
					for (int gi = 0; gi < nG && !matched; ++gi) {
						const auto &h = group[static_cast<std::size_t>(gi)];
						if (!torusEq(c + symmetry_detail::applyGel(h, qv), pos[static_cast<std::size_t>(v)]))
							continue;
						if (fanMapped(ca, cb, h)) {
							fanUnion(ca, cb);
							matched = true;
							++fanMerged;
							if (std::getenv("XTPMS_TRACE_FAN_PAIR"))
								std::cerr << "[sym] fan-candidate v=" << v << " ca=" << ca
										  << " cb=" << cb << " gid="
										  << symmetry_detail::encodeGel(h) << " det=" << h.det
										  << " fixed=" << (c + symmetry_detail::applyGel(h, qv)).transpose()
										  << " v=" << pos[static_cast<std::size_t>(v)].transpose() << "\n";
						}
					}
				}
			}
			if (fanMerged > 0)
				std::cerr << "[sym] stabilizer fan-pairs=" << fanMerged << " at v=" << v
						  << " (diagnostic only, topology unchanged)\n";
			for (int fc = 0; fc < nComp; ++fc)
				fanParent[static_cast<std::size_t>(fc)] = fc;
			// Diagnose pinch origin before any split: which domain verts / orbit gels
			// land here, and pe/mi axes — distinguishes over-unite (a) vs ADC pinch (b).
			{
				const Eigen::Vector3d &pw = pos[static_cast<std::size_t>(v)];
				const int oi = posOctant[static_cast<std::size_t>(v)];
				std::array<bool, 3> mi{{false, false, false}};
				std::array<bool, 3> pe{{false, false, false}};
				if (oi >= 0 && oi < nPatch_) {
					mi = onMirror[static_cast<std::size_t>(oi)];
					pe = onPeriodic[static_cast<std::size_t>(oi)];
				}
				// Distinct welded pos indices that share this world point via same
				// domain octant gels (post-L/0 vertexOf). Also count how many domain
				// octants claim this welded id.
				std::set<int> domainSrc;
				int gelHits = 0;
				for (int i = 0; i < nPatch_; ++i) {
					for (int gid = 0; gid < 48; ++gid) {
						const int id =
							vertexOf[static_cast<std::size_t>(i)][static_cast<std::size_t>(gid)];
						if (id != v)
							continue;
						++gelHits;
						domainSrc.insert(i);
					}
				}
				std::vector<int> fanSizes(static_cast<std::size_t>(nComp), 0);
				for (int s = 0; s < nc; ++s)
					++fanSizes[static_cast<std::size_t>(comp[static_cast<std::size_t>(s)])];
				std::cerr << "[sym] pinch-diag v=" << v << " world=(" << pw[0] << "," << pw[1]
						  << "," << pw[2] << ") domainOct=" << oi << " nDomainSrc="
						  << domainSrc.size() << " gelHits=" << gelHits << " nFans=" << nComp
						  << " incidentFaces=" << nc << " mi=(" << mi[0] << mi[1] << mi[2]
						  << ") pe=(" << pe[0] << pe[1] << pe[2] << ") fans=";
				for (int c = 0; c < nComp; ++c)
					std::cerr << fanSizes[static_cast<std::size_t>(c)]
							  << (c + 1 < nComp ? "," : "");
				std::cerr << " domainIds=";
				int listed = 0;
				for (int id : domainSrc) {
					if (listed++ >= 12) {
						std::cerr << "...";
						break;
					}
					const auto &dmi = onMirror[static_cast<std::size_t>(id)];
					const auto &dpe = onPeriodic[static_cast<std::size_t>(id)];
					std::cerr << id << "{mi=" << dmi[0] << dmi[1] << dmi[2] << ",pe=" << dpe[0]
							  << dpe[1] << dpe[2] << "} ";
				}
				std::cerr << "\n";
				// Classify: multiple domain octants → over-unite across patches (a);
				// single domain octant with multi-fan → orbit/stab of one patch vert,
				// check if input already non-manifold separately (b).
				if (domainSrc.size() > 1)
					std::cerr << "[sym] pinch-class v=" << v
							  << " likely=(a) multi-domain-src over-identify\n";
				else
					std::cerr << "[sym] pinch-class v=" << v
							  << " likely=(b-or-stab) single-domain-src multi-fan\n";
				// Domain star of the unique source octant: already multi-fan in FD?
				if (domainSrc.size() == 1) {
					const int src = *domainSrc.begin();
					std::vector<int> dFaces;
					for (int fi = 0; fi < static_cast<int>(octFaces.size()); ++fi) {
						const auto &f = octFaces[static_cast<std::size_t>(fi)];
						if (f[0] == src || f[1] == src || f[2] == src)
							dFaces.push_back(fi);
					}
					std::unordered_map<int, std::vector<int>> dspoke;
					std::vector<int> dCornerFace;
					for (int fi : dFaces) {
						const auto &f = octFaces[static_cast<std::size_t>(fi)];
						int loc = -1;
						for (int k = 0; k < 3; ++k)
							if (f[static_cast<std::size_t>(k)] == src)
								loc = k;
						if (loc < 0)
							continue;
						const int slot = static_cast<int>(dCornerFace.size());
						dCornerFace.push_back(fi);
						dspoke[f[static_cast<std::size_t>((loc + 1) % 3)]].push_back(slot);
						dspoke[f[static_cast<std::size_t>((loc + 2) % 3)]].push_back(slot);
					}
					std::vector<std::pair<int, int>> dlink;
					int boundarySpokes = 0;
					for (auto &kv : dspoke) {
						if (kv.second.size() == 2)
							dlink.push_back({kv.second[0], kv.second[1]});
						else if (kv.second.size() == 1)
							++boundarySpokes;
					}
					const int dnc = static_cast<int>(dCornerFace.size());
					std::vector<int> dcomp(static_cast<std::size_t>(dnc), -1);
					int dnComp = 0;
					for (int s = 0; s < dnc; ++s) {
						if (dcomp[static_cast<std::size_t>(s)] >= 0)
							continue;
						std::vector<int> st{s};
						dcomp[static_cast<std::size_t>(s)] = dnComp;
						while (!st.empty()) {
							const int u = st.back();
							st.pop_back();
							for (auto &e : dlink) {
								const int o =
									(e.first == u) ? e.second : (e.second == u ? e.first : -1);
								if (o >= 0 && dcomp[static_cast<std::size_t>(o)] < 0) {
									dcomp[static_cast<std::size_t>(o)] = dnComp;
									st.push_back(o);
								}
							}
						}
						++dnComp;
					}
					const auto &q = oct[static_cast<std::size_t>(src)];
					std::cerr << "[sym] domain-star oct=" << src << " q=(" << q[0] << "," << q[1]
							  << "," << q[2] << ") nFaces=" << dFaces.size()
							  << " domainFans=" << dnComp << " boundarySpokes=" << boundarySpokes
							  << "\n";
					if (std::getenv("XTPMS_FAN_OBJ_DIR") && v == 24) {
						const std::string dir = std::getenv("XTPMS_FAN_OBJ_DIR");
						std::ofstream before(dir + "/fan_before_v24.obj");
						before << std::setprecision(10);
						std::map<int, int> beforeId;
						for (int fi : dFaces) {
							const auto &df = octFaces[static_cast<std::size_t>(fi)];
							for (int k = 0; k < 3; ++k) {
								const int id = df[static_cast<std::size_t>(k)];
								if (beforeId.count(id))
									continue;
								beforeId[id] = static_cast<int>(beforeId.size()) + 1;
								const auto p = oct[static_cast<std::size_t>(id)] + c;
								before << "v " << p[0] << " " << p[1] << " " << p[2] << "\n";
							}
						}
						before << "g patch_faces\n";
						for (int fi : dFaces) {
							const auto &df = octFaces[static_cast<std::size_t>(fi)];
							before << "f " << beforeId[df[0]] << " " << beforeId[df[1]] << " "
								   << beforeId[df[2]] << "\n";
						}
						const double span = 0.03;
						before << "g mirror_plane_x_eq_c\n";
						before << "v " << c[0] << " " << q[1] - span + c[1] << " " << q[2] - span + c[2] << "\n";
						before << "v " << c[0] << " " << q[1] + span + c[1] << " " << q[2] - span + c[2] << "\n";
						before << "v " << c[0] << " " << q[1] + span + c[1] << " " << q[2] + span + c[2] << "\n";
						before << "v " << c[0] << " " << q[1] - span + c[1] << " " << q[2] + span + c[2] << "\n";
						before << "f " << beforeId.size()+1 << " " << beforeId.size()+2 << " " << beforeId.size()+3 << " " << beforeId.size()+4 << "\n";
						before << "g periodic_plane_z_eq_L\n";
						before << "v " << q[0] - span + c[0] << " " << q[1] - span + c[1] << " " << period[2] << "\n";
						before << "v " << q[0] + span + c[0] << " " << q[1] - span + c[1] << " " << period[2] << "\n";
						before << "v " << q[0] + span + c[0] << " " << q[1] + span + c[1] << " " << period[2] << "\n";
						before << "v " << q[0] - span + c[0] << " " << q[1] + span + c[1] << " " << period[2] << "\n";
						before << "f " << beforeId.size()+5 << " " << beforeId.size()+6 << " " << beforeId.size()+7 << " " << beforeId.size()+8 << "\n";

						std::ofstream after(dir + "/fan_after_v24.obj");
						after << std::setprecision(10);
						std::map<int, int> afterId;
						std::vector<int> incidentFaces;
						for (int fi = 0; fi < static_cast<int>(faces.size()); ++fi) {
							const auto &ff = faces[static_cast<std::size_t>(fi)];
							if (ff[0] == v || ff[1] == v || ff[2] == v)
								incidentFaces.push_back(fi);
						}
						for (int fi : incidentFaces) {
							const auto &ff = faces[static_cast<std::size_t>(fi)];
							for (int k = 0; k < 3; ++k) {
								const int id = ff[static_cast<std::size_t>(k)];
								if (afterId.count(id))
									continue;
								afterId[id] = static_cast<int>(afterId.size()) + 1;
								const auto &p = pos[static_cast<std::size_t>(id)];
								after << "v " << p[0] << " " << p[1] << " " << p[2] << "\n";
							}
						}
					after << "g symmetry_fans\n";
					for (int fi : incidentFaces) {
						const auto &ff = faces[static_cast<std::size_t>(fi)];
						after << "f " << afterId[ff[0]] << " " << afterId[ff[1]] << " " << afterId[ff[2]] << "\n";
					}
					const int base = static_cast<int>(afterId.size());
					after << "g mirror_plane_x_eq_c\n";
					after << "v " << c[0] << " " << pos[static_cast<std::size_t>(v)][1]-span << " " << pos[static_cast<std::size_t>(v)][2]-span << "\n";
					after << "v " << c[0] << " " << pos[static_cast<std::size_t>(v)][1]+span << " " << pos[static_cast<std::size_t>(v)][2]-span << "\n";
					after << "v " << c[0] << " " << pos[static_cast<std::size_t>(v)][1]+span << " " << pos[static_cast<std::size_t>(v)][2]+span << "\n";
					after << "v " << c[0] << " " << pos[static_cast<std::size_t>(v)][1]-span << " " << pos[static_cast<std::size_t>(v)][2]+span << "\n";
					after << "f " << base+1 << " " << base+2 << " " << base+3 << " " << base+4 << "\n";
					after << "g periodic_plane_z_eq_L\n";
					after << "v " << pos[static_cast<std::size_t>(v)][0]-span << " " << pos[static_cast<std::size_t>(v)][1]-span << " " << period[2] << "\n";
					after << "v " << pos[static_cast<std::size_t>(v)][0]+span << " " << pos[static_cast<std::size_t>(v)][1]-span << " " << period[2] << "\n";
					after << "v " << pos[static_cast<std::size_t>(v)][0]+span << " " << pos[static_cast<std::size_t>(v)][1]+span << " " << period[2] << "\n";
					after << "v " << pos[static_cast<std::size_t>(v)][0]-span << " " << pos[static_cast<std::size_t>(v)][1]+span << " " << period[2] << "\n";
				after << "f " << base+5 << " " << base+6 << " " << base+7 << " " << base+8 << "\n";
				std::cerr << "[sym] fan OBJ exported to " << dir << "\n";
				}
					if (std::getenv("XTPMS_TRACE_PINCH_DOMAIN")) {
						for (int fi : dFaces) {
							const auto &df = octFaces[static_cast<std::size_t>(fi)];
							std::cerr << "[sym]   domain-face " << fi << "=(" << df[0] << "," << df[1]
									  << "," << df[2] << ") pe=";
							for (int k = 0; k < 3; ++k) {
								const int vi = df[static_cast<std::size_t>(k)];
								std::cerr << (onPeriodicBoundary[static_cast<std::size_t>(vi)][0] ? '1' : '0')
										  << (onPeriodicBoundary[static_cast<std::size_t>(vi)][1] ? '1' : '0')
										  << (onPeriodicBoundary[static_cast<std::size_t>(vi)][2] ? '1' : '0');
							}
							std::cerr << "\n";
						}
					}
				}
			}
			// True pinch (multiple link fans): one new vertex per fan.
			std::vector<int> rep(static_cast<std::size_t>(nComp), -1);
			std::map<int, int> rootRep;
			rootRep[fanFind(0)] = v;
			for (int c = 0; c < nComp; ++c) {
				const int root = fanFind(c);
				auto it = rootRep.find(root);
				if (it != rootRep.end()) {
					rep[static_cast<std::size_t>(c)] = it->second;
					continue;
				}
				rep[static_cast<std::size_t>(c)] = static_cast<int>(pos.size());
				pos.push_back(pos[static_cast<std::size_t>(v)]);
				posOctant.push_back(posOctant[static_cast<std::size_t>(v)]);
				posSign.push_back(posSign[static_cast<std::size_t>(v)]);
				posPerm.push_back(posPerm[static_cast<std::size_t>(v)]);
				rootRep[root] = rep[static_cast<std::size_t>(c)];
				++manifoldSplits;
			}
			for (int s = 0; s < nc; ++s) {
				const int id = rep[static_cast<std::size_t>(comp[static_cast<std::size_t>(s)])];
				faceCornerId[static_cast<std::size_t>(cornerFace[static_cast<std::size_t>(s)]) * 3 +
							 static_cast<std::size_t>(cornerLocal[static_cast<std::size_t>(s)])] = id;
			}
		}
		for (int fi = 0; fi < static_cast<int>(faces.size()); ++fi)
			for (int k = 0; k < 3; ++k) {
				const int id =
					faceCornerId[static_cast<std::size_t>(fi) * 3 + static_cast<std::size_t>(k)];
				if (id >= 0)
					faces[static_cast<std::size_t>(fi)][static_cast<std::size_t>(k)] = id;
			}
		if (manifoldSplits > 0)
			std::cerr << "[sym] manifold vertex-splits=" << manifoldSplits << "\n";
	}

	// ---- 5. Build OpenMesh from the (now manifold) soup; disk-split as last resort.
	// Post-weld soup snapshot (what add_face consumes) for failure dumps.
	const std::vector<Eigen::Vector3d> postweldPos = pos;
	const std::vector<int> postweldOct = posOctant;
	const std::vector<std::array<int, 3>> postweldFaces = faces;
	const std::vector<FaceEmitMeta> postweldMeta = faceMeta;
	if (useLockProp)
		mesh.remove_property(inLockProp);

	mesh.clear();
	std::vector<PeriodicTriMesh::VertexHandle> vhs;
	vhs.reserve(pos.size());
	for (const auto &p : pos)
		vhs.push_back(mesh.add_vertex(DefaultTriMesh::Point(static_cast<float>(p[0]),
														 static_cast<float>(p[1]),
														 static_cast<float>(p[2]))));
	int rejectedFaces = 0;
	int diskSplits = 0;
	int flippedWinding = 0;
	std::vector<std::array<Eigen::Vector3d, 3>> rejectedTris;
	std::vector<std::array<int, 3>> rejectedOct;
	std::vector<std::array<int, 3>> rejectedIdx;
	for (const auto &f : faces) {
		PeriodicTriMesh::VertexHandle v0 = vhs[static_cast<std::size_t>(f[0])];
		PeriodicTriMesh::VertexHandle v1 = vhs[static_cast<std::size_t>(f[1])];
		PeriodicTriMesh::VertexHandle v2 = vhs[static_cast<std::size_t>(f[2])];
		auto fh = mesh.add_face(v0, v1, v2);
		if (!fh.is_valid()) {
			fh = mesh.add_face(v0, v2, v1);
			if (fh.is_valid())
				++flippedWinding;
		}
		if (!fh.is_valid()) {
			PeriodicTriMesh::VertexHandle nv[3] = {v0, v1, v2};
			const int cornerOct[3] = {posOctant[static_cast<std::size_t>(f[0])],
									 posOctant[static_cast<std::size_t>(f[1])],
									 posOctant[static_cast<std::size_t>(f[2])]};
			const Eigen::Vector3d cornerSign[3] = {
				posSign[static_cast<std::size_t>(f[0])], posSign[static_cast<std::size_t>(f[1])],
				posSign[static_cast<std::size_t>(f[2])]};
			const std::array<int, 3> cornerPerm[3] = {
				posPerm[static_cast<std::size_t>(f[0])], posPerm[static_cast<std::size_t>(f[1])],
				posPerm[static_cast<std::size_t>(f[2])]};
			int order[3] = {0, 1, 2};
			std::sort(order, order + 3, [&](int ia, int ib) {
				return mesh.valence(nv[ia]) > mesh.valence(nv[ib]);
			});
			for (int attempt = 0; attempt < 3 && !fh.is_valid(); ++attempt) {
				const int k = order[attempt];
				nv[k] = mesh.add_vertex(mesh.point(nv[k]));
				vhs.push_back(nv[k]);
				pos.push_back(toEig(mesh.point(nv[k])));
				posOctant.push_back(cornerOct[k]);
				posSign.push_back(cornerSign[k]);
				posPerm.push_back(cornerPerm[k]);
				++diskSplits;
				fh = mesh.add_face(nv[0], nv[1], nv[2]);
				if (!fh.is_valid())
					fh = mesh.add_face(nv[0], nv[2], nv[1]);
			}
		}
		if (!fh.is_valid()) {
			++rejectedFaces;
			rejectedTris.push_back({pos[static_cast<std::size_t>(f[0])],
									pos[static_cast<std::size_t>(f[1])],
									pos[static_cast<std::size_t>(f[2])]});
			rejectedOct.push_back({posOctant[static_cast<std::size_t>(f[0])],
								   posOctant[static_cast<std::size_t>(f[1])],
								   posOctant[static_cast<std::size_t>(f[2])]});
			rejectedIdx.push_back(f);
		}
	}
	if (diskSplits > 0)
		std::cerr << "[sym] disk-splits=" << diskSplits << "\n";
	if (flippedWinding > 0)
		std::cerr << "[sym] add_face reversed winding on " << flippedWinding << " faces\n";
	if (rejectedFaces > 0)
		std::cerr << "[sym] add_face rejected " << rejectedFaces << " / " << faces.size()
				  << "\n";

	// Diagnostic-only: on assembly failure dump pre-weld (+ post-weld) soup for offline audit.
	if ((diskSplits > 0 || rejectedFaces > 0) && std::getenv("XTPMS_SYM_SOUP_DUMP")) {
		const std::string dumpDir = std::getenv("XTPMS_SYM_SOUP_DUMP");
		auto writeSoup = [&](const std::string &tag, const std::vector<Eigen::Vector3d> &P,
							 const std::vector<int> &Oct,
							 const std::vector<std::array<int, 3>> &F,
							 const std::vector<FaceEmitMeta> &M) {
			{
				std::ofstream ofs(dumpDir + "/" + tag + "_pos.txt");
				ofs << "# i x y z octant\n";
				for (std::size_t i = 0; i < P.size(); ++i) {
					const int oi = (i < Oct.size()) ? Oct[i] : -1;
					ofs << i << " " << P[i][0] << " " << P[i][1] << " " << P[i][2] << " " << oi
						<< "\n";
				}
			}
			{
				std::ofstream ofs(dumpDir + "/" + tag + "_faces.txt");
				ofs << "# fi v0 v1 v2 gi domainFi gid det\n";
				for (std::size_t fi = 0; fi < F.size(); ++fi) {
					const auto &f = F[fi];
					FaceEmitMeta meta{};
					if (fi < M.size())
						meta = M[fi];
					ofs << fi << " " << f[0] << " " << f[1] << " " << f[2] << " " << meta.gi
						<< " " << meta.domainFi << " " << meta.gid << " " << meta.det << "\n";
				}
			}
			std::cerr << "[sym] wrote " << tag << " soup dump to " << dumpDir << " (nv="
					  << P.size() << " nf=" << F.size() << ")\n";
		};
		writeSoup("preweld", preweldPos, preweldOct, preweldFaces, preweldMeta);
		writeSoup("postweld", postweldPos, postweldOct, postweldFaces, postweldMeta);
		{
			std::ofstream ofs(dumpDir + "/domain_faces.txt");
			ofs << "# domainFi o0 o1 o2\n";
			for (std::size_t i = 0; i < octFaces.size(); ++i)
				ofs << i << " " << octFaces[i][0] << " " << octFaces[i][1] << " "
					<< octFaces[i][2] << "\n";
		}
	}

	// Disk-splits / flipped windings can still leave opposite-winding digons.
	mesh.removeDuplicateFaces();
	mesh.removeDegenerateFaces(1e-12);
	mesh.removeTinyAreaComponents(1e-10);

	if (const char *dumpPath = std::getenv("XTPMS_SYM_DUMP"))
		mesh.saveUnitCell(dumpPath, /*split=*/true);

	// Patch maps from orbit bookkeeping (posOctant / posSign / posPerm).
	patchOf_.assign(mesh.n_vertices(), -1);
	sign_.assign(mesh.n_vertices(), Eigen::Vector3d(1.0, 1.0, 1.0));
	perm_.assign(mesh.n_vertices(), std::array<int, 3>{{0, 1, 2}});
	int unmapped = 0;
	for (std::size_t i = 0; i < pos.size() && i < patchOf_.size(); ++i) {
		const int oi = posOctant[i];
		if (oi < 0 || oi >= nPatch_) {
			++unmapped;
			continue;
		}
		patchOf_[i] = oi;
		sign_[i] = posSign[i];
		if (i < posPerm.size())
			perm_[i] = posPerm[i];
	}
	for (std::size_t i = pos.size(); i < patchOf_.size(); ++i)
		++unmapped;
	if (unmapped > 0)
		std::cerr << "[sym] " << unmapped << " vertices were not mapped back onto the domain\n";

	// Snap tagged verts onto c / 0 / L, then write pe/mi locks onto the output mesh so a
	// subsequent rebuild(rebuild(x)) (or tailorADC warm) can inherit them without an
	// explicit lock vector — mesh.clear() above dropped any prior v:inSymLock.
	constrainToPlanes(mesh);
	{
		const auto outLocks = exportRemeshLocks();
		OpenMesh::VPropHandleT<std::uint16_t> outLockProp;
		if (!mesh.get_property_handle(outLockProp, "v:inSymLock"))
			mesh.add_property(outLockProp, "v:inSymLock");
		for (auto vh : mesh.vertices()) {
			const std::size_t i = static_cast<std::size_t>(vh.idx());
			mesh.property(outLockProp, vh) =
				(i < outLocks.size()) ? outLocks[i] : static_cast<std::uint16_t>(0);
		}
	}

	{
		double area = 0.0, maxDiam = 0.0;
		int bnd = 0;
		for (auto fh : mesh.faces()) {
			Eigen::Vector3d p[3];
			int k = 0;
			for (auto vh : mesh.fv_range(fh))
				p[k++] = toEig(mesh.point(vh));
			area += 0.5 * (p[1] - p[0]).cross(p[2] - p[0]).norm();
			for (int i = 0; i < 3; ++i)
				maxDiam = std::max(maxDiam, (p[(i + 1) % 3] - p[i]).norm());
		}
		for (auto eh : mesh.edges())
			if (mesh.is_boundary(eh))
				++bnd;
		const int chi = static_cast<int>(mesh.n_vertices()) - static_cast<int>(mesh.n_edges()) +
						static_cast<int>(mesh.n_faces());
		std::cerr << "[sym] rebuilt cell: v=" << mesh.n_vertices() << " f=" << mesh.n_faces()
				  << " patch=" << nPatch_ << " area=" << area << " maxEdge=" << maxDiam
				  << " boundaryEdges=" << bnd << " rejected=" << rejectedFaces << " chi=" << chi
				  << "\n";
		if (stats) {
			stats->finalArea = area;
			stats->finalFaces = static_cast<int>(mesh.n_faces());
			stats->rejected = rejectedFaces;
			stats->boundaryEdges = bnd;
			stats->chi = chi;
		}

		if (bnd > 0) {
			// Taxonomy of open edges vs period planes (no distance invent of pe — report only).
			int missingPeNear = 0, notNearPeriod = 0;
			constexpr double peEps = 1e-5;
			auto nearPeriod = [&](const Eigen::Vector3d& p) {
				for (int a = 0; a < 3; ++a)
					if (std::abs(p[a]) <= peEps || std::abs(p[a] - period[a]) <= peEps)
						return true;
				return false;
			};
			for (auto eh : mesh.edges()) {
				if (!mesh.is_boundary(eh))
					continue;
				auto he = mesh.halfedge_handle(eh, 0);
				const Eigen::Vector3d a =
					toEig(mesh.point(mesh.from_vertex_handle(he)));
				const Eigen::Vector3d b = toEig(mesh.point(mesh.to_vertex_handle(he)));
				if (nearPeriod(a) || nearPeriod(b))
					++missingPeNear;
				else
					++notNearPeriod;
			}
			std::cerr << "[sym] bnd-taxonomy missingPeNear=" << missingPeNear
					  << " notNearPeriod=" << notNearPeriod
					  << " (locksWereLive=" << (useLockProp ? 1 : 0) << ")\n";
		}

		if (bnd > 0 || rejectedFaces > 0) {
			int oi = -1, vi = -1;
			for (auto eh : mesh.edges()) {
				if (!mesh.is_boundary(eh))
					continue;
				auto he = mesh.halfedge_handle(eh, 0);
				vi = mesh.from_vertex_handle(he).idx();
				oi = (vi >= 0 && vi < static_cast<int>(patchOf_.size()))
						 ? patchOf_[static_cast<std::size_t>(vi)]
						 : -1;
				break;
			}
			if (oi < 0 && !rejectedOct.empty())
				oi = rejectedOct[0][0];
			const Eigen::Vector3d wp =
				(vi >= 0) ? toEig(mesh.point(PeriodicTriMesh::VertexHandle(vi)))
						  : Eigen::Vector3d::Zero();
			std::cerr << "[sym] fail vert mesh=" << vi << " oct=" << oi << " world=(" << wp[0]
					  << "," << wp[1] << "," << wp[2] << ")";
			if (oi >= 0 && oi < nPatch_) {
				const Eigen::Vector3d &qc = oct[static_cast<std::size_t>(oi)];
				const auto &mi = onMirror[static_cast<std::size_t>(oi)];
				const auto &pe = onPeriodic[static_cast<std::size_t>(oi)];
				std::cerr << " centred=(" << qc[0] << "," << qc[1] << "," << qc[2] << ")"
						  << " onMirror=(" << mi[0] << "," << mi[1] << "," << mi[2] << ")"
						  << " onPeriodic=(" << pe[0] << "," << pe[1] << "," << pe[2] << ")\n";
				int inc = 0;
				for (const auto &f : octFaces) {
					if (f[0] != oi && f[1] != oi && f[2] != oi)
						continue;
					std::cerr << "[sym]   octFace[" << inc++ << "]=(" << f[0] << "," << f[1]
							  << "," << f[2] << ")\n";
					if (inc >= 12)
						break;
				}
				std::set<int> orbitIds;
				for (int gid = 0; gid < 48; ++gid) {
					const int id =
						vertexOf[static_cast<std::size_t>(oi)][static_cast<std::size_t>(gid)];
					if (id >= 0)
						orbitIds.insert(id);
				}
				std::cerr << "[sym]   orbitPosIds:";
				for (int id : orbitIds)
					std::cerr << " " << id;
				std::cerr << "\n";
				int em = 0;
				for (const auto &f : faces) {
					bool hit = false;
					for (int id : orbitIds)
						if (f[0] == id || f[1] == id || f[2] == id) {
							hit = true;
							break;
						}
					if (!hit)
						continue;
					std::cerr << "[sym]   emittedFace[" << em++ << "]=(" << f[0] << "," << f[1]
							  << "," << f[2] << ") oct=("
							  << posOctant[static_cast<std::size_t>(f[0])] << ","
							  << posOctant[static_cast<std::size_t>(f[1])] << ","
							  << posOctant[static_cast<std::size_t>(f[2])] << ")\n";
					if (em >= 16)
						break;
				}
				int rj = 0;
				for (std::size_t r = 0; r < rejectedOct.size() && rj < 12; ++r) {
					const auto &ro = rejectedOct[r];
					const auto &ri = rejectedIdx[r];
					std::cerr << "[sym]   rejected[" << rj++ << "] idx=(" << ri[0] << "," << ri[1]
							  << "," << ri[2] << ") oct=(" << ro[0] << "," << ro[1] << ","
							  << ro[2] << ") tris=(" << rejectedTris[r][0].transpose() << " | "
							  << rejectedTris[r][1].transpose() << " | "
							  << rejectedTris[r][2].transpose() << ")\n";
				}
			} else {
				std::cerr << "\n";
			}
		}

		if (const char *failPath = std::getenv("XTPMS_SYM_FAIL_DUMP")) {
			if (rejectedFaces > 0 || bnd > 0) {
				PeriodicTriMesh dump = mesh;
				dump.splitUnitCell(/*splitEdges=*/true);
				std::ofstream fh(failPath);
				fh << "# sym rebuild failure: rejectedFaces=" << rejectedFaces
				   << " boundaryEdges=" << bnd << "\n";
				for (auto vh : dump.vertices()) {
					const auto p = dump.point(vh);
					fh << "v " << p[0] << " " << p[1] << " " << p[2] << "\n";
				}
				for (auto face : dump.faces()) {
					fh << "f";
					for (auto vh : dump.fv_range(face))
						fh << " " << (vh.idx() + 1);
					fh << "\n";
				}
				fh << "g rejected\n";
				int base = static_cast<int>(dump.n_vertices());
				for (const auto &t : rejectedTris) {
					for (int k = 0; k < 3; ++k)
						fh << "v " << t[static_cast<std::size_t>(k)][0] << " "
						   << t[static_cast<std::size_t>(k)][1] << " "
						   << t[static_cast<std::size_t>(k)][2] << "\n";
					fh << "f " << (base + 1) << " " << (base + 2) << " " << (base + 3) << "\n";
					base += 3;
				}
				fh << "g boundary\n";
				for (auto eh : mesh.edges()) {
					if (!mesh.is_boundary(eh))
						continue;
					auto he = mesh.halfedge_handle(eh, 0);
					const Eigen::Vector3d a = toEig(mesh.point(mesh.from_vertex_handle(he)));
					const Eigen::Vector3d b = toEig(mesh.point(mesh.to_vertex_handle(he)));
					fh << "v " << a[0] << " " << a[1] << " " << a[2] << "\n";
					fh << "v " << b[0] << " " << b[1] << " " << b[2] << "\n";
					fh << "l " << (base + 1) << " " << (base + 2) << "\n";
					base += 2;
				}
				std::cerr << "[sym] wrote failure dump " << failPath << "\n";
			}
		}
	}
}

inline void SymmetryPatch::project(std::vector<Eigen::Vector3d> &field) const {
	if (nPatch_ <= 0 || field.size() != patchOf_.size()) {
		if (std::getenv("XTPMS_LOG_PLANE_DRIFT") != nullptr)
			std::cerr << "[sym] project skipped nPatch=" << nPatch_ << " field=" << field.size()
					  << " patchOf=" << patchOf_.size() << "\n";
		return;
	}
	std::vector<Eigen::Vector3d> acc(static_cast<std::size_t>(nPatch_), Eigen::Vector3d::Zero());
	std::vector<int> hits(static_cast<std::size_t>(nPatch_), 0);
	for (std::size_t v = 0; v < field.size(); ++v) {
		const int p = patchOf_[v];
		if (p < 0 || p >= nPatch_)
			continue;
		symmetry_detail::GEl g;
		g.sign = {{sign_[v][0] >= 0.0 ? 1 : -1, sign_[v][1] >= 0.0 ? 1 : -1,
				   sign_[v][2] >= 0.0 ? 1 : -1}};
		if (v < perm_.size())
			g.perm = perm_[v];
		g.det = symmetry_detail::gelDet(g);
		acc[static_cast<std::size_t>(p)] += symmetry_detail::applyGelInv(g, field[v]);
		++hits[static_cast<std::size_t>(p)];
	}
	for (int p = 0; p < nPatch_; ++p) {
		const auto k = static_cast<std::size_t>(p);
		if (hits[k] > 0)
			acc[k] /= static_cast<double>(hits[k]);
		// Zero locked domain axes from rebuild tags (not a geometric proximity test).
		for (int a = 0; a < 3; ++a) {
			const bool mir =
				(k < onMirror_.size()) && onMirror_[k][static_cast<std::size_t>(a)];
			const bool per =
				(k < onPeriodic_.size()) && onPeriodic_[k][static_cast<std::size_t>(a)];
			if (mir || per)
				acc[k][a] = 0.0;
		}
		if (k < onDiag_.size()) {
			if (onDiag_[k][0]) {
				const double m = 0.5 * (acc[k][0] + acc[k][1]);
				acc[k][0] = m;
				acc[k][1] = m;
			}
			if (onDiag_[k][1]) {
				const double m = 0.5 * (acc[k][1] + acc[k][2]);
				acc[k][1] = m;
				acc[k][2] = m;
			}
		}
	}
	for (std::size_t v = 0; v < field.size(); ++v) {
		const int p = patchOf_[v];
		if (p < 0 || p >= nPatch_)
			continue;
		symmetry_detail::GEl g;
		g.sign = {{sign_[v][0] >= 0.0 ? 1 : -1, sign_[v][1] >= 0.0 ? 1 : -1,
				   sign_[v][2] >= 0.0 ? 1 : -1}};
		if (v < perm_.size())
			g.perm = perm_[v];
		g.det = symmetry_detail::gelDet(g);
		field[v] = symmetry_detail::applyGel(g, acc[static_cast<std::size_t>(p)]);
		// Re-apply locks in world components. Domain zeroing + applyGel leaves a residual
		// on Oh diagonals when orbit signs differ: equal domain (m,m) becomes (m,-m).
		const auto pk = static_cast<std::size_t>(p);
		const auto &perm = g.perm;
		const auto &sg = g.sign;
		for (int a = 0; a < 3; ++a) {
			const bool mir =
				(pk < onMirror_.size()) && onMirror_[pk][static_cast<std::size_t>(a)];
			const bool per =
				(pk < onPeriodic_.size()) && onPeriodic_[pk][static_cast<std::size_t>(a)];
			if (!mir && !per)
				continue;
			for (int j = 0; j < 3; ++j)
				if (perm[static_cast<std::size_t>(j)] == a)
					field[v][j] = 0.0;
		}
		auto lockDiagStep = [&](int a0, int a1) {
			int j0 = -1, j1 = -1;
			for (int j = 0; j < 3; ++j) {
				if (perm[static_cast<std::size_t>(j)] == a0)
					j0 = j;
				if (perm[static_cast<std::size_t>(j)] == a1)
					j1 = j;
			}
			if (j0 < 0 || j1 < 0)
				return;
			const double s0 = static_cast<double>(sg[static_cast<std::size_t>(j0)]);
			const double s1 = static_cast<double>(sg[static_cast<std::size_t>(j1)]);
			const double m = 0.5 * (s0 * field[v][j0] + s1 * field[v][j1]);
			field[v][j0] = s0 * m;
			field[v][j1] = s1 * m;
		};
		if (pk < onDiag_.size()) {
			if (onDiag_[pk][0])
				lockDiagStep(0, 1);
			if (onDiag_[pk][1])
				lockDiagStep(1, 2);
		}
	}
}

inline void SymmetryPatch::constrainToPlanes(PeriodicTriMesh &mesh) const {
	if (nPatch_ <= 0 || patchOf_.size() != mesh.n_vertices())
		return;
	const Eigen::Vector3d c = cellHalf_;
	const Eigen::Vector3d period = 2.0 * c;
	for (auto vh : mesh.vertices()) {
		const std::size_t v = static_cast<std::size_t>(vh.idx());
		if (v >= patchOf_.size())
			continue;
		const int p = patchOf_[v];
		if (p < 0 || p >= nPatch_)
			continue;
		const auto pk = static_cast<std::size_t>(p);
		const auto &perm = (v < perm_.size()) ? perm_[v] : std::array<int, 3>{{0, 1, 2}};
		const Eigen::Vector3d s =
			(v < sign_.size()) ? sign_[v] : Eigen::Vector3d(1.0, 1.0, 1.0);
		Eigen::Vector3d pt = toEig(mesh.point(vh));
		(void)s;
		for (int a = 0; a < 3; ++a) {
			const bool mir =
				(pk < onMirror_.size()) && onMirror_[pk][static_cast<std::size_t>(a)];
			const bool per =
				(pk < onPeriodic_.size()) && onPeriodic_[pk][static_cast<std::size_t>(a)];
			if (!mir && !per)
				continue;
			for (int j = 0; j < 3; ++j) {
				if (perm[static_cast<std::size_t>(j)] != a)
					continue;
				if (mir) {
					pt[j] = c[j];
				} else {
					// Keep the vertex on whichever period face it already occupies.
					// Sign-based L vs 0 is wrong after L/0 weld (one representative per pair).
					pt[j] = (std::abs(pt[j] - period[j]) <= std::abs(pt[j])) ? period[j] : 0.0;
				}
			}
		}
		if (pk < onDiag_.size()) {
			// Domain q[a0]==q[a1] ⇒ s[j0]*(p[j0]-c)==s[j1]*(p[j1]-c). Opposite orbit
			// signs land on x=-y-style planes; raw p[j0]==p[j1] would yank them off-orbit.
			auto lockDiag = [&](int a0, int a1) {
				int j0 = -1, j1 = -1;
				for (int j = 0; j < 3; ++j) {
					if (perm[static_cast<std::size_t>(j)] == a0)
						j0 = j;
					if (perm[static_cast<std::size_t>(j)] == a1)
						j1 = j;
				}
				if (j0 < 0 || j1 < 0)
					return;
				const double s0 = (j0 < 3 && s[j0] >= 0.0) ? 1.0 : -1.0;
				const double s1 = (j1 < 3 && s[j1] >= 0.0) ? 1.0 : -1.0;
				const double m =
					0.5 * (s0 * (pt[j0] - c[j0]) + s1 * (pt[j1] - c[j1]));
				pt[j0] = c[j0] + s0 * m;
				pt[j1] = c[j1] + s1 * m;
			};
			if (onDiag_[pk][0])
				lockDiag(0, 1);
			if (onDiag_[pk][1])
				lockDiag(1, 2);
		}
		mesh.set_point(vh, toOM(pt));
	}
}

inline double SymmetryPatch::maxTaggedPlaneDrift(const PeriodicTriMesh &mesh) const {
	if (nPatch_ <= 0 || patchOf_.size() != mesh.n_vertices())
		return 0.0;
	const Eigen::Vector3d c = cellHalf_;
	const Eigen::Vector3d period = 2.0 * c;
	double maxD = 0.0;
	for (auto vh : mesh.vertices()) {
		const std::size_t v = static_cast<std::size_t>(vh.idx());
		if (v >= patchOf_.size())
			continue;
		const int p = patchOf_[v];
		if (p < 0 || p >= nPatch_)
			continue;
		const auto pk = static_cast<std::size_t>(p);
		const auto &perm = (v < perm_.size()) ? perm_[v] : std::array<int, 3>{{0, 1, 2}};
		const Eigen::Vector3d pt = toEig(mesh.point(vh));
		for (int a = 0; a < 3; ++a) {
			const bool mir =
				(pk < onMirror_.size()) && onMirror_[pk][static_cast<std::size_t>(a)];
			const bool per =
				(pk < onPeriodic_.size()) && onPeriodic_[pk][static_cast<std::size_t>(a)];
			if (!mir && !per)
				continue;
			for (int j = 0; j < 3; ++j) {
				if (perm[static_cast<std::size_t>(j)] != a)
					continue;
				if (mir)
					maxD = std::max(maxD, std::abs(pt[j] - c[j]));
				else {
					const double d0 = std::abs(pt[j]);
					const double dL = std::abs(pt[j] - period[j]);
					maxD = std::max(maxD, std::min(d0, dL));
				}
			}
		}
		if (pk < onDiag_.size()) {
			const Eigen::Vector3d sg =
				(v < sign_.size()) ? sign_[v] : Eigen::Vector3d(1.0, 1.0, 1.0);
			auto diagDrift = [&](int a0, int a1) {
				int j0 = -1, j1 = -1;
				for (int j = 0; j < 3; ++j) {
					if (perm[static_cast<std::size_t>(j)] == a0)
						j0 = j;
					if (perm[static_cast<std::size_t>(j)] == a1)
						j1 = j;
				}
				if (j0 < 0 || j1 < 0)
					return;
				const double s0 = (sg[j0] >= 0.0) ? 1.0 : -1.0;
				const double s1 = (sg[j1] >= 0.0) ? 1.0 : -1.0;
				maxD = std::max(
					maxD, std::abs(s0 * (pt[j0] - c[j0]) - s1 * (pt[j1] - c[j1])));
			};
			if (onDiag_[pk][0])
				diagDrift(0, 1);
			if (onDiag_[pk][1])
				diagDrift(1, 2);
		}
	}
	return maxD;
}

inline double SymmetryPatch::maxTaggedStepNormal(const std::vector<Eigen::Vector3d> &field) const {
	if (nPatch_ <= 0 || field.size() != patchOf_.size())
		return 0.0;
	double maxN = 0.0;
	for (std::size_t v = 0; v < field.size(); ++v) {
		const int p = patchOf_[v];
		if (p < 0 || p >= nPatch_)
			continue;
		const auto pk = static_cast<std::size_t>(p);
		const auto &perm = (v < perm_.size()) ? perm_[v] : std::array<int, 3>{{0, 1, 2}};
		for (int a = 0; a < 3; ++a) {
			const bool mir =
				(pk < onMirror_.size()) && onMirror_[pk][static_cast<std::size_t>(a)];
			const bool per =
				(pk < onPeriodic_.size()) && onPeriodic_[pk][static_cast<std::size_t>(a)];
			if (!mir && !per)
				continue;
			for (int j = 0; j < 3; ++j) {
				if (perm[static_cast<std::size_t>(j)] != a)
					continue;
				maxN = std::max(maxN, std::abs(field[v][j]));
			}
		}
		if (pk < onDiag_.size()) {
			const Eigen::Vector3d sg =
				(v < sign_.size()) ? sign_[v] : Eigen::Vector3d(1.0, 1.0, 1.0);
			auto diagStep = [&](int a0, int a1) {
				int j0 = -1, j1 = -1;
				for (int j = 0; j < 3; ++j) {
					if (perm[static_cast<std::size_t>(j)] == a0)
						j0 = j;
					if (perm[static_cast<std::size_t>(j)] == a1)
						j1 = j;
				}
				if (j0 < 0 || j1 < 0)
					return;
				const double s0 = (sg[j0] >= 0.0) ? 1.0 : -1.0;
				const double s1 = (sg[j1] >= 0.0) ? 1.0 : -1.0;
				maxN = std::max(maxN, std::abs(s0 * field[v][j0] - s1 * field[v][j1]));
			};
			if (onDiag_[pk][0])
				diagStep(0, 1);
			if (onDiag_[pk][1])
				diagStep(1, 2);
		}
	}
	return maxN;
}

inline std::vector<std::uint16_t> SymmetryPatch::exportRemeshLocks() const {
	// Bit layout must match SymPlaneLock in PeriodicRemesh.h.
	constexpr std::uint16_t kCx = 0x001, kPx = 0x008;
	constexpr std::uint16_t kXY = 0x040, kYZ = 0x080, kXZ = 0x400;
	constexpr std::uint16_t kXYo = 0x100, kYZo = 0x200, kXZo = 0x800;
	std::vector<std::uint16_t> out;
	if (nPatch_ <= 0 || patchOf_.empty())
		return out;
	out.assign(patchOf_.size(), 0);
	for (std::size_t v = 0; v < patchOf_.size(); ++v) {
		const int p = patchOf_[v];
		if (p < 0 || p >= nPatch_)
			continue;
		const auto pk = static_cast<std::size_t>(p);
		const auto &perm = (v < perm_.size()) ? perm_[v] : std::array<int, 3>{{0, 1, 2}};
		const Eigen::Vector3d sg =
			(v < sign_.size()) ? sign_[v] : Eigen::Vector3d(1.0, 1.0, 1.0);
		std::uint16_t L = 0;
		for (int a = 0; a < 3; ++a) {
			const bool mir =
				(pk < onMirror_.size()) && onMirror_[pk][static_cast<std::size_t>(a)];
			const bool per =
				(pk < onPeriodic_.size()) && onPeriodic_[pk][static_cast<std::size_t>(a)];
			if (!mir && !per)
				continue;
			for (int j = 0; j < 3; ++j) {
				if (perm[static_cast<std::size_t>(j)] != a)
					continue;
				if (mir)
					L = static_cast<std::uint16_t>(L | (kCx << j));
				if (per)
					L = static_cast<std::uint16_t>(L | (kPx << j));
			}
		}
		auto addDiag = [&](int a0, int a1) {
			if (pk >= onDiag_.size())
				return;
			const int di = (a0 == 0 && a1 == 1) ? 0 : 1;
			if (!onDiag_[pk][static_cast<std::size_t>(di)])
				return;
			int j0 = -1, j1 = -1;
			for (int j = 0; j < 3; ++j) {
				if (perm[static_cast<std::size_t>(j)] == a0)
					j0 = j;
				if (perm[static_cast<std::size_t>(j)] == a1)
					j1 = j;
			}
			if (j0 < 0 || j1 < 0)
				return;
			if (j0 > j1)
				std::swap(j0, j1);
			const double s0 = (sg[j0] >= 0.0) ? 1.0 : -1.0;
			const double s1 = (sg[j1] >= 0.0) ? 1.0 : -1.0;
			const bool eq = (s0 * s1 > 0.0);
			if (j0 == 0 && j1 == 1)
				L = static_cast<std::uint16_t>(L | (eq ? kXY : kXYo));
			else if (j0 == 1 && j1 == 2)
				L = static_cast<std::uint16_t>(L | (eq ? kYZ : kYZo));
			else if (j0 == 0 && j1 == 2)
				L = static_cast<std::uint16_t>(L | (eq ? kXZ : kXZo));
		};
		addDiag(0, 1);
		addDiag(1, 2);
		out[v] = L;
	}
	return out;
}

} // namespace xtpms
