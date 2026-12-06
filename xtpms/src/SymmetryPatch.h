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
#include <iostream>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>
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
	/// Domain as an open mesh (world coords); for diagnostics only.
	PeriodicTriMesh domainMesh;
};

class SymmetryPatch {
public:
	bool enabled = false;
	OrthoSymmetryMode mode = OrthoSymmetryMode::Eighth;

	/// Cut the fundamental domain out of `mesh`, rebuild the full cell from the group
	/// orbit, and replace `mesh` by the rebuilt (exactly symmetric) mesh.
	void rebuild(PeriodicTriMesh &mesh, SymRebuildStats *stats = nullptr);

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

inline void SymmetryPatch::rebuild(PeriodicTriMesh &mesh, SymRebuildStats *stats) {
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

	mesh.splitUnitCell(/*splitEdges=*/true);

	// ---- 1. Topological octant cut.
	// Original mesh vertices map to at most one octant index.  SH intersections are
	// shared per cut-edge (endpoint oct ids + clip axis) — no coordinate key / tol weld.
	std::vector<Eigen::Vector3d> oct;
	std::vector<std::array<bool, 3>> onMirror;
	std::vector<std::array<bool, 3>> onPeriodic;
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

	auto forceFlags = [&](Eigen::Vector3d &q, std::array<bool, 3> &mi, std::array<bool, 3> &pe) {
		for (int a = 0; a < 3; ++a) {
			if (mi[static_cast<std::size_t>(a)])
				q[a] = 0.0;
			if (pe[static_cast<std::size_t>(a)])
				q[a] = half[a];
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
		forceFlags(oct[static_cast<std::size_t>(id)], onMirror[static_cast<std::size_t>(id)],
				   onPeriodic[static_cast<std::size_t>(id)]);
	};

	auto newOct = [&](Eigen::Vector3d q, std::array<bool, 3> mi, std::array<bool, 3> pe) {
		forceFlags(q, mi, pe);
		const int id = static_cast<int>(oct.size());
		oct.push_back(q);
		onMirror.push_back(mi);
		onPeriodic.push_back(pe);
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
		const int id = newOct(q, mi, pe);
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
	for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
		std::vector<PVert> poly;
		// Classification snap only (remesh float noise).  Dedup stays topological —
		// meshToOct / cut-edge caches — never a coordinate key weld.
		// Only the L-side period face (q≈+half) enters the octant; world≈0 stays at
		// q≈−half and is clipped out — its image is created by orbit L↔0 pairing.
		// Classify-only snap for remesh float noise (weld stays topological).
		constexpr double planeEps = 1e-5;
		for (auto vh : mesh.fv_range(*fit)) {
			const Eigen::Vector3d world = toEig(mesh.point(vh));
			PVert v;
			v.vh = vh;
			v.fromMesh = true;
			v.q = world - c;
			for (int a = 0; a < 3; ++a) {
				if (std::abs(world[a] - c[a]) <= planeEps || std::abs(v.q[a]) <= planeEps) {
					v.mi[static_cast<std::size_t>(a)] = true;
					v.q[a] = 0.0;
				}
				if (std::abs(world[a] - period[a]) <= planeEps ||
					std::abs(v.q[a] - half[a]) <= planeEps) {
					v.pe[static_cast<std::size_t>(a)] = true;
					v.q[a] = half[a];
				} else if (std::abs(world[a]) <= planeEps) {
					v.pe[static_cast<std::size_t>(a)] = true; // tag only; keep q = −half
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
			// No tEps endpoint snap: remesh keeps mirror/period verts locked on-plane, so SH
			// should only see exact plane hits or genuine straddles (cut at the intersection).
			std::vector<PVert> out;
			for (std::size_t i = 0; i < poly.size(); ++i) {
				PVert a = poly[i];
				PVert b = poly[(i + 1) % poly.size()];
				// Classify-only graze for float noise. Keep tiny — large graze opens bnd>0.
				constexpr double grazeEps = 1e-8;
				if (std::abs(a.q[axis]) <= grazeEps) {
					a.q[axis] = 0.0;
					a.mi[static_cast<std::size_t>(axis)] = true;
				}
				if (std::abs(b.q[axis]) <= grazeEps) {
					b.q[axis] = 0.0;
					b.mi[static_cast<std::size_t>(axis)] = true;
				}
				const double da = a.q[axis], db = b.q[axis];
				if (da >= 0.0) {
					++keepCount;
					if (da == 0.0)
						a.mi[static_cast<std::size_t>(axis)] = true;
					if (a.id < 0 && a.fromMesh)
						a.id = origOct(a.vh, a.q, a.mi, a.pe);
					else if (a.id < 0)
						a.id = newOct(a.q, a.mi, a.pe);
					out.push_back(a);
				}
				if ((da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0)) {
					++crossCount;
					const double t = da / (da - db);
					PVert q;
					q.fromMesh = false;
					q.q = a.q + t * (b.q - a.q);
					q.q[axis] = 0.0;
					q.mi[static_cast<std::size_t>(axis)] = true;
					for (int o = 0; o < 3; ++o) {
						if (o == axis)
							continue;
						q.mi[static_cast<std::size_t>(o)] =
							a.mi[static_cast<std::size_t>(o)] && b.mi[static_cast<std::size_t>(o)];
						q.pe[static_cast<std::size_t>(o)] =
							a.pe[static_cast<std::size_t>(o)] && b.pe[static_cast<std::size_t>(o)];
					}

					if (a.fromMesh && b.fromMesh) {
						MeshCutKey ck{std::min(a.vh.idx(), b.vh.idx()),
									  std::max(a.vh.idx(), b.vh.idx()), axis};
						auto it = meshCutCache.find(ck);
						if (it != meshCutCache.end()) {
							q.id = it->second;
							orFlags(q.id, q.mi, q.pe);
						} else {
							q.id = newOct(q.q, q.mi, q.pe);
							meshCutCache.emplace(ck, q.id);
						}
					} else if (!a.fromMesh && !b.fromMesh) {
						if (a.id < 0)
							a.id = newOct(a.q, a.mi, a.pe);
						if (b.id < 0)
							b.id = newOct(b.q, b.mi, b.pe);
						OctCutKey ck{std::min(a.id, b.id), std::max(a.id, b.id), axis};
						auto it = octCutCache.find(ck);
						if (it != octCutCache.end()) {
							q.id = it->second;
							orFlags(q.id, q.mi, q.pe);
						} else {
							q.id = newOct(q.q, q.mi, q.pe);
							octCutCache.emplace(ck, q.id);
						}
					} else {
						// Mixed mesh↔cut edge: never insert an exterior mesh vert into oct.
						const PVert &meshEnd = a.fromMesh ? a : b;
						PVert &cutEnd = a.fromMesh ? b : a;
						if (cutEnd.id < 0)
							cutEnd.id = newOct(cutEnd.q, cutEnd.mi, cutEnd.pe);
						MixCutKey ck{meshEnd.vh.idx(), cutEnd.id, axis};
						auto it = mixCutCache.find(ck);
						if (it != mixCutCache.end()) {
							q.id = it->second;
							orFlags(q.id, q.mi, q.pe);
						} else {
							q.id = newOct(q.q, q.mi, q.pe);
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
				else
					v.id = newOct(v.q, v.mi, v.pe);
			}
		}
		for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
			const int a = poly[0].id, b = poly[i].id, d = poly[i + 1].id;
			if (a != b && b != d && a != d)
				octFaces.push_back({a, b, d});
		}
	}

	// Diagonal flags for Oh (x=y, y=z); Eighth leaves them false.
	std::vector<std::array<bool, 2>> onDiag(oct.size(), std::array<bool, 2>{{false, false}});

	std::cerr << "[sym] octant: v=" << oct.size() << " f=" << octFaces.size()
			  << " meshCuts=" << meshCutCache.size() << " octCuts=" << octCutCache.size()
			  << " mixCuts=" << mixCutCache.size() << " cross=" << crossCount
			  << " keep=" << keepCount << "\n";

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
							qv.id = newOct(qv.q, qv.mi, qv.pe);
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
		constexpr double kMinDomainArea = 1e-12;
		std::vector<std::array<int, 3>> kept;
		kept.reserve(octFaces.size());
		int degenerateSkipped = 0;
		for (const auto &f : octFaces) {
			const double a = triArea(oct[static_cast<std::size_t>(f[0])],
									 oct[static_cast<std::size_t>(f[1])],
									 oct[static_cast<std::size_t>(f[2])]);
			if (a < kMinDomainArea) {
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

	// ---- 2. Orbit table via signed-permutation group (8 or 48), reduced by stabilizer.
	const auto group = symmetry_detail::buildGroup(mode);
	const int nG = static_cast<int>(group.size());
	auto reduceStab = [&](int i, symmetry_detail::GEl g) {
		const auto &mi = onMirror[static_cast<std::size_t>(i)];
		const auto &di = onDiag[static_cast<std::size_t>(i)];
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
				// Re-apply + sign on mirrored axes after composition.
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

	// Faces entirely in a mirror / diagonal plane — emit only the canonical coset copy.
	auto faceMirrorAxes = [&](const std::array<int, 3> &f) {
		std::array<bool, 3> plane{{false, false, false}};
		for (int a = 0; a < 3; ++a) {
			bool all = true;
			for (int k = 0; k < 3; ++k)
				all = all && onMirror[static_cast<std::size_t>(f[static_cast<std::size_t>(k)])]
									 [static_cast<std::size_t>(a)];
			plane[static_cast<std::size_t>(a)] = all;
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
	faces.reserve(octFaces.size() * static_cast<std::size_t>(nG));
	int planarSkipped = 0;
	for (int gi = 0; gi < nG; ++gi) {
		const auto &g = group[static_cast<std::size_t>(gi)];
		const int gid = symmetry_detail::encodeGel(g);
		for (const auto &f : octFaces) {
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
		}
	}
	if (planarSkipped > 0)
		std::cerr << "[sym] skipped " << planarSkipped << " planar-face orbit duplicates\n";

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
		// For a period-face domain vert, folding L→0 is the sign flip on that axis (still in G).
		auto periodFold = [&](int i, const symmetry_detail::GEl &g) {
			symmetry_detail::GEl h = g;
			const auto &pe = onPeriodic[static_cast<std::size_t>(i)];
			for (int a = 0; a < 3; ++a) {
				if (!pe[static_cast<std::size_t>(a)])
					continue;
				// Force the output coordinate that displays domain-axis a onto the + side.
				// Domain axis a appears in output slot j where perm[j]==a; set sign[j]=+1.
				for (int j = 0; j < 3; ++j)
					if (h.perm[static_cast<std::size_t>(j)] == a)
						h.sign[static_cast<std::size_t>(j)] = 1;
			}
			return reduceStab(i, h);
		};
		int orbitPairs = 0;
		for (int i = 0; i < nPatch_; ++i) {
			const auto &pe = onPeriodic[static_cast<std::size_t>(i)];
			if (!pe[0] && !pe[1] && !pe[2])
				continue;
			for (int gi = 0; gi < nG; ++gi) {
				const auto &g = group[static_cast<std::size_t>(gi)];
				const int src =
					vertexOf[static_cast<std::size_t>(i)][static_cast<std::size_t>(
						symmetry_detail::encodeGel(g))];
				const auto folded = periodFold(i, g);
				const int dst =
					vertexOf[static_cast<std::size_t>(i)][static_cast<std::size_t>(
						symmetry_detail::encodeGel(folded))];
				if (src >= 0 && dst >= 0 && src != dst) {
					unite(src, dst);
					++orbitPairs;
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
				const auto &pe = onPeriodic[static_cast<std::size_t>(oi)];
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
		weldedFaces.reserve(faces.size());
		std::set<std::array<int, 3>> faceSeen;
		int weldDup = 0;
		for (const auto &f : faces) {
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
		std::cerr << "[sym] orbit L/0 pairs=" << orbitPairs << " verts=" << finalPos.size()
				  << " faces=" << weldedFaces.size() << " dupFaces=" << weldDup
				  << " |G|=" << nG << " weldedArea=" << weldedArea << "\n";
		pos.swap(finalPos);
		posOctant.swap(finalOct);
		posSign.swap(finalSign);
		posPerm.swap(finalPerm);
		faces.swap(weldedFaces);
	}

	// ---- 4. Split non-manifold pinches (gyroid nodes under forced mirrors) into
	// one vertex per link fan so the complex is a manifold OpenMesh can store.
	int manifoldSplits = 0;
	{
		const int nv = static_cast<int>(pos.size());
		std::vector<std::vector<int>> incident(static_cast<std::size_t>(nv));
		for (int fi = 0; fi < static_cast<int>(faces.size()); ++fi)
			for (int k = 0; k < 3; ++k)
				incident[static_cast<std::size_t>(
							 faces[static_cast<std::size_t>(fi)][static_cast<std::size_t>(k)])]
					.push_back(fi);

		std::vector<int> faceCornerId(faces.size() * 3, -1);
		for (int v = 0; v < nv; ++v) {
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
			for (auto &kv : spokeCorners) {
				auto &slots = kv.second;
				for (std::size_t i = 1; i < slots.size(); ++i)
					linkEdges.push_back({slots[0], slots[i]});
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
			// Non-manifold: one new vertex per fan (reuse original for component 0).
			std::vector<int> rep(static_cast<std::size_t>(nComp), -1);
			rep[0] = v;
			for (int c = 1; c < nComp; ++c) {
				rep[static_cast<std::size_t>(c)] = static_cast<int>(pos.size());
				pos.push_back(pos[static_cast<std::size_t>(v)]);
				posOctant.push_back(posOctant[static_cast<std::size_t>(v)]);
				posSign.push_back(posSign[static_cast<std::size_t>(v)]);
				posPerm.push_back(posPerm[static_cast<std::size_t>(v)]);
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
