#pragma once

// 1/8 symmetry: the cell is invariant under the three mirror planes through its centre
// (x -> 2h - x, y -> 2h - y, z -> 2h - z).  The optimization state is the fundamental
// octant: every iteration the octant is cut out of the working mesh, the full cell is
// rebuilt by mirroring it eight times and welding on the planes, and the gradient is
// aggregated back onto the octant before the step is taken.
//
// The seam becomes an interior edge of the rebuilt mesh, so the remesher treats it like
// any other edge and the cut quality never accumulates.

#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

#include "PeriodicMesh.h"
#include "VertexGeometry.h"

namespace xtpms {

class SymmetryPatch {
public:
	bool enabled = false;

	/// Cut one octant out of `mesh`, rebuild the full cell from it, and replace `mesh`
	/// by the rebuilt (exactly symmetric) mesh. Fills the vertex maps.
	void rebuild(PeriodicTriMesh &mesh);

	/// Aggregate a per-vertex field onto the octant (summing over the eight images) and
	/// expand it back, so that the field is invariant under the mirror group and has the
	/// magnitude of a single copy.
	void project(std::vector<Eigen::Vector3d> &field) const;

	int octantVertices() const { return nPatch_; }

private:
	std::vector<Eigen::Vector3d> patchPos_;  // octant vertex positions (centred)
	std::vector<int> patchOf_;               // full vertex -> octant vertex
	std::vector<Eigen::Vector3d> sign_;      // full vertex -> mirror signs (componentwise +-1)
	int nPatch_ = 0;
};

namespace symmetry_detail {

inline std::array<std::int64_t, 3> key(const Eigen::Vector3d &p) {
	// float32 mesh: quantise at 1e-6, which is well above the float spacing (2e-7 at 2.0)
	// and well below the smallest edge length.
	return {static_cast<std::int64_t>(std::llround(p[0] * 1e6)),
			static_cast<std::int64_t>(std::llround(p[1] * 1e6)),
			static_cast<std::int64_t>(std::llround(p[2] * 1e6))};
}

struct KeyHash {
	std::size_t operator()(const std::array<std::int64_t, 3> &k) const noexcept {
		std::size_t h = 1469598103934665603ull;
		for (auto v : k) {
			h ^= static_cast<std::size_t>(v);
			h *= 1099511628211ull;
		}
		return h;
	}
};

} // namespace symmetry_detail

inline void SymmetryPatch::rebuild(PeriodicTriMesh &mesh) {
	using symmetry_detail::key;
	using symmetry_detail::KeyHash;

	// halfPeriod() is already the half-cell size (L/2), and the mesh lives in the corner
	// cell [0, 2h]^3, so the cell centre — the point where the three mirror planes meet —
	// is exactly halfPeriod().
	const Eigen::Vector3d half = toEig(mesh.halfPeriod());
	// Do not trust halfPeriod() for the centre (its convention differs between call
	// sites); take it from the mesh itself.
	Eigen::Vector3d lo = Eigen::Vector3d::Constant(1e30), hi = Eigen::Vector3d::Constant(-1e30);
	for (auto vh : mesh.vertices()) {
		const Eigen::Vector3d p = toEig(mesh.point(vh));
		for (int a = 0; a < 3; ++a) {
			lo[a] = std::min(lo[a], p[a]);
			hi[a] = std::max(hi[a], p[a]);
		}
	}
	const Eigen::Vector3d c = 0.5 * (lo + hi);
	const Eigen::Vector3d period = hi - lo;

	// ---- 1. cut the octant: keep the part with p >= c componentwise
	auto snap = [](Eigen::Vector3d q) {
		for (int a = 0; a < 3; ++a)
			if (std::abs(q[a]) < 1e-7)
				q[a] = 0.0;
		return q;
	};

	// The mesh is periodic: a face may join a vertex at x=0 to one at x=2 through a wrap
	// edge, so in Euclidean space that triangle already spans the whole cell.  Cutting such
	// a mesh with planes produces 1.0-long edges and double area.  Split the cell first —
	// the seams are re-merged at the end by mergePeriodBoundary().
	mesh.splitUnitCell(/*splitEdges=*/true);

	std::vector<Eigen::Vector3d> oct;         // centred coordinates
	std::unordered_map<std::array<std::int64_t, 3>, int, KeyHash> octIndex;
	auto octVertex = [&](const Eigen::Vector3d &p) {
		const auto k = key(p);
		auto it = octIndex.find(k);
		if (it != octIndex.end())
			return it->second;
		const int id = static_cast<int>(oct.size());
		oct.push_back(p);
		octIndex.emplace(k, id);
		return id;
	};

	std::vector<std::array<int, 3>> octFaces;
	for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
		std::vector<Eigen::Vector3d> poly;
		for (auto vh : mesh.fv_range(*fit))
			poly.push_back(snap(toEig(mesh.point(vh)) - c));
		// Sutherland-Hodgman against the three planes x,y,z >= 0
		for (int axis = 0; axis < 3 && !poly.empty(); ++axis) {
			std::vector<Eigen::Vector3d> out;
			for (std::size_t i = 0; i < poly.size(); ++i) {
				const Eigen::Vector3d &a = poly[i];
				const Eigen::Vector3d &b = poly[(i + 1) % poly.size()];
				const double da = a[axis], db = b[axis];
				if (da >= 0.0)
					out.push_back(a);
				if ((da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0)) {
					const double t = da / (da - db);
					Eigen::Vector3d q = a + t * (b - a);
					q[axis] = 0.0;   // exact on the plane
					out.push_back(q);
				}
			}
			poly.swap(out);
		}
		if (poly.size() < 3)
			continue;
		for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
			const int a = octVertex(poly[0]);
			const int b = octVertex(poly[i]);
			const int d = octVertex(poly[i + 1]);
			if (a != b && b != d && a != d)
				octFaces.push_back({a, b, d});
		}
	}
	nPatch_ = static_cast<int>(oct.size());
	patchPos_ = oct;

	if (const char *patchPath = std::getenv("XTPMS_SYM_PATCH")) {
		std::ofstream fh(patchPath);
		for (const auto &q : oct)
			fh << "v " << (q[0] + c[0]) << " " << (q[1] + c[1]) << " " << (q[2] + c[2]) << "\n";
		for (const auto &f : octFaces)
			fh << "f " << (f[0] + 1) << " " << (f[1] + 1) << " " << (f[2] + 1) << "\n";
		double a = 0.0;
		for (const auto &f : octFaces) {
			const Eigen::Vector3d &p0 = oct[static_cast<std::size_t>(f[0])];
			const Eigen::Vector3d &p1 = oct[static_cast<std::size_t>(f[1])];
			const Eigen::Vector3d &p2 = oct[static_cast<std::size_t>(f[2])];
			a += 0.5 * (p1 - p0).cross(p2 - p0).norm();
		}
		std::cerr << "[sym] octant patch: v=" << oct.size() << " f=" << octFaces.size()
				  << " area=" << a << "\n";
	}

	// ---- 2. rebuild the cell: eight mirrored copies, welded on the planes and across
	// the periodic seam.  The mesh is periodic, so a vertex at x = L *is* the vertex at
	// x = 0: keying by the raw coordinate would duplicate every seam vertex and leave a
	// face attached to a copy that nothing else shares.
	auto wrapKeyPoint = [&](const Eigen::Vector3d &p) {
		Eigen::Vector3d q = p;
		for (int a = 0; a < 3; ++a) {
			double r = std::fmod(q[a], period[a]);
			if (r < 0.0)
				r += period[a];
			if (r > period[a] - 5e-7 || r < 5e-7)
				r = 0.0;
			q[a] = r;
		}
		return q;
	};

	std::vector<Eigen::Vector3d> pos;
	std::unordered_map<std::array<std::int64_t, 3>, int, KeyHash> fullIndex;
	std::vector<int> copyOfVertex;                 // full vertex -> octant vertex
	std::vector<Eigen::Vector3d> signOfVertex;     // full vertex -> signs
	int copy = 0;
	for (int sx = 0; sx < 2; ++sx)
		for (int sy = 0; sy < 2; ++sy)
			for (int sz = 0; sz < 2; ++sz) {
				const Eigen::Vector3d s(sx ? 1.0 : -1.0, sy ? 1.0 : -1.0, sz ? 1.0 : -1.0);
				for (int i = 0; i < nPatch_; ++i) {
					const Eigen::Vector3d p = c + s.cwiseProduct(oct[i]);
					const auto k = key(p);
					if (fullIndex.count(k))
						continue;
					fullIndex.emplace(k, static_cast<int>(pos.size()));
					pos.push_back(p);
					copyOfVertex.push_back(i);
					signOfVertex.push_back(s);
				}
				++copy;
			}
	if (copy != 8)
		return;

	std::vector<std::array<int, 3>> faces;
	faces.reserve(octFaces.size() * 8);
	for (int sx = 0; sx < 2; ++sx)
		for (int sy = 0; sy < 2; ++sy)
			for (int sz = 0; sz < 2; ++sz) {
				const Eigen::Vector3d s(sx ? 1.0 : -1.0, sy ? 1.0 : -1.0, sz ? 1.0 : -1.0);
				for (const auto &f : octFaces) {
					int idx[3];
					bool ok = true;
					for (int k = 0; k < 3; ++k) {
						const Eigen::Vector3d p = c + s.cwiseProduct(oct[f[static_cast<std::size_t>(k)]]);
						auto it = fullIndex.find(key(p));
						if (it == fullIndex.end()) { ok = false; break; }
						idx[k] = it->second;
					}
					if (!ok)
						continue;
					if (idx[0] == idx[1] || idx[1] == idx[2] || idx[0] == idx[2])
						continue;
					// The copy's sign vector is (2sx-1, 2sy-1, 2sz-1), so its determinant is
					// (-1)^(3-(sx+sy+sz)): the winding must be flipped when that is negative.
					if ((sx + sy + sz) % 2 == 0)
						std::swap(idx[1], idx[2]);
					faces.push_back({idx[0], idx[1], idx[2]});
				}
			}

	// ---- 3. swap the mesh for the rebuilt one
	mesh.clear();
	std::vector<PeriodicTriMesh::VertexHandle> vhs;
	vhs.reserve(pos.size());
	for (const auto &p : pos)
		vhs.push_back(mesh.add_vertex(DefaultTriMesh::Point(static_cast<float>(p[0]),
														 static_cast<float>(p[1]),
														 static_cast<float>(p[2]))));
	for (const auto &f : faces) {
		auto fh = mesh.add_face(vhs[static_cast<std::size_t>(f[0])],
								vhs[static_cast<std::size_t>(f[1])],
								vhs[static_cast<std::size_t>(f[2])]);
		(void)fh;   // duplicate faces are dropped by OpenMesh
	}

	// Close the periodic seams with the routine the remesh already uses.  (Do NOT weld the
	// copies across the period while building them: that collapses the two halves of the
	// cell onto each other and drops the faces at the seam.)
	mesh.mergePeriodBoundary();

	// Debug: dump the rebuilt cell as a *split* unit cell.  saveUnitCell(split=false)
	// stretches the faces that cross the periodic boundary, which is fine for viewing a
	// single cell but inflates the area by more than 2x, so never measure it.
	{
		// In-memory health check: an OBJ written by saveUnitCell() unwraps the seam faces,
		// so it cannot be used to judge the geometry (5-9% of faces look stretched across
		// the whole cell).  Measure the mesh where it actually lives.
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
		std::cerr << "[sym] rebuilt cell: v=" << mesh.n_vertices() << " f=" << mesh.n_faces()
				  << " patch=" << nPatch_ << " area=" << area << " maxEdge=" << maxDiam
				  << " boundaryEdges=" << bnd << "\n";
	}

	if (const char *dumpPath = std::getenv("XTPMS_SYM_DUMP"))
		mesh.saveUnitCell(dumpPath, /*split=*/true);

	// mergePeriodBoundary() deletes vertices, so the maps cannot be indexed by the
	// pre-merge ids: recompute them from the positions.  Every vertex of the cell is the
	// mirror image of exactly one octant vertex, so take the octant-side signs of each
	// position and look the result up in the octant.
	std::unordered_map<std::array<std::int64_t, 3>, int, KeyHash> octLookup;
	octLookup.reserve(oct.size() * 2);
	for (int i = 0; i < nPatch_; ++i)
		octLookup.emplace(key(oct[static_cast<std::size_t>(i)]), i);

	patchOf_.assign(mesh.n_vertices(), -1);
	sign_.assign(mesh.n_vertices(), Eigen::Vector3d(1.0, 1.0, 1.0));
	for (auto vh : mesh.vertices()) {
		const Eigen::Vector3d p = toEig(mesh.point(vh));
		Eigen::Vector3d sv(1.0, 1.0, 1.0), q = p;
		for (int a = 0; a < 3; ++a) {
			if (p[a] < c[a] - 1e-7) {
				sv[a] = -1.0;
				q[a] = 2.0 * c[a] - p[a];
			}
		}
		auto it = octLookup.find(key(q));
		if (it == octLookup.end()) {
			// The vertex sits on a periodic seam: fold it into the corner cell first.
			Eigen::Vector3d r = q;
			for (int a = 0; a < 3; ++a) {
				double t = std::fmod(r[a], period[a]);
				if (t < 0.0)
					t += period[a];
				if (t > period[a] - 5e-7)
					t = 0.0;
				r[a] = t;
			}
			it = octLookup.find(key(r));
		}
		if (it == octLookup.end())
			continue;
		patchOf_[static_cast<std::size_t>(vh.idx())] = it->second;
		sign_[static_cast<std::size_t>(vh.idx())] = sv;
	}
}

inline void SymmetryPatch::project(std::vector<Eigen::Vector3d> &field) const {
	if (nPatch_ <= 0 || field.size() != patchOf_.size())
		return;
	std::vector<Eigen::Vector3d> acc(static_cast<std::size_t>(nPatch_), Eigen::Vector3d::Zero());
	std::vector<int> hits(static_cast<std::size_t>(nPatch_), 0);
	for (std::size_t v = 0; v < field.size(); ++v) {
		const int p = patchOf_[v];
		if (p < 0 || p >= nPatch_)
			continue;
		const Eigen::Vector3d &s = sign_[v];
		acc[static_cast<std::size_t>(p)] += Eigen::Vector3d(s[0] * field[v][0],
														   s[1] * field[v][1],
														   s[2] * field[v][2]);
		++hits[static_cast<std::size_t>(p)];
	}
	for (int p = 0; p < nPatch_; ++p) {
		const auto k = static_cast<std::size_t>(p);
		if (hits[k] > 0)
			acc[k] /= static_cast<double>(hits[k]);
		// A vertex that lies on a mirror plane is fixed by that reflection, so its
		// displacement must have no component normal to the plane; otherwise the seam
		// tears apart as soon as the step is applied.
		for (int a = 0; a < 3; ++a)
			if (std::abs(patchPos_[k][a]) < 1e-6)
				acc[k][a] = 0.0;
	}
	for (std::size_t v = 0; v < field.size(); ++v) {
		const int p = patchOf_[v];
		if (p < 0 || p >= nPatch_)
			continue;
		const Eigen::Vector3d &s = sign_[v];
		const Eigen::Vector3d &a = acc[static_cast<std::size_t>(p)];
		field[v] = Eigen::Vector3d(s[0] * a[0], s[1] * a[1], s[2] * a[2]);
	}
}

} // namespace xtpms
