#pragma once

// Periodic mesh: cross-period edge detection, period-aware neighborhood access; periodizeFrom uses
// AABB narrow-band SDF + periodic symmetry + Marching Cubes.
#include "MeshTypes.h"

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace xtpms {

// Vertex/edge periodic boundary flag bits: bit0=x_min, bit1=x_max, bit2=y_min, bit3=y_max,
// bit4=z_min, bit5=z_max
struct BoundaryFlag {
	static constexpr int kMinBit[3] = {0, 2, 4};
	static constexpr int kMaxBit[3] = {1, 3, 5};
	static constexpr int kPeriodMask = 0x3F;
	static constexpr int kMinMask = 0x15; // 010101
	static constexpr int kMaxMask = 0x2A; // 101010

	int flag = 0;

	void classify(double px,
				  double py,
				  double pz,
				  double xmin,
				  double xmax,
				  double ymin,
				  double ymax,
				  double zmin,
				  double zmax,
				  double tol) {
		flag = 0;
		const double p[3] = {px, py, pz};
		const double lo[3] = {xmin, ymin, zmin};
		const double hi[3] = {xmax, ymax, zmax};
		for (int i = 0; i < 3; ++i) {
			if (p[i] - lo[i] < tol)
				flag |= (1 << kMinBit[i]);
			if (hi[i] - p[i] < tol)
				flag |= (1 << kMaxBit[i]);
		}
	}

	bool isMinBoundary(int axis) const { return (flag >> kMinBit[axis]) & 1; }
	bool isMaxBoundary(int axis) const { return (flag >> kMaxBit[axis]) & 1; }
	bool isMinBoundary() const { return flag & kMinMask; }
	bool isMaxBoundary() const { return flag & kMaxMask; }
	bool isBoundary() const { return flag & kPeriodMask; }
	int getMask() const { return flag & kPeriodMask; }
};

// Periodic boundary merging options
struct MergeBoundaryOptions {
	double shortEdgeTol{2e-5};	// Short edge collapse threshold
	double projectionTol{0.01}; // Projection distance warning threshold (squared distance)
	double vertexWeldTol{1e-6}; // Vertex welding tolerance
};

// periodizeFrom: translate mesh, periodic replication + AABB narrow-band voxels + signed distance +
// periodic symmetry + Marching Cubes to generate periodic mesh.
struct PeriodizeOptions {
	double bboxPaddingWorld{0.0};
	double bboxPaddingFraction{0.0};
	// When >0: attempt to collapse boundary edges shorter than this length (requires OpenMesh
	// is_collapse_ok). 0 means no collapse.
	double collapseShortBoundaryEdgesBelow{0.0};

	/// AABB padding of the fundamental domain \([0,2\cdot\text{halfPeriod}]\)^3 (written to
	/// resolvedBBox*). Number of voxel cells per axis \(N\) (grid points \(N+1\)), domain is
	/// \([0,L_x]\times[0,L_y]\times[0,L_z]\).
	int mcCellsPerAxis{32};
	/// Number of dilation layers in the 26-neighborhood for surface-intersecting voxels (fills
	/// narrow band, asymmetric corners).
	int mcVoxelDilateLayers{2};
	double mcIsoValue{0.0};
	bool mcWeldVertices{true};

	std::array<double, 3> resolvedBBoxMin{};
	std::array<double, 3> resolvedBBoxMax{};
};

// Topological surgery options
struct SurgeryOptions {
	// Aligned with the mainstream minsurf settings (surgery-tol=25 surgery-type=2, used by 8/14
	// scripts)
	double singularityTol{25.0};  // Singularity absolute threshold
	double singularityRatio{0.0}; // Adaptive ratio (0 = disabled, use absolute threshold only)
								  // max(tol, ratio * avgH)
	double maxCutAreaFraction{
		0.3}; // Maximum fraction of cut area; surgery is aborted if exceeded (safety valve)
	int surgeryType{2};			 // 1: |H|; 2: max(|kappa_1|,|kappa_2|) (minsurf mainstream)
	double islandCullRatio{0.1}; // Islands with face count < largest component * ratio are removed
	std::string preFillDumpPath{}; // After excision, before CGAL fill
	std::string
		postFillPreFairDumpPath{}; // After hole fill (faces added), before bilaplacian fairing
};

class PeriodicTriMesh : public DefaultTriMesh {
public:
	using Base = DefaultTriMesh;
	using VertexHandle = typename Base::VertexHandle;
	using EdgeHandle = typename Base::EdgeHandle;
	using HalfedgeHandle = typename Base::HalfedgeHandle;
	using Vec3d = typename Base::Point;

public:
	PeriodicTriMesh();

	/// Orthogonal convenience: sets lattice \(A=\mathrm{diag}(2h_x,2h_y,2h_z)\).
	void setHalfPeriod(const Vec3d& halfPeriod);
	/// Axis-aligned half-cell sizes \((L_x,L_y,L_z)/2\). Used as AABB extents for wrap / merge /
	/// split / periodize on an orthogonal lattice (and as \((1/2,1/2,1/2)\) after a skew cell is
	/// mapped to the unit cube). Not wrap extents for a general lattice; use lattice() / wrapVector().
	Vec3d halfPeriod() const;

	/// Columns of \(A\) are the three period vectors \(a,b,c\) of the parallelepiped cell.
	/// Left-handed input (\(\det A<0\)) is corrected by negating \(c\).
	void setLattice(const Eigen::Matrix3d& A);
	/// If \(\det A<0\), negate column \(c\) so \(\{a,b,c\}\) is right-handed. Returns true if flipped.
	static bool makeLatticeRightHanded(Eigen::Matrix3d& A);
	const Eigen::Matrix3d& lattice() const;
	const Eigen::Matrix3d& latticeInv() const;
	bool isOrthogonalLattice() const;
	double latticeVolume() const;
	double minLatticeLength() const;

	void transformVertices(const Eigen::Matrix3d& M);

	/// Minimum-image wrap of a difference vector into the centered cell \(A[-1/2,1/2)^3\).
	Vec3d wrapVector(const Vec3d& v) const;
	/// Fold a point into the closed corner cell, keeping both \(\xi=0\) and \(\xi=1\).
	Vec3d wrapPoint(const Vec3d& p) const;

	Vec3d shift2origin(const Vec3d& p) const;

	void shift2originInPlace();

	bool isPeriodicEdge(VertexHandle center, VertexHandle neighbor) const;

	bool isPeriodicEdge(EdgeHandle eh) const;

	std::tuple<std::vector<HalfedgeHandle>, std::vector<Vec3d>> e1ring(VertexHandle center) const;

	// Periodize: copy -> (optional) collapse short boundary edges -> translate AABB min to origin
	// -> 3x3x3 periodic replication -> AABB tree -> narrow-band voxels -> grid-point SDF (sign from
	// closest face normal) -> periodic grid-point group weighted average -> Marching Cubes writes
	// back to this mesh. If &naiveMesh == this, the mesh is copied first before processing.
	void periodizeFrom(const DefaultTriMesh& naiveMesh, PeriodizeOptions& options);

	// Collapse boundary edges with length < max(shortTol, 1e-12) (if is_collapse_ok).
	void mergePeriodEdges(double shortEdgeTol);

	// Periodic boundary merging: edge matching + split alignment + vertex welding, turning a
	// topologically non-periodic mesh into a truly periodic mesh.
	// One excision pass with exactly the given threshold (no retry, no guard).
	bool surgeryImpl(const SurgeryOptions& opts);

	void mergePeriodBoundary(const MergeBoundaryOptions& options = MergeBoundaryOptions{});

	// Wrap vertices into the fundamental domain \(A[0,1)^3\) (orthogonal: \([0, 2\cdot\mathrm{hp})\)).
	void periodShift();

	// Detect and remove island connected components that do not span the full period.
	// Starting from the seed vertex of each connected component, BFS along 3 axes accumulating
	// coordinate differences after periodic wrapping. If the accumulated distance along an axis >=
	// one full period, the component spans that axis. A component is kept as long as it spans at
	// least one axis; otherwise it is removed. Returns the number of deleted faces.
	int removeNonPeriodicIslands();

	// Keep only the largest connected component by face count; return the number of removed
	// components. Used to clean up residual islands after surgery, preventing multi-dimensional
	// null space in the FEM Laplacian.
	int keepLargestComponent();

	/// Number of face-adjacency connected components (boundary edges break adjacency).
	/// After mergePeriodBoundary a closed cell should report 1.
	int countFaceComponents();

	/// Delete duplicate faces that reuse the same three vertex handles (any winding).
	/// Remesh collapses can leave opposite-winding digons on mirror planes; those make
	/// edges non-manifold (4 faces) and later rebuilds split them into islands.
	/// Returns the number of deleted faces.
	int removeDuplicateFaces();

	/// Delete faces whose periodic area is < minArea, then isolated vertices.
	/// Returns the number of deleted faces.
	int removeDegenerateFaces(double minArea);

	/// Delete whole face-components whose total area is < minArea (tiny islands / digons).
	/// Does not keepLargest — only removes small scraps. Returns deleted face count.
	int removeTinyAreaComponents(double minArea);

	// Truncate cross-period edges at periodic boundaries; the mesh is no longer periodically closed
	// after truncation. splitEdges=true: Phase 1 splits edges at boundaries + Phase 2
	// dupPeriodFaces splitEdges=false: Phase 2 dupPeriodFaces only (avoids bumps introduced by
	// splitting)
	void splitUnitCell(bool splitEdges = true);

	// Save unit cell. When split=true, the mesh is copied and splitUnitCell is applied before
	// saving (default). When split=false, the original unwrap logic is used to save (does not
	// modify the original mesh). splitEdges controls whether splitUnitCell executes Phase 1 edge
	// splitting.
	bool saveUnitCell(const std::string& filename, bool split = true, bool splitEdges = true) const;

	// Split unit cell for export; singularity is computed on the fused mesh before split,
	// then propagated to split vertices (edge splits interpolate; dupPeriodFaces copy source).
	// Writes OBJ and a txt with one singularity value per vertex line (OBJ vertex order).
	bool saveSplitUnitCellWithSingularity(const std::string& objPath,
										  const std::string& singularityPath,
										  int surgeryType = 2,
										  bool splitEdges = true) const;

	// Topological surgery: detect neck singularities (high curvature), remove surrounding faces,
	// fill holes, and remove islands. Returns true if surgery was performed.
	// Surgery with a guard: if the excision leaves a piece that no longer percolates
	// through the cell (a compact blob, i.e. the network was cut apart), the mesh is
	// restored and the singularity threshold is raised before retrying.
	bool surgery(const SurgeryOptions& opts = SurgeryOptions{});

	// After periodShift, edge length is the minimum-image (periodically wrapped) length.
	// Edges longer than maxFracOfMinPeriod * min(|a|,|b|,|c|) indicate a bad mesh operation.
	struct ExcessiveEuclideanEdge {
		int edgeIdx{-1};
		int v0{-1};
		int v1{-1};
		double length{0.0};
		double threshold{0.0};
	};
	bool findExcessiveEuclideanEdge(double maxFracOfMinPeriod = 0.3,
									ExcessiveEuclideanEdge* out = nullptr) const;

	// periodShift, then check periodic (wrapped) edge lengths. On failure dump before/after OBJs
	// and return false.
	static bool validateEuclideanEdgesOrDump(PeriodicTriMesh& after,
											 const PeriodicTriMesh& before,
											 const std::string& opTag,
											 const std::string& dumpDir,
											 double maxFracOfMinPeriod = 0.3);

private:
	Eigen::Matrix3d lattice_{Eigen::Matrix3d::Identity()};
	Eigen::Matrix3d latticeInv_{Eigen::Matrix3d::Identity()};
	bool latticeOrthogonal_{true};
	Vec3d halfPeriod_{};
};

/// Process-wide scrub counters. Cleanup passes should rarely fire once the remesh
/// common-neighbour guard is in place; non-zero fire counts during a sweep mean
/// another digon/island source remains.
struct MeshScrubCounters {
	std::uint64_t duplicateFacesDeleted{0};
	std::uint64_t degenerateFacesDeleted{0};
	std::uint64_t tinyComponentFacesDeleted{0};
	std::uint64_t duplicateFires{0}; // calls with deleted > 0
	std::uint64_t degenerateFires{0};
	std::uint64_t tinyComponentFires{0};
};
/// Weld coincident vertices by position (periodic-aware grid hash), drop the
/// triangles that collapse or duplicate, unify orientation and rebuild the mesh.
/// Used after the symmetry orbit rebuild, where copies of flap faces come back
/// with fresh vertex indices and leave a hole plus a chi shift.
void weldMeshByPosition(PeriodicTriMesh& mesh, double weldTol,
                        double Lx, double Ly, double Lz, const double domMin[3]);

MeshScrubCounters& meshScrubCounters();
void resetMeshScrubCounters();
MeshScrubCounters meshScrubCountersSnapshot();

} // namespace xtpms
