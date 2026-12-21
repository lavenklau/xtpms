#pragma once

#include "PeriodicMesh.h"
#include "SymmetryPatch.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace xtpms {

/// Remesh-owned symmetry (no separate OrthoSymmetry module). Extensible later.
enum class RemeshSymmetry {
	None = 0,  ///< no plane lock / orbit rebuild
	Ortho = 1, ///< 1/8 — three axis mirrors through the cell centre
	Cubic = 2, ///< Oh/48 — also diagonal mirrors
};

inline OrthoSymmetryMode orthoModeFor(RemeshSymmetry s) {
	return (s == RemeshSymmetry::Cubic) ? OrthoSymmetryMode::Cubic48
										: OrthoSymmetryMode::Eighth;
}

inline RemeshSymmetry remeshSymmetryFor(OrthoSymmetryMode m) {
	return (m == OrthoSymmetryMode::Cubic48) ? RemeshSymmetry::Cubic : RemeshSymmetry::Ortho;
}

/// Bitmask of exact symmetry constraints on a vertex (world axes).
/// 0x001/002/004: lock x/y/z to cell centre; 0x008/010/020: lock x/y/z to {0,L};
/// 0x040/080/400: x=y / y=z / x=z through centre; 0x100/200/800: opposite-sign orbits.
using SymPlaneLock = std::uint16_t;

constexpr SymPlaneLock kSymLockCx = 0x001, kSymLockCy = 0x002, kSymLockCz = 0x004;
constexpr SymPlaneLock kSymLockPx = 0x008, kSymLockPy = 0x010, kSymLockPz = 0x020;
constexpr SymPlaneLock kSymLockXY = 0x040, kSymLockYZ = 0x080;
constexpr SymPlaneLock kSymLockXYopp = 0x100, kSymLockYZopp = 0x200;
constexpr SymPlaneLock kSymLockXZ = 0x400, kSymLockXZopp = 0x800;

enum class SymVertClass { Interior = 0, Plane = 1, Curve = 2, Corner = 3 };

inline int symPlaneConstraintCount(SymPlaneLock L) {
	int n = 0;
	for (int a = 0; a < 3; ++a) {
		const SymPlaneLock axis = static_cast<SymPlaneLock>((kSymLockCx | kSymLockPx) << a);
		if (L & axis)
			++n;
	}
	if (L & (kSymLockXY | kSymLockXYopp))
		++n;
	if (L & (kSymLockYZ | kSymLockYZopp))
		++n;
	if (L & (kSymLockXZ | kSymLockXZopp))
		++n;
	return n;
}

inline SymVertClass classifySymVert(SymPlaneLock L) {
	const int n = symPlaneConstraintCount(L);
	if (n <= 0)
		return SymVertClass::Interior;
	if (n == 1)
		return SymVertClass::Plane;
	if (n == 2)
		return SymVertClass::Curve;
	return SymVertClass::Corner;
}

struct RemeshOptions {
	int outerIter{1};
	int innerIter{5};
	double targetLength{-1.0};	// <0 means auto-estimate
	double splitRatio{1.5};		// split edge when length > targetLen * splitRatio
	double collapseRatio{0.5};	// collapse edge when length < targetLen * collapseRatio
	double minLength{-1.0};		// <0 means auto-set to targetLength/4
	double adaptiveEps{1.0};	// curvature-adaptive parameter (>0 to enable)
								// must match defaultRemeshOptions (was 0.6; leaked into ADC)
								// eps = (1/adaptiveEps) / min(halfPeriod)
								// L_target = flatLen * eps / (sqrt(|K_total|) + eps)
								// K_total = 4H² - 2K  (same dimension as 1/length²)
	std::string debugOutputDir; // if non-empty, output the mesh at each sub-step
	// On excessively long Euclidean edges after periodShift, dump before/after and abort.
	// Empty → current directory.
	std::string failureDumpDir;
	double maxEuclideanEdgeFracOfMinPeriod{0.3};
	// Multiplier on the auto-estimated target length (1 = default). Used to run
	// the same problem at a uniformly coarser/finer resolution for h-convergence.
	double targetLengthScale{1.0};
	/// Primary symmetry switch for remesh + orbit rebuild + step projection.
	RemeshSymmetry symmetry{RemeshSymmetry::None};
	/// After a symmetry rebuild the cell is exactly on mirrors/period faces. Keep those
	/// vertices on their planes through remesh (slide in-plane; project after smooth/split).
	/// When symmetry != None, delaunayRemesh enables this automatically.
	bool lockOrthoSymPlanes{false};
	/// 0 = Eighth (axis mirrors + period), 1 = Cubic48 (also x=y, y=z diagonals).
	/// Derived from symmetry when symmetry != None; kept for callers that set it directly.
	int orthoSymMode{0};
	/// Absolute world tolerance used to tag verts that already lie on a plane / diagonal
	/// from current coordinates (see retagSymPlaneLocksFromCoords).
	double symPlaneTagEps{1e-5};
	/// Per-vertex plane locks for remesh / rebuild. Must match current coordinates: ADC
	/// clears and retags via retagSymPlaneLocksFromCoords before each rebuild (and does
	/// not carry exportRemeshLocks across iterations — a stale Cz on a moved free vert
	/// would set onMirror and clamp z to c).
	std::vector<SymPlaneLock> inheritedSymLocks;
};

/// Maps from the last symmetrizeMesh / SymmetryPatch::rebuild (project + plane constrain).
using SymmetryMaps = SymmetryPatch;

inline void applyRemeshSymmetryFlags(RemeshOptions& opts) {
	if (opts.symmetry == RemeshSymmetry::None)
		return;
	opts.lockOrthoSymPlanes = true;
	opts.orthoSymMode = (opts.symmetry == RemeshSymmetry::Cubic) ? 1 : 0;
}

inline void configureSymmetryMaps(SymmetryMaps& maps, RemeshSymmetry sym) {
	maps.enabled = (sym != RemeshSymmetry::None);
	maps.mode = orthoModeFor(sym);
}

inline void symmetrizeMesh(PeriodicTriMesh& mesh, SymmetryMaps& maps,
						   SymRebuildStats* stats = nullptr,
						   const std::vector<std::uint16_t>* inheritedLocks = nullptr) {
	if (!maps.enabled)
		return;
	maps.rebuild(mesh, stats, inheritedLocks);
}

inline void projectSymmetricField(std::vector<Eigen::Vector3d>& field, const SymmetryMaps& maps) {
	if (!maps.enabled)
		return;
	maps.project(field);
}

inline void constrainSymmetricPlanes(PeriodicTriMesh& mesh, const SymmetryMaps& maps) {
	if (!maps.enabled)
		return;
	maps.constrainToPlanes(mesh);
}

/// Count edges whose periodic short image (a→a+wrap(b−a)) strictly straddles a centre
/// mirror (and Oh diagonals if cubic). Endpoint-on-plane does not count. Raw Euclidean
/// endpoints without wrap falsely count 0↔L seams — always use this wrap-aware count.
int countOrthoMirrorCrossEdges(const PeriodicTriMesh& mesh, int orthoSymMode = 0,
							   double planeEps = 1e-5);

/// Max residual of eps-tagged verts to their exact mirror/period/diagonal planes.
/// Used as a pre-rebuild drift check when rebuild labels are not yet available.
double maxEpsTaggedSymDrift(const PeriodicTriMesh& mesh, int orthoSymMode = 0,
							double planeEps = 1e-5);

/// Clear prior lock bits and retag every vertex from its current world coordinates
/// (centre mirrors, period faces, and Oh diagonals when orthoSymMode != 0). Uses
/// |coord - plane| <= planeEps only — no orbit export, no epsilon weld.
std::vector<SymPlaneLock> retagSymPlaneLocksFromCoords(const PeriodicTriMesh& mesh,
													  int orthoSymMode = 0,
													  double planeEps = 1e-5);

// Generate recommended remesh parameters based on the period size.
// `scale` is the sole resolution knob (--remesh-scale / targetLengthScale): it multiplies
// the flat target; min stays 10% of flat. scale=1 matches pre-002323d defaults.
inline RemeshOptions defaultRemeshOptions(const PeriodicTriMesh& mesh, double scale = 1.0) {
	const double meanPeriod = std::cbrt(mesh.latticeVolume());
	const double s = (scale > 0.0) ? scale : 1.0;
	RemeshOptions opts;
	opts.targetLength = meanPeriod * 0.1 * s;
	opts.minLength = opts.targetLength * 0.1;
	opts.adaptiveEps = 1.0;
	opts.targetLengthScale = s;
	opts.outerIter = 1;
	opts.innerIter = 5;
	return opts;
}

/// Eighth only (`peAsMirror`): vert must not cross or land on a forbidden
/// orthorhombic symmetry plane. Crossing uses unfolded `p0 + wrap(p1-p0)`
/// (sign only, no eps). On hit, keeps `p1[b] = p0[b]` and does **not** OR a
/// new lock (twins would otherwise collapse onto the same cut). Cubic/Oh: no-op.
///
/// - Locked (`L != 0`): forbids other-axis planes relative to each pe/mi bit on A
///   (pe@A × pe@B {0,L} | pe@A × mi@B {c} | mi@A × mi@B {c} | mi@A × pe@B {0,L}).
/// - Free (`L == 0`): forbids **all** pe {0,L} and mi {c} on every axis — surface
///   may only meet a symmetry plane at a locked section vertex (no free straddle).
bool refuseLockedAcrossOtherPlane(const Eigen::Vector3d& p0, Eigen::Vector3d& p1,
								  SymPlaneLock L, const Eigen::Vector3d& period,
								  bool peAsMirror);

/// Backward-compatible name for the pe×pe subset; same as refuseLockedAcrossOtherPlane.
inline bool refusePeLockedAcrossOtherPe(const Eigen::Vector3d& p0, Eigen::Vector3d& p1,
										SymPlaneLock L, const Eigen::Vector3d& period,
										bool peAsMirror) {
	return refuseLockedAcrossOtherPlane(p0, p1, L, period, peAsMirror);
}

/// Faces whose three verts share a pe or centre-mirror lock (in-plane patch).
int countInPlaneLockedFaces(const PeriodicTriMesh& mesh,
							const std::vector<SymPlaneLock>& locks);

// Periodic Delaunay remesh: adjustEdgeLengths + fixDelaunay + smoothByCircumcenter.
// Returns false if an excessively long Euclidean edge is detected after periodShift
// (before/after meshes dumped when failureDumpDir / debugOutputDir / cwd is writable).
/// Remesh. When `outLocks` is non-null and plane lock is on, writes the final
/// per-vertex SymPlaneLock vector (size == n_vertices, compact indices) so the
/// caller can feed the next remesh / rebuild without falling back to eps tags.
bool delaunayRemesh(PeriodicTriMesh& mesh, const RemeshOptions& opts = RemeshOptions{},
					std::vector<SymPlaneLock>* outLocks = nullptr);

// Intrinsic Delaunay: iteratively flip non-Delaunay interior edges (vertices fixed).
// Returns the number of flips performed. Used before curvature / singularity measure.
int makeIntrinsicDelaunay(PeriodicTriMesh& mesh);

} // namespace xtpms
