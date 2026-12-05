#pragma once

#include "PeriodicMesh.h"
#include "SymmetryPatch.h"

#include <cmath>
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

struct RemeshOptions {
	int outerIter{1};
	int innerIter{5};
	double targetLength{-1.0};	// <0 means auto-estimate
	double splitRatio{1.5};		// split edge when length > targetLen * splitRatio
	double collapseRatio{0.5};	// collapse edge when length < targetLen * collapseRatio
	double minLength{-1.0};		// <0 means auto-set to targetLength/4
	double adaptiveEps{0.6};	// curvature-adaptive parameter (>0 to enable)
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
	/// Absolute world tolerance used only to *tag* verts that already lie on a plane.
	double symPlaneTagEps{1e-5};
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
						   SymRebuildStats* stats = nullptr) {
	if (!maps.enabled)
		return;
	maps.rebuild(mesh, stats);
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

/// Bitmask: 0x01/02/04 lock x/y/z to cell centre; 0x08/10/20 lock x/y/z to {0,L};
/// 0x40 lock x=y; 0x80 lock y=z.
using SymPlaneLock = unsigned char;

/// Count edges whose periodic short image (a→a+wrap(b−a)) strictly straddles a centre
/// mirror (and Oh diagonals if cubic). Endpoint-on-plane does not count. Raw Euclidean
/// endpoints without wrap falsely count 0↔L seams — always use this wrap-aware count.
int countOrthoMirrorCrossEdges(const PeriodicTriMesh& mesh, int orthoSymMode = 0,
							   double planeEps = 1e-5);

// Generate recommended remesh parameters based on the period size
inline RemeshOptions defaultRemeshOptions(const PeriodicTriMesh& mesh) {
	const double meanPeriod = std::cbrt(mesh.latticeVolume());
	RemeshOptions opts;
	opts.targetLength = meanPeriod * 0.1;
	opts.minLength = opts.targetLength * 0.1;
	opts.adaptiveEps = 1.0;
	opts.outerIter = 1;
	opts.innerIter = 5;
	return opts;
}

// Periodic Delaunay remesh: adjustEdgeLengths + fixDelaunay + smoothByCircumcenter.
// Returns false if an excessively long Euclidean edge is detected after periodShift
// (before/after meshes dumped when failureDumpDir / debugOutputDir / cwd is writable).
bool delaunayRemesh(PeriodicTriMesh& mesh, const RemeshOptions& opts = RemeshOptions{});

// Intrinsic Delaunay: iteratively flip non-Delaunay interior edges (vertices fixed).
// Returns the number of flips performed. Used before curvature / singularity measure.
int makeIntrinsicDelaunay(PeriodicTriMesh& mesh);

} // namespace xtpms
