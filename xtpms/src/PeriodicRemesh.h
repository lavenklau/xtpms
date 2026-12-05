#pragma once

#include "PeriodicMesh.h"

#include <cmath>

namespace xtpms {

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
};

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
