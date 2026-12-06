#pragma once

// Asymptotic conductivity (ADC): FEM solve, sensitivity, shape optimization.
// Depends on VertexGeometry for 1-ring curvature and Laplacian assembly,
// and PeriodicRemesh for remeshing during optimization.

#include "VertexGeometry.h"
#include "PeriodicRemesh.h"
#include "SymmetryPatch.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace xtpms {

// ── ADC differential geometry helpers ──────────────────────

// Face local coordinate frame [e1, e2, n] (column vectors), where n = (v1-v0)x(v2-v0)/2
Eigen::Matrix3d faceFrame(const Eigen::Matrix3d& tri);

// Second fundamental form (edge form): be_ij = -(n_j - n_i) . (v_j - v_i)
Eigen::Vector3d secondFundamentalFormEdge(const Eigen::Matrix3d& tri,
										  const Compile1ring& v0,
										  const Compile1ring& v1,
										  const Compile1ring& v2);

// Edge stretch to strain matrix Bn: {eps11, eps22, 2*eps12} = Bn * {be12, be23, be31}
Eigen::Matrix3d strainMatrixEdgeStretch(const Eigen::Matrix3d& tri,
										const Eigen::Vector3d& e1,
										const Eigen::Vector3d& e2);

// Area shape derivative (derivative w.r.t. normal displacement), returns contribution from each of
// 3 vertices
Eigen::Vector3d
areaShapeDerivative(const Eigen::Matrix3d& tri, const Eigen::Matrix3d& fr, const Compile1ring v[3]);

// Voigt notation conversions
Eigen::Vector<double, 6> toVoigt(const Eigen::Matrix3d& M);
Eigen::Matrix3d fromVoigt6(const Eigen::Vector<double, 6>& v);
Eigen::Vector3d toVoigt2(const Eigen::Matrix2d& M);
Eigen::Matrix2d fromVoigt3(const Eigen::Vector3d& v);

// 2x3 scalar gradient matrix (in local coordinate frame)
Eigen::Matrix<double, 2, 3> scalarGradientMatrix(const Eigen::Matrix3d& tri,
												 const Eigen::Matrix3d& fr);

// Assemble RHS
Eigen::MatrixX3d assembleRHS(const PeriodicTriMesh& mesh,
							 const std::vector<double>& cotWeights,
							 const std::vector<Eigen::Vector3d>& edgeVectors);

// Solve ADC tensor
Eigen::Matrix3d solveAsymptoticConductivity(PeriodicTriMesh& mesh,
											const VertexGeometry& geom,
											Eigen::MatrixX3d& outU); // output solution vectors

// Evaluate ADC tensor
Eigen::Matrix3d evaluateConductivityTensor(const PeriodicTriMesh& mesh,
										   const Eigen::MatrixX3d& blist,
										   const Eigen::MatrixX3d& ulist,
										   double totalArea);

// Shape sensitivity: returns (n_vertices x 6) Voigt sensitivity and area sensitivity
struct SensitivityResult {
	Eigen::MatrixXd vSens; // n_vertices x 6 (Voigt)
	Eigen::VectorXd aSens; // n_vertices
};

SensitivityResult computeSensitivity(const PeriodicTriMesh& mesh,
									 const VertexGeometry& geom,
									 const Eigen::MatrixX3d& ulist);

// ADC objective function
struct ADCObjective {
	double value;
	Eigen::Vector<double, 6> gradient; // derivative w.r.t. kA Voigt components
};

ADCObjective evaluateADCObjective(const std::string& type, const Eigen::Matrix3d& kA);

// Convergence checker
struct ConvergenceChecker {
	int histSize = 50;
	double objTol;
	double stepTol;
	std::vector<double> objHistory;
	std::vector<double> stepHistory;

	ConvergenceChecker(double objTol_, double stepTol_) : objTol(objTol_), stepTol(stepTol_) {}

	bool operator()(double obj, double step);
	double estimateNextStep(double tmax) const;
};

// ADC optimization options
struct TailorADCOptions {
	int maxIter{200};
	double convergeTol{1e-3};
	double maxStep{0.3};
	double stepTol{1e-3};
	// Laplace weight c in G = A - c L (clamped to [0, 20] in tailorADC); larger → smoother steps
	double preconditionStrength{1.0};
	std::string objectiveType{"apac"};
	// Optional custom objective; when set it takes precedence over objectiveType. The gradient is
	// the derivative w.r.t. the non-Voigt (shear-unsquared) kA components, matching
	// computeSensitivity's output convention.
	std::function<ADCObjective(const Eigen::Matrix3d&)> customObjective;
	double mcfWeight{0.1}; // mean curvature flow (area regularization) weight

	bool enableRemesh{true};
	int remeshInterval{1}; // remesh every N iterations when enableRemesh is true
	/// Includes RemeshOptions::symmetry (None / Ortho 1/8 / Cubic Oh/48). Preferred path.
	RemeshOptions remeshOpts;

	bool enableSurgery{true};
	int surgeryInterval{4};	 // check every N iterations
	int surgeryStartIter{0}; // iteration from which surgery is allowed
	SurgeryOptions surgeryOpts;

	int nfLimit{100000}; // face count limit (abort if exceeded), <= 0 means no limit

	std::string outputDir; // output directory for intermediates / logs / final.obj when non-empty
	int saveInterval{50};  // save every N iterations

	// Log per-vertex mean curvature H = |Hv|/(2 As) every N iters after remesh; 0 = off.
	// Written under outputDir (or "." if outputDir is empty).
	int logMeanCurvatureInterval{0};
	// Append outputDir/history.csv each iter: iter,obj,aac,meanAbsH (H = |Hv|/(2As); for
	// period L, report H·L with L=2*|halfPeriod| — caller interprets scale).
	bool logHistory{false};
	// Dump before-surgery mesh (befsur_<iter>.obj) to outputDir; off by default.
	bool logSurgery{false};

	// Back-compat: if remeshOpts.symmetry is None and symmetryOrtho is true, tailorADC
	// sets remeshOpts.symmetry from symmetryMode (Ortho / Cubic). Prefer remeshOpts.symmetry.
	bool symmetryOrtho{false};
	OrthoSymmetryMode symmetryMode{OrthoSymmetryMode::Eighth};

	/// Written by tailorADC: last iteration index entered (0-based), and how often the
	/// lastGoodSymmetric safety restore fired (rebuild/ADC/longedge continue-not-abort).
	mutable int completedIters{0};
	mutable int safetyRestoreCount{0};

	/// If true, abort when face-component count exceeds 1 after remesh or rebuild
	/// (topology split / digon island). Leaves the split mesh in place for diagnosis.
	bool abortOnComponentSplit{false};
	/// Filled when abortOnComponentSplit fires.
	mutable int splitFailIter{-1};
	mutable int splitFailNComp{0};
	mutable std::string splitFailStage;
};

// ADC shape optimization main loop
void tailorADC(PeriodicTriMesh& mesh, const TailorADCOptions& opts = TailorADCOptions{});

/// MCF + enclosed-volume Lagrange TPMS evolution (no ADC solve).
struct McfVolumeOptions {
	int maxIter{200};
	double maxStep{0.05};
	double mcfWeight{0.1};
	double volumeTarget{std::numeric_limits<double>::quiet_NaN()}; // NaN → capture initial
	double volumeRelax{0.05}; ///< proportional volume drift removal per step
	double lambdaBias{0.0};
	double preconditionStrength{1.0};
	bool enableRemesh{true};
	int remeshInterval{1};
	RemeshOptions remeshOpts; // set .symmetry for Ortho / Cubic
	bool enableSurgery{false};
	int surgeryInterval{10};
	int surgeryStartIter{10};
	SurgeryOptions surgeryOpts;
	int nfLimit{500000};
	std::string outputDir;
	int saveInterval{50};
};

void runMcfVolumeTPMS(PeriodicTriMesh& mesh, const McfVolumeOptions& opts = McfVolumeOptions{});

} // namespace xtpms
