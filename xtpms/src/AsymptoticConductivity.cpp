#include "AsymptoticConductivity.h"
#include "PeriodicRemesh.h"
#include "SymmetryPatch.h"
#include "VertexGeometry.h"

#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <string>

namespace xtpms {

namespace {

using Vec3d = PeriodicTriMesh::Vec3d;
using VH = PeriodicTriMesh::VertexHandle;
using EH = PeriodicTriMesh::EdgeHandle;
using HH = PeriodicTriMesh::HalfedgeHandle;
using FH = PeriodicTriMesh::FaceHandle;

} // namespace

// ── faceFrame ──────────────────────────────────────────────

Eigen::Matrix3d faceFrame(const Eigen::Matrix3d& tri) {
	Eigen::Vector3d n = (tri.col(1) - tri.col(0)).cross(tri.col(2) - tri.col(0)) / 2.0;
	Eigen::Vector3d e1 = (tri.col(1) - tri.col(0)).normalized();
	Eigen::Vector3d e2 = n.cross(e1);
	if (e2.norm() > 1e-15)
		e2.normalize();
	Eigen::Matrix3d fr;
	fr.col(0) = e1;
	fr.col(1) = e2;
	fr.col(2) = n;
	return fr;
}

// ── secondFundamentalFormEdge ──────────────────────────────

Eigen::Vector3d secondFundamentalFormEdge(const Eigen::Matrix3d& tri,
										  const Compile1ring& v0,
										  const Compile1ring& v1,
										  const Compile1ring& v2) {
	// be_ij = -(n_j - n_i) · (v_j - v_i)
	double be12 = -(v1.nv - v0.nv).dot(tri.col(1) - tri.col(0));
	double be23 = -(v2.nv - v1.nv).dot(tri.col(2) - tri.col(1));
	double be31 = -(v0.nv - v2.nv).dot(tri.col(0) - tri.col(2));
	return Eigen::Vector3d(be12, be23, be31);
}

// ── strainMatrixEdgeStretch ────────────────────────────────

Eigen::Matrix3d strainMatrixEdgeStretch(const Eigen::Matrix3d& tri,
										const Eigen::Vector3d& e1,
										const Eigen::Vector3d& e2) {
	Eigen::Matrix<double, 3, 2> fram;
	fram.col(0) = e1;
	fram.col(1) = e2;

	// tri1 = cyclic shift: [v1, v2, v0]
	Eigen::Matrix3d tri1;
	tri1.col(0) = tri.col(1);
	tri1.col(1) = tri.col(2);
	tri1.col(2) = tri.col(0);

	// d(i,j) = e_i · (v_{j+1} - v_j) for tangent components
	Eigen::Matrix<double, 2, 3> d = fram.transpose() * (tri1 - tri);

	// Build A from d
	Eigen::Matrix3d A;
	A << d(0, 0) * d(0, 0), d(1, 0) * d(1, 0), d(0, 0) * d(1, 0), d(0, 1) * d(0, 1),
		d(1, 1) * d(1, 1), d(0, 1) * d(1, 1), d(0, 2) * d(0, 2), d(1, 2) * d(1, 2),
		d(0, 2) * d(1, 2);

	return A.inverse();
}

// ── areaShapeDerivative ───────────────────────────────────

Eigen::Vector3d areaShapeDerivative(const Eigen::Matrix3d& tri,
									const Eigen::Matrix3d& fr,
									const Compile1ring v[3]) {
	auto Bn = strainMatrixEdgeStretch(tri, fr.col(0), fr.col(1));
	auto be = secondFundamentalFormEdge(tri, v[0], v[1], v[2]);
	Eigen::Vector3d bform = Bn * be; // {eps11, eps22, 2*eps12}
	double H2 = bform[0] + bform[1]; // trace of 2nd fund. form = 2H
	double A = fr.col(2).norm();
	return Eigen::Vector3d(-H2 * A / 3.0, -H2 * A / 3.0, -H2 * A / 3.0);
}

// ── Voigt ─────────────────────────────────────────────────

Eigen::Vector<double, 6> toVoigt(const Eigen::Matrix3d& M) {
	Eigen::Vector<double, 6> v;
	for (int i = 0; i < 3; ++i) {
		v[i] = M(i, i);
		v[i + 3] = 2.0 * M((i + 1) % 3, (i + 2) % 3);
	}
	return v;
}

Eigen::Matrix3d fromVoigt6(const Eigen::Vector<double, 6>& v) {
	Eigen::Matrix3d M;
	for (int i = 0; i < 3; ++i) {
		M(i, i) = v[i];
		int j = (i + 1) % 3, k = (i + 2) % 3;
		M(j, k) = M(k, j) = v[i + 3] / 2.0;
	}
	return M;
}

Eigen::Vector3d toVoigt2(const Eigen::Matrix2d& M) {
	return Eigen::Vector3d(M(0, 0), M(1, 1), 2.0 * M(0, 1));
}

Eigen::Matrix2d fromVoigt3(const Eigen::Vector3d& v) {
	Eigen::Matrix2d M;
	M(0, 0) = v[0];
	M(1, 1) = v[1];
	M(0, 1) = M(1, 0) = v[2] / 2.0;
	return M;
}

// ── scalarGradientMatrix ──────────────────────────────────

Eigen::Matrix<double, 2, 3> scalarGradientMatrix(const Eigen::Matrix3d& tri,
												 const Eigen::Matrix3d& fr) {
	Eigen::Matrix2d V;
	V << fr.leftCols<2>().transpose() * (tri.col(1) - tri.col(0)),
		fr.leftCols<2>().transpose() * (tri.col(2) - tri.col(0));
	Eigen::Matrix<double, 2, 3> S;
	S << -1, 1, 0, -1, 0, 1;
	return V.transpose().lu().solve(S);
}

// ── assembleRHS ────────────────────────────────────────────

Eigen::MatrixX3d assembleRHS(const PeriodicTriMesh& mesh,
							 const std::vector<double>& cotWeights,
							 const std::vector<Eigen::Vector3d>& edgeVectors) {
	const int nv = static_cast<int>(mesh.n_vertices());
	Eigen::MatrixX3d blist(nv, 3);
	blist.setZero();

	for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
		const int vi = (*v_it).idx();
		for (auto voh_it = mesh.cvoh_iter(*v_it); voh_it.is_valid(); ++voh_it) {
			EH eh = mesh.edge_handle(*voh_it);
			Eigen::Vector3d ev = edgeVectors[static_cast<std::size_t>(eh.idx())];
			if (mesh.halfedge_handle(eh, 0) != *voh_it)
				ev = -ev;
			double w = cotWeights[static_cast<std::size_t>(eh.idx())];
			blist.row(vi) -= w * ev.transpose();
		}
	}
	return blist;
}

// ── evaluateConductivityTensor ─────────────────────────────

Eigen::Matrix3d evaluateConductivityTensor(const PeriodicTriMesh& mesh,
										   const Eigen::MatrixX3d& blist,
										   const Eigen::MatrixX3d& ulist,
										   double totalArea) {
	Eigen::Matrix3d nnTsum = Eigen::Matrix3d::Zero();
	for (auto f_it = mesh.faces_begin(); f_it != mesh.faces_end(); ++f_it) {
		Eigen::Matrix3d tri = getFacePeriodTri(mesh, *f_it);
		Eigen::Vector3d an = (tri.col(1) - tri.col(0)).cross(tri.col(2) - tri.col(0)) * 0.5;
		double anl = an.norm();
		if (anl > 1e-15) {
			nnTsum += an * an.transpose() / anl;
		}
	}

	Eigen::Matrix3d kA;
	for (int i = 0; i < 3; ++i) {
		for (int j = 0; j <= i; ++j) {
			double uD2u = -blist.col(i).dot(ulist.col(j));
			kA(i, j) = (i == j ? 1.0 : 0.0) - nnTsum(i, j) / totalArea - uD2u / totalArea;
			kA(j, i) = kA(i, j);
		}
	}
	return kA;
}

// ── solveAsymptoticConductivity ────────────────────────────

Eigen::Matrix3d solveAsymptoticConductivity(PeriodicTriMesh& mesh,
											const VertexGeometry& geom,
											Eigen::MatrixX3d& outU) {
	auto L = assembleLaplacian(mesh, geom.cotWeights);
	auto blist = assembleRHS(mesh, geom.cotWeights, geom.edgeVectors);

	for (int k = 0; k < 3; ++k)
		blist.col(k).array() -= blist.col(k).mean();

	Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(L);
	if (solver.info() != Eigen::Success) {
		// Obtuse/degenerate triangles give negative cotan weights, so L can be
		// indefinite and the Cholesky factorisation bails out. A direct LU solve
		// handles the indefinite system exactly; only if THAT fails is the cell
		// really unusable.
		Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
		lu.compute(L);
		if (lu.info() == Eigen::Success) {
			std::cerr << "solveAsymptoticConductivity: LDLT failed, used SparseLU"
					  << " nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces() << "\n";
			outU = lu.solve(blist);
			for (int k = 0; k < 3; ++k)
				outU.col(k).array() -= outU.col(k).mean();
			double As = geom.vertexAreas.sum();
			return evaluateConductivityTensor(mesh, blist, outU, As);
		}
		std::cerr << "solveAsymptoticConductivity: factorization failed"
				  << " nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces() << "\n";
		outU = Eigen::MatrixX3d::Zero(mesh.n_vertices(), 3);
		return Eigen::Matrix3d::Zero();
	}

	outU = solver.solve(blist);
	for (int k = 0; k < 3; ++k)
		outU.col(k).array() -= outU.col(k).mean();

	double As = geom.vertexAreas.sum();
	return evaluateConductivityTensor(mesh, blist, outU, As);
}

// ── computeSensitivity (full version, including second fundamental form) ──

SensitivityResult computeSensitivity(const PeriodicTriMesh& mesh,
									 const VertexGeometry& geom,
									 const Eigen::MatrixX3d& ulist) {
	const int nv = static_cast<int>(mesh.n_vertices());
	SensitivityResult result;
	result.vSens = Eigen::MatrixXd::Zero(nv, 6);
	result.aSens = Eigen::VectorXd::Zero(nv);

	for (auto f_it = mesh.faces_begin(); f_it != mesh.faces_end(); ++f_it) {
		int idx[3];
		getFaceVertexIdx(mesh, *f_it, idx);

		// Periodically wrapped triangle
		Eigen::Matrix3d tri = getFacePeriodTri(mesh, *f_it);

		// Face local coordinate frame
		Eigen::Matrix3d fr = faceFrame(tri);
		double A = fr.col(2).norm(); // = area
		if (A < 1e-20)
			continue;

		// Get 1-ring data for the three vertices
		Compile1ring vring[3] = {geom.vrings[static_cast<std::size_t>(idx[0])],
								 geom.vrings[static_cast<std::size_t>(idx[1])],
								 geom.vrings[static_cast<std::size_t>(idx[2])]};

		// Second fundamental form
		Eigen::Vector3d be = secondFundamentalFormEdge(tri, vring[0], vring[1], vring[2]);
		Eigen::Matrix3d Bn = strainMatrixEdgeStretch(tri, fr.col(0), fr.col(1));
		Eigen::Vector3d bformVoigt = Bn * be;
		Eigen::Matrix2d bform = fromVoigt3(bformVoigt); // 2x2 second fundamental form

		// Scalar gradient matrix 2x3
		Eigen::Matrix<double, 2, 3> G = scalarGradientMatrix(tri, fr);

		// Values of u at face vertices
		Eigen::Matrix3d ue;
		ue.row(0) = ulist.row(idx[0]);
		ue.row(1) = ulist.row(idx[1]);
		ue.row(2) = ulist.row(idx[2]);

		// grad u in local coordinate frame, 2x3
		Eigen::Matrix<double, 2, 3> gu = G * ue;

		// P_w = [t1, t2]^T 2x3
		Eigen::Matrix<double, 2, 3> pw = fr.leftCols<2>().transpose();

		// Mean curvature
		double H = bform.trace() / 2.0;
		Eigen::Matrix2d eye = Eigen::Matrix2d::Identity();

		// Sensitivity tensor: (gu + pw)^T * (bform - H*I) * (gu + pw)
		Eigen::Matrix3d sens_ij = (gu + pw).transpose() * (bform - H * eye) * (gu + pw);

		// Single-point quadrature: each vertex receives 1/3
		Eigen::Vector<double, 6> sv = toVoigt(2.0 * sens_ij * A / 3.0);
		sv.tail<3>() /= 2.0; // Voigt shear scaling

		// Area derivative
		Eigen::Vector3d dAdv = areaShapeDerivative(tri, fr, vring);

		for (int k = 0; k < 3; ++k) {
			result.vSens.row(idx[k]) += sv.transpose();
			result.aSens[idx[k]] += dAdv[k];
		}
	}

	// Note: do not divide by vertex area here; handled uniformly in tailorADC
	// (consistent with minsurf: asym_cond_sensitivity returns accumulated values)

	return result;
}

// ── evaluateADCObjective ──────────────────────────────────

ADCObjective evaluateADCObjective(const std::string& type, const Eigen::Matrix3d& kA) {
	ADCObjective obj;
	obj.value = 0;
	obj.gradient.setZero();

	if (type == "apac" || type == "trace") {
		obj.value = kA.trace() / 3.0;
		obj.gradient[0] = 1.0 / 3.0;
		obj.gradient[1] = 1.0 / 3.0;
		obj.gradient[2] = 1.0 / 3.0;
	} else if (type == "k00") {
		obj.value = kA(0, 0);
		obj.gradient[0] = 1.0;
	} else if (type == "k11") {
		obj.value = kA(1, 1);
		obj.gradient[1] = 1.0;
	} else if (type == "k22") {
		obj.value = kA(2, 2);
		obj.gradient[2] = 1.0;
	} else if (type == "iso") {
		Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(kA);
		Eigen::Vector3d lambda = eig.eigenvalues();
		double spread = lambda[2] - lambda[0];
		obj.value = 1.0 - spread * spread;
		Eigen::Vector3d vMax = eig.eigenvectors().col(2);
		Eigen::Vector3d vMin = eig.eigenvectors().col(0);
		Eigen::Matrix3d dObjdK =
			-2.0 * spread * (vMax * vMax.transpose() - vMin * vMin.transpose());
		auto dv = toVoigt(dObjdK);
		dv.tail<3>() *= 2.0;
		obj.gradient = dv;
	} else {
		std::cerr << "Unknown ADC objective type: " << type << "\n";
		obj.value = kA.trace() / 3.0;
		obj.gradient[0] = obj.gradient[1] = obj.gradient[2] = 1.0 / 3.0;
	}

	return obj;
}

// ── ConvergenceChecker ────────────────────────────────────

bool ConvergenceChecker::operator()(double obj, double step) {
	objHistory.push_back(obj);
	stepHistory.push_back(step);

	if (static_cast<int>(objHistory.size()) < histSize)
		return false;

	const int n = histSize - 1;
	const int start = static_cast<int>(objHistory.size()) - n;
	double sx = 0, sy = 0, sxy = 0, sx2 = 0;
	for (int i = 0; i < n; ++i) {
		double x = static_cast<double>(i);
		double y = objHistory[static_cast<std::size_t>(start + i)];
		sx += x;
		sy += y;
		sxy += x * y;
		sx2 += x * x;
	}
	double slope = (n * sxy - sx * sy) / (n * sx2 - sx * sx);

	if (std::abs(slope) < objTol) {
		bool allSmall = true;
		for (int i = 0; i < n; ++i) {
			if (std::abs(stepHistory[static_cast<std::size_t>(start + i)]) > stepTol) {
				allSmall = false;
				break;
			}
		}
		if (allSmall || std::abs(slope) < objTol * 0.1)
			return true;
	}
	return false;
}

double ConvergenceChecker::estimateNextStep(double tmax) const {
	if (stepHistory.empty())
		return tmax;
	return std::min(tmax, std::abs(stepHistory.back()) * 1.5 + 0.01);
}

// ── tailorADC ─────────────────────────────────────────────

void tailorADC(PeriodicTriMesh& mesh, const TailorADCOptions& opts) {
	ConvergenceChecker conv(opts.convergeTol, opts.stepTol * opts.maxStep);

	// Objective evaluator: custom callback (set by the CLI for every objective) wins; the string
	// objectiveType remains as a library-API fallback.
	auto evalObj = [&](const Eigen::Matrix3d& kA) {
		return opts.customObjective ? opts.customObjective(kA)
									: evaluateADCObjective(opts.objectiveType, kA);
	};

	RemeshOptions remeshOpts = opts.remeshOpts;
	// Remesh owns symmetry: prefer remeshOpts.symmetry; fall back to legacy ADC flags.
	RemeshSymmetry symKind = remeshOpts.symmetry;
	if (symKind == RemeshSymmetry::None && opts.symmetryOrtho)
		symKind = remeshSymmetryFor(opts.symmetryMode);
	if (opts.enableRemesh && remeshOpts.targetLength < 0) {
		const auto userFrac = opts.remeshOpts.maxEuclideanEdgeFracOfMinPeriod;
		const auto userFailDir = opts.remeshOpts.failureDumpDir;
		const auto userLocks = opts.remeshOpts.inheritedSymLocks;
		const auto userSym = symKind;
		// Single path: 11064900 densify (flat=0.05·P·scale, min=clamp(0.35·neck,...)·scale).
		remeshOpts = defaultRemeshOptions(mesh, opts.remeshOpts.targetLengthScale);
		// Preserve user-specified non-default parameters (incl. symmetry + feature locks).
		if (opts.remeshOpts.outerIter != 1)
			remeshOpts.outerIter = opts.remeshOpts.outerIter;
		if (opts.remeshOpts.innerIter != 5)
			remeshOpts.innerIter = opts.remeshOpts.innerIter;
		// Struct default is now 1.0 (same as defaultRemeshOptions); only override if user
		// set a different value (e.g. CLI --adaptive-eps or adaptiveEps=0 for uniform).
		if (opts.remeshOpts.adaptiveEps != 1.0)
			remeshOpts.adaptiveEps = opts.remeshOpts.adaptiveEps;
		remeshOpts.maxEuclideanEdgeFracOfMinPeriod = userFrac;
		remeshOpts.failureDumpDir = userFailDir;
		remeshOpts.inheritedSymLocks = userLocks;
		remeshOpts.symmetry = userSym;
		const double minHp = 0.5 * mesh.minLatticeLength();
		const double eps = (remeshOpts.adaptiveEps > 0 && minHp > 1e-30)
							   ? (1.0 / remeshOpts.adaptiveEps / minHp)
							   : 0.0;
		std::cout << "fixed remesh targetLength = " << remeshOpts.targetLength
				  << " minLength = " << remeshOpts.minLength
				  << " adaptiveEps = " << remeshOpts.adaptiveEps
				  << " scale = " << remeshOpts.targetLengthScale << " minHalfPeriod = " << minHp
				  << " eps = " << eps << "\n";
	}
	remeshOpts.symmetry = symKind;
	applyRemeshSymmetryFlags(remeshOpts);

	// Sanity check helper: nfLimit < 0 means no upper limit on face count
	auto meshSanityCheck = [&](const char* stage, int nfLimit) -> std::string {
		const int nv = static_cast<int>(mesh.n_vertices());
		const int nf = static_cast<int>(mesh.n_faces());
		if (nf == 0 || nv == 0)
			return std::string(stage) + ": mesh is empty (nv=" + std::to_string(nv) +
				   " nf=" + std::to_string(nf) + ")";
		if (nfLimit > 0 && nf > nfLimit)
			return std::string(stage) + ": mesh exploded (nf=" + std::to_string(nf) + " > " +
				   std::to_string(nfLimit) + ")";
		// Check for NaN vertices
		for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
			auto p = mesh.point(*v_it);
			if (std::isnan(p[0]) || std::isnan(p[1]) || std::isnan(p[2]))
				return std::string(stage) + ": NaN vertex detected (v" +
					   std::to_string((*v_it).idx()) + ")";
		}
		// Check for boundary edges — a closed periodic mesh must have zero boundary edges.
		// Any boundary edge means the mesh has developed holes; optimization must terminate.
		int nBnd = 0;
		for (auto e_it = mesh.edges_begin(); e_it != mesh.edges_end(); ++e_it)
			if (mesh.is_boundary(*e_it))
				++nBnd;
		if (nBnd > 0)
			return std::string(stage) + ": boundary edges detected (" + std::to_string(nBnd) +
				   " edges / " + std::to_string(nf) + " faces), mesh is no longer closed";
		return "";
	};

	// Remesh-owned symmetry maps (Ortho 1/8 or Cubic Oh/48): domain cut + orbit + project.
	SymmetryMaps sym;
	configureSymmetryMaps(sym, remeshOpts.symmetry);

	// Warm rebuild before any remesh. Remesh of a non-symmetric seed leaves large mirror
	// straddles; SH then opens the cell (bnd>0). After one rebuild the surface lies on the
	// mirrors, remesh only micro-perturbs, and endpoint-t reuse keeps the next rebuild closed
	// with stable AAC (see RemeshRebuildStageProbe).
	// Retag mi/pe/diag from current coordinates. Do not carry exportRemeshLocks —
	// verts move between rebuilds and a stale Cz on a free vert sets onMirror[z].
	auto retagLocksFromCoords = [&](PeriodicTriMesh& m) {
		remeshOpts.inheritedSymLocks.clear();
		if (!sym.enabled)
			return;
		remeshOpts.inheritedSymLocks = retagSymPlaneLocksFromCoords(
			m, remeshOpts.orthoSymMode, remeshOpts.symPlaneTagEps);
	};
	auto refreshInheritedLocks = [&]() { retagLocksFromCoords(mesh); };
	if (sym.enabled) {
		// Caller (e.g. discovery warm.rebuild → exportRemeshLocks) may already have
		// pe/mi labels sized to this mesh. The initial rebuild must consume them:
		// without locks, mirror verts are only recovered via exact q[a]==0 after a
		// float round-trip, and rebuild(rebuild(x)) opens (bnd>0).
		const std::vector<std::uint16_t>* lockPtr = nullptr;
		if (remeshOpts.inheritedSymLocks.size() == mesh.n_vertices())
			lockPtr = &remeshOpts.inheritedSymLocks;
		symmetrizeMesh(mesh, sym, nullptr, lockPtr);
		int bnd = 0;
		for (auto eh : mesh.edges())
			if (mesh.is_boundary(eh))
				++bnd;
		if (bnd > 0) {
			std::cerr << "tailorADC abort: initial symmetry rebuild left bnd=" << bnd << "\n";
			return;
		}
		refreshInheritedLocks();
	}

	// Save the mesh from the best iteration; can roll back to it if mesh degenerates late in
	// optimization
	PeriodicTriMesh bestMesh;
	double bestObjValue = -std::numeric_limits<double>::infinity();
	bool haveBest = false;
	// Last closed, chi-stable cell after a successful symmetry rebuild (or the warm start).
	// Safety net only: when remesh was skipped, rolling back to beforeRemesh is a no-op on a
	// post-step mesh that already fails rebuild — restore this instead and continue.
	PeriodicTriMesh lastGoodSymmetric = mesh;
	bool haveLastGood = sym.enabled;
	// Symmetry is best effort: when a rebuild cannot deliver a closed symmetric
	// cell (surgery left verts outside [0,L] -> mirror-clip empties it), keep the
	// unsymmetrized cell, run a plain remesh + plain step, and retry the rebuild
	// every iteration until it closes again. XTPMS_SYM_SOFT_FAIL=0 restores the old
	// behaviour (restore last good symmetric cell / abort).
	const bool symSoftFail = [] {
		const char *e = std::getenv("XTPMS_SYM_SOFT_FAIL");
		return e == nullptr || e[0] != '0';
	}();
	bool symPaused = false;
	opts.completedIters = 0;
	opts.safetyRestoreCount = 0;
	opts.splitFailIter = -1;
	opts.splitFailNComp = 0;
	opts.splitFailStage.clear();
	bool abortedSplit = false;
	auto checkComponents = [&](const char* stage, int iter) -> bool {
		if (!opts.abortOnComponentSplit)
			return true;
		// Remesh can leave temporary period/mirror boundary edges; face-adjacency then
		// reports many "components" that are still one periodic surface. Only judge a
		// closed cell (merge seams first). Open meshes are checked after rebuild.
		int bnd = 0;
		for (auto eh : mesh.edges())
			if (mesh.is_boundary(eh))
				++bnd;
		if (bnd > 0)
			mesh.mergePeriodBoundary();
		bnd = 0;
		for (auto eh : mesh.edges())
			if (mesh.is_boundary(eh))
				++bnd;
		if (bnd > 0) {
			std::cerr << "[tailorADC] skip ncomp check after " << stage << " at iter " << iter
					  << " (still open bnd=" << bnd << ")\n";
			return true;
		}
		const int nc = mesh.countFaceComponents();
		if (nc <= 1)
			return true;
		opts.splitFailIter = iter;
		opts.splitFailNComp = nc;
		opts.splitFailStage = stage;
		abortedSplit = true;
		std::cerr << "tailorADC abort: component split after " << stage << " at iter " << iter
				  << " ncomp=" << nc << " (leaving mesh for diagnosis)\n";
		if (!opts.outputDir.empty()) {
			mesh.saveUnitCell(opts.outputDir + "/split_after_" + std::string(stage) + "_iter" +
								  std::to_string(iter) + ".obj",
							  /*split=*/false);
		}
		return false;
	};
	auto saveBest = [&](double objVal, const Eigen::Matrix3d& kA) {
		// Reject non-finite objectives / conductivity diagonals (sliver-induced NaN/Inf).
		if (!std::isfinite(objVal))
			return;
		for (int i = 0; i < 3; ++i) {
			if (!std::isfinite(kA(i, i)))
				return;
		}
		if (objVal > bestObjValue) {
			bestObjValue = objVal;
			bestMesh = mesh; // OpenMesh deep copy
			haveBest = true;
		}
	};
	auto restoreBest = [&]() {
		if (haveBest) {
			mesh = bestMesh;
			std::cerr << "[tailorADC] restored best mesh (obj=" << bestObjValue << ")\n";
		}
	};
	auto restoreLastGoodSymmetric = [&](const char* why, int iter) -> bool {
		if (!haveLastGood)
			return false;
		// Rebuild on a copy: a rebuild that collapses to an EMPTY cell has bnd==0
		// and used to be accepted as a successful restore, leaving the solver with
		// an empty mesh for every later iteration.
		PeriodicTriMesh cand = lastGoodSymmetric;
		if (sym.enabled) {
			symmetrizeMesh(cand, sym);
			int bnd = 0;
			for (auto eh : cand.edges())
				if (cand.is_boundary(eh))
					++bnd;
			if (bnd > 0 || cand.n_faces() == 0) {
				std::cerr << "[tailorADC] safety restore rebuild failed (bnd=" << bnd
						  << " nf=" << cand.n_faces() << ") — giving up\n";
				return false;
			}
			lastGoodSymmetric = cand;
			symPaused = false;
		}
		mesh = cand;
		refreshInheritedLocks();
		++opts.safetyRestoreCount;
		std::cerr << "[tailorADC] safety restore lastGoodSymmetric (" << why << ") at iter "
				  << iter << " (count=" << opts.safetyRestoreCount << ")\n";
		return true;
	};

	const bool logPlaneDrift = std::getenv("XTPMS_LOG_PLANE_DRIFT") != nullptr;
	auto logDrift = [&](const char* stage, int iter) {
		if (!logPlaneDrift || !sym.enabled)
			return;
		std::cerr << std::setprecision(10) << "[planeDrift] iter=" << iter << " " << stage
				  << " maxTagged=" << sym.maxTaggedPlaneDrift(mesh) << "\n";
	};

	for (int iter = 0; iter < opts.maxIter; ++iter) {
		opts.completedIters = iter;
		const std::string dumpDir = opts.outputDir.empty() ? std::string(".") : opts.outputDir;
		const double maxFrac = opts.remeshOpts.maxEuclideanEdgeFracOfMinPeriod;
		PeriodicTriMesh iterSnapshot = mesh;
		const auto meshChi = [](const PeriodicTriMesh& m) {
			return static_cast<int>(m.n_vertices()) - static_cast<int>(m.n_edges()) +
				   static_cast<int>(m.n_faces());
		};
		int chi0 = meshChi(mesh);
		logDrift("iter_start", iter);

		// Schedule flags shared by surgery + remesh. Surgery runs first; remesh heals the
		// post-surgery mesh before the symmetry rebuild welds the cell.
		bool doRemesh =
			opts.enableRemesh && opts.remeshInterval > 0 && (iter % opts.remeshInterval == 0);

		// [1] surgery first. Excise singular / high-curvature patches; the remesh below
		// repairs the cut mesh. When remesh is sparse, still allow surgery on remesh
		// iterations (and other scheduled ones) via (iter > 0 || doRemesh).
		if (opts.enableSurgery && iter >= opts.surgeryStartIter &&
			iter % opts.surgeryInterval == 0 && (iter > 0 || doRemesh)) {
			PeriodicTriMesh beforeSurgery = mesh;
			if (mesh.surgery(opts.surgeryOpts)) {
				mesh.garbage_collection();
				mesh.removeNonPeriodicIslands();
				// Strictly ensure single connected component: avoid multi-dimensional null space
				// of FEM Laplacian causing ill-conditioned kA solution (negative kA diagonals
				// observed)
				int removed = mesh.keepLargestComponent();
				if (removed > 0)
					std::cout << "surgery: removed " << removed << " residual component(s)\n";
				std::cout << "surgery performed at iter " << iter << " nv=" << mesh.n_vertices()
						  << " nf=" << mesh.n_faces() << " χ="
						  << (static_cast<int>(mesh.n_vertices()) -
							  static_cast<int>(mesh.n_edges()) + static_cast<int>(mesh.n_faces()))
						  << " g="
						  << ((2.0 - (static_cast<int>(mesh.n_vertices()) -
									  static_cast<int>(mesh.n_edges()) +
									  static_cast<int>(mesh.n_faces()))) /
							  2.0)
						  << "\n";
				if (!PeriodicTriMesh::validateEuclideanEdgesOrDump(mesh,
																   beforeSurgery,
																   "surgery_iter" +
																	   std::to_string(iter),
																   dumpDir,
																   maxFrac)) {
					std::cerr << "tailorADC: excessive Euclidean edge after surgery at iter "
							  << iter << " — drop surgery, keep cell\n";
					mesh = beforeSurgery;
				}
				// Mirror-straddle / rebuild safety is checked after remesh (below), so remesh
				// can still heal surgery scars before those asserts fire.
				if (!opts.outputDir.empty()) {
					if (opts.logSurgery)
						beforeSurgery.saveUnitCell(opts.outputDir + "/befsur_" +
												   std::to_string(iter) + ".obj");
					mesh.saveUnitCell(opts.outputDir + "/aftsur_" + std::to_string(iter) +
									  ".obj");
				}
				conv.objHistory.clear();
				conv.stepHistory.clear();
				logDrift("after_surgery", iter);
			}
		}

		// [1.5] remesh after surgery so remesh can heal surgery scars before rebuild.
		PeriodicTriMesh beforeRemesh = mesh;
		if (doRemesh) {
			RemeshOptions remeshOptsIter = remeshOpts;
			if (remeshOptsIter.failureDumpDir.empty())
				remeshOptsIter.failureDumpDir = dumpDir;
			// Optional per-stage remesh dumps (obj+locks) for twin provenance.
			if (const char* rd = std::getenv("XTPMS_REMESH_DEBUG")) {
				remeshOptsIter.debugOutputDir =
					std::string(rd) + "/iter" + std::to_string(iter);
				std::error_code ec;
				std::filesystem::create_directories(remeshOptsIter.debugOutputDir, ec);
			}
			// Plane lock follows remeshOpts.symmetry (applyRemeshSymmetryFlags inside remesh).
			// XTPMS_NO_SYM_PLANE_LOCK=1 disables the lock (diagnostic only).
			if (std::getenv("XTPMS_NO_SYM_PLANE_LOCK") != nullptr) {
				remeshOptsIter.symmetry = RemeshSymmetry::None;
				remeshOptsIter.inheritedSymLocks.clear();
			} else {
				remeshOptsIter.symmetry = remeshOpts.symmetry;
				// Coordinate retag (not exportRemeshLocks) so remesh cannot project a
				// free vert that still carries a stale Cz from a prior rebuild.
				retagLocksFromCoords(mesh);
				remeshOptsIter.inheritedSymLocks = remeshOpts.inheritedSymLocks;
				if (symPaused) {
					// Paused symmetry: plain periodic remesh, no mirror-plane locks.
					remeshOptsIter.symmetry = RemeshSymmetry::None;
					remeshOptsIter.inheritedSymLocks.clear();
				}
			}
			std::vector<SymPlaneLock> remeshLocks;
			if (!delaunayRemesh(mesh, remeshOptsIter, &remeshLocks)) {
				std::cerr << "tailorADC abort: remesh produced excessive Euclidean edge at iter "
						  << iter << "\n";
				// Remesh already dumped its before/after; also keep pre-remesh snapshot.
				beforeRemesh.saveUnitCell(dumpDir + "/longedge_before_remesh_iter" +
											  std::to_string(iter) + ".obj",
										  /*split=*/false);
				mesh = beforeRemesh;
				std::cerr << "[sym] remesh failed at iter " << iter
						  << " — keep the pre-remesh cell and continue\n";
				goto after_remesh;
			}
			if (mesh.n_faces() == 0) {
				std::cerr << "[sym] remesh emptied the mesh at iter " << iter
						  << " — keep the pre-remesh cell and continue\n";
				mesh = beforeRemesh;
				goto after_remesh;
			}
			if (!remeshLocks.empty())
				remeshOpts.inheritedSymLocks = std::move(remeshLocks);
			logDrift("after_remesh", iter);
			bool hasBoundary = false;
			for (auto e_it = mesh.edges_begin(); e_it != mesh.edges_end() && !hasBoundary; ++e_it) {
				if (mesh.is_boundary(*e_it))
					hasBoundary = true;
			}
			if (hasBoundary) {
				PeriodicTriMesh beforeMerge = mesh;
				mesh.mergePeriodBoundary();
				if (!PeriodicTriMesh::validateEuclideanEdgesOrDump(
						mesh, beforeMerge, "merge_iter" + std::to_string(iter), dumpDir, maxFrac)) {
					std::cerr << "tailorADC abort: excessive Euclidean edge after merge at iter "
							  << iter << "\n";
					mesh = beforeRemesh;
					goto after_remesh;
				}
			}
			// Clean up isolated vertices
			{
				mesh.request_vertex_status();
				bool cleaned = false;
				for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it)
					if (mesh.valence(*v_it) == 0) {
						mesh.delete_vertex(*v_it, false);
						cleaned = true;
					}
				if (cleaned)
					mesh.garbage_collection();
			}
			if (mesh.n_faces() == 0) {
				std::cerr << "[sym] remesh/merge left nothing at iter " << iter
						  << " — keep the pre-remesh cell\n";
				mesh = beforeRemesh;
				goto after_remesh;
			}
			if (!checkComponents("remesh", iter))
				break;
		}

		after_remesh:
		// A remesh/merge that leaves nothing behind is a failed remesh, not a
		// reason to end the run: fall back to the pre-remesh cell and go on.
		if (mesh.n_faces() == 0) {
			std::cerr << "[sym] mesh empty after remesh at iter " << iter
					  << " — keep the pre-remesh cell\n";
			mesh = beforeRemesh;
			if (mesh.n_faces() == 0)
				mesh = iterSnapshot;
		}
		// [2.4] symmetry: rebuild as check + orbit weld; report pre/post drift.
		if (sym.enabled && !symPaused) {
			PeriodicTriMesh preRebuild = mesh;
			// Discard remesh/export lock bits; retag from pre-rebuild coordinates so a
			// free vert that drifted off a plane (Oh48 v936 qz≈0.42) cannot keep Cz.
			retagLocksFromCoords(preRebuild);
			const std::vector<SymPlaneLock> preRebuildLocks = remeshOpts.inheritedSymLocks;
			const int crossBefore =
				countOrthoMirrorCrossEdges(preRebuild, remeshOpts.orthoSymMode, 1e-5);
			const double driftBefore =
				maxEpsTaggedSymDrift(preRebuild, remeshOpts.orthoSymMode, 1e-5);
			std::cerr << std::setprecision(8) << "[sym] pre-rebuild iter=" << iter
					  << " drift=" << driftBefore << " mirrorCross=" << crossBefore << "\n";
			if (remeshOpts.inheritedSymLocks.size() == preRebuild.n_vertices()) {
				const int nInPlane =
					countInPlaneLockedFaces(preRebuild, remeshOpts.inheritedSymLocks);
				std::cerr << "[sym] pre-rebuild inPlaneLockedFaces=" << nInPlane << "\n";
				if (nInPlane > 0 && std::getenv("XTPMS_ASSERT_NO_INPLANE") != nullptr) {
					std::cerr << "tailorADC abort: in-plane pe/mi faces before rebuild at iter "
							  << iter << " n=" << nInPlane << "\n";
					restoreBest();
					break;
				}
			}
			// Eighth invariant: no straddle edges (mi@c or pe@0/L) before rebuild —
			// free verts must not cross symmetry planes; section meets them only at locks.
			const bool assertStraddle =
				remeshOpts.orthoSymMode == 0 && crossBefore > 0;
			SymRebuildStats rebuildStats;
			if (assertStraddle && symSoftFail) {
				// The cell crosses a mirror: forcing a rebuild on it can only fail.
				// Pause symmetry, keep the post-remesh cell, let plain remesh/step heal it.
				std::cerr << "[sym] pre-rebuild straddle=" << crossBefore << " at iter " << iter
						  << " — pause symmetry (plain remesh)\n";
				symPaused = true;
				mesh = preRebuild;
				refreshInheritedLocks();
			} else if (assertStraddle) {
				std::cerr << "[sym] pre-rebuild ASSERT straddle=" << crossBefore
						  << " at iter " << iter
						  << " (skip rebuild; restore closed cell)\n";
				if (!dumpDir.empty()) {
					const std::string base =
						dumpDir + "/rollback_iter" + std::to_string(iter) + "_prerebuild";
					preRebuild.saveUnitCell(base + ".obj", /*split=*/false);
					std::ofstream lk(base + "_locks.txt");
					lk << "# SymPlaneLock nv=" << preRebuildLocks.size()
					   << " straddleAssert=" << crossBefore << "\n";
					for (SymPlaneLock L : preRebuildLocks)
						lk << static_cast<unsigned>(L) << "\n";
				}
				rebuildStats.domainFaces = 0;
				rebuildStats.rejected = crossBefore;
				mesh = beforeRemesh;
				symmetrizeMesh(mesh, sym);
				refreshInheritedLocks();
				int bndSkip = 0;
				for (auto eh : mesh.edges())
					if (mesh.is_boundary(eh))
						++bndSkip;
				if (bndSkip > 0 || meshChi(mesh) != chi0) {
					if (restoreLastGoodSymmetric("straddle-pre-rebuild", iter)) {
						conv.objHistory.clear();
						conv.stepHistory.clear();
						continue;
					}
					std::cerr << "tailorADC straddle>0, cannot restore at iter "
							  << iter << " — revert to iteration start, skip\n";
					mesh = iterSnapshot;
					refreshInheritedLocks();
					conv.objHistory.clear();
					conv.stepHistory.clear();
					continue;
				}
				std::cerr << "[tailorADC] restored pre-remesh cell after straddle assert\n";
				if (sym.enabled) {
					lastGoodSymmetric = mesh;
					haveLastGood = true;
				}
				// Skip the normal post-rebuild bookkeeping below; jump to dump/step.
			} else {
			symmetrizeMesh(mesh, sym, &rebuildStats, &remeshOpts.inheritedSymLocks);
			// Orbit residue: surgery cuts and near-plane flaps come back as copies
			// carrying fresh vertex indices, so the orbit weld leaves a hole (bnd>0)
			// together with a chi shift. Weld by position and drop the triangles
			// that collapse or duplicate.
			{
				// Diagnostic only: the orbit rebuild output, unmodified. The old
				// post-hoc position weld + mergePeriodBoundary were removed — they
				// merged points the orbit deliberately keeps apart (chi -4 -> +8),
				// inserted faces, and never closed the seam.
				int bndRb = 0;
				for (auto eh : mesh.edges())
					if (mesh.is_boundary(eh))
						++bndRb;
				std::map<std::array<double, 3>, int> seen;
				int dupGroups = 0, dupExtra = 0;
				for (auto vh : mesh.vertices()) {
					const auto p = toEig(mesh.point(vh));
					std::array<double, 3> k{{p[0], p[1], p[2]}};
					auto it = seen.find(k);
					if (it == seen.end()) {
						seen.emplace(k, 0);
					} else if (++it->second == 1) {
						++dupGroups;
						++dupExtra;
					} else {
						++dupExtra;
					}
				}
				std::cerr << "[stage] rebuild: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
						  << " bnd=" << bndRb << " chi=" << meshChi(mesh)
						  << " dupGroups=" << dupGroups << " dupExtra=" << dupExtra << "\n";
			}
			refreshInheritedLocks();
			std::cerr << std::setprecision(8) << "[sym] post-rebuild iter=" << iter
					  << " drift=" << sym.maxTaggedPlaneDrift(mesh) << "\n";
			logDrift("after_rebuild", iter);
			if (std::getenv("XTPMS_WRAP_WELD") && mesh.n_faces() > 0) {
				// Weld by position MODULO the period. z=L and z=0 are the same point
				// on the torus, but raw coordinates keep them a whole period apart, so
				// a plain position weld (any tolerance) can never close that seam.
				const Eigen::Vector3d per = 2.0 * toEig(mesh.halfPeriod());
				const double q = 1e6;
				std::vector<Eigen::Vector3d> keepPos;
				std::vector<int> newId(static_cast<std::size_t>(mesh.n_vertices()), -1);
				std::map<std::array<long long, 3>, int> rep;
				for (auto vh : mesh.vertices()) {
					const auto pv = toEig(mesh.point(vh));
					// Only boundary vertices may be the two ends of a seam; interior
					// vertices are already consistent and must never be merged.
					if (!mesh.is_boundary(vh)) {
						newId[static_cast<std::size_t>(vh.idx())] =
							static_cast<int>(keepPos.size());
						keepPos.push_back(pv);
						continue;
					}
					std::array<long long, 3> k{};
					for (int a = 0; a < 3; ++a) {
						const double L = per[a];
						double c = pv[a] - std::floor(pv[a] / L) * L;
						if (L - c < 1e-6)
							c = 0.0;
						k[static_cast<std::size_t>(a)] =
							static_cast<long long>(std::llround(c * q));
					}
					auto it = rep.find(k);
					if (it == rep.end()) {
						rep.emplace(k, static_cast<int>(keepPos.size()));
						newId[static_cast<std::size_t>(vh.idx())] =
							static_cast<int>(keepPos.size());
						keepPos.push_back(pv);
					} else {
						newId[static_cast<std::size_t>(vh.idx())] = it->second;
					}
				}
				std::vector<std::array<int, 3>> nf;
				int collapsed = 0;
				for (auto fh : mesh.faces()) {
					std::array<int, 3> tri{};
					auto h0 = mesh.halfedge_handle(fh);
					const int a = newId[static_cast<std::size_t>(mesh.from_vertex_handle(h0).idx())];
					const int b = newId[static_cast<std::size_t>(mesh.to_vertex_handle(h0).idx())];
					const int c = newId[static_cast<std::size_t>(
						mesh.to_vertex_handle(mesh.next_halfedge_handle(h0)).idx())];
					if (a < 0 || b < 0 || c < 0)
						continue;
					if (a == b || b == c || a == c) {
						++collapsed;
						continue;
					}
					nf.push_back({a, b, c});
				}
				mesh.clear();
				std::vector<PeriodicTriMesh::VertexHandle> wv;
				wv.reserve(keepPos.size());
				for (const auto &pv : keepPos)
					wv.push_back(mesh.add_vertex(DefaultTriMesh::Point(
						static_cast<float>(pv[0]), static_cast<float>(pv[1]),
						static_cast<float>(pv[2]))));
				int dropped = 0;
				for (const auto &t : nf) {
					auto fh = mesh.add_face(wv[static_cast<std::size_t>(t[0])],
										   wv[static_cast<std::size_t>(t[1])],
										   wv[static_cast<std::size_t>(t[2])]);
					if (!fh.is_valid()) {
						fh = mesh.add_face(wv[static_cast<std::size_t>(t[0])],
										   wv[static_cast<std::size_t>(t[2])],
										   wv[static_cast<std::size_t>(t[1])]);
					}
					if (!fh.is_valid())
						++dropped;
				}
				std::cerr << "[sym] wrap-weld: " << mesh.n_vertices() << " v, "
						  << mesh.n_faces() << " f, mergedGroups=" << (keepPos.size() < newId.size() ? 1 : 0)
						  << " collapsed=" << collapsed << " dropped=" << dropped << "\n";
			}
			// Guard: a rebuild that emitted a cell-spanning sliver (wrapped edge longer
			// than maxFrac * minPeriod) is unusable. Aborting the run there loses the
			// whole case, so go back to the mesh the iteration started from and skip
			// this iteration (that round's surgery/remesh is dropped).
			if (std::getenv("XTPMS_REBUILD_REVERT") != nullptr) {
				if (!PeriodicTriMesh::validateEuclideanEdgesOrDump(
						mesh, iterSnapshot, "rebuild_iter" + std::to_string(iter), dumpDir,
						maxFrac)) {
					std::cerr << "[sym] rebuild long-edge at iter " << iter
							  << " — revert to iteration start, skip\n";
					mesh = iterSnapshot;
					refreshInheritedLocks();
					conv.objHistory.clear();
					conv.stepHistory.clear();
					continue;
				}
			}
			int bnd = 0;
			for (auto eh : mesh.edges())
				if (mesh.is_boundary(eh))
					++bnd;
			int chi1 = meshChi(mesh);
			// Rebuild residue: in-plane flaps and stray micro-components make the
			// orbited cell slightly wrong (chi up by 2 per flap, a handful of boundary
			// edges). Drop components that carry a negligible share of the area, then
			// accept the topology the rebuild produced. Surgery that excises a handle
			// legitimately raises chi by 2 (chi = 2-2g); such a change is accepted only
			// while surgery is active and never by more than two handles per step.
			if (bnd == 0) {
				auto cellArea = [](const PeriodicTriMesh& m) {
					double a = 0.0;
					for (auto fh : m.faces()) {
						auto h0 = m.halfedge_handle(fh);
						const auto p0 = toEig(m.point(m.from_vertex_handle(h0)));
						const auto p1 = toEig(m.point(m.to_vertex_handle(h0)));
						const auto p2 = toEig(m.point(m.to_vertex_handle(m.next_halfedge_handle(h0))));
						a += 0.5 * (p1 - p0).cross(p2 - p0).norm();
					}
					return a;
				};
				const double aBefore = cellArea(mesh);
				PeriodicTriMesh pruned = mesh;
				const int nRemoved = pruned.keepLargestComponent();
				if (nRemoved > 0) {
					pruned.garbage_collection();
					const double aAfter = cellArea(pruned);
					const double frac = aBefore > 0.0 ? (aBefore - aAfter) / aBefore : 1.0;
					// Emit can leave closed needle shells (8 vertices, 12 faces) that span
					// the whole cell after the pe pairing pins both ends; their total area
					// reaches ~1% of the cell, which the plain 0.1% area gate rejects even
					// though they are pure residue. Accept when the removed components are
					// few faces and a small area share.
					const long removedFaces = static_cast<long>(mesh.n_faces()) -
											  static_cast<long>(pruned.n_faces());
					// Residue shells are tiny closed components (12 faces, 8 vertices);
					// judge them per component, not by their total area share, since a
					// rebuild can emit dozens of them (3-4% of the cell area).
					const double facesPerComp = nRemoved > 0 ? double(removedFaces) / double(nRemoved) : 1e9;
					const bool residue = removedFaces > 0 && facesPerComp <= 16.0 && frac <= 5e-2;
					if (pruned.n_faces() > 0 && (frac <= 1e-3 || residue)) {
						const int chiPruned = meshChi(pruned);
						// Adopt only when pruning does not break the topology check: residue
						// shells can cancel real handles so chi already equals chi0, and dropping
						// them then flips chi away from chi0 for no reason.
						const bool topologyAlreadyRight = (chi0 != 0 && chi1 == chi0);
						const bool pruneFixes = (chi0 == 0 || chiPruned == chi0);
						if (!topologyAlreadyRight || pruneFixes) {
							mesh = pruned;
							chi1 = chiPruned;
						}
						std::cerr << "[sym] dropped " << nRemoved << " negligible component(s) ("
								  << 100.0 * frac << "% of area, " << aAfter << "/" << aBefore
								  << ") at iter " << iter << "; chi=" << chi1 << "\n";
					}
				}
			}
			if (mesh.n_faces() > 0 && bnd == 0 && chi0 != 0 && chi1 > chi0 &&
				(chi1 - chi0) <= 4 &&
				opts.enableSurgery && iter >= opts.surgeryStartIter) {
				std::cerr << "[sym] surgery lowered genus at iter " << iter << ": chi " << chi0
						  << " -> " << chi1 << " (accepted)\n";
				chi0 = chi1;
			}
			if (mesh.n_faces() == 0 || bnd > 0 || (chi0 != 0 && chi1 != chi0)) {
				std::cerr << "[tailorADC] sym.rebuild left bnd=" << bnd << " chi=" << chi1
						  << " (was " << chi0 << ") at iter " << iter
						  << " preRebuildMirrorCross=" << crossBefore << "\n";
				// Dump the FAILED rebuilt cell (not the pre-rebuild one) so the open
				// seam can be inspected offline: every boundary edge with endpoints.
				if (const char *fd = std::getenv("XTPMS_DUMP_FAILED_REBUILD")) {
					const std::string tag = std::string(fd) + "/failed_rebuild_iter" +
											std::to_string(iter);
					std::ofstream ofs(tag + ".obj");
					ofs << std::setprecision(17);
					for (auto vh : mesh.vertices()) {
						const auto p = toEig(mesh.point(vh));
						ofs << "v " << p[0] << " " << p[1] << " " << p[2] << "\n";
					}
					for (auto fh : mesh.faces()) {
						ofs << "f";
						for (auto vh : mesh.fv_range(fh))
							ofs << " " << (vh.idx() + 1);
						ofs << "\n";
					}
					std::ofstream efs(tag + "_bnd.txt");
					efs << std::setprecision(17);
					efs << "# va vb ax ay az bx by bz  (boundary edges of the failed rebuild)\n";
					for (auto eh : mesh.edges()) {
						if (!mesh.is_boundary(eh))
							continue;
						auto h0 = mesh.halfedge_handle(eh, 0);
						auto va = mesh.from_vertex_handle(h0);
						auto vb = mesh.to_vertex_handle(h0);
						const auto a = toEig(mesh.point(va));
						const auto b = toEig(mesh.point(vb));
						efs << va.idx() << " " << vb.idx() << " " << a[0] << " " << a[1] << " "
							<< a[2] << " " << b[0] << " " << b[1] << " " << b[2] << "\n";
					}
					std::cerr << "[tailorADC] dumped failed rebuild -> " << tag << ".obj\n";
				}
				// Dump the pre-rebuild (post-remesh) mesh and classify failing features.
				// Crossing test is wrap-aware (same as countOrthoMirrorCrossEdges) so
				// period-seam edges 0↔L are not false-positive "periodic-slot" marks.
				if (!dumpDir.empty()) {
					const std::string base =
						dumpDir + "/rollback_iter" + std::to_string(iter) + "_prerebuild";
					preRebuild.saveUnitCell(base + ".obj", /*split=*/false);
					{
						std::ofstream lk(base + "_locks.txt");
						lk << "# SymPlaneLock per vertex (nv=" << preRebuildLocks.size()
						   << ") bitlayout=Cx/Cy/Cz/Px/Py/Pz/... matching PeriodicRemesh.h\n";
						for (SymPlaneLock L : preRebuildLocks)
							lk << static_cast<unsigned>(L) << "\n";
					}
					if (rebuildStats.domainFaces > 0)
						rebuildStats.domainMesh.saveUnitCell(base + "_domain.obj",
															 /*split=*/false);
					const Eigen::Vector3d c = toEig(preRebuild.halfPeriod());
					const Eigen::Vector3d period = 2.0 * c;
					constexpr double eps = 1e-5;
					std::ofstream mk(base + "_marks.txt");
					mk << "# iter=" << iter << " bnd=" << bnd << " chi=" << chi1
					   << " mirrorCross=" << crossBefore
					   << " domainFaces=" << rebuildStats.domainFaces
					   << " rejected=" << rebuildStats.rejected << "\n";
					int nMicro = 0, nCross = 0, nCorner = 0, nPeriod = 0;
					std::set<int> badFaces, badVerts;
					for (auto eh : preRebuild.edges()) {
						auto he = preRebuild.halfedge_handle(eh, 0);
						auto va = preRebuild.from_vertex_handle(he);
						auto vb = preRebuild.to_vertex_handle(he);
						const Eigen::Vector3d a = toEig(preRebuild.point(va));
						const Eigen::Vector3d bRaw = toEig(preRebuild.point(vb));
						const Eigen::Vector3d bw =
							a + toEig(preRebuild.wrapVector(toOM(bRaw) - toOM(a)));
						for (int ax = 0; ax < 3; ++ax) {
							const double da = a[ax] - c[ax], db = bw[ax] - c[ax];
							if (std::abs(da) <= eps || std::abs(db) <= eps)
								continue;
							if (da * db >= 0.0)
								continue;
							const double t = da / (da - db);
							const bool nearEnd = (t <= 0.05 || t >= 0.95);
							int nPlanesA = 0, nPlanesB = 0;
							bool periodA = false, periodB = false;
							for (int o = 0; o < 3; ++o) {
								if (std::abs(a[o] - c[o]) <= 10 * eps)
									++nPlanesA;
								if (std::abs(bw[o] - c[o]) <= 10 * eps)
									++nPlanesB;
								if (std::abs(a[o]) <= 10 * eps ||
									std::abs(a[o] - period[o]) <= 10 * eps)
									periodA = true;
								if (std::abs(bRaw[o]) <= 10 * eps ||
									std::abs(bRaw[o] - period[o]) <= 10 * eps)
									periodB = true;
							}
							const char* kind = "crossing";
							if (nearEnd) {
								kind = "micro-cap";
								++nMicro;
							} else if (nPlanesA >= 2 || nPlanesB >= 2) {
								kind = "corner";
								++nCorner;
							} else if (periodA || periodB) {
								kind = "periodic-slot";
								++nPeriod;
							} else {
								++nCross;
							}
							badVerts.insert(va.idx());
							badVerts.insert(vb.idx());
							for (int s = 0; s < 2; ++s) {
								auto h = preRebuild.halfedge_handle(eh, s);
								if (preRebuild.is_boundary(h))
									continue;
								badFaces.insert(preRebuild.face_handle(h).idx());
							}
							mk << "edge " << eh.idx() << " axis=" << ax << " t=" << t << " " << kind
							   << " v=" << va.idx() << "," << vb.idx() << "\n";
						}
					}
					mk << "# summary micro-cap=" << nMicro << " crossing=" << nCross
					   << " corner=" << nCorner << " periodic-slot=" << nPeriod
					   << " badFaces=" << badFaces.size() << " badVerts=" << badVerts.size()
					   << "\n";
					for (int fi : badFaces)
						mk << "face " << fi << "\n";
					for (int vi : badVerts)
						mk << "vert " << vi << "\n";
					std::cerr << "[tailorADC] dumped " << base << ".obj marks: micro=" << nMicro
							  << " cross=" << nCross << " corner=" << nCorner
							  << " period=" << nPeriod << "\n";
				}
				// Reject an open/wrong-topology rebuild. This is not an AAC-hide cooldown:
				// the cell is not a closed periodic surface. Roll back remesh/surgery and
				// rebuild the pre-iter symmetric mesh so the solve still sees a valid torus.
				if (symSoftFail) {
					std::cerr << "[sym] rebuild unusable (bnd=" << bnd << " chi=" << chi1
							  << ") at iter " << iter << " — pause symmetry (plain remesh)\n";
					mesh = preRebuild;
					symPaused = true;
					refreshInheritedLocks();
					goto rebuildDone;
				}
				mesh = beforeRemesh;
				symmetrizeMesh(mesh, sym);
				refreshInheritedLocks();
				bnd = 0;
				for (auto eh : mesh.edges())
					if (mesh.is_boundary(eh))
						++bnd;
				if (bnd > 0 || meshChi(mesh) != chi0) {
					// When remesh was skipped, beforeRemesh == post-step mesh that already
					// fails rebuild — retrying is a no-op. Fall back to lastGoodSymmetric.
					if (restoreLastGoodSymmetric("rebuild-fail", iter)) {
						conv.objHistory.clear();
						conv.stepHistory.clear();
						continue;
					}
					std::cerr << "tailorADC cannot restore closed symmetric cell at iter "
							  << iter << " — revert to iteration start, skip\n";
					mesh = iterSnapshot;
					refreshInheritedLocks();
					conv.objHistory.clear();
					conv.stepHistory.clear();
					continue;
				}
				std::cerr << "[tailorADC] restored pre-remesh/surgery cell after failed rebuild\n";
				if (sym.enabled) {
					lastGoodSymmetric = mesh;
					haveLastGood = true;
				}
				rebuildDone:;
			} else {
				if (sym.enabled) {
					lastGoodSymmetric = mesh;
					haveLastGood = true;
				}
				if (doRemesh) {
					std::cerr << "[tailorADC] remesh+rebuild ok iter=" << iter
							  << " preRebuildMirrorCross=" << crossBefore << "\n";
				}
				if (!checkComponents("rebuild", iter))
					break;
			}
			} // else !assertStraddle
		} else if (sym.enabled && symPaused && symSoftFail) {
			// Retry the rebuild on a scratch copy; accept as soon as the relaxed cell
			// closes under the mirror group again.
			PeriodicTriMesh trial = mesh;
			SymRebuildStats trialStats;
			symmetrizeMesh(trial, sym, &trialStats, nullptr);
			int bndT = 0;
			for (auto eh : trial.edges())
				if (trial.is_boundary(eh))
					++bndT;
			const int chiT = meshChi(trial);
			const bool okT = trial.n_faces() > 0 && bndT == 0 && (chi0 == 0 || chiT == chi0);
			std::cerr << "[sym] paused-rebuild try iter=" << iter << " nf=" << trial.n_faces()
					  << " bnd=" << bndT << " chi=" << chiT
					  << (okT ? " ACCEPT" : " keep-plain") << "\n";
			if (okT) {
				mesh = trial;
				refreshInheritedLocks();
				lastGoodSymmetric = mesh;
				haveLastGood = true;
				symPaused = false;
			} else {
				refreshInheritedLocks();
			}
		}

		// [2.5] sanity check after surgery/remesh
		// At iter=0, do not check nf upper limit; accept high-density initial seed
		{
			int nfLimit = (iter == 0) ? -1 : opts.nfLimit;
			auto err = meshSanityCheck("after remesh", nfLimit);
			if (!err.empty()) {
				std::cerr << "tailorADC sanity: " << err << " at iter " << iter
						  << " — revert to iteration start, skip (pause symmetry)\n";
				mesh = iterSnapshot;
				symPaused = true;
				refreshInheritedLocks();
				conv.objHistory.clear();
				conv.stepHistory.clear();
				continue;
			}
		}

		// Optional every-iter dump (obj + locks) for pe-face twin provenance.
		if (!dumpDir.empty() && std::getenv("XTPMS_DUMP_EVERY_ITER") != nullptr) {
			const std::string base = dumpDir + "/every_iter_" + std::to_string(iter);
			mesh.saveUnitCell(base + ".obj", /*split=*/false);
			std::ofstream lk(base + "_locks.txt");
			lk << "# SymPlaneLock nv=" << remeshOpts.inheritedSymLocks.size()
			   << " iter=" << iter << "\n";
			for (SymPlaneLock L : remeshOpts.inheritedSymLocks)
				lk << static_cast<unsigned>(L) << "\n";
		}

		// [3] save intermediate
		if (!opts.outputDir.empty() && iter % opts.saveInterval == 0) {
			mesh.saveUnitCell(opts.outputDir + "/iter_" + std::to_string(iter) + ".obj");
		}

		// [4] geometry
		auto geom = computeVertexGeometry(mesh);
		const int nv = static_cast<int>(mesh.n_vertices());

		// [4.5] optional mean-curvature dump (after remesh; H already / 1-ring area)
		if (opts.logMeanCurvatureInterval > 0 && iter % opts.logMeanCurvatureInterval == 0) {
			const std::string hDir = !opts.outputDir.empty() ? opts.outputDir : ".";
			const std::string path = hDir + "/mean_curvature_" + std::to_string(iter) + ".txt";
			std::ofstream out(path);
			if (!out) {
				std::cerr << "[tailorADC] failed to write " << path << "\n";
			} else {
				out << std::setprecision(17);
				for (int i = 0; i < nv; ++i)
					out << geom.vrings[static_cast<std::size_t>(i)].H << "\n";
				std::cout << "[tailorADC] wrote " << path << " (nv=" << nv << ")\n";
			}
		}

		// [5] solve ADC
		Eigen::MatrixX3d ulist;
		Eigen::Matrix3d kA = solveAsymptoticConductivity(mesh, geom, ulist);

		// [5.5] check for NaN / failed factorization (solver returns Zero) in solution
		auto apacInRange = [&](double v, const Eigen::Matrix3d& ka) {
			if (opts.customObjective ||
				(opts.objectiveType != "apac" && opts.objectiveType != "trace"))
				return true;
			if (!(v > 0.0 && v <= 1.0))
				return false;
			for (int i = 0; i < 3; ++i)
				if (!(ka(i, i) > 0.0 && ka(i, i) <= 1.0))
					return false;
			return true;
		};

		if (kA.hasNaN() || ulist.hasNaN() || kA.isZero(0.0)) {
			std::cerr << "tailorADC: ADC solve failed at iter " << iter << "\n";
			// Coarse/ill-conditioned mesh after remesh — do not kill the run; restore a
			// known-good cell and continue (safety net). Root fix is remesh target / FD.
			if (restoreLastGoodSymmetric("adc-fail", iter) || haveBest) {
				if (!haveLastGood && haveBest)
					mesh = bestMesh;
				conv.objHistory.clear();
				conv.stepHistory.clear();
				continue;
			}
			if (symSoftFail) {
				// No closed symmetric cell to fall back on: drop this iteration
				// (surgery/remesh/step) and carry on from the iteration-start mesh.
				std::cerr << "[tailorADC] adc-fail: revert to iteration start, skip\n";
				mesh = iterSnapshot;
				refreshInheritedLocks();
				conv.objHistory.clear();
				conv.stepHistory.clear();
				continue;
			}
			restoreBest();
			break;
		}

		// [6] objective
		ADCObjective obj = evalObj(kA);
		if (!std::isfinite(obj.value)) {
			std::cerr << "tailorADC abort: non-finite objective (" << obj.value << ") at iter "
					  << iter << "\n";
			restoreBest();
			break;
		}
		if (!apacInRange(obj.value, kA)) {
			// Surface the cut/rebuild bug: do not hide with snapshot/cooldown.
			std::cerr << "tailorADC: out-of-range apac obj=" << obj.value << " at iter " << iter
					  << " (mesh kept for diagnosis)\n";
		}
		saveBest(obj.value, kA);

		// [7] sensitivity
		auto sens = computeSensitivity(mesh, geom, ulist);

		// [8] gradient (consistent with minsurf: first divide by vertex area, then divide by As)
		double As = geom.vertexAreas.sum();
		// Divide by vertex area (from area density to per-vertex value)
		for (int i = 0; i < nv; ++i) {
			double ai = geom.vertexAreas[i];
			if (ai > 1e-15) {
				sens.vSens.row(i) /= ai;
				sens.aSens[i] /= ai;
			}
		}
		auto kAv = toVoigt(kA);
		kAv.tail<3>() /= 2.0;
		Eigen::VectorXd dfdvn =
			(sens.vSens / As - sens.aSens * kAv.transpose() / As) * (-obj.gradient);

		// [9] preconditioned descent direction
		// --precondition is the Laplace weight c in G = A - c L (larger → smoother).
		const double c = std::clamp(opts.preconditionStrength, 0.0, 20.0);
		auto L = assembleLaplacian(mesh, geom.cotWeights);
		Eigen::SparseMatrix<double> G = -c * L;
		for (int i = 0; i < nv; ++i)
			G.coeffRef(i, i) += geom.vertexAreas[i];

		Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> precSolver(G);
		double fweight = c + 1.0;
		Eigen::VectorXd dn =
			-precSolver.solve(geom.vertexAreas.cwiseProduct(fweight * dfdvn).eval());

		// Sanity check: clamp dn to prevent numerical explosion
		if (dn.hasNaN() || !dn.allFinite()) {
			std::cerr << "tailorADC abort: NaN/Inf in preconditioned gradient at iter " << iter
					  << "\n";
			restoreBest();
			break;
		}
		// Compute average edge length once per iteration (used for dn clamping)
		double avgEdgeLen = 0;
		{
			int nEdges = 0;
			for (auto e_it = mesh.edges_begin(); e_it != mesh.edges_end(); ++e_it) {
				avgEdgeLen += mesh.calc_edge_length(*e_it);
				++nEdges;
			}
			avgEdgeLen = (nEdges > 0) ? avgEdgeLen / nEdges : 0.1;
			double dnMax = 2.0 * avgEdgeLen;
			for (int i = 0; i < nv; ++i) {
				if (std::abs(dn[i]) > dnMax)
					dn[i] = (dn[i] > 0 ? dnMax : -dnMax);
			}
		}

		// [10] Build per-vertex displacement: ADC gradient (normal) + mean curvature flow
		std::vector<Eigen::Vector3d> stepVec(static_cast<std::size_t>(nv), Eigen::Vector3d::Zero());
		double maxMcf = 0;
		for (int i = 0; i < nv; ++i) {
			stepVec[static_cast<std::size_t>(i)] =
				dn[i] * geom.vertexNormals[static_cast<std::size_t>(i)];
			if (opts.mcfWeight > 0) {
				Eigen::Vector3d mcf = opts.mcfWeight * geom.vrings[static_cast<std::size_t>(i)].Lx;
				double mcfNorm = mcf.norm();
				maxMcf = std::max(maxMcf, mcfNorm);
				if (mcfNorm > 1.0)
					mcf *= 1.0 / mcfNorm;
				stepVec[static_cast<std::size_t>(i)] += mcf;
			}
		}

		// [10.5] symmetry: aggregate the step onto the domain, expand it back
		if (sym.enabled && !symPaused) {
			double maxNrmBefore = sym.maxTaggedStepNormal(stepVec);
			projectSymmetricField(stepVec, sym);
			double maxNrmAfter = sym.maxTaggedStepNormal(stepVec);
			if (logPlaneDrift) {
				std::cerr << std::setprecision(10) << "[planeDrift] iter=" << iter
						  << " step_normal before_proj=" << maxNrmBefore
						  << " after_proj=" << maxNrmAfter << "\n";
			}
		}

		// maximal unflip step
		double tbar = conv.estimateNextStep(opts.maxStep);
		double step = tbar;
		// maximal unflip step: per-face search, cos(60°) threshold
		const double cosThres = 0.5; // cos(60°)
		for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
			double faceStep = step;
			int fidx[3];
			getFaceVertexIdx(mesh, *fit, fidx);
			Eigen::Vector3d oldE1 =
				toEig(mesh.wrapVector(mesh.point(VH(fidx[1])) - mesh.point(VH(fidx[0]))));
			Eigen::Vector3d oldE2 =
				toEig(mesh.wrapVector(mesh.point(VH(fidx[2])) - mesh.point(VH(fidx[0]))));
			Eigen::Vector3d oldN = oldE1.cross(oldE2);
			double oldLen = oldN.norm();
			if (oldLen < 1e-20)
				continue;
			oldN /= oldLen;
			while (faceStep > 1e-10) {
				Eigen::Vector3d np0 = toEig(mesh.point(VH(fidx[0]))) +
									  faceStep * stepVec[static_cast<std::size_t>(fidx[0])];
				Eigen::Vector3d np1 = toEig(mesh.point(VH(fidx[1]))) +
									  faceStep * stepVec[static_cast<std::size_t>(fidx[1])];
				Eigen::Vector3d np2 = toEig(mesh.point(VH(fidx[2]))) +
									  faceStep * stepVec[static_cast<std::size_t>(fidx[2])];
				Eigen::Vector3d newE1 = toEig(mesh.wrapVector(toOM(np1) - toOM(np0)));
				Eigen::Vector3d newE2 = toEig(mesh.wrapVector(toOM(np2) - toOM(np0)));
				Eigen::Vector3d newN = newE1.cross(newE2);
				double newLen = newN.norm();
				if (newLen > 1e-20 && newN.dot(oldN) / newLen > cosThres) {
					break;
				}
				faceStep *= 0.7;
			}
			step = std::min(step, faceStep);
		}

		// [11] Backtracking line search: try step sizes, solve ADC, check if objective improves
		{
			// Save current vertex positions
			std::vector<Vec3d> savedPos(static_cast<std::size_t>(nv));
			for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it)
				savedPos[static_cast<std::size_t>((*v_it).idx())] = mesh.point(*v_it);

			PeriodicTriMesh beforeStep = mesh;
			for (int ls = 0; ls < 15; ++ls) {
				// Trial displacement
				for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
					VH vh = *v_it;
					Eigen::Vector3d p = toEig(savedPos[static_cast<std::size_t>(vh.idx())]);
					p += step * stepVec[static_cast<std::size_t>(vh.idx())];
					mesh.set_point(vh, toOM(p));
				}
				// Evaluate objective
				auto trialGeom = computeVertexGeometry(mesh);
				Eigen::MatrixX3d trialU;
				Eigen::Matrix3d trialKA = solveAsymptoticConductivity(mesh, trialGeom, trialU);
				ADCObjective trialObj = evalObj(trialKA);

				if (std::isfinite(trialObj.value) && trialObj.value > obj.value &&
					apacInRange(trialObj.value, trialKA) && !trialKA.hasNaN() &&
					!trialKA.isZero(0.0)) {
					// Accept this step size
					break;
				}
				// Restore and reduce step size
				for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it)
					mesh.set_point(*v_it, savedPos[static_cast<std::size_t>((*v_it).idx())]);
				if (ls >= 10)
					break; // give up, keep original positions
				step *= 0.7;
			}
			logDrift("after_step_raw", iter);
			// Plane-tagged verts must stay exactly on their mirrors/period/diagonals. project()
			// zeros the step's normal component, but float set_point and any residual still
			// let them drift; write the exact plane coordinates from the last rebuild tags.
			if (sym.enabled && !symPaused)
				constrainSymmetricPlanes(mesh, sym);
			// Eighth: verts must not cross symmetry planes (unfolded step). Locked: other-axis
			// pe/mi; free: any pe{0,L}/mi{c}. Refuse keeps old b — no snap onto the cut.
			if (sym.enabled && !symPaused && remeshOpts.orthoSymMode == 0 &&
				remeshOpts.inheritedSymLocks.size() == mesh.n_vertices()) {
				const Eigen::Vector3d period = 2.0 * toEig(mesh.halfPeriod());
				int nRefuse = 0, nRefuseFree = 0, nRefuseLocked = 0;
				for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
					VH vh = *v_it;
					const std::size_t i = static_cast<std::size_t>(vh.idx());
					const SymPlaneLock L = remeshOpts.inheritedSymLocks[i];
					Eigen::Vector3d p0 = toEig(beforeStep.point(vh));
					Eigen::Vector3d p1 = toEig(mesh.point(vh));
					if (refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true)) {
						mesh.set_point(vh, toOM(p1));
						++nRefuse;
						if (L)
							++nRefuseLocked;
						else
							++nRefuseFree;
					}
				}
				if (nRefuse > 0)
					std::cerr << "[sym] plane-no-cross refuse=" << nRefuse
							  << " free=" << nRefuseFree << " locked=" << nRefuseLocked
							  << " iter=" << iter << "\n";
			}
			logDrift("after_step_constrain", iter);
			if (!PeriodicTriMesh::validateEuclideanEdgesOrDump(
					mesh, beforeStep, "step_iter" + std::to_string(iter), dumpDir, maxFrac)) {
				std::cerr << "tailorADC: excessive Euclidean edge after displacement at iter "
						  << iter << " — reject step\n";
				mesh = beforeStep;
				if (sym.enabled && !symPaused)
					constrainSymmetricPlanes(mesh, sym);
				conv.objHistory.clear();
				conv.stepHistory.clear();
				// Keep going; pathological coarse meshes (inflated remesh target) used to abort.
				continue;
			}
			logDrift("after_periodShift", iter);
			if (!checkComponents("step", iter))
				break;
		}

		// [11.5] post-displacement sanity check (iter=0 has no nf limit; accept high-density
		// initial mesh)
		{
			int nfLim = (iter == 0) ? -1 : opts.nfLimit;
			auto err = meshSanityCheck("after displacement", nfLim);
			if (!err.empty()) {
				std::cerr << "tailorADC abort: " << err << " at iter " << iter << "\n";
				restoreBest();
				break;
			}
		}

		// Displacement statistics (maxMcf already computed in step [10])
		double maxDisp = 0, maxDn = dn.cwiseAbs().maxCoeff();
		for (int i = 0; i < nv; ++i)
			maxDisp = std::max(maxDisp, step * stepVec[static_cast<std::size_t>(i)].norm());
		int nf = static_cast<int>(mesh.n_faces());
		int ne = static_cast<int>(mesh.n_edges());
		int chi = nv - ne + nf;
		double genus = chi != 0 ? (2.0 - chi) / 2.0 : 0.0;
		std::cout << "iter=" << iter << " obj=" << obj.value << " step=" << step
				  << " kA_trace=" << kA.trace() << " nv=" << nv << " nf=" << nf << " χ=" << chi
				  << " g=" << genus << " maxDisp=" << maxDisp << " maxDn=" << maxDn
				  << " maxMcf=" << maxMcf << "\n";

		if (opts.logHistory && !opts.outputDir.empty()) {
			double sumA = 0.0, sumAbsH = 0.0;
			for (int i = 0; i < nv; ++i) {
				const double A = geom.vertexAreas[i];
				if (!(A > 0.0))
					continue;
				sumA += A;
				sumAbsH += A * std::abs(geom.vrings[static_cast<std::size_t>(i)].H);
			}
			const double meanAbsH = sumA > 0.0 ? sumAbsH / sumA : 0.0;
			const double aac = kA.trace() / 3.0;
			const std::string histPath = opts.outputDir + "/history.csv";
			const bool fresh = iter == 0 || !std::filesystem::exists(histPath);
			std::ofstream hist(histPath, fresh ? std::ios::trunc : std::ios::app);
			if (hist) {
				if (fresh)
					hist << "iter,obj,aac,meanAbsH\n";
				hist << iter << "," << std::setprecision(17) << obj.value << "," << aac << ","
					 << meanAbsH << "\n";
			}
		}

		// [12] convergence
		if (conv(obj.value, step)) {
			std::cout << "tailorADC converged at iter " << iter << "\n";
			break;
		}
	}

	// Prefer the best accepted mesh (remesh can regress the last iterate), unless we
	// aborted on a component split — keep the diagnostic mesh.
	if (!abortedSplit)
		restoreBest();

	// save final
	if (!opts.outputDir.empty()) {
		mesh.saveUnitCell(opts.outputDir + "/final.obj");
	}
}

namespace {

double wrappedMeshVolume(const PeriodicTriMesh& mesh) {
	double vol = 0.0;
	for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
		int fidx[3];
		getFaceVertexIdx(mesh, *fit, fidx);
		Eigen::Vector3d p0 = toEig(mesh.point(VH(fidx[0])));
		Eigen::Vector3d b =
			toEig(mesh.wrapVector(mesh.point(VH(fidx[1])) - mesh.point(VH(fidx[0]))));
		Eigen::Vector3d c =
			toEig(mesh.wrapVector(mesh.point(VH(fidx[2])) - mesh.point(VH(fidx[0]))));
		vol += p0.dot(b.cross(c)) / 6.0;
	}
	return vol;
}

} // namespace

// Enclosed volume of a periodic (torus) surface.  The wrapped divergence sum
// (wrappedMeshVolume) is NOT the enclosed volume once the surface winds around the
// torus: with the same coordinates div(x/3)=1 only inside a chart, so the
// difference of the two sides lands in the cut faces,  V = V_wrap + 2/3 * sum_i A_i,
// where A_i is the physical area of the solid cross-section on the face x_i = 0
// (a single periodic tube gives V_wrap = 2/3 of the true volume).  A_i is the
// shoelace sum of the curve where the surface cuts that plane.
namespace {
double cutSectionAreaAbs(const PeriodicTriMesh& mesh, int axis, double L) {
	if (L <= 1e-14)
		return 0.0;
	const int i = (axis + 1) % 3;
	const int j = (axis + 2) % 3;
	auto wrapped = [&](const Vec3d& p) {
		double d = static_cast<double>(p[axis]);
		d -= L * std::round(d / L);
		return d;
	};
	std::vector<std::array<Eigen::Vector3d, 2>> segs;
	std::vector<double> dv(3);
	for (auto fit = mesh.faces_begin(); fit != mesh.faces_end(); ++fit) {
		int fidx[3];
		getFaceVertexIdx(mesh, *fit, fidx);
		int pos = 0, neg = 0;
		for (int k = 0; k < 3; ++k) {
			dv[k] = wrapped(mesh.point(VH(fidx[k])));
			if (dv[k] > 0)
				++pos;
			else
				++neg;
		}
		if (pos == 0 || neg == 0)
			continue;
		Eigen::Vector3d pts[3];
		int np = 0;
		for (int k = 0; k < 3 && np < 2; ++k) {
			const int k2 = (k + 1) % 3;
			if ((dv[k] > 0) == (dv[k2] > 0))
				continue;
			const double t = dv[k] / (dv[k] - dv[k2]);
			Eigen::Vector3d pa = toEig(mesh.point(VH(fidx[k])));
			Eigen::Vector3d pb = toEig(mesh.point(VH(fidx[k2])));
			Eigen::Vector3d d = pb - pa;
			for (int c = 0; c < 3; ++c) {
				const double Lc = (c == axis) ? L : L;
				d[c] -= Lc * std::round(d[c] / Lc);
			}
			pts[np++] = pa + t * d;
		}
		if (np == 2)
			segs.push_back({pts[0], pts[1]});
	}
	if (segs.empty())
		return 0.0;
	if (std::getenv("XTPMS_MCFVOL_DEBUG")) {
		double lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9};
		for (const auto& s : segs)
			for (int k = 0; k < 3; ++k) {
				lo[k] = std::min(lo[k], s[0][k]);
				hi[k] = std::max(hi[k], s[0][k]);
			}
		std::cout << "[cut] axis=" << axis << " nsegs=" << segs.size() << " bboxp0=";
		for (int k = 0; k < 3; ++k)
			std::cout << "[" << lo[k] << "," << hi[k] << "]";
		std::cout << std::endl;
	}
	Eigen::Vector3d c = Eigen::Vector3d::Zero();
	for (const auto& s : segs)
		c += s[0];
	c /= static_cast<double>(segs.size());
	double sum = 0.0;
	for (const auto& s : segs) {
		Eigen::Vector3d q0 = s[0] - c, q1 = s[1] - c;
		for (int k = 0; k < 3; ++k) {
			if (k == axis)
				continue;
			q0[k] -= L * std::round(q0[k] / L);
			q1[k] -= L * std::round(q1[k] / L);
		}
		sum += q0[i] * q1[j] - q0[j] * q1[i];
	}
	return std::abs(0.5 * sum);
}
} // namespace

double enclosedVolume(const PeriodicTriMesh& mesh) {
	const double vw = wrappedMeshVolume(mesh);
	double a = 0.0;
	const Vec3d hp = mesh.halfPeriod();
	const double L = 2.0 * static_cast<double>(hp[0]);
	const double Lx = 2.0 * static_cast<double>(hp[0]);
	const double Ly = 2.0 * static_cast<double>(hp[1]);
	const double Lz = 2.0 * static_cast<double>(hp[2]);
	a += cutSectionAreaAbs(mesh, 0, Lx);
	a += cutSectionAreaAbs(mesh, 1, Ly);
	a += cutSectionAreaAbs(mesh, 2, Lz);
	(void)L;
	return std::abs(vw) + (2.0 / 3.0) * a;
}

void runMcfVolumeTPMS(PeriodicTriMesh& mesh, const McfVolumeOptions& opts) {
	RemeshOptions remeshOpts = opts.remeshOpts;
	if (opts.enableRemesh && remeshOpts.targetLength < 0)
		remeshOpts = defaultRemeshOptions(mesh, opts.remeshOpts.targetLengthScale);
	if (opts.remeshOpts.adaptiveEps != 1.0)
		remeshOpts.adaptiveEps = opts.remeshOpts.adaptiveEps;
	remeshOpts.symmetry = opts.remeshOpts.symmetry;
	applyRemeshSymmetryFlags(remeshOpts);

	SymmetryMaps sym;
	configureSymmetryMaps(sym, remeshOpts.symmetry);
	auto retagMcfLocksFromCoords = [&](PeriodicTriMesh& m) {
		remeshOpts.inheritedSymLocks.clear();
		if (!sym.enabled)
			return;
		remeshOpts.inheritedSymLocks = retagSymPlaneLocksFromCoords(
			m, remeshOpts.orthoSymMode, remeshOpts.symPlaneTagEps);
	};
	auto refreshMcfLocks = [&]() { retagMcfLocksFromCoords(mesh); };
	if (sym.enabled) {
		const std::vector<std::uint16_t>* lockPtr = nullptr;
		if (remeshOpts.inheritedSymLocks.size() == mesh.n_vertices())
			lockPtr = &remeshOpts.inheritedSymLocks;
		symmetrizeMesh(mesh, sym, nullptr, lockPtr);
		int bnd = 0;
		for (auto eh : mesh.edges())
			if (mesh.is_boundary(eh))
				++bnd;
		if (bnd > 0) {
			std::cerr << "runMcfVolumeTPMS abort: initial symmetrize left bnd=" << bnd << "\n";
			return;
		}
		refreshMcfLocks();
	}

	double volTarget = opts.volumeTarget;
	if (!std::isfinite(volTarget))
		volTarget = enclosedVolume(mesh);
	{
		const Vec3d hpd = mesh.halfPeriod();
		std::cout << "[mcfvol] hp=" << hpd[0] << "," << hpd[1] << "," << hpd[2]
				  << " Vwrap=" << wrappedMeshVolume(mesh) << " A="
				  << cutSectionAreaAbs(mesh, 0, 2.0 * hpd[0]) << ","
				  << cutSectionAreaAbs(mesh, 1, 2.0 * hpd[1]) << ","
				  << cutSectionAreaAbs(mesh, 2, 2.0 * hpd[2]) << " V=" << volTarget
				  << std::endl;
	}

	for (int iter = 0; iter < opts.maxIter; ++iter) {
		const std::string dumpDir = opts.outputDir.empty() ? std::string(".") : opts.outputDir;
		const double maxFrac = remeshOpts.maxEuclideanEdgeFracOfMinPeriod;

		if (opts.enableRemesh && opts.remeshInterval > 0 && (iter % opts.remeshInterval == 0)) {
			RemeshOptions remeshOptsIter = remeshOpts;
			if (remeshOptsIter.failureDumpDir.empty())
				remeshOptsIter.failureDumpDir = dumpDir;
			retagMcfLocksFromCoords(mesh);
			remeshOptsIter.inheritedSymLocks = remeshOpts.inheritedSymLocks;
			std::vector<SymPlaneLock> remeshLocks;
			if (!delaunayRemesh(mesh, remeshOptsIter, &remeshLocks)) {
				std::cerr << "runMcfVolumeTPMS abort: remesh longedge at iter " << iter << "\n";
				break;
			}
			if (!remeshLocks.empty())
				remeshOpts.inheritedSymLocks = std::move(remeshLocks);
			bool hasBoundary = false;
			for (auto e_it = mesh.edges_begin(); e_it != mesh.edges_end() && !hasBoundary; ++e_it)
				if (mesh.is_boundary(*e_it))
					hasBoundary = true;
			if (hasBoundary)
				mesh.mergePeriodBoundary();
		}

		if (opts.enableSurgery && iter >= opts.surgeryStartIter &&
			opts.surgeryInterval > 0 && (iter % opts.surgeryInterval == 0) && iter > 0) {
			PeriodicTriMesh beforeSurgery = mesh;
			if (mesh.surgery(opts.surgeryOpts)) {
				mesh.garbage_collection();
				mesh.removeNonPeriodicIslands();
				mesh.keepLargestComponent();
				if (sym.enabled) {
					const int cross =
						countOrthoMirrorCrossEdges(mesh, remeshOpts.orthoSymMode, 1e-5);
					if (cross > 0)
						mesh = beforeSurgery;
				}
			}
		}

		if (sym.enabled) {
			const double driftBefore =
				maxEpsTaggedSymDrift(mesh, remeshOpts.orthoSymMode, 1e-5);
			std::cerr << std::setprecision(8) << "[sym] mcf pre-rebuild iter=" << iter
					  << " drift=" << driftBefore << "\n";
			// Clear remesh/export bits; retag from current coordinates before rebuild.
			retagMcfLocksFromCoords(mesh);
			symmetrizeMesh(mesh, sym, nullptr, &remeshOpts.inheritedSymLocks);
			refreshMcfLocks();
			std::cerr << std::setprecision(8) << "[sym] mcf post-rebuild iter=" << iter
					  << " drift=" << sym.maxTaggedPlaneDrift(mesh) << "\n";
		}

		auto geom = computeVertexGeometry(mesh);
		const int nv = static_cast<int>(mesh.n_vertices());
		if (nv <= 0)
			break;

		std::vector<Eigen::Vector3d> stepVec(static_cast<std::size_t>(nv), Eigen::Vector3d::Zero());
		for (int i = 0; i < nv; ++i) {
			if (opts.mcfWeight <= 0.0)
				continue;
			Eigen::Vector3d mcf = opts.mcfWeight * geom.vrings[static_cast<std::size_t>(i)].Lx;
			const double mcfNorm = mcf.norm();
			if (mcfNorm > 1.0)
				mcf *= 1.0 / mcfNorm;
			stepVec[static_cast<std::size_t>(i)] = mcf;
		}

		double s1 = 0.0, s0 = 0.0;
		for (int i = 0; i < nv; ++i) {
			const std::size_t k = static_cast<std::size_t>(i);
			Eigen::Vector3d nrm = geom.vertexNormals[k];
			const double nlen = nrm.norm();
			if (nlen < 1e-14)
				continue;
			nrm /= nlen;
			const double a = geom.vertexAreas[k];
			s1 += stepVec[k].dot(nrm) * a;
			s0 += a;
		}
		const double vol = enclosedVolume(mesh);
		const double drift = vol - volTarget;
		const double relax = opts.volumeRelax * drift / std::max(opts.maxStep, 1e-6);
		double lam = 0.0;
		if (s0 > 1e-14)
			lam = (-relax - s1) / s0;
		lam += opts.lambdaBias;
		for (int i = 0; i < nv; ++i) {
			const std::size_t k = static_cast<std::size_t>(i);
			Eigen::Vector3d nrm = geom.vertexNormals[k];
			const double nlen = nrm.norm();
			if (nlen < 1e-14)
				continue;
			stepVec[k] += lam * (nrm / nlen);
		}

		projectSymmetricField(stepVec, sym);

		double step = opts.maxStep;
		PeriodicTriMesh beforeStep = mesh;
		for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
			VH vh = *v_it;
			Eigen::Vector3d p = toEig(mesh.point(vh));
			p += step * stepVec[static_cast<std::size_t>(vh.idx())];
			mesh.set_point(vh, toOM(p));
		}
		constrainSymmetricPlanes(mesh, sym);
		if (sym.enabled && remeshOpts.orthoSymMode == 0 &&
			remeshOpts.inheritedSymLocks.size() == mesh.n_vertices()) {
			const Eigen::Vector3d period = 2.0 * toEig(mesh.halfPeriod());
			for (auto v_it = mesh.vertices_begin(); v_it != mesh.vertices_end(); ++v_it) {
				VH vh = *v_it;
				const std::size_t i = static_cast<std::size_t>(vh.idx());
				const SymPlaneLock L = remeshOpts.inheritedSymLocks[i];
				Eigen::Vector3d p0 = toEig(beforeStep.point(vh));
				Eigen::Vector3d p1 = toEig(mesh.point(vh));
				if (refuseLockedAcrossOtherPlane(p0, p1, L, period, /*peAsMirror=*/true))
					mesh.set_point(vh, toOM(p1));
			}
		}
		if (!PeriodicTriMesh::validateEuclideanEdgesOrDump(
				mesh, beforeStep, "mcfvol_step_iter" + std::to_string(iter), dumpDir, maxFrac)) {
			std::cerr << "runMcfVolumeTPMS abort: longedge after step at iter " << iter << "\n";
			mesh = beforeStep;
			break;
		}

		if (opts.nfLimit > 0 && static_cast<int>(mesh.n_faces()) > opts.nfLimit) {
			std::cerr << "runMcfVolumeTPMS abort: nf limit at iter " << iter << "\n";
			break;
		}

		std::cout << "mcfVol iter=" << iter << " V=" << vol << " dV=" << drift << " lam=" << lam
				  << " nv=" << nv << " nf=" << mesh.n_faces() << "\n";

		if (!opts.outputDir.empty() && opts.saveInterval > 0 &&
			(iter % opts.saveInterval == 0))
			mesh.saveUnitCell(opts.outputDir + "/mcfvol_" + std::to_string(iter) + ".obj");
	}

	if (!opts.outputDir.empty()) {
		mesh.saveUnitCell(opts.outputDir + "/mcfvol_final.obj");
		// Fused (unsplit) copy: the split OBJ cannot be re-merged once the remesher has
		// moved seam vertices off the box faces ("add_face: complex edge"), so downstream
		// evaluation (xtpms compute) needs the periodic mesh as one piece.
		mesh.saveUnitCell(opts.outputDir + "/mcfvol_fused.obj", /*split=*/false,
						  /*splitEdges=*/false);
	}
	{
		const auto geomEnd = computeVertexGeometry(mesh);
		const double asEnd = geomEnd.vertexAreas.sum();
		Eigen::MatrixX3d uEnd;
		const Eigen::Matrix3d kAEnd = solveAsymptoticConductivity(mesh, geomEnd, uEnd);
		const int ne = static_cast<int>(mesh.n_edges());
		const int chi = static_cast<int>(mesh.n_vertices()) - ne + static_cast<int>(mesh.n_faces());
		std::cout << "[mcfvol final] nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
				  << " As=" << asEnd << " chi=" << chi << " genus=" << (2.0 - chi) / 2.0
				  << " APAC=" << kAEnd.trace() / 3.0 << std::endl;
	}
}

} // namespace xtpms
