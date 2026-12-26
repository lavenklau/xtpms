#include <CLI/CLI.hpp>
#include <OpenMesh/Core/IO/MeshIO.hh>
#include <iostream>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <memory>
#include <random>

#include "PeriodicMesh.h"
#include "MarchingCubes.h"
#include "PeriodicRemesh.h"
#include "AsymptoticConductivity.h"
#include "ConjugateSurface.h"

#include <CGAL/Simple_cartesian.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/remesh.h>

extern "C" {
#include "tinyexpr.h"
}

// ──────────────────────────────────────────────────────────
// Helpers
// ──────────────────────────────────────────────────────────

using Vec3d = xtpms::PeriodicTriMesh::Vec3d;

static bool parseVec3(const std::string& s, Vec3d& out) {
	double x = 0, y = 0, z = 0;
	char sep1 = 0, sep2 = 0;
	std::istringstream iss(s);
	if (!(iss >> x >> sep1 >> y >> sep2 >> z) || sep1 != ',' || sep2 != ',') {
		std::cerr << "Error: invalid half-period '" << s << "' (expected x,y,z)\n";
		return false;
	}
	// Reject trailing junk (e.g. "1,1,1foo")
	char extra = 0;
	if (iss >> extra) {
		std::cerr << "Error: invalid half-period '" << s << "' (expected x,y,z)\n";
		return false;
	}
	out = Vec3d(static_cast<xtpms::DefaultTriMesh::Scalar>(x),
				static_cast<xtpms::DefaultTriMesh::Scalar>(y),
				static_cast<xtpms::DefaultTriMesh::Scalar>(z));
	return true;
}

static bool parseLattice(const std::string& s, Eigen::Matrix3d& A) {
	double v[9] = {};
	char sep[8] = {};
	std::istringstream iss(s);
	if (!(iss >> v[0] >> sep[0] >> v[1] >> sep[1] >> v[2] >> sep[2] >> v[3] >> sep[3] >> v[4] >>
		  sep[4] >> v[5] >> sep[5] >> v[6] >> sep[6] >> v[7] >> sep[7] >> v[8])) {
		std::cerr << "Error: invalid lattice '" << s << "' (expected ax,ay,az,bx,by,bz,cx,cy,cz)\n";
		return false;
	}
	for (char c : sep) {
		if (c != ',') {
			std::cerr << "Error: invalid lattice '" << s
					  << "' (expected ax,ay,az,bx,by,bz,cx,cy,cz)\n";
			return false;
		}
	}
	char extra = 0;
	if (iss >> extra) {
		std::cerr << "Error: invalid lattice '" << s << "' (expected ax,ay,az,bx,by,bz,cx,cy,cz)\n";
		return false;
	}
	A.col(0) = Eigen::Vector3d(v[0], v[1], v[2]);
	A.col(1) = Eigen::Vector3d(v[3], v[4], v[5]);
	A.col(2) = Eigen::Vector3d(v[6], v[7], v[8]);
	if (!(std::abs(A.determinant()) > 1e-18)) {
		std::cerr << "Error: lattice vectors must form a basis (det != 0)\n";
		return false;
	}
	if (xtpms::PeriodicTriMesh::makeLatticeRightHanded(A)) {
		std::cerr << "Warning: lattice was left-handed (det<0); negated c so det(A)>0\n";
	}
	return true;
}

// CGAL isotropic remesh on OpenMesh (via conversion)
static void
cgalIsotropicRemesh(xtpms::DefaultTriMesh& omesh, double targetEdgeLength, int nIter = 3) {
	using K = CGAL::Simple_cartesian<double>;
	using CGALMesh = CGAL::Surface_mesh<K::Point_3>;
	namespace PMP = CGAL::Polygon_mesh_processing;

	// OpenMesh → CGAL
	CGALMesh cmesh;
	std::vector<CGALMesh::Vertex_index> vmap;
	vmap.reserve(omesh.n_vertices());
	for (auto v = omesh.vertices_begin(); v != omesh.vertices_end(); ++v) {
		auto p = omesh.point(*v);
		vmap.push_back(cmesh.add_vertex(K::Point_3(p[0], p[1], p[2])));
	}
	for (auto f = omesh.faces_begin(); f != omesh.faces_end(); ++f) {
		auto fv = omesh.cfv_iter(*f);
		int a = (*fv).idx();
		++fv;
		int b = (*fv).idx();
		++fv;
		int c = (*fv).idx();
		cmesh.add_face(vmap[a], vmap[b], vmap[c]);
	}

	// Constrain boundary vertex positions + protect boundary edges
	auto vcmap = cmesh.add_property_map<CGALMesh::Vertex_index, bool>("v:constrained", false).first;
	for (auto v : cmesh.vertices())
		if (CGAL::is_border(v, cmesh))
			vcmap[v] = true;

	PMP::isotropic_remeshing(cmesh.faces(),
							 targetEdgeLength,
							 cmesh,
							 CGAL::parameters::number_of_iterations(nIter)
								 .protect_constraints(true)
								 .vertex_is_constrained_map(vcmap));

	cmesh.collect_garbage();

	// CGAL → OpenMesh
	omesh.clear();
	for (auto v : cmesh.vertices()) {
		auto p = cmesh.point(v);
		omesh.add_vertex(
			xtpms::DefaultTriMesh::Point(static_cast<xtpms::DefaultTriMesh::Scalar>(p.x()),
										 static_cast<xtpms::DefaultTriMesh::Scalar>(p.y()),
										 static_cast<xtpms::DefaultTriMesh::Scalar>(p.z())));
	}
	for (auto f : cmesh.faces()) {
		std::vector<xtpms::DefaultTriMesh::VertexHandle> fverts;
		for (auto v : cmesh.vertices_around_face(cmesh.halfedge(f)))
			fverts.push_back(xtpms::DefaultTriMesh::VertexHandle(static_cast<int>(v)));
		if (fverts.size() == 3)
			omesh.add_face(fverts[0], fverts[1], fverts[2]);
	}
	std::cout << "CGAL isotropic remesh: nv=" << omesh.n_vertices() << " nf=" << omesh.n_faces()
			  << " targetLen=" << targetEdgeLength << "\n";
}

// Load mesh and periodize.
// hpStr: "" or "auto" → auto-detect from bbox
//        "x,y,z"      → scale mesh bbox to match specified half-period
// latticeStr: "ax,ay,az,bx,by,bz,cx,cy,cz" → parallelepiped cell (mutually exclusive with hpStr)
static bool loadPeriodicMesh(xtpms::PeriodicTriMesh& mesh,
							 const std::string& inputFile,
							 const std::string& hpStr,
							 const std::string& latticeStr = "") {
	xtpms::DefaultTriMesh src;
	if (!OpenMesh::IO::read_mesh(src, inputFile)) {
		std::cerr << "Error: cannot read " << inputFile << "\n";
		return false;
	}

	auto copySrc = [&](xtpms::PeriodicTriMesh& out) {
		out.clear();
		for (auto v = src.vertices_begin(); v != src.vertices_end(); ++v)
			out.add_vertex(src.point(*v));
		for (auto f = src.faces_begin(); f != src.faces_end(); ++f) {
			auto fv = src.cfv_iter(*f);
			int a = (*fv).idx();
			++fv;
			int b = (*fv).idx();
			++fv;
			int c = (*fv).idx();
			out.add_face(xtpms::PeriodicTriMesh::VertexHandle(a),
						 xtpms::PeriodicTriMesh::VertexHandle(b),
						 xtpms::PeriodicTriMesh::VertexHandle(c));
		}
	};

	const bool hasLattice = !latticeStr.empty();
	const bool hasHp = !hpStr.empty() && hpStr != "auto";
	if (hasLattice && hasHp) {
		std::cerr << "Error: specify only one of --half-period and --lattice\n";
		return false;
	}

	bool hasBnd = false;
	for (auto e = src.edges_begin(); e != src.edges_end(); ++e)
		if (src.is_boundary(*e)) {
			hasBnd = true;
			break;
		}

	if (hasLattice) {
		Eigen::Matrix3d A;
		if (!parseLattice(latticeStr, A))
			return false;
		copySrc(mesh);
		std::cout << "Lattice A = [a b c]:\n" << A << "\n";

		// Input is an orthorhombic (possibly closed) seed in an axis-aligned box
		// [bmin,bmax]. Map it onto the skew parallelepiped cell via fractional
		// coordinates: xi = (x - bmin)/span in [0,1)^3, then x = A*xi.
		Vec3d bmin, bmax;
		{
			auto v0 = src.vertices_begin();
			bmin = bmax = src.point(*v0);
			for (auto v = v0; v != src.vertices_end(); ++v) {
				const auto& p = src.point(*v);
				for (int i = 0; i < 3; ++i) {
					if (p[i] < bmin[i])
						bmin[i] = p[i];
					if (p[i] > bmax[i])
						bmax[i] = p[i];
				}
			}
		}
		Vec3d span;
		for (int i = 0; i < 3; ++i)
			span[i] = bmax[i] - bmin[i];

		auto toFractional = [&](xtpms::PeriodicTriMesh& m) {
			for (auto v = m.vertices_begin(); v != m.vertices_end(); ++v) {
				Vec3d p = m.point(*v);
				for (int i = 0; i < 3; ++i) {
					const double s = static_cast<double>(span[i]);
					p[i] = (s > 1e-15)
							   ? (static_cast<double>(p[i]) - static_cast<double>(bmin[i])) / s
							   : 0.0;
				}
				m.set_point(*v, p);
			}
		};

		if (!hasBnd) {
			// The mesh may already be expressed in the lattice frame: the final.obj of a
			// previous --lattice run is written as x = A*xi with xi in [0,1)^3, and remapping
			// it by bbox would shear it a second time.  The periodic identification still
			// succeeds in that case, so the error is silent -- it only shows up as a wrong
			// conductivity (measured: 0.422 instead of 0.594 on a 3-iteration run).  Detect it
			// by mapping the vertices back with A^{-1}: an orthorhombic seed in its own
			// axis-aligned box maps outside [0,1]^3, a lattice-frame mesh fills it exactly.
			{
				const Eigen::Matrix3d Ainv = A.inverse();
				double xiLo = 1e300, xiHi = -1e300;
				for (auto v = mesh.vertices_begin(); v != mesh.vertices_end(); ++v) {
					const Vec3d p = mesh.point(*v);
					const Eigen::Vector3d xi = Ainv * Eigen::Vector3d(p[0], p[1], p[2]);
					for (int i = 0; i < 3; ++i) {
						xiLo = std::min(xiLo, xi[i]);
						xiHi = std::max(xiHi, xi[i]);
					}
				}
				const double tol = 1e-3;
				if (xiLo > -tol && xiHi < 1.0 + tol) {
					mesh.setLattice(A);
					std::cout << "Input already spans the lattice cell (xi in [0,1]^3): used as a "
								 "periodic skew mesh, no remap\n";
					return true;
				}
			}
			// Orthorhombic seed (e.g. the [-1,1]^3 library samples): remap in place.
			// Already-merged opposite faces stay merged under the affine map.
			toFractional(mesh);
			mesh.transformVertices(A);
			mesh.setLattice(A);
			std::cout << "Input is closed periodic mesh; remapped to skew cell, skipping "
						 "remesh/merge\n";
			return true;
		}

		// Open (boundary) seed: clamp to bbox, normalize to the unit cube, merge
		// opposite faces there, then map back onto the skew cell.
		{
			const double tol = 1e-4 * std::min({static_cast<double>(span[0]),
												static_cast<double>(span[1]),
												static_cast<double>(span[2])});
			for (auto v = mesh.vertices_begin(); v != mesh.vertices_end(); ++v) {
				Vec3d p = mesh.point(*v);
				bool changed = false;
				for (int i = 0; i < 3; ++i) {
					if (std::abs(static_cast<double>(p[i]) - static_cast<double>(bmin[i])) < tol) {
						p[i] = bmin[i];
						changed = true;
					} else if (std::abs(static_cast<double>(p[i]) - static_cast<double>(bmax[i])) <
							   tol) {
						p[i] = bmax[i];
						changed = true;
					}
				}
				if (changed)
					mesh.set_point(*v, p);
			}
		}
		toFractional(mesh);
		mesh.setHalfPeriod(Vec3d(0.5, 0.5, 0.5));
		mesh.mergePeriodBoundary();
		mesh.transformVertices(A);
		mesh.setLattice(A);
		return true;
	}

	// Detect whether the input is already a closed periodic mesh (bnd=0)
	{
		if (!hasBnd) {
			// Already closed: read directly, skip remesh/merge/scale
			// Periodic boundary vertices are already merged; bbox cannot infer the actual period,
			// so --half-period or --lattice must be specified
			if (hpStr.empty() || hpStr == "auto") {
				std::cerr << "Error: closed periodic mesh requires --half-period or --lattice\n";
				return false;
			}
			Vec3d hp;
			if (!parseVec3(hpStr, hp))
				return false;
			std::cout << "Input is closed periodic mesh, skipping remesh/merge\n";
			std::cout << "Half-period: " << hp[0] << ", " << hp[1] << ", " << hp[2] << "\n";
			for (auto v = src.vertices_begin(); v != src.vertices_end(); ++v)
				mesh.add_vertex(src.point(*v));
			for (auto f = src.faces_begin(); f != src.faces_end(); ++f) {
				auto fv = src.cfv_iter(*f);
				int a = (*fv).idx();
				++fv;
				int b = (*fv).idx();
				++fv;
				int c = (*fv).idx();
				mesh.add_face(xtpms::PeriodicTriMesh::VertexHandle(a),
							  xtpms::PeriodicTriMesh::VertexHandle(b),
							  xtpms::PeriodicTriMesh::VertexHandle(c));
			}
			mesh.setHalfPeriod(hp);
			return true;
		}
	}

	// Below handles input with boundary (requires remesh + merge)

	// Compute bbox
	Vec3d bmin, bmax;
	{
		auto v0 = src.vertices_begin();
		bmin = bmax = src.point(*v0);
		for (auto v = v0; v != src.vertices_end(); ++v) {
			const auto& p = src.point(*v);
			for (int i = 0; i < 3; ++i) {
				if (p[i] < bmin[i])
					bmin[i] = p[i];
				if (p[i] > bmax[i])
					bmax[i] = p[i];
			}
		}
	}

	// Step 1: Clamp boundary vertices to bbox
	// Use tight tolerance: only snap vertices that are very close to bbox
	// (saveUnitCell produces vertices at exact boundary positions)
	{
		double tol = 1e-4 * std::min({static_cast<double>(bmax[0] - bmin[0]),
									  static_cast<double>(bmax[1] - bmin[1]),
									  static_cast<double>(bmax[2] - bmin[2])});
		int clamped = 0;
		for (auto v = src.vertices_begin(); v != src.vertices_end(); ++v) {
			auto p = src.point(*v);
			bool changed = false;
			for (int i = 0; i < 3; ++i) {
				if (std::abs(static_cast<double>(p[i] - bmin[i])) < tol) {
					p[i] = bmin[i];
					changed = true;
				} else if (std::abs(static_cast<double>(p[i] - bmax[i])) < tol) {
					p[i] = bmax[i];
					changed = true;
				}
			}
			if (changed) {
				src.set_point(*v, p);
				++clamped;
			}
		}
		if (clamped > 0)
			std::cout << "Clamped " << clamped << " boundary vertices to bbox\n";
	}

	// Step 2: Determine target half-period (scale deferred to after merge)
	Vec3d hp;
	bool specified = !hpStr.empty() && hpStr != "auto";
	if (specified) {
		if (!parseVec3(hpStr, hp))
			return false;
		std::cout << "Target half-period: " << hp[0] << ", " << hp[1] << ", " << hp[2] << "\n";
	} else {
		for (int i = 0; i < 3; ++i)
			hp[i] = (bmax[i] - bmin[i]) / static_cast<xtpms::DefaultTriMesh::Scalar>(2.0);
		std::cout << "Auto half-period: " << hp[0] << ", " << hp[1] << ", " << hp[2] << "\n";
	}
	// Shift src to [bmin, bmax] → [0, bbox_size] (original proportions)
	for (auto v = src.vertices_begin(); v != src.vertices_end(); ++v) {
		auto p = src.point(*v);
		for (int i = 0; i < 3; ++i)
			p[i] -= bmin[i];
		src.set_point(*v, p);
	}

	// Step 3: Build PeriodicTriMesh with bbox half-period, then merge
	{
		Vec3d bboxHp;
		for (int i = 0; i < 3; ++i)
			bboxHp[i] = (bmax[i] - bmin[i]) / static_cast<xtpms::DefaultTriMesh::Scalar>(2.0);
		mesh.setHalfPeriod(bboxHp);
		for (auto v = src.vertices_begin(); v != src.vertices_end(); ++v)
			mesh.add_vertex(src.point(*v));
		for (auto f = src.faces_begin(); f != src.faces_end(); ++f) {
			auto fv = src.cfv_iter(*f);
			int a = (*fv).idx();
			++fv;
			int b = (*fv).idx();
			++fv;
			int c = (*fv).idx();
			mesh.add_face(xtpms::PeriodicTriMesh::VertexHandle(a),
						  xtpms::PeriodicTriMesh::VertexHandle(b),
						  xtpms::PeriodicTriMesh::VertexHandle(c));
		}
		bool hasBoundary = false;
		for (auto e = mesh.edges_begin(); e != mesh.edges_end(); ++e)
			if (mesh.is_boundary(*e)) {
				hasBoundary = true;
				break;
			}
		if (hasBoundary) {
			mesh.mergePeriodBoundary();
		} else {
			std::cout << "Mesh already closed, skipping merge\n";
		}
	}

	// Step 6: Scale from [0, bbox_size] to [0, 2*hp]
	{
		Vec3d targetHp =
			specified
				? hp
				: Vec3d((bmax[0] - bmin[0]) / static_cast<xtpms::DefaultTriMesh::Scalar>(2.0),
						(bmax[1] - bmin[1]) / static_cast<xtpms::DefaultTriMesh::Scalar>(2.0),
						(bmax[2] - bmin[2]) / static_cast<xtpms::DefaultTriMesh::Scalar>(2.0));
		if (specified) {
			for (auto v = mesh.vertices_begin(); v != mesh.vertices_end(); ++v) {
				auto p = mesh.point(*v);
				for (int i = 0; i < 3; ++i) {
					double bsize = static_cast<double>(bmax[i] - bmin[i]);
					double t = (bsize > 1e-15) ? static_cast<double>(p[i]) / bsize : 0.0;
					p[i] = static_cast<xtpms::DefaultTriMesh::Scalar>(t * 2.0 *
																	  static_cast<double>(hp[i]));
				}
				mesh.set_point(*v, p);
			}
		}
		mesh.setHalfPeriod(targetHp);
	}
	return true;
}

static void
saveMesh(xtpms::PeriodicTriMesh& mesh, const std::string& outputFile, bool noSplit = false) {
	mesh.saveUnitCell(outputFile, !noSplit);
}

// ──────────────────────────────────────────────────────────
// Custom objective via tinyexpr
// ──────────────────────────────────────────────────────────

struct ExprObjective {
	std::string expr;
	double k00 = 0, k01 = 0, k02 = 0, k10 = 0, k11 = 0, k12 = 0, k20 = 0, k21 = 0, k22 = 0;
	double apac = 0; // trace(kA)/3, recomputed in setKA
	double iso = 0;	 // 1 - (lambda_max - lambda_min)^2, recomputed in setKA
	te_expr* compiled = nullptr;

	ExprObjective() = default;
	ExprObjective(const ExprObjective&) = delete;
	ExprObjective& operator=(const ExprObjective&) = delete;
	ExprObjective(ExprObjective&&) = delete;
	ExprObjective& operator=(ExprObjective&&) = delete;

	bool compile() {
		te_variable vars[] = {
			{"k00", &k00},
			{"k01", &k01},
			{"k02", &k02},
			{"k10", &k10},
			{"k11", &k11},
			{"k12", &k12},
			{"k20", &k20},
			{"k21", &k21},
			{"k22", &k22},
			{"apac", &apac},
			{"iso", &iso},
		};
		int err = 0;
		compiled = te_compile(expr.c_str(), vars, 11, &err);
		if (!compiled) {
			std::cerr << "Error: cannot parse expression '" << expr << "' at position " << err
					  << "\n";
			return false;
		}
		return true;
	}

	void setKA(const Eigen::Matrix3d& kA) {
		k00 = kA(0, 0);
		k01 = kA(0, 1);
		k02 = kA(0, 2);
		k10 = kA(1, 0);
		k11 = kA(1, 1);
		k12 = kA(1, 2);
		k20 = kA(2, 0);
		k21 = kA(2, 1);
		k22 = kA(2, 2);
		apac = kA.trace() / 3.0;
		Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(kA);
		Eigen::Vector3d lambda = eig.eigenvalues();
		double spread = lambda[2] - lambda[0];
		iso = 1.0 - spread * spread;
	}

	double eval() { return te_eval(compiled); }

	// Numerical gradient w.r.t. Voigt kA components
	Eigen::Vector<double, 6> gradient(const Eigen::Matrix3d& kA) {
		const double eps = 1e-7;
		Eigen::Vector<double, 6> grad;
		for (int i = 0; i < 3; ++i) {
			Eigen::Matrix3d kp = kA, km = kA;
			kp(i, i) += eps;
			km(i, i) -= eps;
			setKA(kp);
			double fp = eval();
			setKA(km);
			double fm = eval();
			grad[i] = (fp - fm) / (2 * eps);
		}
		int vm[][2] = {{1, 2}, {0, 2}, {0, 1}};
		for (int vi = 0; vi < 3; ++vi) {
			int r = vm[vi][0], c = vm[vi][1];
			Eigen::Matrix3d kp = kA, km = kA;
			kp(r, c) += eps;
			kp(c, r) += eps;
			km(r, c) -= eps;
			km(c, r) -= eps;
			setKA(kp);
			double fp = eval();
			setKA(km);
			double fm = eval();
			grad[3 + vi] = (fp - fm) / (2 * eps);
		}
		setKA(kA);
		return grad;
	}

	~ExprObjective() {
		if (compiled)
			te_free(compiled);
	}
};

// ──────────────────────────────────────────────────────────
// Subcommand: periodize
// ──────────────────────────────────────────────────────────

int cmdPeriodize(const std::string& input,
				 const std::string& output,
				 const std::string& hpStr,
				 const std::string& latticeStr,
				 bool noSplit) {
	xtpms::PeriodicTriMesh mesh;
	if (!loadPeriodicMesh(mesh, input, hpStr, latticeStr))
		return 1;
	std::cout << "Periodized: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces() << "\n";
	saveMesh(mesh, output, noSplit);
	std::cout << "Saved: " << output << "\n";
	return 0;
}

// ──────────────────────────────────────────────────────────
// Subcommand: compute
// ──────────────────────────────────────────────────────────

int cmdCompute(const std::string& input, const std::string& hpStr, const std::string& latticeStr) {
	xtpms::PeriodicTriMesh mesh;
	if (!loadPeriodicMesh(mesh, input, hpStr, latticeStr))
		return 1;
	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d u;
	Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, u);
	int nv = static_cast<int>(mesh.n_vertices());
	int nf = static_cast<int>(mesh.n_faces());
	std::cout << "nv=" << nv << " nf=" << nf << " As=" << geom.vertexAreas.sum() << "\n";
	// Euler characteristic: χ = V - E + F
	int ne = static_cast<int>(mesh.n_edges());
	int chi = nv - ne + nf;
	double genus = chi != 0 ? (2.0 - chi) / 2.0 : 0.0;
	std::cout << "Euler χ=" << chi << " genus=" << genus << "\n";
	std::cout << "kA =\n" << kA << "\n";
	std::cout << "APAC = " << kA.trace() / 3.0 << "\n";
	Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(kA);
	std::cout << "eigenvalues: " << eig.eigenvalues().transpose() << "\n";
	return 0;
}

// ──────────────────────────────────────────────────────────
// Subcommand: optimize
// ──────────────────────────────────────────────────────────

int cmdOptimize(xtpms::PeriodicTriMesh& mesh,
				const std::string& outputDir,
				const std::string& objective,
				int maxIter,
				double maxStep,
				double mcfWeight,
				double precondStrength,
				double adaptiveEps,
				double remeshScale,
				bool enableSurgery,
				int surgeryStart,
				int surgeryInterval,
				double surgeryTol,
				int nfLimit,
				double convergeTol,
				bool noSplit,
				int logMeanCurvatureInterval,
				bool logSurgery,
				bool symmetryOrtho,
				xtpms::OrthoSymmetryMode symmetryMode = xtpms::OrthoSymmetryMode::Eighth) {
	std::cout << "Seed: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces() << "\n";
	std::cout << "Output dir: " << outputDir << "\n";

	{
		std::error_code ec;
		std::filesystem::create_directories(outputDir, ec);
		if (ec) {
			std::cerr << "Error: cannot create output dir '" << outputDir << "': " << ec.message()
					  << "\n";
			return 1;
		}
	}

	const std::string finalPath = outputDir + "/final.obj";

	// All objectives (apac/k00/k11/k22/iso and arbitrary combinations) go through tinyexpr.
	// Numerical gradient (eps=1e-7 central differences) is ~12 evals/iter — negligible vs ADC
	// solve — and keeps a single code path.
	ExprObjective exprObj;
	exprObj.expr = objective;
	if (!exprObj.compile())
		return 1;
	std::cout << "Objective: " << objective << "\n";

	xtpms::TailorADCOptions opts;
	opts.maxIter = maxIter;
	opts.maxStep = maxStep;
	opts.mcfWeight = mcfWeight;
	opts.convergeTol = convergeTol;
	opts.nfLimit = nfLimit;
	opts.preconditionStrength = precondStrength;
	opts.enableRemesh = true;
	opts.remeshOpts.adaptiveEps = adaptiveEps;
	opts.remeshOpts.targetLengthScale = remeshScale;
	opts.enableSurgery = enableSurgery;
	opts.surgeryStartIter = surgeryStart;
	opts.surgeryInterval = surgeryInterval;
	opts.surgeryOpts.singularityTol = surgeryTol;
	opts.surgeryOpts.surgeryType = 2;
	opts.outputDir = outputDir;
	opts.saveInterval = 1;
	opts.logMeanCurvatureInterval = logMeanCurvatureInterval;
	opts.logSurgery = logSurgery;
	opts.symmetryOrtho = symmetryOrtho;
	opts.symmetryMode = symmetryMode;
	opts.customObjective = [&exprObj](const Eigen::Matrix3d& kA) {
		exprObj.setKA(kA);
		xtpms::ADCObjective obj;
		obj.value = exprObj.eval();
		obj.gradient = exprObj.gradient(kA);
		return obj;
	};
	xtpms::tailorADC(mesh, opts);

	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d u;
	Eigen::Matrix3d kA = xtpms::solveAsymptoticConductivity(mesh, geom, u);
	std::cout << "\nFinal kA =\n" << kA << "\n";
	std::cout << "APAC = " << kA.trace() / 3.0 << "\n";
	saveMesh(mesh, finalPath, noSplit);
	std::cout << "Saved: " << finalPath << "\n";
	return 0;
}

// ──────────────────────────────────────────────────────────
// Marching cubes helper
// ──────────────────────────────────────────────────────────

static xtpms::DefaultTriMesh
marchingCubesFromLevelSet(const std::function<double(double, double, double)>& levelSet,
						  const Vec3d& hp,
						  int resolution) {
	double Lx = 2.0 * hp[0], Ly = 2.0 * hp[1], Lz = 2.0 * hp[2];
	int nx = resolution, ny = resolution, nz = resolution;
	double dx = Lx / nx, dy = Ly / ny, dz = Lz / nz;
	// Periodic MC: nx^3 base nodes + boundary phantom nodes
	// Phantom node function values = values of the corresponding base node on the opposite side;
	// coordinates = actual positions This ensures boundary cells and opposite-side cells use the
	// same function values, so MC triangulation matches exactly
	int Np = nx; // number of base nodes
	auto baseIdx = [Np](int i, int j, int k) {
		return ((i % Np + Np) % Np) + Np * (((j % Np + Np) % Np) + Np * ((k % Np + Np) % Np));
	};
	// Base nodes (perturb to avoid the implicit function being exactly zero at grid points, which
	// causes MC degeneration)
	const double perturbEps = 1e-6 * std::min({dx, dy, dz});
	std::vector<xtpms::LevelSetNode> nodes(static_cast<std::size_t>(Np * Np * Np));
	for (int k = 0; k < nz; ++k)
		for (int j = 0; j < ny; ++j)
			for (int i = 0; i < nx; ++i) {
				double val = levelSet(i * dx, j * dy, k * dz);
				if (std::abs(val) < perturbEps)
					val = perturbEps;
				nodes[static_cast<std::size_t>(baseIdx(i, j, k))] = {i * dx, j * dy, k * dz, val};
			}
	// Create phantom nodes for boundary cells (coordinates in [L, L+dx], function values = opposite
	// side)
	std::map<std::tuple<int, int, int>, int> phantomMap;
	auto getNode = [&](int i, int j, int k) -> int {
		bool phantom = (i >= nx || j >= ny || k >= nz);
		if (!phantom)
			return baseIdx(i, j, k);
		auto key = std::make_tuple(i, j, k);
		if (phantomMap.count(key))
			return phantomMap[key];
		int idx = static_cast<int>(nodes.size());
		double val = nodes[static_cast<std::size_t>(baseIdx(i, j, k))].value;
		nodes.push_back({i * dx, j * dy, k * dz, val});
		phantomMap[key] = idx;
		return idx;
	};
	xtpms::SparseVoxelCornerMap voxels;
	for (int k = 0; k < nz; ++k)
		for (int j = 0; j < ny; ++j)
			for (int i = 0; i < nx; ++i) {
				xtpms::VoxelCornerNodeIndices c{};
				c[0] = getNode(i, j, k);
				c[1] = getNode(i + 1, j, k);
				c[2] = getNode(i + 1, j + 1, k);
				c[3] = getNode(i, j + 1, k);
				c[4] = getNode(i, j, k + 1);
				c[5] = getNode(i + 1, j, k + 1);
				c[6] = getNode(i + 1, j + 1, k + 1);
				c[7] = getNode(i, j + 1, k + 1);
				voxels[{i, j, k}] = c;
			}
	xtpms::DefaultTriMesh src;
	xtpms::ExtractMarchingCubesOptions mcOpts;
	mcOpts.weldSharedEdges = true;
	xtpms::marchingCubesExtractToTriMesh(voxels, nodes, 0.0, src, mcOpts);
	return src;
}

static xtpms::PeriodicTriMesh periodizeMesh(const xtpms::DefaultTriMesh& src, const Vec3d& hp) {
	// MC output periodic boundary vertices match exactly (coincide after translating by one period)
	// Simply wrap to [0, L) + hash-based deduplication; no projection/split needed
	const double L[3] = {2.0 * static_cast<double>(hp[0]),
						 2.0 * static_cast<double>(hp[1]),
						 2.0 * static_cast<double>(hp[2])};

	const std::size_t nv = src.n_vertices();
	// Wrap vertices to [0, L)
	std::vector<std::array<double, 3>> wpos(nv);
	for (auto v = src.vertices_begin(); v != src.vertices_end(); ++v) {
		auto p = src.point(*v);
		auto& w = wpos[static_cast<std::size_t>((*v).idx())];
		for (int i = 0; i < 3; ++i) {
			double pi = static_cast<double>(p[i]);
			while (pi < -1e-8)
				pi += L[i];
			while (pi >= L[i] - 1e-8)
				pi -= L[i];
			if (pi < 0)
				pi = 0;
			w[static_cast<std::size_t>(i)] = pi;
		}
	}

	// Hash-based deduplication: quantize coordinates to grid, merge vertices in the same cell
	const double res = 1e-5; // quantization resolution
	struct GridKey {
		int64_t x, y, z;
		bool operator==(const GridKey& o) const { return x == o.x && y == o.y && z == o.z; }
	};
	struct GridHash {
		std::size_t operator()(const GridKey& k) const {
			return std::hash<int64_t>()(k.x * 1000003LL + k.y) * 1000003LL + k.z;
		}
	};
	auto quantize = [res](double v) -> int64_t {
		return static_cast<int64_t>(std::round(v / res));
	};

	std::unordered_map<GridKey, int, GridHash> grid;
	std::vector<std::array<double, 3>> uniqueVerts;
	std::vector<int> vmap(nv);

	for (std::size_t i = 0; i < nv; ++i) {
		GridKey key{quantize(wpos[i][0]), quantize(wpos[i][1]), quantize(wpos[i][2])};
		auto it = grid.find(key);
		if (it != grid.end()) {
			vmap[i] = it->second;
		} else {
			int idx = static_cast<int>(uniqueVerts.size());
			grid[key] = idx;
			uniqueVerts.push_back(wpos[i]);
			vmap[i] = idx;
		}
	}

	// Build PeriodicTriMesh
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(hp);
	std::vector<xtpms::PeriodicTriMesh::VertexHandle> vh(uniqueVerts.size());
	for (std::size_t i = 0; i < uniqueVerts.size(); ++i) {
		vh[i] =
			mesh.add_vertex(Vec3d(static_cast<xtpms::DefaultTriMesh::Scalar>(uniqueVerts[i][0]),
								  static_cast<xtpms::DefaultTriMesh::Scalar>(uniqueVerts[i][1]),
								  static_cast<xtpms::DefaultTriMesh::Scalar>(uniqueVerts[i][2])));
	}
	// Deduplicate faces: after welding, different original faces may map to the same three vertices
	std::set<std::array<int, 3>> faceSet;
	for (auto f = src.faces_begin(); f != src.faces_end(); ++f) {
		auto fv = src.cfv_iter(*f);
		int a = vmap[static_cast<std::size_t>((*fv).idx())];
		++fv;
		int b = vmap[static_cast<std::size_t>((*fv).idx())];
		++fv;
		int c = vmap[static_cast<std::size_t>((*fv).idx())];
		if (a == b || b == c || a == c)
			continue;
		// Canonicalize face (smallest vertex first) for deduplication
		std::array<int, 3> key = {a, b, c};
		std::sort(key.begin(), key.end());
		if (!faceSet.insert(key).second)
			continue; // duplicate face
		auto fh = mesh.add_face(vh[static_cast<std::size_t>(a)],
								vh[static_cast<std::size_t>(b)],
								vh[static_cast<std::size_t>(c)]);
		if (!fh.is_valid())
			mesh.add_face(vh[static_cast<std::size_t>(a)],
						  vh[static_cast<std::size_t>(c)],
						  vh[static_cast<std::size_t>(b)]);
	}

	return mesh;
}

// Random triperiodic Fourier isosurface → closed periodic seed mesh (same as sample --random).
static bool makeRandomPeriodicMesh(
	xtpms::PeriodicTriMesh& mesh, const Vec3d& hp, int resolution, int kmax, double decay) {
	const double Lx = 2.0 * hp[0], Ly = 2.0 * hp[1], Lz = 2.0 * hp[2];

	std::random_device rd;
	std::mt19937 gen(rd());
	std::uniform_real_distribution<double> dist(-1.0, 1.0);

	struct FourierTerm {
		int k[3];
		double c, s;
	};
	std::vector<FourierTerm> terms;
	for (int k0 = -kmax; k0 <= kmax; ++k0)
		for (int k1 = -kmax; k1 <= kmax; ++k1)
			for (int k2 = -kmax; k2 <= kmax; ++k2) {
				if (k0 == 0 && k1 == 0 && k2 == 0)
					continue;
				double knorm = std::sqrt(static_cast<double>(k0 * k0 + k1 * k1 + k2 * k2));
				double weight = 1.0 / std::pow(knorm, decay);
				terms.push_back({{k0, k1, k2}, dist(gen) * weight, dist(gen) * weight});
			}

	std::cout << "Random Fourier series: " << terms.size() << " terms, kmax=" << kmax
			  << ", decay=" << decay << "\n";

	auto levelSet = [=](double x, double y, double z) {
		double w[3] = {2 * M_PI * x / Lx, 2 * M_PI * y / Ly, 2 * M_PI * z / Lz};
		double val = 0;
		for (const auto& t : terms) {
			double phase = t.k[0] * w[0] + t.k[1] * w[1] + t.k[2] * w[2];
			val += t.c * cos(phase) + t.s * sin(phase);
		}
		return val;
	};

	auto src = marchingCubesFromLevelSet(levelSet, hp, resolution);
	std::cout << "Isosurface: nv=" << src.n_vertices() << " nf=" << src.n_faces() << "\n";
	if (src.n_faces() == 0) {
		std::cerr << "Error: random sample produced empty isosurface "
					 "(try different resolution / kmax)\n";
		return false;
	}

	mesh = periodizeMesh(src, hp);
	std::cout << "Periodized seed: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " half-period=" << hp[0] << "," << hp[1] << "," << hp[2] << "\n";
	return mesh.n_faces() > 0;
}

// Built-in level set functions
static std::function<double(double, double, double)>
getBuiltinLevelSet(const std::string& type, double Lx, double Ly, double Lz) {
	if (type == "gyroid") {
		return [Lx, Ly, Lz](double x, double y, double z) {
			double px = 2 * M_PI * x / Lx, py = 2 * M_PI * y / Ly, pz = 2 * M_PI * z / Lz;
			return sin(px) * cos(py) + sin(py) * cos(pz) + sin(pz) * cos(px);
		};
	} else if (type == "schwarzp" || type == "schwarz-p") {
		return [Lx, Ly, Lz](double x, double y, double z) {
			return cos(2 * M_PI * x / Lx) + cos(2 * M_PI * y / Ly) + cos(2 * M_PI * z / Lz);
		};
	} else if (type == "diamond" || type == "schwarzd" || type == "schwarz-d") {
		return [Lx, Ly, Lz](double x, double y, double z) {
			double px = 2 * M_PI * x / Lx, py = 2 * M_PI * y / Ly, pz = 2 * M_PI * z / Lz;
			return sin(px) * sin(py) * sin(pz) + sin(px) * cos(py) * cos(pz) +
				   cos(px) * sin(py) * cos(pz) + cos(px) * cos(py) * sin(pz);
		};
	}
	return nullptr;
}

// ──────────────────────────────────────────────────────────
// Subcommand: sample (extract isosurface from level set)
// ──────────────────────────────────────────────────────────

int cmdSample(const std::string& expression,
			  const std::string& output,
			  const std::string& hpStr,
			  const std::string& latticeStr,
			  int resolution,
			  bool noSplit,
			  bool randomMode,
			  int kmax,
			  double decay) {
	Eigen::Matrix3d latticeA = Eigen::Matrix3d::Identity();
	const bool useLattice = !latticeStr.empty();
	Vec3d hp;
	if (useLattice) {
		if (!parseLattice(latticeStr, latticeA))
			return 1;
		// Sample in the unit cube ξ∈[0,1)^3, then map x = A ξ.
		hp = Vec3d(0.5, 0.5, 0.5);
		std::cout << "Sampling in fractional coordinates, lattice A =\n" << latticeA << "\n";
	} else if (!parseVec3(hpStr, hp)) {
		return 1;
	}
	double Lx = 2.0 * hp[0], Ly = 2.0 * hp[1], Lz = 2.0 * hp[2];

	auto finishSample = [&](xtpms::PeriodicTriMesh& mesh) {
		if (useLattice) {
			mesh.setLattice(latticeA);
			mesh.transformVertices(latticeA);
		}
		saveMesh(mesh, output, noSplit);
		std::cout << "Saved: " << output << "\n";
	};

	std::function<double(double, double, double)> levelSet;

	if (randomMode) {
		xtpms::PeriodicTriMesh mesh;
		if (!makeRandomPeriodicMesh(mesh, hp, resolution, kmax, decay))
			return 1;
		finishSample(mesh);
		return 0;
	}

	// Try built-in name first
	levelSet = getBuiltinLevelSet(expression, Lx, Ly, Lz);
	if (!levelSet) {
		// Parse as tinyexpr expression with variables x, y, z
		// Expression assumes 2π-periodic: e.g. cos(x)+cos(y)+cos(z)
		// Auto-scale: x_expr = 2π * x_physical / period
		// Shared context owns the compiled expression (RAII te_free) so the lambda is safe even
		// if it outlives this scope.
		struct ExprCtx {
			double vx = 0, vy = 0, vz = 0, pi_val = M_PI;
			te_expr* expr = nullptr;
			~ExprCtx() {
				if (expr)
					te_free(expr);
			}
		};
		auto ctx = std::make_shared<ExprCtx>();
		te_variable vars[] = {
			{"x", &ctx->vx},
			{"y", &ctx->vy},
			{"z", &ctx->vz},
			{"pi", &ctx->pi_val},
		};
		int err = 0;
		ctx->expr = te_compile(expression.c_str(), vars, 4, &err);
		if (!ctx->expr) {
			std::cerr << "Error: cannot parse expression '" << expression << "' at position " << err
					  << "\n";
			return 1;
		}
		levelSet = [ctx, Lx, Ly, Lz](double x, double y, double z) {
			// Scale physical [0, L] → expression [0, 2π]
			ctx->vx = 2 * M_PI * x / Lx;
			ctx->vy = 2 * M_PI * y / Ly;
			ctx->vz = 2 * M_PI * z / Lz;
			return te_eval(ctx->expr);
		};
		std::cout << "Expression: " << expression << " (2pi-periodic, scaled to period " << Lx
				  << "x" << Ly << "x" << Lz << ")\n";
	}

	auto src = marchingCubesFromLevelSet(levelSet, hp, resolution);
	std::cout << "Isosurface: nv=" << src.n_vertices() << " nf=" << src.n_faces() << "\n";

	if (src.n_faces() == 0) {
		std::cerr << "Warning: no isosurface found (try different expression or resolution)\n";
		return 1;
	}

	auto mesh = periodizeMesh(src, hp);
	std::cout << "Periodized: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces() << "\n";
	finishSample(mesh);
	return 0;
}

// ──────────────────────────────────────────────────────────
// Main
// ──────────────────────────────────────────────────────────

int main(int argc, char** argv) {
	CLI::App app{"xtpms - Computational design of triply periodic minimal surfaces"};
	app.require_subcommand(1);

	std::string hpStr; // empty = auto-detect from bbox
	std::string latticeStr;

	// ── periodize ──
	auto* cmdP = app.add_subcommand("periodize", "Merge periodic boundary of a mesh");
	std::string pz_in, pz_out;
	bool pz_nosplit = false;
	cmdP->add_option("-i,--input", pz_in, "Input mesh (OBJ, STL, PLY, OFF)")->required();
	cmdP->add_option("-o,--output", pz_out, "Output OBJ")->required();
	cmdP->add_option("--half-period", hpStr, "Half-period x,y,z (orthogonal cell)");
	cmdP->add_option(
		"--lattice", latticeStr, "Period vectors ax,ay,az,bx,by,bz,cx,cy,cz (parallelepiped cell)");
	cmdP->add_flag("--no-split", pz_nosplit, "Skip split (use raw saveUnitCell instead)");

	// ── compute ──
	auto* cmdC = app.add_subcommand("compute", "Compute effective conductivity tensor");
	std::string cp_in;
	cmdC->add_option("-i,--input", cp_in, "Input mesh (OBJ, STL, PLY, OFF)")->required();
	cmdC->add_option("--half-period", hpStr, "Half-period x,y,z (orthogonal cell)");
	cmdC->add_option(
		"--lattice", latticeStr, "Period vectors ax,ay,az,bx,by,bz,cx,cy,cz (parallelepiped cell)");

	// ── optimize (also aliased as "generate") ──
	auto* cmdO = app.add_subcommand("optimize", "Optimize surface conductivity");
	auto* cmdG = app.add_subcommand(
		"generate", "Alias for optimize --objective apac (random seed if -i omitted)");
	std::string o_in, o_dir, o_obj = "apac";
	int o_iter = 100;
	double o_step = 10.0, o_mcf = 0.1, o_prec = 1.0;
	bool o_nosurg = false, o_nosplit = false, o_logSurgery = false;
	std::string o_sym = "none";
	int o_surgStart = 0, o_surgInt = 4, o_nfLimit = 100000, o_logH = 0;
	double o_surgTol = 25.0, o_ctol = 1e-4, o_aeps = 1.0, o_rscale = 1.0;
	int o_seedRes = 20, o_seedKmax = 2;
	double o_seedDecay = 2.0;
	cmdO->add_option("--objective",
					 o_obj,
					 "Expression over k00..k22, apac, iso (e.g. \"apac\", \"iso+k00\", "
					 "\"(k00-k11)^2+(k11-k22)^2\")")
		->default_val("apac");
	cmdO->add_option("-i,--input", o_in, "Input mesh (OBJ, STL, PLY, OFF)")->required();
	cmdG->add_option("-i,--input",
					 o_in,
					 "Seed mesh (OBJ/STL/PLY/OFF); omit to sample a random triperiodic seed");
	for (auto* cmd : {cmdO, cmdG}) {
		cmd->add_option("-o,--output-dir",
						o_dir,
						"Output directory (final.obj, iter_*.obj, mean_curvature_*.txt, ...)")
			->required();
		cmd->add_option("--half-period", hpStr, "Half-period x,y,z (orthogonal cell)");
		cmd->add_option("--lattice",
						latticeStr,
						"Period vectors ax,ay,az,bx,by,bz,cx,cy,cz (parallelepiped cell)");
		cmd->add_option("--max-iter", o_iter)->default_val(100);
		cmd->add_option("--max-step", o_step)->default_val(10.0);
		cmd->add_option("--mcf-weight", o_mcf)->default_val(0.1);
		cmd->add_option("--precondition",
						o_prec,
						"Laplace weight c in G=A-cL (larger=smoother; clamped to [0,20])")
			->default_val(1.0);
		cmd->add_option("--adaptive-eps", o_aeps, "Curvature-adaptive remesh")->default_val(1.0);
		cmd->add_option("--remesh-scale", o_rscale,
						"Multiplier on the auto remesh target edge length (<1 finer, >1 coarser)")
			->default_val(1.0);
		cmd->add_flag("--no-surgery", o_nosurg, "Disable singularity surgery");
		cmd->add_option("--surgery-start", o_surgStart, "First iter eligible for surgery")
			->default_val(0);
		cmd->add_option("--surgery-interval", o_surgInt)->default_val(4);
		cmd->add_option("--surgery-tol", o_surgTol)->default_val(25.0);
		cmd->add_option("--nf-limit", o_nfLimit, "Max face count before abort")
			->default_val(100000);
		cmd->add_option("--converge-tol", o_ctol)->default_val(1e-4);
		cmd->add_flag("--no-split", o_nosplit);
		cmd->add_option("--log-mean-curvature",
						o_logH,
						"Dump per-vertex mean curvature H every N iters after remesh (0=off)")
			->default_val(0);
		cmd->add_flag(
			"--log-surgery", o_logSurgery, "Dump before-surgery mesh (befsur_*.obj) to output-dir");
		cmd->add_option("--symmetry", o_sym,
						"Fundamental domain: none|ortho|1/8|cubic|oh|1/48")
				->default_val("none");
	}
	// Random-seed controls (used when generate omits -i)
	cmdG->add_option("-r,--resolution", o_seedRes, "MC resolution for random seed")
		->default_val(20);
	cmdG->add_option("--kmax", o_seedKmax, "Max Fourier frequency for random seed")->default_val(2);
	cmdG->add_option("--decay", o_seedDecay, "Fourier coefficient decay for random seed")
		->default_val(2.0);

	// ── sample ──
	auto* cmdS = app.add_subcommand("sample", "Sample isosurface from level set expression");
	std::string s_expr, s_out, s_hpStr = "1,1,1";
	int s_res = 20;
	bool s_nosplit = false, s_random = false;
	int s_kmax = 2;
	double s_decay = 2.0;
	cmdS->add_option("-e,--expression",
					 s_expr,
					 "Level set expression (x,y,z,pi) or built-in: gyroid|schwarzp|diamond");
	cmdS->add_option("-o,--output", s_out, "Output OBJ")->required();
	cmdS->add_option("--half-period", s_hpStr, "Half-period x,y,z (orthogonal cell)")
		->default_val("1,1,1");
	cmdS->add_option("--lattice",
					 latticeStr,
					 "Period vectors ax,ay,az,bx,by,bz,cx,cy,cz; sample in [0,1)^3 then map x=Aξ");
	cmdS->add_option("-r,--resolution", s_res)->default_val(20);
	cmdS->add_flag("--random", s_random, "Random triperiodic function (ignore -e)");
	cmdS->add_option("--kmax", s_kmax, "Max frequency index for --random")->default_val(2);
	cmdS->add_option("--decay", s_decay, "Coefficient decay exponent for --random")
		->default_val(2.0);
	cmdS->add_flag("--no-split", s_nosplit);

	// ── conj ──
	auto* cmdJ = app.add_subcommand(
		"conj", "Compute conjugate surface from minimal surface fundamental domain");
	std::string cj_in, cj_out;
	double cj_theta = 90.0;
	cmdJ->add_option("-i,--input", cj_in, "Input mesh (OBJ, STL, PLY, OFF; fundamental domain)")
		->required();
	cmdJ->add_option("-o,--output", cj_out, "Output OBJ")->default_val("");
	cmdJ->add_option(
			"--theta", cj_theta, "Bonnet rotation angle (degrees, default 90=pure conjugate)")
		->default_val(90.0);

	// ── mcfvol: area-minimising flow with an enclosed-volume constraint ──
	auto* cmdM = app.add_subcommand(
		"mcfvol", "Mean-curvature flow with an enclosed-volume constraint (no ADC)");
	std::string mv_in, mv_dir;
	int mv_iter = 1500, mv_save = 100, mv_remesh = 1, mv_nfLimit = 500000;
	double mv_step = 0.25, mv_mcf = 1.0, mv_vrelax = 0.0;
	double mv_target = std::numeric_limits<double>::quiet_NaN();
	bool mv_nosurg = true;
	cmdM->add_option("-i,--input", mv_in, "Input mesh (OBJ, STL, PLY, OFF)")->required();
	cmdM->add_option("-o,--output", mv_dir, "Output directory")->required();
	cmdM->add_option("--half-period", hpStr, "Half-period x,y,z (orthogonal cell)");
	cmdM->add_option(
		"--lattice", latticeStr, "Period vectors ax,ay,az,bx,by,bz,cx,cy,cz (parallelepiped cell)");
	cmdM->add_option("--max-iter", mv_iter, "Iterations")->default_val(1500);
	cmdM->add_option("--max-step", mv_step, "Step size")->default_val(0.25);
	cmdM->add_option("--mcf-weight", mv_mcf, "MCF weight (step direction magnitude)")
		->default_val(1.0);
	cmdM->add_option("--volume-relax", mv_vrelax,
			"Proportional volume-drift feedback (0 = pure projection: s1 + lam s0 = 0)")
		->default_val(0.0);
	cmdM->add_option("--volume-target", mv_target,
			"Target enclosed volume (default: keep the volume of the input)")
		->default_val(std::numeric_limits<double>::quiet_NaN());
	cmdM->add_option("--remesh-interval", mv_remesh, "Remesh every N iterations")
		->default_val(1);
	cmdM->add_option("--save-interval", mv_save, "Save every N iterations")->default_val(100);
	cmdM->add_option("--nf-limit", mv_nfLimit, "Abort above this face count")
		->default_val(500000);
	cmdM->add_flag("--no-surgery", mv_nosurg, "Disable surgery")->default_val(true);

	CLI11_PARSE(app, argc, argv);

	if (cmdP->parsed())
		return cmdPeriodize(pz_in, pz_out, hpStr, latticeStr, pz_nosplit);
	if (cmdC->parsed())
		return cmdCompute(cp_in, hpStr, latticeStr);
	if (cmdO->parsed() || cmdG->parsed()) {
		if (cmdG->parsed())
			o_obj = "apac"; // generate always uses apac objective
		xtpms::PeriodicTriMesh mesh;
		if (o_in.empty()) {
			if (!latticeStr.empty()) {
				Eigen::Matrix3d A;
				if (!parseLattice(latticeStr, A))
					return 1;
				Vec3d hp(0.5, 0.5, 0.5);
				std::cout << "No seed mesh given; sampling random triperiodic surface in "
							 "fractional coordinates, then mapping by lattice\n";
				if (!makeRandomPeriodicMesh(mesh, hp, o_seedRes, o_seedKmax, o_seedDecay))
					return 1;
				mesh.setLattice(A);
				mesh.transformVertices(A);
			} else {
				Vec3d hp;
				if (!parseVec3((hpStr.empty() || hpStr == "auto") ? std::string("1,1,1") : hpStr,
							   hp))
					return 1;
				std::cout << "No seed mesh given; sampling random triperiodic surface "
							 "(half-period "
						  << hp[0] << "," << hp[1] << "," << hp[2] << ")\n";
				if (!makeRandomPeriodicMesh(mesh, hp, o_seedRes, o_seedKmax, o_seedDecay))
					return 1;
			}
		} else if (!loadPeriodicMesh(mesh, o_in, hpStr, latticeStr)) {
			return 1;
		}
		return cmdOptimize(mesh,
						   o_dir,
						   o_obj,
						   o_iter,
						   o_step,
						   o_mcf,
						   o_prec,
						   o_aeps,
						   o_rscale,
						   !o_nosurg,
						   o_surgStart,
						   o_surgInt,
						   o_surgTol,
						   o_nfLimit,
						   o_ctol,
						   o_nosplit,
						   o_logH,
						   o_logSurgery,
						   o_sym == "ortho" || o_sym == "1/8" || o_sym == "cubic" ||
							   o_sym == "oh" || o_sym == "1/48",
						   (o_sym == "cubic" || o_sym == "oh" || o_sym == "1/48")
							   ? xtpms::OrthoSymmetryMode::Cubic48
							   : xtpms::OrthoSymmetryMode::Eighth);
	}
	if (cmdM->parsed()) {
		xtpms::PeriodicTriMesh mesh;
		if (!loadPeriodicMesh(mesh, mv_in, hpStr, latticeStr))
			return 1;
		std::error_code ec;
		std::filesystem::create_directories(mv_dir, ec);
		xtpms::McfVolumeOptions o;
		o.maxIter = mv_iter;
		o.maxStep = mv_step;
		o.mcfWeight = mv_mcf;
		o.volumeRelax = mv_vrelax;
		o.volumeTarget = mv_target;
		o.remeshInterval = mv_remesh;
		o.enableSurgery = !mv_nosurg;
		o.nfLimit = mv_nfLimit;
		o.outputDir = mv_dir;
		o.saveInterval = mv_save;
		o.remeshOpts.failureDumpDir = mv_dir;
		std::cout << "mcfvol: nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
				  << " maxIter=" << mv_iter << " maxStep=" << mv_step
				  << " mcfWeight=" << mv_mcf << " volumeRelax=" << mv_vrelax << "\n";
		xtpms::runMcfVolumeTPMS(mesh, o);
		return 0;
	}
	if (cmdS->parsed())
		return cmdSample(
			s_expr, s_out, s_hpStr, latticeStr, s_res, s_nosplit, s_random, s_kmax, s_decay);
	if (cmdJ->parsed()) {
		xtpms::DefaultTriMesh mesh;
		if (!OpenMesh::IO::read_mesh(mesh, cj_in)) {
			std::cerr << "Error: cannot read " << cj_in << "\n";
			return 1;
		}
		std::string out =
			cj_out.empty() ? cj_in.substr(0, cj_in.find_last_of('.')) + ".conj.obj" : cj_out;
		return xtpms::computeConjugateSurface(mesh, out, cj_theta) ? 0 : 1;
	}
	return 0;
}
