#include <gtest/gtest.h>

#include <OpenMesh/Core/IO/MeshIO.hh>
#include <Eigen/Dense>

#include "AsymptoticConductivity.h"
#include "MarchingCubes.h"
#include "PeriodicMesh.h"
#include "PeriodicRemesh.h"
#include "SymmetryPatch.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

using Vec3d = xtpms::PeriodicTriMesh::Vec3d;
using LevelSetFunc = std::function<double(double, double, double)>;

std::filesystem::path mediaRoot() {
	return std::filesystem::path(
		R"(C:\Users\zhangdi\AppData\Local\Cursor\AgentStores\cursor_agent_stores)"
		R"(\bc-057c7ea2-4345-4112-bc07-21f76a00781e\files\media)");
}

std::filesystem::path seedsDir() { return mediaRoot() / "symmetric-seeds"; }

int countBoundaryEdges(const xtpms::PeriodicTriMesh& mesh) {
	int n = 0;
	for (auto eh : mesh.edges())
		if (mesh.is_boundary(eh))
			++n;
	return n;
}

int eulerChi(const xtpms::PeriodicTriMesh& mesh) {
	return static_cast<int>(mesh.n_vertices()) - static_cast<int>(mesh.n_edges()) +
		   static_cast<int>(mesh.n_faces());
}

int genusFromChi(int chi) {
	// Closed orientable: χ = 2 − 2g  ⇒  g = 1 − χ/2
	return 1 - chi / 2;
}

double meanEdgeLength(const xtpms::PeriodicTriMesh& mesh) {
	// Must use the period-short image. Euclidean |b-a| inflates the mean by counting
	// period-seam edges 0↔L as length ~L, which then makes remesh targetLength far too
	// large and collapse eats thin tubes (edge_frame 1140→84).
	double sum = 0.0;
	int n = 0;
	for (auto eh : mesh.edges()) {
		auto he = mesh.halfedge_handle(eh, 0);
		sum += mesh
				   .wrapVector(mesh.point(mesh.to_vertex_handle(he)) -
							   mesh.point(mesh.from_vertex_handle(he)))
				   .norm();
		++n;
	}
	return n > 0 ? sum / n : 0.05;
}

double meshApac(xtpms::PeriodicTriMesh& mesh) {
	if (mesh.n_faces() == 0 || countBoundaryEdges(mesh) > 0)
		return std::numeric_limits<double>::quiet_NaN();
	auto geom = xtpms::computeVertexGeometry(mesh);
	Eigen::MatrixX3d u;
	return xtpms::solveAsymptoticConductivity(mesh, geom, u).trace() / 3.0;
}

xtpms::DefaultTriMesh makeTPMSMC(const Vec3d& halfPeriod, const LevelSetFunc& func, int res) {
	using namespace xtpms;
	const double Lx = 2.0 * static_cast<double>(halfPeriod[0]);
	const double Ly = 2.0 * static_cast<double>(halfPeriod[1]);
	const double Lz = 2.0 * static_cast<double>(halfPeriod[2]);
	const int nx = res, ny = res, nz = res;
	const int Np = res + 1;
	const double dx = Lx / nx, dy = Ly / ny, dz = Lz / nz;

	std::vector<LevelSetNode> nodes(static_cast<std::size_t>(Np * Np * Np));
	for (int k = 0; k <= nz; ++k) {
		for (int j = 0; j <= ny; ++j) {
			for (int i = 0; i <= nx; ++i) {
				const double x = i * dx, y = j * dy, z = k * dz;
				const int id = i + Np * (j + Np * k);
				nodes[static_cast<std::size_t>(id)] = {x, y, z, func(x, y, z)};
			}
		}
	}

	SparseVoxelCornerMap voxels;
	for (int k = 0; k < nz; ++k) {
		for (int j = 0; j < ny; ++j) {
			for (int i = 0; i < nx; ++i) {
				VoxelCornerNodeIndices c{};
				c[0] = static_cast<std::size_t>(i + Np * (j + Np * k));
				c[1] = static_cast<std::size_t>((i + 1) + Np * (j + Np * k));
				c[2] = static_cast<std::size_t>((i + 1) + Np * ((j + 1) + Np * k));
				c[3] = static_cast<std::size_t>(i + Np * ((j + 1) + Np * k));
				c[4] = static_cast<std::size_t>(i + Np * (j + Np * (k + 1)));
				c[5] = static_cast<std::size_t>((i + 1) + Np * (j + Np * (k + 1)));
				c[6] = static_cast<std::size_t>((i + 1) + Np * ((j + 1) + Np * (k + 1)));
				c[7] = static_cast<std::size_t>(i + Np * ((j + 1) + Np * (k + 1)));
				voxels[{static_cast<std::int32_t>(i), static_cast<std::int32_t>(j),
						static_cast<std::int32_t>(k)}] = c;
			}
		}
	}

	DefaultTriMesh mesh;
	ExtractMarchingCubesOptions mcOpts;
	mcOpts.weldSharedEdges = true;
	marchingCubesExtractToTriMesh(voxels, nodes, 0.0, mesh, mcOpts);
	return mesh;
}

xtpms::PeriodicTriMesh makeClosedTPMS(const Vec3d& hp, const xtpms::DefaultTriMesh& src) {
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(hp);
	for (auto v_it = src.vertices_begin(); v_it != src.vertices_end(); ++v_it)
		mesh.add_vertex(src.point(*v_it));
	for (auto f_it = src.faces_begin(); f_it != src.faces_end(); ++f_it) {
		auto fv = src.cfv_iter(*f_it);
		int a = (*fv).idx();
		++fv;
		int b = (*fv).idx();
		++fv;
		int c = (*fv).idx();
		mesh.add_face(xtpms::PeriodicTriMesh::VertexHandle(a),
					  xtpms::PeriodicTriMesh::VertexHandle(b),
					  xtpms::PeriodicTriMesh::VertexHandle(c));
	}
	xtpms::MergeBoundaryOptions mopt;
	mesh.mergePeriodBoundary(mopt);
	return mesh;
}

xtpms::PeriodicTriMesh makeFromLevelSet(const Vec3d& hp, const LevelSetFunc& f, int res) {
	return makeClosedTPMS(hp, makeTPMSMC(hp, f, res));
}

// Distance² to nearest of the 12 cube edges of [0,L]^3 (period-aware via min image on axes).
double dist2CubeEdge(double x, double y, double z, double L) {
	auto wrap01 = [L](double t) {
		t = std::fmod(t, L);
		if (t < 0)
			t += L;
		return t;
	};
	x = wrap01(x);
	y = wrap01(y);
	z = wrap01(z);
	auto dLine = [](double a, double b) { return a * a + b * b; };
	const double dx0 = std::min(x, L - x);
	const double dy0 = std::min(y, L - y);
	const double dz0 = std::min(z, L - z);
	// Edges // x (y∈{0,L}, z∈{0,L}) → after wrap, dist to (y=0 or L) and (z=0 or L)
	const double ex = dLine(dy0, dz0);
	const double ey = dLine(dx0, dz0);
	const double ez = dLine(dx0, dy0);
	return std::min(ex, std::min(ey, ez));
}

struct SeedSpec {
	const char* id;
	const char* titleZh;
	// Axis-aligned centre mirrors (Eighth / Oh). Surfaces that only have diagonal
	//{110} mirrors (Schwarz D) must leave these false — shifting the origin cannot
	// create {100} mirrors the level set does not have.
	bool eighthCompatible;
	bool ohCompatible;
	LevelSetFunc levelSet;
};

std::vector<SeedSpec> catalog(double L) {
	const double cx = 0.5 * L, cy = 0.5 * L, cz = 0.5 * L;
	std::vector<SeedSpec> out;

	out.push_back({"cyl_thin", "细等径轴圆柱", true, true,
				   [=](double x, double y, double z) {
					   const double dx = x - cx, dy = y - cy, dz = z - cz;
					   // r=0.20 @ res20 left open seams after period merge; 0.24 is safe.
					   const double r2 = 0.24 * 0.24;
					   return std::min({dy * dy + dz * dz, dx * dx + dz * dz, dx * dx + dy * dy}) -
							  r2;
				   }});

	out.push_back({"cyl_thick", "粗等径轴圆柱", true, true,
				   [=](double x, double y, double z) {
					   const double dx = x - cx, dy = y - cy, dz = z - cz;
					   const double r2 = 0.34 * 0.34;
					   return std::min({dy * dy + dz * dz, dx * dx + dz * dz, dx * dx + dy * dy}) -
							  r2;
				   }});

	out.push_back({"cyl_uneven", "不等径轴圆柱(仅1/8)", true, false,
				   [=](double x, double y, double z) {
					   const double dx = x - cx, dy = y - cy, dz = z - cz;
					   const double cxv = dy * dy + dz * dz - 0.18 * 0.18;
					   const double cyv = dx * dx + dz * dz - 0.28 * 0.28;
					   const double czv = dx * dx + dy * dy - 0.36 * 0.36;
					   return std::min({cxv, cyv, czv});
				   }});

	out.push_back({"cyl_bulge", "带轴向鼓包圆柱", true, true,
				   [=](double x, double y, double z) {
					   const double dx = x - cx, dy = y - cy, dz = z - cz;
					   auto rAx = [&](double t) {
						   return 0.22 * (1.0 + 0.40 * std::cos(4.0 * M_PI * t / L));
					   };
					   const double rx = rAx(x), ry = rAx(y), rz = rAx(z);
					   const double cxv = dy * dy + dz * dz - rx * rx;
					   const double cyv = dx * dx + dz * dz - ry * ry;
					   const double czv = dx * dx + dy * dy - rz * rz;
					   return std::min({cxv, cyv, czv});
				   }});

	out.push_back({"sphere_bcc", "体心球网络", true, true,
				   [=](double x, double y, double z) {
					   // BCC: corner (periodic origin) + body centre. Corner↔body = √3/2≈0.866,
					   // so r>0.433 for overlap (connected). Also add thin BCC bond tubes.
					   auto d2per = [L](double x0, double y0, double z0, double px, double py,
										double pz) {
						   auto wrap = [L](double d) {
							   d = std::fmod(d + 0.5 * L, L);
							   if (d < 0)
								   d += L;
							   return d - 0.5 * L;
						   };
						   const double dx = wrap(x0 - px);
						   const double dy = wrap(y0 - py);
						   const double dz = wrap(z0 - pz);
						   return dx * dx + dy * dy + dz * dz;
					   };
					   const double rNode2 = 0.48 * 0.48;
					   const double dCorner = d2per(x, y, z, 0.0, 0.0, 0.0);
					   const double dBody = d2per(x, y, z, cx, cy, cz);
					   return std::min(dCorner, dBody) - rNode2;
				   }});

	out.push_back({"edge_frame", "立方体棱框管", true, true,
				   [=](double x, double y, double z) {
					   const double r2 = 0.12 * 0.12;
					   return dist2CubeEdge(x, y, z, L) - r2;
				   }});

	out.push_back({"body_node_3cyl", "三圆柱+体心节点", true, true,
				   [=](double x, double y, double z) {
					   const double dx = x - cx, dy = y - cy, dz = z - cz;
					   const double rCyl2 = 0.18 * 0.18;
					   const double rNode2 = 0.32 * 0.32;
					   const double cyl =
						   std::min({dy * dy + dz * dz, dx * dx + dz * dz, dx * dx + dy * dy}) -
						   rCyl2;
					   const double node = dx * dx + dy * dy + dz * dz - rNode2;
					   return std::min(cyl, node);
				   }});

	// Schwarz D (Pn-3m): diagonal {110} mirrors + inversion through the cell centre.
	// NOT invariant under axis-aligned mirrors at L/2 for any origin offset — checked
	// offsets k/8 and 45° in-plane rotations; axis asym stays O(1). Do not force 1/8/Oh.
	out.push_back({"schwarz_d", "Schwarz D(仅none)", false, false,
				   [=](double x, double y, double z) {
					   const double px = 2.0 * M_PI * x / L, py = 2.0 * M_PI * y / L,
									pz = 2.0 * M_PI * z / L;
					   return std::sin(px) * std::sin(py) * std::sin(pz) +
							  std::sin(px) * std::cos(py) * std::cos(pz) +
							  std::cos(px) * std::sin(py) * std::cos(pz) +
							  std::cos(px) * std::cos(py) * std::sin(pz);
				   }});

	out.push_back({"neovius", "Neovius", true, true,
				   [=](double x, double y, double z) {
					   const double cxv = std::cos(2.0 * M_PI * x / L);
					   const double cyv = std::cos(2.0 * M_PI * y / L);
					   const double czv = std::cos(2.0 * M_PI * z / L);
					   return 3.0 * (cxv + cyv + czv) + 4.0 * cxv * cyv * czv;
				   }});

	out.push_back({"p_double", "倍频通道(2×P)", true, true,
				   [=](double x, double y, double z) {
					   // Period-L/2 Schwarz P tiled in the unit cell → more tunnels.
					   return std::cos(4.0 * M_PI * x / L) + std::cos(4.0 * M_PI * y / L) +
							  std::cos(4.0 * M_PI * z / L);
				   }});

	return out;
}

bool orbitExpand(xtpms::PeriodicTriMesh& mesh, xtpms::OrthoSymmetryMode mode,
				 xtpms::SymRebuildStats* stats) {
	xtpms::SymmetryPatch sym;
	sym.enabled = true;
	sym.mode = mode;
	sym.rebuild(mesh, stats);
	return countBoundaryEdges(mesh) == 0 && mesh.n_faces() > 0;
}

int countRollbackDumps(const std::filesystem::path& dir) {
	if (!std::filesystem::exists(dir))
		return 0;
	int n = 0;
	for (auto& e : std::filesystem::directory_iterator(dir)) {
		const auto name = e.path().filename().string();
		if (name.find("rollback_iter") != std::string::npos &&
			name.find("_prerebuild.obj") != std::string::npos)
			++n;
	}
	return n;
}

struct RunRow {
	std::string seedId;
	std::string mode; // none | 1/8 | Oh/48
	int chi0 = 0, chi1 = 0;
	int g0 = 0, g1 = 0;
	double aac0 = 0.0, aac1 = 0.0;
	int rollbacks = 0;
	int rebuildRejected = 0;
	bool rebuildOk = true;
	bool closed = true;
	double runtimeSec = 0.0;
	int nv0 = 0, nf0 = 0, nv1 = 0, nf1 = 0;
	int completedIters = 0;
	int safetyRestores = 0;
};

} // namespace

TEST(SymmetricSeeds, CatalogSweep) {
	const Vec3d hp(0.5, 0.5, 0.5);
	const double L = 1.0;
	// res=24: Schwarz D seed had dozens of degenerate faces; sphere_bcc remesh→rebuild opened.
	// res=32 is enough without adaptive remesh exploding face counts.
	const int mcRes = 32;
	const int maxIter = (std::getenv("XTPMS_SYM_SEEDS_QUICK") != nullptr) ? 20 : 200;

	const auto outRoot = seedsDir();
	std::filesystem::create_directories(outRoot);
	std::filesystem::create_directories(mediaRoot());

	auto seeds = catalog(L);
	std::vector<RunRow> rows;
	rows.reserve(seeds.size() * 3);

	std::ofstream metrics((outRoot / "metrics.csv").string());
	ASSERT_TRUE(static_cast<bool>(metrics));
	metrics << "seed,mode,chi0,genus0,aac0,chi1,genus1,aac1,rollbacks,rebuildRejected,"
			   "rebuildOk,closed,runtime_s,nv0,nf0,nv1,nf1,iters,safetyRestores\n";

	for (const auto& spec : seeds) {
		std::cout << "\n========== seed " << spec.id << " (" << spec.titleZh << ") ==========\n";
		auto raw = makeFromLevelSet(hp, spec.levelSet, mcRes);
		if (raw.n_faces() == 0 || countBoundaryEdges(raw) > 0) {
			std::cout << "[seed] SKIP " << spec.id << " empty/open after MC+merge"
					  << " nf=" << raw.n_faces() << " bnd=" << countBoundaryEdges(raw) << "\n";
			continue;
		}

		// Seed: prefer Oh orbit when compatible; else 1/8; else keep raw MC (no axis-mirror force).
		xtpms::SymRebuildStats seedStats;
		auto seedMesh = raw;
		bool seedRebuildOk = true;
		if (spec.ohCompatible) {
			seedRebuildOk =
				orbitExpand(seedMesh, xtpms::OrthoSymmetryMode::Cubic48, &seedStats);
		} else if (spec.eighthCompatible) {
			seedRebuildOk =
				orbitExpand(seedMesh, xtpms::OrthoSymmetryMode::Eighth, &seedStats);
		} else {
			std::cout << "[seed] " << spec.id
					  << " no axis-mirror orbit (diagonal-only / incompatible)\n";
			seedStats = {};
		}
		std::cout << "[seed] " << spec.id << " rebuildOk=" << seedRebuildOk
				  << " rejected=" << seedStats.rejected << " chi=" << eulerChi(seedMesh)
				  << " nv=" << seedMesh.n_vertices() << " nf=" << seedMesh.n_faces() << "\n";
		if (!seedRebuildOk) {
			std::cout << "[seed] SKIP " << spec.id << " orbit expand failed\n";
			continue;
		}

		const auto seedPath = outRoot / (std::string(spec.id) + "_seed.obj");
		seedMesh.saveUnitCell(seedPath.string(), /*split=*/false);

		// 1/8-expanded copy when Eighth-compatible (and not already that mesh).
		xtpms::PeriodicTriMesh seedEighth = raw;
		if (spec.eighthCompatible) {
			if (spec.ohCompatible) {
				xtpms::SymRebuildStats st8;
				if (!orbitExpand(seedEighth, xtpms::OrthoSymmetryMode::Eighth, &st8)) {
					std::cout << "[seed] WARN " << spec.id
							  << " 1/8 expand failed; reuse Oh seed for Ortho runs\n";
					seedEighth = seedMesh;
				} else {
					seedEighth.saveUnitCell(
						(outRoot / (std::string(spec.id) + "_seed_eighth.obj")).string(),
						/*split=*/false);
				}
			} else {
				seedEighth = seedMesh;
			}
		}

		struct ModeRun {
			const char* tag;
			xtpms::RemeshSymmetry remeshSym;
			const xtpms::PeriodicTriMesh* seed;
		};
		const ModeRun modes[] = {
			{"none", xtpms::RemeshSymmetry::None, &seedMesh},
			{"1_8", xtpms::RemeshSymmetry::Ortho, &seedEighth},
			{"Oh48", xtpms::RemeshSymmetry::Cubic, &seedMesh},
		};

		for (const auto& mr : modes) {
			if (mr.remeshSym == xtpms::RemeshSymmetry::Ortho && !spec.eighthCompatible) {
				std::cout << "[run] SKIP " << spec.id
						  << " / 1_8 (no axis-mirror symmetry; not forced)\n";
				continue;
			}
			if (mr.remeshSym == xtpms::RemeshSymmetry::Cubic && !spec.ohCompatible) {
				std::cout << "[run] SKIP " << spec.id << " / Oh48 (seed not Oh-symmetric)\n";
				continue;
			}

			auto mesh = *mr.seed;
			const int chi0 = eulerChi(mesh);
			const int g0 = genusFromChi(chi0);
			const int nv0 = static_cast<int>(mesh.n_vertices());
			const int nf0 = static_cast<int>(mesh.n_faces());
			double aac0 = meshApac(mesh);

			const double avgEdgeWrap = meanEdgeLength(mesh);
			const auto runDir = outRoot / (std::string(spec.id) + "_" + mr.tag);
			std::filesystem::create_directories(runDir);

			xtpms::TailorADCOptions opts;
			opts.objectiveType = "apac";
			opts.enableRemesh = true;
			opts.remeshInterval = 5;
			// Surgery on fine wrapped-mean meshes hangs / genus-jumps; Oh already off.
			opts.enableSurgery = false;
			opts.maxIter = maxIter;
			opts.convergeTol = 1e-5;
			opts.stepTol = 1e-3;
			opts.maxStep = 0.05;
			opts.mcfWeight = 0.1;
			opts.preconditionStrength = 1.0;
			opts.nfLimit = 300000;
			opts.remeshOpts.symmetry = mr.remeshSym;
			opts.remeshOpts.outerIter = 1;
			opts.remeshOpts.innerIter = 5;
			// Remesh target = library default scale (period^(1/3)*0.1), NOT Euclidean mean
			// edge (period seams inflate it → edge_frame 1140→84). adaptiveEps=0 avoids
			// fine-MC + adaptive face explosion. Surgery off (hangs on these meshes).
			const double tgt = 0.1; // == defaultRemeshOptions for unit cubic cell
			opts.remeshOpts.targetLength = tgt;
			opts.remeshOpts.minLength = tgt * 0.1;
			opts.remeshOpts.adaptiveEps = 0.0;
			opts.outputDir = runDir.string();
			opts.remeshOpts.failureDumpDir = runDir.string();
			opts.saveInterval = maxIter;

			xtpms::SymRebuildStats warmStats;
			bool rebuildOk = true;
			int rebuildRejected = 0;
			if (mr.remeshSym != xtpms::RemeshSymmetry::None) {
				xtpms::SymmetryPatch warm;
				warm.enabled = true;
				warm.mode = xtpms::orthoModeFor(mr.remeshSym);
				warm.rebuild(mesh, &warmStats);
				rebuildOk = countBoundaryEdges(mesh) == 0 && mesh.n_faces() > 0;
				rebuildRejected = warmStats.rejected;
				opts.remeshOpts.inheritedSymLocks = warm.exportRemeshLocks();
			}

			std::cout << std::setprecision(8) << "[run] " << spec.id << " / " << mr.tag
					  << " chi0=" << chi0 << " aac0=" << aac0
					  << " meanE_wrap=" << avgEdgeWrap << " remeshTarget=0.1"
					  << " maxIter=" << maxIter << "\n";

			const auto t0 = std::chrono::steady_clock::now();
			if (rebuildOk)
				xtpms::tailorADC(mesh, opts);
			const double sec =
				std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

			const int chi1 = eulerChi(mesh);
			const int g1 = genusFromChi(chi1);
			const int bnd = countBoundaryEdges(mesh);
			const double aac1 = (bnd == 0) ? meshApac(mesh) : std::numeric_limits<double>::quiet_NaN();
			const int rollbacks = countRollbackDumps(runDir);

			const auto finalPath = outRoot / (std::string(spec.id) + "_" + mr.tag + "_final.obj");
			mesh.saveUnitCell(finalPath.string(), /*split=*/false);
			if (std::filesystem::exists(runDir / "final.obj")) {
				std::error_code ec;
				std::filesystem::copy_file(runDir / "final.obj", finalPath,
										   std::filesystem::copy_options::overwrite_existing, ec);
			}

			RunRow row;
			row.seedId = spec.id;
			row.mode = (mr.remeshSym == xtpms::RemeshSymmetry::None)	  ? "none"
					   : (mr.remeshSym == xtpms::RemeshSymmetry::Ortho) ? "1/8"
																	   : "Oh/48";
			row.chi0 = chi0;
			row.chi1 = chi1;
			row.g0 = g0;
			row.g1 = g1;
			row.aac0 = aac0;
			row.aac1 = aac1;
			row.rollbacks = rollbacks;
			row.rebuildRejected = rebuildRejected;
			row.rebuildOk = rebuildOk;
			row.closed = (bnd == 0);
			row.runtimeSec = sec;
			row.nv0 = nv0;
			row.nf0 = nf0;
			row.nv1 = static_cast<int>(mesh.n_vertices());
			row.nf1 = static_cast<int>(mesh.n_faces());
			row.completedIters = opts.completedIters;
			row.safetyRestores = opts.safetyRestoreCount;
			rows.push_back(row);

			metrics << row.seedId << "," << row.mode << "," << row.chi0 << "," << row.g0 << ","
					<< std::setprecision(10) << row.aac0 << "," << row.chi1 << "," << row.g1 << ","
					<< row.aac1 << "," << row.rollbacks << "," << row.rebuildRejected << ","
					<< (row.rebuildOk ? 1 : 0) << "," << (row.closed ? 1 : 0) << ","
					<< row.runtimeSec << "," << row.nv0 << "," << row.nf0 << "," << row.nv1 << ","
					<< row.nf1 << "," << row.completedIters << "," << row.safetyRestores << "\n";
			metrics.flush();

			std::cout << std::setprecision(8) << "[done] " << spec.id << " / " << mr.tag
					  << " AAC=" << aac1 << " chi " << chi0 << "->" << chi1
					  << " iters=" << row.completedIters << " rollbacks=" << rollbacks
					  << " safety=" << row.safetyRestores << " rejected=" << rebuildRejected
					  << " closed=" << (bnd == 0) << " t=" << sec << "s\n";
		}
	}

	// Compact summary for the report writer.
	std::ofstream sum((outRoot / "summary.txt").string());
	sum << std::setprecision(8);
	sum << "maxIter=" << maxIter
		<< " remesh=target0.1+featureLocks surgery=off mcRes=" << mcRes << "\n";
	for (const auto& r : rows) {
		sum << r.seedId << "\t" << r.mode << "\tAAC " << r.aac0 << "->" << r.aac1 << "\tchi "
			<< r.chi0 << "->" << r.chi1 << " (g " << r.g0 << "->" << r.g1 << ")\titers="
			<< r.completedIters << "\trollbacks=" << r.rollbacks
			<< "\tsafety=" << r.safetyRestores << "\trejected=" << r.rebuildRejected
			<< "\tok=" << r.rebuildOk << "\tclosed=" << r.closed << "\tt=" << r.runtimeSec
			<< "s\tnv " << r.nv0 << "->" << r.nv1 << "\n";
	}

	EXPECT_FALSE(rows.empty());
	int nClosed = 0;
	for (const auto& r : rows)
		if (r.closed)
			++nClosed;
	EXPECT_GT(nClosed, 0);
}
