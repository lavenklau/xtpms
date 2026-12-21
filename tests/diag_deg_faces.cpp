// Remesh / short-ADC probe for near-zero faces (Oh48 seeds).
#include "AsymptoticConductivity.h"
#include "PeriodicMesh.h"
#include "PeriodicRemesh.h"
#include "SymmetryPatch.h"

#include <OpenMesh/Core/IO/MeshIO.hh>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

using Mesh = xtpms::PeriodicTriMesh;

static bool loadObj(const std::filesystem::path& path, Mesh& mesh) {
	xtpms::DefaultTriMesh tmp;
	OpenMesh::IO::Options ropt;
	if (!OpenMesh::IO::read_mesh(tmp, path.string(), ropt))
		return false;
	mesh = Mesh{};
	mesh.setHalfPeriod(Mesh::Vec3d(0.5, 0.5, 0.5));
	for (auto v = tmp.vertices_begin(); v != tmp.vertices_end(); ++v)
		mesh.add_vertex(tmp.point(*v));
	for (auto f = tmp.faces_begin(); f != tmp.faces_end(); ++f) {
		auto fv = tmp.cfv_iter(*f);
		int a = (*fv).idx();
		++fv;
		int b = (*fv).idx();
		++fv;
		int c = (*fv).idx();
		mesh.add_face(Mesh::VertexHandle(a), Mesh::VertexHandle(b), Mesh::VertexHandle(c));
	}
	return mesh.n_faces() > 0;
}

static int remeshOnly(Mesh& mesh, const std::filesystem::path& outDir, double h) {
	_putenv_s("XTPMS_DUMP_DEG_FACES", "1");
	_putenv_s("XTPMS_DUMP_DEG_PATH", (outDir / "deg_faces_dump.txt").string().c_str());
	_putenv_s("XTPMS_DUMP_DEG_STAGES", "1");
	_putenv_s("XTPMS_DUMP_DEG_DIR", outDir.string().c_str());
	_putenv_s("XTPMS_DUMP_DEG_MINAREA", "3.24e-08");

	xtpms::RemeshOptions ro;
	ro.symmetry = xtpms::RemeshSymmetry::Cubic;
	ro.outerIter = 1;
	ro.innerIter = 5;
	ro.targetLength = h;
	ro.minLength = 0.25 * h;
	ro.adaptiveEps = 0.0;
	ro.debugOutputDir = outDir.string();

	xtpms::resetMeshScrubCounters();
	const bool ok = xtpms::delaunayRemesh(mesh, ro);
	const auto scrub = xtpms::meshScrubCountersSnapshot();
	std::cout << "remesh ok=" << ok << " nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " degFires=" << scrub.degenerateFires
			  << " degDel=" << scrub.degenerateFacesDeleted << std::endl;
	return ok ? 0 : 2;
}

static int shortAdc(Mesh& mesh, const std::filesystem::path& outDir, double h) {
	_putenv_s("XTPMS_DUMP_DEG_FACES", "1");
	_putenv_s("XTPMS_DUMP_DEG_PATH", (outDir / "deg_faces_dump.txt").string().c_str());
	_putenv_s("XTPMS_DUMP_DEG_STAGES", "1");
	_putenv_s("XTPMS_DUMP_DEG_DIR", outDir.string().c_str());
	_putenv_s("XTPMS_DUMP_DEG_MINAREA", "3.24e-08");

	xtpms::SymmetryPatch warm;
	warm.enabled = true;
	warm.mode = xtpms::OrthoSymmetryMode::Cubic48;
	warm.rebuild(mesh, nullptr);

	xtpms::TailorADCOptions opts;
	opts.objectiveType = "apac";
	opts.enableRemesh = true;
	opts.remeshInterval = 5;
	opts.enableSurgery = false;
	opts.maxIter = 40;
	opts.convergeTol = 1e-5;
	opts.stepTol = 1e-3;
	opts.maxStep = 0.05;
	opts.mcfWeight = 0.1;
	opts.preconditionStrength = 1.0;
	opts.nfLimit = 300000;
	opts.remeshOpts.symmetry = xtpms::RemeshSymmetry::Cubic;
	opts.remeshOpts.outerIter = 1;
	opts.remeshOpts.innerIter = 5;
	opts.remeshOpts.targetLength = h;
	opts.remeshOpts.minLength = 0.25 * h;
	opts.remeshOpts.adaptiveEps = 0.0;
	opts.remeshOpts.inheritedSymLocks = warm.exportRemeshLocks();
	opts.outputDir = outDir.string();
	opts.remeshOpts.failureDumpDir = outDir.string();
	opts.logHistory = true;
	opts.abortOnComponentSplit = true;
	opts.saveInterval = 10;

	xtpms::resetMeshScrubCounters();
	xtpms::tailorADC(mesh, opts);
	const auto scrub = xtpms::meshScrubCountersSnapshot();
	std::cout << "adc done degFires=" << scrub.degenerateFires
			  << " degDel=" << scrub.degenerateFacesDeleted << " nv=" << mesh.n_vertices()
			  << std::endl;
	return scrub.degenerateFires == 0 ? 0 : 3;
}

int main(int argc, char** argv) {
	std::filesystem::path start;
	std::string mode = "remesh";
	if (argc > 1)
		start = argv[1];
	if (argc > 2)
		mode = argv[2];
	if (start.empty() || !std::filesystem::exists(start)) {
		std::cerr << "usage: diag_deg_faces <mesh.obj> [remesh|adc]\n";
		return 1;
	}

	const auto outDir = std::filesystem::path("artifacts/symmetry/deg_diag_local");
	std::filesystem::create_directories(outDir);
	std::filesystem::remove(outDir / "deg_faces_dump.txt");
	std::filesystem::remove(outDir / "deg_stages.txt");

	Mesh mesh;
	if (!loadObj(start, mesh)) {
		std::cerr << "load failed " << start << "\n";
		return 1;
	}
	std::cout << "loaded " << start << " nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces()
			  << " mode=" << mode << std::endl;

	const double h = 0.018;
	if (mode == "adc")
		return shortAdc(mesh, outDir, h);
	return remeshOnly(mesh, outDir, h);
}
