// One-shot: load iter18 prerebuild + locks, Eighth rebuild, print Phase2 LAND-CONFLICTs.
#include "PeriodicMesh.h"
#include "SymmetryPatch.h"

#include <OpenMesh/Core/IO/MeshIO.hh>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
	if (argc < 3) {
		std::cerr << "usage: diag_phase2_prerebuild <mesh.obj> <locks.txt>\n";
		return 2;
	}
	xtpms::PeriodicTriMesh mesh;
	mesh.setHalfPeriod(xtpms::PeriodicTriMesh::Vec3d(0.5, 0.5, 0.5));
	if (!OpenMesh::IO::read_mesh(mesh, argv[1])) {
		std::cerr << "fail read " << argv[1] << "\n";
		return 2;
	}
	std::ifstream in(argv[2]);
	if (!in) {
		std::cerr << "fail locks " << argv[2] << "\n";
		return 2;
	}
	std::vector<std::uint16_t> locks;
	locks.reserve(mesh.n_vertices());
	std::string line;
	while (std::getline(in, line)) {
		if (line.empty() || line[0] == '#')
			continue;
		locks.push_back(static_cast<std::uint16_t>(std::stoi(line)));
	}
	if (locks.size() != mesh.n_vertices()) {
		std::cerr << "lock nv mismatch " << locks.size() << " vs " << mesh.n_vertices() << "\n";
		return 2;
	}
	std::cerr << "[diag] loaded nv=" << mesh.n_vertices() << " nf=" << mesh.n_faces() << "\n";
	xtpms::SymmetryPatch sym;
	sym.mode = xtpms::OrthoSymmetryMode::Eighth;
	xtpms::SymRebuildStats st;
	sym.rebuild(mesh, &st, &locks);
	std::cerr << "[diag] rebuilt chi=" << st.chi << " bnd=" << st.boundaryEdges
			  << " domainFaces=" << st.domainFaces << "\n";
	return 0;
}
