# mcfvol-pf — sharp MCF vs diffuse phase field, both with a volume constraint

Experiments comparing

* **MCF+V** — mean-curvature flow with an enclosed-volume constraint (sharp interface,
  C++ `mcfvol` subcommand in this repo: `xtpms/main.cpp` +
  `xtpms/src/AsymptoticConductivity.cpp`, function `runMcfVolumeTPMS`);
* **PF+V** — Allen–Cahn / Yang–Lee–Kim phase field with a volume multiplier
  (diffuse interface, `pf.py` here).

Both start from the same implicit seed mesh at a prescribed volume fraction; series were run
for the three-cylinder cross skeleton (20–50 %) and for the I-WP skeleton (four tubes along
the cube body diagonals, 20–80 %, incl. the exact I-WP fraction 0.536).

## Build / run the C++ side

```bash
cmake --build ../../build --target xtpms_app        # from this dir
XTPMS=../../build/xtpms                             # optional override
./run_mcf.sh seeds/seed_200.obj out/mcf_200
# equivalently
$XTPMS mcfvol -i seeds/seed_200.obj -o out/mcf_200 --half-period 1,1,1 \
    --max-iter 1500 --max-step 0.25 --mcf-weight 1 --volume-relax 0 --save-interval 500
```

Options: `--max-iter --max-step --mcf-weight --volume-relax --volume-target --save-interval
--remesh-interval --no-surgery --nf-limit --log-mean-curvature`.
Writes `mcfvol_<iter>.obj`, `mcfvol_final.obj`, `mcfvol_fused.obj` into `-o`.

Volume constraint: the projection makes `s1 = sum_v u_v · n_v A_v = 0`, i.e. the first
variation of the enclosed volume vanishes (`--volume-relax 0` = pure projection).
The printed `V` / `dV` (from `enclosedVolume()`) is only a diagnostic — for the I-WP
tube skeleton its cut-section term is far off (seed at 20 % reads 3.94 vs true 1.6), so
ignore those columns for I-WP.

## Phase field

```bash
PF_FIELD=iwp python pf.py R mean_phi out.obj 64 30000     # I-WP seed field
            python pf.py R mean_phi out.obj 64 30000     # cross seed field (default)
PF_INIT=sphere python pf.py ...                           # ball initial condition
```

`pf.py` solves `phi_t = eps*Lap(phi) - W'(phi)/eps + lambda(t)`,
`W = phi^2 (1-phi)^2 / 4`, `lambda` keeping `mean(phi)` fixed (spectral, N^3=64^3,
eps = 1.5 h, dt = 0.05), then extracts the phi=0.5 isosurface (skimage marching cubes,
padded so it is closed). `R` is the cylinder radius of the seed field.

The isosurface volume fraction is **not** `mean(phi)` (diffuse interface): calibrate with

```bash
python iwp_pf_calib.py 536 0.8906 0.536     # tag R target_frac  (loops on frac_gt05)
```

## Post-processing and rendering

Standard chain for a result mesh (see `iwp_pipe.py`):

1. `weld2.py` — periodic weld (union-find, tol 1e-5, mod L). The earlier round-to-6-decimals
   weld (`weld.py`) leaves boundary edges and corrupts Euler char / κA — use `weld2`.
2. `$XTPMS periodize --half-period 1,1,1` — the proper cut at the period plane
   (`splitUnitCell`: faces cut and assigned to the right side). Do **not** re-split by
   shifting whole triangles (`split_pf.py` did that for the first PF meshes and left
   serrated seams).
3. Orient the faces so the normal points **solid → void** (orange = that side in
   `surface_render.py --orange winding`). In the sign convention of `vol2.wrapped_volume`
   this is `Vwrap > 0` when the enclosed side is the solid, `Vwrap < 0` when the enclosed
   side is the void (e.g. PF at 80 %: a void ball in solid).
4. Render with `/opt/data/tools/surface_render.py` (env `SURFACE_RENDER`).

```bash
python iwp_pipe.py mcf 200 350 500 650 800      # reads iwpmcf_<tag>/mcfvol_final.obj
python iwp_pipe.py pf  200 350 500 650 800      # reads pf_iwp_<tag>/pf_cal.obj
python compose_sheet.py sheet.png --cols 200=20% 350=35% 500=50% \
    --row "MCF+V=iwpmcf_{}/render.png" --row "PF+V=pf_iwp_{}/render.png"
```

`iwp_pipe.py` writes `fused.obj` (welded), `period.obj` (split), `render.obj`
(oriented) and `render.png` into the case directory.

## Seed fields

* **I-WP skeleton** — `iwp_field.iwp_field(N, R)`: union of 4 cylinders along the body
  diagonals, written with periodic chords `2-2cos(a)`,
  `d1=(A+B+C)/3, d2=(A+D)/3, d3=(E+B)/3, d4=(C+E)/3` with `A=chord(x-y), B=chord(x-z),
  C=chord(y-z), D=chord(x+z), E=chord(x+y)`; `f = min(d1..d4) - R^2`. `bisect_R(frac)`
  gives R for a target fraction. Sampled with `xtpms sample -e <same expression in
  x,y,z∈[0,2π]> -r 90 --half-period 1,1,1`.
  R ↔ φ: 20 % 0.5220, 35 % 0.7047, 46.4 % 0.8229, 50 % 0.8568, 53.6 % 0.8906,
  65 % 0.9878, 80 % 1.1001.
* **cross** — `cross_field` in `pf.py`, three cylinders along the coordinate axes;
  `make_seeds.py` regenerates those seed OBJs (`SEED_DIR`, default `./seeds`).

## Reference numbers worth remembering

* I-WP is not balanced: the two labyrinths are 0.536 / 0.464, exact area `A/a^2 = 3.4641`
  (`a=2 → 13.8564`), χ = −12 in this cell (g = 7). MCF+V at 53.6 % reproduces
  A = 13.8561, χ = −12.
* I-WP "true" enclosed volume: `V = |V_wrap| + (2/3)(A_x+A_y+A_z)` needs the *signed*
  section areas; `vol3.true_volume` (seam-loop shoelace) works for the cross series but
  is wrong for the 4-tube skeleton — don't use it there.
* PF solutions at 50 %: cross skeleton → P surface (A = 9.381); I-WP skeleton → two flat
  lamellae (A = 8.000, all normals ±ŷ). AC flow can change topology; MCF+V cannot.

## Files

| file | role |
|---|---|
| `pf.py` | Allen–Cahn + volume multiplier solver + isosurface extraction (cross and I-WP seeds) |
| `iwp_field.py` | I-WP skeleton field, `bisect_R` |
| `iwp_pf_calib.py` | calibrate mean φ so that frac(φ>0.5) hits the target |
| `iwp_pipe.py` | weld → periodize → orient → render for the I-WP cases |
| `weld2.py` | robust periodic weld (union-find, tol 1e-5) |
| `vol2.py` | `wrapped_volume`, `true_volume` (cross only) |
| `vol3.py` | `true_volume` from seam loops (cross only), `load` |
| `compose_sheet.py` | stitch rendered panels into a 2-row sheet |
| `run_mcf.sh` | one mcfvol case with the standard flags |
| `make_seeds.py`, `calib.py`, `weld.py`, `split_pf.py`, `snap.py`, `analyze.py` | earlier cross-series helpers (see docstrings) |
