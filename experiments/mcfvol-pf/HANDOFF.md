# 交接：MCF+体积约束 vs 相场(Allen–Cahn)+体积约束 — cross / I-WP 系列

（2026-12-24。所有数字/图都可按下文重跑得到。）

## 1. 代码在哪

**仓库**：`github.com/lavenklau/xtpms`，分支 **`wip/symmetry-1-8-seam`**，已推到
`c9f6bf1`（远端一致）：

| commit | 内容 |
|---|---|
| `87ff809` | `feat(mcfvol)`：`mcfvol` 子命令（MCF + 体积投影） |
| `e38e332` | `wip(sym)`：`splitUnitCell` phase-2 重写（周期切面）+ seam rebuild 修正 |
| `c9f6bf1` | `experiments(mcfvol-pf)`：全部实验脚本 + README |

本地 clone：`/opt/data/paper-tpms-heat/xtpms`（下面的相对路径都相对它）。

- **MCF+V（C++）**：`xtpms/main.cpp` 里 `mcfvol` 子命令的注册/调度（1163 行 `app.add_subcommand("mcfvol", ...)`，
  1273 行调用 `runMcfVolumeTPMS(mesh, o)`）；
  算法在 `xtpms/src/AsymptoticConductivity.cpp` 的 `runMcfVolumeTPMS(...)`
  （另有 `enclosedVolume(...)`、`mcfvol_fused.obj` 导出、结尾打印 `|ω|, χ, genus, κA`）。
- **PF+V（Python）以及所有驱动/后处理**：`experiments/mcfvol-pf/`
  （`pf.py`、`iwp_field.py`、`iwp_pf_calib.py`、`iwp_pipe.py`、`weld2.py`、
  `vol2.py`、`vol3.py`、`compose_sheet.py`、`run_mcf.sh`、`make_seeds.py` 等，见该目录
  `README.md` 和 `compose_sheet.py`）。

### 编译

```bash
cd /opt/data/paper-tpms-heat/xtpms
cmake --build build --target xtpms_app      # 产物 build/xtpms
./build/xtpms mcfvol --help                 # 有这一行说明编进去了
```

MCF+V 必须用这个二进制；PF 求解（`pf.py`）只需 numpy/skimage，但后处理里的
`periodize` / `compute` 也来自 `build/xtpms`，所以整套流程都要它。
（本地 `build/CMakeFiles/xtpms_app.dir/link.txt` 手工链的是 conda 的
`libOpenMeshCore.so.8.0`/`libOpenMeshTools.so.8.0`，换机器正常 cmake 配置即可。）

**其它环境**：Python 用 `/opt/data/.venv-j2/bin/python`
（numpy / scipy / skimage / matplotlib / mitsuba 3.9.1）；脚本默认取
`sys.executable`，`XTPMS` 默认 `../../build/xtpms`，可用环境变量覆盖。

## 2. 结果数据在哪

都在 `/opt/data/cache/scratch/mcfv/`（~500 MB，脚本已进仓库，数据只在本机）：

- `seeds/`：`seed_{030,060,106,200,350,500,650,800}.obj`（cross，三圆柱并集）；
  `iwp_{200,350,464,500,536,650,800}.obj`（I-WP 骨架，四体对角线圆柱并集）。
- cross 系列：`mcf_<tag>/`（`mcfvol_final.obj` split、`mcfvol_fused.obj`、`mcfvol_<iter>.obj`、
  `run.log`），`pf_<tag>/`（`pf_cal.obj`、`pf_weld.obj`）。
- I-WP 系列：`iwpmcf_<tag>/`，`pf_iwp_<tag>/`；后者/mcf 目录里另有
  `fused.obj`（welded）、`period.obj`（periodize 后）、`render.obj`（定向后）、`render.png`。
- 拼图：cross `sheet_mcfv9.png`（5 列 20–80 %）；I-WP `iwp_sheet.png`（5 列）、
  `iwp_sheet7.png`（7 列含 46.4/53.6 %）、`iwp_sheet4.png`（1/3/5/7 列）。
- 旧 cross 6 列预览：`sheet_mcfv2..7.png`。

## 3. 怎么跑（复现步骤）

### 3.1 种子

- cross：`make_seeds.py`（`SEED_DIR` 默认 `./seeds`）：用
  `xtpms sample -e "<min(P,Q,R) 表达式>" -r 90 --half-period 1,1,1`，
  P/Q/R = 三根分别沿 x/y/z 的圆柱（中心 (π,π,π)，半径 R）。
  R↔φ：030 0.3574、060 0.5287、106 0.7147、200 1.0214、350 1.4235、500 1.7787、
  650 2.1520、800 2.5624。
- I-WP：`iwp_field.py`（`iwp_field(N,R)`、`bisect_R(frac)`）；同一个表达式喂给
  `xtpms sample -e ... -r 90 --half-period 1,1,1`。
  R↔φ：200 0.5220、350 0.7047、464 0.8229、500 0.8568、536 0.8906、650 0.9878、
  800 1.1001。（tag = φ×1000 的整数：`536` = 53.6 %。）
  场：4 条体对角线距离² 用周期弦写成
  `chord(t)=2-2cos(t)`，`d1=(A+B+C)/3, d2=(A+D)/3, d3=(E+B)/3, d4=(C+E)/3`，
  `A=chord(x-y), B=chord(x-z), C=chord(y-z), D=chord(x+z), E=chord(x+y)`，
  `f = min(d1..d4) - R²`。

### 3.2 MCF+V

```bash
cd /opt/data/cache/scratch/mcfv
XTPMS=/opt/data/paper-tpms-heat/xtpms/build/xtpms
for t in 200 350 464 500 536 650 800; do
  $XTPMS mcfvol -i seeds/iwp_$t.obj -o iwpmcf_$t --half-period 1,1,1 \
    --max-iter 1500 --max-step 0.25 --mcf-weight 1 --volume-relax 0 \
    --save-interval 500 > iwpmcf_$t/run.log 2>&1 &
done; wait
```

（或 `experiments/mcfvol-pf/run_mcf.sh SEED.obj OUTDIR`。）约 4–5 s/步，1500 步
~1.5–2 h/例；16 核可以 5–7 例并行。
**不要**在跑批期间重编 xtpms（ld 换 inode → 运行中进程 SIGBUS）。

### 3.3 PF+V

```bash
# 标定 mean φ 使等值面体积分数 = 目标（每次 ~1 min，最多 5 轮）
PF_FIELD=iwp  python iwp_pf_calib.py 536 0.8906 0.536   # tag R 目标分数
# 或直接
PF_FIELD=iwp python pf.py <R> <mean φ> pf_iwp_536/pf_cal.obj 64 30000
```

`pf.py`：`phi_t = eps·Lap(phi) − W'(phi)/eps + λ(t)`，`W = phi²(1−phi)²/4`，
谱方法 N=64³、eps=1.5h、dt=0.05、最多 30000 步（通常 ~2200 步收敛），
等值面取 φ=0.5（skimage marching cubes，pad 后保证闭合）。
`PF_INIT=sphere` 可改球初值；`PF_FIELD=iwp` 换 I-WP 场（默认 cross）。
**注意 mean φ ≠ 等值面体积分数**（PDF 有扩散界面），必须按 `frac_gt05` 标定。

### 3.4 后处理 + 出图（两个系列一致）

```bash
cd /opt/data/cache/scratch/mcfv
python /path/experiments/mcfvol-pf/iwp_pipe.py mcf 200 350 464 500 536 650 800
python /path/experiments/mcfvol-pf/iwp_pipe.py pf  200 350 464 500 536 650 800
cd /path/experiments/mcfvol-pf
python compose_sheet.py sheet.png --cols 200=20% 464=46.4% 536=53.6% 800=80% \
  --row "MCF+V=/opt/data/cache/scratch/mcfv/iwpmcf_{}/render.png" \
  --row "PF+V=/opt/data/cache/scratch/mcfv/pf_iwp_{}/render.png"
```

`iwp_pipe.py` 做四件事（顺序重要）：

1. `weld2.weld`：周期焊接（并查集，tol 1e-5，坐标 mod L，去退化/重复面）——
   得到闭合周期网格 `fused.obj`。
2. `xtpms periodize --half-period 1,1,1`：在周期面上真正切开、面归到正确一侧
   （日志 `[splitUnitCell] periodPlaneCuts=... bridgeMoves=...`）→ `period.obj`。
3. 定向：法向 **solid → void**。按 `vol2.wrapped_volume` 的符号：被包围的是固相时
   取 `Vwrap>0`，被包围的是空相（如 PF 80 % 的球是空腔）时取 `Vwrap<0`。
4. `surface_render.py ... --orange winding` 出 `render.png`（380×380）。

## 4. 两个渲染器

都在 `/opt/data/tools/`：

1. **`surface_render.py`** — 快速预览（纯 numpy，无 OpenGL），~3 s/张。
   Rhino 风格：白底、哑光、太阳 77° 仰角、双层壳（±0.001，橙 `#EDA951` / 蓝 `#5E7882`）、
   橙色在法向一侧（`--orange winding`）。本次所有对比图都用它：
   ```bash
   python /opt/data/tools/surface_render.py mesh.obj -o out.png \
       --width 380 --height 380 --orange winding
   ```
   其它选项：`--view AZ,EL`（默认 32,18）、`--sun AZ,EL`（默认 25,77）、`--ambient`、
   `--solid/--no-solid`、`--shell D`、`--unit-cell X,Y,Z`、`--tile N`（多体一行）。
2. **`mitsuba_render.py`** — 路径追踪（Mitsuba 3.9.1，需能 `import mitsuba` 的 python，
   本机 `/opt/data/.venv-j2/bin/python`），~5 s/张、有真实遮挡/软影，论文正式图用：
   ```bash
   python /opt/data/tools/mitsuba_render.py mesh.obj -o out.png \
       --spp 128 --rough 0.55 --sun 4.0 --sky 0.45 --mode aces
   ```
   相机固定 look_at(origin=[frame+5.4, frame−5.4, frame+4.2], target=center)，
   fov 24；颜色/光照与 `surface_render.py` 对齐（见 `surface-mesh-figure-rendering`
   skill 的 `references/mitsuba-path-tracing.md`）。

**渲染前网格必须已经是“定向 + 正确 split”的**（`iwp_pipe.py` 的 `render.obj`），
否则会出现锯齿接缝 / 双层壳假象（`mcfvol_fused.obj` 有跨周期拉伸面，别拿去渲染）。

## 5. 关键结论 / 数字（复现时用来对答案）

**cross（三圆柱）**，`vol 分数 / MCF+V / PF+V`：

| φ | MCF+V | PF+V |
|---|---|---|
| 2.8 % | g0 A=1.832 κA=0 | 溶解 |
| 6.0 % | g0 A=3.021 κA=0 | 溶解 |
| 10.5 % | g0 A=4.583 κA=0 | g0 A=4.238 κA=0 |
| 20.0 % | g3 A=7.371 κA=0.530 | g0 A=6.686 κA=0 |
| 35.2 % | g3 A=8.955 κA=0.637 | g3 A=8.944 κA=0.632 |
| 49.9 % | g3 A=9.381 κA=0.6667 | g3 A=9.381 κA=0.6666 |
| 65.1 % | g3 A=8.934 κA=0.6323 | g3 A=9.016 κA=0.638 |
| 79.7 % | g3 A=7.123 κA=0.371 | g0 A=6.683 κA=0（空腔球，frac 19.7 %） |

**I-WP（四体对角线圆柱）**：

| φ | MCF+V | PF+V |
|---|---|---|
| 20 % | χ=−6 g4 A=8.867 κA=0.028 | 2 个球（χ=4）A=8.299 κA=0 |
| 35 % | χ=−12 g7 A=12.272 κA=0.5611 | χ=0 A=8.407 κA=1/3 |
| 46.4 % | χ=−12 g7 A=13.612 κA=0.6531 | χ=−8 g5 A=12.357 κA=0.6658 |
| 50 % | χ=−12 g7 A=13.785 κA=0.6629 | 层状（两张平面 ⊥ŷ）A=8.000 κA=2/3 |
| 53.6 % | χ=−12 g7 **A=13.8561** κA=0.6654 | χ=−8 g5 A=12.346 κA=0.6651 |
| 65 % | χ=−12 g7 A=13.511 κA=0.6345 | χ=0 A=8.345 κA=1/3 |
| 80 % | χ=−8 g5 A=10.069 κA=0.3995 | 2 个球（补集）A=8.299 κA=0 |

- I-WP 文献值：不平衡曲面，两迷宫体积分数 **0.536 / 0.464**，
  精确面积 `A/a² = 3.4641`（a=2 → **13.8564**），χ=−12（g=7）。
  MCF 在 53.6 % 给 13.8561 / χ=−12，命中。
- `xtpms compute` 打印的 `genus` 对 χ=0 会显示 0；按 g=(2−χ)/2 算是 1（环面）。
- PF 与 MCF 分歧：AC 允许拓扑变化（cross 50 % 都停在 P 面 9.381；I-WP 50 % PF 塌成
  层状 8.000 < I-WP 13.856，MCF 不会变拓扑）。

## 6. 踩过的坑（别再踩）

- **焊接**：用 `weld2.py`（并查集 + KD-tree，tol 1e-5）。早期按 6 位小数取整的
  `weld.py` 会漏 154 条边、χ/κA 全错（I-WP 50 % 的 κA 会变成 0 而不是 0.6629）。
- **切分**：只用 `xtpms periodize`；`split_pf.py`/按面平移 ±L 的做法会留下锯齿边。
  另外 mcfvol 导出的 split 网格偶有顶点被平移到 −L（如 650/800），
  所以统一先 mod L 焊接再 periodize。
- **体积读数**：`mcfvol` 日志里 `V`/`dV` 来自 `enclosedVolume()`，它的截面项对
  I-WP 4 管骨架是错的（20 % 种子报 3.94，真值 1.6）；约束本身是 s1=Σu·n·a=0，
  守恒的是真实体积。`vol3.true_volume` 只对 cross 有效。
- **`mcfvol_final.obj` 是 split 网格**：`xtpms compute` 对 split 网格直接返回
  APAC=0，要先 `weld2` 焊成 fused 再 compute。
- **PF 标定**：mean φ 与等值面分数不等；46.4 % 附近 mean→frac 不单调（双稳态：
  网络/层状分支），标定只能取到 ±0.01。
- **渲染必须两行同向**：solid→void 定向规则（见 3.4）。PF 79.7 % 是空腔球、
  I-WP 20 % MCF 是细颈笼状（连通 g4，不是断裂），小图里看着“碎”是 split 切口。
- 超算：`~/projects/xtpms` 还是 `3bf2d3f`，**没有**这批 mcfvol 改动；
  本批实验全在本机跑的（16 核，单例 4–5 s/步）。
