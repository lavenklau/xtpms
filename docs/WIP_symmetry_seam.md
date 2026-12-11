# 1/8 与 1/48 对称重建的周期接缝问题（WIP，待接手）

> 状态：**未完成**。重建接缝的失败率已从 ~6% 降到 ~0.6%，但整批里出现 16 例
> `FATAL: periodic edge too long` 早退，且目标函数没有提升。
> 本文档记录：现象、当前实现、已做的尝试（含失败）、可复现步骤、建议的修复方向。

---

## 1. 背景

`surface_discovery` 在立方对称约束下做 TPMS 形状优化：

| 模式 | 基本域 | 群阶 | 用途 |
|---|---|---|---|
| `Oh48` | `0 ≤ qx ≤ qy ≤ qz` | 48 | 立方全对称 |
| `Eighth` | `qi ≥ 0` | 8 | 1/8 基本域 |

每步迭代的流程是：优化顶点 → **把单胞里的面装配回一个周期网格（rebuild）** →
remesh → 手术（surgery）→ 计算曲率/conductivity。

问题全部出在 rebuild 的**装配**环节：把基本域里的面按 48/8 个群元镜像复制并
粘回单胞时，**周期面（`pe` = periodic edge 顶点）上的顶点可能带两个互不相连的面扇**，
OpenMesh 视为 bowtie，`add_face` 被拒绝，rebuild 失败 → 该步回滚。

---

## 2. 复现环境与代码版本

**仓库**：`lavenklau/xtpms`，工作分支 `symmetry-1-8`
**基线提交**：`6e989f5 fix(adc): retag symmetry locks from coords before each rebuild`
**工作区改动（未提交，本 WIP 分支已包含）**：

```
tests/surface_discovery.cpp          | 124 ++++++++++--
xtpms/src/AsymptoticConductivity.cpp | 208 +++++++++++++++++++-
xtpms/src/PeriodicMesh.cpp           |   5 +
xtpms/src/PeriodicMesh.h             |   7 +
xtpms/src/SymmetryPatch.h            | 375 +++++++++++++++++++++++++++++--
5 files changed, 685 insertions(+), 34 deletions(-)
```

**编译**（华北二区超算）：
```bash
module load compiler/gcc/12.2.0 compiler/cmake/3.23.3
unset CPLUS_INCLUDE_PATH CPATH
cd ~/projects/xtpms/build && cmake --build . --target surface_discovery -- -j4
```

**运行配置**（本 WIP 的“最好版本”，6 例验证零失败）：
```bash
export XTPMS_DISCOVERY_MAXITER=400
export XTPMS_REMESH_SCALE=0.12
export XTPMS_REMESH_ADAPTIVE=0
export XTPMS_SURGERY_TOL=160
export XTPMS_FACE_REP=1             # 面级代表元（本 WIP 新增）
export XTPMS_ALLOW_EIGHTH_SPLIT=1   # 1/8 模式允许拆 pinch 顶点（本 WIP 新增）
export XTPMS_WRAP_WELD=1            # 边界顶点按「坐标 mod 周期」焊接（本 WIP 新增）

build/surface_discovery --task $SLURM_ARRAY_TASK_ID --surgery --surgery-start 20
```

任务号 ↔ 算例：`1–20` Oh48_fourier，`21–40` Oh48_skeleton，
`41–60` 1_8_fourier，`61–80` 1_8_skeleton。
种子：`hp=(0.5,0.5,0.5)`、`L=1`、`mcRes=64`。

---

## 3. 现象与数据

### 3.1 整批结果（job 11231183，51 例 × 400 步，仍在跑）

```
已跑 12015 步
sym.rebuild left ...（重建失败）：78 次 → 0.65%
FATAL: periodic edge too long：16 例
```

对照上一批 `surgv2`（job 11148540，同样 51 例）：

```
重建失败率 ~6%
FATAL: periodic edge too long：14 例（长边 0.32~0.33）
```

**结论：接缝失败率确实降了一个数量级，但 `FATAL` 长边这条早退路径没有解决，而且
本批的长边更长（0.50 vs 0.32）。**

### 3.2 目标函数：没有提升

同口径取 `[done]` 行的 AAC：

| 算例 | 本批 | surgv2 | 差 |
|---|---|---|---|
| Oh48_fourier_008 (task-6) | 0.6665711 | 0.66653534 | +4e-5 |
| Oh48_fourier_011 (task-9) | 0.66634708 | 0.66637178 | −2e-5 |
| Oh48_fourier_012 (task-10) | 0.62895879 | 0.6289673 | −1e-5 |
| Oh48_fourier_016 (task-14) | 0.66665163 | 0.66665163 | 0 |
| 1_8_fourier_003 (task-43) | 0.66637613 | 0.66645593 | −8e-5 |
| 1_8_fourier_012 (task-52) | 0.6643941 | 0.66441533 | −2e-5 |
| 1_8_fourier_013 (task-53) | 0.66664335 | 0.66664339 | 0 |
| 1_8_fourier_017 (task-57) | 0.65386625 | 0.65399931 | −1.3e-4 |
| 1_8_fourier_019 (task-59) | 0.66662524 | 0.66662627 | −1e-6 |

跑满 400 步的算例全部收敛到 **0.6666 平台**（≈ 各向同性最优 2/3 略高），
两批差异在 ±1e-4 的噪声级别，**没有系统性提升**。

名次上更好的两例（task-44 +0.005、task-51 +0.044）在 `surgv2` 里都是被提前中断的
（115 步 / 71 步），不构成真实提升。

被 `FATAL` 打断的算例结果不可用（AAC 高达 1.45 / 6.42 / 7.92 / 13.4，物理上越界）。

---

## 4. 已定位的机制

### 4.1 bowtie：周期面上一个顶点、两个面扇

基本域里的一个顶点，经 8/48 个群元复制并在周期面上合并后，**落在周期面上的那个顶点
会收到两个互不连通的面扇**（下图，顶点 `v=152`，坐标 `(0.105, 0.392, 1.000)`，
12 个邻接面分成 8 + 4 两扇）：

![pinch fans](img/pinch_fans_152.png)

*左：单胞里两扇只在黑点相接 → OpenMesh 判 bowtie；右：把红扇整体下移一个周期后，
两扇恰好重合 —— 说明它们在环面上本是**同一个扇**，只是被单胞切开。*

独立验证程序 `--soup-test`（不经 face-rep、不经拆扇，直接把 dump 的 pos+faces 装进
OpenMesh）复现了同样的失败：

```
nv=21792 nf=43592 added=43576 failed=16 flipped=0
PolyMeshT::add_face: complex edge
```

→ **不是补丁引入的，soup 本身就这样**。

### 4.2 焊接从来不认周期平移

`z=L` 与 `z=0` 在环面上是同一点，原始坐标却差整整一个周期。沿用的“按位置焊接”
比较的是**原始坐标**，所以无论容差放到 1e-12 还是 1e-6，这两组点永远焊不到一起
（早前三档容差实验的结果完全一致，原因就在这里）。

### 4.3 1/8 模式的 pinch 拆分被刻意关掉

`SymmetryPatch.h:2531` 附近：

```cpp
// ... OpenMesh sees a bowtie. XTPMS_ALLOW_EIGHTH_SPLIT turns the split back on ...
const bool skipManifoldSplit =
    ((mode == OrthoSymmetryMode::Eighth) && !std::getenv("XTPMS_ALLOW_EIGHTH_SPLIT")) || ...
```

原注释认为“拆分会抬高 χ（−10→−6），应当修面的放置而不是拆顶点”。实测表明：
**不拆就一定失败；拆了、同时把拆出来的边界按周期焊回去，就成功**（见 §5）。

---

## 5. 当前实现（三个开关）

| 开关 | 位置 | 作用 |
|---|---|---|
| `XTPMS_FACE_REP` | `SymmetryPatch.h:1908`、`:2983` | 面级代表元：周期面上的顶点一律发到 `L` 侧；0 侧副本用 `posOctant=-1` 标记，不被 `unite()` 折回 |
| `XTPMS_ALLOW_EIGHTH_SPLIT` | `SymmetryPatch.h:2533` | 解除 `Eighth` 模式的 `skipManifoldSplit`，允许对 bowtie 顶点做拆扇 |
| `XTPMS_WRAP_WELD` | `AsymptoticConductivity.cpp:848` | 重建后，**仅对边界顶点**按 `坐标 mod 周期` 分组焊接（量化 1e-6），重建索引后重新装面 |

`XTPMS_WRAP_WELD` 的关键细节：

- **只能焊边界顶点**。第一版对全部顶点做周期焊接，t4/t48 从 0 次失败退化到 14/26 次
  ——内部顶点本来一致，参与焊接反而合并了不该合并的点。
- 焊接后若出现退化面（三点重合成两点）直接丢弃并计数。

六例 60 步验证（`XTPMS_FACE_REP=1 + ALLOW_EIGHTH_SPLIT=1 + WRAP_WELD=1`）：

| 算例 | 步数 | 重建失败 |
|---|---|---|
| Oh48_fourier_004 | 34 | 0 |
| 1_8_fourier_006 | 60 | 0 |
| 1_8_fourier_008 | 21 | 0 |
| 1_8_fourier_010 | 55 | 0 |
| 1_8_fourier_011 | 54 | **0**（修前 11）|
| 1_8_fourier_012 | 56 | 0 |

---

## 6. 仍未解决（交给接手人）

### A. `FATAL: periodic edge too long`（16/51 例，最严重）

```
[mesh] FATAL: periodic edge too long after 'step_iter24':
  edge=7 v=(28,16) len=0.50001466 > threshold=0.3 (frac=0.3 * minPeriod, wrapped)
```

- 守卫：`PeriodicMesh.cpp:1814 validateEuclideanEdgesOrDump()`，
  阈值 `PeriodicRemesh.h:84 maxEuclideanEdgeFracOfMinPeriod{0.3}`，长度已按最小像折算；
- 目标边长量级 ~0.02–0.03，0.5 的边是明确的坏边；
- `surgv2` 里也有 14 例（长边 0.32），说明**这是既有问题**，本批因焊接/拆分变得更长；
- 触发即整例终止（`tailorADC abort`），算例报废（AAC 出现 6.4 / 7.9 / 13.4 这种越界值）。

**待做**：先隔离长边来源 —— 在 task-35 / task-41 上跑两组对照
（① 只开 `ALLOW_EIGHTH_SPLIT`、关 `WRAP_WELD`；② 反之），看 0.5 长边由哪一步产生。
若来自焊接，则焊接需要“合并后检查边长，超限则该步放弃焊接并回退到不焊的网格”。

### B. 目标函数没有提升

失败率下降只换来稳定性，极值仍在 0.6666 平台。若要真的提升，
需要看手术（surgery）是否削平了各向异性解（已知：004 `0.7416→0.6615`、
012 `0.6984→0.6644`、008 `0.6629→0.5611`），以及 400 步是否足够。

### C. 个别算例 `nan`

`task-26`（Oh48_skeleton_006）：`[done] ... AAC=nan g 12->0 ncomp 1->13`，
亏格崩塌 + 组件炸开。无防护。

### D. 已知历史坑（别重复走）

- `mergePeriodBoundary()` 事后焊接**试过并已被删除**（`AsymptoticConductivity.cpp:816` 注释）：
  它把轨道刻意分开的点也合并了，χ 从 −4 漂到 +8、插入多余面、接缝依旧不闭。
- 放宽焊接容差（1e-12/1e-9/1e-6）：结果完全一致，无用（原因见 §4.2）。
- 少数派角点位移、per-fan 拆扇兜底、边状态诊断：均已验证无效或变差，见 §7。

---

## 7. 已做的尝试与结果（时间序）

| # | 尝试 | 结果 |
|---|---|---|
| 1 | 面级代表元（第一版） | 失败 3→1，但 iter19 仍 `bnd=32` |
| 2 | 远端顶点 `>0.5L` 即减 period | 无效，仍 `bnd=32`，dump 出 972 条拉伸面、0 重复面 |
| 3 | 加 `[sym] face-rep` 计数 | `cornersMoved=48/24/0`：分支在跑，但不足 |
| 4 | `XTPMS_SYM_SOUP_DUMP` 导出装配 soup | soup 流形：每条边恰好 2 面、0 重复三角形、每域面发射 8 次 |
| 5 | `[addfail]` 打印失败面角点 | 面仍跨格（`0.99981 / 0 / 0.99981`）|
| 6 | 0 侧副本 `posOctant=-1` | 该例失败 3→0 |
| 7 | 6 例 60 步验证 | t46/t50/t52 为 0；t4 7 次、t48 9 次、t51 7 次 |
| 8 | 残壳裁剪判据改为“每分量 ≤16 面且 χ 对上” | t4 失败 7→0，χ 保持 −28 |
| 9 | `bndgaps` 诊断 | 失败面三顶点全在边界，是更早的洞的连锁 |
| 10 | 少数派角点位移（只移少数派 +L） | **变差**：t48 2→6 次，已回退 |
| 11 | OpenMesh 边状态诊断 | 三条边均合法（`he=1 sameDirFace=0 faces=1`）→ 问题在顶点级 |
| 12 | per-fan 拆扇兜底 | `fan-splits=8` 后仍 `disk-splits=8`，未清零 |
| 13 | 发现 `skipManifoldSplit` 在 Eighth 被强制关 | 加 `XTPMS_ALLOW_EIGHTH_SPLIT` → **t48 失败 2→0** |
| 14 | `--soup-test` 独立装配程序 | 纯装配 `failed=16`、`complex edge` → 证明 soup 本身是病因 |
| 15 | 统计 pinch 顶点 | 8 个，全在 `z=1`，每个 2 个互不相连面扇 |
| 16 | 全局（含内部）周期焊接 | t51 11→1，但 t4/t48 退化到 14/26 → **否决** |
| 17 | 仅边界顶点周期焊接 | **6 例全 0 失败**（采纳）|
| 18 | 整批 51 例 | 失败率 0.65%，但 16 例 `FATAL` 长边早退（§6A）|

---

## 8. 关键代码位置

| 文件 | 行 | 内容 |
|---|---|---|
| `SymmetryPatch.h` | 349 | `splitUnitCell` |
| `SymmetryPatch.h` | 1158 | 边界 clamp |
| `SymmetryPatch.h` | 1877–2000 | `emit`（装配 soup）|
| `SymmetryPatch.h` | 1908 | `XTPMS_FACE_REP` 面级代表元 |
| `SymmetryPatch.h` | 1930 | `posOctant=-1`：纯代表元副本 |
| `SymmetryPatch.h` | 2519–2540 | `skipManifoldSplit`（Eighth 默认关闭）/ `XTPMS_ALLOW_EIGHTH_SPLIT` |
| `SymmetryPatch.h` | 2776–2830 | `[addfail]` / `bndgaps` 诊断 |
| `SymmetryPatch.h` | 2983–3000 | `XTPMS_FACE_REP` 收尾、`XTPMS_SYM_SOUP_DUMP` |
| `AsymptoticConductivity.cpp` | 848–918 | `XTPMS_WRAP_WELD`：边界顶点按周期焊接 |
| `AsymptoticConductivity.cpp` | 650/697/719 | 三处 `tailorADC abort` 早退 |
| `PeriodicMesh.cpp` | 1814 | `validateEuclideanEdgesOrDump` |
| `PeriodicRemesh.h` | 84 | `maxEuclideanEdgeFracOfMinPeriod{0.3}` |
| `tests/surface_discovery.cpp` | 1728 | `--soup-test <dir>` 独立装配验证 |

### 诊断开关（都不影响默认行为）

```bash
XTPMS_SYM_SOUP_DUMP=<dir>   # 导出装配前的 pos/faces
XTPMS_TRACE_ADDFAIL=1       # 打印失败面角点、边界缺口、边状态
XTPMS_DUMP_FAILED_REBUILD=<dir>
XTPMS_ALLOW_EIGHTH_SPLIT=1
XTPMS_WRAP_WELD=1
```

---

## 9. 复现与数据位置

**超算**（华北二区）：`zhangdi@tycs2.hpccube.com`
- 代码 `~/projects/xtpms`，二进制 `~/projects/xtpms/build/surface_discovery`
- 本批结果 `~/projects/xtpms_discovery_symf1/`（`task-N.log`、`<case>/seed.obj`）
- 上一批 `~/projects/xtpms_discovery_surgv2/`
- 单例复现：`build/surface_discovery --task 41 --surgery --surgery-start 20`（约 25 步内触发 FATAL）

**本地**：`/opt/data/paper-tpms-heat/xtpms`，同一份工作区即本分支内容。
