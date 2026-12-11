# Report ↔ GitHub 代码差距分析 & 补齐工作 Pipeline

> 依据：FYP 报告 *Bimanual Grasping Pair Determination and Evaluation*（第 3–5 章）
> 对照：本仓库 `main` 分支（commit `be49bd0`）
> 日期：2026-12-10

---

## 0. 一句话结论

仓库目前**只覆盖报告第 3 章的 AABB 基线方案，并且只有 1 个测试物体（big_box）**。
报告的另外两大块内容 —— **第 4 章的视觉 / RGB-D / 6-DoF 候选生成**和**第 5 章的实验分析与出图** —— 在仓库里**一行代码都没有**。报告用到的 12 个物体资产也不在仓库中。

> ⚠️ 先确认：报告第 5 章已有完整实验数据，说明这些代码/资产很可能**已经存在于某台机器上**（如旧脚本里写死的 `/home/qianny/Desktop/...`，或队友的电脑）。如果找得到，下面多数工作就从"重写"变成"整理 + 上传 + 对齐"。

---

## 1. 现状：仓库里已有什么

| 报告章节 | 内容 | 对应代码 | 状态 |
|---|---|---|---|
| 3.2 / 3.8.1 | MuJoCo + Mink 初始化、双 UR5 + Robotiq | [batch_grasp_pair_eval_schemeB.py](../dual_arm_example/batch_grasp_pair_eval_schemeB.py) `main()`、`init_tasks()` | ✅ |
| 3.8.2 | 自由落体 settle、`save_state_full` / `load_state_full` | `settle_free_fall()` L459、L445–457 | ✅（steps=500，报告写 1000） |
| 3.8.3 | 自动发现 freejoint 物体、AABB | `discover_freejoint_object()` L472、`get_object_aabb_world()` L496 | ✅ |
| 3.4 / 3.8.4 | AABB 采样抓取对、三种坐标表示 | `build_grasp_candidates_adaptive()` L527、`GraspCandidate` L138 | ✅ |
| 3.5 | 由 approach 构造姿态、DLS-IK | `make_rotation_from_approach()` L189、mink `daqp` | ✅ |
| 3.6 | 闭链相对位姿约束 | `mink.RelativeFrameTask` L928 | ✅ |
| 3.7 / 3.8.6 | 五阶段执行 + 失败原因 | `evaluate_candidate()` L688、`STAGE_LIST` L608 | ✅ |
| 3.8.7 | candidate / stage 两级 CSV、top5 JSON、summary | `ResultLogger` L159 | ✅ |
| — | 场景生成工具 | [tools/generate_scenes.py](../dual_arm_example/tools/generate_scenes.py) | ✅（但它需要的 `objects/object_sim/<obj>/object.xml` 不存在） |

---

## 2. 缺口清单（按优先级）

### P0 — 报告核心内容完全缺失

#### G1. 物体数据集资产（报告 3.3、5.1、5.6）
- 仓库只有 `objects/obj_big_box.xml` + `scenes/scene_obj_big_box.xml`。
- 报告用到的物体：
  - **AABB 基线 10 个**：eyeglasses、fryingpan、gamecontroller、headphones、torus_large、cubemedium、cubemiddle、cup、mug、phone
  - **视觉方案 5 个**：airplane、binoculars、cubemiddle、cup、eyeglasses
- `generate_scenes.py` 依赖的 `objects/object_sim/<name>/object.xml` 及其 mesh 全部缺失（只有 `common.xml`）。
- 另外 3.3 节提到的 alarmclock、mouse、eraser、scissors、elephant、duck 等完整对象库也不在。

**要补**：`assets/.../objects/object_sim/<obj>/{object.xml, meshes}` + 用 `generate_scenes.py` 生成的 `scenes/scene_<obj>.xml`。mesh 较大的话用 Git LFS。

#### G2. 视觉感知 + 6-DoF 候选生成模块（报告第 4 章，整章）
仓库里没有任何渲染深度 / 点云 / Open3D 相关代码。需要的子模块：

| # | 报告小节 | 功能 | 关键实现点 |
|---|---|---|---|
| V1 | 4.3 | 五视角 RGB-D 渲染（top/front/left/right/back） | `mujoco.Renderer` + `enable_depth_rendering()`；保存 RGB、depth、K、T_cw；场景 XML 里加 5 个 `<camera>` 或用代码设定相机 |
| V2 | 4.3.2 / 4.4.1 | 内参 + 深度反投影 | `fy = H / (2·tan(fovy/2))`；注意 MuJoCo 相机朝 −z、y 朝上（OpenGL 约定），要做坐标翻转 |
| V3 | 4.4.2–4.4.3 | 相机→世界变换、多视角融合、体素降采样、（可选）TSDF | `data.cam_xpos / cam_xmat`；Open3D `voxel_down_sample`、`ScalableTSDFVolume` |
| V4 | 4.5.1–4.5.2 | 物体点云分割与滤波 | 深度范围过滤、RANSAC 去桌面、统计 + 半径离群点去除；也可以直接用 MuJoCo segmentation 渲染拿物体 mask（对应 4.11–4.13 式） |
| V5 | 4.5.3 | 法向估计 + 朝外定向 | PCA 法向，`n·(p−c) < 0` 时翻转 |
| V6 | 4.6 | 形状模型 + 方向族 | 质心、extent、表面 patch 划分（区域生长 / 法向聚类），`a_m = −n̄_m` |
| V7 | 4.7 | 单臂 6-DoF 候选 `g=(p,R,w,s)` | 局部坐标系 `R=[jaw, binormal, approach]`，绕 approach 采样 Nθ 个角度；宽度过滤（Robotiq 85：0~0.085 m）、两指局部支撑检查、启发式评分 |
| V8 | 4.8 | 双臂配对 | 距离 `d_min ≤ d ≤ d_max`、approach 点积 `≤ τ`、单臂得分 `≥ s_min`、可达半径 `‖p − p_ref‖ ≤ r` |
| V9 | 4.9–4.10 | 多坐标系表示 + 输出候选集 | 复用 `GraspCandidate`，新增 `width / score / jaw axis` 字段；导出 `candidates_<obj>.npz/json` |
| V10 | 5.5 | 可视化（图 5.5–5.9） | 五视角拼图、重建点云、方向族、6-DoF 候选叠加 |

#### G3. 评估器接收外部候选（第 4 章 → 第 5 章的衔接）
- 现在 `main()` 只会调用 `build_grasp_candidates_adaptive()`，**没有办法读取视觉模块生成的候选**。
- 需要加一个 `--candidates <file>` / `--method {aabb,visual}` 入口。
- ⚠️ **姿态问题**：`make_rotation_from_approach()` 只用 approach 和 `up_hint` 拼姿态，**夹爪闭合方向（jaw axis）是被动决定的**。6-DoF 候选的 in-plane 旋转 `R_z(θ)` 必须原样传给 IK，否则第 4 章的 jaw 采样白做了。要确认 Robotiq 夹爪 site 的哪一轴是闭合方向，并与 `R=[jaw, binormal, approach]` 对齐。

#### G4. 抓取质量分数 quality score（报告 5.6.5、5.7）
- 报告大量使用 "mean quality score"（例如 cubemiddle 最佳候选 0.987），但**代码里没有，报告里也没给出公式**。
- 要补：`quality_score = f(lift_height, max_slip, contact_ratio, obj_v_rms, rel_pos_err, rel_rot_err)`，写进 candidate CSV，并在 README 里写明公式。如果已有实现（报告里的数值），必须找回原公式，否则无法复现图 5.13 / 5.19 / 5.20。

#### G5. 第 5 章实验分析与出图脚本
仓库里没有任何汇总 / 画图代码。报告里的每张图、每张表都要有对应脚本：

| 报告产出 | 需要的分析 |
|---|---|
| 图 5.1 | 各物体成功数 |
| 图 5.2、5.3、5.4 | 失败阶段分布、失败原因分解（no_contact / dropped / lost_contact / previous stage） |
| 表 5.1 | 成功样本的 lift / hold / slip / v_rms / contact_ratio / min_dist |
| 表 5.2–5.5、图 5.10–5.12 | 视觉方案总成功率、分物体成功率与主要失败阶段、阶段成功率、失败原因 |
| 图 5.13–5.17 | 分场景 quality / max slip / contact ratio；按成败分组的 lift / slip 箱线图 |
| 图 5.18–5.23、表 5.6–5.7 | baseline vs visual 对比（成功率、quality、lift、slip、contact ratio，绝对值 + 相对变化） |

⚠️ 统计口径：报告 5.3.1 说"Stage 5 失败最多是因为前面失败后仍计入 Stage 5"，说明当时是用 stage CSV 里 `stage_ok=0` 的行来计数的，`skipped_due_to_failure` 行被重复算了。**分析脚本应以 candidate CSV 的 `fail_stage` 字段计数**，或者在 stage CSV 里排除 `skipped_*` 行。

### P1 — 与报告描述不一致 / 实验规模不支持

| # | 报告描述 | 代码现状 | 要补 |
|---|---|---|---|
| G6 | 3.8.5：每个候选重复 `REPEAT_PER_CAND` 次，并给 `qpos` 加高斯噪声 `QPOS_NOISE_STD` | **没有**这两个参数，也没有重复循环 | 在 `main()` 候选循环里加内层循环 + 噪声；CSV 增加 `repeat_id` 列 |
| G7 | 5.1：每个物体 1000 对候选 | `NUM_CANDIDATES = 100`（L42），写死在代码里 | 改成 CLI / 配置文件参数 |
| G8 | 10 物体 × 1000 候选批量运行 | `launch_passive` 必须开窗口（L1295），没有无头模式 | 加 `--headless`：`viewer=None` 时直接跑物理步，不做 `rate.sleep()` |
| G9 | 5.1 / 5.4：成功需要接触 + 升到目标高度 + 保持 2 s | `success = lift_height >= 0.10 and hold_duration > 0`（L1130） | 与报告统一：阈值改为接近 `LIFT_HEIGHT`、`hold_duration ≥ HOLD_TIME`，或在报告里改写判定 |
| G10 | 3.8.2：`settle steps=1000` | `steps=500` | 统一参数并写入 `run_config.json` |
| G11 | 1.2 / 1.5：Franka Panda，两臂间距 0.8 m | 实际是双 UR5 + Robotiq | 这是**报告**的问题，修报告即可 |
| G12 | 5.7：baseline 1000 候选 vs visual 120 候选，报告自己承认不公平 | — | pipeline 里按相同候选数各跑一次对比实验 |
| G13 | 1.2 目标 5："结构化数据集" | 只有分散的 CSV | 写导出脚本：合并所有物体 / 方法 → `dataset.parquet`（物体系位姿 + 指标 + 分数 + 方法标签） |

### P2 — 工程化 / 可复现性

| # | 问题 | 要补 |
|---|---|---|
| G14 | 没有 `requirements.txt` / 环境说明 | `mujoco`、`mink`、`daqp`、`loop_rate_limiters`、`numpy`、`scipy`、`pandas`、`matplotlib`、`open3d` 等（锁版本） |
| G15 | 没有 `.gitignore`，`__pycache__/*.pyc` 已被提交 | 加 `.gitignore`，并 `git rm --cached` 掉 pyc |
| G16 | `ResultLogger(out_dir="results")` 是相对路径 → 运行目录不同，结果分散在两处（根目录 `results/` 和 `dual_arm_example/results/` 都有） | 改为基于 `__file__` 的固定路径，或通过参数指定 |
| G17 | 旧脚本写死 `/home/qianny/...`（`grasp_pair_evaluation.py` 等） | 移到 `legacy/` 或删除；README 标注 |
| G18 | README 只描述 Scheme B 基线 | 增加视觉管线、分析脚本、完整复现步骤 |

---

## 3. 补齐工作 Pipeline

### 3.1 目标目录结构（建议）

```
dual_arm_example/
├── assets/dual_arm_and_single_arm/
│   ├── objects/object_sim/<obj>/object.xml + meshes   ← G1
│   └── scenes/scene_<obj>.xml                         ← G1（generate_scenes.py 生成）
├── config/
│   └── default.yaml            ← 全部超参（候选数、REPEAT、噪声、阈值、相机、滤波参数）
├── batch_grasp_pair_eval_schemeB.py   ← 加 CLI、headless、--candidates、repeat、quality
├── grasp_eval/
│   └── quality.py              ← G4 quality_score
├── perception/                 ← G2 第 4 章
│   ├── render_multiview.py     V1–V2
│   ├── pointcloud.py           V2–V3
│   ├── preprocess.py           V4–V5
│   ├── shape_model.py          V6
│   ├── grasp_sampler_6dof.py   V7
│   ├── bimanual_pairing.py     V8
│   ├── run_visual_candidates.py   V9：一个物体 → candidates_<obj>.npz
│   └── visualize.py            V10：图 5.5–5.9
├── analysis/                   ← G5 / G13 第 5 章
│   ├── aggregate.py            合并多次运行 → 统一 DataFrame
│   ├── baseline_figures.py     图 5.1–5.4、表 5.1
│   ├── visual_figures.py       表 5.2–5.5、图 5.10–5.17
│   ├── compare_methods.py      图 5.18–5.23、表 5.6–5.7
│   └── export_dataset.py       dataset.parquet
├── legacy/                     ← 旧脚本
└── requirements.txt / .gitignore
```

### 3.2 数据流

```mermaid
flowchart LR
    A[object_sim/obj/object.xml] -->|generate_scenes.py| B[scene_obj.xml]

    subgraph M1[方法 1: AABB 基线 · 第3章]
      B --> C1[settle + AABB]
      C1 --> D1[build_grasp_candidates_adaptive]
    end

    subgraph M2[方法 2: 视觉 · 第4章]
      B --> V1[五视角 RGB-D 渲染]
      V1 --> V3[反投影 + 世界系融合 + 体素/TSDF]
      V3 --> V4[去桌面 / 离群点 / 法向]
      V4 --> V6[形状模型 + 方向族]
      V6 --> V7[单臂 6-DoF 采样 + 评分]
      V7 --> V8[双臂配对过滤]
      V8 --> F[candidates_obj.npz]
    end

    D1 --> E[evaluate_candidate 五阶段<br/>× REPEAT + qpos 噪声]
    F -->|--candidates| E
    E --> G[candidate CSV + stage CSV<br/>+ quality_score]
    G --> H[analysis/aggregate.py]
    H --> I1[基线图表 5.1–5.4]
    H --> I2[视觉图表 5.10–5.17]
    H --> I3[对比图表 5.18–5.23]
    H --> J[dataset.parquet]
```

### 3.3 分阶段任务（含依赖与验收标准）

| 阶段 | 任务 | 依赖 | 验收标准 |
|---|---|---|---|
| **Phase 0 先找** | 向队友 / 旧 Linux 机器（`/home/qianny/...`）找回：物体资产、视觉代码、quality score 公式、分析 notebook | — | 列出能找回的部分，剩下的才进入下面重写 |
| **Phase 1 工程底座** | G14 requirements、G15 .gitignore、G16 结果路径、G17 移走 legacy、`config/default.yaml` + argparse（`--scenes --num-candidates --repeat --headless --seed --method --candidates --out`） | — | 新环境 `pip install -r requirements.txt` 后，`python batch_grasp_pair_eval_schemeB.py --headless --num-candidates 5` 能跑通 big_box |
| **Phase 2 物体资产** | G1：放入 12 个物体 → `generate_scenes.py` → 每个场景 settle 后物体稳定、不穿透 | Phase 1 | 写一个 `tools/check_scenes.py`：逐个加载 + settle，打印 AABB 和最终速度，全部通过 |
| **Phase 3 基线补全** | G6 repeat + 噪声、G9 成功判定、G10 settle 步数、G4 quality_score、G3 让评估器接受完整 6-DoF 姿态（含 jaw 轴） | Phase 1 | 跑 big_box：CSV 多出 `repeat_id / quality_score / method` 列；`run_config.json` 记录全部超参 |
| **Phase 4 视觉模块** | V1 → V10，按顺序逐个做，每一步单独可视化验证 | Phase 2（需要场景） | 以 cubemiddle 为例：五视角图 → 点云与真实 mesh 的 Chamfer 距离很小 → 法向朝外 → 6-DoF 候选画在点云上合理 → 导出 ≥120 对候选 |
| **Phase 5 批量实验** | ① 基线：10 物体 × 1000 候选；② 视觉：5 物体 × 120 候选；③ **公平对比**：3 个共同物体（cubemiddle、cup、eyeglasses）两种方法都用 N 个候选（如 N=500） | Phase 3、4 | 每次运行一个独立 `results/<ts>/` 目录，`run_config.json` 可完整复现 |
| **Phase 6 分析出图** | G5：`aggregate.py` → 三个出图脚本（口径以 candidate CSV 的 `fail_stage` 为准）；G13 导出 dataset | Phase 5 | 一条命令生成报告第 5 章全部图表到 `results/figures/`，数值与报告一致（或给出差异说明） |
| **Phase 7 文档** | G18 README：安装、复现步骤、视觉管线说明、quality score 公式、数据集字段 | Phase 6 | 新人按 README 从零跑通 Phase 5 的最小版本 |

> 可以并行：Phase 2 和 Phase 3 互不依赖；Phase 4 的 V1–V6（感知部分）可以和 Phase 3 同时进行，只有 V9 输出格式要和 G3 一起定。

### 3.4 一键复现命令（目标形态）

```bash
# 1) 生成场景
python tools/generate_scenes.py --overwrite

# 2) 基线
python batch_grasp_pair_eval_schemeB.py --method aabb --num-candidates 1000 --repeat 1 --headless

# 3) 视觉候选 + 评估
python perception/run_visual_candidates.py --scenes cubemiddle cup eyeglasses airplane binoculars --num-pairs 120
python batch_grasp_pair_eval_schemeB.py --method visual --candidates results/visual_candidates/ --headless

# 4) 出图 + 数据集
python analysis/aggregate.py --runs results/<baseline_ts> results/<visual_ts>
python analysis/compare_methods.py
python analysis/export_dataset.py
```

---

## 4. 需要你们先确认的问题

1. **视觉代码和物体资产是否还在别处？**（决定 Phase 4 / 2 是"上传"还是"重写"）
2. **quality score 的公式**是什么？报告没写，必须找回或重新定义。
3. 报告 5.7 的 **"visual + opt" 里的 "opt" 具体指什么**？只是视觉候选的过滤参数，还是评估阶段也改了控制参数（夹爪力、抬升速度等）？这会影响对比实验是否公平。
4. 成功判定以哪个为准：代码里的 `lift ≥ 0.10 m`，还是报告里的"升到目标高度 + 保持满 2 s"？
