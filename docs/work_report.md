# 双臂抓取仿真评估系统：代码补齐、重构与路径规划工作报告

> 对应 FYP 报告 *Bimanual Grasping Pair Determination and Evaluation*。前置的差距分析见 [gap_analysis_and_pipeline.md](gap_analysis_and_pipeline.md)。
> 所有代码都在 `dual_arm_example/` 下。本文的数字全部来自本次实际运行的结果目录（见第 6 节），不是报告里的数字。

## 0. 摘要

- **补齐了报告第 4 章的视觉管线（仓库原来完全没有）**。流程是：五视角 RGB-D 渲染 → 多视角点云融合 → 地面/离群点滤波与法向估计 → 形状模型与方向族 → 单臂 6-DoF 抓取采样 → 双臂配对 → 物体坐标系下的候选文件。13 个物体每个都能在 2–9 秒内生成候选。
- **补齐了报告第 5 章的实验分析**：成功率、失败阶段、失败原因、各阶段通过率、质量分数、滑移、接触率等图表，还有基线与视觉方法的对比表和结构化数据集导出（CSV / Parquet）。
- **新增点到点路径规划**。抓取动作的每一段都用最小加加速度（min-jerk）的 SE(3) 插值，并考虑速度、加速度、角速度上限。遇到物体时自动插入"抬起–平移–下降"的绕障中间点。双臂同步，并检查两手腕间距。抬升阶段按 min-jerk 轨迹闭链抬起物体。
- **重构架构**：1436 行的单文件 `batch_grasp_pair_eval_schemeB.py` 拆成 `bimanual_grasp/` 包（顶层 13 个模块，外加 `perception/` 和 `analysis/` 两个子包）。所有参数集中到 `config/default.yaml`，命令行可用 `--set` 覆盖，并新增无头模式、重复试验和关节噪声。
- **修复了旧代码里的 10 个 bug**。最严重的三个：
  - 左臂完全没有重力补偿；
  - 物体中途掉落仍被判为"成功"；
  - 非 box 物体的包围盒是一个写死的 ±5 cm 立方体。
- **实验结果**（13 个物体，共 5672 次试验）：
  - 视觉候选的成功率为 **33.3%**，AABB 基线为 **3.5%**。视觉方法在 11 个物体上都更好，其余 2 个两种方法都是 0。
  - 路径规划使视觉候选的成功率提高 **7.9 个百分点**，但对 AABB 候选略有负面影响（见 6.4）。
  - 眼镜、手机这类薄物体两种方法都无法抓起。
- **工程化**：`.gitignore`，取消跟踪 `.pyc`，`requirements.txt`，`tests/test_core.py`（13 项测试，全部通过），旧脚本移入 `legacy/` 并去掉写死的 `/home/qianny/...` 路径，README 增加 v2 快速上手。

---

## 1. 重构后的代码架构

### 1.1 目录结构

```
dual_arm_example/
├── run_eval.py                  # 评估入口（= python -m bimanual_grasp.runner）
├── run_perception.py            # 视觉候选生成入口
├── run_analysis.py              # 出图 / 出表 / 数据集入口
├── batch_grasp_pair_eval_schemeB.py   # 兼容入口：转调 runner，默认带 viewer
├── config/default.yaml          # 全部参数（与 config.py 的 dataclass 一一对应）
├── requirements.txt
├── bimanual_grasp/
│   ├── config.py        # RobotConfig / ControlConfig / StageConfig / PlanningConfig /
│   │                    # SamplingConfig / QualityConfig / RunConfig；YAML + --set 覆盖
│   ├── geometry.py      # 抓取坐标系、物体系↔世界系、SLERP、线段–AABB 相交
│   ├── sim.py           # SimContext：模型、mink IK、ArmHandle（关节/自由度/执行器地址）、
│   │                    # 重力补偿、状态保存/恢复、viewer 可选
│   ├── scene.py         # 自动发现 freejoint 物体、真实 AABB、场景列表
│   ├── contacts.py      # 向量化接触查询、接触力统计、分臂接触监视器
│   ├── candidates.py    # GraspCandidate 数据类、AABB 基线采样器、npz 存取（物体系）
│   ├── planning.py      # ★ 点到点路径规划（第 3 节）
│   ├── evaluator.py     # 五阶段闭环评估 + 失败原因 + 质量分数
│   ├── quality.py       # 质量分数定义
│   ├── results.py       # CSV 字段、ResultLogger、StageRecorder（每次试验固定 5 行阶段记录）
│   ├── runner.py        # 命令行、场景循环、重复试验、汇总
│   ├── viewer.py        # 键盘交互 + 候选/路径可视化标记
│   ├── perception/      # ★ 视觉管线（第 4 节）
│   │   ├── camera.py  pointcloud.py  preprocess.py  shape_model.py
│   │   ├── grasp_sampler.py  pairing.py  pipeline.py  visualize.py
│   └── analysis/        # ★ 第 5 章分析
│       ├── aggregate.py  figures.py  export_dataset.py
├── tools/
│   ├── make_primitive_objects.py  # 生成 12 个报告物体的几何替身 + 场景 XML
│   └── check_scenes.py            # 每个场景落定后的质量、尺寸、穿地、速度检查
├── tests/test_core.py
└── legacy/                      # v1 主脚本及早期实验脚本（只读参考）
```

### 1.2 数据流

```
scenes/*.xml ──► perception.pipeline ──► results/visual_candidates/candidates_<scene>.npz
     │                                         │ (物体坐标系位姿 + 宽度 + 分数)
     │            candidates.sample_aabb ──────┤ (基线)
     ▼                                         ▼
 runner ──► SimContext.settle ──► CandidateEvaluator.evaluate (×候选 ×重复)
                                      │  S1 预抓取 ─ S2 接近 ─ S3 闭合 ─ S4 抬升 ─ S5 保持
                                      │  每段由 PointToPointPlanner 生成同步轨迹
                                      ▼
            results/<run>/scene_*.csv, *_stage_metrics.csv, top5_*.json, summary_all.json
                                      ▼
            run_analysis ──► fig_*.png, table_*.csv/.md, dataset/bimanual_grasp_dataset.{csv,parquet}
```

### 1.3 设计要点

| 问题（v1） | 现在的做法 |
|---|---|
| 参数散落在 1400 行脚本的全局变量里 | 统一放在 dataclass + YAML 中，每次运行把完整配置写入 `run_config.json`，结果可复现 |
| 关节、执行器用硬编码下标 | `ArmHandle` 通过名字查 `jnt_qposadr / jnt_dofadr / actuator_trnid`，并校验执行器与关节一一对应 |
| 必须开 viewer | `--headless`：无 viewer、无 sleep，单个候选约 0.5 s |
| 结果路径是相对路径，运行目录不同结果就分散两处 | `RESULTS_ROOT` 固定为 `dual_arm_example/results/`，与运行目录无关 |
| 候选只存世界坐标 | 同时存世界系、中心系、物体系；读取时按物体当前位姿重新变换（`rebased`） |
| 失败原因只有字符串 | `fail_stage` 与 `fail_reason` 分开存；阶段 CSV 中每次试验固定 5 行（未执行的阶段记为 skipped），避免报告 5.3.1 提到的重复计数 |

---

## 2. 修复的问题与优化

### 2.1 Bug 修复（按影响排序）

| # | 旧行为 | 影响 | 修复 |
|---|---|---|---|
| B1 | 重力补偿用**执行器下标**当作**自由度下标**写 `qfrc_applied` | 左臂（dof 13–18）没有任何重力补偿，补偿反而加到了别的自由度上 | 用 `jnt_dofadr` 计算每条链的 dof 地址；`test_gravity_comp_covers_both_arms` 覆盖此项 |
| B2 | 成功判据是 `lift>=0.10 and hold>0` | 抬起后**中途掉落**也算成功，成功率被高估 | 改为：双臂接触 + 抬升 ≥ 0.8×目标高度 + 保持 ≥ 0.95×保持时长，否则记 `insufficient_lift_or_hold` |
| B3 | 非 box 几何体的 AABB 是写死的 ±0.05 m | 圆柱、网格类物体的候选位置与物体实际尺寸无关 | 对物体所有 geom 用 `model.geom_aabb` 加位姿求并集 |
| B4 | 左右臂按 **y** 分配 | 左臂（安装在 −x）可能被分到右侧，两臂交叉 | 默认按 **x** 分配；`--set sampling.assign_arms_by=y` 可复现旧行为 |
| B5 | 阶段 1/2 从不检查是否到位 | IK 未收敛时继续闭合，失败被错误地归到"无接触" | 每段结束记录 TCP 位置/姿态误差 `reach_err_*`；`enforce_reach=true` 时超出容差直接判 `unreachable / approach_blocked` |
| B6 | 只要有一只手接触就算闭合成功 | 单手接触的失败被推迟到抬升阶段 | `contact_mode=both_arms`，并区分 `no_contact_left/right` |
| B7 | 抬升、保持阶段每帧检查接触 | 接触点在单帧抖动就判失败 | 连续 6 帧无接触才判失败（`lost_contact_debounce`）；物体落后指令高度 5 cm 才判 `dropped` |
| B8 | settle 步数为 500（报告写的是 1000） | 物体可能尚未静止就开始采样 | 统一为 1000，写入配置 |
| B9 | 自由关节物体按名字写死 | 换物体就要改代码 | `discover_freejoint_object`：要求场景中恰好一个 freejoint，并包含其子 body |
| B10 | `REPEAT_PER_CAND`、`QPOS_NOISE_STD`（报告 3.8.5）不存在 | 无法做稳健性实验 | `--repeat N --qpos-noise σ`，每次重复都从同一个保存的初始状态出发 |

### 2.2 性能与工程优化

- **接触查询向量化**：v1 在 Python 里逐个遍历 `data.contact`。现在用 numpy 掩码一次算出（`contacts._pair_mask`）。
- **无头批量**：去掉 viewer 和 `time.sleep` 后，单个候选五个阶段约 0.5 s，120 个候选 × 13 个物体的一组实验约 15 分钟（4 组并行）。
- **配置化**：任意参数都可以在命令行覆盖，例如 `--set stage.lift_height=0.2 planning.max_lin_vel=0.25`。
- **可复现**：`--seed` 控制采样和噪声；`run_config.json` 记录所有参数和 MuJoCo 版本。
- **兼容性**：`batch_grasp_pair_eval_schemeB.py` 仍可直接运行（带 viewer）；`--no-planning` 复现 v1 的"直接给目标位姿 + 固定时长"运动方式，供对比使用。

### 2.3 场景与物体资产

报告里的 10 个物体（cup、mug、phone、fryingpan、eyeglasses、headphones、gamecontroller、torus、airplane、binoculars）和两种立方体在仓库里**都没有模型文件**。`tools/make_primitive_objects.py` 用基本几何体（box、cylinder、capsule 组合）按真实尺寸搭出替身，例如杯子带空心杯壁，平底锅带锅柄，眼镜由镜框和镜腿组成，耳机带头梁。

- 生成了 12 个物体和对应的 `scenes/scene_<name>.xml`，物体密度 300 kg/m³，摩擦系数 1.2。
- `tools/check_scenes.py` 验证 13 个场景（含原有的 big_box）在 1000 步后全部静止，且没有穿地。

> ⚠️ 这些是**几何替身**，不是报告用的原始网格。成功率的绝对值不能直接和报告比较。拿到原始 mesh 后，放进 `objects/object_sim/<name>/` 并重新生成场景，即可用同一套流程重跑。

---

## 3. 点到点路径规划（新增：`bimanual_grasp/planning.py`）

### 3.1 为什么需要

v1 中每个阶段直接把 IK 目标设为终点位姿，然后固定运行 0.6 s 或 0.8 s。这样做有三个问题：

1. 末端沿着 IK 收敛的方向"冲"向目标，速度不受控，起步和停止的加速度很大，对物体和接触都是冲击。
2. 从初始位姿到预抓取位姿的直线可能**穿过物体**，例如目标在物体另一侧时，手指先撞到物体再绕过去。
3. 两臂各走各的，到达时间不同。一只手先碰到物体会把物体推走，另一只手就扑空了。

### 3.2 方法

**(1) 时间参数化：最小加加速度（quintic）**

$$ s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5,\quad \tau = t/T \in [0,1] $$

起点和终点的速度、加速度都为 0。峰值速度为 $1.875\,d/T$，峰值加速度为 $5.774\,d/T^2$。每段的时长取以下几项的最大值，保证不超过任何一个上限：

$$ T = \max\Big(T_{\min},\ \tfrac{1.875\,d}{v_{\max}},\ \sqrt{\tfrac{5.774\,d}{a_{\max}}},\ \tfrac{1.875\,\theta}{\omega_{\max}}\Big) $$

默认上限：$v_{\max}=0.35$ m/s，$a_{\max}=1.5$ m/s²，$\omega_{\max}=1.5$ rad/s。

**(2) SE(3) 插值**：位置线性插值，姿态用 SLERP，两者共用同一个 $s(\tau)$，所以位置和姿态同时起步、同时到达。

**(3) 绕障中间点**：把物体真实 AABB 外扩 `safe_clearance = 6 cm` 作为障碍盒。如果起点到终点的直线（slab 法相交检测）穿过障碍盒，就插入中间点：

```
start ──► retreat_up(抬到安全高度) ──► move_over(目标正上方) ──► goal
```

如果目标位于物体顶面以下（低位侧抓），从正上方下降仍会穿过盒子。这时改为从盒子外侧下降：`move_over_side → descend_side → goal`。

**(4) 双臂同步**：左右臂的路线段数不同时，在短的一侧补 `hold` 段；每一段取两臂各自所需时长的最大值，所以两臂**同时出发、同时到达每个中间点**。

**(5) 双臂间距检查**：沿同步轨迹采样 60 个点，计算两个手腕法兰（TCP 沿接近轴后退 15 cm）之间的最小距离，小于 `min_arm_separation = 0.10 m` 时判 `plan_fail:arm_clearance`。这里用法兰而不是 TCP，因为在小物体上两个 TCP 本来就可以很近（相向夹持），真正会碰撞的是手腕和夹爪本体。

**(6) 各阶段的使用方式**

| 阶段 | 规划 |
|---|---|
| S1 预抓取 | 绕障规划 + 同步，速度 1.0× |
| S2 接近 | 沿接近轴直线（guarded approach），速度 0.5× |
| S3 闭合 | 保持位姿，夹爪闭合 0.5 s |
| S4 抬升 | `ObjectLiftPlan`：物体坐标系按 min-jerk 竖直抬起，两只手的目标 = 物体位姿 × 抓取时记录的相对位姿；同时启用 mink `RelativeFrameTask` 约束两手相对位姿（闭链），速度 0.6× |
| S5 保持 | 保持终点，统计速度、滑移、相对误差、接触率 |

每次试验记录 `plan_time`、`path_len_left/right`、`n_waypoints`、`min_arm_separation`，可直接用于分析。viewer 模式下还会把规划路径画成折线。

### 3.3 验证

- `test_min_jerk_profile`：边界条件，以及峰值速度和加速度的解析值。
- `test_planner_respects_limits_and_avoids_box`：对 800 个采样点检查最大线速度不超过上限，左臂路径不进入外扩障碍盒，两臂时长与段数相等。
- `test_object_lift_plan`：抬升的起点、终点和速度上限。
- 规划开 / 关的消融实验见第 6.4 节。

---

## 4. 视觉 6-DoF 候选生成管线（新增：`bimanual_grasp/perception/`）

对应报告 4.2–4.9。环境里没有 open3d，所以全部用 numpy 和 scipy（`cKDTree`、稀疏连通分量）实现。

| 步骤 | 模块 | 实现 | 对应报告 |
|---|---|---|---|
| 多视角 RGB-D | `camera.py` | MuJoCo `Renderer` 在 top/front/back/left/right 五个视角渲染 640×480 的 RGB、深度和分割图；内参由 `fovy` 计算；相机位姿取立体双眼位置的平均值，用 CV 约定 $R_{wc}=[\mathbf r, -\mathbf u, \mathbf f]$ | 4.3 |
| 反投影与融合 | `pointcloud.py` | $X_w = R_{wc} K^{-1}[u,v,1]^T z + t$，五视角拼接后做体素下采样（3 mm）；另提供 TSDF 融合（`--fusion tsdf`） | 4.4 |
| 掩码 | `pipeline.py` | 默认用分割图里物体的 geom id；`--masking geometric` 只靠 ROI、RANSAC 平面和聚类，不使用真值 | 4.4 |
| 滤波 | `preprocess.py` | ROI 裁剪 → RANSAC 去地面 → 统计离群点 → 半径离群点 → 最大连通簇 | 4.5 |
| 法向 | `preprocess.py` | 20 邻域 PCA，按质心向外定向，并输出曲率 | 4.5 |
| 形状模型 | `shape_model.py` | k-means 聚成 40 个 patch（位置 + 法向加权），丢弃法向不一致的 patch，再按 30° 贪心合并成方向族；按尺寸比判断 flat/compact | 4.6 |
| 单臂 6-DoF | `grasp_sampler.py` | 在种子点处，接近方向 = −patch 法向（细特征处另外尝试局部法向），夹爪轴绕接近轴取 6 个角度，每个角度取 2 个深度。每个抓取依次：重新居中闭合区间 → 检查张开手指和掌心与点云的碰撞 → 检查宽度 → 检查两侧支撑点 → 检查指尖离地 → 检查对径一致性。评分 = 0.35 对径 + 0.2 平衡 + 0.15 宽度 + 0.15 支撑 + 0.15 竖直度，最后做 NMS（考虑夹爪对称翻转） | 4.7 |
| 双臂配对 | `pairing.py` | 依次过滤：距离区间（与物体尺寸相关）→ 接近方向夹角（扁平物体允许两个都竖直向下）→ 单臂分数 → 按掌心 x 分左右且不交叉 → 肩部可达半径 0.85 m → 法兰间距 → 预抓取离地。综合分 = 0.25(s_l+s_r) + 0.3 质心平衡 + 0.2 对向性，再做多样性筛选，取前 120 对 | 4.8 |
| 多坐标系表示 | `candidates.py` | 同时保存世界系、中心系、物体系的位姿和宽度/分数，存为 npz + json | 4.9 |

**调试中发现并解决的问题**（这些都是报告第 4 章没有写、但实现时必须处理的）：

- **立体相机**：MuJoCo 的 `scene.camera[0]` 是左眼位置，直接使用会导致点云整体偏移。需要取两眼平均。
- **薄物体**（眼镜、手机，厚度不到 1 cm）：固定的抓取深度会把指尖推到地面以下，导致所有候选都被拒绝。改为对朝下的抓取按离地间隙截断深度。
- **扁平物体**的唯一可行抓取是两只手都从上方抓，被"接近方向夹角 ≤ 60°"的规则全部过滤掉了。对两个都竖直向下的抓取豁免此规则。
- **细特征**（锅沿、镜框、把手）被大 patch 的平均法向抹平。额外用单点法向作为接近方向。修改后，平底锅的配对数从 0 增加到 120。
- **TCP 间距不能作为碰撞判据**：小物体上相向夹持时两个 TCP 本来就很近。改为检查法兰间距（规划和配对都改了）。修改后，cubemedium 的配对数从 0 增加到 120。

**结果**（`results/visual_candidates/perception_summary.json`）：

| 物体 | 形状类 | 物体点数 | 方向族 | 单臂抓取 | 双臂候选 | 重建尺寸 (m) | 真值尺寸 (m) | 耗时 (s) |
|---|---|---|---|---|---|---|---|---|
| airplane | flat | 4770 | 8 | 226 | 120 | 0.240×0.256×0.059 | 0.240×0.256×0.067 | 6.0 |
| binoculars | compact | 5295 | 10 | 234 | 120 | 0.134×0.120×0.057 | 0.134×0.120×0.060 | 7.3 |
| cubemedium | compact | 1858 | 7 | 247 | 120 | 0.060×0.060×0.053 | 0.060×0.060×0.060 | 8.5 |
| cubemiddle | compact | 2640 | 6 | 240 | 120 | 0.080×0.080×0.055 | 0.080×0.080×0.060 | 5.5 |
| cup | compact | 5106 | 12 | 300 | 120 | 0.081×0.081×0.086 | 0.081×0.081×0.090 | 8.5 |
| eyeglasses | flat | 982 | 2 | 15 | 7 | 0.134×0.162×0.004 | 0.136×0.165×0.010 | 1.9 |
| fryingpan | flat | 12358 | 10 | 136 | 120 | 0.392×0.205×0.042 | 0.394×0.205×0.047 | 8.4 |
| gamecontroller | compact | 3736 | 10 | 166 | 120 | 0.170×0.125×0.036 | 0.188×0.131×0.049 | 5.9 |
| headphones | flat | 3012 | 16 | 92 | 120 | 0.240×0.139×0.020 | 0.240×0.142×0.028 | 4.3 |
| mug | compact | 5858 | 12 | 300 | 120 | 0.120×0.086×0.091 | 0.121×0.086×0.095 | 8.4 |
| big_box | flat | 9356 | 5 | 65 | 32 | 0.160×0.320×0.035 | 0.160×0.320×0.040 | 4.8 |
| phone | flat | 1396 | 3 | 26 | 37 | 0.072×0.148×0.005 | 0.072×0.150×0.009 | 2.5 |
| torus_large | flat | 6192 | 16 | 155 | 120 | 0.216×0.216×0.031 | 0.231×0.231×0.051 | 5.2 |

水平方向的重建误差在 2 mm 以内（gamecontroller 和 torus 的侧面有遮挡，误差较大）。高度系统性偏低约 5 mm，因为贴近地面的一层点被 RANSAC 去地面时一起去掉了。这对抓取影响不大：抓取需要的指尖离地间隙本来就在 1 cm 以上。

图（`results/visual_candidates/figures/`，部分已复制到 `docs/figures/`）：`*_views.png`（五视角 RGB/深度/掩码）、`*_cloud.png`（融合点云与滤波后点云 + 法向）、`*_families.png`（patch 与方向族）、`*_candidates.png`（单臂抓取与双臂配对）。

---

## 5. 质量分数（新增：`quality.py`）

报告 5.6.5 和 5.7 用到了 quality score，但没有给出公式。这里新定义一个 [0,1] 内的加权和，权重可以在 `quality:` 配置段中修改：

| 项 | 定义 | 权重 |
|---|---|---|
| lift | clip(抬升高度 / 目标高度, 0, 1) | 0.25 |
| hold | clip(保持时长 / 目标时长, 0, 1) | 0.20 |
| slip | exp(−最大滑移 / 0.02 m)（未抬起时为 0） | 0.20 |
| contact | 保持阶段的双臂接触率 | 0.15 |
| stability | exp(−物体线速度 RMS / 0.05 m/s) | 0.10 |
| coordination | exp(−相对位置误差 / 0.01 m − 相对姿态误差 / 5°) | 0.10 |

> 这是**新定义的**指标。写进论文前请确认它和你们报告中的表述一致，或者替换成你们原本使用的公式（只需改 `quality.py` 一个函数）。

---

## 6. 实验结果

### 6.1 实验设置

| 项 | 值 |
|---|---|
| 物体 | 13 个场景（12 个几何替身 + 原有 big_box） |
| 候选 | 每物体最多 120 对。AABB 基线固定 120；视觉方法取配对结果，其中 eyeglasses 7、big_box 32、phone 37，其余 120 |
| 运行 | `aabb`、`visual`（开启规划），以及对应的 `*_noplan`（v1 运动方式），共 4 组 |
| 试验数 | aabb / aabb_noplan 各 1560，visual / visual_noplan 各 1276，合计 5672 |
| 成功判据 | 双臂都接触，抬升 ≥ 0.24 m（目标 0.30 m 的 80%），保持 ≥ 1.9 s（目标 2 s 的 95%），全程未掉落 |
| 结果目录 | `dual_arm_example/results/final_{aabb,visual,aabb_noplan,visual_noplan}/`、`results/analysis/` |

复现命令：

```bash
python run_perception.py --figures
python run_eval.py --method aabb   --num-candidates 120 --headless --out results/final_aabb
python run_eval.py --method visual --num-candidates 120 --headless --out results/final_visual
python run_eval.py --method aabb   --num-candidates 120 --headless --no-planning --out results/final_aabb_noplan
python run_eval.py --method visual --num-candidates 120 --headless --no-planning --out results/final_visual_noplan
python run_analysis.py results/final_aabb results/final_visual results/final_aabb_noplan results/final_visual_noplan --out results/analysis
```

### 6.2 基线（AABB）与视觉方法对比

![success by object](figures/fig_success_by_object.png)

| 物体 | AABB 成功率 | 视觉成功率 | AABB 质量分 | 视觉质量分 |
|---|---|---|---|---|
| mug | 6.7% | **79.2%** | 0.07 | 0.70 |
| cup | 12.5% | **63.3%** | 0.15 | 0.61 |
| cubemiddle | 3.3% | **53.3%** | 0.04 | 0.51 |
| big_box | 10.0% | **50.0%** | 0.09 | 0.47 |
| cubemedium | 3.3% | **44.2%** | 0.04 | 0.41 |
| binoculars | 8.3% | **42.5%** | 0.09 | 0.45 |
| gamecontroller | 0.0% | **20.0%** | 0.00 | 0.23 |
| torus_large | 0.0% | **14.2%** | 0.00 | 0.14 |
| airplane | 0.0% | **10.0%** | 0.00 | 0.14 |
| headphones | 0.0% | **10.0%** | 0.00 | 0.12 |
| fryingpan | 0.8% | **4.2%** | 0.01 | 0.05 |
| eyeglasses | 0.0% | 0.0% | 0.00 | 0.00 |
| phone | 0.0% | 0.0% | 0.00 | 0.00 |
| **全部** | **3.5%** (54/1560) | **33.3%** (425/1276) | 0.04 | 0.33 |

（数据来自 `results/analysis/table_compare_aabb_vs_visual.md`，各项指标的差值也在这个文件里。）

- 视觉方法在 11 个物体上都高于基线，没有一个物体比基线差。
- 对紧凑物体（杯子、立方体、望远镜），视觉方法的成功率在 42–79%；扁平或细长物体（飞机、耳机、环、平底锅）只有 4–20%。
- **眼镜和手机两种方法都是 0**。它们厚度不足 1 cm，Robotiq 2F-85 从地面上无法形成稳定夹持：闭合时手指先碰到地面，或者只夹住边缘。这是物理极限，不是算法问题。要抓起这类物体，需要推到桌边、铲起等非抓握动作，或者换用吸盘。
- **AABB 基线为什么这么低**：它的抓取点由 AABB 面采样得到，TCP 落在包围盒表面外约 6 mm，手指与物体几乎没有重叠；同时很多目标在 UR5 工作空间边缘，抓取时 TCP 平均误差有 56 mm。86% 的 AABB 试验失败在 S3 闭合阶段（无接触）。
- 与 v1 结果（`results/20260130_115939`，big_box 上 33%）不可直接比较。v1 的成功判据是"抬 10 cm 且保持时长 > 0"，中途掉落也算成功，而且只测了一个物体。

### 6.3 失败阶段与原因

![fail reasons](figures/fig_fail_reasons.png)
![stage pass](figures/fig_stage_pass.png)

| 阶段累计通过率 | aabb | aabb_noplan | visual | visual_noplan |
|---|---|---|---|---|
| S1 预抓取 | 99.9% | 100% | 100% | 100% |
| S2 接近 | 99.9% | 100% | 100% | 100% |
| S3 闭合 | 14.0% | 11.7% | **61.7%** | 50.4% |
| S4 抬升 | 4.2% | 6.6% | **39.0%** | 31.2% |
| S5 保持（=成功） | 3.5% | 5.4% | **33.3%** | 25.4% |

- **S3 闭合是最大的瓶颈**，所有方法都是如此。S1、S2 几乎不会失败，因为可达性默认只记录、不判失败（`enforce_reach=false`），未到位的候选会在 S3 表现为"无接触"。如果要把这部分单独统计成"不可达"，可以加 `--set stage.enforce_reach=true`。
- 视觉方法的失败主要是：S3 无接触 38%、S4 掉落 15%、抬升或保持中失去接触 14%。按物体看（`table_fail_stage_visual.md`），平底锅、环、飞机、耳机的失败集中在 S3：这些物体只有锅沿、环体、机翼这类细薄部位可以夹，指尖定位误差稍大就夹空。
- 成功试验的中位最大滑移是 1.9 cm，失败试验是 7.6 cm；成功试验抓取时的 TCP 中位误差是 25 mm，失败试验是 34 mm。

### 6.4 路径规划消融

![planning ablation](figures/fig_planning_ablation.png)

| 运行 | 规划 | 成功率 | 质量分 | 预抓取 TCP 误差 | 抓取 TCP 误差 | 平均路径长度 | 最小法兰间距 | 单次试验耗时 |
|---|---|---|---|---|---|---|---|---|
| visual | 开 | **33.3%** | **0.33** | 21.7 mm | 29.2 mm | 0.49 m | 0.31 m | 0.64 s |
| visual_noplan | 关 | 25.4% | 0.26 | 27.0 mm | 33.0 mm | — | — | 0.15 s |
| aabb | 开 | 3.5% | 0.04 | 49.0 mm | 56.4 mm | 0.52 m | 0.42 m | 0.59 s |
| aabb_noplan | 关 | 5.4% | 0.06 | 59.4 mm | 54.5 mm | — | — | 0.10 s |

- **对视觉候选，规划带来 +7.9 个百分点的成功率**（324 → 425 次成功，n=1276，双比例 z≈4.4，显著）。主要来自 S3 闭合通过率从 50% 提高到 62%。两臂同步到达，避免了一只手先把物体推开；接近段的速度可控，也减少了指尖撞到物体。
- **对 AABB 候选，规划反而略低**（5.4% → 3.5%，84 → 54 次，z≈2.6）。开启规划后进入抬升阶段的试验更多（218 对 183），但抬升中掉落的也更多（110 对 32）。AABB 抓取本身只是勉强接触（见 6.2），开启规划后更多这类边缘抓取通过了闭合，然后在抬升中滑落；关闭规划时它们直接在闭合阶段失败。两种模式用的是同一个掉落判据（物体高度落后指令高度超过 5 cm），区别在于抬升时长：规划模式受 0.21 m/s 的抬升速度上限约束，抬升 0.30 m 需要约 2.7 s，旧模式只用 1 s。边缘抓取承受重力的时间更长，就更容易滑落。这只是推测，**尚未验证**，列为后续工作。
- 规划本身很便宜：平均每次 `plan_time` 约 1 ms。单次试验耗时从 0.15 s 增加到 0.64 s，是因为执行时间变成了按速度上限推算的真实时长，而不是固定的 0.6–0.8 s。

### 6.5 数据集

`results/analysis/dataset/bimanual_grasp_dataset.{csv,parquet}`：共 5672 行，每行一次试验。字段包括：

- 物体系和世界系位姿；
- 接近轴和夹爪轴方向；
- 视觉候选的宽度和分数；
- 成功标签、失败阶段和原因；
- 全部稳定性指标。

字段说明见同目录下的 `DATASET_README.md`。这对应报告目标 5 中的"结构化数据集"。

---

## 7. 局限与后续建议

1. **物体是几何替身**：报告中的原始网格不在仓库里，成功率绝对值不能与报告对比。建议拿到 mesh 后重跑第 6.1 节的命令，代码不需要修改。
2. **质量分数是新定义的**（第 5 节），需要和论文统一。
3. **可达性**：AABB 候选中很多目标超出 UR5 的舒适工作空间。默认只记录误差、不判失败，以便和 v1 行为对齐。正式实验建议开启 `enforce_reach=true`，把"不可达"和"夹空"分开统计。
4. **规划对 AABB 的负面效果**（6.4）：可以用 `--set planning.lift_speed_scale=1.4`（让抬升时长接近 1 s）验证上面的推测。
5. **薄物体**（眼镜、手机）在当前的夹爪和地面设置下无法成功，需要换策略（例如推到桌边，或用吸盘）。
6. **视觉管线默认使用仿真分割掩码**。`--masking geometric` 是不使用真值的版本（ROI + RANSAC + 聚类），本次实验没有单独评估它的成功率。
7. 规划是**笛卡尔空间**的。关节空间的碰撞（例如肘部与支架）只靠 IK 的姿态任务间接约束，没有显式的关节空间碰撞检查。如需更稳健，可以在 `PointToPointPlanner` 后面接一个关节空间的碰撞检查或 RRT。

---

## 附录：本次新增与修改的文件

- **新增**：
  - `bimanual_grasp/` 整个包（顶层 13 个模块 + `perception/` 9 个 + `analysis/` 4 个）
  - `run_eval.py`、`run_perception.py`、`run_analysis.py`
  - `config/default.yaml`、`requirements.txt`、`tests/test_core.py`
  - `tools/make_primitive_objects.py`、`tools/check_scenes.py`
  - 12 个物体目录和 12 个场景 XML
  - 仓库根目录的 `.gitignore`
  - `docs/work_report.md`（本文）、`docs/figures/`
- **改为兼容入口**：`batch_grasp_pair_eval_schemeB.py`（原文件保存为 `legacy/batch_grasp_pair_eval_schemeB_v1.py`）
- **移动到 `legacy/`**：`grasp_pair_evaluation.py`、`grasp_pair_evaluation_ur5.py`、`test.py`、`load_ur5.py`、`debug_contacts.py`、`inspect_black_artifacts.py`、`inspect_model_visibility.py`（并修正了写死的路径）
- **修正路径**：`trans_single_arm_2_dual.py`
- **README**：根目录和 `dual_arm_example/` 的 README 都在开头加了 v2 快速上手
- **取消跟踪**：5 个 `.pyc` 文件（`git rm --cached`，文件仍在本地）

所有改动都**没有提交**。
