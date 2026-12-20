# Go2 AER 平地步态复现：问题诊断与修改总结

> 对应基线交接文档：[AER_HANDOFF.md](AER_HANDOFF.md)  
> 修改前基线 commit：`e14ed69` · 最终训练 commit：`6314434`（`master`）  
> 对应 3000 轮完整训练目录：`logs/rsl_rl/go2_demo_velocity/2026-12-09_13-27-26`

---

## 一、原问题回顾与根因定位

在基线版本（`e14ed69`）中，`Go2Demo-Velocity-AER` 平地 PPO 策略出现两个核心异常：
1. **`0.2 m/s` 低速欠速/站桩**；
2. **`0.5–1.2+ m/s` 全速段陷入四足同步并脚跳（pronking）**，未能复现 AER 论文中的低速四拍行走与提速后对角小跑切换。

经对照 `go2.usd` 物理参数、Isaac Lab 3.0 原生执行器链路、AER 论文（ICRA 2025 `arXiv:2403.20001v2`）与官方 `wtw_new` 实现，定位出三大主因并逐项修复：

| 问题模块 | 修改前（失真与缺陷） | 修改后（解决方法） | 涉及文件 |
|---|---|---|---|
| **1. Go2 物理与执行器失真** | 全 12 关节统一限幅 `23.5 N·m / 30.0 rad/s`（小腿严重欠矩且无高速降矩）；`friction=0.01` 静摩擦死区；`armature=0`；`Kp=25 / Kd=0.5` 对 `16.09 kg` 机身欠阻尼；缺 `rigid_props` / `articulation_props` | 按 `go2.usd` 真实 1.92:1 膝减速比配置 `DCMotorCfg`（髋/大腿 `23.7 N·m / 30.1 rad/s`，小腿 `45.43 N·m / 15.70 rad/s`）；去静摩擦 `0.0`；补反射转子惯量 `0.004 / 0.015`；阻尼按质量标定为 `Kd=0.7`；补齐非弃用 PhysX/Newton schema | [unitree.py](../../src/go2_demo/assets/robot/unitree.py) |
| **2. 平地 Teacher 观测与场景冗余** | 平地每步投射 187 路射线 `height_scanner`，Actor/Critic 247 维输入中 187 维（76%）为常数 `height_scan`；单帧仅含 `a_{t-1}`，缺少二阶动作平滑 `ActionRate2L2` 所需的 `a_{t-2}` | 平地关闭 `height_scanner`（`None`）与 `height_scan` 观测项，`base_height` 直接用世界高度 `z`；仅对 `last_actions` 启用 Isaac Lab 原生 2 步历史（`a_{t-2}, a_{t-1}`），`PolicyCfg` / `CriticCfg` 精简为 **72 维**；`CriticCfg` 显式关闭观测噪声 | [env_cfg.py](../../src/go2_demo/tasks/velocity/config/go2/env_cfg.py) |
| **3. 指令空间偏向与课程稀释低速** | `AERCommandsCfg` 仅采样单向前进 `vx ∈ [0.2, 1.2]`、`vy = 0`（纯前向对称指令天然偏向并脚跳）；课程仅看线速度且上限开到 `6.0 m/s`（扩至 `4.9 m/s` 后低速区占比不足 6%），且 `limit_x[0]=0.2` 会截断负速 | `AERCommandsCfg` 恢复对称全向初始采样 `vx ∈ [-1.0, 1.0]`、`vy ∈ [-0.5, 0.5]`、`wz ∈ [-1.0, 1.0]`；新增 `AERCurriculumCfg` 将上限收束至 `vx ∈ [-1.5, 2.5]`、`vy ∈ [-0.6, 0.6]`；`LinVelCommandLevels` 升级为线速度（`>0.8`）+ 偏航（`>0.7`）双门控 | [env_cfg.py](../../src/go2_demo/tasks/velocity/config/go2/env_cfg.py)<br>[curriculums.py](../../src/go2_demo/tasks/velocity/mdp/curriculums.py) |

---

## 二、具体修改明细与解决机理

### 1. Go2 物理属性与执行器模型修复（`458840c`）

修改文件：[src/go2_demo/assets/robot/unitree.py](../../src/go2_demo/assets/robot/unitree.py)

1. **按关节正则还原真实力矩-转速外特性（保留 Isaac Lab 3.0 原生 Newton Warp 快路径）**
   - 组名由 `"GO2HV"` 改为 `"base_legs"`，使用原生 `DCMotorCfg`（保持 `sim.use_newton_actuators=True`，零弃用警告、支持 CUDA-graph）：
     - `.*_hip_joint`、`.*_thigh_joint`：`actuator_effort_limit = saturation_effort = 23.7 N·m`，`actuator_velocity_limit = 30.1 rad/s`
     - `.*_calf_joint`：`actuator_effort_limit = saturation_effort = 45.43 N·m`，`actuator_velocity_limit = 15.70 rad/s`
   - **解决的问题**：此前全关节 `23.5 N·m` 使 `16.09 kg` Go2 在对角二足支撑时小腿长期顶死饱和（无法顺畅对角小跑），而 `30.0 rad/s` 又掩盖了小腿高速蹬伸时的反电动势降矩（让并脚猛跳占了便宜）。还原后既释放了对角支撑所需的小腿力矩余量，又恢复了高速蹬伸的自然降矩约束。
2. **质量标定 PD 阻尼、去除人工静摩擦、补全反射转子惯量**
   - `stiffness = 25.0`，`damping: 0.5 → 0.7`：
     - 仿真对比实测：`16.09 kg` Go2（比 `11.31 kg` Go1 重 42%）在 `Kp=20, Kd=0.5` 下静立会下沉至 `0.224 m`；在原 `Kp=25, Kd=0.5` 下垂向欠阻尼、弹跳抖动最大（`base_vz_std = 0.174 m/s`）；按质量比对齐阻尼到 `Kp=25, Kd=0.7` 后，零动作静立垂向抖动减半（`0.085 m/s`），稳定站在 `0.278 m`（`proj_g_z = -0.997`）。
   - `friction: 0.01 → 0.0`：消除 PhysX 静摩擦死区对低速微调力矩的阻滞。
   - `armature: 0.0 → {".*_hip_joint": 0.004, ".*_thigh_joint": 0.004, ".*_calf_joint": 0.015}`：按 $I_{\text{rotor}} N^2$ 反映 6.33:1 与 ~12.15:1 减速比，提高显式 PD 摆动相数值稳定性并使高频弹跳付出真实加速功。
3. **显式声明 Isaac Lab 3.0 非弃用 PhysX / Newton 刚体与关节链属性**
   - 原 `UsdFileCfg` 未设置 `rigid_props` 和 `articulation_props`，导致加载 `go2.usd` 默认的 `enabledSelfCollisions=True`、`solverPositionIterationCount=32` 及 PhysX 默认 `maxDepenetrationVelocity=10.0`。
   - 改为官方 Isaac Lab 3.0 非弃用 fragment 写法：
     - `rigid_props = PhysxRigidBodyCfg(disable_gravity=False, retain_accelerations=False, linear_damping=0.0, angular_damping=0.0, max_linear_velocity=1000.0, max_angular_velocity=1000.0, max_depenetration_velocity=1.0)`
     - `articulation_props = [PhysxArticulationCfg(enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0), NewtonArticulationCfg(self_collision_enabled=False)]`
   - 将硬编码 Windows 路径替换为基于 `Path(__file__).resolve().parent` 的相对路径解析。

> **排查中的关键取舍记录**：
> - **未采用 `tryment` 分支中直接导入的 `unitree_rl_lab` 执行器代码**：一是自定义 `UnitreeActuator` 子类会触发 Isaac Lab 3.0 `validate_newton_native_actuator_cfgs` 的 `ValueError`；二是该版本 Go2 配置漏拆了小腿减速比，反而把小腿同向峰值压到了 `20.2 N·m`（比旧版 `23.5 N·m` 更差），且默认 `min_delay=max_delay=0`、`friction=0.01`、`armature=0`。
> - **暂未保留物理子步动作延迟包装类（`actions.py` 已移除）**：为保持原有工程结构干净，且在当前“无 DR、给真值 `base_lin_vel`”的平地 Teacher 阶段，优先验证力学与观测/指令修复，后续真机部署阶段再视需要开启延迟。

---

### 2. 平地 Teacher 观测空间与场景精简（`6314434`）

修改文件：[src/go2_demo/tasks/velocity/config/go2/env_cfg.py](../../src/go2_demo/tasks/velocity/config/go2/env_cfg.py)

1. **移除平地无用射线高度图**
   - `VelocitySceneCfg.height_scanner: RayCasterCfg | None = None`（不再实例化 187 路 `RayCaster`，省下显存与每步射线开销，同时保留字段便于后续粗糙地形子类覆写）。
   - `RewardsCfg.base_height` 的 `params["sensor_cfg"] = None`（平地 `z=0` 直接以 `root_pos_w[:, 2] - 0.3` 计算，数学等价）。
   - 从 `ObservationsCfg.PolicyCfg` 与 `ObservationsCfg.CriticCfg` 删除 187 维 `height_scan`。
2. **精简至 72 维，仅对 `last_actions` 开启原生 2 步历史**
   - `PolicyCfg`（`enable_corruption=True`）与 `CriticCfg`（显式设 `enable_corruption=False`）均为 **72 维**：
     - 单帧本体观测（48 维）：`base_lin_vel(3)`、`base_ang_vel(3)`、`projected_gravity(3)`、`velocity_commands(3)`、`joint_pos(12)`、`joint_vel(12)`、`joint_effort(12)`。
     - 动作历史（24 维）：`last_actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0), history_length=2, flatten_history_dim=True)`，自动维护 $(a_{t-2}, a_{t-1})$ 并在 reset 时清空。
   - `StudentCfg` 保持单帧 **57 维**不变（供后续 GRU 蒸馏使用）。
   - **设计说明**：奖励项 `ActionRate2L2` 内部已自维护 `_prev_action` / `_prev_prev_action` 不会报错，但策略观测侧读不到奖励类私有变量；仅给 `last_actions` 开 `history_length=2`（不手写新类、不把全部 60 维堆叠成 180/600 维），既补齐二阶平滑所需 $a_{t-2}$（对齐 `wtw_new` 的 `observe_two_prev_actions`），又保持极高采样与收敛效率。

---

### 3. 全向速度指令与双门控课程对齐（`6314434`）

修改文件：[src/go2_demo/tasks/velocity/config/go2/env_cfg.py](../../src/go2_demo/tasks/velocity/config/go2/env_cfg.py) · [src/go2_demo/tasks/velocity/mdp/curriculums.py](../../src/go2_demo/tasks/velocity/mdp/curriculums.py)

1. **`AERCommandsCfg` 恢复对称全向指令分布**
   - `lin_vel_x: (0.2, 1.2) → (-1.0, 1.0)`
   - `lin_vel_y: (0.0, 0.0) → (-0.5, 0.5)`
   - `ang_vel_z: (-1.0, 1.0)`，`heading_command = False`
   - **解决的问题**：加入侧向与倒退速度后，纯前向对称并脚跳无法满足全向指令；同时初始分布中心在 `0` 附近，低速行走样本显著增加。
2. **新增 `AERCurriculumCfg` 与 `LinVelCommandLevels` 双门控**
   - `AERCurriculumCfg`（挂载到 `GO2AERCurriculumEnvCfg.curriculum`）：
     - `limit_x = (-1.5, 2.5)`、`limit_y = (-0.6, 0.6)`、`increment = 0.1`
     - 对齐 AER 论文图 2 的 `0 → 2.5 m/s` 全速段；即使扩满课程，低速区间 $|v_x| \le 0.5\text{ m/s}$ 仍占 **25%**（避免之前扩到 `4.9–6.0 m/s` 后低速样本跌破 6%）。
   - `LinVelCommandLevels` 新增可选偏航门控参数 `ang_reward_name="track_ang_vel_z_exp"`、`ang_threshold=0.7`：
     - 仅当 `tracking_score > 0.8` **且** `ang_tracking_score > 0.7` 时才扩张速度范围（对齐 `wtw_new`），并额外记录 `lin_vel_x_min` 与 `ang_tracking_score`。
   - 同步修正基础 `CurriculumCfg` 的 `limit_x = (-1.5, 2.5)`、`limit_y = (-1.0, 1.0)`，修复原 `limit_x[0] = 0.2` 会截断负速的隐患。

---

## 三、验证与训练结果

### 1. 改动前后的仿真冒烟验证（16 envs, CUDA）
- **物理与执行器验证**：确认原生 Newton `DCMotor` 路径激活、零弃用警告；USD 属性 `self_collisions=False / pos_iters=4 / vel_iters=0 / max_depen=1.0`；大负载蹬地测试中髋/大腿封顶 `23.70 N·m`，小腿突破旧 `23.5 N·m` 封顶直达 `45.43 N·m` 并随转速升高自然降矩至 `15.02 → 7.19 N·m`；1 秒零动作站立零终止，`mean_z = 0.278 m`，`energy_new_actual` 误差 `0.00e+00`。
- **观测、指令、课程与 PPO 闭环验证**：`policy=(16, 72)`、`critic=(16, 72)`、`student=(16, 57)`；确认未实例化 `RayCaster`；验证 `last_actions` 双步滚动、全向指令采样、课程双门控拦截与上限截断，以及 RSL-RL `OnPolicyRunner`（`72 → 512 → 256 → 128`）实际 PPO 更新通过。

### 2. 3000 轮正式训练结果（`2026-12-09_13-27-26`）

- 训练耗时约 **47 分钟**（`13:27:37 → 14:15:05`，`model_0.pt` 至 `model_2999.pt`，并已导出至 `exported/`），TensorBoard 核心终值如下：

| 指标 | 初始（it 0） | 结束（it 2999） | 说明 |
|---|---:|---:|---|
| `Train/mean_reward` | 0.0696 | **30.3595** | 稳步收敛 |
| `Train/mean_episode_length` | 13.33 | **976.51 / 1000** | 几乎全程无摔倒 |
| `Metrics/success_rate` | 0.1667 | **1.0000** | 100% 达标 |
| `Episode_Reward/track_lin_vel_xy_exp` | 0.0025 | **0.8776** | 权重 `1.0`（87.8%） |
| `Episode_Reward/track_ang_vel_z_exp` | 0.0022 | **0.4449** | 权重 `0.5`（89.0%） |
| `Episode_Reward/energy_new_actual` | 0.0054 | **0.7277** | 权重 `0.8`（91.0%） |
| `Episode_Reward/base_height` | -0.0015 | **-0.0053** | 机身高度稳定 |
| `Metrics/base_velocity/error_vel_xy` | 0.6441 | **0.1796 m/s** | 全向高动态范围均值 |
| `Metrics/base_velocity/error_vel_yaw` | 0.4977 | **0.1439 rad/s** | 偏航跟踪良好 |
| `Curriculum/lin_vel_x` | `[-1.0, 1.0]` | **`[-1.5, 2.5]`** | 完整扩满至目标上限 |
| `Curriculum/lin_vel_y_max` | `0.5` | **`0.6`** | 完整扩满至目标上限 |
| `Curriculum/tracking_score` / `ang_tracking_score` | 0.0 / 0.0 | **0.8486 / 0.8462** | 双门控稳定达标 |

---

## 四、后续验收与下一步建议

1. **定量步态验收（建议对 `model_2999.pt` 跑一次定速回放存档）**：
   ```powershell
   .venv\Scripts\python.exe logs\go2_acceptance\teacher_20261208_122750\evaluate_gait.py --checkpoint logs\rsl_rl\go2_demo_velocity\2026-12-09_13-27-26\model_2999.pt --speeds 0.2 0.5 0.8 1.2 1.8 2.5
   ```
   *(注：新策略观测已由 247 维精简为 72 维，请用 `evaluate_gait.py` 单独验收，不要把旧 247 维权重与新权重放进 `compare_checkpoints.py` 同场加载。)*
2. **面向蒸馏与真机部署的后续加固（按需分步打开）**：
   - 取消注释 [env_cfg.py](../../src/go2_demo/tasks/velocity/config/go2/env_cfg.py) 中的 `AEREventCfg`，开启机身质量增量 `[-0.1, 3.0] kg`、地面摩擦 `[0.05, 1.5]` 与随机初速/关节角 reset；
   - 若准备部署实机，可再为策略引入 `10–25 ms` 执行器延迟与短观测历史，并在 Teacher 验收通过后启动 `Go2-velocity-Distill-v0`（GRU Student `57` 维）蒸馏。
