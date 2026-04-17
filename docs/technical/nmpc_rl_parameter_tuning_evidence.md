# xarm6_nmpc_rl 调参参数论文依据与工程结论（严谨版）

## 1. 文档目的与范围
本文针对当前 `xarm6_nmpc_rl` 项目里 **RL 实际在调的 7 个 NMPC 参数**，给出：
- 代码定位（可追溯到具体文件）
- 参考论文依据（先给证据，再给结论）
- 工程结论（如何在双臂动态避障场景里使用）

当前 RL 参数向量定义位置：
- `src/xarm6_nmpc_rl/param_space.py:30-39`
- `src/xarm6_nmpc_rl/native/xarm6_nmpc_rl_cpp_core.cpp:171-183`

参数集合为：
- `w_obstacle`
- `obstacle_clearance`
- `w_track`
- `w_dctrl`
- `ref_s_dot`
- `horizon`
- `w_orientation_terminal`

## 2. 代码中的目标函数与参数作用位点
NMPC 代价函数由 C++ 实现（`joint_tracking_cost`）：
- `src/xarm6_nmpc_rl/native/xarm6_nmpc_rl_cpp_core.cpp:236-350`

对应核心项（离散形式）：
- 跟踪项：`w_track * ||q_k - q_ref_k||^2`
- 控制变化平滑项：`w_dctrl * ||u_k - u_{k-1}||^2`
- 障碍安全项：`w_obstacle * max(0, obstacle_clearance - d_k)^2`
- 末端姿态项：`w_orientation_terminal * ||e_ori_terminal||^2`
- 预测域：`k=1...horizon`
- 参考推进：`s_ref(k) = s_now + ref_s_dot * dt * k`  
  位于 `src/xarm6_nmpc_rl/dual_rollout_evaluator.py:266-273`

## 3. 分参数“论文证据 -> 工程结论”

### 3.1 `w_obstacle`（避障罚项权重）
论文证据：
- [R7] Haffemayer et al., 2024（UR）：把机械臂碰撞避免写成带符号距离约束（`distance > 0`）并给出梯度，说明“距离量”是避障优化的核心变量。
- [R8] Nurbayeva & Rubagotti, 2025（Control Engineering Practice）：在人机协作中用 MPC+CBF 保证安全分离，强调安全约束在闭环中的主导地位。
- [R6] Wang et al., 2023（CJME）：在 RL+MPC 中动态调整代价权重，以适应不同风险场景。

工程结论：
- `w_obstacle` 决定“轨迹跟踪”与“安全分离”之间的优先级。  
- 在本项目软约束形式下，`w_obstacle` 过小会贴障，过大则会牺牲跟踪并增加求解时间。  
- 结论属于从 [R7][R8] 的硬/安全约束框架向当前软罚项实现的**工程映射推断**。

### 3.2 `obstacle_clearance`（安全间隙阈值）
论文证据：
- [R7] 给出基于 signed distance 的碰撞判定与可微约束，间隙阈值本质上是安全域边界。
- [R8] 使用 SSM（Speed and Separation Monitoring）安全分离思想，安全距离是必须显式建模的量。

工程结论：
- `obstacle_clearance` 是“从纯几何不碰撞”提升到“工程安全裕度”的关键参数。  
- 应覆盖建模误差、执行延迟、动态障碍预测误差；不建议仅设为 0。  
- 该结论基于 [R7][R8] 的安全边界思想对本项目软阈值实现的**工程映射推断**。

### 3.3 `w_track`（跟踪误差权重）
论文证据：
- [R1][R2][R3][R4] 路径跟随 MPC 系列工作都以路径/输出误差最小化为核心目标，并在工业机器人上做了实现与验证。
- [R6] RL+MPC 框架中，权重系数可在线调整以平衡目标（效率、安全、舒适性）。

工程结论：
- `w_track` 提高会更强贴合 RRT 参考轨迹，但会与 `w_obstacle`、`w_dctrl` 产生竞争。  
- 双臂避障场景推荐先固定安全参数，再调 `w_track`，避免“先调跟踪后补安全”导致反复返工。

### 3.4 `w_dctrl`（相邻控制量平滑权重）
论文证据：
- [R9]（IECON 2025）指出 RL 调整 MPC 参数后可降低 jerk、改善舒适性，说明“控制变化平滑”是关键性能维度。
- [R6]（CJME 2023）也将控制品质（平稳性）作为 RL+MPC 目标之一，通过权重自适应改善不同场景表现。

工程结论：
- `w_dctrl` 是抑制抖动和高频速度反转的直接参数。  
- 在本项目速度控制 NMPC 中，该项过小常导致“可达但抖动”；过大则导致“平滑但跟踪迟钝”。  
- 该参数是最适合 RL 做在线自适应的权重之一。

### 3.5 `ref_s_dot`（参考轨迹推进速度）
论文证据：
- [R1]（CDC 2009）明确讨论“有/无参考速度分配”的路径跟随 MPC 形式。
- [R2]（CCA 2013）在工业机器人实验中对“带参考速度分配”的路径跟随进行了验证。
- [R4]（TAC 2016）在理论层面对带速度分配路径跟随 MPC 给出收敛相关结果。

工程结论：
- `ref_s_dot` 决定 NMPC 每次优化时“看向路径前方多快”，本质上是进度系统的目标速度。  
- 过大：易激进、避障与求解压力升高；过小：保守、效率低。  
- 在动态避障场景中，`ref_s_dot` 与 `horizon` 必须联调（单独调一个通常不稳）。

### 3.6 `horizon`（预测步长）
论文证据：
- [R5]（IFAC 2021）专门研究 RL 学习 MPC 预测域长度，指出 horizon 是影响性能与算力开销的核心参数。
- [R6]（CJME 2023）与 [R9]（IECON 2025）都强调：MPC 权重与预测域手工调参困难，RL 可提升场景适应性。
- [R3]（TCST 2017）工业机器人实时实现经验也体现了实时性与预测质量之间的折中。

工程结论：
- `horizon` 是“性能-实时性”第一杠杆。  
- 当前你观察到 PPO 前期看似“卡住”，本质上常来自单步 rollout 代价高与 rollout buffer 累积机制，而 `horizon` 是直接影响单步成本的参数之一。  
- 训练阶段建议先收缩 horizon 区间做粗搜索，再放宽做精调。

### 3.7 `w_orientation_terminal`（末端姿态约束/罚项权重）
论文证据：
- [R13]（IFAC 2020）在机械臂 NMPC 稳定控制中显式建模末端姿态（rotation matrix parameterization），并与状态/控制约束共同优化。
- [R6]（CJME 2023）说明 RL+MPC 通过在线调权重可适应不同任务目标，适合处理多目标权衡（如跟踪、安全、控制品质）。

工程结论：
- `w_orientation_terminal` 提供“位置到达”之外的姿态收敛驱动力。  
- 它与 `w_track`、`w_obstacle` 有明显耦合：权重过大时，可能出现为对齐姿态而绕路或减速。  
- 对你当前“robot2 实时避让 robot1”的任务，建议把该参数纳入 RL 调参（已纳入），并在奖励中继续保留姿态误差项，形成“优化内外一致”的学习信号。

## 4. 当前实现中“仍未纳入 RL 向量但可调”的参数（补充）
当前默认 RL action 已扩展为 7D；以下参数仍是固定配置：
- 求解器参数：`mpc_max_iter`, `mpc_ftol`  
  位置：`src/xarm6_nmpc_rl/dual_rollout_evaluator.py:45-46,227-238`

参考依据：
- [R10][R11] L-BFGS-B 原始论文与算法论文（迭代优化、收敛与计算开销折中）。
- [R12] SciPy 官方文档给出 `maxiter`、`ftol` 终止语义（工程实现层面）。

工程结论：
- 若后续你要扩展 RL 动作维度，`horizon` 与 `max_iter`、`ftol` 的耦合很强，建议成组调参（否则会出现“目标更好但求解失败率上升”）。

## 5. 建议的严谨调参顺序（面向当前双臂动态避障）
1. 先安全后效率：`obstacle_clearance` -> `w_obstacle`
2. 再跟踪品质：`w_track` -> `w_dctrl`
3. 再末端姿态：`w_orientation_terminal`
4. 最后时域参数：`horizon` 与 `ref_s_dot` 联调
5. 若仍算不动，再扩展调 `max_iter`/`ftol`

该顺序与 [R5][R6][R9] 中“先保证稳定安全，再提升性能”的工程思路一致。

## 6. 参考文献（含链接）
- [R1] Faulwasser, T., Kern, B., et al. *Model Predictive Path-Following Control for Constrained Nonlinear Systems*. CDC 2009. DOI: 10.1109/CDC.2009.5399744  
  Link: https://doi.org/10.1109/CDC.2009.5399744
- [R2] Faulwasser, T., Kern, B., et al. *Predictive path-following control for constrained industrial robots*. CCA 2013. DOI: 10.1109/CCA.2013.6662755  
  Link: https://doi.org/10.1109/CCA.2013.6662755
- [R3] Faulwasser, T., Köhler, J., et al. *Implementation of nonlinear model predictive path-following control for an industrial robot*. IEEE TCST, 2017 (online 2016). DOI: 10.1109/TCST.2016.2601624  
  Link: https://doi.org/10.1109/TCST.2016.2601624
- [R4] Faulwasser, T., Findeisen, R. *Nonlinear model predictive path-following control*. IEEE TAC 2016. DOI: 10.1109/TAC.2015.2466911  
  Link: https://doi.org/10.1109/TAC.2015.2466911
- [R5] Bøhn, E., Gros, S., et al. *Reinforcement Learning of the Prediction Horizon in Model Predictive Control*. IFAC-PapersOnLine 2021. DOI: 10.1016/j.ifacol.2021.08.563  
  Link: https://doi.org/10.1016/j.ifacol.2021.08.563
- [R6] Wang, Y., Wang, S., et al. *A Combined Reinforcement Learning and Model Predictive Control Approach for Autonomous Driving*. Chinese Journal of Mechanical Engineering, 2023. DOI: 10.1186/s10033-023-00904-7  
  Link: https://doi.org/10.1186/s10033-023-00904-7
- [R7] Haffemayer, C., et al. *Model predictive control under hard collision avoidance constraints for a robotic arm*. UR 2024. DOI: 10.1109/UR61395.2024.10597485  
  Link: https://doi.org/10.1109/UR61395.2024.10597485
- [R8] Nurbayeva, D., Rubagotti, M. *Safe and efficient human-robot collaboration through model predictive control with control barrier functions*. Control Engineering Practice, 2025. DOI: 10.1016/j.conengprac.2024.106155  
  Link: https://doi.org/10.1016/j.conengprac.2024.106155
- [R9] Hamadeh, R., Benczúr, A., Zarrouki, B., Bombois, X. *Deep Reinforcement Learning for Tuning of Adaptive Model Predictive Control for Autonomous Driving*. IECON 2025. DOI: 10.1109/IECON58223.2025.11221544  
  Link: https://doi.org/10.1109/IECON58223.2025.11221544
- [R10] Byrd, R. H., Lu, P., Nocedal, J. *A Limited Memory Algorithm for Bound Constrained Optimization*. SIAM J. Sci. Comput., 1995. DOI: 10.1137/0916069  
  Link: https://doi.org/10.1137/0916069
- [R11] Zhu, C., Byrd, R. H., Lu, P., Nocedal, J. *Algorithm 778: L-BFGS-B*. ACM TOMS, 1997. DOI: 10.1145/279232.279236  
  Link: https://doi.org/10.1145/279232.279236
- [R12] SciPy Official Docs, `minimize(method='L-BFGS-B')` options (`ftol`, `maxiter`)  
  Link: https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html
- [R13] Osman, M., Mehrez, M. W., Yang, S., Jeon, S., Melek, W. *End-Effector Stabilization of a 10-DOF Mobile Manipulator using Nonlinear Model Predictive Control*. IFAC-PapersOnLine, 2020. DOI: 10.1016/j.ifacol.2020.12.2658  
  Link: https://doi.org/10.1016/j.ifacol.2020.12.2658
