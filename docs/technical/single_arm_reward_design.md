# 单机械臂 NMPC+RL 奖励函数设计（近目标姿态加严）

## 1. 目标
单臂调参任务目标是：
1. 轨迹跟踪（关节终点误差小）
2. 求解可实时（平均求解耗时小）
3. 越接近目标，末端姿态要求越严格

对应实现文件：
- `src/xarm6_nmpc_rl/reward_design.py`
- `src/xarm6_nmpc_rl/single_rl_env.py`

## 1.1 新奖励函数（单臂）实现位置
- 核心奖励函数：`src/xarm6_nmpc_rl/reward_design.py:40`
- 环境调用入口：`src/xarm6_nmpc_rl/single_rl_env.py:51`
- 随机搜索评分复用同一公式：`scripts/random_search_single_tuner.py:27`

## 1.2 核心定义（与你给出的版本一致）
- 近目标因子：`near = clip(1 - q_err / near_goal_q_band, 0, 1)^near_goal_power`
- 姿态惩罚权重随 `near` 增大：`w_ori_eff = w_ori_far + (w_ori_near - w_ori_far) * near`
- 总奖励结构：  
  `r = -(w_q*q_err + w_ori_eff*ori_err^2 + w_t*solve_t) + w_p*progress + w_ori_bonus*near*margin + success_bonus`
- 其中：`margin = clip((ori_thr - ori_err)/ori_thr, 0, 1)`，仅在姿态足够好时提供近目标正向奖励。

## 2. 奖励函数公式
记：
- `q_err = final_q_goal_err`
- `ori_err = final_orientation_error_rad`
- `t_solve = mean_solve_s`
- `p = final_progress`
- `b = near_goal_q_band`
- `\alpha = near_goal_power`

近目标因子：
$$
\mathrm{near} = \mathrm{clip}\!\left(1-\frac{q_{\mathrm{err}}}{b},\,0,\,1\right)^{\alpha}
$$

姿态惩罚有效权重：
$$
w_{\mathrm{ori,eff}} = w_{\mathrm{ori,far}} + \left(w_{\mathrm{ori,near}}-w_{\mathrm{ori,far}}\right)\cdot \mathrm{near}
$$

姿态正向 margin：
$$
\mathrm{margin}_{\mathrm{ori}} =
\mathrm{clip}\!\left(\frac{\theta_{\mathrm{thr}}-\theta_{\mathrm{err}}}{\theta_{\mathrm{thr}}},\,0,\,1\right)
$$

总奖励：
$$
r = -\Big(w_q q_{\mathrm{err}} + w_{\mathrm{ori,eff}}\theta_{\mathrm{err}}^2 + w_t t_{\mathrm{solve}}\Big)
+ w_p p
+ w_{\mathrm{ori,bonus}}\cdot \mathrm{near}\cdot \mathrm{margin}_{\mathrm{ori}}
+ \mathbb{I}\!\left[q_{\mathrm{err}}\le q_{\mathrm{succ}} \land \theta_{\mathrm{err}}\le \theta_{\mathrm{succ}}\right]\cdot w_{\mathrm{succ}}
$$

## 3. `near` 与参考轨迹的关系（关键说明）
`near` 不是 RRT 直接输出的字段，而是由“相对参考轨迹终点的误差”计算得到。

参考轨迹终点关节向量：
$$
q_{\mathrm{goal}} = q_{\mathrm{ref}}(s=1)
$$

终点跟踪误差：
$$
q_{\mathrm{err}} = \left\|q_{\mathrm{final}} - q_{\mathrm{goal}}\right\|_2
$$

然后用上式把 `q_err` 映射为 `near`。因此：
- 参考轨迹提供的是 `q_ref(\cdot)` 与 `q_goal`
- `near` 是奖励函数内部对“离目标有多近”的二次映射指标

## 4. 每一项设计理由（详细）

### 4.1 `- w_q * q_err`（终点关节误差惩罚）
- 理由：单臂任务的主目标仍是轨迹跟踪到终点，不然姿态再好也可能位置不达标。
- 工程作用：给 RL 一个稳定的主导目标，减少“只优化姿态而忽略到达”的退化策略。

### 4.2 `- w_ori_eff * ori_err^2`（近目标姿态加严惩罚）
- 理由：你要求“越接近目标姿态越严格”。
- 做法：用 `near` 放大姿态权重，而不是全程高权重。
- 采用平方项 `ori_err^2` 的理由：和 `xarm6_mpc` 里的 NMPC 代价风格一致（误差平方惩罚），对大误差更敏感，能更快压姿态偏差。

### 4.3 `- w_t * t_solve`（求解时间惩罚）
- 理由：RL 不应只追求误差，还要考虑实时可部署性。
- 参考：`xarm6_mpc` 里长期关注 `mean_solve_time` 与 `success_rate` 作为可行性指标，奖励中加入求解耗时可抑制“精度换算力”的极端策略。

### 4.4 `+ w_p * p`（进度奖励）
- 理由：纯终点奖励容易稀疏，训练初期会“学不动”。
- 工程作用：提供稠密梯度，让策略先学会推进，再细化末端姿态。

### 4.5 `+ w_ori_bonus * near * margin`（近目标姿态正向奖励）
- 理由：仅惩罚有时会导致策略保守，加入“近目标且姿态好”的正反馈更利于收敛。
- `margin = clip((ori_thr - ori_err)/ori_thr, 0, 1)`：只在姿态误差低于阈值时给奖励，避免“差姿态也拿奖励”。
- 乘 `near`：确保该奖励主要在接近目标阶段发力，符合你的需求。

### 4.6 成功奖励 `+ w_success`
- 理由：终局事件奖励用于拉开“真正成功轨迹”和“接近但不达标轨迹”的价值差。
- 工程作用：提高策略对最终可用解的偏好，降低停留在次优解附近的概率。

## 5. 与 xarm6_mpc 设计风格的对应
本奖励函数在风格上复用了 `xarm6_mpc` 的三点：
1. **分项加权结构**：和 NMPC 代价一样，把目标拆成可解释的项而不是黑盒分数。  
2. **阈值/hinge 逻辑**：类似避障里 `max(0, clearance - d)` 的思想，这里用 `clip((ori_thr - ori_err)/ori_thr, 0, 1)` 表示“达到阈值才激励”。  
3. **可行性导向指标**：把 `mean_solve_time` 纳入优化目标，贴近部署要求。  

## 6. 当前默认权重（可调）
见 `SingleRewardWeights`：
- `q_goal_err = 30.0`
- `solve_time_penalty = 12.0`
- `progress_bonus = 30.0`
- `orientation_penalty_far = 6.0`
- `orientation_penalty_near = 40.0`
- `orientation_bonus_near = 25.0`
- `orientation_bonus_threshold_rad = 0.10`
- `near_goal_q_band = 0.20`
- `near_goal_power = 2.0`
- `success_bonus = 80.0`

## 7. 一致性约束
为防止训练/评估口径不一致：
- `single_rl_env.py` 与 `random_search_single_tuner.py` 都调用同一个函数：
  - `compute_single_arm_reward(...)`
- 相关回归测试：
  - `tests/test_reward_design.py`

## 8. 为什么先做 NMPC 参数随机采样（不是 RRT 随机搜索）
本项目 `random_search_single_tuner.py` 的随机搜索对象是 **NMPC 参数**，不是 RRT 树扩展。

具体做法：
- 在参数空间随机采样动作向量 `a \sim U([-1,1]^d)`
- 映射得到 NMPC 参数 `\theta`
- 跑一次闭环 rollout，计算奖励 `r(\theta)`，记录最优参数

选择这种方式的理由：
1. 闭环评价函数是黑盒、非凸、带阈值跳变（成功奖励/截断/clip），随机采样鲁棒且实现成本低。  
2. 参数含连续与离散（如 `horizon`），随机采样天然支持混合参数。  
3. 可作为 PPO 前的基线与健康检查：先验证奖励链路和日志链路，再进入策略学习。  
