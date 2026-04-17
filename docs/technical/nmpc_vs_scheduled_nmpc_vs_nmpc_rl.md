# 什么时候使用纯 NMPC、NMPC+规则调度、NMPC+RL：机械臂控制的选型边界与论文依据

## 1. 文档目的与范围
本文回答的不是“RL 好不好”，而是一个更具体的问题：

在机械臂控制任务中，什么时候应该使用：

1. **纯 NMPC**  
2. **NMPC + 可解释规则调度**  
3. **NMPC + RL 调参 / 在线自适应**

本文重点面向如下任务特征：
- 参考轨迹可能由 RRT 在线或离线生成
- 目标可能同时包含位置、姿态、避障、平滑和实时性要求
- 控制器可能需要在单臂、双臂、动态障碍等不同复杂度场景中工作

结论先行：

**RL 不是默认必需项。**  
当控制逻辑已经能够用清晰的 NMPC 目标与确定性调度表达时，优先选择 **纯 NMPC** 或 **NMPC + 规则调度**。  
只有在任务分布复杂、目标耦合强、且需要在线自适应时，NMPC+RL 才通常值得引入。

## 2. 三类方法的统一表述
### 2.1 纯 NMPC
纯 NMPC 指控制器结构与参数固定，在线只求解控制输入：

$$
u_t^* = \arg\min_{u_{t:t+N-1}} J(x_t, u_{t:t+N-1}; \theta)
$$

其中：
- $x_t$ 是当前状态
- $u_{t:t+N-1}$ 是预测域内控制序列
- $\theta$ 是固定参数集合，例如权重、预测域长度、参考推进速度等

这里的核心特征是：**控制器结构固定，参数固定，在线只做优化求解。**

### 2.2 NMPC + 规则调度
这类方法仍然是 model-based 控制，但控制参数不再完全固定，而是通过一个确定性的、可解释的调度函数随任务状态变化：

$$
\theta_t = g(z_t)
$$

其中：
- $z_t$ 是调度变量，例如末端到目标点距离、障碍距离、路径进度、速度大小
- $g(\cdot)$ 是人工设计的规则、增益表或解析函数

然后在时刻 $t$ 求解：

$$
u_t^* = \arg\min_{u_{t:t+N-1}} J(x_t, u_{t:t+N-1}; \theta_t)
$$

这里的核心特征是：**在线参数变化是确定性的、可解释的、可验证的。**

### 2.3 NMPC + RL
这类方法让 RL 参与调节 NMPC 参数，甚至在每个控制周期输出一组新的参数：

$$
\theta_t = \pi_\phi(o_t)
$$

其中：
- $o_t$ 是 RL 观测
- $\pi_\phi$ 是策略网络
- $\theta_t$ 是 RL 输出的 NMPC 参数

然后 NMPC 再使用 $\theta_t$ 求解控制输入：

$$
u_t^* = \arg\min_{u_{t:t+N-1}} J(x_t, u_{t:t+N-1}; \theta_t)
$$

这里的核心特征是：**参数变化不是手工规则，而是由数据驱动策略学习得到。**

## 3. 三类路线的本质区别
### 3.1 参数来自哪里
- 纯 NMPC：参数由人工一次性设定
- NMPC + 规则调度：参数由人工设计的确定性函数生成
- NMPC + RL：参数由学习策略生成

### 3.2 参数如何随时间变化
- 纯 NMPC：不变
- 规则调度：按已知逻辑变化
- RL：按策略输出变化，可能依赖复杂上下文

### 3.3 可解释性与可验证性
- 纯 NMPC：最高
- 规则调度：高
- RL：通常最低

### 3.4 适应复杂任务分布的能力
- 纯 NMPC：最弱
- 规则调度：中等
- RL：理论上最强，但依赖训练质量与观测设计

## 4. 文献依据与方法边界
### 4.1 纯 NMPC 的适用边界
路径跟随和约束控制类文献已经较充分地说明：当目标结构清晰、模型可用、约束可显式表达时，纯 NMPC 可以稳定地处理参考轨迹跟踪和约束满足问题。

代表性论文包括：
- Faulwasser et al., 2009：提出约束非线性系统的 model predictive path-following control。[R1]
- Faulwasser et al., 2013：在工业机器人上验证 predictive path-following control。[R2]
- Faulwasser et al., 2016：给出 nonlinear model predictive path-following control 的理论结果。[R3]
- Faulwasser et al., 2017：给出工业机器人上的实时实现经验。[R4]

从这些工作可以得到一个明确结论：

**只要任务目标和约束可以被清晰建模，纯 NMPC 并不是“落后方案”，而是最标准、最严谨、最容易验证的方案。**

### 4.2 规则调度的适用边界
规则调度并不是“低配 RL”，它本质上是把“参数随状态变化”的逻辑显式写出来。  
相关思想在 gain-scheduled MPC、adaptive weighting、parameter-varying MPC 中长期存在。

可参考的工作包括：
- Gao and Budman, 2006：从鲁棒性与稳定性角度讨论 gain-scheduled MPC 设计。[R5]
- Hu et al., 2021：给出 gain-scheduled MPC 的工程实现案例。[R6]
- Ilka and Veselý, 2015：对带输入约束的 nonlinear system 给出 gain-scheduled MPC 设计方法。[R7]
- Chen et al., 2024：在 predictive control 中引入 adaptive tracking weight，说明权重按状态/目标变化是合理的工程设计。[R8]

这些文献并不都直接面向机械臂，但它们共同支持一个结论：

**如果参数变化规律本身可以被明确写成解析函数或规则表，那么优先使用规则调度通常比引入 RL 更合理。**

这里需要明确说明：  
把上述文献映射到机械臂“越接近目标姿态越重要”的问题，属于**工程映射推断**。  
但这种映射是合理的，因为两者的核心结构一致，都是“根据状态或运行区间，调整 MPC 的内部权重/参数”。

### 4.3 NMPC + RL 的适用边界
RL+MPC 混合的主要动机不是替代模型，而是处理：

1. 手工调参成本高
2. 多目标耦合强
3. 任务分布复杂
4. 需要在线自适应

代表性工作包括：
- Aswani et al., 2013：Learning-Based MPC，在模型不确定条件下引入学习机制。[R9]
- Bøhn et al., 2021：用 RL 学习 MPC prediction horizon。[R10]
- Wang et al., 2023：通过 RL 调整 MPC 参数以平衡多目标表现。[R11]
- Hamadeh et al., 2025：用 DRL 调自适应 MPC，提升不同场景下的综合性能。[R12]

这些工作共同支持一个更准确的结论：

**RL 的优势不是“让控制器更智能”这种空泛说法，而是让 MPC 参数在复杂任务分布下具备数据驱动的上下文自适应能力。**

### 4.4 RL 里也存在两个层次
即使决定使用 RL，也还要区分两个层次：

1. **按 episode 调参**  
   RL 在每个任务开始时输出一组参数：
   $$
   \theta = \pi_\phi(c)
   $$
   其中 $c$ 是任务上下文，例如起点、终点、障碍配置、RRT 轨迹摘要。  
   这更接近 contextual bandit 或黑盒调参。

2. **按控制周期在线调参**  
   RL 在每个时刻输出参数：
   $$
   \theta_t = \pi_\phi(o_t)
   $$
   这才是更强的在线自适应方式，但同时也带来更高的训练和稳定性风险。

因此，是否“用了 RL”还不够，需要进一步问：  
**RL 是在做离线场景级参数选择，还是在做在线时序自适应。**

## 5. 统一比较：三条路线各自解决什么问题
### 5.1 纯 NMPC 解决什么问题
纯 NMPC 最适合解决：

1. 目标函数与约束已经明确
2. 运行场景相对稳定
3. 需要高可解释性和高可验证性
4. 不希望引入训练成本

典型优势：
- 控制律结构清晰
- 参数少，验证链路短
- 更容易做稳定性、可行性和安全性分析

典型短板：
- 对任务分布变化的适应性有限
- 多目标权重往往需要手工反复调试

### 5.2 规则调度解决什么问题
规则调度适合解决：

1. “参数要随状态变化”这一点已经确定
2. 变化规律能被清楚写出来
3. 需要保留较高可解释性
4. 不希望把参数变化完全交给黑盒学习

典型优势：
- 比固定参数更灵活
- 比 RL 更稳定、更容易调试
- 每个调度参数都有明确物理意义

典型短板：
- 当任务分布非常复杂时，手工规则可能不够
- 规则之间可能互相耦合，人工设计成本会升高

### 5.3 NMPC + RL 解决什么问题
NMPC + RL 更适合解决：

1. 场景变化明显，且变化规律难以手工写成规则
2. 多目标耦合复杂，难以靠少量规则权重覆盖
3. 需要根据当前任务上下文实时调参数
4. 愿意承担训练成本、数据成本和验证成本

典型优势：
- 有机会在复杂任务分布下得到更好的平均表现
- 可以学习到人工难以总结的参数切换策略
- 对动态障碍、任务随机化、参考轨迹变化更有潜力

典型短板：
- 奖励设计困难
- 观测设计困难
- 易出现黑盒行为
- 稳定性与安全验证成本明显更高

## 6. 什么时候没必要用 RL
这是工程上最重要的判断之一。

以下情况通常 **没有必要优先引入 RL**：

### 6.1 控制逻辑已经能写成明确规则
例如：
- 越接近目标点，姿态权重越高
- 越接近障碍物，避障权重越高
- 求解时间过长时，缩短 horizon

这类逻辑本身已经是可解释的。  
如果你已经能写出：

$$
\lambda_{\mathrm{ori}}(d) =
\lambda_{\mathrm{far}} +
\left(\lambda_{\mathrm{near}}-\lambda_{\mathrm{far}}\right)
\left(\max\left(0,1-\frac{d}{d_{\mathrm{sw}}}\right)\right)^p
$$

那么第一选择应该是 **规则调度**，不是 RL。

### 6.2 任务分布不够复杂
如果场景变化有限，RL 很容易退化为“用昂贵的方法做本来就能手调好的事”。

### 6.3 可解释性和验证优先级高
在机械臂控制、尤其是带安全要求的控制场景中，可解释性和可验证性往往比平均 reward 更重要。

### 6.4 缺乏足够训练与评估资源
RL 能否真的带来收益，取决于：
- 是否有足够任务分布样本
- 是否有合理 observation
- 是否有严格评估指标  

如果这些基础条件不具备，上 RL 往往只会增加不确定性。

## 7. 什么时候值得用 RL
### 7.1 任务分布复杂，且无法用少量规则覆盖
例如：
- 每个 episode 的 start / goal / obstacle 都随机
- RRT 每次给出的参考轨迹都不同
- 动态障碍行为模式变化大
- 双臂之间的时序关系复杂

此时，一套固定规则可能难以在所有场景下都工作得好。

### 7.2 需要在线自适应，而不是离线固定一套 schedule
如果控制器需要在执行过程中根据实时状态变化不断调整参数，那么 RL 才开始体现出比规则调度更明显的优势。

### 7.3 多个参数之间耦合严重
例如需要同时调：
- `w_track`
- `w_obstacle`
- `w_dctrl`
- `ref_s_dot`
- `horizon`
- `w_orientation_terminal`

当这些参数的最佳组合随场景不断变化时，RL 才真正有可能比人工规则更有效。

## 8. 一个更严格的工程决策顺序
在工程上，不建议一开始就跳到 RL。更稳的顺序是：

### 第一步：纯 NMPC
先回答：
- 目标函数是否已经清楚
- 约束是否已经清楚
- 固定参数下是否已经能稳定工作

如果这一步都做不好，上 RL 只会掩盖问题。

### 第二步：NMPC + 规则调度
如果发现“固定参数不够，但变化规律清楚”，则加入规则调度。

例如：
- 终端姿态权重按目标距离抬升
- 避障权重按最小距离抬升
- 预测域长度或参考推进速度按求解压力调节

### 第三步：NMPC + RL
只有当：
- 固定参数不够
- 规则调度也不够
- 且场景确实足够复杂  

才值得引入 RL。

这条路径的本质是：

$$
\text{先用结构化方法解决能解释的问题，再用学习方法处理剩余复杂性。}
$$

## 9. 典型机械臂任务的选型建议
### 9.1 单臂到点 + 终端姿态要求
推荐：**NMPC + 规则调度**

原因：
- 目标逻辑明确
- “越接近目标姿态越重要”可以直接写成距离相关 schedule
- 不需要 RL 才能表达该逻辑

### 9.2 单臂轨迹跟踪，参考轨迹由 RRT 生成
推荐：先 **纯 NMPC**，必要时升级到 **规则调度**

原因：
- RRT 只负责给参考轨迹
- 只要跟踪目标和约束明确，纯 NMPC 已经是合适方案
- 如果不同轨迹段对姿态、平滑、速度推进的要求不同，再考虑规则调度

### 9.3 单臂动态避障
推荐：先 **规则调度**，再考虑 **NMPC+RL**

原因：
- 许多重要逻辑本身已有明确表达，例如按障碍距离抬升避障项
- 只有在动态障碍模式复杂、人工规则明显不够时，RL 才更值得

### 9.4 双臂实时互避
推荐：更有可能需要 **NMPC+RL**

原因：
- 双臂耦合强
- 相对运动复杂
- 多目标权衡动态变化快
- 固定规则可能难以兼顾效率、安全和姿态要求

但即便在这里，也不建议让 RL 直接接管整个控制器。  
更合理的是让 RL 调：
- 高层权重
- 调度器参数
- 预测域或参考推进速度

而不是直接替代 NMPC 本体。

## 10. 总结
纯 NMPC、NMPC + 规则调度、NMPC + RL 不是谁“更高级”的关系，而是分别适用于不同复杂度层次的问题。

更准确的结论是：

1. **纯 NMPC**：适合目标与约束已清晰建模的任务，是默认起点。  
2. **NMPC + 规则调度**：适合“参数应随状态变化，但变化规律可解释”的任务，是最重要的中间层。  
3. **NMPC + RL**：适合复杂任务分布和在线自适应需求明显、且规则方法已不足的场景。  

因此：

**RL 的真正优势是上下文自适应与跨场景泛化，不是替代一切可解释控制逻辑。**  
当一个需求已经能被明确、可解释地写成 NMPC 内部的调度函数时，优先使用规则调度通常更严谨、更稳定、也更容易落地。

## 11. 参考文献
- [R1] Faulwasser, T., Kern, B., et al. *Model Predictive Path-Following Control for Constrained Nonlinear Systems*. CDC 2009. DOI: 10.1109/CDC.2009.5399744  
  Link: https://doi.org/10.1109/CDC.2009.5399744
- [R2] Faulwasser, T., Kern, B., et al. *Predictive path-following control for constrained industrial robots*. CCA 2013. DOI: 10.1109/CCA.2013.6662755  
  Link: https://doi.org/10.1109/CCA.2013.6662755
- [R3] Faulwasser, T., Findeisen, R. *Nonlinear model predictive path-following control*. IEEE TAC 2016. DOI: 10.1109/TAC.2015.2466911  
  Link: https://doi.org/10.1109/TAC.2015.2466911
- [R4] Faulwasser, T., Köhler, J., et al. *Implementation of nonlinear model predictive path-following control for an industrial robot*. IEEE TCST, 2017. DOI: 10.1109/TCST.2016.2601624  
  Link: https://doi.org/10.1109/TCST.2016.2601624
- [R5] Gao, J., Budman, H. *Design of Robust Gain-Scheduled MPC Controllers for Nonlinear Processes*. IFAC Proceedings Volumes, 2006. DOI: 10.3182/20060402-4-BR-2902.00323  
  Link: https://doi.org/10.3182/20060402-4-BR-2902.00323
- [R6] Hu, D., Li, G., Deng, F. *Gain-Scheduled Model Predictive Control for a Commercial Vehicle Air Brake System*. Processes, 2021. DOI: 10.3390/pr9050899  
  Link: https://doi.org/10.3390/pr9050899
- [R7] Ilka, A., Veselý, V. *Gain-Scheduled MPC Design for Nonlinear Systems with Input Constraints*. IFAC-PapersOnLine, 2015. DOI: 10.1016/j.ifacol.2015.09.307  
  Link: https://doi.org/10.1016/j.ifacol.2015.09.307
- [R8] Chen, Q., Sheng, H., Zhang, J., et al. *Novel high-safety aeroengine performance predictive control method based on adaptive tracking weight*. Chinese Journal of Aeronautics, 2024. DOI: 10.1016/j.cja.2024.03.013  
  Link: https://doi.org/10.1016/j.cja.2024.03.013
- [R9] Aswani, A., Gonzalez, H., Sastry, S. S., Tomlin, C. *Provably Safe and Robust Learning-Based Model Predictive Control*. Automatica, 2013. DOI: 10.1016/j.automatica.2013.02.003  
  Link: https://doi.org/10.1016/j.automatica.2013.02.003
- [R10] Bøhn, E., Gros, S., et al. *Reinforcement Learning of the Prediction Horizon in Model Predictive Control*. IFAC-PapersOnLine, 2021. DOI: 10.1016/j.ifacol.2021.08.563  
  Link: https://doi.org/10.1016/j.ifacol.2021.08.563
- [R11] Wang, Y., Wang, S., et al. *A Combined Reinforcement Learning and Model Predictive Control Approach for Autonomous Driving*. Chinese Journal of Mechanical Engineering, 2023. DOI: 10.1186/s10033-023-00904-7  
  Link: https://doi.org/10.1186/s10033-023-00904-7
- [R12] Hamadeh, R., Benczúr, A., Zarrouki, B., Bombois, X. *Deep Reinforcement Learning for Tuning of Adaptive Model Predictive Control for Autonomous Driving*. IECON 2025. DOI: 10.1109/IECON58223.2025.11221544  
  Link: https://doi.org/10.1109/IECON58223.2025.11221544
