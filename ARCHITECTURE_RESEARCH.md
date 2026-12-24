# `afterpose` 架构与核心算法深度调研设计文档（v0.1 全量定案稿）

> **项目定位**：纯 Rust、引擎无关、零资产格式绑定的角色骨骼“最后一公里”姿态后处理管线（Pose Post-Processing Pipeline），位于上游动画采样/混合与下游 GPU 蒙皮矩阵生成之间。
> **许可协议**：`MIT OR Apache-2.0`（全新 Clean-Room Rust 设计；调研阶段严禁复制任何 MPL-2.0 `ozz-animation-rs` 代码或 `Motion-Matching/resources` 非商用数据）。
> **核心工程红线**：
> - 核心 crate `#![no_std]` + `alloc` + **`#![forbid(unsafe_code)]`**，仅依赖单一 `glam`（`f32`，仅开启 `nostd-libm`，**严禁强开 `glam/scalar-math`、`glam/libm` 或 `glam/core-simd`**）+ 可选 `libm` / `serde` / `bytemuck` / `mint`；
> - 支持 Stable Rust（Edition 2024）、`wasm32-unknown-unknown` 与跨 OS/跨 ISA 确定性；
> - 分层确定性：零随机哈希容器（全程 DFS 前序扁平 `u16` 索引）、只读 `Config` 与可回滚 `State` 显式三层分离、`deterministic` 特性路由非融合确定性数学与 `libm`；
> - 物理查询通过极简 `SpatialQuery` Trait（含载具 ID `carrier_id` 支持）解耦；
> - **v0.1 范围**：一次性完成库的基本全部核心能力（全套后处理核 + 多关节链 FABRIK/CCD + 轻量全身耦合 + 统一 Spring Bone/XPBD/SyncBone + `afterpose-motion-matching` + 物理查询薄桥接 + `wgpu` Native/WASM 交互沙盒）。
> **开源约定说明**：本文件为面向设计评审的中文架构文档；进入编码阶段后，所有公开代码、注释、Rustdoc、`README.md`、Commit 与 PR 均遵循英文开源规范。

---

## 目录

1. [一、各参考库核心算法、上游真坑与 Deep Research 分诊](#一各参考库核心算法上游真坑与-deep-research-分诊)
2. [二、核心数据结构与 API 契约设计](#二核心数据结构与-api-契约设计)
3. [三、单帧标准后处理管线时序与实战场景推演](#三单帧标准后处理管线时序与实战场景推演)
4. [四、Workspace 目录、Cargo Feature 与确定性防污染规划](#四workspace-目录cargo-feature-与确定性防污染规划)
5. [五、Anti-Goodhart 机械门禁与 v0.1 全量并行实施拆解清单](#五anti-goodhart-机械门禁与-v01-全量并行实施拆解清单)

---

## 一、各参考库核心算法、上游真坑与 Deep Research 分诊

### 1.1 参考源码库全局对照拆解表

| 参考库（协议） | 核心调研源码 | 提炼的关键算法 / 架构模式 | 实测验证的上游缺陷与 Rust 移植坑 | `afterpose` 洁净室改造策略 |
|---|---|---|---|---|
| **`ozz-animation`** (C++, MIT) | `ik_two_bone_job.cc`、`ik_aim_job.cc`、`sample_foot_ik.cc`、`local_to_model_job.cc`、`skeleton.h` | 1. 伸直临界点 `soften` 渐近压缩防弹跳<br>2. Aim `offset` 射线-球面相交 + 子到父链免中间 FK<br>3. 局部增量右乘 `q_local * corr`<br>4. DFS 前序连续子树局部 FK | 1. `soften` 曲线 $1-81/(\alpha+3)^4$ 在 $\alpha=0$ 导数为 $4/3$ 而非 $1$（$C^1$ 速度拐点）<br>2. 零骨长与极向量共线**无显式守卫**，靠 x86 SSE `_mm_min_ps(NaN,1)=1` 吞 `NaN`；Rust `f32::clamp` 会传播 `NaN`，REF 后端出 $90^\circ$ 跳变<br>3. `ik_aim_job.cc:201` 权重插值误用未半球对齐的 `twisted.xyzw` 而非 `twisted_fu`<br>4. `sample_foot_ik` 缺接触锁/动画净空保留/骨盆阻尼/坡度上限/射线最大长度 | 1. 修正为严格 $C^1$ 曲线 $1-256/(\alpha+4)^4$ 或 $1-e^{-\alpha}$<br>2. 全部分母/长度显式 `len_sq <= EPS` 兜底，保证有限输入必出有限输出<br>3. 统一先规范化 $w \ge 0$ 再插值<br>4. 扁平 AoS `Transform` + `Affine3A` 取代 4-wide AoSoA，消除单关节 IK 双重 `Transpose4x4` 开销 |
| **`Motion-Matching`** (C++, Daniel Holden, MIT) | `spring.h`、`quat.h`、`controller.cpp`、`database.h` | 1. 无惧变步长 `dt` 的解析临界阻尼弹簧<br>2. $O(1)$ 状态 Inertialization（不堆叠混合树）<br>3. 迟滞式 `FootLock` + 独立 IK 输出缓冲隔离<br>4. 组等比 Z-score 特征 + 64/16 两级时间轴 AABB | 1. `quat_log` (`quat.h:119`) 用 `acosf(q.w)` 导致 $\theta \lesssim 0.04^\circ$ 归零，高刷（120–240Hz）角速度死区<br>2. `decay_spring_damper_exact(quat)` (`spring.h:151`) 漏 `quat_abs`，负半球反向解卷 $2\pi$<br>3. `inertialize_transition(quat)` (`spring.h:198`) 漏角速度坐标系旋转，大角度重触发丢失 $C^1$ 连续性<br>4. `fast_negexpf` 破坏半群律且 $x \approx -1.787$ 有极点；`dt<=0`/`halflife<=0`/`y*dt` 极大时 `0*Inf=NaN`<br>5. `quat_inv` 取反 `w`；`controller.cpp:361` 根偏移重触发双计 | 1. `quat_log` 改用 `atan2(len_xyz, q.w)`，全 24-bit 尾数无小角死区<br>2. 全部衰减与过渡强制 $w \ge 0$<br>3. 基于当前已惯性化输出 `(curr_out_q, curr_out_w)` 定义过渡，严格满足 $\omega_{\text{off}}^+ = \omega_{\text{out}}^- - R(q_{\text{off}}^+)\omega_{\text{dst}}$<br>4. 默认 `crate::math::exp`（`libm::expf`）+ 完整边界守卫 + 软死区 `<1e-6` 归零<br>5. 并行支持 **Dead Blending** + 可选 `&[JointVelocity]` + $O(1)$ 回滚跨帧快进 |
| **`VRM 1.0` + `three-vrm`** (Spec + TS, MIT) | `VRMC_springBone-1.0`、`extended_collider-1.0`、`limit-1.0`、`node_constraint-1.0`、`three-vrm-*` | 1. `center` 局部惯性参考空间<br>2. `InsideSphere` / `InsideCapsule` / 真半空间 `Plane` 碰撞<br>3. 规范奇异点 `Cone` / `Hinge` / `Spherical` 限制<br>4. 轻量 `Roll` / `Aim` / `Rotation` 节点约束与依赖拓扑排序 | 1. Verlet 刚度与重力乘一次方 `dt` 且阻尼未帧率归一化，瞬态动力学绑死 60Hz<br>2. 原始写回公式 `(parentWorld * initialLocalMatrix)^-1` 在局部负缩放下因反射反交换导致**骨骼反向翻转**<br>3. Spec Capsule 伪代码行序 Bug；`three-vrm` 球/胶囊碰撞无 `len==0` 保护出 `NaN`<br>4. `Roll` 约束 `fromTo(n1, rollAxis)` 在 $180^\circ$ 摆动处奇异 | 1. 固定子步（默认 60Hz）+ 真 `dt²` 辛 Verlet + 60Hz VRM 兼容换算（`accel = g * 60`）<br>2. 采用**镜像安全预缩放弧写回公式**，局部/父级负缩放误差归零<br>3. `Inside` 夹紧 `(r_col-r_hit).max(0)`，零长安全回退<br>4. `Roll` 约束直接采用四元数 Swing-Twist 投影，零 $180^\circ$ 奇异 |
| **`KawaiiPhysics`** (UE C++, MIT, 含 2026 现代重构) | `AnimNode_KawaiiPhysics*.cpp`、`KawaiiPhysicsAngleLimit.cpp`、`KawaiiPhysicsSyncBone.*`、`ProceduralWind.*` | 1. 固定子步 `ComputeSubstepPlan`（防死亡螺旋 + `ConsumeFraction` 移动分摊 + 偏移插值输出）<br>2. `WorldDamping*` + 单帧双覆盖瞬移阈值 + `SyncBone` 腿裙预推联动<br>3. 深度曲线、Tip/细分 DummyBone、TaperedCapsule/OBB(最小穿透轴)、四象限椭圆锥（Eberly `f64` 牛顿法）、XPBD 骨间约束<br>4. 无状态确定性 `ProceduralWind`（FNV-1a + `fmix32`） | 1. `Planar` 碰撞用薄片 `DistSq < R²` 而非真半空间，初始深陷平面后方漏推<br>2. `LimitAngle == 0` 魔法哨兵易被曲线乘 0 意外解锁<br>3. 历史版本曾出现度/弧度混用 Bug（`#169`） | 1. 平面碰撞统一真半空间符号距离 `dot(p-pt, n) - r < 0`<br>2. 显式 `JointLimit::None` 枚举 + 强类型弧度 API<br>3. 构建期将深度曲线预烘焙至节点静态表，热循环零求值 |
| **`Godot 4.6`** (C++, MIT) | `skeleton_3d.*`、`skeleton_modifier_3d.*`、`two_bone_ik_3d.*`、`iterate_ik_3d.*`、`fabr_ik_3d.*`、`ccd_ik_3d.*`、`look_at_modifier_3d.*`、`spring_bone_simulator_3d.*` | 1. DFS Nested Set `(offset, span)` 零递归子树脏标<br>2. 跨 DCC `BoneAxis`/`BoneDirection::FromParent` + `extend_end_bone`<br>3. 始终相对本帧原始姿态 `current_lrest` + `get_swing` 求解防扭转漂移<br>4. `LookAtModifier3D` 两步解耦偏航俯仰 + $C^1$ 二次贝塞尔阻尼 + `via-rest` 抗扭颈<br>5. `TwoBoneIK3D` 非连续祖先与解析极平面滚转；锥台杆段碰撞 | 1. **`fabr_ik_3d.cpp:55` Bug**：Backward 将反向向量 `HEAD - TAIL` 直接传给正向 `+forward_vector` 锥角限位<br>2. **`spring_bone_simulator_3d.cpp:1791` Bug**：`CENTER_FROM_BONE` 漏 `.affine_inverse()`<br>3. **`iterate_ik_3d.cpp:482` Bug**：每帧无条件清空 `simulated` 使防震荡早退成死代码<br>4. `CCDIK3D` 嵌套循环 $O(N^2)$；`Transform3D::interpolate_with` 矩阵分解开销大 | 1. FABRIK Backward 显式取反向量再进出限制空间<br>2. `CenterBone` 正确取 `try_invert_affine(model[center])` 并旋入世界外力<br>3. CCD 采用标准刚体子树旋转 $O(N)$ 每轮<br>4. 原生 TRS 局部融合，零矩阵分解 |
| **Rust 生态对照** (`ozz-animation-rs` MPL-2.0, `bevy_vrm1`, `bevy_fabrik`, `bevy_mod_inverse_kinematics`) | `Cargo.toml`、`math.rs`、`system_set.rs`、`runtime.rs`、`spring_bone/update.rs`、`chain.rs`、`solver.rs` | 1. `Affine3A` 与 `bevy_transform::GlobalTransform` 1:1 零拷贝对齐且保留剪切<br>2. `glam/nostd-libm` 在宿主启用 `std` 时自动无害退化 | 1. `ozz-animation-rs` 强开 `glam/core-simd`（nightly）+ `glam/libm`（污染全局）+ 危险 `mem::transmute` + `Rc<RefCell>`<br>2. `bevy_vrm1` 单帧触发 **4 次全场景 ECS 传播** + 每帧堆分配 `Vec` + 重复 `Mat4::inverse()`<br>3. `bevy_fabrik`：`decompose` $180^\circ$ 纯摆动 `0/0` `NaN`、`constrain` $> \pi$ 折返错钳、每链 `2+N` 堆分配<br>4. `bevy_mod_inverse_kinematics`：多处裸 `.normalize()` `NaN`、本地长度在世界空间相减、非单位缩放 `Quat::from_affine3a` panic | 1. `glam = { default-features = false, features = ["nostd-libm"] }` + 内部确定性数学路由 + `clippy.toml` 门禁 + `#![forbid(unsafe_code)]`<br>2. 扁平切片 API（100 骨工作集约 **11.6 KB** 常驻 L1d），单帧仅 1 次全量 FK + 局部子树刷新，零每帧堆分配 |

---

### 1.2 外部 Deep Research 报告实证分诊表（`Adopt / Adapt / Reject`）

按 `arch-design-gate` 原则，对外部 Deep Research 报告的 11 项核心主张逐一经本地 `glam-0.34.3` 与参考仓库源码实证核验后分诊如下：

| # | Deep Research 核心主张 | 本地源码 / 数学实证结论 | 分诊 | 决策理由 |
|---|---|---|---|---|
| 1 | **默认 Spring Inertialization + 并行可选 UE5 隐式逐自由度 Dead Blending + 可选解析速度输入 `&[JointVelocity]` + 无打断回滚 $O(1)$ 时间快进** | `Motion-Matching` 2020 未含 Dead Blending；UE5 实践证实 Spring 擅长高速折返发力保真（过冲 `+6.2°` vs Bollo 钳制顿挫），Dead Blending 擅长大异相切帧防膝盖弹跳 | **Adopt** | 统一 `Inertializer` 暴露 `TransitionMode::Spring`（默认）与 `TransitionMode::DeadBlend`（反向自由度收紧 `halflife_min` + `quat_slerp_via` 防 180° 翻转），可选 `&[JointVelocity]` 省 `28 B/骨` FD 历史并支持 $O(1)$ 跨帧快进。 |
| 2 | **顺序 IK 前端三项轻量全身耦合算子**：四肢残差骨盆 `Pre-Pull` + 斜坡 `spineBend`、锁骨前伸 + 胸腔偏航力矩、带 `dominant_effector` 超跨度回退的树状多末端 FABRIK 子基质心 | Aristidou FABRIK 约束论文 §4.1 确有超跨度等权质心双脱靶退化；三项算子均为 $O(1)$ 至低迭代纯向量计算 | **Adopt** | 零堆分配补齐斜坡蹲姿双手持枪、攀爬与超翼展双靶 90% 全身耦合痛点，避免 v0.1 引入重型全身雅可比/PBIK。 |
| 3 | **Foot-Planting 生产加固**：`carrier_id` 载具局部空间锁脚、仅从上游原动画+膝高发射双点/球扫掠、髋相对垂直速度意图 + `38 cm` 残差上限 + 解锁弹簧惯性化、骨盆只写 `Pelvis` 不写 `Root` | 精准补齐 `ozz` 示例全部缺失项；`RaycastHit` 附加 `carrier_id: Option<u64>` 零成本根治电梯/船体滑步 | **Adopt** | 彻底消除移动平台拖脚、180° 急停橡皮筋粘脚、楼梯前掌穿模与射线正反馈抽搐。 |
| 4 | **SpringBone 镜像负缩放安全写回 + 高速自转抗隧穿四件套**（子步 `Quat::slerp`、角速度上限、法线后止锥角先于碰撞、锥台胶囊杆碰撞）+ `KawaiiPhysics SyncBone` 腿裙联动 | 线性代数手算证实 $\hat{u}=\text{norm}(R_{\text{init}}(S_{\text{local}} c_{\text{local}})),\; \hat{v}=\text{norm}(M_{\text{parent,lin}}^{-1}(p_{\text{next}}-p_{\text{joint}})),\; R_{\text{new}}=\text{arc}(\hat{u},\hat{v})R_{\text{init}}$ 在局部/父级负缩放下 FK 误差为机器零；`KawaiiPhysicsSyncBone.h` 本地已实测验证 | **Adopt** | 根治鼠标瞬甩 180° 头发弦向穿头卡正脸、镜像负缩放发束反飘及高抬腿穿裙。 |
| 5 | **Motion Matching 生产级强化**：多库 `NormalizationSet`、64/16 两级 AABB 块头 `u64` `tags_or`/`valid_entry_mask`、`BlockTransition` 禁止切入区间、连续帧负代价偏置 + 最小跳帧窗 + `pose_reselect_history` + 通道分项代价诊断 | 与 `repo-ref/Motion-Matching/database.h` 完全契合，精确全局最优且支持运行时动态调整特征权重（优于高维 KD-Tree） | **Adopt** | 全量纳入 `afterpose-motion-matching` v0.1，避免黑盒调参死局与 5 万–20 万帧主存带宽悬崖。 |
| 6 | **跨 ISA 确定性：称 `glam::Affine3A` 乘法与求逆均因 NEON FMA 产生 93.5% 漂移** | **实查 `glam-0.34.3` 源码纠偏**：`Mat3A::mul_vec3a`（及 `Affine3A * Affine3A`）在 `neon`/`sse2`/`wasm`/`scalar` 四后端**全部显式写为非融合 `mul + add`**（FK 乘法本身跨 ISA 一致！）；真正全库 FMA/归约分歧点经 `grep` 穷举仅有 **7 处**：`Vec3A::cross`（NEON `vfmsq_f32` → 污染 `Mat3A/Affine3A::inverse`）、`Quat::mul_quat`、`Quat::slerp`、`Quat::dot`、`Vec4::dot`、`Vec3A/Vec4::lerp_monotonic`、`Vec3A/Vec4::mul_add` | **Adapt** | **FK 保留全速 SIMD `Affine3A * Affine3A`**；在 `crate::math` 中将 `try_invert_affine`（标量非融合叉积）、`quat_mul`/`quat_dot`（含 `\|dot\| < 1e-7` 确定性平局消解防 8.36% 半球翻转）/`quat_slerp`/`from_rotation_arc` 与 `libm` 超越函数全部收口，并设 `clippy.toml` + CI 正则封禁 `mul_add/recip/rsqrt`！ |
| 7 | **FPU 控制字污染防护**：软件死区 `<1e-6` 归零 + 原生平台 `unsafe asm!` `CanonicalFpuGuard` 修改 `MXCSR`/`FPCR` | 软件死区零开销、零 `unsafe` 即可阻止阻尼/弹簧滑入 `<1.175e-38` 非正规区间；在核心求解器写 `unsafe asm!` 会破坏 `#![forbid(unsafe_code)]` 且 ARM64 `msr fpcr` 具管线序列化开销 | **Adapt** | 核心 `afterpose` 坚守 **`#![forbid(unsafe_code)]`** + 全量软件死区截断；`MXCSR`/`FPCR` 线程初始化守卫仅作为可选文档规范或独立外围 helper，不侵入核心 crate。 |
| 8 | **联机回滚状态三层隔离 + `SpringRigState::compensate_rollback_shift`** | 8 帧回滚重演剥离 SpringBone 可节省 8× 次级物理算力，ΔM 粒子云同步平移同时消除亚阈值鞭打与碰撞吞发 | **Adopt** | 明确 Tier 1（`MatcherState`/`InertializerState`）、Tier 2（`FootLockState`）、Tier 3（`SpringRigState`），仍保持 `SpringRigState: Clone + PartialEq + Serialize` 以兼顾确定性录像回放。 |
| 9 | **`CoordSystem { up, forward, handedness }` + 写回强制归一化** | 手性代数验证：`from_rotation_arc` 反射自消，仅双向量补正交基（`handedness.sign() * fwd.cross(up)`）与有符号标量限角手性敏感；`avian#573` 证实非单位四元数引发下游 `Dir3` Panic | **Adopt** | `Skeleton` 顶层内置 `CoordSystem`（`RH_Y_UP`/`LH_Y_UP`/`LH_Z_UP`）与构建期 `RigValidator`；全部写回四元数与查询方向强制归一化。 |
| 10 | **零分配 `DebugSink` Trait + CC0 资产靶场 + 沙盒拖放 `.glb/.vrm` + Bevy 单系统桥接 / AI 去滑步生态楔子** | `DebugSink` 4 回调零分配即赋能 `wgpu` 沙盒与任意宿主 Gizmo；核心库保持零资产解析依赖，仅 `afterpose-sandbox` 引入 `gltf` 支持本地拖放预览 | **Adapt** | v0.1 核心库内置 `DebugSink`；`afterpose-sandbox` 内置程序化零版权测试骨架 + 本地 `.glb/.vrm` 拖放预览；`afterpose-bevy` 与去滑步 CLI 作为核心 v0.1 验绿后的首波生态薄包装。 |
| 11 | **在 `afterpose` 核心 `Cargo.toml` 中同时引入 `glam-029`..`glam-034` 五个重命名依赖垫片** | 核心公开 API 直接使用 `glam` 类型时，多版本重命名垫片无法改变函数主类型签名，徒增依赖树膨胀与维护成本 | **Reject (改为轻互操作)** | 核心 `afterpose` 仅依赖单一主版本 `glam`，同时通过可选 `bytemuck`（`#[repr(C)] Transform` 零拷贝转换）与可选 `mint` 实现跨数学库与跨 `glam` 版本零摩擦互操作。 |

---

### 1.3 核心算法数学公式、坐标系与边界防坑要点汇总

1. **Two-Bone IK（融合 `ozz` + `Godot`）**：
   - 严格 $C^1$ 软化公式（消除 `ozz` $f'(0)=4/3$ 拐点）：当 $d_0 > d_a = L \cdot \text{soften} \land d_s = L - d_a > \varepsilon$ 时，$\alpha = (d_0 - d_a)/d_s$，
     $$d_{\text{soft}} = d_a + d_s \left(1 - \frac{256}{(\alpha + 4)^4}\right) \quad (\text{或 } 1 - e^{-\alpha}), \qquad \vec{t}_{\text{soft}} = \vec{t}_0 \frac{d_{\text{soft}}}{d_0}$$
   - 支持非连续祖先（允许中间夹杂上臂/前臂扭转骨）；全部长度与极平面法线显式 `len_sq <= EPS` 兜底；结果先 $w \ge 0$ 半球规范化再插值，右乘写回 `q_local' = q_local * corr` 并归一化。
2. **Aim / Look-At IK（融合 `ozz` + `Godot`）**：
   - `offset` 射线-球面相交：$\text{AOl} = \hat{f}\cdot O,\; \text{ACl}^2 = \|O\|^2 - \text{AOl}^2$；内球奇异（$\text{ACl}^2 > r^2$）默认平滑退化 `FallbackOrigin` 而非硬跳 `IDENTITY`。
   - 多关节链（Spine→Neck→Head）子到父反向求解，循环内 0 次中间 FK，末尾单次 `refresh_subtree(spine_root)`；修复 `ozz` `ik_aim_job.cc:201` 未规范化权重插值 Bug。
   - 两步解耦偏航/俯仰非对称限位 + 控制点 $P_0=(d,d), P_1=(1,1), P_2=(\pi/L, 1)$ 的 $C^1$ 二次贝塞尔软阻尼 + 跨背 `interpolate_via_rest` 防扭颈穿模。
3. **Pose Inertialization（`Spring` + `DeadBlend` 双模）**：
   - **高精度 `quat_log`**：始终用 `atan2(len_xyz, q.w)` 替代 `acos(q.w)`，彻底消除 $\theta < 0.04^\circ$ 死区。
   - **`TransitionMode::Spring`（默认）**：基于当前已惯性化输出触发过渡，精确 $C^1$ 连续：
     $$q_{\text{off}}^+ = \text{quat\_abs}(q_{\text{out}}^- \cdot q_{\text{dst}}^*), \qquad \omega_{\text{off}}^+ = \omega_{\text{out}}^- - R(q_{\text{off}}^+) \omega_{\text{dst}}$$
     衰减步采用 `crate::math::exp(-y * dt)`，守卫 `dt <= 0`、`halflife <= 0`、`y * dt > 40`，低于 `1e-6` 软件死区归零；支持可选 `&[JointVelocity]` 与无打断 $O(1)$ 跨帧快进。
   - **`TransitionMode::DeadBlend`（可选并行）**：记录切帧源姿态/速度与逐自由度隐式半衰期 $h_i = \text{clamp}(s \cdot \Delta_i / \max(|v_i|, \varepsilon), h_{\min}, h_{\max})$（对反向背离轴支持独立收紧制动下限 $h_{\min,\text{opposing}}$），经 `quat_slerp_via` 追踪半球方向避免 180° 爆闪。
4. **多关节链 IK（FABRIK / CCD + 三项轻量全身耦合）**：
   - **前端耦合**：① 四肢超软展长残差 `Pelvis Pre-Pull`（受折叠预算钳制）+ 斜坡 `spine_bend`；② 锁骨 `Clavicle Reach` + 双臂非对称残差胸腔偏航力矩；③ 树状多末端 FABRIK 子基质心配 **`dominant_effector` 超跨度优先级回退**（修复 Aristidou §4.1 双手悬空退化）。
   - **FABRIK / CCD**：修复 Godot `fabr_ik_3d.cpp:55` Backward 反向向量未取反 Bug；修复 `bevy_fabrik` $180^\circ$ 纯摆动 `decompose` 除零与 $> \pi$ 限角错钳；每轮相对原输入姿态 `get_swing` 防扭转漂移；支持 `Deterministic`（回滚安全）与 `Incremental` 热启动双模；CCD 刚体子树扫掠 $O(N)$ 每轮。
   - **统一 `JointLimit`**：`None` / `Cone` / `Hinge { min, max }` / `EllipticalCone`（Eberly `f64` 牛顿法 ≤12 步）/ `Spherical` / `SwingTwist`；手性通过 `CoordSystem::handedness.sign()` 统一校准。
5. **轻量节点约束（`NodeConstraintPlan`）**：
   - 构建期 Kahn 拓扑排序排环；`Roll` 采用直接四元数 Swing-Twist 投影 $q_{\text{twist}} = \text{norm}(\hat{a}(\vec{q}_{\Delta,xyz}\cdot\hat{a}), q_{\Delta,w})$（无 $180^\circ$ 奇异）；同步支持 `Aim` 与 `Rotation`。
6. **双足 Foot-Planting IK**：
   - 始终基于**上游未 IK 原动画姿态**从膝高（`+0.5 m`）发射有限 `t_max` 双点（脚踝+脚趾）或球体扫掠；`RaycastHit` 携带 `carrier_id`，接触锁存储于**载具局部空间**；结合髋相对垂直抬升意图、最大残差上限（默认 `0.38 m`）与解锁弹簧惯性化根治急停“橡皮筋粘脚”；骨盆阻尼下沉仅写 `Pelvis` 绝不写 `Root`；脚踝法线贴合基于**实际解算后脚踝坐标**并钳制坡度角（如 `35°`）。
7. **统一 Spring Bone 融合引擎**：
   - 固定子步（`ComputeSubstepPlan` + `ConsumeFraction` + `Quat::slerp` 插值父变换与碰撞体位姿）+ 真 `dt²` 辛 Verlet + 60Hz VRM 兼容换算；
   - 三模惯性空间：`World` / `CharacterRoot`（含 `WorldDamping*`、单帧双覆盖瞬移守卫与角速度上限）/ `CenterBone`（正确 `try_invert_affine`）；
   - 执行链：**积分与外力（重力 + 无状态 FNV-1a/`fmix32` `ProceduralWind`）→ `SyncBone` 腿裙预推 → 刚度拉回 → 法线后止锥角/铰链/球面/椭圆锥限位 → 预碰撞 XPBD → 碰撞推离（内外球/内外胶囊/锥台胶囊杆/OBB 最小穿透轴/真半空间平面 + 碰撞专用细分 Dummy）→ 后碰撞 XPBD → 严格自顶向下锁长 → 偏移插值输出 → 镜像安全预缩放弧无扭转写回 → 尾骨子树刷新**；
   - 提供 `compensate_rollback_shift(pred_root, corrected_root, blend)` 零重演消除回滚跳变鞭打。

---

## 二、核心数据结构与 API 契约设计

### 2.1 骨架拓扑、坐标系手性与构建期校验

```rust
#![no_std]
#![forbid(unsafe_code)]
extern crate alloc;

use alloc::boxed::Box;
use glam::{Affine3A, Mat4, Quat, Vec3};

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(transparent)]
pub struct BoneId(pub u16);

impl BoneId {
    pub const NONE: Self = Self(u16::MAX);
    #[inline] pub const fn index(self) -> usize { self.0 as usize }
    #[inline] pub const fn is_none(self) -> bool { self.0 == u16::MAX }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Handedness {
    RightHanded, // +1.0 (glTF / Bevy / Godot)
    LeftHanded,  // -1.0 (Unity / Unreal)
}

impl Handedness {
    #[inline] pub const fn sign(self) -> f32 {
        match self { Self::RightHanded => 1.0, Self::LeftHanded => -1.0 }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CoordSystem {
    pub up: Vec3,
    pub forward: Vec3,
    pub handedness: Handedness,
}

impl CoordSystem {
    pub const RH_Y_UP: Self = Self { up: Vec3::Y, forward: Vec3::NEG_Z, handedness: Handedness::RightHanded };
    pub const RH_Y_UP_POS_Z: Self = Self { up: Vec3::Y, forward: Vec3::Z, handedness: Handedness::RightHanded };
    pub const LH_Y_UP: Self = Self { up: Vec3::Y, forward: Vec3::Z, handedness: Handedness::LeftHanded };
    pub const LH_Z_UP: Self = Self { up: Vec3::Z, forward: Vec3::X, handedness: Handedness::LeftHanded };

    #[inline]
    pub fn right(&self) -> Vec3 {
        self.handedness.sign() * self.forward.cross(self.up)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoneAxis { PosX, NegX, PosY, NegY, PosZ, NegZ }

#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoneDirection {
    Axis(BoneAxis),
    FromParent,
    Custom(Vec3),
}

/// 强类型角度封装，杜绝度/弧度混用（教训：KawaiiPhysics #169）。
#[derive(Copy, Clone, Debug, PartialEq, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(transparent)]
pub struct Radians(pub f32);

impl Radians {
    #[inline] pub const fn from_radians(rad: f32) -> Self { Self(rad) }
    #[inline] pub const fn from_degrees(deg: f32) -> Self { Self(deg * (core::f32::consts::PI / 180.0)) }
    #[inline] pub const fn get(self) -> f32 { self.0 }
}

/// 紧凑局部空间 TRS，#[repr(C)] 支持可选 bytemuck 零拷贝互操作。
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[repr(C)]
pub struct Transform {
    pub translation: Vec3,
    pub _pad0: f32, // 显式对齐以支持 Pod 且避免未初始化填充字节
    pub rotation: Quat,
    pub scale: Vec3,
    pub _pad1: f32,
}

/// 可选解析速度切片（Kineform 风格），传入时 Inertializer 可省去 28 B/骨 FD 历史。
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JointVelocity {
    pub linear: Vec3,
    pub angular: Vec3, // 父空间缩放角速度 (rad/s)
}

/// 不可变共享骨架（DFS 前序 + Nested Set 右边界 + 坐标系描述符）。
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Skeleton {
    coord: CoordSystem,
    parents: Box<[BoneId]>,
    subtree_end: Box<[u16]>,
    rest_local: Box<[Transform]>,
    rest_model: Box<[Affine3A]>,
    default_axes: Box<[Vec3]>,
}
```

> **构建期 `SkeletonBuilder` & `RigValidator`**：接受任意顺序（如 glTF BFS / Bevy Entity 树）的骨骼列表，检测环/非法父索引/非有限数值/非单位绑定四元数，自动重排为严格 DFS 前序并返回 `(Skeleton, old_to_new: Box<[BoneId]>, new_to_old: Box<[u16]>)`；对 SpringBone 悬空叶子自动合成虚拟末端提示，对共线默认 T-Pose 按 `CoordSystem` 给出确定性备用弯曲轴。

---

### 2.2 姿态缓冲区（`Pose`）、临时工作区与渲染无关 `DebugSink`

```rust
/// 单帧瞬态姿态缓冲（不进联机回滚快照；100 骨约 11.6 KB，常驻 L1d）。
#[derive(Clone, Debug)]
pub struct Pose {
    root: Affine3A,
    local: Box<[Transform]>,
    model: Box<[Affine3A]>,
    dirty_model_bits: Box<[u64]>,  // Model 空间脏位图（Nested Set 连续置位）
    dirty_local_bits: Box<[u64]>,  // 供 Bevy/宿主 Scatter 仅回写被修改过的骨骼
    any_model_dirty: bool,
}

impl Pose {
    pub fn from_rest(skeleton: &Skeleton) -> Self { todo!() }
    /// Gather 入口：写入上游动画姿态，清空 dirty_local_bits 并标脏整棵 Model 树。
    pub fn reset_from_locals(&mut self, root: Affine3A, locals: &[Transform]) { todo!() }
    pub fn set_local(&mut self, skeleton: &Skeleton, bone: BoneId, transform: Transform) { todo!() }
    pub fn set_local_rotation(&mut self, skeleton: &Skeleton, bone: BoneId, rotation: Quat) { todo!() }
    pub fn refresh_all(&mut self, skeleton: &Skeleton) { todo!() }
    pub fn refresh_subtree(&mut self, skeleton: &Skeleton, root: BoneId) { todo!() }
    pub fn refresh_range(&mut self, skeleton: &Skeleton, from: BoneId, to_inclusive: BoneId) { todo!() }
    pub fn model_lazy(&mut self, skeleton: &Skeleton, bone: BoneId) -> Affine3A { todo!() }
    pub fn dirty_locals_iter(&self) -> impl Iterator<Item = BoneId> + '_ { todo!() }
    /// 写回前确保全部修改过的 rotation 严格归一化（防御 Avian/Bevy Dir3 断言崩）。
    pub fn finalize_rotations(&mut self) { todo!() }
    pub fn write_skin_matrices(&self, inv_bind: &[Affine3A], out: &mut [Mat4]) { todo!() }
}

/// 渲染器无关、零分配调试可视化回调接口（无缝接入 wgpu 沙盒或 bevy_gizmos）。
pub trait DebugSink {
    fn draw_line(&mut self, start: Vec3, end: Vec3, rgba: [f32; 4]);
    fn draw_sphere(&mut self, center: Vec3, radius: f32, rgba: [f32; 4]);
    fn draw_capsule(&mut self, head: Vec3, tail: Vec3, radius: f32, rgba: [f32; 4]);
    fn draw_cone(&mut self, apex: Vec3, axis: Vec3, half_angle: Radians, length: f32, rgba: [f32; 4]);
}

pub struct NoopDebugSink;
impl DebugSink for NoopDebugSink {
    #[inline] fn draw_line(&mut self, _: Vec3, _: Vec3, _: [f32; 4]) {}
    #[inline] fn draw_sphere(&mut self, _: Vec3, _: f32, _: [f32; 4]) {}
    #[inline] fn draw_capsule(&mut self, _: Vec3, _: Vec3, _: f32, _: [f32; 4]) {}
    #[inline] fn draw_cone(&mut self, _: Vec3, _: Vec3, _: Radians, _: f32, _: [f32; 4]) {}
}
```

---

### 2.3 物理查询解耦、无状态求解器与三层回滚 `State` API

```rust
// --- 1. 物理查询解耦（含载具空间支持） ---
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RaycastHit {
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
    /// 命中刚体/移动平台 ID（用于将 FootLock 锚定在载具局部空间，防电梯/船体滑步）。
    pub carrier_id: Option<u64>,
}

pub trait SpatialQuery {
    fn cast_ray(&self, origin: Vec3, unit_dir: Vec3, max_distance: f32) -> Option<RaycastHit>;
    #[inline]
    fn cast_sphere(&self, origin: Vec3, radius: f32, unit_dir: Vec3, max_distance: f32) -> Option<RaycastHit> {
        let _ = radius;
        self.cast_ray(origin, unit_dir, max_distance)
    }
    /// 查询移动载具当前世界变换（静态地面返回 None）。
    #[inline]
    fn carrier_transform(&self, _carrier_id: u64) -> Option<Affine3A> { None }
}

// --- 2. 统一过渡模式（Tier 1 强同步状态，支持 O(1) 回滚快进） ---
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TransitionMode {
    /// 默认：临界阻尼三维弹簧惯性化（高频打击保真、+6.2° 自然缓冲）。
    Spring,
    /// 可选：UE5 隐式逐自由度 Dead Blending（大异相/布偶起身防漂浮，反号轴可独立收紧制动）。
    DeadBlend,
}

impl InertializerState {
    pub fn new(skeleton: &Skeleton, mode: TransitionMode) -> Self { todo!() }
    pub fn copy_from(&mut self, snapshot: &Self) { todo!() }
    /// 无切帧打断的回滚重演中间帧：O(1) 仅累加时间不跑全骨架四元数求值。
    pub fn fast_forward_time(&mut self, dt: f32) { todo!() }
    pub fn trigger_transition(
        &mut self,
        config: &InertializerConfig,
        dst_locals: &[Transform],
        dst_velocities: Option<&[JointVelocity]>,
        bone_mask: Option<&[f32]>,
    ) { todo!() }
    pub fn update(
        &mut self,
        config: &InertializerConfig,
        in_out_locals: &mut [Transform],
        in_velocities: Option<&[JointVelocity]>,
        dt: f32,
    ) { todo!() }
}

// --- 3. 轻量全身耦合 + 无状态 IK / 约束 ---
pub fn apply_pelvis_pre_pull_and_slope_bend(
    skeleton: &Skeleton,
    pose: &mut Pose,
    params: &FullBodyPrePullParams,
) { todo!() }

pub fn apply_clavicle_reach_and_chest_yaw(
    skeleton: &Skeleton,
    pose: &mut Pose,
    params: &UpperBodyCouplingParams,
) { todo!() }

pub fn apply_two_bone_ik(skeleton: &Skeleton, pose: &mut Pose, params: &TwoBoneIkParams) -> bool { todo!() }
pub fn apply_aim_ik_chain(skeleton: &Skeleton, pose: &mut Pose, joints: &[AimChainJoint], params: &AimIkParams) -> bool { todo!() }
pub fn apply_fabrik(skeleton: &Skeleton, pose: &mut Pose, cfg: &ChainIkConfig, target: Vec3, scratch: &mut SolverScratch) -> ChainIkResult { todo!() }
pub fn apply_fabrik_tree(skeleton: &Skeleton, pose: &mut Pose, cfg: &TreeFabrikConfig, targets: &[Vec3], scratch: &mut SolverScratch) -> TreeIkResult { todo!() }
pub fn apply_ccd(skeleton: &Skeleton, pose: &mut Pose, cfg: &ChainIkConfig, target: Vec3, scratch: &mut SolverScratch) -> ChainIkResult { todo!() }
pub fn apply_node_constraints(skeleton: &Skeleton, pose: &mut Pose, plan: &NodeConstraintPlan) { todo!() }

// --- 4. Tier 2/3 有状态模拟器 ---
pub fn step_foot_planting(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &FootPlantingConfig,
    state: &mut FootPlantingState,
    query: &impl SpatialQuery,
    foot_contacts: [Option<bool>; 2],
    dt: f32,
    debug: &mut impl DebugSink,
) { todo!() }

pub fn step_spring_bones(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &SpringRigConfig,
    state: &mut SpringRigState,
    forces: &ExternalForceInput,
    dt: f32,
    debug: &mut impl DebugSink,
) { todo!() }

impl SpringRigState {
    /// Tier 3 纯表现层零重演回滚补偿：按重演前后根/center 矩阵差值 ΔM 平移粒子云，消除瞬移鞭打与碰撞吞发。
    pub fn compensate_rollback_shift(
        &mut self,
        pred_center: Affine3A,
        corrected_center: Affine3A,
        blend: f32,
    ) { todo!() }
}
```

---

## 三、单帧标准后处理管线时序与实战场景推演

### 3.1 完整单帧数据流（含轻量全身耦合与回滚层级边界）

```mermaid
flowchart TD
    S0["Stage 0: Gather 上游动画局部姿态 (TRS) + 可选解析速度 &[JointVelocity]"]
    S1["Stage 1 [Tier 1]: Pose Inertialization (Spring 默认 / DeadBlend 可选)\n纯 Local 空间衰减（零 FK） -> 单帧唯一全量 FK refresh_all (0..N)"]
    S2["Stage 2 [Tier 2]: Foot-Planting 探测 & 轻量全身耦合前端\n基于原动画姿态膝高双点/球扫掠 -> 载具局部 FootLock\n-> 四肢残差 Pelvis Pre-Pull + 斜坡 spineBend -> refresh_subtree(pelvis)"]
    S3["Stage 3 [Tier 2]: 下肢与上肢 IK\n双腿 Two-Bone IK (refresh_range hip..=ankle) -> 实际脚踝法线贴合 & 脚趾滚转\n-> 锁骨前伸/胸腔偏航 -> 上肢 Two-Bone / FABRIK(含树状主手回退) / CCD"]
    S4["Stage 4 [Tier 2]: Look-At / Gaze IK\nSpine->Neck->Head 子到父链 + 解耦偏航俯仰 / C1 软阻尼 / via-rest 抗扭颈 + 眼球"]
    S5["Stage 5 [纯确定]: Node Constraints (Pre-Physics)\n预拓扑排序 Swing-Twist Roll / Aim / Rotation -> 仅刷新有下游依赖的子树"]
    S6["Stage 6 [Tier 3 仅渲染帧]: 统一 Spring Bone 物理\n(回滚帧先 compensate_rollback_shift) -> 固定子步 Quat::slerp + SyncBone\n+ 法线后止 + 锥台胶囊碰撞 + XPBD + 严格锁长 + 镜像安全无扭转写回 -> 刷尾骨子树"]
    S7["Stage 7: 可选 Post-Spring 约束 + LimitAngularVelocity\n-> finalize_rotations (强制归一化) -> Scatter 脏骨骼或输出 GPU Mat4"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
```

### 3.2 各阶段 Local / Model 读写边界与回滚分层表

| 执行阶段 | 读写边界 | 回滚分层（65+35 骨 8 帧预算） | FK 刷新范围 |
|---|---|---|---|
| **Stage 0. Gather** | 写 `Pose.local[0..N]` | 无 | 标脏全树（暂不计算） |
| **Stage 1. Inertialization** | 读/写 `Pose.local[0..N]` | **Tier 1 必快照**（Spring 免 FD 约 `26.4 KiB` / DeadBlend `38.6 KiB`；无打断重演帧 $O(1)$ 快进） | 完成后执行**单帧唯一一次 `refresh_all`** (`0..N`) |
| **Stage 2. 踩地探测 + 全身预耦合** | 读**原动画** `Pose.model`、`SpatialQuery`；写 `Pelvis.translation`、`Spine.rotation` | **Tier 2 条件同步**（`FootLockState` 约 `1.06 KiB`） | `refresh_subtree(pelvis)` |
| **Stage 3. 下肢 & 上肢 IK** | 读 `Pose.model[chain]`；写 `local[chain].rotation` | 无状态（或 `ChainIkState`） | 下肢先 `refresh_range(hip, ankle)` 再脚踝贴合后 `refresh_subtree(hip)`；上肢每链 `refresh_subtree(chain_root)` |
| **Stage 4. Look-At / Gaze** | 读 `Pose.model[spine..eyes]`；写 `local[spine..eyes].rotation` | Tier 2/3（过渡态极小） | 子到父循环 0 次 FK，结束 1 次 `refresh_subtree(spine_root)`；双眼各 1 骨 |
| **Stage 5. Node Constraints** | `Roll/Rotation` 仅读 `local`；`Aim` 读 `model`；写 `local[dst]` | 无状态（纯确定） | 仅对作为下游碰撞体或约束源的 `dst` 执行 `refresh_subtree(dst)` |
| **Stage 6. Spring Bone** | 读 `model[parent, center, colliders]`；内联写 `local[j]` & `model[j]` | **Tier 3 纯表现层（严禁进 8 帧重演循环！）**，仅渲染帧步进 1 次 + `compensate_rollback_shift` | 链内逐骨内联更新 `model[j]`，链尾刷新 `tail..subtree_end`（0 帧延迟） |
| **Stage 7. 输出收尾** | 读 `Pose.local`（归一化）& `Pose.model` | 无 | 输出 `Mat4` 或按 `dirty_locals_iter()` Scatter 回 Bevy/Fyrox |

### 3.3 四大高难度实战场景端到端推演（Forcing Function）

1. **场景 A：60 Hz 格斗联机 8 帧回滚（`x86_64` PC ↔ Apple Silicon Mac ↔ `wasm32` Web）**
   - *控制流*：本地预测 8 帧后收到远端迟到输入 → 从环形缓冲 `copy_from` 恢复第 `T-8` 帧的 `MatcherState`（112B）+ `InertializerState`（3.3KB）+ `FootLockState`（136B）→ 连续重演 8 帧（中间无切帧打断帧对 `InertializerState` 走 `fast_forward_time`，**完全跳过 `SpringBone`**，受击盒关键帧用 `deterministic` 标量非融合 `try_invert_affine` + `quat_mul/dot` + `libm` 解算）→ 追平至显示帧 `T` 后，调用 `spring_state.compensate_rollback_shift(pred_root, corrected_root, 0.9)` 平移粒子云，再执行当帧唯一 1 次 `step_spring_bones`。
   - *验证结果*：8 帧总重演耗时可控在亚毫秒级；跨 ISA 骨骼位置与状态字节哈希 100% 比特一致；角色急撤闪避时发束零鞭打、零穿头。
2. **场景 B：运行中的倾斜电梯上，角色蹲姿斜坡双手持步枪瞄准**
   - *控制流*：Stage 2 从未修改动画姿态的膝高发射脚踝+脚趾球扫掠，命中电梯甲板返回 `carrier_id = Some(42)` → `FootLock` 将双脚锁定在电梯局部空间并按当前帧 `carrier_transform(42)` 还原 → 计算副手护木目标超出左臂软展长的残差与下坡脚落差，`Pre-Pull` 联立拉低骨盆并按坡面倾角施加 `spine_bend` → 下肢 Two-Bone + 脚踝对齐 `character_up` → 锁骨 `Clavicle Reach` + 胸腔微偏航送出左肩 → 双手 Two-Bone 精确落握扳机与护木 → Stage 4 枪口 `offset` Aim IK → Stage 5 `Roll` 扭转骨重分配左右前臂 50% 扭转 → Stage 6 披风与挂坠按最终姿态步进。
   - *验证结果*：电梯升降加斜坡双脚零滑步、副手不悬空脱靶、前臂不拧麻花。
3. **场景 C：带镜像负缩放（`scale.x = -1`）双马尾 + 百褶裙的 VRM 角色鼠标瞬甩 180° 并高踢腿**
   - *控制流*：`SkeletonBuilder` 校验拓扑保留原始负缩放 `Transform` → Stage 6 `SpringBone` 检测到单帧角速度超上限，钳制多余角动量并在固定子步内对头部与头骨球碰撞体执行 `Quat::slerp` 插值 → `SyncBone` 按大腿偏离参考姿态的向量预推裙摆前片 → 法线后止锥角禁止马尾折入头骨前半球 → 锥台胶囊杆碰撞推离 + XPBD 裙摆横向防撕裂 → 严格锁长 → **镜像安全预缩放弧写回**（不求逆 `initialLocalMatrix`，对 `R_init * (S_local * c_local)` 求弧）→ 刷新马尾尾端蝴蝶结子树。
   - *验证结果*：180° 瞬甩零穿头卡正脸、负缩放右侧马尾与左侧对称飘动不反向、高踢腿裙摆自然贴合不穿大腿。
4. **场景 D：10 万帧多库 Motion Matching 从疾跑急停 180° 折返接待机转身**
   - *控制流*：弹簧轨迹预测器一步算出 `+0.33/0.67/1.0 s` 未来轨迹 → 经共享 `NormalizationSet` 归一化 → 64/16 两级 AABB 查表先用块头 `u64` `tags_or` 与 `valid_entry_mask` 跳过 `BlockTransition` 落地后摇段与不符 Tag 段，仅 ~20–35 µs 返回最优帧（附每通道代价明细供沙盒柱状图显示）→ 触发切帧进入 `Inertializer`（普通步态用 `Spring`，极端异相跳帧按需切 `DeadBlend`）并喂入上游解析速度切片 → `FootLock` 按髋相对抬升意图与 `38 cm` 上限平滑释放旧支撑脚。

---

## 四、Workspace 目录、Cargo Feature 与确定性防污染规划

### 4.1 Workspace 目录规划（v0.1 全量布局）

```text
afterpose/
├── Cargo.toml                         # Workspace root (resolver = "3", edition = "2024", lints)
├── clippy.toml                        # disallowed-methods: 禁止库内直调 glam 超越/FMA 分歧算子
├── scripts/
│   └── check_determinism_hygiene.py   # 机械门禁：扫描禁止 mul_add/recip/rsqrt/HashMap/unsafe
├── LICENSE-MIT
├── LICENSE-APACHE
├── ARCHITECTURE_RESEARCH.md           # 本文档
├── crates/
│   ├── afterpose/                     # [Core Crate] #![no_std] + alloc + #![forbid(unsafe_code)]
│   │   ├── Cargo.toml                 # 仅 glam (nostd-libm) + 可选 libm/serde/bytemuck/mint
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── math/                  # scalar.rs (libm/std + 软死区), quat.rs (非融合 mul/dot/slerp/log/exp/swing_twist), affine.rs (非融合 try_invert_affine)
│   │       ├── skeleton.rs            # BoneId, CoordSystem, Handedness, Radians, BoneAxis/Direction, Skeleton, SkeletonBuilder, RigValidator
│   │       ├── pose.rs                # Transform (#[repr(C)]), JointVelocity, Pose (Local TRS + Model Affine3A + 双位图 + 子树 FK), SolverScratch
│   │       ├── debug.rs               # DebugSink Trait + NoopDebugSink
│   │       ├── spring_damper.rs       # damper / simple / decay / general 临界/欠/过阻尼 + 软死区
│   │       ├── inertialize.rs         # TransitionMode::{Spring, DeadBlend}, InertializerConfig/State, O(1) fast_forward_time
│   │       ├── spatial_query.rs       # SpatialQuery Trait (含 carrier_transform), RaycastHit (含 carrier_id), RaycastFn
│   │       ├── ik/
│   │       │   ├── mod.rs
│   │       │   ├── limits.rs          # JointLimit (Cone / Hinge / EllipticalCone Eberly-f64 / Spherical / SwingTwist)
│   │       │   ├── coupling.rs        # Pelvis Pre-Pull + Slope Spine Bend + Clavicle Reach + Chest-Yaw Torque
│   │       │   ├── two_bone.rs        # Two-Bone IK (严格 C1 soften + 非连续祖先 + 极平面滚转)
│   │       │   ├── aim.rs             # Aim IK (offset 切球 + FallbackOrigin + 子到父链)
│   │       │   ├── look_at.rs         # LookAtConfig/State (解耦偏航俯仰 + C1 贝塞尔阻尼 + via-rest 抗扭颈)
│   │       │   ├── fabrik.rs          # 单链 FABRIK + 树状多末端 Sub-Base Centroid (含 dominant_effector 回退)
│   │       │   └── ccd.rs             # O(N) 刚体子树扫掠 CCD + 阻尼限步
│   │       ├── constraint.rs          # NodeConstraintPlan (Kahn 拓扑排环 + Swing-Twist Roll / Aim / Rotation)
│   │       ├── foot_ik.rs             # FootPlantingConfig/State + 载具局部 FootLock + 双点/球扫掠 + 38cm 残差上限 + 解锁惯性化
│   │       ├── spring_bone/
│   │       │   ├── mod.rs
│   │       │   ├── config.rs          # SimSpace, StiffnessModel, SubstepConfig, SyncBoneConfig, SpringRigConfig
│   │       │   ├── collider.rs        # Sphere/InsideSphere, Capsule/InsideCapsule, TaperedCapsule, TaperedRod, Obb, HalfSpacePlane
│   │       │   ├── wind.rs            # 无状态确定性 ProceduralWind (FNV-1a + fmix32 + 阵风 + 锥向扰动)
│   │       │   └── solver.rs          # 固定子步 Quat::slerp + 角速上限 + SyncBone + 后止 + XPBD + 镜像安全写回 + compensate_rollback_shift
│   │       ├── angular_limit.rs       # LimitAngularVelocity 时间后置保护器
│   │       └── pipeline.rs            # 可选组合式 PoseStage 抽象
│   │
│   ├── afterpose-motion-matching/     # [v0.1 独立子 crate] #![no_std] + alloc + #![forbid(unsafe_code)]
│   │   └── src/                       # MotionDatabase, FeatureSchema, NormalizationSet, AabbIndex(64/16 + u64 块掩码), MatcherState, CostBreakdown
│   ├── afterpose-rapier3d/            # [v0.1 薄物理桥接] Rapier 3D -> afterpose::SpatialQuery
│   ├── afterpose-avian3d/             # [v0.1 薄物理桥接] Avian 3D -> afterpose::SpatialQuery
│   └── afterpose-sandbox/             # [v0.1 可视化交互沙盒] wgpu + winit + egui (Native + wasm32 WebGPU)
│       ├── index.html                 # WebGPU 浏览器直开入口
│       └── src/                       # Gizmo 渲染器(实现 DebugSink), 程序化零版权测试骨架, 可选本地 .glb/.vrm 拖放预览, 全模块交互场景
└── tests/                             # 跨 crate 集成测试与跨 ISA 黄金快照哈希测试
```

### 4.2 Cargo Feature 矩阵与零污染契约

```toml
# crates/afterpose/Cargo.toml
[package]
name = "afterpose"
version = "0.1.0"
edition = "2024"
license = "MIT OR Apache-2.0"
rust-version = "1.85"

[features]
default = ["std"]
std = []
# 仅使用纯 Rust `libm` 路由超越函数（支持独立 no_std 与跨 OS 超越函数一致）
libm = ["dep:libm"]
# 完整跨 ISA（x86_64 <-> aarch64 <-> wasm32）比特级确定性模式：
# 自动启用 libm，并在 math 层将 7 处 glam SIMD FMA/归约分歧算子路由至固定顺序非融合标量实现，
# 同时不开启 glam/scalar-math 或 glam/libm，零污染宿主渲染器 SIMD 对齐！
deterministic = ["libm"]
serde = ["dep:serde", "glam/serde"]
bytemuck = ["dep:bytemuck", "glam/bytemuck"]
mint = ["dep:mint", "glam/mint"]

[dependencies]
glam = { version = "0.30", default-features = false, features = ["nostd-libm"] } # 版本待签字单最终确认
libm = { version = "0.2", default-features = false, optional = true }
serde = { version = "1", default-features = false, features = ["derive", "alloc"], optional = true }
bytemuck = { version = "1", default-features = false, features = ["derive"], optional = true }
mint = { version = "0.5", default-features = false, optional = true }
```

**为什么区分 `libm` 与 `deterministic` 两个分层特性**：
- 普通单机 `std` 用户（默认）：零额外依赖，全速硬件指令；
- 独立 `no_std + libm` 用户：满足无标准库构建与跨 OS 超越函数一致；
- 联机回滚 `deterministic` 用户：自动包含 `libm`，同时在 `crate::math` 中激活非融合标量 `try_invert_affine`、`quat_mul`/`quat_dot`（含 `|dot| < 1e-7` 确定性平局消解）/`quat_slerp`/`vec3_lerp`，与 `Affine3A * Affine3A`（已实证全后端非融合）共同实现 `x86_64 ↔ aarch64 ↔ wasm32` 比特级确定性——且**全程零 `unsafe`、零 `glam/scalar-math` 对齐破坏**！

---

## 五、Anti-Goodhart 机械门禁与 v0.1 全量并行实施拆解清单

### 5.1 机械门禁分类（`Enforced` 硬闸门 vs `Measured` 观测指标）

| 类别 | 门禁项 | 执行方式 |
|---|---|---|
| **Enforced** | 核心库（`afterpose` + `afterpose-motion-matching`）**`0 unsafe`** | Crate 顶部 `#![forbid(unsafe_code)]` |
| **Enforced** | 禁止泄漏非确定性算子与随机哈希容器 | `clippy.toml` (`disallowed-methods`, `std_instead_of_core`, `alloc_instead_of_core`) + `scripts/check_determinism_hygiene.py`（封禁 `HashMap`/`HashSet`/`mul_add`/`recip`/`rsqrt`/`glam::Affine3A::inverse`） |
| **Enforced** | 全特性矩阵与 `wasm32` / `no_std` 编译零报错 | CI 运行 `--no-default-features --features deterministic`、`--target wasm32-unknown-unknown --no-default-features --features deterministic`、`--all-features` |
| **Enforced** | 全求解器有限输入 → 有限输出（零 `NaN`/`Inf`）与写回单位四元数不变量 | 针对零骨长、共线极点、$180^\circ$ 反平行、负缩放、球心重合、极大/负 `dt`、`halflife <= 0` 的系统化属性/边界 fuzz 测试 |
| **Enforced** | 跨架构黄金快照比特一致与回滚恢复位级相等 | 同一确定性多阶段脚本（Inertialize + FootIK + FABRIK + SpringBone + MotionMatching）在 `x86_64` / `aarch64` / `wasm32` 上比对序列化状态 SHA-256 哈希；且 60 帧中途恢复 20 帧快照重演与连续 60 帧逐 bit 相等 |
| **Enforced** | 热路径 0 堆分配 | 集成测试在自定义计数分配器下运行 `update()` / `step_*()` / `search()` 断言 `alloc_count == 0` |
| **Measured** | 性能与快照体积观测（不设脆弱硬上限，避免劣化架构） | Criterion 基准追踪 100 骨单帧全管线耗时、20 万帧 AABB 查询耗时、以及各 `State` 序列化字节体积 |

### 5.2 v0.1 全量并行开发波次

- **Wave 0（串行地基，锁定公共接口，合并后再分叉并行）**
  - **M0.1**：Workspace 根 `Cargo.toml`、`.gitignore`（忽略 `/repo-ref`）、`clippy.toml`、`scripts/check_determinism_hygiene.py`、`afterpose` 骨架。
  - **M0.2 (`math`)**：`libm`/`std` 路由、软件死区、非融合 `try_invert_affine` / `quat_mul` / `quat_dot`（平局消解）/ `quat_slerp` / `quat_from_rotation_arc` / `atan2` `quat_log` / `quat_exp` / `swing_twist_decompose`。
  - **M0.3 (`skeleton` + `pose` + `debug` + `spatial_query`)**：`BoneId`、`CoordSystem`、`Radians`、`Transform`、`JointVelocity`、`Skeleton`/`SkeletonBuilder`/`RigValidator`、`Pose`（双位图 + 子树/区间 FK + `finalize_rotations`）、`SolverScratch`、`DebugSink`、`SpatialQuery`（含 `carrier_id`）。
  - *闸门*：`no_std` + `wasm32` + `deterministic` + 0-alloc + 奇异点单测全绿。

- **Wave 1（3 路正交独立 worktree 并行开发，互不写同一模块）**
  - **Track 1A (`spring_damper` + `inertialize` + `angular_limit`)**：全边界解析弹簧族、`InertializerConfig`/`State`（`Spring` 默认 + `DeadBlend` 并行 + `quat_slerp_via` + `&[JointVelocity]` + $O(1)$ `fast_forward_time` + 掩码）、`LimitAngularVelocity`。
  - **Track 1B (`ik/*` + `constraint`)**：统一 `JointLimit`（含 Eberly `f64` 椭圆锥与手性校准）、Two-Bone IK（严格 $C^1$ `soften` + 非连续祖先）、Aim/Look-At（`offset` 切球 + 子到父链 + $C^1$ 贝塞尔阻尼 + `via-rest` 抗扭颈）、单链 + 树状多末端 `FABRIK`（修正 Backward 取反 + `dominant_effector` 回退）、$O(N)$ `CCD`、三项轻量全身耦合（`Pre-Pull` + `spineBend` + `Clavicle Reach`/`Chest-Yaw`）、`NodeConstraintPlan`（Kahn 排环 + Swing-Twist `Roll`/`Aim`/`Rotation`）。
  - **Track 1C (`spring_bone/*`)**：固定子步 `Quat::slerp` Verlet、三模 `SimSpace`（`World`/`CharacterRoot`/`CenterBone`）、角速度上限与单帧双覆盖瞬移守卫、`SyncBone` 腿裙联动、法线后止与全套解析碰撞体（含内外球/胶囊/锥台胶囊杆/OBB 最小穿透轴/真半空间平面/细分 Dummy）、XPBD 骨间约束、FNV-1a+`fmix32` `ProceduralWind`、镜像安全预缩放弧写回、`compensate_rollback_shift`。

- **Wave 2（依赖 Wave 1 合并后，2 路正交并行开发）**
  - **Track 2A (`foot_ik` + `pipeline` + `afterpose-rapier3d` + `afterpose-avian3d`)**：完整双足 Foot-Planting（上游原动画膝高双点/球扫掠、载具局部 `FootLock`、髋相对意图 + `38 cm` 上限 + 解锁惯性化、骨盆阻尼下沉、实际脚踝法线贴合与脚趾滚动）、可选 `PoseStage` 组合抽象，以及 Rapier/Avian 两个极薄物理适配 crate。
  - **Track 2B (`afterpose-motion-matching`)**：`MotionDatabase`、`FeatureSchema`、多库共享 `NormalizationSet`、剪辑对齐 64/16 两级 AABB + 块头 `u64` `tags_or`/`valid_entry_mask`、`BlockTransition`、`MatcherState`（连续帧负偏置 + 最小跳帧窗 + `pose_reselect_history` + 分项代价诊断 `CostBreakdown` + 弹簧轨迹预测器），含与 `afterpose::Inertializer` / `FootLock` 端到端集成测试。

- **Wave 3（跨平台可视化验证沙盒与全量确定性验收）**
  - **M3.1 (`afterpose-sandbox`)**：`wgpu` + `winit` + `egui` 跨平台（Native + `wasm32` WebGPU）沙盒，实现 `DebugSink` Gizmo 渲染器、程序化零版权人形/双马尾/百褶裙/三套 DCC 主轴对照骨架、以及可选本地 `.glb`/`.vrm` 拖放预览。
  - **M3.2（七大交互式视觉与极端压测场景）**：
    1. **Inertialization 剧场**：高速反向切帧对比 `Spring` vs `DeadBlend` + 速度曲线 + 回滚倒带滑块；
    2. **Two-Bone + Twist + 全身耦合实验室**：斜坡蹲姿双手持枪拖拽靶点，对比 `soften`、锁骨前伸/胸腔偏航与前臂 `Roll` 扭转骨；
    3. **FABRIK / CCD 限位工坊**：单链与双手分叉树（验证超翼展 `dominant_effector` 回退）+ 锥/椭圆锥/铰链/Swing-Twist 线框；
    4. **Foot-Planting 移动电梯与楼梯跑酷**：上下倾斜运动平台 + 楼梯 + 悬崖边缘，可视化双射线/载具局部脚锁/急停折返防粘脚；
    5. **Look-At 绕背防扭颈测试**：360° 靶点旋转验证非对称限位、$C^1$ 软阻尼与 `via-rest`；
    6. **Spring Bone 极端压测**：一键 180° 瞬甩、100m 瞬移、高抬腿裙摆 `SyncBone`、镜像负缩放双马尾对称验证、阵风触发与回滚 ΔM 补偿；
    7. **Motion Matching 白盒调试台**：程序化多步态循环库实时摇杆操控 + 未来轨迹弹簧预测 + 每通道分项代价条 + 接管 `Inertializer` & `FootLock`。
  - **M3.3（最终全量门禁与桌面端目视验收）**：跑通所有 Enforced 门禁、跨架构确定性快照哈希、`cargo nextest run --workspace`、`wasm32` 编译，并在本地 macOS Retina 桌面环境运行 `afterpose-sandbox` 截图目视验收。

---

## 六、架构对抗审阅修订记录（全部 2 P0 + 12 P1 + 5 P2 收口定案）

在 Wave 0 编码前，已对上述方案运行一轮独立上下文对抗审阅，检出并全部收口以下关键反例与边界缺陷：

| 级别 | 检出反例 / 隐患 | 定案修订（Wave 0–2 强制落地） |
|---|---|---|
| **P0-1** | `Quat::normalize(0.1, 0.3, 0.9, 0.3)` 与 `Vec3A::normalize(1, 1, 3)` 在 SSE2/WASM vs NEON 产生 1 ULP 位差（`0x3dccccce` vs `0x3dcccccd`）；`Quat * Vec3` 在 NEON 经融合叉积 | 锁定全工作区主版本 **`glam = "0.33"`**；在 `afterpose::math` 统一收口 `quat_normalize`、`quat_mul`、`quat_mul_vec3`、`quat_dot`、`quat_slerp`、`vec3_normalize`、`vec3_cross`、`try_invert_affine` 全部走固定顺序非融合标量（显式除法），并用 `clippy.toml` `disallowed-methods` 与 `scripts/check_determinism_hygiene.py` 静态封禁；保留全后端已实证非融合的 SIMD `Affine3A * Affine3A` FK 乘法 |
| **P0-2** | `fast_forward_time` 跳过中间帧会破坏 `DeadBlend` 的有状态 `quat_slerp_via` 半球追踪（`0°→120°→240°`）并漏掉中途 `FootLock` 解锁触发；`f32` 累加 `dt` 存在 1 ULP 差 | `DeadBlend` 及任何被 Tier 2/玩法消费的 tick 一律逐帧重演；仅对无中间消费的纯解析 `TransitionMode::Spring` 提供按整数 tick 计数的 `fast_forward_ticks(ticks, fixed_dt)` |
| **P1-1** | Stage 2 踩地探测读“原动画”与 Stage 1 惯性化后 FK 基准歧义，且缺 Stage 2 → Stage 3 显式交接 | 明确基准为 **宿主每帧新采样 Locals → Stage 1 惯性化 → 单次全量 FK → `probe_foot_planting` 读双腿基准返回 `FootPlantingPlan` → Pre-Pull / Stage 3 `solve_foot_planting_legs`** |
| **P1-2** | `refresh_range(hip, ankle)` 可遗留脏附件或脏祖先，Stage 7 归一化改写 Local 可能再次标脏 | 严格不变式：清位前提为父级已干净且本骨已重算；`refresh_subtree`/`refresh_range` 先向上补齐脏祖先；`write_skin_matrices` 强制先 `ensure_all_synced`；全部 Local 写入口经 `Pose` 同步维护 `dirty_local_bits` 与 `dirty_model_bits` |
| **P1-3** | 父级非均匀缩放/剪切下世界锁长与 FK 偏移分离，且子步 Slerp 不可对含剪切矩阵分解 | 锁长在父空间约束 `|A⁻¹ d| = |S_local * c_local|`；奇异/反平行提供确定性备用参考轴；子步插值优先对无剪切上游 Local TRS 插值后重建 |
| **P1-4** | 末尾单次锁长可撤销刚完成的碰撞推离（反例：根原点、$L=1$、半空间 $x \ge 0.8$ 时 `(0.8, 1, 0)` 归一化后 `x≈0.625` 再次穿透） | 每子步执行有限次交替投影（`constraint_iterations`, 默认 3 次）`[Limit → Collisions → LengthLock]`，并将 `(0.8, 0.6, 0)` 可行解用例纳入必过单测 |
| **P1-5** | `compensate_rollback_shift` 在 3 种 `SimSpace` 下变换语义不统一，且不能推进 `sim_time`/`accumulator` | 统一重基公式 $x_{\text{new}} = F_{\text{new}}^{-1} \cdot D \cdot F_{\text{old}} \cdot x_{\text{old}}$，同步重基 `curr_pos`/`prev_pos`/`prev_root`/`prev_frame_root`/插值缓存，不推进时钟，并提供独立完整 Tier 3 快照回放测试 |
| **P1-6** | Tier 2 回滚重演若读当前物理世界会与历史电梯/地面失步 | 约定重演 tick 传入绑定该 tick 的只读 `SpatialQuery`（内置 `RecordedSpatialQuery` 辅助回放测试），并约定等距命中确定性规则与 `CarrierId(u64)` |
| **P1-7** | 大角度非共轴旋转时父空间角速度 $\boldsymbol{\omega}$ 与 $\log(q_{\text{off}})$ 导数 $\dot{\mathbf{r}}$ 相差 $SO(3)$ 左雅可比 $J_l(\mathbf{r})$ | 在 `afterpose::math::quat` 实现精确 $J_l(\mathbf{r})$ 与 $J_l^{-1}(\mathbf{r})$（含 $\theta \to 0$ 泰勒展开），过渡入场用 $J_l^{-1}$、速度输出与重触发用 $J_l$，以非共轴有限差分单测验证精确 $C^1$ |
| **P1-8** | Stage 4 胸椎 Look-At 会破坏 Stage 3 已锁定手位；NodeConstraint 需处理祖先传递依赖 | 明确胸椎/躯干耦合与脊柱 Aim 置于上肢锁定之前，Stage 4 后置 Look-At 限于颈/头/眼；Kahn 拓扑排序对所有 Model 读边展开写入骨子树传递依赖与环检测 |
| **P1-9** | `#[derive(Deserialize)]` 绕过 `SkeletonBuilder` 拓扑不变量 | `Skeleton` 经 `SkeletonDescriptor` DTO 自定义反序列化并强制走 `SkeletonBuilder::build` 校验重建 |
| **P1-10/11** | `glam` 版本、Feature 转发、`tests/` 在虚拟 Workspace 被跳过、`wasm32 + simd128` 漏测 | 锁定 `glam = "0.33"`、`std = ["glam/std"]`、`libm = ["dep:libm", "glam/nostd-libm"]`；建立成员测试 crate `crates/afterpose-tests`；CI 逐包隔离测 `no_std`、WASM 标量与 `+simd128` |
| **P1-12** | Wave 1 共享 `JointLimit` 边界、Wave 2 测试耦合 | 将共享 `JointLimit`（含 Eberly `f64` 椭圆锥）前置纳入 Wave 0 锁定；MotionMatching 保持上游无环，联合集成测试落于 `crates/afterpose-tests` |
| **P2-1..5** | `Transform` 跨 SIMD/scalar 对齐、`CoordSystem` 校验、`cast_sphere` 能力显式化、Swing-Twist $180^\circ$ 奇异、AABB 负偏置下界 | `Transform` 改 `#[repr(C, align(16))]` + 编译期大小/偏移断言 + `validate_finite_unit()`；`CoordSystem::try_new` 校验非共线；`cast_sphere` 返回 `SphereCastResult::{Hit, Miss, Unsupported}`；Swing-Twist 显式守卫 `twist_len_sq <= EPS` 回退 `(q, IDENTITY)`；MotionMatching 先评估延续候选再进 AABB 块剪枝并与穷举搜索 100% 对照验证 |
