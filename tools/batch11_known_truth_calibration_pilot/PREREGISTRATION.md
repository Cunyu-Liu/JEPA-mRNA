# batch11_known_truth_calibration_pilot — 已知真值注入的审计协议校准 pilot（预注册）

日期：2026-12-07（Asia/Shanghai）。状态：**拟合前冻结**。本目录之外不写任何文件；不改现有正式文件、不访问远端写、不启动 GPU。
作者：batch11 coder（任务1专属）。本 pilot 是**审计协议的校准仪器**，不是科学特征发现；任何结局都不构成 SOTA、准确率或热力学因果主张。

**范围修订（2026-12-07，父 agent 指令）**：原登记含任务1（已知真值注入校准）与任务2（同源转移 harmful）。因并行分工，任务2 已整体移交 `.gap_work/batch11_homolog_transfer_harmful_pilot`；本目录只保留任务1 的预注册、实现、测试与回读。任务2 的供体选择/转移特征/runner/回读/测试文件已从本目录删除，未触碰对方目录。以下判据仅针对任务1，构造与阈值未因本次范围修订而改变。

**版本兼容修订 v2（2026-12-07，远端最终版求解器失败后）**：远端最终版 `family_full_embedding_motif_probe.py` **不导出** `arm_checkpoint_path / write_arm_checkpoint / read_arm_checkpoint / OBJECTIVE_SCALE`（这些是本地 `.gap_work` 中间镜像独有的工程添加）。修复（参照同源转移 pilot 兼容策略，仅改本目录，不改正式求解器）：
- `common.py` 内实现 pilot 本地最小**原子** checkpoint 读写：路径沿用 runner 的 `arm-<category>-<arm>.json.gz` / `arm-embedding.json.gz`；记录字段 `seed/l2/gradient_tolerance/arm`（+ `objective_scale` **仅当实际模块定义时**）+ payload；gzip JSON（`allow_nan=False`、紧凑分隔符）、`tmp+replace` 原子写；resume 逐字段校验语义与注册版一致。
- `common.solver_objective_scale()` 运行时 `getattr(full, "OBJECTIVE_SCALE", None)`：缺失记 `null`，**绝不伪造默认 1e4**；runner manifest 记录实际值或 null 并附 `objective_scale_status`；`common.solver_module_attributes()` 运行时审计本 pilot 依赖的全部求解器导出（present/value），缺失如实记 None/False。
- runner 与回读改绑本地 helper；回读新增“记录 `objective_scale` 须等于**当前实际模块属性**”校验（缺失=null 通过，伪造默认拒绝）。
- **科学逻辑、checkpoint JSON schema、resume 语义、独立回读规则、四类构造、δ 阈值均不变**。新增 `test_checkpoint_compat.py` 验证与中间版官方 writer 输出逐字段相等、原子写无 tmp 残留、错 arm 拒绝、缺失记 null 不伪造、无求解器导出仍可用、runner 不绑定求解器导出、回读拒绝伪造 scale。
- 受影响文件哈希（sha256 前缀）：`common.py d02319347d77c297`、`calibration_runner.py 2e2b2b9af943cb73`、`readback_calibration.py 8fb942ed7ee8721a`、`test_checkpoint_compat.py 65fb8ee3926df63f`；`injection_features.py 92720507856dcf89` 未变。

**测试夹具可移植修订 v3（2026-12-07）**：`synthetic_fixtures.py` 原硬编码 `batch10_frozen_transfer/remote_mirror/key.energy`，远端测试依赖未提交的镜像文件。改为 `resolve_table()` 可移植解析：**优先**该本地镜像；否则回退 `family_motif_probe.TABLE`（远端注册路径）；**两者皆无则大声抛 `FileNotFoundError`**，绝不静默伪造能量表。**仅改测试夹具**，科学 runner（`calibration_runner.py`/`readback_calibration.py` 的 `--table`/`common.TABLE` 默认）与 `injection_features.py` 构造均未变。新增 `test_resolve_table_portable`（镜像优先 / 注册回退 / 双缺大声报错）。受影响哈希：`synthetic_fixtures.py 7ebf05bce8c84de5`、`test_injection_features.py 03d054f2cea2c594`。本地全套 **30 passed**（原 29 + 新 1）。

本文件在构造任何特征、拟合任何系数之前登记。判据、阈值、分层、种子、停止条件一经冻结不得事后更改；工程失败单列，不作科学负结果。

---

## 0. 复用与边界（不重写科学逻辑）

直接 import 复用以下既有正式实现（仅读取，不修改）：

- `family_full_embedding_motif_probe.py`（sha256 前缀 `8d8ed8cc3d489720`）：`project`（完整 1280 维训练均值中心化 + 特征值 sqrt 白化，不截断）、`save_projection`、`assign_weights`、`block_features`、`arm_features`、`objective`、`fit_full`（float64 BCE + 解析梯度 + `OBJECTIVE_SCALE=1e4` 工程缩放 + 强 Wolfe LBFGS，`max_abs_grad<TOL=1e-7` 收敛，停滞拒绝）、`evaluate_full`（精确嵌套 Nussinov 解码 + 逐家族 F1）。**逐臂 checkpoint 读写见版本兼容修订 v2：远端最终版无此导出，改用 pilot 本地原子 helper（schema/resume 不变）。**
- `family_motif_probe.py`（`51c11f8551c3e7fc`）：`SEED=20261204`、`PENALTY=0.001`、`TOL=1e-7`、`TYPES`、`EDGES`、`position_features`（候选空间：六向碱基类型 × 六档跨度，最小环距与化学约束）、`compare`（家族配对 bootstrap，10000 次，种子 20261204，百分位 CI）、`BPfoldEnergyTable`。
- `family_embedding_motif_probe.py`（`9b42079dd8f2793d`）：`load_rows`、`read_embeddings`、`read_json`、`SHARD`。
- `scientific_feature_audit.py`（`9178447ce5e73797`，**当前官方原版**裁决规则）：`classify_effects`、`stratified_permutation`、`paired_bootstrap`、`sha256_file`、`write_json`、`AuditSpec`。
- `rnajepa.harness`：`valid_pair_mask`、`nussinov_map`（本地镜像 `.round57_work/remote_code/src`，远端真实 checkout）。

**唯一新增的科学对象是“注入特征本身的构造”**（四类）。候选空间、白化、目标、正则、收敛阈值、解码、家族 bootstrap、裁决规则全部原样复用。新增工程仅限：特征构造、对嵌入的正交化（正规方程分块累加）、批量 runner、独立回读、构造哈希。

**裁决规则版本声明**：本 pilot 主规则用当前官方 `classify_effects`（complement：两控制 Δ≥δ 且 CI 下界>0；harmful：任一 Δ≤−δ 且 CI 上界<0；redundant：两控制 CI 跨零且上界<δ；其余 inconclusive）。batch10 正在审议的加固补丁（complement 需 CI 下界≥δ、redundant 加下界护栏、新增 mixed）**尚未被父 agent 采纳为正式**，本 pilot 不擅自采用；仅在敏感性分析中并列报告加固版裁决，不作主结论。

**数据划分（完全复用冻结清单，不重新抽样）**：训练 384 家族、开发 192 家族（`family_probe.json.gz`，种子 20261204），确认 154 家族（`family_confirmation.json.gz` 的 `hold`，种子 20261205）。本地可读副本：`交接文档/records/2026-12-03_bprna_review/{family_probe,family_confirmation}.json.gz`。远端以 `family_motif_probe_20261204/probe.json.gz` 与对应 confirmation 为准，逐 ID 核对。嵌入用既有冻结 RiNALMo-giga 1280 维分片 `SHARD`。标签沿用 TR1c 规范嵌套投影配对，不改、不补阳性。

**本地数据边界（明确未知项）**：本地无 TR1c 面板 `META`、序列 `DATA`、13GB 嵌入分片 `SHARD`。因此**真实数据运行只能在远端 GPU 由父 agent 执行**；本地仅做合成小数据 CPU 测试与代码/回读验证。合成测试**不是科学结论**。

---

## 1. 四问审查

1. **观测失效。** 冻结强头在时间外面板未复现能量互补（batch10 诊断 aligned−no_energy=−0.0145、aligned−shuffled=−0.0200，方向与内部 gate 失败一致）；seed1/2 自然收敛复审计正在恢复。项目反复用同一套“三臂 + 家族配对 bootstrap + δ 阈值”裁决 complement/harmful/redundant，但**从未用已知真值校准过这套裁决本身**：不知道它在真信号处是否恢复正确裁决、在零信号处是否误报 complement、效应量恢复是否有偏。
2. **独立问题。** 裁决协议的可信度独立于任何具体科学特征。若协议在“已知互补/已知冗余/已知有害/已知零”四类受控注入上不能恢复正确裁决，则此前所有 complement/harmful 主张（含能量、Turner、膜蛋白、蛋白）的统计基础都需重估。这是一个关于**测量仪器**的问题，不是关于 RNA 的问题。
3. **机制/假设。** 在既有 384/192/154 划分与冻结全维 RiNALMo 嵌入上，构造位置依赖、真值已知的 2 列特征，每类 aligned + 分层置乱两臂，复用全维求解器与裁决。假设：协议在强互补注入处判 complement、在线性冗余处判 redundant、在训练侧误导/测试侧有害处判 harmful、在零信号处判 redundant/inconclusive 且不误报 complement；已知零效应的恢复偏差≈0。
4. **竞争解释。** (a) 协议过松：零信号/置乱臂也常判 complement（假阳性率高）；(b) 协议过紧：强互补注入也判不出 complement（正对照失败，读出/求解器/阈值有问题）；(c) 效应量恢复有系统偏差（求解器正则、白化条件数、解码非线性导致 Δ 偏离真值）；(d) 注入特征意外泄漏标签或落在嵌入张成内，使“校准”平凡化。若 (a)/(b) 成立，协议本身需修订；若 (d) 成立，本 pilot 的构造无效，须重做。

**可证伪预测。** 正对照 S-aligned 在 dev 与 confirm 均判 complement；R-aligned 判 redundant；H-aligned 在 confirm 判 harmful；Z-aligned 不判 complement。零信号假 complement 率 ≤ 预注册上界。任一不满足即按登记如实记录为校准失败/负结果，不事后改判据、不追加种子或家族搜索。

---

## 2. 四类真值注入特征（构造冻结）

候选空间与既有探针逐位一致：对每条序列用 `position_features` 得 `(i, j, group)`（六向类型 × 六档跨度）。每个候选注入 **2 列** float32 特征，使 aligned/shuffled 臂参数量 2598、embedding-only 2596，与既有协议容量匹配。记 `base(i,j)=[e_i⊙e_j, |e_i−e_j|]∈R^2560`（白化后嵌入对特征），`y_ij∈{0,1}` 为真值配对指示。

| 类别 | 原始 2 列构造 | 对嵌入正交化 | 标签依赖 | 已知真值 | 期望裁决(aligned) |
|---|---|---|---|---|---|
| **S 强互补** | `r=[y, y] + σ·ε`，ε~N(0,1) 逐分子种子 `SEED+source_row_index`，σ=0.1 | **是**（train 正规方程残差化） | **是（受控正对照，声明）** | 携带超出嵌入线性张成的标签信息 | complement |
| **R 线性冗余** | `r=base@W`，W∈R^{2560×2} 种子固定 N(0,1)/√2560 | **否**（故意落在张成内） | **否（可证）** | 增量信息恒为 0 | redundant |
| **H 训练误导/测试有害** | train 分子 `r=[y,y]+σε`；dev/confirm 分子 `r=[1−y,1−y]+σε` | **是**（β 仅用 train 拟合） | **是（受控负对照，声明）** | train 正相关、test 反相关 | harmful(confirm) |
| **Z 零信号** | `r=ε`，ε~N(0,1) 两列，逐分子种子（偏移 100000） | **是** | **否（可证）** | 增量信息恒为 0 | redundant/inconclusive |

**正交化（S/H/Z）**：仅用 train 候选累加正规方程 `G=Σ baseᵀbase`、`b=Σ baseᵀr`（分块 float64，复用 `block_features`），ridge λ=1e-6，`β=(G+λI)⁻¹b`；对所有 cohort 残差化 `r_resid=r−base@β`，再按 train 残差均值/std 标准化（同一均值与缩放应用于 dev/confirm）。这保证 S/H 信号**超出嵌入线性张成**（任何增益不是线性冗余），Z 为纯嵌入正交噪声。R 不正交化（其冗余性正是被校准对象），仅按 train 均值/std 标准化。

**非循环性合规（逐类声明）**：
- R、Z：**可证非循环**——构造仅用嵌入/几何/种子 RNG，不读任何标签；以“查询标签置乱不变性”测试证明（改动标签后重建特征逐位相同）。R 另满足“落在嵌入张成内”的公式证明（对其做正交化残差→0，已用测试验证）。
- S、H：**受控标签依赖（声明的循环仪器）**——这是“已知真值注入”的定义本身：把真值作为特征注入。其标签依赖是**校准仪器**，不是科学特征主张。评估的非循环性由两点保证：(i) 裁决只与**已知注入类别**比较，不作为从同一标签发现的新主张；(ii) 同一协议在无标签的 R/Z 上**不得**制造 complement。S/H 的构造读取 train/dev/confirm 标签这一事实**显式声明并写入构造哈希**，绝不伪装成无泄漏特征。对嵌入的正交化满足“与嵌入正交化”分支；标签依赖按“受控对照”显式披露。

**分层置乱（每类 shuffled 臂）**：复用官方 `stratified_permutation(np.arange(n), group, SEED+source_row_index)` 得行置换 `perm`，`shuffled=aligned[perm]`。这与既有 `position_features` 的“分子内 × 有向类型 × 跨度档联合分层、保持边际、不用标签”约定逐位一致（已用测试验证等价）。置乱破坏位置-标签对齐但保留分层边际。

**构造哈希（拟合前冻结）**：对每类计算 `construction_sha256` = SHA256(规范 JSON{类别, 参数(σ,λ,W 种子,噪声种子约定), 正交化 β 摘要, 逐分子 aligned/shuffled 数组的 SHA256, 划分 ID 清单, 构造源码文件 SHA256})。写入 `construction_manifest.json`，拟合前冻结；独立回读重算并比对，不符即 abort。

---

## 3. 臂、目标、指标、判据（拟合前冻结）

**臂**：embedding-only（共享，拟合一次，冻结系数复用于四类）+ 每类 aligned/shuffled（共 8 个注入臂）。三臂共用同一数据、候选、白化、零初始化、BCE、正负类总权重各半、L2=0.001、float64 LBFGS `grad<1e-7`、精确 Nussinov 解码、家族配对 bootstrap（`compare`，10000 次，种子 20261204）。只改注入的 2 列。

**主指标**：等家族权重逐序列配对 macro-F1（先逐家族 F1 再等权平均），双空 F1=1 沿用既有约定。辅报 micro-F1/precision/recall、逐家族 TP/FP/FN、三臂绝对 F1。

**主比较与裁决**：每类每 cohort（dev/confirm）`effects={embedding: compare(aligned, embedding), shuffled: compare(aligned, shuffled)}`，`verdict=classify_effects(effects, δ)`，**δ=0.04**（本 pilot 预注册最小有意义效应；比官方 0.02 更严）。并列报告 δ=0.02 与加固版裁决作敏感性，不作主结论。

**主终点（校准）**：
1. **裁决恢复正确率**：8 个 cells（4 类 × dev/confirm）中裁决匹配期望的比例。期望：S=complement、R=redundant、H=harmful、Z∈{redundant, inconclusive}（即 Z 不为 complement/harmful）。**目标 ≥7/8，且 S 在 dev 与 confirm 均必须 complement**。
2. **效应量恢复偏差**：对**已知零效应**类别 R、Z，`bias=Δ(aligned−embedding)−0=Δ`；报告 dev/confirm 的 Δ 与 CI，真值恒 0。对已知符号类别 S（正）、H（confirm 负）报告 Δ 与 CI 并评估**符号恢复**；其 magnitude 无解析真值，仅作描述（明确声明）。
3. **δ=0 假 complement 率**：零效应候选臂集合 `N={Z-aligned, Z-shuffled, R-aligned, R-shuffled, S-shuffled, H-shuffled}`，每臂用**单控制**裁决 `classify_effects({embedding: compare(candidate, embedding)}, δ)`；假 complement 率 = #complement / |N|（dev+confirm 共 12 cells）。**预注册可接受上界 ≤1/12（≈0.083），理想 0**。同时报告 δ=0.02。

**预注册停止条件**：
- **正对照失败即停**：若 S-aligned 在 dev 或 confirm 未判 complement → 读出/求解器/阈值校准失败，停止并上报，不得继续解释其它类别为“协议有效”。
- **假阳性超限即停**：若 δ=0.04 假 complement 率 > 1/12 → 协议过松，停止并上报。
- 工程停止：CUDA 不可用（真实运行）必须失败退出，不做 CPU 降级；求解器非有限/停滞/未达 `grad<1e-7` → 工程失败单列，保留日志，不作科学负结果；构造哈希不符、非有限特征、划分 ID 不符 → 立即 abort。
- 独立回读任一 check 失败 → 退出码 1，结果不得引用。
- 不得换指标、放宽阈值、追加种子/家族搜索、以 micro 替 macro、事后挑选类别。

---

## 4. 资源预算（量级估计，非承诺；逐 run 实测记录）

- **GPU**：单张共享 RTX 5090。1 次 embedding 拟合 + 8 次注入臂拟合 + 冻结系数评估；参照 BPfold 全维三臂“数十分钟至约 2 小时”，9 次拟合估计 **~1–6 小时**量级，峰值显存 < 4 GiB（分块累加）。正交化正规方程累加为两次 train 候选遍历（G/b 与残差均值/std），开销小。
- **磁盘**：projection npz ~13MB；逐臂 checkpoint（系数 + 逐家族预测）各数 MB；construction manifest 与回读 JSON 数 MB；**总新增磁盘 < 1GB**。嵌入分片 13GB 只读。
- **本地 CPU 测试**：约化维数（DIM=16）合成小夹具，秒级至分钟级；不占 GPU。
- 不启动深度头训练、不微调骨干、不读 PDB 分数、不写远端。

## 5. 失败后的科学含义

- **正对照失败（S 不判 complement）**：说明当前全维线性读出 + 求解器 + δ=0.04 阈值**测不出已知互补信号**，此前“未复现互补”的负结果可能是**仪器灵敏度不足**而非特征无信息；须先修协议再谈科学结论。
- **假 complement 率超限**：协议过松，零信号也判互补，此前 complement 主张的统计基础不可靠，需收紧阈值/裁决（与 batch10 加固补丁方向一致）。
- **效应量恢复有偏（R/Z 的 Δ 显著偏离 0）**：求解器正则/白化条件数/解码非线性引入系统偏差，Δ 的点估计不能直接当真实效应量。
- **H 不判 harmful / S-shuffled 判 complement**：位置特异性检验失效，审计的“置乱对照”逻辑本身有问题。
- 任何失败都不自动恢复已停止的联合训练/校准路线，不构成外部准确率主张。

## 6. 当前未知项

- 真实数据效应量、收敛步数、显存峰值均未实测（本地无 TR1c 数据/嵌入）。
- S/H 的注入效应 magnitude 无解析真值；效应量恢复偏差只对已知零效应 R/Z 有解析意义。
- 满秩白化在小特征值方向的数值条件、正交化 ridge λ=1e-6 的稳定性未实测。
- RiNALMo 预训练暴露已知阳性（TR1c 精确重叠 37870/42564 等），家族隔离≠预训练独立；数据库标签非全部实验来源。
- 官方裁决规则是否采纳 batch10 加固补丁由父 agent 裁决；本 pilot 主规则用原版。
- S/H 的“受控标签依赖”是否被父 agent/用户接受为合规的校准仪器设计，属设计决策，已在 §2 显式披露。

## 7. 文件清单

- `PREREGISTRATION.md`（本文件）
- `_compat.py`、`common.py`（import 引导 + 复用求解器的 item 构造/正交化/裁决辅助）
- `injection_features.py`（四类特征 + 正交化 + 构造哈希）
- `calibration_runner.py`（批量 runner + 逐臂 checkpoint + spec/metrics/verdict/provenance）
- `readback_calibration.py`（独立回读）
- `synthetic_fixtures.py`、`conftest.py`、`test_injection_features.py`、`test_calibration_runner.py`、`test_checkpoint_compat.py`（CPU 合成测试 + 版本兼容测试）
- `local_test_run/`（合成 CPU 演示输出，含 `independent_readback.json`，synthetic=true，**非科学结论**）

## 8. 测试与精确运行命令

见最终交接消息（测试命令/结果、远端 GPU 精确命令、成本）。本地测试解释器：`/Users/liucunyu/anaconda3/bin/python3.13`（numpy 2.1.3、torch 2.10.0 CPU）；系统 python3=3.9.6 不支持 `str|None` 语法，勿用。