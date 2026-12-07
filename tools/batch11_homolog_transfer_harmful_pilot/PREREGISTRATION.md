# batch11_homolog_transfer_harmful_pilot — 同源转移特征 harmful 正对照 pilot（预注册）

日期：2026-12-07。状态：预注册+实现+CPU 合成测试+CLI 合成 smoke 已完成；真实数据 GPU 运行由父 agent 在远端执行（本地无 TR1c 面板元数据 / bprna_tr1c 序列源 / 13GB 冻结嵌入 shard 镜像；本目录不启动 GPU、不改远端、不改任何正式文件）。

**范围声明（按父 agent 指令清理后）：** 本目录只包含任务2"同源转移 harmful 正对照"。任务1"已知真值注入校准"属另一目录 `.gap_work/batch11_known_truth_calibration_pilot/`，本目录曾有的 injection_features.py / run_injection_pilot.py 已删除，预注册/回读/测试中的注入部分已剥离。

## 0. 复用声明（不重写科学逻辑）

- 全维求解器：`family_full_embedding_motif_probe.fit_full / objective / evaluate_full / arm_features / prepare / project / save_projection`（SEED=20261204、PENALTY=1e-3、TOL=1e-7、WIDTH=2560、36 几何截距、非 embedding 臂固定 +2 列）。转移特征恰为 **2 列**，原样进入该求解器；device 参数化，CPU 测试与 GPU 真实运行同一代码路径。**版本兼容**：OBJECTIVE_SCALE 为本地中间版镜像独有的 LBFGS 工程 rescaling 属性，远端最终版无该属性；runner 运行时从实际模块安全读取（getattr），manifest 记录实际值或缺失记 null（附 objective_scale_status），不伪造默认；科学协议（seed/L2/TOL/求解/解码/bootstrap）两版一致，不依赖该字段。**checkpoint 兼容（v4）**：远端最终版亦无 arm_checkpoint_path / write_arm_checkpoint / read_arm_checkpoint；pilot 在 `_common.py` 内实现最小本地原子 checkpoint 路径/读写函数，逐字段复现注册 schema（seed/l2/tol/arm + 实际 objective_scale 或缺省）、tmp+replace 原子写、resume 校验语义不变；不修改正式求解器，独立回读规则不变。
- 数据划分：`--fit family_probe.json.gz`（train 384 / dev 192）+ `--confirmation family_confirmation.json.gz`（hold/confirm 154），经 `family_embedding_motif_probe.load_rows / read_embeddings / read_json` 读取，与 2026-12-04 全维探针完全同一划分（本地核对：交接文档/records/2026-12-03_bprna_review/family_embedding.json.gz splits = 384/192/154）。
- 解码：`evaluate_full` 内部 `rnajepa.harness.nussinov_map + valid_pair_mask`（MAP 解码，与正式探针一致）。
- bootstrap：`family_motif_probe.compare`（家族配对、10000 次、seed 20261204）。
- 分层置乱：`scientific_feature_audit.stratified_permutation`（化学类型×跨度 36 层内置乱，seed = 20261204 + source_row_index，与 family_motif_probe.position_features 同规）。
- 哈希/落盘：`scientific_feature_audit.sha256_file`。
- 相似度基础设施：`Bio.Align.PairwiseAligner`，打分参数照抄 `batch8/build_dms_pdb_panel.py`（match=2, mismatch=-1, open=-5, extend=-1，global）。本地 biopython 1.86 可用；**远端可用性为未知项**（batch8 曾在项目中使用 Bio，推定可用；runner 在 import 失败时立即报错退出，不做静默降级）。

## 1. 四问审查

1. **观测失效。** 能量互补在时间外面板未复现（batch10_frozen_transfer 诊断：primary/pairs aligned−no_energy −0.01453 [−0.03505, +0.00162]，aligned−shuffled −0.01995 [−0.04677, −0.0000160]；同面板 TR1c 全维探针却为 confirm +0.08171 [0.06171, 0.10369]）。一个竞争解释是"训练侧表观互补的特征在分布移位下有害"，但项目里没有任何**已知方向为有害**的正对照来证明管线能测出危害。
2. **独立问题。** 对每条查询 RNA，从训练侧 TR1c 取序列相似度最高供体，把供体逐位配对倾向经序列比对转移到查询原生位置——该特征对查询标签**天然非循环**（只用训练侧标签）。它在 confirm154 上是否产生可测危害？危害是否随供体一致度下降而增大？置乱是否减轻危害？
3. **假设（P1–P4，全部预注册）。**
   - P1 训练侧表观互补：train（样本内，LOO 供体）aligned−embedding macro-F1 delta ≥ +0.02。
   - P2（主终点）confirm154：aligned−embedding delta ≤ −0.02 且配对 95% CI 上界 <0。
   - P3 危害随一致度下降增大：confirm 家族按供体一致度中位数分半（77/77，排序 ties 按 family_id 字典序），低一致度半区 delta ≤ 高一致度半区 delta − 0.01，且 per-family ΔF1 与一致度的 Spearman ρ >0。
   - P4 置乱减轻危害：confirm aligned−shuffled delta <0 且 CI 上界 <0。
4. **竞争解释。** (a) 低一致度供体的倾向≈边际先验，被 embedding 臂吸收 → P2 不成立，同源转移在该一致度分布下无害（合法负结果：harmful 正对照仪器不可得）；(b) 危害与一致度无关（P3 不成立）→ 危害来自一般特征噪声而非同源误导。两种结局如实记录，不事后改判据。

**可证伪预测。** 若"同源转移致害"成立，P2 与 P4 同时达标；若竞争解释 (a) 成立，P2 的 delta >−0.02 或 CI 上界 ≥0。任一结局都按本登记输出，不承诺 SOTA、不承诺任何评分。

## 2. 构造（预注册细节）

- **供体池**：384 个 train 家族代表（即求解器拟合集本身）。**未知项/局限（预注册声明）**：未用全部 train 侧行（更大池可能提高一致度上限）；选 384 代表保证与拟合面板严格一致。train 行自身做 LOO（供体池排除自己），防止自身标签泄漏进训练特征。
- **相似度**：Bio PairwiseAligner global（batch8 参数）对全部供体逐一打分，取最高分；ties 取 sequence_id 字典序最小。对最优供体取比对坐标：一致度 = 相同残基列数 / 总比对列数（含 gap 列）；覆盖度 = 被比对查询位数 / 查询长度。逐条记录 donor sequence_id / family_id / score / identity / coverage / same_family / cohort / donor_pool_size。
- **逐位配对倾向**：供体注释结构中 paired 位=1、unpaired 位=0（二值，只用训练侧标签）；查询位经比对映射取供体值，未映射位取供体全局 paired 比例 ρ_d。
- **对特征（2 列）**：候选对 (i,j) → [t_i·t_j, (t_i+t_j)/2]。shuffled-transfer 臂 = 36 层内分层置乱（seed 20261204+source_row_index）。
- **三臂**：embedding / aligned-transfer / shuffled-transfer，复用 fit_full（3 次拟合）；评估 dev192 与 confirm154（evaluate_full），另做 train 样本内评估供 P1（显式标 in_sample=true）。
- **非循环性**：查询（dev/confirm）特征只由训练侧供体标签+序列比对决定，查询标签从不进入构造；train 行 LOO 排除自身。same_family 校验：供体与查询同家族 → 划分违规，立即报错（划分构造上应为 False，逐条记录）。

## 3. 预注册判据与裁决

- 全部配对比较复用 compare（seed 20261204，10000 次，家族配对 bootstrap）。
- P2 为主终点。整体裁决：
  - `harmful_positive_control_confirmed` 当且仅当 P2 与 P4 同时成立；
  - P2 不成立 → `no_harmful_signal_at_observed_identities`（合法负结果）；
  - P2 成立但 P4 不成立 → `harmful_signal_P4_not_met`（如实报告，不视为确认）。
- P1/P3 为支持性预测，逐项报告 met/not_met。P3 的 Spearman CI（家族重采样 10000 次，seed 20261204）仅作描述，不设门。

## 4. 停止条件

- Bio 不可导入 → 报错退出（BIOPYTHON_UNAVAILABLE_ABORT，无静默降级）。
- 供体与查询同家族 / train 供体=自身（LOO 后池空）/ 供体不在 train 池 → 立即报错。
- confirm 中覆盖度 <0.5 的查询占比 >50% → 打 weak_alignment_instrument 旗标，继续运行但结果必须带旗标引用。
- 求解器 ENGINEERING_STAGNATION / 非有限目标 / checkpoint 协议字段（arm/seed/l2/tol；objective_scale 仅当求解器模块版本含该属性时校验）或特征哈希不符 → 报错退出（pilot 本地 read_arm_checkpoint 复现注册校验语义，并扩展 feature_hashes 校验）。
- 独立回读任一 check 失败 → 退出码 1，结果不得引用。

## 5. 独立回读（readback_batch11.py）

不 import runner 的裁决函数：从落盘 per_family f1 独立重算 delta 与 bootstrap CI（seed 20261204、10000 次，容差 1e-9）、重放 P1–P4 与整体裁决、独立重算 Spearman ρ 及其 bootstrap CI（unique-based 平均秩，与实现的 argsort-based 秩互为独立算法）、复核供体表完整性（donor∈train 池、非自身、家族不相交、identity/coverage∈[0,1]、donor_table.jsonl 与 result 一致）、checkpoint 系数长度与逐家族 tp/fp/fn 一致、划分身份、构造代码 sha256 与 preregistration.json 冻结值一致。任一失败 → 退出码 1。

## 6. 冻结构造哈希

preregistration.json 记录本目录全部实现文件的 sha256 与全部构造参数（seeds、判据阈值、比对参数）。哈希在代码完成、任何真实数据运行之前冻结；runner 把哈希写入 result，回读复核。改代码必须重跑测试并更新 preregistration.json（视作新预注册版本）。

## 7. 资源与成本（估算依据：2026-12-04 全维探针 3 臂 2684 s @ RTX 5090，n_candidates train 1.28M / dev 0.64M / confirm 0.47M）

- GPU：3 次全维拟合 ≈ **45 min**（RTX 5090 级），显存 <4 GiB（沿用分块设计）。
- CPU（远端）：供体比对 (192+154)×384 + 384×383 ≈ 28 万次打分（平均长度 ~86、最长 ~496）+ 最优供体坐标回读，Bio C 后端预计 **数分钟**；P3 bootstrap 10000×154 秩相关 ~秒级。
- 磁盘：result+3 个 arm checkpoint+donor_table+投影 npz ≈ **<20 MB**。嵌入 shard 13 GB 为既有资产，只读。
- 本地 CPU：合成 smoke（14 条真实短序列 80–120nt + 合成低秩 1280 维嵌入）全套 ~1–2 min；**smoke 只验证机制，不构成任何科学结论**。
- 本地真实数据运行不可行：缺 META/DATA/SHARD 镜像（已盘点确认）。

## 8. 失败后的科学含义

- P2 成立（+P4）：获得可复用的 harmful 正对照仪器，且证明"训练侧表观互补≠转移后有益"；P3 成立进一步把危害定位到同源误导强度（一致度越低危害越大）。
- P2 不成立：在观测一致度分布下同源转移无害 → "分布移位下特征致害"这一竞争解释缺少正对照支持，时间外负结果更可能源于信息缺失而非主动误导；同为可发表负结果。
- P3 不成立而 P2 成立：危害存在但与同源强度无关 → 危害更可能来自一般特征噪声/容量效应，解释时不得声称"同源误导"。
- 本 pilot 不承诺 SOTA、不承诺任何评分；允许失败。

## 9. 真实数据供体覆盖预检（2026-12-07）

在拟合任何 GPU 模型前，仅用真实 TR1c 划分和供体比对器做 CPU 预检：

- confirm154 覆盖中位数 0.9451，最低 0.7619，覆盖<0.5 比例为 0。
- 供体一致度中位数 0.5070，范围 0.4286–0.6812。
- train/dev/confirm 同家族供体数均为 0。

覆盖门通过；一致度范围较窄，P3 的剂量–反应检验可能功效有限，但预注册判据不变。证据：`交接文档/records/homolog_transfer_harmful_pilot_20261207/donor_coverage.json`。

## 10. 文件与命令

见 README_HANDOFF.md（测试命令与结果、精确远端运行命令、smoke 结果、未知项清单）。