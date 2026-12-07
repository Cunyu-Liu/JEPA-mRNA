# batch10_verdict_patch — 裁决统计加固补丁（任务3）

日期：2026-12-07。作者：batch10 coder（任务3专属）。
范围：仅本目录。未修改任何现有正式文件；远端仅只读访问（HEAD=3765213b5060a19efca12631bd4a905f43619ba3）。

## 1. 问题与最小修复（classify_effects）

原规则（tools/scientific_feature_audit.py，sha256=9178447c…，与远端逐字节相同）：

- **redundant 不对称**：只要求 CI 跨零且上界 < δ，不查下界。CI=[-0.02, 0.001]（δ=0.02）无法排除 -δ 量级的伤害，却被判 redundant。
- **complement 仅点估计≥δ**：只要求 delta≥δ 且 CI 下界>0，下界可以远低于 δ，效应量未被区间确立。
- **混合效应优先级**：一臂达阈值增益、另一臂达阈值伤害时，`any(harmful)` 把整个案例判 harmful，掩盖另一臂的可靠增益。

补丁（仅改 classify_effects，另加 RULE_VERSION 标记；其余逐字保留）：

1. redundant 增加下界护栏：`ci_lo > -δ`（保留跨零要求——这是膜蛋白 pooled_residue=inconclusive、蛋白 seed20261205 pooled_residue=inconclusive 等既有裁决不变的必要条件；全正但低于δ的区间仍按原设计判 inconclusive）。
2. complement 收紧：`ci_lo ≥ δ`（δ>0 时蕴含 ci_lo>0；δ=0 时行为与原规则一致）。
3. 新增 `mixed`：某臂 `delta≥δ 且 ci_lo≥δ`（达阈值增益）且另一臂 `delta≤-δ 且 ci_hi<0`（达阈值伤害）时优先于 harmful。仅符号级增益（ci_lo<δ）不推翻 harmful——这保证原正式单测的 harmful 合成案例不变。

### 裁决回归（85 条记录在案标签，fixtures/recorded_verdicts.json，含来源路径）

- RNA=complement(δ=0.02)、蛋白=redundant(δ=0.005)、膜蛋白 per_protein=redundant / pooled_residue=inconclusive(δ=0.01)：**全部不变**。
- SFCA_BENCHMARK、两份 case_studies、两份 consolidated、蛋白/膜蛋白逐 seed threshold_sensitivity、膜蛋白 verification、CASP12 harmful、蛋白 early-stop harmful：全部不变。
- **唯一变化（bug 的直接实例，必须上报）**：CASP13 外部队列（n=12）pooled_residue 在 δ=0.005/0.006 的旧标签 redundant → inconclusive。其 CI 下界 -0.0143/-0.0130 ≤ -δ，正是反例 [-0.02,0.001] 的同构情形；任何满足反例要求的修复都必然改变这两条次级标签。CASP13 per_protein（inconclusive）与 CASP12（harmful）不变；头条裁决不依赖该标签。注意：原 results.json 未存 threshold_sensitivity，verify_protein_ss_audit.py 重跑不会报 "threshold sensitivity differs"，只是新 verification 输出标签更新。

## 2. 跨 seed 包络 CI 重算工具（recompute_cross_seed_paired_ci.py）

旧 consolidated 的 ci95 = 逐 seed CI 的 min(下界)/max(上界) 包络，不是任何单一估计目标的置信区间。工具只读入逐 seed results.json，先用**原实现**（protein_ss_audit / membrane_topology_audit 的 paired_bootstrap、pooled_paired_bootstrap，seed=run["seed"]，draws=10000）逐 seed 回读验证 delta/ci95（1e-12），再按实体配对重算两种口径（draws=10000，bootstrap_seed=20261207，rng 种子序列 [seed, metric, contrast, caliber] 保证确定性）：

- **entity_mean_then_bootstrap（主口径）**：每实体先跨 seed 平均，再对实体重采样。per_protein 用逐实体指标差；蛋白 pooled_residue 用逐实体残基贡献 (correct_aligned-correct_control)/total_seed；膜蛋白 pooled_residue 用逐实体 seed 平均混淆计数，在每次重采样内按原 metrics_from_confusion 重算 pooled macro-F1。
- **pooled_then_bootstrap（次口径）**：先把 (实体,seed) 对 pooled，再对对重采样。把 seed 重复当独立，跨 seed 相关时反保守，只作并列报告。膜蛋白 pooled macro-F1 非线性：主口径点估计=seed平均计数后的 macro-F1 差，次口径点估计=全部实体-seed计数求和后的 macro-F1 差，二者一般都≠逐seed pooled delta 的均值（已在 notes 与测试中显式声明）。

安全机制：输入 sha256 计算前后双重校验（不一致即 abort）；实体 id 集、逐实体 n、truth 跨 seed/跨臂一致性校验；回读失败即 READBACK_VERIFICATION_FAILED 退出且不写输出；不写任何输入文件。

### 真实数据结果（outputs/，独立验证 outputs/recheck_verification.json verified=true）

- 蛋白 509 实体×3 seed：主口径 CI 显著窄于包络（per_protein/no_moment [-0.000234, 0.000668] vs 包络 [-0.000631, 0.001013]）；联合裁决 per_protein=redundant、pooled_residue=redundant，与正式裁决一致。
- 膜蛋白 458 实体×3 seed：主口径 per_protein=redundant、pooled_residue=inconclusive，与正式裁决一致。
- 复现包络的联合裁决与记录的 consolidated 裁决逐一相等（强回读不变量）。
- 次口径个别单元格 inconclusive（不同估计目标+反保守重采样所致，非头条裁决）。

## 3. 预注册判据与停止条件

- 预注册判据：补丁合格 ⇔ 85 条回归中除上述 2 条 CASP13 次级标签外全部不变，且原正式单测对补丁模块全绿，且反例 [-0.02,0.001] 不判 redundant、混合效应不判 complement。重算合格 ⇔ 逐 seed 回读 1e-12 通过、输入 sha256 前后一致、主口径联合裁决与记录一致。
- 停止条件：任一回归标签意外变化 → 停止并上报，不得为凑不变而放宽反例要求；回读失败或实体/truth 不一致 → abort，不得静默跳过；远端只读，不得在远端写任何文件。
- 本轮未做：不改 summarize_protein_robustness.py / summarize_membrane_topology.py 的包络产出（正式文件）；是否以主口径 CI 替换包络作为正式报告口径，由父 agent/用户裁决。

## 4. 测试与运行（本地 CPU，全部通过）

解释器：/Users/liucunyu/anaconda3/bin/python3（3.13.5，numpy 2.1.3，pytest 8.3.4，torch 2.10.0 CPU）。系统 python3=3.9.6 无法运行原代码的 `str | None` 语法，勿用。

```bash
cd .gap_work/batch10_verdict_patch
PYTHONDONTWRITEBYTECODE=1 /Users/liucunyu/anaconda3/bin/python3 -m pytest -q -p no:cacheprovider \
  test_classify_effects_patch.py test_recompute_cross_seed_paired_ci.py ../test_scientific_feature_audit.py
# 32 passed（含原正式单测 3 项对补丁模块的运行）
PYTHONDONTWRITEBYTECODE=1 /Users/liucunyu/anaconda3/bin/python3 build_fixtures.py   # 重建回归fixture（85条）
PYTHONDONTWRITEBYTECODE=1 /Users/liucunyu/anaconda3/bin/python3 recompute_cross_seed_paired_ci.py \
  --task protein --runs ../../交接文档/records/protein_ss_audit_20261205/robustness_fixed11_seed2026120{5,6,7}/results.json \
  --out outputs/protein_cross_seed_paired_ci.json --bootstrap-seed 20261207 --draws 10000
PYTHONDONTWRITEBYTECODE=1 /Users/liucunyu/anaconda3/bin/python3 recompute_cross_seed_paired_ci.py \
  --task membrane --runs data/membrane_seed2026120{5,6,7}.results.json \
  --out outputs/membrane_cross_seed_paired_ci.json --bootstrap-seed 20261207 --draws 10000
PYTHONDONTWRITEBYTECODE=1 /Users/liucunyu/anaconda3/bin/python3 verify_recheck_outputs.py  # verified=true
```

资源：纯 CPU；测试 ~3s；蛋白重算 ~10s；膜蛋白重算 ~60s（10000 draws×非线性 macro-F1 循环）；内存 <2GB。无 GPU、无训练。

## 5. 父 agent 整合到远端的精确命令

远端：ssh -o BatchMode=yes -p 29874 root@px2-jcy.matpool.com，仓库 /home/rna_jev_prior_integration，
解释器 /root/miniconda3/envs/lucaone_cu128/bin/python（3.10.22，verify_all.sh 的默认 PY）。
已验证：远端 tools/scientific_feature_audit.py 与本地原件 sha256 相同（9178447c…），patch 可干净应用（本地 patch -p1 干跑+实跑均通过，结果与已测试补丁模块逐字节一致）。

```bash
# (1) 上传（本地执行；scp 走同一端口）
scp -P 29874 .gap_work/batch10_verdict_patch/classify_effects.patch root@px2-jcy.matpool.com:/tmp/classify_effects.patch
scp -P 29874 -r .gap_work/batch10_verdict_patch root@px2-jcy.matpool.com:/tmp/batch10_verdict_patch

# (2) 远端应用补丁（仅工作区，不 commit/push）
ssh -o BatchMode=yes -p 29874 root@px2-jcy.matpool.com '
  set -e
  cd /home/rna_jev_prior_integration
  git apply --check /tmp/classify_effects.patch
  git apply /tmp/classify_effects.patch
  mkdir -p tools/batch10_verdict_patch
  cp /tmp/batch10_verdict_patch/recompute_cross_seed_paired_ci.py tools/
  cp /tmp/batch10_verdict_patch/{conftest.py,test_classify_effects_patch.py,test_recompute_cross_seed_paired_ci.py,verify_recheck_outputs.py,build_fixtures.py} tools/batch10_verdict_patch/
  cp -r /tmp/batch10_verdict_patch/fixtures tools/batch10_verdict_patch/
'
# 注意：不要把 batch10 内的 scientific_feature_audit.py 副本复制到远端（正式文件已打补丁，避免影子副本）。

# (3) 远端测试（CPU 即可）
ssh -o BatchMode=yes -p 29874 root@px2-jcy.matpool.com '
  cd /home/rna_jev_prior_integration
  export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/tools"
  /root/miniconda3/envs/lucaone_cu128/bin/python -m pytest -q -p no:cacheprovider \
    tools/batch10_verdict_patch/test_classify_effects_patch.py \
    tools/batch10_verdict_patch/test_recompute_cross_seed_paired_ci.py \
    tools/test_scientific_feature_audit.py
'
# 预期 32 passed。fixture 回归自包含；test_original_formal_suite 加载 tools/test_scientific_feature_audit.py。

# (4) 远端真实数据重算（输出到新目录，不覆盖任何现有产物）
ssh -o BatchMode=yes -p 29874 root@px2-jcy.matpool.com '
  cd /home/rna_jev_prior_integration
  export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/tools"
  PY=/root/miniconda3/envs/lucaone_cu128/bin/python
  A=/teams/HoulabData_1788502323/liucunyu/foldnar
  O=$A/verdict_patch_recheck_20261207; mkdir -p $O
  $PY tools/recompute_cross_seed_paired_ci.py --task protein \
    --runs $A/protein_ss_audit_20261205/robustness_fixed11_seed2026120{5,6,7}/results.json \
    --out $O/protein_cross_seed_paired_ci.json --bootstrap-seed 20261207 --draws 10000
  $PY tools/recompute_cross_seed_paired_ci.py --task membrane \
    --runs $A/membrane_topology_audit_20261205/seed2026120{5,6,7}/results.json \
    --out $O/membrane_cross_seed_paired_ci.json --bootstrap-seed 20261207 --draws 10000
'
# verify_recheck_outputs.py 依赖本地 交接文档/records 布局，远端如需运行请先改 RECORDS 指向对应 consolidated 文件。
```

## 6. 文件清单

- scientific_feature_audit.py — 补丁后模块副本（本地测试用；远端以 classify_effects.patch 应用）
- classify_effects.patch — 对 tools/scientific_feature_audit.py 的最小 unified diff
- recompute_cross_seed_paired_ci.py — 独立重算工具
- verify_recheck_outputs.py — 输出的独立回读验证
- build_fixtures.py / fixtures/recorded_verdicts.json — 85 条回归 fixture 及生成器
- fixtures/original_scientific_feature_audit_pre_patch.py — 补丁前原件逐字冻结副本（测试对照用）
- test_classify_effects_patch.py / test_recompute_cross_seed_paired_ci.py / conftest.py
- data/membrane_seed2026120{5,6,7}.results.json — 远端只读副本（sha256 与远端逐一相同）
- outputs/{protein,membrane}_cross_seed_paired_ci.json、recheck_verification.json、运行日志