# batch10_frozen_transfer — 诊断性冻结强头外部转移（预注册）

日期：2026-12-07。状态：代码+测试+本地真实 CPU 诊断运行已完成；远端 GPU bf16 复算待父 agent 整合。

## 背景与动机
- `family_supervised_heads_20261204/resnet_seed0/development_gate.json`：passed=false。
  aligned−no_energy delta=−0.004036，ci95=[−0.007813, −0.0000217]；aligned−shuffled delta=+0.007226，ci95=[+0.001948, +0.012826]（未达 0.02）。
- 官方 `score_temporal_frozen.py` 因此拒绝外部解盲。本工具做**明确标记的诊断性冻结转移**，不是 gate，绝不改写 gate 或 frozen_predictions。

## 复用实现（未重写）
- `train_family_resnet_energy.EnergyHead/ARMS/TRIAL`；`predict_temporal_neural.decode/save`；
  `score_temporal_frozen.summarize`；`evaluate_family_resnet_energy.paired_result`（10000 次整组配对 bootstrap，seed 20261206）；
  `family_motif_probe.position_features/BPfoldEnergyTable`；`family_embedding_motif_probe.read_embeddings`。
- 本地 CPU 镜像下 `_compat.py` 仅为不可用的 import-time 依赖（xens2_ensemble_sweep、extract_rinalmo_embeddings）安装一经调用即报错的占位模块，并写入 manifest.import_stubs；远端真实模块正常导入，无占位。

## 预注册判据（诊断沿用注册规则，仅作描述）
- 主面板 primary、参考 pairs；group-mean exact-pair F1（坐标观测掩码内）；双空 F1=1。
- 诊断规则：aligned−no_energy 与 aligned−shuffled 的点估计均 ≥0.02 且各自配对 95% CI 下界 >0 → diagnostic_rule_met=true。
- 无论结果如何，输出 status 恒为 `diagnostic_frozen_transfer_not_a_gate`；gate passed=false 时必须显式 `--diagnostic-failed-dev-gate`，否则拒绝运行。
- 覆盖分母：sensitivity 86 序列（primary 46 ⊆ sensitivity）；三臂与 6 个基线（full_readout_embedding/aligned/shuffled、contrafold_mea、eternafold_mea、mxfold2_trainsetab）逐一校验 method/inputs/覆盖。

## 停止条件
- gate 失败且未带诊断旗标 → 拒绝（不产生任何输出）。
- checkpoint trial/seed/arm/epoch 身份不符、convergence 非 all_arms_converged、覆盖或身份不符、primary⊄sensitivity、--out 非独立/非空 → 立即报错退出。
- 独立回读任一 check 失败 → 退出码 1，结果不得引用。
- 本诊断不触发任何训练；GPU 被占用时用 --device cpu（float32，manifest 如实记录 compute_dtype）。

## 资源
- 头各 ~3.3MB；冻结嵌入 shard 25.5MB；86 序列（最长 833）。GPU bf16 推理 <2 分钟、<1GB 显存；本地 CPU float32 实测 ~68 秒（torch 2.10.0，OMP 4 线程）。

## 本地真实运行结果（CPU float32，诊断级，非注册 bf16 路径）
- primary/pairs group-mean：no_energy 0.6391，aligned 0.6246，shuffled 0.6446；micro：0.7153/0.7096/0.7189。
- aligned−no_energy=−0.01453 [−0.03505, +0.00162]；aligned−shuffled=−0.01995 [−0.04677, −0.0000160]。
- sensitivity/pairs：−0.01081 [−0.02108, −0.00214] 与 −0.00360 [−0.01862, +0.00953]。
- 四个 panel×reference 组合 diagnostic_rule_met 均为 false（真实负结果，与内部 gate 失败方向一致）。
- 绝对比较（primary/pairs group-mean）：contrafold_mea 0.6840，eternafold_mea 0.6984，mxfold2_trainsetab 0.7051，full_readout_aligned 0.5433，full_readout_embedding 0.4454，full_readout_shuffled 0.4565。
- 独立回读：38/38 checks verified（local_run/independent_readback.json）。

## 文件
- `diagnose_frozen_transfer.py`、`readback_frozen_transfer.py`、`_compat.py`、`test_diagnose_frozen_transfer.py`
- `remote_mirror/`（只读下载的 rnajepa 源码子集+key.energy）、`data_mirror/`（只读下载的头/面板/基线）
- `local_run/`（真实 CPU 诊断输出）、`local_run.log`

## 测试命令与结果
```
PYTHONDONTWRITEBYTECODE=1 /Users/liucunyu/anaconda3/bin/python3.13 -m pytest \
  .gap_work/batch10_frozen_transfer/test_diagnose_frozen_transfer.py -q
# 10 passed（预测身份/覆盖分母/掩码/双空F1/配对CI/拒绝误用/回读防篡改等）
```

## 父 agent 远端整合精确命令
```bash
R="root@px2-jcy.matpool.com"; F=/teams/HoulabData_1788502323/liucunyu/foldnar
ssh -p 29874 $R 'mkdir -p /home/rna_jev_prior_integration/tools/batch10_frozen_transfer'
scp -P 29874 .gap_work/batch10_frozen_transfer/{diagnose_frozen_transfer.py,readback_frozen_transfer.py,_compat.py,test_diagnose_frozen_transfer.py} \
  $R:/home/rna_jev_prior_integration/tools/batch10_frozen_transfer/
ssh -p 29874 $R 'cd /home/rna_jev_prior_integration && \
  export PYTHONPATH=/home/rna_jev_xens2_dualview_round56:/home/rna_jev_xens2_dualview_round56/src:/home/rna_jev_xens2_dualview_round56/tools PYTHONDONTWRITEBYTECODE=1 && \
  PY=/root/miniconda3/envs/lucaone_cu128/bin/python && \
  $PY -m pytest tools/batch10_frozen_transfer/test_diagnose_frozen_transfer.py -q && \
  $PY tools/batch10_frozen_transfer/diagnose_frozen_transfer.py \
    --panel-root '$F'/temporal_pdb_locked_20261204 \
    --predictions-root '$F'/temporal_pdb_locked_20261204/frozen_predictions \
    --heads-root '$F'/family_supervised_heads_20261204 \
    --seed 0 --device cuda --out '$F'/diagnostic_frozen_transfer_20261207 \
    --diagnostic-failed-dev-gate && \
  $PY tools/batch10_frozen_transfer/readback_frozen_transfer.py \
    --run-dir '$F'/diagnostic_frozen_transfer_20261207 \
    --panel-root '$F'/temporal_pdb_locked_20261204 \
    --predictions-root '$F'/temporal_pdb_locked_20261204/frozen_predictions \
    --heads-root '$F'/family_supervised_heads_20261204 --seed 0'
```
GPU 被占用时改 `--device cpu`（输出 manifest 会记录 float32）。远端运行不修改 panel/gate/frozen_predictions；唯一新目录为 diagnostic_frozen_transfer_20261207。