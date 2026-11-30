import pytest

from tools import verify_scientific_story_ledger as ledger


def test_relative_markdown_links():
    assert ledger.verify_links() == []


def test_scientific_narrative_guards():
    assert ledger.verify_narrative_guards() == []


def test_json_pointer_and_residual_arithmetic():
    document = {"groups": {"true_all": {"nonpositive_score_margin": 101164, "positive_weight_mea_competition": 1739}}}
    group = ledger.pointer(document, "groups/true_all")
    ratio = group["nonpositive_score_margin"] / (group["nonpositive_score_margin"] + group["positive_weight_mea_competition"])
    assert ratio == pytest.approx(0.9831005898759025)
    assert 247013 - 144110 == 101164 + 1739


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_frozen_json_numeric_provenance():
    assert ledger.verify_numbers() == []


def test_crossover_claim_separation_guard():
    text = ledger.DOC.read_text()
    assert "crossover 直接支持①，但不支持②" in text
    assert "上下文有因果作用”与“真实 ensemble 一致有益”是不同命题" in text
    assert "没有最终 hash-verified 四臂评估可填入" in text


def test_structrfm_official_raw_scope_and_arithmetic():
    text = ledger.DOC.read_text()
    assert "不是我们的候选正向性能，也不是 clean SOTA" in text
    assert "PROJECT_RAW_GT_ONLY_NON_DECONTAMINATED" in text
    micro = 2 * 73864 / (2 * 73864 + 62616 + 61320)
    assert micro == pytest.approx(0.5437893868896873)


def test_official_reference_absolute_gap_arithmetic():
    xens2 = 0.48901660903024696
    assert 0.7745179151021447 - xens2 == pytest.approx(0.2855013060718978)
    assert 0.629675588219163 - xens2 == pytest.approx(0.14065897918891607)
    assert 0.6339521964768657 - xens2 == pytest.approx(0.14493558744661877)
    text = ledger.DOC.read_text()
    assert "这不是相对百分比，也不是我们的候选提升" in text
    assert "official release 与项目 replay 是不同 prediction identity" in text
    assert "0.19321803153859785" not in text
    assert "0.15297454451260917" not in text


def test_bpfold_protocol_and_official_panel_provenance():
    text = ledger.DOC.read_text()
    assert "e7ff4e76fe078178ab41d2052349627317b5a3e3" in text
    assert "DERIVED_FROM_BPFOLD_PREDICTIONS" in text
    assert "4924e3512e89fd965233a1a14b327c3d87e6c583764b7682c2d293b1454159e4" in text
    assert "106 条" in text and "5,282 条" in text
    assert "0.9617 仅循环审计不得排名" in text
    assert "bprna_new_official_reference_5388_prediction_registry.json" in text


def test_bpfold_sota_and_circular_exclusion_contract():
    text = ledger.DOC.read_text()
    assert "19/19 派生标签资产" in text
    assert "28/28 official-reference scored rows 均不含 0.9617" in text
    assert "旧差距禁止回写" in text
    for value in ledger.OBSOLETE_RAW_GAP_VALUES:
        assert value not in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_bpfold_official_registry_contract():
    assert ledger.verify_bpfold_official_contract() == []


def test_archiveii_official_values_ci_and_full_coverage_boundary():
    text = ledger.DOC.read_text()
    assert "0.8156522070450173" in text
    assert "0.8999331354520079" in text
    assert "0.8204522394549935" in text
    assert "+0.0511175356573565, +0.0619467954524887" in text
    assert "−0.0012121956293115, +0.0078699689970171" in text
    assert "RiNALMo-ft 的对应 CI **跨 0**" in text
    assert "CI 只属于 macro-F1 差值" in text
    assert "UNCHECKED_NO_FULL_COVERAGE_SINGLE_PREDICTOR" in text
    assert "19 个有部分预测的身份均为 2,544/3,966" in text
    assert "PARTIAL_COVERAGE_NOT_RANKED" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_archiveii_official_artifact_contract():
    assert ledger.verify_archiveii_official_contract() == []


def test_pdb_rebuild_overlap_and_rfam_temporal_boundaries():
    text = ledger.DOC.read_text()
    assert "105bb55d2e959e587c85d3de7607fdc3c14c5c73" in text
    assert "62 条重建、91 条 UNCHECKED" in text
    assert "58 true / 4 false" in text
    assert "4 条 DSSR scheme 修复" in text
    assert "旧 58/95 与 56/2 不再是当前值" in text
    assert "PDB62 仍不得排名" in text
    assert "ref_pdb_ts_hard` 28/28" in text
    assert "TS-hard 与 TS1/TS3 不序列不相交" in text
    assert "Rfam 14.9 exact=**43**" in text
    assert "TEMPORAL_FIRST_RELEASE_UNCHECKED" in text
    assert "COMPARATIVE_INFERRED" in text
    assert "AUDIT_ONLY_NO_MODEL_SELECTION" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_pdb_rfam_artifact_contract():
    assert ledger.verify_pdb_rfam_contract() == []


def test_incident_recovery_and_step10000_validation_status():
    text = ledger.DOC.read_text()
    assert "442636dd660f93f1d39156ca9bbdbd107ecdbf42" in text
    assert "OSError: [Errno 122] Disk quota exceeded" in text
    assert "step=9500" in text
    assert "step=10000 validation 已完成" in text
    assert "0.4183340173506429" in text
    assert "stop=false" in text
    assert "completed_arms=[]" in text
    assert "evaluation=null" in text
    assert "四臂未收敛，当前无 margin 科学结论" in text
    assert "/home/foldnar_incident_checkpoints" in text
    assert "不得宣称最终镜像完成" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_incident_recovery_artifact_contract():
    assert ledger.verify_incident_recovery_contract() == []


def test_second_scheduler_quota_incident_and_final_head():
    text = ledger.DOC.read_text()
    assert "aa9f1c4a92e92d70841e33cec455734f160075c4" in text
    assert "第二次独立的 scheduler 状态写盘事故" in text
    assert "4077848` 已退出，matched `4077864` 仍存活" in text
    assert "recovery_takeover_status.json" in text
    assert "旧 teams lock/PID/state/events 仅作事故证据" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_takeover_artifact_contract():
    assert ledger.verify_takeover_contract() == []


def test_takeover_lock_pid_adoption_and_local_storage():
    text = ledger.DOC.read_text()
    assert "scheduler PID **4111890**" in text
    assert "PID **4077864**" in text
    assert "process_start_ticks=1329819713" in text
    assert "recovery_scheduler.pid` 内容为 `4111890\\n`" in text
    assert "fd 3 持有 `/home/foldnar_incident_scheduler/recovery_scheduler.lock`" in text
    assert "adopt 原进程而非重复训练" in text
    assert "recovery_code_commit=a61a6ea8e52f72fa129387b74cb28b3af8bc64ff" in text
    assert "teams 写入仅限合法终态后的最终小证据镜像" in text
    assert "当前评估未开始、目录尚未创建" in text


def test_takeover_best15000_remains_nonterminal_and_no_conclusion():
    text = ledger.DOC.read_text()
    assert "train step=15500" in text
    assert "15500 validation pending" in text
    assert "step=15000、validation_loss=0.3896151208942566" in text
    assert "best_step=15000" in text
    assert "bad_evaluations=0" in text
    assert "save_best=true" in text
    assert "stop=false" in text
    assert "best.pt` 存在" in text
    assert "completed_arms=[]" in text
    assert "四臂未收敛，当前无 margin 科学结论" in text


def test_ts0_projected_values_and_official_coverage_boundary():
    text = ledger.DOC.read_text()
    assert "8a2008a4cda3c43b3000f25151b80408b0bdb110" in text
    assert "0.8032405714870655" in text
    assert "0.7568974968024850" in text
    assert "−0.0674523877056411, −0.0435507990639508" in text
    assert "a8b1089a67a84665c49f0c228064693a53548590" in text
    assert "0.6812363564199246" in text
    assert "现有 **7 个全覆盖身份**" in text
    assert "1302/1305" in text
    assert "旧零全覆盖" in text
    assert "homology-only=575" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_ts0_artifact_contract():
    assert ledger.verify_ts0_contract() == []


def test_testsetb_exposure_and_official_coverage_boundary():
    text = ledger.DOC.read_text()
    assert "0.8403202122116432" in text
    assert "0.8670430033503144" in text
    assert "+0.0169091444489763, +0.0452470510286115" in text
    assert "TR0 精确序列暴露 247/428" in text
    assert "EXACT_TRAIN_OVERLAP_PRESENT_NOT_INDEPENDENT" in text
    assert "不可独立排名" in text
    assert "7342f26303d3acc8d61f395c040534242d0f7895" in text
    assert "0.6468595682161368" in text
    assert "现有 **7 个全覆盖身份**" in text
    assert "429/430" in text
    assert "原 20 个 projected 身份指标经独立验证保持不变" in text
    assert "homology-only=140" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_testsetb_artifact_contract():
    assert ledger.verify_testsetb_contract() == []


def test_full_recovery_preserves_projected_history_and_exposure():
    text = ledger.DOC.read_text()
    assert "Full 覆盖恢复联合不变量" in text
    assert "projected 原值/CI/暴露不变" in text
    assert "旧零覆盖仅历史" in text
    assert "当前若保留 CI 字段也必须一致" in text
    assert "RNAstructure 在 full1305 仍为 1302、full430 仍为 429" in text
    assert text.count("official full coverage=0") == 2


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_projected_recovery_history_artifact_contract():
    assert ledger.verify_projected_recovery_history() == []


def test_rfam_family_release_counts_and_sequence_distinction():
    text = ledger.DOC.read_text()
    assert "105bb55d2e959e587c85d3de7607fdc3c14c5c73" in text
    assert "11,186 条 `UNIQUE_FAMILY_EXACT_SEQUENCE_REGION_SEED`" in text
    assert "family first-release **14.10=166、15.0=99**" in text
    assert "14.9_OR_EARLIER=10,921、UNCHECKED=40" in text
    assert "family release≠sequence release" in text
    assert "PROPOSED_ONLY_NOT_REGISTERED" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_rfam_release_artifact_contract():
    assert ledger.verify_rfam_release_contract() == []


def test_rfam_temporal_novelty_strata_and_exposure_columns():
    text = ledger.DOC.read_text()
    assert "269 条 `NOVEL_SEQUENCE_RELEASE_SUPPORTED`" in text
    assert "43 条 `NOT_NOVEL_PRE14_9_SEQUENCE`" in text
    assert "12 条 `NOT_INDEPENDENT_TR1C_EXACT`" in text
    assert "2 条 `NOT_INDEPENDENT_CROSS_PANEL_EXACT`" in text
    assert "110 条 `UNCHECKED`" in text
    assert "原始 TR1c exact overlap 为 **33**" in text
    assert "33 与 12 是不同字段" in text
    assert "不能称全 temporal 独立" in text


def test_rfam_sequence_release_and_novelty_conservation():
    text = ledger.DOC.read_text()
    assert "14.9_OR_EARLIER=43、15.0=278、UNCHECKED=115" in text
    assert "33 个 raw TR1c exact 扣除 pre14.9 后为 12 个独立排除 ID" in text
    assert "五类互斥并守恒 436" in text
    assert "早期报告的“所有 first-release UNCHECKED”" in text
    assert "不能称全 temporal 独立" in text


def test_archiveii_full_recovery_overall_and_strongest_single():
    text = ledger.DOC.read_text()
    assert "fcfbf91e0d66592254b53e8133ae96e6376f66b6" in text
    assert "full3966 现有 **9 个全覆盖身份**" in text
    assert "0.7974584107660678" in text
    assert "0.7023050285738565" in text
    assert "mxfold2/archiveii_official_reference_3966/cpu_recovery_v1" in text
    assert "DESCRIPTIVE_FROZEN_PROTOCOL_AUDIT_ONLY_NOT_MODEL_SELECTION" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_archiveii_full_recovery_artifact_contract():
    assert ledger.verify_archiveii_full_recovery_contract() == []


def test_archiveii_full_xens2_vienna_and_maxexpect_boundaries():
    text = ledger.DOC.read_text()
    assert "UNCHECKED_XENS2_NOT_FULL_COVERAGE" in text
    assert "原 xens2 clean 身份仍为 **2544/3966**" in text
    assert "composite 为 **3950/3966**" in text
    assert "Vienna 真实 clean 记录级预测后已 full" in text
    assert "早期 clean=0 的状态仅属恢复前历史" in text
    assert "MaxExpect 已补齐 **1422/1422**" in text
    assert "3966/3966" in text
    assert "missing=0" in text


def test_archiveii_clean_full_consistency_contract():
    text = ledger.DOC.read_text()
    assert "ArchiveII clean/full 联合不变量" in text
    assert "base full=1 与当前 full=9" in text
    assert "三者的 metrics、相对 xens2 delta 和 paired macro CI 均与 base 一致" in text
    assert "full 新增不得回写 clean 或 base 历史" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_archiveii_clean_full_consistency_artifact_contract():
    assert ledger.verify_archiveii_clean_full_consistency() == []


def test_matched_natural_convergence_states_and_no_structural_claim():
    text = ledger.DOC.read_text()
    assert "9cc035be714ce0487593ce042aaee259d5a6cd7d" in text
    assert "step=19000" in text
    assert "step=16500、validation_loss=0.35262170191251785" in text
    assert "bad_evaluations=5" in text
    assert "best_convergence` 为同一 best/loss、**bad_evaluations=0**" in text
    assert "additional_evaluation_started=false" in text
    assert "independent_context 继续训练" in text
    assert "四臂独立结构评估仍未开始" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_matched_convergence_artifact_contract():
    assert ledger.verify_matched_convergence_contract() == []


def test_destroy_convergence_record():
    text = ledger.DOC.read_text()
    assert "PASS_DESTROY_NATURAL_CONVERGENCE_15000" in text
    assert "step=15000" in text
    assert "best=**12500**" in text
    assert "0.3995759222122996" in text
    assert "destroy_converged_15000_audit.json" in text


def test_matched_ledger_and_best_resume_integrity():
    text = ledger.DOC.read_text()
    assert "train/batch/compute 各 **19,000** 行" in text
    assert "validation **38** 行" in text
    assert "duplicates=0" in text and "missing=0" in text
    assert "record_order_consistent=true" in text
    assert "restored_best_eligible" in text
    assert "best_resume_tensor_identity_match=true" in text
    assert "5a9167ff1d26327c38900ec6e248fd752b8520eac7dc91d1a253afcb3735f1a6" in text
    assert "acec9e6f3bc025597fef673422ab2b1d4081587ba7a5172b3494ce9c05e42ad0" in text


def test_ensemble_audit_time_status_and_four_arm_conclusion_gate():
    text = ledger.DOC.read_text()
    assert "step=10000、validation_loss=0.40810874768920063" in text
    assert "审计时历史状态" in text
    assert "ensemble 在 **step=19000**" in text
    assert "best validation loss=**0.3766131074069069**" in text
    assert "当前三臂已收敛，independent_context 继续训练" in text
    assert "evaluation=null" in text
    assert "validation margin 不可直接比较为结构优劣" in text
    assert "独立结构评估仍未开始" in text


def test_archiveii_xens2_memory_wait_is_historical_not_current():
    text = ledger.DOC.read_text()
    assert "external peak delta 为 **10,465 MiB**" in text
    assert "required_free_mib=17746" in text
    assert "free_mib=15988" in text
    assert "15988<17746" in text
    assert "4131240" in text
    assert "WAITING_PRODUCTION" in text
    assert "production_started=false" in text
    assert "该快照只证明当时未越过资源门" in text


def test_archiveii_xens2_live_completion_remains_partial_coverage():
    text = ledger.DOC.read_text()
    assert "COMPLETE_WITH_PROTOCOL_BLOCKS" in text
    assert "1406 pass + 16" in text
    assert "2544+1406=3950/3966" in text
    assert "BLOCKED_PROTOCOL_LENGTH_GT1024" in text
    assert "dd776f0be7f8470f37e57e939179088b14acf4f7369cb67f837c9534ffa5adf1" in text
    assert "恢复完成与面板排名资格必须分开" in text
    assert "PARTIAL_COVERAGE_NOT_RANKED" in text


def test_label_quality_soft_review_and_zero_deletion():
    text = ledger.DOC.read_text()
    assert 33421 + 9143 + 95181 + 10540 == 148285
    assert "TR1c `DATABASE` 与 CHANRG `COMPARATIVE_INFERRED` 均不能称为实验真值" in text
    assert "95,052 条 noncanonical" in text
    assert "10,250 条 short-span" in text
    assert "硬冲突记录=0" in text
    assert "实际删除=0" in text
    assert "不自动删除" in text


@pytest.mark.skipif(any(not repo.exists() for repo, _ in ledger.SOURCE_COMMITS.values()), reason="host-specific source repositories are unavailable")
def test_source_commit_identity():
    assert ledger.verify_source_commits() == []


def test_pretrain_exposure_conservation_and_sota_limits():
    text = ledger.DOC.read_text()
    assert 7978 + 539 + 626 == 9143
    assert 5381 + 7 == 5388
    assert "EXACT=7,978 / HOMOLOGY=539 / NOT_DETECTED_UNKNOWN=626" in text
    assert "bpRNA-new EXACT=5,381/5,388" in text
    assert "完整官方预训练语料仍 `UNCHECKED`" in text
    assert "不再作为排名否决或主线阻塞" in text
    assert "下游去重、标签协议一致、覆盖率完整后正常排序" in text
    assert "剩余 7 条均为 HOMOLOGY" in text


def test_next_page_exposure_strata_and_margin_pending():
    text = ledger.DOC.read_text()
    assert "不再把无监督预训练暴露作为 SOTA 否决门" in text
    assert "margin 双训练未完成" in text
    assert "/home/rna_jev_margin_evaluator" in text
    assert "536b79e450c1ad18b67e06cb39ecb3730546221b" in text
    assert "不得干扰 GPU 或改原 16 门" in text
    assert "margin 仍无结论" in text
    assert "本节只约束后续内容，不修改 PPT" in text


def test_obsolete_margin_evaluator_is_not_current():
    text = ledger.DOC.read_text()
    assert ledger.OBSOLETE_MARGIN_EVALUATOR_COMMIT not in text
    assert ledger.SOURCE_COMMITS["independent margin evaluator"][1] == "536b79e450c1ad18b67e06cb39ecb3730546221b"
    assert "current independent margin evaluator" in text


def test_model_dev_v3_registration_and_conservation():
    text = ledger.DOC.read_text()
    assert "302b70a228d77b0f1847489c93ead402e33510b5" in text
    assert "PASS_THREE_ROUNDS" in text
    assert 206588 + 19528 + 20897 == 247013
    assert "206,588 / 19,528 / 20,897" in text
    assert "NOT_COMPUTED_BY_REGISTRY_BUILD" in text


def test_v3_exposure_roles_and_original_16_gates():
    text = ledger.DOC.read_text()
    assert "EXACT sensitivity-only，HOMOLOGY/UNKNOWN diagnostic-only，原16门不变" in text
    assert "PREREGISTERED_SENSITIVITY_ONLY" in text
    assert "gate_use=FORBIDDEN" in text
    assert "original_16_gates_modified=false" in text
    assert "n_gates=16 / n_failed_gates=12" in text


@pytest.mark.skipif(any(not repo.exists() for repo, _ in ledger.SOURCE_COMMITS.values()), reason="host-specific source repositories are unavailable")
def test_evaluator_model_dev_v3_contract():
    assert ledger.verify_evaluator_v3_contract() == []


def test_linearpartition_recall_and_gec_boundary():
    assert 53 / 73 == pytest.approx(0.726027397260274)
    assert 8 / 73 == pytest.approx(0.1095890410958904)
    text = ledger.DOC.read_text()
    assert "长序列只有 baseline 回答，GEC unsupported" in text
    assert "HOLDOUT_DESCRIPTIVE_ONLY_NOT_FOR_MODEL_SELECTION" in text
    assert "candidate recall 不是最终结构准确率" in text
    assert "\n+- **" not in text


def test_margin_final_four_arm_fail_verdict_record():
    text = ledger.DOC.read_text()
    assert "FAIL_STRUCTURED_MARGIN_INDEPENDENT_EVAL" in text
    assert "16 门仅 5 过 / 11 失败" in text
    assert "independent stop13000/best10500" in text
    assert "0.44086666596810303" in text
    assert "0.1872216582" in text and "0.0677508894" in text
    assert "0.1442124810" in text and "0.0767818381" in text
    assert "-0.5033651775" in text and "-0.6134801576" in text
    assert "-0.5634904927" in text and "-0.5930509764" in text
    assert "precision 升、recall 崩塌" in text
    assert "不得启动 seeds 1/2" in text
    assert "本 FAIL 由结构门本身决定，与暴露分层无关" in text
    assert "2f2159b27702f5c290200313659724369a2dced303e868b49ce7f6eff94c2689" in text
    assert "592d3b15c2ab460efbc8e7f2e350986712696b8558e3c97f661d090857877380" in text
    assert "0db4f6691db6d89b8eccb47ff45c0ae6e0f9500d4b2dd8389b77bcf4787fe8da" in text
    assert "Source Han Sans/Serif SC" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_margin_final_verdict_artifact_contract():
    assert ledger.verify_margin_final_verdict_contract() == []


def test_official_gap_decomposition_record():
    text = ledger.DOC.read_text()
    assert "recall 缺口（0.4254）而非 precision（0.1434）" in text
    assert "孤立对 0.2668 vs 0.7451" in text
    assert "GU wobble 0.2760 vs 0.7562" in text
    assert "四问全过" in text
    assert "bacf6fd" in text
    assert "先验整合候选尚未实现/训练，无任何正结果宣称" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_official_gap_decomposition_artifact_contract():
    assert ledger.verify_official_gap_decomposition_contract() == []


def test_thermo_prior_signal_record():
    text = ledger.DOC.read_text()
    assert "纯热力学系统（Vienna MEA/MFE、CONTRAfold）的孤立对/wobble recall≈0.60" in text
    assert "BPfold replay（神经+先验混合）在每一分层都严格优于纯神经与纯热力学" in text
    assert "60e59a8" in text
    assert "xens2 在所有分层均低于纯 Vienna MEA" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_thermo_prior_signal_artifact_contract():
    assert ledger.verify_thermo_prior_signal_contract() == []


def test_label_shift_and_prior_sweep_record():
    text = ledger.DOC.read_text()
    assert "106/5388（2%）" in text
    assert "xens2 项目标签 F1 0.5531 → 官方 0.4890" in text
    assert "BPfold replay 0.7370 → 0.7745" in text
    assert "否定“先验强度失配”假设" in text
    assert "Δ=**-0.0859**" in text
    assert "[-0.1006,-0.0929]" in text
    assert "精确不相交" in text
    assert "内部负结果，不作正结果交付" in text


@pytest.mark.skipif(ledger.missing_sources(), reason="host-specific frozen artifacts are unavailable")
def test_label_shift_and_prior_sweep_artifact_contract():
    assert ledger.verify_label_shift_and_prior_sweep_contract() == []


def test_training_data_contrast_record():
    text = ledger.DOC.read_text()
    assert "tr1c 训练的单 plana（s0，42,564 行）micro-F1 **0.4199**" in text
    assert "tr0 训练的单 plana（s1，10,682 行）**0.3400**" in text
    assert "“官方 tr0 训练修复标签错配”假设被否定" in text
    assert "MEA 解码杠杆" in text


def test_mea_decoder_refutation_record():
    text = ledger.DOC.read_text()
    assert "MEA 解码杠杆被否定" in text
    assert "micro-F1 **0.4874** vs nussinov **0.4890**" in text
    assert "[-0.0232,-0.0181]" in text
    assert "推理期杠杆（先验权重/MEA）均否定" in text
