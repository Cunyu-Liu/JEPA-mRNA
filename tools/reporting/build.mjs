import fs from 'node:fs/promises';
import zlib from 'node:zlib';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const root=path.resolve(process.env.RNA_JEV_WORKSPACE ?? process.cwd());
const dir=path.join(root,'.gap_work','meeting_20261203');
await fs.mkdir(dir,{recursive:true});
const evidence=path.join(root,'交接文档/records/2026-12-03_bprna_review');
const skill=process.env.PRESENTATIONS_SKILL;
const {importRuntimeModule}=await import(pathToFileURL(path.join(skill,'container_tools/runtime_helpers.mjs')));
const {Presentation,PresentationFile}=await importRuntimeModule('@oai/artifact-tool');
const util=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')));
const slots=await import(pathToFileURL(path.join(skill,'container_tools/native_layout_slots.mjs')));
const read=async f=>{let b=await fs.readFile(path.join(evidence,f));return JSON.parse((f.endsWith('.gz')?zlib.gunzipSync(b):b).toString());};
const rich=await read('family_embedding.json.gz');
const temporal=(await read('temporal_coordinates_and_groups.json')).coverage;
const pilot=await read('family_probe.json.gz');
const hold=await read('family_confirmation.json.gz');
let ens=null, family=null;
try {ens=(await read('ensemble_sweep.json')).official_panel_heldout;family=(await read('ensemble_family_effect.json')).equal_family;} catch(e){if(!process.argv.includes('--draft')) throw e;}
const p=Presentation.create({slideSize:{width:1280,height:720}});
const F='Microsoft YaHei';
p.theme.defaultFont=F;
const white='#FFFFFF',ink='#163044',dark='#133B4A',teal='#14677A',slate='#456173',pale='#EAF3F3',light='#F4F7F8',rust='#984821';
const master=p.masters.add('Research'); const content=p.layouts.add('Research content');content.setParentLayoutId(master.id);
const cover=p.layouts.add('Research cover');cover.setParentLayoutId(master.id);
const zero={fill:'none',width:0};
const style=(size, color=ink, bold=false, align='left')=>({typeface:F,fontSize:size+'pt',color,bold,alignment:align,verticalAlignment:'middle',lineSpacing:1.5,insets:{left:0,right:0,top:0,bottom:0},wrap:'square'});
const pos=(left,top,width,height)=>({left,top,width,height});
const slot=(layout,type,index,name,position,sty)=>slots.defineLayoutSlot(layout,{name,type,index,position,style:sty});
const CTitle=slot(cover,'title',1,'Title',pos(78,176,1124,108),style(40,white,true));
const CSub=slot(cover,'subtitle',2,'Subtitle',pos(80,313,1110,98),style(22,'#D6E9E9'));
const STitle=slot(content,'title',1,'Title',pos(62,41,1164,76),style(30,dark,true));
function tx(s,name,text,x,y,w,h,n=20,color=ink,bold=false,alignment='left'){
 const o=s.shapes.add({name,geometry:'textbox',position:pos(x,y,w,h),fill:'none',line:zero});o.text=text;o.text.style=style(n,color,bold,alignment);return o;
}
function rect(s,name,x,y,w,h,fill){return s.shapes.add({name,geometry:'rect',position:pos(x,y,w,h),fill,line:zero});}
function page(title){
 const s=p.slides.add({layout:'Research content'});s.background.fill=white;slots.fillLayoutSlot(s,STitle,title);rect(s,'Header rule',62,125,1156,2,'#D4E2E4');return s;
}
function notes(s,cues,sources){s.speakerNotes.text=util.makeSpeakerNotesParagraphs({cues,sources});}
function tab(s,vals,x,y,widths,rowH=49,fs=17,accentRow=-1){
 const w=widths.reduce((a,b)=>a+b,0);
 const t=s.tables.add({rows:vals.length,columns:vals[0].length,left:x,top:y,width:w,height:rowH*vals.length,columnWidths:widths,values:vals});
 t.styleOptions={headerRow:false,bandedRows:false,firstColumn:false};
 t.borders.assign({style:'solid',fill:'#D0DDDF',width:.65});
 for(let i=0;i<vals.length;i++){
  t.rows[i].height=rowH;
  for(let j=0;j<vals[0].length;j++){
   const cell=t.getCell(i,j);cell.fill=i===0?dark:i===accentRow?pale:i%2===0?light:white;
   cell.text.style={...style(fs,i===0?white:ink,i===0||i===accentRow,j>0?'center':'left'),verticalAlignment:'middle'};
  }
 }
 return t;
}
function line(s,title,body,at){
 tx(s,'Finding '+title,title,65,at,288,62,20,teal,true);
 tx(s,'Explanation '+title,body,357,at,848,75,20);
}
function foot(s,t){tx(s,'Interpretation',t,66,590,1148,92,17,slate);}
const f=n=>typeof n==='number'?n.toFixed(3):'待核对';
const delta=n=>typeof n==='number'?(n>=0?'+':'')+n.toFixed(3):'待核对';
const interval=v=>v?'['+v.ci95[0].toFixed(3)+', '+v.ci95[1].toFixed(3)+']':'待核对';
const pair=(v)=>delta(v.delta_macro)+'   '+interval(v);
const base='交接文档/records/2026-12-03_bprna_review/';
const lab='https://www.nature.com/articles/s41467-025-60048-1';
const ri='https://www.nature.com/articles/s41467-025-60872-5';
{
 const s=p.slides.add({layout:'Research cover'});s.background.fill=dark;
 rect(s,'Cover accent',80,142,94,5,'#80C4C4');slots.fillLayoutSlot(s,CTitle,'RNA 二级结构中的局部能量信号');
 slots.fillLayoutSlot(s,CSub,'RiNALMo-giga、xens2 与 BPfold 基序能量的家族隔离对照');
 tx(s,'Meeting date','RNA-JEV 课题组会     2026 年 12 月 4 日',80,548,1120,58,17,'#BED5D9');
 notes(s,['本报告讨论从序列预测分子内部的碱基配对。xens2 是既有集成，局部能量使用 BPfold 已公开的表。'],[lab,ri]);
}
{
 const s=page('为何换一类 RNA 后，配对更难预测');
 line(s,'预测对象','从一条 RNA 序列预测成对的核苷酸。新家族的茎和环可能与训练样本不同。',159);
 line(s,'现有模型','xens2 汇合两套微调 RiNALMo 的配对分数和一套冻结表征预测头，再求解嵌套结构。',280);
 line(s,'待检验原因','在配对类型和跨度相同的位置，内外邻近碱基的能量能否帮助识别真实配对？',403);
 foot(s,'配对 F1 同时惩罚漏配与错配。跨分子汇总计数得到 micro-F1；各分子先算 F1 再取均值得到 macro-F1。');
 notes(s,['现行解码约束包括单伙伴、非交叉、允许六种有向规范或摇摆配对，以及 j−i>3。'],[ri,lab,base+'ensemble_sweep.json']);
}
{
 const s=page('家族、序列和参考标签决定评测能回答什么');
 tab(s,[['数据','规模与划分','本次用途'],['TR1c','42,564 条数据库结构','用于训练与家族内外的对照'],['家族隔离子集','384 训练家族；192 与 154 开发家族','每家族一条；三组间无共同 80% 序列簇'],['VL0','196 条开发序列','在五个已有配置中选择集成'],['bpRNA-new 官方交集','5,388 / 5,401 条','固定历史面板，描述模型差距']],64,164,[235,417,502],60,16);
 foot(s,'旧 500 条验证序列中有 376 条与训练集同簇。可唯一映射家族的 291 条中，290 条的家族已进入训练。');
 notes(s,['TR1c 底层来源为 ref_plk 32,861 条与 bpseq 9,703 条。项目标准化序列在 TR1c、VL0 与官方交集之间两两没有精确重复。家族子集要求唯一家族标注。','bpRNA-new 额外 13 条含当前接口不支持的字母，评分面板不含这些记录。'],[base+'validation_unit_overlap.json',base+'family_probe.json.gz',base+'family_confirmation.json.gz']);
}
{
 const s=page('同一批序列上，参考标签和集成规模都会改变分数');
 tab(s,[['方法与身份','VL0 micro-F1','官方交集 micro-F1'],['历史 xens2（三个成员）','0.8792','0.4890'],['本次同卡三成员重放','0.8792',ens?ens.baseline.micro_f1.toFixed(4):'待核对'],['开发集选出的七成员集成','0.8861',ens?ens.selected.micro_f1.toFixed(4):'待核对'],['CONTRAfold（单方法）','—','0.6297'],['BPfold（作者发布预测）','—','0.6340'],['BPfold（项目六模型重放）','—','0.7745']],64,145,[579,273,302],51,16,3);
 const d=ens?('七成员比同卡三成员的 micro-F1 '+delta(ens.micro_f1_delta)+'。本次三成员与历史存档有 '+ens.historical_baseline_different_ids.length+' 条预测结构不同。'):'七成员已完成首次推理；正在核对同卡与历史存档的逐序列差异。';
 tx(s,'Family-weighted result',family?('按 '+family.n_families+' 个可映射家族等权，平均 F1 差 '+delta(family.macro_delta)+'，95% 区间 '+interval(family)+'。'):'家族等权口径正在核对。',66,508,1140,65,17,teal);
 foot(s,d+' 官方交集已多次查看。');
 notes(s,['VL0 的五个配置按 micro-F1 选优，其开发集区间受选择影响。官方比较同时保留当前运行环境和历史基线身份。','BPfold 的作者发布预测与项目六 checkpoint 重放属于不同系统。横线表示本表未比较该方法的 VL0。'],[base+'ensemble_sweep.json',base+'ensemble_family_effect.json',base+'label_agreement_and_reachability.json',lab]);
}
{
 const s=page('共同参考配对上，xens2 仍漏掉四成');
 tab(s,[['参考配对集合','配对数','历史 xens2 命中','BPfold 六模型命中'],['两份参考都收录','84,640','49,969（59.0%）','82,928（98.0%）'],['仅官方参考收录','43,020','5,251（12.2%）','26,602（61.8%）'],['仅项目旧参考收录','50,544','14,573（28.8%）','24,070（47.6%）']],64,160,[330,185,320,319],61,16,1);
 tx(s,'Ceiling numerator','127,582 / 127,660',66,433,490,66,33,teal,true);
 tx(s,'Ceiling meaning','官方参考中，现有解码约束理论上能同时保留的配对。实际评分与排序仍是需要解释的环节。',570,424,642,102,19);
 foot(s,'旧参考来自作者发布预测的投影，共同配对集合偏向 BPfold。上述分解定位差距；能量机制需要单独的对照。');
 notes(s,['只有 106/5,388 条完整参考结构相同。现行输出约束用精确动态规划核对，68 条序列共 78 对无法同时表示。','共同配对贡献两个系统 54,310 净命中差中的 32,959 对。'],[base+'label_agreement_and_reachability.json',base+'figure_label_agreement.pdf']);
}
{
 const s=page('把同一份能量放回原位置，再与置乱位置比较');
 line(s,'保持一致','三臂共用序列、参考结构、六种有向配对类型、六档跨度及精确解码。',150);
 line(s,'改变能量位置','分别不给能量、给出真实内外能量，或在同一分子、同一类型和跨度档内联合打乱两项能量。',248);
 line(s,'加入预训练表征','第二组对照固定 RiNALMo-giga，用训练残基拟合 16 个主成分。每对位置提供逐维乘积和绝对差。',362);
 foot(s,'训练损失为正例平均交叉熵和负例平均交叉熵各占一半，再加 0.0005‖w‖²。CUDA 优化至最大绝对梯度小于 0.0000001。');
 notes(s,['几何基础为 36 个类型×跨度的截距。表征臂增加 32 项对称特征，真实或置乱能量再加两项。','收敛后的候选分数经过同一 Nussinov 动态规划。每条 RNA 用不同且固定的分层置乱；比较以家族配对重采样 10,000 次。'],[base+'family_probe.json.gz',base+'family_embedding.json.gz',lab,ri]);
}
{
 const s=page('固定 RiNALMo 表征后，能量位置仍有增益');
 tab(s,[['真实能量相对的对照','首批 192 家族','剩余 154 家族'],['几何，不加能量',pair(pilot.paired.geometry),pair(hold.paired.geometry)],['几何，能量置乱',pair(pilot.paired.shuffled),pair(hold.paired.shuffled)],['固定表征，不加能量',pair(rich.dev.paired.embedding),pair(rich.confirm.paired.embedding)],['固定表征，能量置乱',pair(rich.dev.paired.shuffled),pair(rich.confirm.paired.shuffled)]],64,164,[416,366,372],62,17,4);
 tx(s,'Unit','每格为等家族权重的配对 F1 差及 95% 区间。每个家族一条代表，效果阈值预先设为 +0.02。',65,492,1142,88,18,slate);
 foot(s,'固定表征与真实能量的绝对平均 F1 分别为 '+f(rich.dev.aligned.macro_f1)+' 和 '+f(rich.confirm.aligned.macro_f1)+'。两组共享 TR1c 来源。');
 notes(s,['首批 192 家族用于已登记的首轮；在结果出来后才登记对剩余 154 家族的锁定系数确认。固定表征比较沿用两组家族。','表中为两两配对区间，判据要求真实能量同时超过两项对照。','同一固定表征下，两批分别新增 524 和 376 个正确配对，误报减少 489 和 369 个，总预测数只增加 35 和 7。茎内部相对其他配对的额外召回增益只有第二批的区间排除零。'],[base+'family_probe.json.gz',base+'family_confirmation.json.gz',base+'family_embedding.json.gz',base+'figure_family_effects.pdf',base+'stem_context.json.gz']);
}
{
 const s=page('全维度监督预测头上的位置增益降至 0.0072');
 const deep=await read('supervised_seed0/development_gate.json');
 const classic=await read('development_contrafold/summary.json');
 const native=await read('development_contrafold/comparison_seed0.json');
 const show=(label,arm)=>{const h=deep.arms[arm],v=native.heads[arm];return [label,h.family_mean.toFixed(4),h.micro_f1.toFixed(4),v.micro_precision.toFixed(4),v.micro_recall.toFixed(4)];};
 tab(s,[['模型或能量条件','家族平均 F1','池化 F1','池化精确率','池化召回率'],show('无额外能量','no_energy'),show('真实位置能量','aligned'),show('位置置乱能量','shuffled'),['CONTRAfold MEA',classic.family_group_mean.toFixed(4),classic.micro_f1.toFixed(4),classic.micro_precision.toFixed(4),classic.micro_recall.toFixed(4)]],64,147,[350,201,201,201,201],57,15);
 tx(s,'Matched contrasts','真实位置相对无能量为 −0.00404 [−0.00781, −0.00002]，相对置乱为 +0.00723 [+0.00195, +0.01283]。',66,464,1140,88,17,teal);
 foot(s,'种子 0，4,846 条分子、346 个开发家族。区间为整家族配对 95% 区间。两项均须达到 +0.02 的验收条件未满足。');
 notes(s,['完整冻结 RiNALMo 嵌入与四块 ResNet2D 头。拟合 17,866 条／1,247 家族，早停 1,653 条／139 家族。三臂共六轮，均选第一轮。','真实位置相对无能量多命中 545 对，同时多报 3,032 对。相对 CONTRAfold 的家族配对差为 +0.00673，区间跨零。'],[base+'supervised_seed0/development_gate.json',base+'supervised_seed0/convergence.json',base+'development_contrafold/comparison_seed0.json']);
}
{
 const s=page('固定深度预测头后，还剩多少位置信息');
 const cal=await read('conditional_seed0/development_gate.json');
 const show=(name,key)=>{const h=cal.arms[key];return [name,h.family_mean.toFixed(4),h.micro_f1.toFixed(4)];};
 tab(s,[['同一深度头上的读出','家族平均 F1','池化 F1'],show('只校准原配对分数','no_energy'),show('校准分数＋真实位置能量','aligned'),show('校准分数＋置乱位置能量','shuffled')],64,154,[554,302,298],63,17);
 tx(s,'Conditional contrasts','真实位置相对无能量 +0.0067 [0.0043, 0.0092]，相对置乱 +0.0048 [0.0026, 0.0071]。两个区间的上界都低于 0.02。',66,456,1138,100,18,teal);
 foot(s,'校准使用 139 个训练侧家族，冻结系数后评估 346 个开发家族。这一结果结束了简单能量读出的实验。');
 notes(s,['三臂共享同一无能量监督头，均拟合截距和深度分数的尺度，另外两臂各拟合两个能量系数。','对同样校准的无能量模型，真实位置多找回 762 对，同时少报 2,024 对。'],[base+'conditional_seed0/development_gate.json',base+'conditional_seed0/calibration_fit.json',base+'conditional_seed0/independent_readback.json']);
}
{
 const s=page('家族划分保留了多少有实验来源标记的样本');
 const counts=(await read('training_annotations/lineage_summary.json')).counts;
 const display=(key,title)=>{const v=Object.values(counts[key]);return [title,v.reduce((n,t)=>n+t.sequences,0).toLocaleString('en-US'),v.reduce((n,t)=>n+(t.source_marks_is_pdb??0),0).toLocaleString('en-US')];};
 tab(s,[['数据位置','全部序列','作者表标记为 PDB 来源'],display('fit','拟合'),display('early_stop','选 checkpoint'),display('development','开发评估'),display('outside_family_split','未获唯一家族归属')],64,155,[376,326,452],58,16);
 tx(s,'PDB provenance','2,888 条划分外记录中，2,391 条属于现行三组都未覆盖的 1,575 个序列簇。',66,482,1140,73,18,teal);
 foot(s,'按 80% 序列同源阈值统计簇数。TR0 的 9,703 条采用另一种来源格式，表中只计可以核对的作者标记。');
 notes(s,['32,861 条数字编号记录均能从 RNAformer 作者原始表重建出相同的投影配对。2,957 条有 PDB 来源标记，55 条进入拟合。','在 2,391 条候选中，311 条另有不同的 PDB 标记结构，125 条出现配对伙伴改变。Rfam 协方差检索排除 51 个涉及原开发或早停家族的簇，许多分子的家族仍未知。'],[base+'training_annotations/lineage_summary.json',base+'training_annotations/alternative_source_summary.json',base+'source_supervision/source_family_summary.json','https://github.com/automl/RNAformer']);
}
{
 const s=page('同一批训练序列更换监督来源，效果有多大');
 const ev=await read('earlier_pdb/independent_scores.json');
 const row=(title,key)=>{const m=ev.methods[key];return [title,f(m.family_group_mean),f(m.micro_f1)];};
 tab(s,[['较早 PDB 开发集','结构组平均 F1','池化配对 F1'],row('未经适配的深度头','unadapted'),row('同序列上学习 CONTRAfold 标签','teacher'),row('同序列上学习 PDB 来源标签','experimental')],64,151,[590,285,279],59,16,3);
 tx(s,'Source paired differences','PDB 标签相对教师标签 +0.0265 [−0.0144, +0.0709]，相对未适配头 −0.0093 [−0.0707, +0.0489]。',66,421,1140,100,18,teal);
 foot(s,'两个头使用相同的 1,298 条拟合序列、226 条早停序列及初始权重。两项预登记比较均未通过，实验停在种子 0。');
 notes(s,['1,091 条拟合分子的两份目标不同。PDB 来源与教师来源分别选第 3 与第 1 轮，均自然早停。','较早开发窗口为 2024 年 7 月 2 日至 2025 年 7 月 1 日。193 个全坐标代表中，181 个与 DSSR 完整对齐，来自 101 个条目、86 个共享条目或同源组。'],[base+'source_supervision/target_counts.json',base+'earlier_pdb/convergence.json',base+'earlier_pdb/earlier_development_gate.json']);
}
{
 const s=page('冻结低维模型的能量效应在实验结构中复现');
 const ev=await read('earlier_pdb/independent_scores.json');
 const xp=await read('earlier_pdb/pretraining_exposure_sensitivity.json');
 const row=(title,data)=>[title,f(data.family_group_mean),f(data.micro_f1)];
 tab(s,[['较早开发集中的方法','结构组平均 F1','池化配对 F1'],row('冻结读出，无能量',ev.methods.embedding),row('冻结读出，置乱能量',ev.methods.shuffled),row('冻结读出，真实位置能量',ev.methods.aligned),row('所有序列统一报空',ev.always_empty_descriptive),row('CONTRAfold 原生 MEA',ev.methods.contrafold_mea)],64,145,[588,285,281],50,15,3);
 tx(s,'Experimental replication','真实位置比无能量高 0.0808，比置乱高 0.0798。相对置乱多命中 332 对、少误报 235 对。',66,461,1140,85,17,teal);
 tx(s,'Known pretraining overlap',`事后排除有已知预训练同源命中的整组，剩 ${xp.undetected_whole_group_molecules} 条、${xp.undetected_groups} 组。相对置乱的差为 ${delta(xp.aligned_minus_control.shuffled.delta_macro)}。`,66,539,1140,49,15,slate);
 const contact=await read('earlier_pdb/interchain_errors.json');
 const empty=contact.strata.empty, overlap=contact.false_calls_on_empty.aligned;
 foot(s,`${empty.chains} 条空参考链中，${empty.any_cross_chain} 条实测与外链配对。误报中有 ${(100*overlap.matched_observed_fraction).toFixed(1)}% 触及跨链配对残基，匹配背景为 ${(100*overlap.matched_expected_fraction).toFixed(1)}%。`);
 notes(s,['两个 95% 整组配对区间分别为 [0.0456, 0.1200] 和 [0.0450, 0.1190]。训练投影及全部系数沿用原家族研究。','94 条非空链中，真实位置与置乱的组平均 F1 为 0.6558 和 0.5022。87 条空参考链中，真实位置正确报空 10 条，置乱 11 条。','65 条空参考链的配对伙伴为 RNA，11 条为 DNA。这些接触位于 43 个 PDB 条目。真实位置读出 490 个误报中有 320 个触及外链已配对残基，组等权的观察减背景差为 −3.2 个百分点。'],[base+'earlier_pdb/independent_scores.json',base+'earlier_pdb/interchain_errors.json',base+'earlier_pdb/fixed_readout_replication.json']);
}
{
 const s=page('六种公开方法在同一批实验链上的表现');
 const panel=(await read('earlier_pdb/public_comparators.json')).panels.common_with_structrfm;
 const sources=[['CONTRAfold MEA','contrafold_mea'],['EternaFold MEA','eternafold_mea'],['ViennaRNA MFE','rnafold_mfe'],
                ['BPfold，六模型','bpfold_six'],['MXfold2，TrainSetA/B','mxfold2_trainsetab'],['structRFM，发布权重','structrfm_bprna1m_v008'],['冻结读出，真实位置能量','aligned']];
 const vals=sources.map(([label,key])=>[label,f(panel.methods[key].family_group_mean),f(panel.methods[key].micro_f1)]);
 tab(s,[['相同 177 条 RNA、85 个组','结构组平均 F1','池化配对 F1'],...vals],64,152,[580,286,288],48,15,7);
 foot(s,'structRFM 的原生上限为 511 nt，4 条较长 RNA 未进入本表。较早窗口的结构均早于该权重公开日期。');
 notes(s,['同一批输入、同一参考和同一计分规则。这个补充比较将可解释的相对效应放回绝对准确率的背景中。','181 条完整开发面板还保存了其余五个公开系统的结果。'],[base+'earlier_pdb/public_comparators.json','https://www.nature.com/articles/s41586-026-11210-2','https://www.nature.com/articles/s41467-021-21194-4']);
}
{
 const s=page('时间外 PDB 样本经坐标核对后有多大');
 tab(s,[['筛选口径','唯一序列数','按共享条目及同源合并后的组数'],['成功提取标签的实验链','731','—'],['已审计来源未检出命中，且模型可输入','183',String(temporal.unfiltered.groups)],['至少一条链的残基坐标覆盖达 90%',String(temporal.minimum_90pct.sequences),String(temporal.minimum_90pct.groups)],['至少一条链的残基坐标完全覆盖',String(temporal.complete.sequences),String(temporal.complete.groups)]],64,164,[554,214,386],61,16,4);
 tx(s,'Coordinate definition','覆盖按首个模型逐残基计算，要求正占有率的糖 C1′ 原子及至少三个碱基环原子。',67,488,1137,84,18,slate);
 foot(s,'已锁定完全覆盖的 46 条、33 组作主评测，覆盖达 90% 的 86 条、67 组作敏感性分析。两组尚未评分。');
 notes(s,['2,930 条有标签链折合 731 条序列。去除三份已知预训练来源的已检出精确或双向 80% 同源命中后剩 210 条，追加下游后剩 204 条，限制字母和长度后剩 183 条。','同一阈值合并候选间同源及共同 PDB 条目。未知来源的预训练和更远同源仍可能存在。','五种对照有 86 条纯序列预测。structRFM 原生支持其中 84 条。后期 PDB 的预测准确率仍封存。'],[base+'temporal_eligibility.json',base+'temporal_coordinates_and_groups.json',base+'temporal_baselines/coverage.json']);
}
{
 const s=page('从同一标签下的漏配，走向独立结构验证');
 line(s,'已定位的失效','两套标签共有的 84,640 个参考配对里，历史 xens2 只找回 59.0%。解码可行性解释不了大部分漏配。',150);
 line(s,'跨来源的位置效应','冻结读出的真实位置增益先后见于两批家族和较早的 PDB 实验链。实验窗口中相对置乱的组平均 F1 提高 0.080。',279);
 line(s,'绝对预测性能','同批实验结构上，冻结读出为 0.378，CONTRAfold 为 0.633。更换深度头的监督来源也没有通过两项对照。',411);
 const dispersion=(await read('earlier_pdb/readout_design_precision.json')).dispersion_sources;
 const pass=(source,effect)=>100*source.scenarios.find(item=>item.common_true_effect===effect).fraction;
 const broad=dispersion.all_earlier, matched=dispersion.historical_extractor;
 foot(s,`后期 33 组仍封存。假定两项增益均为 0.08，沿用两套早期样本的组间波动，模拟达标率分别为 ${pass(broad,0.08).toFixed(0)}% 和 ${pass(matched,0.08).toFixed(0)}%。`);
 notes(s,['早期窗口中 87/181 条链的参考为空，后期主面板为 1/46。',`每种情景均模拟 5,000 次，每次抽 33 个组。沿用全部较早 86 组与符合历史提取条件的 35 组，两种情景中，若真实差为 0.02，同时通过两项对照的比例分别为 ${pass(broad,0.02).toFixed(2)}% 和 ${pass(matched,0.02).toFixed(2)}%。`,'模拟只使用较早结构的逐组 F1 差和后期的组数。是否以冻结模型的位置效应使用这次后期验证，仍需决定。'],[base+'earlier_pdb/readout_design_precision.json',base+'earlier_pdb/independent_scores.json',base+'temporal_coordinates_and_groups.json']);
}
const candidate=path.join(dir,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
if(!process.argv.includes('--draft')){
 const owners=[3,4,5,7,8,9,10,11,12,13,14];
 await util.finalizePresentation({workspaceDir:root,candidatePath:candidate,
  finalPath:path.join(root,'ppt','RNA-JEV_组会_家族隔离与结构预测_20261204.pptx'),
  pythonExecutable:process.env.CODEX_DEPS_PYTHON,integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--cover-role','cover','--validate-bullet-geometry',...owners.flatMap(k=>['--require-native-table-slide',String(k)])],
  requiredNativeTableOwnerSlides:owners,fontPolicy:{basis:'user_request',families:[F]},verifyArtifactToolImport:true,receiptPath:path.join(dir,'final-validation.json')});
}
