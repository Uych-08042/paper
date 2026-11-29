# Stage-225：冻结模型的训练状态来源 × 在线反馈验证

固定设计日期2026-11-29。用户授权执行上一轮建议：补齐native_pair训练适配器在原生状态推进下的完整评价。只检验训练状态与反馈的条件关系，不重训或修改任何模型，不引入224的全头微调、角点残差、GT条件增强、稳定性或截断锚点。

## 四格与唯一主要比较

| 冻结适配器来源 | mm：适配框更新下一帧状态 | nn：原生框更新下一帧状态 |
| --- | --- | --- |
| native_pair | 已有208结果，重新双路执行 | 新增缺失格点 |
| own_pair | 已有208结果，重新双路执行 | 已有212结果，重新执行 |

对外输出始终为适配框。原生参照单独重跑。全38个历史开发源、原19/19 fold、seed2132/2133。唯一主要比较：own_pair__nn−native_pair__nn完整AUC。源内先平均seed，再38源等权，沿194的20000次bootstrap/seed24194与leave-one-source-out；不是独立确认。

另列mm条件下训练来源效应、每种训练来源下nn−mm效应，以及四组对原生的AUC、低IoU、最长失败、原生匹配恢复丢失和好帧损失。所有组还相对own_pair__mm报告恢复与正常片段保护。支持性交互定义为(own_mm−native_mm)−(own_nn−native_nn)，正值表示自身训练增益在适配反馈下更大；不能仅凭一个条件显著、另一个不显著就宣称交互成立。不把不显著当等效，也不预先把效果归于唯一因果机制。

## 冻结模型与单因素约束

读取已审208物理模型树中两种训练来源的matched_spatial，每fold/seed共8个冻结权重。PT和receipt按208 decision逐文件SHA校验，metadata须绑定各自training_plan、fit/held、256更新；scope与208结果一致，state还必须精确对应207同条件摘要。每fold/seed两来源的初始state与draws SHA相同。208自己的正确模板模型已复现207，不要求额外拷贝207物理模型树。

训练来源改变时只切换对应冻结适配器；mm/nn改变时使用同一份适配器权重。原骨干、模板、预训练CENTER、Hann/clip_box、原生选层规则和首帧初始化不改。GT仅用于首帧及轨迹完成后的评分，不传给在线状态决策。没有标签筛选、阈值搜索或checkpoint选择。

## 推理成本与身份核验

复用212原dual_trace：每帧同一RGB裁剪、一次L1–L6、一次原生MLP；原生F6和适配F6分别执行一次已选候选块与CENTER。四格均8次block执行/2次CENTER，原生7次block/1次CENTER，均1 crop/1 selector。明确增加的候选块/头计算，不称加速。mm也保留原生分支计算以匹配nn预算。

nn两训练来源的reference_boxes、parent、next_parent和layer均须逐帧精确对应本轮原生。native_pair__mm、own_pair__mm的frame/parent/box/layer须精确对应208的单路正确模板结果；因单/双路计算不同，不要求调用列相同。原生与208所有非计时数组精确；own_pair__nn与212所有非计时数组精确。未通过即停止，不按接近AUC放宽。

需要208和212两个物理run：208用于8个模型及原生/两mm历史轨迹，212用于own_nn历史轨迹。两者manifest/decision必须精确对应固定已审TXT；源表、JSON自指纹与整个TXT SHA校验。开始新推理前预检全部38源历史端点，避免长跑后才发现缺少缓存。

允许与历史同型号L20的首次UUID变化，仅此差异；所有组在当前卡重跑，历史端点仍精确核验。续跑要求同一完整runtime。若换卡导致输出不一致，保留失败并停止，不放宽容差或混用跨卡数值。

## 执行与产物

0新训练，8冻结模型，原生38＋四格×双seed×38＝342条新完整轨迹。两个固定源（每fold首个held源）各前4搜索帧，9个arm-seed各做串行单worker和独立spawn双worker，共18对精确非计时数组检查。单总体进度、默认双worker、日志与12表自动汇总。短合成CPU测试不能替代真实GPU/独立spawn核验。

缓存按视频×arm×seed原子保存NPZ与SHA receipt；Ctrl+C后同入口续跑复用完整单元，未提交轨迹从头跑。旧207/208/212协议、权重、结果与目录保持原样。确认集封存。

```bash
cd ~/workspace/paper
bash tools/run_stage225_state_feedback.sh
```

默认读取output/stage208/paired_state_interaction_v1与output/stage212/online_output_search_state_v1。若旧目录自定义，用STAGE208_ROOT、STAGE212_ROOT指定实际根；继承原七图像源ROOT和CHECKPOINT。STAGE225_GPU默认0、STAGE225_WORKERS默认2，独立STAGE225_ROOT默认output/stage225/training_state_feedback_v1。

后台运行：

```bash
cd ~/workspace/paper
mkdir -p output/stage225
LOG="output/stage225/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage225_state_feedback.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG"
tail -f "$LOG"
```

自动导出stage225_results_*.txt含decision、manifest与12表。优先查看：

```bash
cat output/stage225/training_state_feedback_v1/stage225_policy_summary.csv
cat output/stage225/training_state_feedback_v1/stage225_paired.csv
cat output/stage225/training_state_feedback_v1/stage225_factor_summary.csv
cat output/stage225/training_state_feedback_v1/stage225_seed_summary.csv
```

无论正负均保持REVIEW，不自动采用或追加新网络；若原生状态下仍有来源增益，支持其作用不完全依赖适配反馈；若效应很小但区间宽，结论仍是支持不足。交互、恢复保护、额外成本及开发源反复使用限制同时报告。这是有界缺失对照验证，不是已经成立的新创新点。

## 本地验证边界

6项CPU测试73.696秒通过。测试覆盖三个真实历史包/208正确模型与207摘要一致；实际小型CENTER与合成图像上的单/双路解码、两nn状态链、hook正常/异常清理；8个合成冻结PT与receipt加载/拒篡改；七个历史端点的真实NPZ元数据与SHA绑定；342条合成完整轨迹、1/2 worker真实独立spawn、18对精确smoke、12表/断点复用/结果篡改拒绝；源等权主要比较与交互差中差的已知方向。

另用临时物理JSON根验证真实207/208/212原包的共同entries/folds/runtime及manifest/decision绑定。Python3.10语法、CLI帮助、Bash语法和diff检查通过。实际L20模型PT、历史NPZ和原图留在服务器，本地未重新执行其CUDA推理，合成测试不作真实收益或GPU重放声明。本机未登录服务器、启动GPU实验、commit或push。机器记录见results/stage225_local_validation_20261129.json。
