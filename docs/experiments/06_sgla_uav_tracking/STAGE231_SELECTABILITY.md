# Stage-231：同原生状态下的选择上限与净收益可预测性

固定日期2026-11-30。用户授权下一步可选择性验证。230减半呈现开发收益损失/UAV123探索改善的取舍，本轮先回答：原生响应能否预测选择native/half/full的净收益？不部署门控、不更新适配器、不扫描α，不把离线oracle当在线方法。全部政策维持同一原生状态链，故在已验证的同状态候选框之间离线选择，可以准确重放输出质量；不代表实际跳过分支已实现或已加速。

## 来源与计算范围

绑定已审230开发原包SHA f14fa7dc5001b190987d0ff928dc89146a6fc5541243b7c1e5813180cfbb5005，探索原包SHA 24ee4105326c519de84971c6c8417dd30ec259404e507e4388ef243788df3c81，必须有对应物理run与NPZ/receipt。原native/half/full评价轨迹只读复用，核frame_id、parent、reference、next_parent、layer和输出有效性。适配器沿226全部原权重，实际只用后置4个，冻结state/SHA，0适配训练更新。

230没有保存原生响应图，必须新增一次完整native推理才能提取原生信号；不能只靠TXT完成可观测性检验。开发38源native重放精确对应230；另为每fold×seed在其19个fit源收集half/full完整轨迹共152条，专用于探针拟合，评价用的held源半/全轨迹仍来自230。这样新增190条开发推理（38 native+152 fit），不是重算全部目标域适配器轨迹。

UAV123只新增123条native推理，原半/全轨迹492+492从230读取。直接加载开发4个探针，不用任何UAV123标签拟合、选阈值、选策略或归一化。UAV123始终探索身份，不打开VisDrone已消费28源确认。

## 原生在线可观测输入

只在原生CENTER输出上提取4个预先固定标量：raw响应最大值、Hann加权响应最大值、主峰与其周围3×3之外次峰的相对差、Hann非负响应归一化后的熵（除log单元数）。峰差分母下限1e−12，空响应按确定规则处理。输入不含GT、当前适配器响应、适配框或后续帧，也不使用任何目标域统计。特征提取临时head hook只观察一次原生CENTER，不修改输出，结束/异常都清理；没有时延测量结论。

## 源隔离线性探针

每个原适配器对应一个线性探针：原fold的19 fit源拟合、19 held源评价，两seed分别处理，共4个探针。fit/held组必须不交。**不能使用跨fold汇总的OOF标签随意再切分**，因为另一fold适配器可能训练过当前评价源。为此本轮明确补收对应适配器自身fit源轨迹。

GT只构造fit源离线标签：y_half=IoU_half−IoU_native，y_full=IoU_full−IoU_native。适配器在这些fit源训练过，因此探针目标对适配器而言是训练内标签，明确记录此限制；探针评价源仍完全留出。每源等权、源内有效GT帧等权；均值和标准差只由fit源计算，scale下限1e−6。4输入加截距、2输出，闭式加权ridge，λ固定1e−3、截距不惩罚，无超参扫描。推理选择argmax(0,预测half收益,预测full收益)，平局依native→half→full顺序。

## 八个政策与必要对照

1. native、half、full三个固定控制。
2. fit_best：在对应19 fit源上按源等权AUC选定一个固定动作，平局先native；整个held/目标域固定使用。这是主要朴素参照，避免把总体偏好误当逐帧预测能力。
3. low_conf：仅当原生raw peak低于fit源加权30%分位阈值时选择full，其余native；阈值不读held/UAV123。
4. probe：上述2输出线性净收益探针。
5. shuffled：将probe动作在同序列内以sequence/seed/固定231派生种子打乱，严格保持native/half/full各自次数。它使用整段动作序列，仅作离线同动作预算控制，不是可在线部署的策略，也不证明实际耗时相同。
6. oracle：逐帧按GT IoU从native/half/full中选最大，平局先native。仅表示这三个现有候选的理想选择上限，不是新模型结果、不可部署、不参与拟合或阈值选择。

因此八政策包含三个固定控制与五个诊断/选择政策。动作和预测收益逐序列原子保存并绑定探针SHA，质量从原始缓存框重新评分，不依据标签修改原生状态。

## 预设判定

唯一开发主要比较probe−fit_best完整AUC（排初始化），38源先平均seed再源等权，20000次源bootstrap/24194，名义95%CI下界>0才记探针增量成立。probe与native/half/full/low_conf/shuffled及oracle与fit_best为支持比较；5个质量指标沿230，再加触发比例，共42行配对。触发比例仅成本结构描述，不是质量成功指标，不换算FPS。

UAV123先同path同模型内平均序列，再4模型平均，再91path等权；另报123序列等权。所有区间exploratory，path仅来源代理、不是独立原始录像证明。支持区间未多重校正；38开发源已多次使用，不能当独立最终确认。

若oracle空间小，现有三候选的选择机制空间有限；若oracle明显但probe无增量，只说明**当前4响应信号+线性探针**未建立有效预测能力，不能泛化为所有在线信号均无效。若probe超过fit_best，还需检查能否超过固定half/full、同预算打乱，并在新数据与实际条件执行中验证。训练内正结果或目标域探索正结果不能替代开发留出源主比较。无论结果均保持REVIEW，不自动增加门控网络、软写回或第二头跳过。

## 离线运行与恢复

需要226物理权重、230两物理队列和原始TXT、checkpoint、七开发来源与UAV123。无需194训练缓存或227确认树。默认GPU0/单进程batch1/原float32，适配器不训练；4个CPU闭式探针拟合算新诊断训练，不能称完全0训练。完整native视频、fit视频×模型×α、探针、动作数组均原子缓存，Ctrl+C完整单元复用，未完成单元从首帧开始。runtime/GPU续跑锁定，源模型/标签/帧SHA不一致停止。

```bash
cd ~/workspace/paper
bash tools/run_stage231_selectability.sh
```

默认STAGE231_ROOT=output/stage231/native_response_selectability_v1，先dev再uav123；开发质量无论正负，都按冻结方案继续探索，程序控制失败则停。STAGE231_COHORT=dev/uav123可分别调度，探索必须先有完整dev探针；STAGE231_PROBE_ROOT可指向已完成dev根。STAGE230_ROOT默认原fixed_post_strength_v1，按cohort取子目录。

```bash
mkdir -p output/stage231
LOG="output/stage231/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage231_selectability.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG"
tail -f "$LOG"
```

每队列9表+manifest/decision自动TXT，回传stage231_dev_results_*.txt和stage231_uav123_results_*.txt。开发probe_scope4/source_replay190/seed_video570/source_model570/group_metrics304/summary8/paired42/sequence_equal8/execution1；探索scope4/replay1107/seed_video3567/source_model2639/group_metrics728/summary8/paired42/sequence_equal8/execution1（source_model为91native+7×4×91=2639）。本机没有CUDA和真实数据树，实际选择上限和可预测性待服务器观察；不commit/push。

## 本地验证

4项完整CPU测试40.304秒通过，含真实小CENTER及原始public backbone/track方法体：原生响应采集与缓存框精确一致、观察hook异常清理；完整38源开发/123序列探索流程，570/3567政策视频指标、9表/队列、4个fit源探针及目标域逐参数精确复制；source均衡权重对帧重复不变、fit/held重叠拒绝、改评价GT不改变任何非oracle动作、oracle平局优先原生、打乱控制严格保持动作数；实际230两原包解析及改字节拒绝、完整原生缓存复用/产物篡改拒绝。开启ResourceWarning为错误后全通过。Python3.10、CLI/Bash语法和diff通过。CPU夹具每序列仅2搜索帧、8维token，不是实际192维模型的门控效果或部署性能。[本地机器记录](results/stage231_local_validation_20261130.json)。
