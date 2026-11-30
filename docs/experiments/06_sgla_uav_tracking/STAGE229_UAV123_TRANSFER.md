# Stage-229：冻结Stage-226方法，完整UAV123跨数据集评价

固定日期2026-11-30。用户授权执行下一步跨数据集实验。采用仓库已有完整UAV123清单及已有服务器数据路径，不下载数据、不安装依赖。UAV123历史上已做原生基线复现，因此本轮称冻结方法的跨数据集迁移评价，不称从未看过的独立确认；原始checkpoint预训练重叠仍未核实。28个VisDrone确认源已消费，本轮不访问它们。

## 固定模型与数据

原生/pre/post三组，冻结226全部8个适配器（2原训练fold×2seed×2位置），0训练、0超参扫描、0样本/模型选择。每个位置四模型独立预测全123序列，原生一次，共1107完整轨迹。保持原生状态推进、单裁剪、原MLP、Hann、CENTER、clip，使用228已经验证的无审计执行路径，不改模型精度/部署逻辑。四模型只平均指标，不融合框；不是全38源重训的最终单模型。

只读解析lib/test/evaluation/uav123dataset.py中的实际_get_sequence_info_list静态清单，不导入可能下载资源的dataset构造器，不修改全局local.py。清单123序列、91个不同图像目录path、共112578帧（112455搜索帧）。不同命名片段可能共享图像目录，主统计先按相同path分组，避免将这些片段当独立源；91个path是可核验的来源代理，不能证明不同目录之间完全独立。

运行前锁定代码、模型来源、协议、数据根和聚合规则的transfer_commitment.json，再读取标签/像素；完整manifest绑定每图片/标注SHA，读图前重核SHA。读取全部序列，不按效果剔除或补选；帧/GT长度不符、首帧无效、图像缺失直接停止。没有中途重初始化或GT反馈，GT只用于首帧和预测完成后评分。当前固定清单没有initOmit。

## 执行与正确性

单进程float32/batch1、原生网络与当前一个适配器驻GPU，其他模型放CPU。两个字典清单首序列，各前4搜索帧，9组均与带审计的原始public track路径精确桥接，共18控制行；临时observer和hook必须清理。实际1107条轨迹逐帧核对原生父框、参考框、下一状态、选层链及帧号，模型digest不变。不能以近似AUC替代精确控制。

原生checkpoint/config/software/GPU型号与226绑定，可首次同型号不同UUID；run内锁定同runtime，续跑不混卡。完整视频×模型为原子单元，Ctrl+C后完整单元复用，未完成单元重跑，不从中途轨迹续接。总体进度包含输入哈希、控制与推理；不做新计时主张。

## 预设统计

唯一主要比较post−native的AUC，排除初始化帧，沿历史inclusive IoU、预测框整数截断、21个阈值严格大于的success积分，单位AUC百分点。GT无效帧不删除、保留在success分母且不计成功；首帧无效直接停，不后移初始化。另报告首帧IoU=1的official_style_auc（阈值1仍不成功），用于与仓库常规序列等权指标对照；不把本轮排除首帧的主要分数直接对比旧66.5143。

主聚合先在同path、同模型内平均该目录的序列指标，再同位置平均四模型，最后91个path等权；20000次源代理bootstrap/seed24194，CI下界>0才记主要正增益。post−pre和pre−native、有效GT meanIoU/低IoU比例、原生好帧IoU损失为支持比较，未作多重校正。主统计15行配对；不将1107轨迹或123片段视作独立样本。另报123序列等权与每个模型的序列等权明细，不能拿最好模型代替主比较。

无效GT位置的meanIoU/低IoU不计入有效帧条件均值；所有组使用同一GT支持。原生好帧损失只在原生IoU≥.5帧计算。本轮不新增恢复保护方法，不能因平均AUC通过就声称局部恢复损伤消失。跨数据集正向需按此预设主检验判断；若未通过，保留方法在已验证VisDrone范围的结论，不重新选序列、模型或更改阈值。

## 离线与产物

只需服务器原checkpoint、226完整物理模型/receipt与原包、UAV123数据；不需七开发树、194缓存、227/228输出或联网。默认UAV123_ROOT=/home/u25600003160604/workspace/datasets/UAV123，数据结构为data_seq/UAV123/...与anno/UAV123/...。默认STAGE229_ROOT=output/stage229/frozen_uav123_transfer_v1，GPU0。

```bash
cd ~/workspace/paper
bash tools/run_stage229_uav123_transfer.sh
```

后台：

```bash
mkdir -p output/stage229
LOG="output/stage229/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage229_uav123_transfer.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG"
tail -f "$LOG"
```

本轮超过100万搜索帧推理，通常比前两轮更长，不凭CPU夹具预测服务器耗时。自动输出11表、manifest/decision和stage229_results_*.txt，优先回传TXT。表含roster123/model_scope8/smoke18/seed_video1107/source_model819/group_metrics273/summary3/paired15/sequence_equal3/model_summary9/execution1。结果保持REVIEW，不自动改方法、重新训练、commit或push。本机没有CUDA和实际UAV123/226物理树，真实跨数据集分数待服务器执行。

## 本地验证

3项CPU测试38.433秒通过：解析真实123/91/112578清单；临时输入SHA/标签绑定、无效GT分母和有效IoU支持；同目录片段聚合与缺失模型格点拒绝；真实小型CENTER、仓库原始backbone/track函数的18个审计/无审计对照，123合成序列/1107完整轨迹、11表及全部源聚合；冻结原网不变、hook清理、完整单元续用和产物篡改拒绝。合成序列每条仅2搜索帧、8维token，不是实际192维网络的跨数据集结果。Python3.10语法、CLI/Bash语法、diff检查通过。[机器记录](results/stage229_local_validation_20261130.json)。
