# Stage-227：冻结Stage-226，离线执行28源组外确认

固定日期2026-11-30。用户明确授权执行下一步、可离线运行。本轮允许读取原封存28源的确认图像/标签并评价；不是自动解封，也不修改旧清单、旧协议或权重。Stage-226 post/pre/native开发AUC65.2741/65.1365/64.4185。本轮冻结该版本，0新训练/新模块/调参，不围绕已看失败案例修改方法。

## 数据与确认范围

使用stage79_confirmation_v1.json，内容指纹964470edee1409e5310bd79d59fc50f9b341fb9070243ee8436e4b612e559dc3。全28个源组、28条字典序首序列、21103帧（21075搜索帧），不筛样。与已消费38开发源、清单内40排除组均无交集；原始86序列69941帧目录inventory指纹必须一致。先冻结协议、代码、Stage226来源及模型策略，再记录启用状态，之后才读取确认标注与像素内容。

这是VisDrone同数据集源组确认，不称跨数据集外部验证；原始SGLA检查点预训练数据重叠未核实。历史清单labels_read=False仅是79阶段快照，不能证明服务器没有另行使用过这些数据。本入口核验仓库排除与训练清单，未自行观察到的外部曝光单列限制。

## 冻结模型与比较

三组：原生、前置pre、后置post。读取226物理run全部8个PT及SHA receipt，必须对应已审226包b868f9069098fd0ff87072f190f3b6177af9692d89968126c15e996f9a7d3038的manifest/decision/训练scope。每位置保留2个原训练fold×2seed四个独立模型；每个模型分别预测全部28源，不选择最好fold/seed，不重新训练全38源模型，不融合四模型预测框。

评价先在同确认源内平均四模型的指标，再对28源等权；模型原训练fold仅表示模型身份，不是新确认划分。原生每源只跑一次，作为共同参照，不复制成四个独立观测。总252完整轨迹=28原生+112pre+112post。

在线GT只首帧初始化，后续标签仅用于轨迹完成后的评分；reader只提供图像。所有组沿226原native状态推进规则；完整parent/reference/next_parent/layer须精确本轮原生。pre8block/2CENTER，post7/2、原生7/1，均1crop/1selector。无额外搜索或训练梯度。

## 运行前固定的统计

唯一主要比较post−native完整AUC，按28源20000次bootstrap/seed24194、中位与leave-one-source-out。post−pre及pre−native为支持比较；继续采用226预设的0.10 AUC百分点非劣界值，post−pre名义95%双侧CI下界>−.10才记录非劣。主比较CI下界>0另记正向收益。不得运行后改界值、删源、挑模型或换指标。

同时报告低IoU、最长失败、新增原生/pre稳定源失跟、原生/pre匹配恢复与好帧损失。每个适配模型只与对应fold/seed前置模型比较，原生对pre取四模型指标平均。逐恢复事件保留参考模型身份，不能以净数掩盖新丢失。四模型不是112个独立源，所有配对以28源为单位；不将某一模型显著替代主要结果。不显著不当等效，布尔通过不自动授予方法采用。

## 离线、身份与暴露记录

入口不检索网络、不下载数据/权重、不安装依赖；需本机或服务器已有PyTorch/CUDA/OpenCV环境、原生checkpoint、226 PT和完整原图。确认集无预测缓存，首次必须真实推理，不能只用226开发集TXT离线算出确认成绩。提供nohup后台批处理，允许断网后继续运行。

默认全局启用记录output/stage227/confirmation_exposure.json在读取确认内容前创建，绑定本次科学commitment（代码/协议/模型来源/清单/统计规则）。它标记该清单从本次任务起按已使用处理，不谎称所有预测已经完成。同设计、同代码可中断续跑；另一个设计若复用该记录将停止，提醒它不是新的未见确认。不得删除启用记录以恢复“未使用”身份。用户未来如另行授权在已消费数据上研究，须明确新的开发身份，不能重复声称确认。

旧79清单保持原字节和历史labels_read字段。新run保存commitment与启用回执；实际manifest绑定每张图片、标注文件与GT数组SHA。每次读图前核像素文件SHA，标注重载核SHA与数组指纹。输入缺失/有变化直接停，不补样或重新挑序列。恢复输出目录需相同manifest/模型/runtime/代码；允许历史同型号GPU首次UUID变更，新run内所有组同卡，续跑锁同runtime。

## 执行与产物

在固定清单前两个源首帧做零初始化pre/post恒等检查。前4搜索帧按9个arm-model单位做串行单worker和独立spawn双worker精确非计时核对，共18对。再全28源252轨迹，原生链/调用审计不降低。0训练，8冻结权重，单总体进度含21103张图像哈希、28标注与推理。13表、decision、manifest自动TXT；单元按视频×位置×原训练fold×seed原子保存NPZ/receipt，Ctrl+C后完整单元复用，未完成轨迹从头跑。

本轮不新增速度主张；并发pipeline_ms仅作描述，沿226已有隔离计时限制。即使主要比较通过，也如实报告恢复损伤、额外计算和预训练重叠未核实。若继续修改方法，28源不可再次当未见确认集。

## 服务器入口

```bash
cd ~/workspace/paper
bash tools/run_stage227_confirmation.sh
```

默认读取STAGE226_ROOT=output/stage226/adapter_placement_v1及原CHECKPOINT；VISDRONE_SOT_ROOT默认沿79冻结数据根/home/u25600003160604/workspace/datasets/VisDrone-SOT/VisDrone2019-SOT-train。数据可迁移到其他本地根，但inventory/文件身份必须匹配。STAGE227_ROOT默认output/stage227/frozen_confirmation_v1，STAGE227_GPU=0、STAGE227_WORKERS=2。无需194/208/225物理树或七个开发来源。

断网后台运行：

```bash
cd ~/workspace/paper
mkdir -p output/stage227
LOG="output/stage227/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage227_confirmation.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG"
tail -f "$LOG"
```

优先回传stage227_results_*.txt。结果亦可查看：

```bash
cat output/stage227/frozen_confirmation_v1/stage227_policy_summary.csv
cat output/stage227/frozen_confirmation_v1/stage227_paired.csv
cat output/stage227/frozen_confirmation_v1/stage227_model_summary.csv
```

本次仅实现离线确认入口；本地未获得服务器确认原图/真实226 PT，不声称已经在28源完成推理。确认结果、恢复保护和泛化结论待真实运行。

## 本地验证

5项完整CPU测试64.307秒通过；先行4专项10.354秒通过，为同一用例子集。覆盖真实226原包/28源清单与开发组不重叠、确认启用记录同设计续用/改设计拒绝、输入inventory固定及像素/标注篡改拒绝、8个真实合成PT/receipt绑定加载与篡改拒绝、四模型先源内平均与缺模型拒绝；实际小型仓库CENTER及合成图像张量上完成252轨迹、单/双worker真实独立spawn、18精确对照、原生状态链、0训练、续跑及结果篡改拒绝。Python3.10语法/CLI帮助/Bash语法/diff检查通过。

输入与模型检查使用临时合成文件，未写默认全局启用记录或读取服务器真实确认图像；不会把CPU测试当成确认集已完成。机器记录results/stage227_local_validation_20261130.json。代码只使用本地资源，脚本设置常见模型库离线环境变量，需预先已安装的运行环境；不自动下载依赖。
