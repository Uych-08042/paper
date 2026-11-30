# Stage-233：只增加相对原生的单边监督损失保护

固定日期2026-11-30。用户在Stage-232诊断后授权下一步实验。开发与已观察UAV123的收益/损伤都主要位于原生好帧，故不对全部好帧做零残差，不直接部署231探针。本轮只检验训练目标变化：允许改善原生的修正，惩罚监督损失高于原生的修正。

## 单因素与损失

三组：native保持原SGLA；baseline独立重训原226 post；protected与baseline同初值、数据、draws和优化器，只追加一个单边损失项。适配器仍147456参数，候选块后完整token残差；冻结原骨干/选择器/CENTER。适配框只输出，原生框推进下一帧；alpha始终1，没有门控、增强、额外网络或状态写回。

保留226原batch任务损失L_task的实际实现及归约（2 GIoU+5 L1+focal）。对batch每例另计算同一监督损失ell_adapt,i与冻结原生ell_native,i，固定：

`L = L_task + mean_i relu(ell_adapt,i - stopgrad(ell_native,i))`

权重lambda=1、margin=0，均不搜索；改进例保护项严格为0，没有把全部原生IoU≥.5帧强制恒等。原生比较只在fit样本上使用GT。两路使用同一冻结原生选层、候选特征及GT heatmap监督读出，native头在no_grad中计算，梯度只流入后置适配器。

这是**监督损失的可微代理**，不是部署Hann argmax框IoU的直接约束。GT heatmap框回归与实际响应峰读出有差异；逐例focal归约也不冒称等于旧batch focal之和，因此旧任务项保持原代码，逐例量只用于新增保护项。代理下降不保证部署IoU提高或恢复保留，必须以完整轨迹实测；不预称新颖性或通用泛化。

## 匹配重训与来源

使用194原生F6缓存，经207封存sampling取原公共配对帧；原19/19两fold、2132/2133，2配方×4模型=8模型，每模型256步/batch4，总2048更新。AdamW lr1e-5/wd1e-4/clip1、原BN eval、最后一步权重均保持。各模型从原相同零输出残差初始化独立训练，不续训226或另一组权重、不挑checkpoint。

baseline的初值/draws/参数量/步数/例数与226 scope逐项匹配，最终参数digest必须精确复现226 post，否则停止。protected匹配相同训练机会；仅损失不同。严格fit-bank键与fit/held隔离，GT与特征不从held进入优化。物理194特征、226模型及历史轨迹有SHA/receipt绑定；207仅需已审TXT，不需207/208/225物理树。两个训练配方均重新测fit池每源前后task、原生/适配逐例损失、保护项及激活比例。

每步报告总task/保护损失及激活比例，在2/64/128/256步单列保护项本身的参数梯度。无激活/无有效梯度作为诊断失败标志导出，不强行要求每个探针非零而中断合法训练；若保护从未有效，不能把两组结果归因于保护机制。所有适配query/key/value/output需有有效任务梯度，原网络不得有梯度或权重变化。非有限值封存并停止。

## 两队列与预设判定

默认依次运行dev与uav123，不根据开发分数改变目标域方案。开发38源OOF，native38+baseline76+protected76=190完整轨迹。目标域冻结读取dev八模型，0训练/校准/选模，native123+baseline492+protected492=1107轨迹；模型逐参数digest、文件SHA/receipt和开发decision绑定。四模型为独立重复后平均指标，不融合框，未产出全开发训练的单一最终模型。

两队列native/baseline的完整frame/parent/box/reference/next/layer分别精确回归226/229；protected状态链逐帧对应本轮native，GT仅首帧初始化及评分。前两序列零残差精确原生；实际执行计数核7block/1CENTER原生与7block/2CENTER两适配组，1selector。只用一个GPU worker顺序评价，没有隔离部署计时或新加速主张。

唯一主要比较为开发`protected−baseline AUC`，原20000次源bootstrap/seed24194，CI下界>0才记新增AUC支持。另预先记录AUC保留操作界值0.10百分点（沿226尺度，非理论常数）：主要差CI下界>−.10才记录非劣；不以“不显著”当等效。好帧损失差CI上界<0及protected−native AUC下界>0分别导出。非劣/损伤下降不能改写成主要AUC新增成功；无自动采用。

辅助指标：排初始化AUC、含初始化口径、有效GT IoU/低IoU、最长失败、未恢复和原生恢复丢失、原生好帧IoU下降正部，以及好帧/其他帧对AUC净差的可加贡献。逐原生恢复事件保留身份，不能用净计数掩盖损伤。目标域多序列先同path/模型内平均、再模型/源等权，91path只是来源代理；序列等权和单模型表另列。开发反复使用、UAV123已观察、辅助区间未多重校正，不作为新未见确认；不开放原28确认源或新数据集。

若损伤下降但开发AUC同比缩水，只能称强度取舍；若代理下降但轨迹不改善，停止把此代理当保护方案。UAV123分数不得用于调lambda。该实验不解决双头成本、完整训练数据专化或跨架构通用性。

## 离线运行、续跑及产物

同步本次文件后，在原服务器环境执行：

```bash
cd ~/workspace/paper
bash tools/run_stage233_loss_protection.sh
```

默认输出`output/stage233/native_relative_loss_protection_v1/{dev,uav123}`，沿用194/226/229、七开发源、原checkpoint和UAV123_ROOT默认路径；这些均为已有实验输入。不需要230/231/232物理缓存。离线环境变量已设置，不访问联网下载。GPU默认为0，STAGE233_GPU可改；STAGE233_COHORT默认both，也可dev/uav123（后者必须已有完整dev）。不得在第一次dev结果后修改方法再仍称同一冻结实验。

```bash
mkdir -p output/stage233
LOG="output/stage233/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage233_loss_protection.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG"
tail -f "$LOG"
```

Ctrl+C后用同一命令继续：完整模型、fit池、视频轨迹复用并校验SHA；未完成的256步模型从相同初值重训，不逐step续训。输出目录、输入、代码或runtime改变将拒绝续跑。两队列各16表+manifest/decision，自动导出`stage233_{dev,uav123}_results_*.txt`；目标域training/fit_pool/support是空表头，不能误读为缺失训练或新训练。

主看stage233_summary.csv/paired.csv、scope/training/fit_pool与逐恢复表；decision始终REVIEW。训练本身额外原生头只影响训练成本，推理仍全帧双头。不自动commit/push或代替服务器启动。本机实际验证记录单独列明，不把CPU合成运行当真实GPU研究结果。

## 本地验证边界

3项CPU测试通过：2项专项13.939秒、1项完整回归175.412秒，合计189.351秒。真实CENTER头验证任务项精确不变、零残差保护项为0、单边项不惩罚改善且原生无梯度，并用扰动适配器验证保护项本身有有效梯度；真实226/207原包解析及冻结清单通过，源/序列聚合与原生恢复丢失、AUC分解核对通过。

完整回归用原训练器额外独立训练4份旧post控制（1024更新），新入口正式训练8模型2048更新，baseline最终digest逐项精确。8通道小型CPU网络、每序列2搜索帧，调用仓库实际CENTER及原公开backbone/tracker方法，完整开发38源190轨迹、目标123序列/91path1107轨迹；16表、fit池前后、0/1头与7块计数、零适配恒等、原生状态链和端点桥接通过。目标域用开发8份物理PT/receipt加载，逐模型digest保持，fit调用被禁止，0新训练；开发checkpoint续用、轨迹NPZ续用、held银行键拒绝、错误baseline身份拒绝、目标空训练表头、源模型与结果表篡改拒绝通过。ResourceWarning设为错误。

Python3.10语法、CLI帮助、Bash语法和diff检查通过。完整流程的194特征输入与历史轨迹来源是合成/内存夹具，未本机取得真实194/226/229物理树或192维预训练模型并执行GPU重放；真实baseline参数精确回归与新保护效果必须服务器核验。原生恢复无支持的完整夹具只导出空事件表头，另有独立恢复指标用例，不伪造自然事件。未作真实时延测量，未启动服务器或commit/push。机器记录为[stage233_local_validation_20261130.json](results/stage233_local_validation_20261130.json)。
