# Stage-226：仅改变适配位置，保留原生状态推进

固定日期2026-11-29。用户授权执行前置vs后置适配对照。225的native_pair__nn AUC65.136535，对原生+.718084；它有8block/2CENTER成本且恢复保护未过。本轮检验移动同一个适配器能否保留定位增量并减少重复候选块，不同时改监督、模型容量、路由或反馈。

## 三组和单因素

原生组固定预训练模型，7block/1CENTER。pre在F6之后、原生已选候选块之前做原147456参数适配，8block/2CENTER。post先执行一次原生已选候选块，在其未recover/未norm的完整template+search token输出上做同结构适配，再沿原recover/norm/CENTER读出，7block/2CENTER。post不是修改CENTER输入的卷积残差，也不是微调定位头。

pre/post均先产生完整原生读出，用它更新下一帧状态，对外输出适配框。原生骨干、原MLP、模板、CENTER、Hann与clip保持；GT仅首帧及离线fit监督/评分。post的模板参考也取该位置的同一template token，这属于唯一的位置变化，不加外部参考或新分支。

## 匹配训练与来源

为避免不同训练卡/数值过程混入位置效应，pre/post均在当前卡独立从同一初始化重训。两fold×两seed×两位置=8模型，每模型256步/batch4，总2048更新8192训练例。旧206 AdamW lr1e-5/wd1e-4/clip1、2GIoU+5L1+focal、原BN eval、最后一步模型均保持；不扫超参。pre训练须逐参数digest精确复现已审208 native_pair matched_spatial，否则停止。post不是加载pre最后权重继续训练。

使用原194实际F6缓存，经207封存sampling按fold/seed/fit源过滤公共配对帧；没有新GT裁剪/增强/随机扰动。194 NPZ/receipt/source SHA与原数据身份核验，208模型身份按225旧加载器校验，225原包及物理manifest/decision精确绑定。两组输入F6、target、支持、初值/draws SHA、参数量、更新数与例数逐项相同。post在冻结候选块之后计算同一损失，只有梯度进入适配器的位置改变；不将额外优化效果归给新模块。

记录真正fit池每组训练前后task，源等权，而非只看变动batch首末loss。所有适配参数必须有有效梯度、原网络保持冻结。缓存模型和前后fit池有独立收据。训练内中断未完成模型从头重跑，完整模型复用；轨迹按视频×位置×seed保存，Ctrl+C后完整单元复用。

原207该冻结run的same_source_runtime=True，所以native训练侧为194原token，不重采任一侧；若来源身份不符直接拒绝。本轮不需要207物理树或212物理树，需要194特征、208模型、225历史轨迹以及七个原图来源。

## 预设比较与解释

唯一主要比较post−native完整AUC，源内平均seed再38源等权，原194 20000次源bootstrap/seed24194。另post−pre、pre−native，报告低IoU、最长失败、原生及pre匹配恢复/好帧损失和新增稳定源失败。逐恢复事件导出身份与保留状态，不以净恢复数掩盖替换损伤。

运行前固定post相对pre的非劣容限0.10 AUC百分点，约为225已有+.718增益的14%，是本轮性能保留的操作标准，不是理论常数或结果驱动阈值；不随结果调整。post−pre名义95%双侧CI下界须大于−.10，才记录非劣通过；不显著不当等效。post对原生CI下界还须为正。两个布尔检查为独立必要证据，不自动授予方法采用；恢复损伤、成本和反复使用开发集限制仍须审核。

## 身份与成本审计

所有组完整parent/reference/next_parent/layer须对应本轮原生。每fold首个held源第一帧验证零初始化pre/post输出与原生精确相同。两个固定源各前4搜索帧共10组arm-seed做单worker串行和双worker独立spawn精确非计时检查。

原生及pre的frame/parent/box/layer/reference/next_parent必须精确桥接225对应原生/native_pair__nn（原生历史无reference/next_parent列时仅比较已有字段）；pre模型state另须精确208。历史全部38源在训练前预检。允许同型号L20首次UUID变化、续跑锁同runtime，任何端点不符均停止，不以近似AUC替代。

后置逐帧必须实际7block/2head，前置8/2、原生7/1，均1crop/1selector。减少block执行不等于已经加速，不将候选层选择固定为L9（沿原MLP实际选层）。

隔离计时在父进程训练后、评价worker启动前单独执行。两个固定源每次最多前40搜索帧，3次重复，每次轮换五个arm-seed顺序；前8帧暖机，不足时保留至少1计时帧。各段从同首帧开始、使用自身流程，不并发GPU工作，CUDA前后同步。所有组使用相同block/head/selector计数与token捕获hook，耗时包含采样、预处理、模型、解码和审计hook，不含reader读图。报告逐源/seed/重复及源等权汇总，不能称无审计部署FPS或普遍加速；并发评价pipeline_ms只为描述。完整输出结构仍需双次CENTER，不能声称单头或压缩已完成。

## 运行与产物

38源，原19/19两fold、2132/2133。190条完整OOF=原生38+pre76+post76，0确认源；8模型2048更新。15表＋decision/manifest自动TXT，单总体进度、默认双worker、日志和原子收据。pre/post匹配训练与计时均纳入执行说明，原实验文件不改。

```bash
cd ~/workspace/paper
bash tools/run_stage226_adapter_placement.sh
```

默认STAGE194_ROOT=output/stage194/module_ablation_v1，STAGE208_ROOT=output/stage208/paired_state_interaction_v1，STAGE225_ROOT=output/stage225/training_state_feedback_v1；继承七图像源ROOT、CHECKPOINT。新STAGE226_ROOT默认output/stage226/adapter_placement_v1，GPU0、workers2。自定义旧路径时设置对应环境变量。

```bash
cd ~/workspace/paper
mkdir -p output/stage226
LOG="output/stage226/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage226_adapter_placement.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG"
tail -f "$LOG"
```

优先回传自动TXT，或查看：

```bash
cat output/stage226/adapter_placement_v1/stage226_policy_summary.csv
cat output/stage226/adapter_placement_v1/stage226_paired.csv
cat output/stage226/adapter_placement_v1/stage226_fit_pool.csv
cat output/stage226/adapter_placement_v1/stage226_latency_summary.csv
```

无论结果保持REVIEW，不自动换主线、采用方法、改非劣界值或开放确认集。适配后置本身不预称创新，价值须由性能保留、恢复保护与实际成本共同建立。

## 本地验证边界

3项完整CPU回归153.937秒通过，先行2项专项11.983秒通过（为同套用例子集）。真实225原包校验、固定配对掩码/空支持拒绝、零初始化前后置精确原生、适配梯度有效/原网络无梯度、7/8块与1/2头实际hook计数、异常hook清理均通过。实际小型仓库CENTER与合成图像上完成8正式模型2048更新、4独立legacy前置控制、190合成轨迹、单/双worker真实spawn与10精确对照、真实fit池前后、短隔离计时、模型/轨迹续用、结果篡改拒绝及15表导出。

Python3.10语法、CLI帮助、Bash语法和diff检查通过。CPU模型为8通道小型夹具，短计时只验证流程；真实192维SGLA、208 PT/194 NPZ、225历史逐帧桥接和L20速度仍待服务器执行。恢复事件无支持时导出空表头，不伪造事件。机器记录results/stage226_local_validation_20261129.json。本机未登录服务器、启动GPU训练、commit或push，旧实验协议代码与结果均保留。
