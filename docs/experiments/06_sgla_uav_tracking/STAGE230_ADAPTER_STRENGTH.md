# Stage-230：冻结后置适配器，固定修正强度减半

固定日期2026-11-30。用户授权执行“适配强度”单因素实验，先搁置66.9复现差距。本轮不生成新研究方向、不重跑idea-spark，不把普通收缩预称创新。沿226原权重、原生搜索状态推进和228部署函数，只新增固定α=.5；不训练、选seed/fold或扫描更多α。

## 唯一变化与端点

F为原生已选候选块的未recover/未norm输出，A(F)为冻结后置适配结果。定义Fα=F+α(A(F)−F)。实现α=.5采用torch.lerp(F,A(F),.5)，在特征上混合，不在预测坐标上插值。α=0直接返回F，α=1直接返回原A(F)，避免端点加减重构引入浮点误差。所有模型权重不改，α是固定标量，不是学习门控。

主三组：native（α0）、half（α.5）、full（α1）。每帧均从原生框推进状态；适配框仅输出。半强度与完整后置都执行7block/2CENTER，原生7/1，不改MLP/Hann/clip/裁剪/模板，不宣称变快或参数压缩。两个固定序列的首搜索帧，逐模型核α0精确原生；完整full轨迹精确桥接已审226/229逐帧parent/boxes/reference/next_parent/layer/frame_id。新半强度轨迹须保持完整原生状态链。任何不一致停止，不放宽容差。

## 两个固定队列

开发主评价：原38源，原19/19 OOF模型对应关系、双seed，共190轨迹=38 native+76 full+76 half。原生及full共114条逐项绑定226物理NPZ/receipt/SHA。只有half为新增方法条件，不接续或修改任何权重。不访问VisDrone已消费28确认源。

UAV123探索评价：沿229全123序列、91图像目录来源代理，每位置保留原两fold双seed的四个独立模型，共1107轨迹=123 native+492 full+492 half。原生/full共615条绑定229物理输出，图片与GT沿229原manifest读取并校验。该数据已被观察，本轮明确是探索分析，不是新未见确认，不选择最好模型、不按结果删源。不根据开发结果改变UAV123方案；默认脚本依次执行两个队列，开发质量为负也继续探索队列，程序控制错误则停止。

## 预设统计与解释

开发主要比较half−full完整轨迹排初始化AUC。源内先平均双seed，再38源等权；20000次源bootstrap/seed24194，名义95%CI下界>0才标记主要提升。不能只因靠近原生或损伤缩小而宣布主要通过。

同时报告half−native是否仍有正增益（AUC CI下界>0）、half−full原生好帧IoU下降正部是否减少（CI上界<0）。三项布尔分开报告，不以保护指标替代AUC，不事后加非劣阈值。half−native、full−native及有效IoU/低IoU/好帧损失为支持比较，总15配对，未多重校正。

UAV123先同path同模型内平均序列，再平均四模型，最后91path等权，bootstrap以path为单位，所有区间标exploratory。另报123序列等权和各模型摘要；91path是来源代理，不能证明独立原始录像。原生首帧IoU1的常规序列分数另列official_style_auc，主分数仍排初始化；无效GT保留success分母、不计成功，有效IoU/低IoU均值按有效支持，沿229原口径。

如果半强度在开发中保留对原生增益且减少好帧损伤，可作为强度控制研究的依据，但不自动证明优于full；若收益损伤一起缩小，只是普通收缩取舍；若半强度仍无迁移收益，不能继续凭目标域扫描α。即使UAV123探索改善，也需另留新评价数据验证新方法。本轮不新增逐恢复保护模块，不能以好帧损失推算恢复事件数量。

## 运行、来源与恢复

需要原checkpoint与226完整物理模型/轨迹、七个原开发数据树；UAV123队列另需229物理run/原始TXT和UAV123图像。无需194/208训练缓存或227确认数据。冻结原协议/代码不改；主/探索输出分别保存独立manifest/runtime/源收据。允许首次同型号GPU UUID变化，之后同run锁runtime，完整视频×模型×α原子缓存，Ctrl+C后完整单元复用，未完成单元重跑。

默认STAGE230_ROOT=output/stage230/fixed_post_strength_v1，下面分dev与uav123两子目录。GPU0、单进程batch1/float32，全部预训练模型先装CPU，当前适配器驻GPU。脚本不联网、不安装依赖，总体进度按搜索帧推进，端点探针在计时外且不作性能计时结论。

```bash
cd ~/workspace/paper
bash tools/run_stage230_adapter_strength.sh
```

默认两队列按固定顺序运行。仅开发或仅探索分别设置STAGE230_COHORT=dev/uav123；这只是分开调度，不改变统计计划。后台：

```bash
mkdir -p output/stage230
LOG="output/stage230/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage230_adapter_strength.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG"
tail -f "$LOG"
```

每队列11表+decision/manifest自动TXT，回传stage230_dev_results_*.txt与stage230_uav123_results_*.txt。开发：scope4/identity4/source_replay114/seed_video190/source_model190/group_metrics114/summary3/paired15/sequence_equal3/model_summary9/execution1；model_summary按实际fold/seed为9行（native1+half4+full4），每适配模型覆盖自己的19源。探索：scope4/identity8/source_replay615/seed_video1107/source_model819/group_metrics273/summary3/paired15/sequence_equal3/model_summary9/execution1。仅后置4权重参与，原加载器校验全部8权重后其余移CPU。

本机无CUDA或实际226/229数据树，真实AUC/保护改善待服务器观察。不自动采用新强度、改后续方法、训练、commit或push。

## 本地验证

3项完整CPU测试65.462秒通过：真实小型仓库CENTER、原始public backbone/track函数体，六路由的α0/α1精确端点、半强度特征公式/模板token保持、原权重digest不变与非法强度拒绝；两队列共190+1107合成完整轨迹、114+615历史桥接、11表/队列、全部分组和配对；源229原包SHA拒篡改、缺模型格点拒绝、共享path聚合、完整单元续用和输出篡改拒绝。合成每序列2搜索帧、8维token，不是实际192维SGLA性能结果。Python3.10语法、CLI帮助、Bash语法与diff检查通过。[机器记录](results/stage230_local_validation_20261130.json)。
