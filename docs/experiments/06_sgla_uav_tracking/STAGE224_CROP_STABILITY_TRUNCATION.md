# Stage-224：裁剪稳定性 × 截断参照定位四组验证

固定设计日期2026-11-29。用户授权验证思路1和3是否各自有效、是否互补。本阶段取代交接中尚未实现的224 Hann排序建议；不改写223及更早冻结实验。这里固定的是一个最小操作化版本，不预先将两点认定为两个创新点。

## 问题、四组与共同容量

所有组：原生V1骨干、首帧模板、路由、候选层冻结；从原预训练CENTER复制同一个可训练头，BN始终eval。额外统一配置D→4的1×1角点残差，零初始化；五组都使用、训练该残差和整个复制CENTER。它允许修正完整框边界，所有组参数、起始state、训练视图、draws与预算完全相同。没有空间适配器、质量头、搜索父框预测器或额外在线搜索。

| 组 | 稳定性损失 | 部分截断的分类/回归参照点 |
|---|---|---|
| baseline | 无 | 旧完整GT中心 |
| stability | 有 | 旧完整GT中心 |
| truncation | 无 | 实际裁剪内GT交集的中心 |
| joint | 有 | 实际裁剪内GT交集的中心 |

另加同容量、同预算edge_anchor控制：无稳定性约束，只把完整GT中心夹到网格边界内，Gaussian半径及完整框回归不变。该组排除“只要避免全零热图就足够”的朴素解释；四组核心消融之外独立列出，所有五组均看到相同四视图。

另重跑未训练原生作为参照。baseline是**同容量、同增强的训练控制**，不是未适配原生。额外角点通道的贡献在四组内匹配，不能把它归给思路3。

思路3本轮具体化为“裁剪交集锚点＋完整框回归”，不再添加可见框/遮挡掩码/截断标志分支；这仅研究搜索裁剪截断，不研究真实遮挡的语义可见部分或三维补全。标签仍是数据集中原GT框，不臆造画面外物体真实范围。

当前stage18损失在GT中心出裁剪时使用全零热图，但只要框有交集仍保留未截断的完整框回归。新比较只将该有交集情形的热图锚点改为交集中心，热图Gaussian半径仍取完整GT宽高，回归仍用完整GT，避免把热图尺度变化混为锚点收益。完整覆盖下两种锚点应相同；无交集继续作为分类负样本、无框回归。旧全零热图的argmax回归点为第0格，须显式计数，不把它当错误已获因果证明。CENTER offset本来无sigmoid，不能宣称原头绝对无法表示裁剪外中心。

## 一例四视图，共同样本

全38历史开发源、两fold和seed2132/2133延续208；固定194每源48帧，共1824时刻。来源原生预测父框只用于native视图，重新在当前同卡采集四种**真实RGB裁剪的冻结F7/CENTER输入**，不能把223原F6缓存冒充新增裁剪。

1. native：194原父框，要求同帧框重放误差≤0.001px、层相同、resize_factor相同。
2. full：以当前GT中心构造边长ceil(2×max(GT宽高))的名义裁剪。
3. shifted_full：full沿固定方向平移0.15√(GT宽×高)。方向由源组哈希与固定frame决定，四向均衡，不按结果挑方向。
4. cut：与full相同名义边长，将一条裁剪边界置于GT中心，名义保留半框。实际整数窗口/原图边缘可能改变比例，以真实采样记录为准。

GT构造的后三个视图只用于离线训练与条件压力测试，绝不是部署时的裁剪策略。每个时刻全部四视图进入全部四组，不筛掉模型失败样本。实际sample_target窗口按其round/ceil与原生右下边界行为确定，排除padding的有效支持；分类为full/partial/absent，附实际覆盖比例。该比例是几何交集，不是语义可见率。真实GT坐标仍按现有原生浮点map_box_back的逆映射，不偷偷修改冻结解码；记录实际整数支持边界在该标签坐标下的位置。

所有组使用相同完整框2GIoU＋5L1和focal。训练时只允许用标签选择回归格点；预测、在线Hann选点和完整轨迹都不接受GT热图。实际支持无交集（包括GT全在padding中）在四组均强制零热图、无回归。残差加在原生每格角点，排序两端后转换回size/offset，因此沿用原生cal_bbox/clip_box接口。每源第一个固定时刻的四视图做零残差头读出控制，共152例，框误差须≤0.001px，并导出实际最大误差；非位级相同。

## 思路1的有限差分操作

只对full/shifted_full都完整覆盖GT且实际原点距离至少1px的配对施加约束，其余仍保留普通监督。以本组**预测分数×原生Hann**选出的框（不使用GT选点）映射到原图，约束两者角点之差除以实际裁剪原点位移d：

`L_stability = mean SmoothL1((B_full−B_shifted)/max(d,1px), 0)`。这里使用图像边界clip_box之前的原图角点，避免边界截断将不同原始预测伪装成一致；固定读出和在线反馈仍按原生clip_box执行。

该操作是有界配对敏感性正则，不是对整数crop/argmax求真实Jacobian。argmax离散点不反传，稳定性梯度进入被选格点的size/offset分支与共同角点残差，不直接训练选峰分数；focal正常监督分数。权重固定1，不扫权重。稳定但错误的预测仍由普通GT损失惩罚。记录配对支持及预定1/2/256步稳定性→可训练参数梯度；启用组至少一次非零，否则执行不成立。

## 训练、评价与统计

20模型=（4组核心＋1组edge控制）×2fold×2seed；每模型256更新，每步源等权抽一个fit源的一个时刻，四视图合计batch4。AdamW lr1e-5/wd1e-4/clip1。总5120更新、20480训练视图；所有组同draws/初始化/活跃参数，原网络与BN摘要不变。模型保存固定最后一步，不选checkpoint、不早停；训练内中断未完成模型从头重跑，完整模型/缓存/轨迹有哈希收据可复用。

完整真实fit池训练前后计算task、consistency、regression、focal、支持与零热图数，不以变化batch的首末loss判断收敛。另所有38源的四视图固定读出，分fit/held、full/partial/absent，零支持不填零。controlled cut的收益不称自然失跟恢复，也不从GT构造的裁剪上界推断部署效果。

所有组训练冻结后：全38源自身预测轨迹，native38＋五组×双seed×38=418条完整OOF。GT只用于首帧初始化与轨迹结束后评分，不在在线循环做可见性判别/锚点选择。原生Hann与一裁剪、6共享块+1候选块、1selector、1CENTER实际执行审计保持。在线只替换原头get_score_map为复制头＋共同残差，返回兼容的score/size/offset；原cal_bbox执行最终预测。

先在两个固定源、每条前4搜索帧，做22个串行/独立spawn双worker匹配对；所有非计时数组须精确相同。默认双worker全视频，单总体进度。并行墙钟或pipeline_ms不称隔离FPS/加速倍数。

唯一主要比较为held完整轨迹joint−baseline AUC，源内先平均seed、再38源等权，沿既有20000次源bootstrap与leave-one-out。思路1简单效应stability−baseline及joint−truncation；思路3简单效应truncation−baseline及joint−stability；同时给差中差。额外truncation−edge_anchor用于判断交集锚点是否超越简单边界夹取，joint−edge_anchor为联合支持。先看全轨迹，再用固定可见条件解释；不要求交互必须超加和，也不因joint最好就称两点独立有效。

支持指标：低IoU、最长失败、原生匹配恢复丢失、原生好帧损失、每视频新增稳定失败及逐seed。固定状态报告IoU/good/severe/原生好框变严重。两点若只对同一队列有替代效应，应按一个方法的设计解释；只有各自条件简单效应及完整轨迹支持，才讨论互补。

若joint对同增强baseline无可靠增量，或稳定性仅提高框一致而损伤定位/恢复，不进入自动调参；先按真实fit池区分是否执行/优化有效。若只有一个因素有效，另一个降为配套或停止。即使主要比较通过，也需原生比较、尾部损伤和后续独立确认，不能以当前开发集认定新方法完成。

## 来源、运行与结果

原194物理缓存、208已审来源/分组/代码、223已审原包SHA绑定；只允许原L20同型号首次UUID变化，其余运行环境差异按既有规则拒绝，续跑要求同一完整runtime。原代码/协议不改，独立新目录。需要服务器可读原始图像和七来源，不能仅拷贝末端CSV。

在已激活服务器环境、Git同步本次新增文件后：

```bash
cd ~/workspace/paper
bash tools/run_stage224_crop_factorial.sh
```

继承STAGE194_ROOT、STAGE76/89/93/121/170/188/191_ROOT与CHECKPOINT；STAGE224_GPU默认0、STAGE224_WORKERS默认2。默认output/stage224/crop_stability_visible_anchor_v1。

后台：

```bash
mkdir -p output/stage224
LOG="output/stage224/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage224_crop_factorial.sh > "$LOG" 2>&1 < /dev/null &
echo $! > output/stage224/run.pid
echo "$LOG"
tail -f "$LOG"
```

自动生成14表＋decision＋manifest的单TXT。优先查看：

```bash
cat output/stage224/crop_stability_visible_anchor_v1/stage224_policy_summary.csv
cat output/stage224/crop_stability_visible_anchor_v1/stage224_paired.csv
cat output/stage224/crop_stability_visible_anchor_v1/stage224_fit_pool.csv
```

本地：`python -B tools/test_stage224_crop_factorial.py`（需真实CPU Torch，不能把跳过当通过）。合成CENTER测试不是服务器收益验证；真实训练/完整轨迹目前未运行。研究范围是裁剪稳定性与可见交集参照，不预先声称创新或替代已有截断/一致性方法。
