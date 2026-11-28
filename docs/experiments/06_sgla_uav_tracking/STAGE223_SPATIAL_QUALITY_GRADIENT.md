# Stage-223 空间定位质量梯度路径对照

日期2026-11-29。Stage-222已完成大类诊断，本轮进入最小SGLA内部模块实验。只评价固定原生父框/F6缓存上的当前定位，不能称完整轨迹AUC、状态反馈收益或恢复成功。不再增加父框修正器历史/容量，不使用PPO，确认集封存。

## 唯一主要问题与控制

同一个IoU质量监督，回传空间适配器是否优于只训练质量头？三组：

- localization：复现原208 own_pair/matched空间定位任务，质量残差保持0。
- detached：相同适配器定位任务，新增质量头只接分离梯度的搜索特征。
- joint：相同头/标签/参数/初值/日程，质量梯度进入空间适配器。

为复现已有训练机会，三组均从原208同seed的**新鲜零输出残差初值**开始，而非额外延训已有208权重。适配器为147456参数；质量头为192→1的1×1卷积、193参数，零初始化。detached/joint同147649可训练参数，localization仅适配器可训练、仍执行零质量头用于同预算读出。该控制不能称三组可训练参数完全相同。

质量分数沿194的精确零残差重构：native score作为detach基准，logit上加质量卷积后sigmoid，减去零残差重构误差再加原图，保留原Hann窗/argmax。joint只通过新卷积的特征输入回传，旧score在质量损失中detach；原定位loss仍走原分支正常梯度。不能把native高响应自动解释成概率或框IoU。

标签复用194 dense_quality：冻结CENTER的size/offset对应实际图像解码、裁剪和旧整数IoU规则；标签对几何detach，禁止通过标签反传。均匀全格点MSE权重1与原2GIoU+5L1+focal相加；不额外挖难例/改损失以混淆梯度路径。大量低质量格点的影响是本原型局限，不预设它已解决。

## 来源、训练和GPU绑定

沿194/207/208的38开发源、两fold各19 fit/held、2132/2133，固定207双提供轨迹共同完整覆盖支持，仅取own_pair fit训练，不根据222四类筛选训练源/测试帧。原7来源绑定GT/帧表。194原生F6缓存（若207曾同卡重测则统一用207 native_replay）作为全部fit/held评价输入，不重新采集其中一侧。评价帧沿194已有sample_frames，不声称与222向前留一帧的216选择逐点相同；222是确定研究方向的来源，本轮不使用其类别标签训练。

固定222已审包原字节SHA、指纹与七表；208已审包与207/194来源、fold/entries一致。物理207结果和194特征收据逐一绑定，重算207配对支持/抽样须精确等来源表。208仅提供已审训练设计/历史控制摘要，本轮不载入其学生权重。原任务模型最终adapter摘要与历史208比较如实记录，但新GPU下不以历史训练位级一致作为主比较门槛；同卡localization与detached的最终adapter必须**精确一致**，否则质量头可能通过全局clip等途径干扰了控制。

12模型，各256步×4例=3072更新/12288监督机会；AdamW lr1e-5、wd1e-4。原模型全部eval/frozen，选层仍读未适配F6；只执行该原生所选候选块，不遍历六层。适配器与质量头分别clip norm1，防止detached组质量梯度改变适配器clip比例。1/2/256步测quality→adapter最大梯度，joint至少一项>0，detached/localization精确0，质量组头梯度必须有效。所有组初始完整state/适配state、draw/监督机会相同；冻结原模型digest不变，非有限立即失败。

需要原checkpoint和GPU执行冻结候选块及训练。允许原208同型号L20更换UUID，首次封存当前卡，续跑必须同一完整runtime；GPU型号/软件/配置/模型身份改变均停止，不静默复用模型。真实图像reader不调用、无新裁剪/前缀，不开放新整段轨迹。不同型号需另立对照，不能关闭身份校验。

## 固定状态评价与判读

每个模型评价全38源原生父框缓存，在fold内标fit/held；源组平均两个seed后等权。每点重算原生selector和raw候选，层必须精确一致，原生解码相对缓存误差<=0.001px（已有解码数值容差），记录误差不冒充位级相同；同裁剪适配网格，比较原标准Hann选框、新质量残差Hann选框与dense-best。GT仅在决策后计算指标，评价不输入GT heatmap。每点2候选block/2CENTER/1selector/1quality head，0新前缀/裁剪；这些是缓存计算成本，不换算完整在线FPS。训练按所选层数记batch调用/样本，梯度probe额外反传成本单列说明，不声称同延迟。

唯一主要比较held joint−detached的mean output IoU。支持比较joint/定位控制、detached/定位控制，以及standard IoU、dense-best、quality读出增量、好框/严重比例、原生好帧截断损失与误改为严重比例。原生好帧损失按所有采样点归一化（非仅好帧分母）；严重原生样本与正常样本的后续分层只作解释，不替代全源主要结果。名义源bootstrap不能当独立确认。

需看到主要增量跨seed/源支持、对原任务控制有实际改善且原好帧损伤可接受，才值得另立完整轨迹反馈验证；不自动采用，不在held扫阈值/质量权重。若无相对detached和原任务的增量则停止本原型，不追加历史/新规则解释成功。该质量监督概念有既有工作，不预先宣称创新已成立。

八表scope12/training3072/control_replay4/cells21888/group_metrics456/policy_summary6/paired54/execution1（假定每源48点）。fit/held cells各10944；总体进度24961步。0新图像/完整轨迹/确认源，有真实GPU候选推理和训练。本机CPU合成网络检查仅用于管线，不代表真实效果。

## 运行

同步后服务器已激活环境，在仓库根目录运行：

```bash
bash tools/run_stage223_quality_gradient.sh
```

继承STAGE194_ROOT、STAGE207_ROOT、七来源、CHECKPOINT；STAGE223_GPU默认0，默认输出output/stage223/spatial_quality_gradient_v1。单GPU顺序完成训练/缓存读出，以一个总体进度条显示；本轮没有完整视频worker，不混入并行时序因素。完整训练checkpoint和readout NPZ可按同输入续用；不自动清锁、不覆盖不同manifest。

```bash
mkdir -p output/stage223
LOG="output/stage223/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage223_quality_gradient.sh > "$LOG" 2>&1 < /dev/null &
echo $! > output/stage223/run.pid
echo "$LOG"
tail -f "$LOG"
```

正常结束自动输出八表/decision/manifest的stage223_results_*.txt。Ctrl+C只退出tail。真实训练/缓存评价尚未运行。
