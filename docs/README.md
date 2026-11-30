# 实验说明索引

Stage-233已实现训练保护单因素：baseline独立重训226 post，protected仅加逐例任务损失相对冻结原生的单边正部，λ1/不扫参；保留旧batch任务、同初始化/draws/256×4、8模型2048更新，baseline权重须精确226。默认开发190→冻结UAV123探索1107，0目标训练，原生反馈/双头不变；主要protected−baseline AUC，损伤/恢复与预设.10保留界值另列，不把GT监督代理当部署IoU保证。16表TXT/离线后台、完整单元续用。3项CPU测试189.351秒通过，含真实CENTER梯度、4独立旧控制、新8模型、两完整合成队列及拒篡改；真实GPU仍待服务器，不代启动/commit/push。[协议与运行](experiments/06_sgla_uav_tracking/STAGE233_LOSS_PROTECTION.md) · [本地核验](experiments/06_sgla_uav_tracking/results/stage233_local_validation_20261130.json)

Stage-232真实CPU诊断已复核：主held/full平均乐观偏差+.004245 IoU、名义区间跨零；探索+.010691区间正。oracle−full收益96%左右位于原生好帧，但oracle−native收益也约95%位于好帧，full开发净收益/目标域净损伤均主要发生于此。不能一律关闭好帧适配；应识别有益/有害修正。开发分箱有粗排序，探索收益校准失配；未独立归因过拟合或OOD。15表/七类汇总与12配对复算差0，四旧解重构0差及目标数组精确为服务器报告，本机绑定原SHA，0新训练/推理/图像。未自动233或commit/push；以下待运行叙述为历史。[完整复核](experiments/06_sgla_uav_tracking/STAGE232_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage232_review_audit_20261130.json)

Stage-232已实现纯CPU缓存诊断：分解oracle收益、核fit/held/UAV123预测偏差与固定fit校准箱/特征偏移，重算4原闭式解和目标参数逐数组核验，旧动作/AUC重放。644案例/15表、原子续用/离线后台，0新图像/推理/GPU/新门控或适配训练，无checkpoint/Torch要求。3项NumPy CPU测试17.676秒通过，含全合成流程、源NPZ、空箱、错误参数拒绝。本机无服务器物理缓存，真实诊断待运行。[协议与入口](experiments/06_sgla_uav_tracking/STAGE232_GAIN_DIAGNOSTIC.md) · [本地核验](experiments/06_sgla_uav_tracking/results/stage232_local_validation_20261130.json)

Stage-231真实可选择性已复核：开发oracle−fit_best/full+.8103，但probe−fit_best−.0191名义区间负，probe−同预算打乱+.0031区间跨零，触发98.64%。UAV123探索probe−full+.0254小正，但低于half−.0813、对原生无增益、触发95.70%；oracle空间+1.1544。当前4响应信号+线性探针不足以支持实用门控，不否定所有在线信号。两队列9表/570与3567摘要全部汇总配对复算差0，源230固定控制精确；目标域探针来源/阈值声明一致，原coef数组未取得。232未启动。[完整复核](experiments/06_sgla_uav_tracking/STAGE231_RESULTS_REVIEW.md) · [开发核验](experiments/06_sgla_uav_tracking/results/stage231_dev_review_audit_20261130.json) · [探索核验](experiments/06_sgla_uav_tracking/results/stage231_uav123_review_audit_20261130.json)

Stage-231已实现同状态选择上限/净收益可预测性诊断：复用230候选，原生4响应标量→固定ridge线性探针，19fit训练/19held评价，UAV123冻结加载开发探针、GT只作评分/oracle。新增38 native+152fit轨迹，目标域123 native；适配器0更新、CPU探针4拟合。8政策含fit最佳固定/低置信/同动作数离线打乱/oracle，主probe−fit_best AUC，9表TXT/队列。4项CPU完整测试40.304秒通过，含两合成队列、目标域参数精确复制和无GT动作泄漏；真实GPU待服务器。[协议与入口](experiments/06_sgla_uav_tracking/STAGE231_SELECTABILITY.md) · [本地核验](experiments/06_sgla_uav_tracking/results/stage231_local_validation_20261130.json)

Stage-230两队列结果已复核：开发native/half/full64.4185/64.8985/65.2741，主half−full−.3756、名义区间全负；half仍超原生+.4801，保留56.1%增益。UAV123探索half−full+.1067区间正，但half−native+.0090区间跨零；未建立跨域增益或等效。好帧损伤开发/探索约减38.04%/38.84%，四模型方向一致；双头成本未变。22表及两队列190/1107摘要汇总配对复算差0，历史原生/full精确。建议先核选择净收益可预测性，不直接加门控/扫α。以下待运行描述为历史。[完整复核](experiments/06_sgla_uav_tracking/STAGE230_RESULTS_REVIEW.md) · [开发核验](experiments/06_sgla_uav_tracking/results/stage230_dev_review_audit_20261130.json) · [探索核验](experiments/06_sgla_uav_tracking/results/stage230_uav123_review_audit_20261130.json)

Stage-230已实现固定半强度后置对照，取代未实现的原生复现审计建议：冻结权重/0训练/不扫α，只新增特征α.5，原生状态推进保持。开发38源OOF190轨迹主half−full AUC，UAV123全123序列/91path1107轨迹另列探索；原生/full精确绑定226/229，端点与状态链/SHA/续跑、每队列11表TXT/离线后台。3项CPU回归65.462秒通过，含六路由精确端点、两合成全队列与篡改拒绝；真实GPU待服务器。[协议与入口](experiments/06_sgla_uav_tracking/STAGE230_ADAPTER_STRENGTH.md) · [本地核验](experiments/06_sgla_uav_tracking/results/stage230_local_validation_20261130.json)

Stage-229真实UAV123结果已复核：91path等权native/pre/post AUC66.176229/66.173396/66.078547，主post−native−.097683、名义CI[−.230614,+.036026]、42正49负，跨域正增益未建立。post−pre−.094849、CI[−.139279,−.051058]、28正62负1平，四模型对pre均负。序列等权同方向，原生含首帧66.514288对齐旧66.5143。11表与1107摘要全部汇总配对复算差0、8权重来源精确。保留VisDrone收益与228成本事实，不能称通用定位改进；未设非劣，不把跨零解释等效。以下待运行描述为历史。[完整复核](experiments/06_sgla_uav_tracking/STAGE229_RESULTS_REVIEW.md) · [机器记录](experiments/06_sgla_uav_tracking/results/stage229_review_audit_20261130.json)

Stage-229已实现完整UAV123冻结迁移：沿226八权重、0训练/选模/调参，123序列按91共享目录来源代理统计，1107完整轨迹。主post−native排初始化AUC源组bootstrap，另报序列等权/含首帧；18原始public track与228路径精确控制、状态链/SHA/续跑、11表TXT与离线后台。UAV123历史已做原生复现，不称未见独立确认，预训练重叠未核。3项真实小CENTER CPU测试38.433秒通过，含123合成序列/1107轨迹/源聚合；真实GPU待服务器。[协议与运行](experiments/06_sgla_uav_tracking/STAGE229_UAV123_TRANSFER.md) · [本地核验](experiments/06_sgla_uav_tracking/results/stage229_local_validation_20261130.json)

Stage-228真实部署结果已复核：原生/pre/post纯跟踪4.5399/6.5709/6.2036ms，主post/pre比.944035、名义CI[.940026,.947688]、38源全更快，约降5.60%；含热缓存读图约降2.71%。post仍比原生慢36.77%纯跟踪/13.12%含读图，两位置同147456额外参数，不称压缩或原生加速。190轨迹精确报告绑定226，950单元、9表/114源/3汇总/12配对复算差0，单会话0复用。228完成，建议冻结后跨数据集评价，以下待运行描述为历史。[完整结果](experiments/06_sgla_uav_tracking/STAGE228_RESULTS_REVIEW.md) · [机器复核](experiments/06_sgla_uav_tracking/results/stage228_review_audit_20261130.json)

Stage-228按最新授权实现冻结部署成本验证：沿226八权重与38源OOF，0训练/确认源；无审计函数路径先190完整轨迹精确桥接，再950隔离计时单元。报告纯跟踪/含热缓存读图median/P95、峰值显存和单模型参数，主post/pre源级延迟比CI上界<1才记录加速。4项CPU完整测试49.329秒通过，含原始公开前向/track、真实小CENTER、6路由/190轨迹/950单元/复用与篡改拒绝；9表TXT、离线后台、总体进度。真实GPU待服务器运行。[协议与入口](experiments/06_sgla_uav_tracking/STAGE228_DEPLOYMENT_COST.md) · [本地核验](experiments/06_sgla_uav_tracking/results/stage228_local_validation_20261130.json)

Stage-227真实组外确认已复核：28源、8冻结权重/0训练、252完整轨迹，native/pre/post AUC60.1153/61.1422/61.2716；主增量+1.15628、名义CI[+.70890,+1.61922]、24正4负。post−pre+.12937区间为正、预设非劣通过，四模型方向一致。13表/84源指标/3汇总/21配对/9模型复算差0。恢复丢失pre3→post5条模型记录，全面保护仍有交换；无新增稳定源失败。28源已消费，同VisDrone组外确认；保留后置路线实证核心，新颖性待对照，本轮无新隔离计时。以下待运行描述为历史。[结果与下一步](experiments/06_sgla_uav_tracking/STAGE227_RESULTS_REVIEW.md) · [机器复核](experiments/06_sgla_uav_tracking/results/stage227_review_audit_20261130.json)

Stage-227已按用户授权实现无需联网的28源冻结确认：8冻结权重、0训练、252完整轨迹，四模型独立预测后源内平均，不融合/挑选。协议先锁定、读确认内容前记启用状态，之后清单按已使用处理；原79清单不改。输入与模型SHA、原生状态链/恢复事件、18独立spawn对照，13表TXT/总体进度/断点复用。5项CPU测试64.307秒通过，真实服务器确认待运行。[离线与后台入口](experiments/06_sgla_uav_tracking/STAGE227_FROZEN_CONFIRMATION.md) · [核验记录](experiments/06_sgla_uav_tracking/results/stage227_local_validation_20261130.json)

Stage-226真实结果已复核：post/pre/native AUC65.2741/65.1365/64.4185，主增量+.85566名义区间为正、30正8负；post−pre+.13758区间为正，预设非劣通过。后置7block/2head，隔离审计延迟对pre少5.50%，仍慢于原生；补回1条原生恢复seed记录但丢2条前置已有恢复，保护未全过。15表统计复算差0，114历史摘要精确，保留后置单模块正向候选；227未启动。[结果与研究判断](experiments/06_sgla_uav_tracking/STAGE226_RESULTS_REVIEW.md) · [机器复核](experiments/06_sgla_uav_tracking/results/stage226_review_audit_20261130.json)

Stage-226已实现适配位置单因素对照：原生/pre-F6/post候选块输出，原生状态推进保持。两位置同初值/147456参数/配对支持/draws/256×4在当前卡重训，pre须精确208；8模型2048更新、190完整OOF、10独立spawn对照、15表TXT/总体进度/续用。后置7block/2head，前置8/2；真实fit池前后与逐恢复事件、父进程单模型隔离计时，主post−native，预设对pre非劣.10 AUC百分点。3项完整CPU测试153.937秒通过，含真实独立spawn/同预算训练/前置控制复现，真实GPU待运行。[协议与服务器入口](experiments/06_sgla_uav_tracking/STAGE226_ADAPTER_PLACEMENT.md) · [本地核验](experiments/06_sgla_uav_tracking/results/stage226_local_validation_20261129.json)

Stage-225真实结果已复核：主own_nn−native_nn−.02604区间跨零，原生反馈下未建立自身训练增量；mm下来源增益+2.67959，差中差+2.70563名义区间为正，支持反馈条件性。新native_nn AUC65.1365，对原生+.71808、29正9负，但仍丢4条原生恢复记录且增加双路计算。12表与完整统计复算差≤3.55e−15，266历史摘要精确；保留正向参照，尚无最终采用/独立确认，226未实现。[结果与主线修正](experiments/06_sgla_uav_tracking/STAGE225_RESULTS_REVIEW.md) · [机器复核](experiments/06_sgla_uav_tracking/results/stage225_review_audit_20261129.json)

Stage-225已按最新授权实现冻结训练状态来源×在线反馈，补齐native_pair适配器＋原生状态推进；优先于224微调排障。8冻结权重，0训练，342新完整OOF/18串与独立spawn对照，原生/两mm/own_nn历史端点精确核验，两nn状态链精确原生；默认同L20首次UUID可变、续跑runtime锁定。12表TXT、总体进度、断点复用；6项CPU测试73.696秒通过，含真实独立spawn合成完整流程，真实GPU待运行。[协议与服务器入口](experiments/06_sgla_uav_tracking/STAGE225_TRAINING_STATE_FEEDBACK.md) · [本地核验](experiments/06_sgla_uav_tracking/results/stage225_local_validation_20261129.json)

Stage-224真实结果已复核：原生/baseline/stability/truncation/joint/edge AUC64.4185/58.1960/58.1405/58.5575/58.6025/58.4383，主joint−baseline+.4065区间跨零，joint对原生−5.8160且新增五源失败。训练/梯度执行有效，但cut截断IoU未超baseline；固定历史改善没有转化为自身闭环能力。14表、12160组/126汇总/705配对复算差0，原包归档。暂停本版，不认定两个有效贡献；下一步仅建议先核共同微调损伤，未启动新阶段。[结果与建议](experiments/06_sgla_uav_tracking/STAGE224_RESULTS_REVIEW.md) · [机器复核](experiments/06_sgla_uav_tracking/results/stage224_review_audit_20261129.json)

Stage-224稳定性梯度检查已修复为probe_v3：原图包含判定修正float32覆盖率误排除，整数窗口配对、有效步自适应探测；真无支持或全程零梯度仍停止并保存诊断。可从已知identity_v2根严格核验导入原始F7，仅重算支持字段，各组模型重训，默认独立probe_v3输出。完整13项CPU回归185.727秒通过，真实L20复跑待验证。[修复与缓存复用命令](experiments/06_sgla_uav_tracking/STAGE224_SUPPORT_PROBE_FIX.md) · [核验记录](experiments/06_sgla_uav_tracking/results/stage224_support_probe_fix_validation_20261129.json)

Stage-224零头控制已修复为identity_v2：零残差用差值重构精确保留原size/offset，核验/固定读出改为在线batch1和原生Torch/Python解码顺序；0.001px容差不变，逐视图失败诊断先落盘。6项完整CPU回归＋2项定向检查通过，真实L20复跑待验证。默认改为独立output/stage224/crop_stability_visible_anchor_identity_v2，旧输出/协议不改、不删缓存。[修复与重跑命令](experiments/06_sgla_uav_tracking/STAGE224_ZERO_IDENTITY_FIX.md)

Stage-224现按用户新授权验证裁剪稳定性×截断交集锚点，取代未实现的Hann排序建议。四组核心＋同容量边界夹取控制，复制CENTER＋共同零角点残差、同四视图/初值/256×4预算，冻结骨干与原生路由；20模型5120更新，新增四裁剪缓存后做418完整OOF，含22组串/独立spawn核验、真实fit池前后指标及14表TXT。真实GPU尚未运行。[协议与服务器入口](experiments/06_sgla_uav_tracking/STAGE224_CROP_STABILITY_TRUNCATION.md)

Stage-223真实结果已复核：held原任务/分离/联合IoU .665567/.665243/.665266，主增量+.00002289区间跨零，对原任务仍负。梯度和控制有效，联合/分离选择格点全同；误改已有适配好框，未进入反馈。八表/456组/6汇总/54配对复算差0，四控制权重/152读出精确208。按预案停止MSE原型；其原224排序建议已被上方用户新授权替代。[结果与下一步](experiments/06_sgla_uav_tracking/STAGE223_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage223_review_audit_20261129.json)

Stage-223空间质量梯度路径对照已实现，真实GPU缓存训练待运行。同初值/数据/预算比较原定位、分离质量、联合质量；分组clip保证分离组不间接改适配器，实测梯度与调用。38源双seed12模型3072更新，固定194/207原生父框，0新图像/完整轨迹。3项真实CPU CENTER合成测试通过；总体进度、后台和八表TXT，未观察真实新收益。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE223_SPATIAL_QUALITY_GRADIENT.md) · [本地验证](experiments/06_sgla_uav_tracking/results/stage223_local_validation_20261129.json)

Stage-222真实结果已复核：主提供历史raw严重偏离969条、19源；源等权四类.58%适配已好、58.42%未完整覆盖、20.79%覆盖无好网格、20.21%覆盖漏读。七表及304组/15汇总/4主描述复算差0，无新AUC。覆盖缺口不等于最早原因，不据此盲目扩大裁剪；建议223检验质量监督回传空间适配器对同头detached控制的定位增量，先固定搜索状态，再独立验证反馈，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE222_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage222_review_audit_20261129.json)

Stage-222固定留出状态定位证据审计已实现，真实CPU缓存待运行。38源双seed四历史14592点，主两历史7296点；raw偏离下区分适配已好、未完整覆盖、覆盖无好网格、覆盖漏读，源等权/零分母显式缺失。绑定215/216当前框和221误差，dense仅适配分支。5项CPU测试及语法检查通过；总体进度、后台入口、自动七表TXT，0训练/图像/GPU/新轨迹。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE222_LOCALIZATION_EVIDENCE.md) · [本地验证](experiments/06_sgla_uav_tracking/results/stage222_local_validation_20261129.json)

Stage-221导出结果已分析：当前定位误差模长.656166、真实运动.031824，主要差+.624342、36/38源为正，但中位差+.088186，不能把量级比当失跟因果占比。九表与汇总/来源统计已核；桌面原文件归档时已不可读，原包归档与独立帧表核验待补。建议222沿全源固定held状态核裁剪覆盖、同分支网格/读出及raw与adapted关系，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE221_RESULTS_REVIEW.md) · [会话核验](experiments/06_sgla_uav_tracking/results/stage221_review_audit_20261128.json)

Stage-221监督标签分解已实现，真实CPU缓存待运行。原标签分为当前定位误差与真实帧间运动，共同归一化并保留交互/抵消及无效支持；冻结220模型，2280组原loss/动作须精确复现。4项本地CPU测试通过，九表TXT/总体进度/后台，0训练/新图像/GPU/完整轨迹；不是新方法成绩。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE221_TARGET_COMPONENTS.md)

Stage-220真实结果已复核：history−geometry仅−.00001485、名义区间跨零、双seed异号；对zero也无明确收益。真实历史对错配有微小支持，动作非零、无梯度裁剪；九表/30均值/12配对复算差0，912导出loss精确219。按预案暂停增强该映射，建议221分解监督标签的当前定位误差与真实运动，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE220_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage220_review_audit_20261128.json)

Stage-220二阶因果历史对照已实现，真实CPU训练待运行。geometry8/history11/fit错配历史训练同网络与预算，保留zero/恒速度；38源双seed四历史，912当前几何/zero损失须精确219。4项本地CPU测试通过，九表TXT、总体进度/后台/续用，无新图像/GPU/完整轨迹。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE220_CAUSAL_HISTORY.md)

Stage-219真实结果已复核：geometry对full held误差−.0313187、名义区间负、33源有利，但对zero+.0001217区间跨零；只视觉重现held损伤，当前仍无可采用收益。八表/24均值/10配对复算差0，四full权重及912损失精确218。建议220检验超出隐含一步位移的二阶因果历史，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE219_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage219_review_audit_20261128.json)

Stage-219固定MLP输入分块对照已实现，真实CPU训练待运行。完整392/几何8/视觉384同初始化、fit归一化/draws和训练预算，移除块标准化置零；12模型3072更新，full权重及912来源loss须精确218。3项本地CPU测试通过，无新图像/GPU/完整轨迹，八表TXT/总体进度/后台入口。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE219_INPUT_BLOCKS.md)

Stage-218真实结果已复核：线性held损失.285697，高于MLP .263218与zero .231778；主差+.0224785、名义区间正、双seed同向。可训练常数未建立收益，减少参数没有解决泛化。八表/30均值/8配对复算差0、912来源导出loss精确217；线性梯度裁剪更多，不能只归因参数量。建议219固定MLP做视觉/几何输入分块控制，尚未实现。 [结果与建议](experiments/06_sgla_uav_tracking/STAGE218_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage218_review_audit_20261128.json)

Stage-218同训练机会容量对照已实现，真实CPU训练待运行。偏置/线性/MLP用同fit缓存、归一化/draws、原SmoothL1、256步×4样本，12模型3072更新；全38源held与zero比较，912来源loss精确复现217。八表TXT、总体进度/后台/续用；无新图像/GPU/完整轨迹。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE218_MATCHED_CAPACITY.md)

Stage-217真实缓存结果已复核：forecast修正在fit降低误差、held反增+.0314404，名义区间为正、34/38源不利、双seed同向；coverage覆盖项改善掩盖回归退化，当前修正器不采用。九表及全部36/73统计重算差0，八权重digest精确214；无新AUC。建议218用缓存比较可训练常数/线性/MLP，同原目标与训练机会检验泛化，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE217_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage217_review_audit_20261128.json)

Stage-217原目标拟合与泛化缓存审计已实现，真实缓存待运行。冻结214八预测器，在完整fit/held共同状态上比较MLP/零修正/仅fit源均值常数，分解原回归/覆盖/总损失；全38源、两折双seed。当前尺寸来自215绑定，0训练/图像/GPU/新完整轨迹，4项CPU测试通过；单总体进度/自动九表TXT。 [协议与后台运行](experiments/06_sgla_uav_tracking/STAGE217_PREDICTOR_OBJECTIVE_AUDIT.md) · [本地验证](experiments/06_sgla_uav_tracking/results/stage217_local_validation_20261128.json)

Stage-216真实结果已复核：coverage尺度在共同状态下一帧IoU−.016956、名义区间为负，损伤在一步即出现；但67.76%状态的几何量也变差，几何改善子集平均输出为正，不能直接认定目标错配为主因。10表及116736格复算差0；scope24为别名重复，运行旧读入器版本已精确封存。建议217缓存上按原目标核fit/held与零/fit常数控制，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE216_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage216_review_audit_20261128.json)

Stage-216共同状态后继定位对照已实现，真实GPU待运行。38源14592状态、131328新搜索，0训练/新完整轨迹；先精确当前与对应后继，再比较几何误差与真实下一帧IoU，分提供风格/自身状态。5项CPU测试通过，单总体进度/双worker/后台及自动10表TXT。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE216_COMMON_STATE_SUCCESSOR.md)

Stage-215真实重放已复核：coverage只中心−联合AUC+17.8019、开发名义区间为正、双seed均正，支持该模型尺度修正造成重要损伤；但只中心63.1255仍低于none65.1105，新增0080/0304稳定失败，不采用。10表重算差≤7.11e−15，38串并行/418桥接声明通过；新卡仅UUID变化。建议216共同状态下一帧几何与任务质量对照，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE215_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage215_review_audit_20261128.json)

Stage-215同型号换卡独立重放已实现，真实GPU待运行。原卡不可见时记录新UUID绑定，重新计算114参照与608因素轨迹；38串并行对、114参照及304端点精确桥接，原代码/旧目录不变。5项CPU检查通过，不代表新卡真实桥接通过。 [新入口及后台运行](experiments/06_sgla_uav_tracking/STAGE215_SAME_MODEL_GPU_REPLAY.md)

IdeaSpark / ScoopCheck 检索运行已修复：独立Python环境、UTF-8、JSON导出及OpenAlex参数；5项检查通过，真实检索分别返回6/4条。完整查新仍待模型阶段及来源覆盖，实验结论不变。 [运行修复与固定入口](research/RESEARCH_TOOLS_RUNTIME_FIX_2026-11-27.md)

当前方案已做idea-spark/scoop-check人工联合审查，暂判高重合、方法收益未成立，保留定位输出/后继搜索质量差异作为待证主线。自动流水线因依赖/编码未完成，网页全文补核、DATDT摘要级，不称穷尽查新或门禁通过。 [研究评审](research/SGLA_IDEA_SCOOP_REVIEW_2026-11-27.md)

Stage-215固定权重中心×尺度闭环消融已实现，GPU待运行。214八更新器各做none/center/scale/joint，none也跑MLP，0训练/阈值扫描；608新完整轨迹+114绑定复用参照，304端点须精确复现214。32串并行对、双参照保护、总体进度/双进程/自动10表TXT已接入，尚无真实新AUC。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE215_FROZEN_CENTER_SCALE.md) · [本地验证](experiments/06_sgla_uav_tracking/results/stage215_local_validation_20261127.json)

Stage-214真实结果已复核：forecast/coverage AUC53.9480/45.3236，均明显低于原生64.4185；主要差coverage−forecast−8.6245，名义区间为负、双seed异号。coverage完整覆盖95.58%，但父框侧长626.08、目标名义网络侧长39.59，已覆盖无好网格38.62%；不能只优化覆盖。两参照能力保护失败，12表统计重算差0，18串并行/190控制报告通过。建议215固定权重中心×尺度完整闭环消融，0重训、不扫尺度阈值；尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE214_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage214_review_audit_20261127.json)

Stage-214搜索父框监督学习已实现，GPU待运行。固定SGLA/适配器/输出，仅学习下一帧中心与尺度；forecast与附加覆盖损失同预算对照，152条fit提供轨迹、8模型2048更新、342完整OOF。3项CPU测试通过，18串并行对、190旧控制复现、原生/mm双保护、总体进度/双进程评价/自动12表TXT；无真实新精度结论。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE214_LEARNED_SEARCH_STATE.md) · [本地验证](experiments/06_sgla_uav_tracking/results/stage214_local_validation_20261127.json)

Stage-213真实缓存审计已复核：raw/adapted/mm/oracle AUC64.4185/65.1105/65.0445/65.6625，oracle较adapted仅+.5520；仍缺12次mm匹配恢复（5源），1,602个mm好而两路都不好的帧—种子记录（23源）。固定原生状态下仅输出二选一不足以保护既有适配能力，尚不能据此认定裁剪不覆盖。7表汇总/配对/影响重算误差0，0新训练/图像/GPU/轨迹。建议214搜索状态更新监督学习对照，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE213_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage213_review_audit_20261127.json)

Stage-213固定nn双输出互补/GT上界审计已实现，待服务器完整缓存运行。全38源双seed，0训练/图像/GPU/新轨迹；mm只作不同搜索历史的能力参照，oracle不回写父框、不是新方法成绩。3项纯CPU测试通过，七张表、单总体进度、后台入口及自动TXT。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE213_FIXED_NN_OUTPUT_CEILING.md) · [本地验证](experiments/06_sgla_uav_tracking/results/stage213_local_validation_20261126.json)

Stage-212真实结果已复核：两个主比较nm/mm−.1975、mn/mm−1.0159均未过；nn对原生+.6920、名义CI正，27正11负，是支持性完整精度线索。仍丢原生4次/matched14次恢复及0176/0204既有收益，保护未过。10表复算误差≤3.55e−15、22串并行/84控制声明通过，双路8block/2head成本已核。建议213先用完整缓存做nn双输出互补/GT上限审计，0训练/GPU，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE212_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage212_review_audit_20261126.json)

Stage-212在线输出/搜索状态解耦已实现，GPU待运行。同裁剪共享前缀/一次MLP，两路raw/adapted读出；输出总取adapted、四种中心/尺寸状态更新，418完整OOF，0训练。3项CPU检查通过，mm/nn身份、22串并行检查及双参照能力保护已接入；默认双进程/总体进度/自动TXT，确认集封存。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE212_ONLINE_OUTPUT_SEARCH_STATE.md)

Stage-211真实结果已复核：lost层mm/nm/mn/nn IoU .2030/.4793/.2965/.6663，中心修正全覆盖但14/27帧无好格点，中心+尺度共同影响供给。保留恢复17窗换几何后仅14/15/16窗达标，不能统一替换；10表重算误差≤5.55e−17，152端点复现报告通过，0新AUC。下一步建议212单裁剪双读出、搜索状态/输出解耦完整视频比较，同预算并同时保护原生及matched能力，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE211_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage211_review_audit_20261126.json)

Stage-211父框中心×尺寸分解已实现，GPU待运行。固定210全部恢复/正常点和208 matched模型，四几何组合、端点全数组复现、真实crop/目标名义网络尺寸/网格/标准输出审计；0训练/新轨迹，默认双进程、总体进度和自动TXT。3项CPU检查通过，确认集封存。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE211_RECOVERY_CENTER_SIZE.md)

Stage-210真实结果已复核：恢复损失与父框偏离关系强；固定matched换原生父框，lost即时IoU+.4633、全部恢复+.2003，名义区间为正，但不是闭环挽救。全部38源正常对照，恢复只有10源、丢失6源，候选不足与读出漏选并存。10表复算误差0，648对角复现声明通过；0新训练/完整轨迹/AUC。下一步建议211全源中心×尺寸分解，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE210_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage210_review_audit_20261126.json)

Stage-210全开发源恢复机制审计已实现，真实GPU待运行。固定209轨迹/208权重，全部原生恢复三帧+逐源正常对照，交叉两父框×两模型，核实际覆盖、CENTER网格与标准读出；不训练、不续写GT框。3项CPU测试通过，默认双进程、单总体进度条、自动TXT；确认集封存。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE210_ALL_SOURCE_RECOVERY_AUDIT.md)

Stage-209真实结果已复核：同权重matched/search/wrong/zero AUC65.0445／63.1931／63.0545／64.4185，正确输入对两替换双seed均正，但两个主比较名义及家族区间均跨零。10表重算误差0，zero精确原生导出质量、114来源复现和18串并行报告通过；恢复保护仍未过，全部L9。下一步建议210全38源恢复保护机制审计，不训练新模板交互、不挑单视频，尚未实现。 [结果与建议](experiments/06_sgla_uav_tracking/STAGE209_RESULTS_REVIEW.md) · [机器核验](experiments/06_sgla_uav_tracking/results/stage209_review_audit_20261126.json)

Stage-209固定权重交互输入消融已实现，GPU待运行。只换208 own-matched四模型的新增适配器键值来源／零残差，不训练、不改原生模板；38源342完整OOF。3项CPU检查通过，默认双进程、单总体进度条、自动TXT，零残差及来源完整轨迹精确复现检查已接入。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE209_FROZEN_REFERENCE_INTERVENTION.md)

Stage-208真实结果已复核：own正确AUC65.0445，但对search／wrong两个主要比较的名义及家族区间均跨零，正确交互独特收益未建立，恢复保护仍未过。14表重算误差0、8matched控制复现207、26串并行短轨迹通过；无完整串行计时，不宣称加速。下一步建议209固定权重只换新增交互输入，尚未实现。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE208_RESULTS_REVIEW.md) · [机器审计](experiments/06_sgla_uav_tracking/results/stage208_review_audit_20261126.json)

Stage-208父框来源×空间交互消融已实现，待真实GPU运行。固定207共同支持，2×3六条件、24新模型6144更新、494完整OOF；默认双进程跨视频，先验收26对串并行框／层／调用精确一致。4项本地CPU测试通过，尚无新AUC或真实GPU加速结论；后台入口、单总体进度条、自动结果TXT与交接0.208已更新，确认集封存。 [协议与运行](experiments/06_sgla_uav_tracking/STAGE208_PAIRED_STATE_INTERACTION.md) · [本地验证](experiments/06_sgla_uav_tracking/results/stage208_local_validation_20261126.json)

Stage-207真实结果已复核，训练状态来源有受控收益。own_pair／native_pair／原生AUC65.0445／62.3649／64.4185，主要差+2.6796、名义区间为正，新增稳定失跟0；对原生+.6261区间跨零，仍丢失恢复，未通过整体方法验证。12表／支持／抽样／汇总核查、4模型精确复现206。该208消融及双进程入口现已实现，见上文，真实GPU待运行，确认集封存。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE207_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE207_PAIRED_PROVIDER_STATE_TRAINING.md)

Stage-206真实完整视频结果已复核，适配及保护未通过。原生／搜索控制／正确／错配AUC64.4185／62.2663／62.2081／60.5465；正确新增3稳定源组失跟，恢复保护恶化。原生父框held IoU虽+.008320，未转化自身轨迹收益；所有轨迹仍L9。9表及汇总配对复核、原生逐视频质量指标复现194。207父框来源训练对照现已实现，见上文，待GPU运行。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE206_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE206_NATIVE_ROUTED_SPATIAL_ADAPTATION.md)

Stage-205真实结果已复核，接近先验保护，动态增量未建立。正确shrunk IoU .66662117，prior .66660835，3648动作仅33非L7，一个seed完全固定。五主要比较仅对错配为正，其余区间跨零。12系数／16表／全状态复算通过，0新完整轨迹／确认集。206空间适配对照现已实现，见上文，待GPU运行。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE205_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE205_CROSSFIT_RESIDUAL_SHRINKAGE.md)

Stage-204真实结果已复核，有小幅状态对应／排序线索，整体收益未建立。正确关系held IoU .661275，对原输入+.000906、对错配+.000527，区间均跨零，低于prior .666608。自身对应+.001593名义区间为正，但原输入自身也为正，不能直接归因正确关系。14表全状态复算通过，无新完整轨迹／确认集。该205建议现已实现，见上文；待服务器真实运行。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE204_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE204_TARGET_SEARCH_RELATION.md)

Stage-203真实结果已复核，取消裁剪未建立收益。held regret clip／off .661047／.660960、point .660614／.660642，五主要区间均跨零。8个clip控制精确复现202，14表全状态重算通过；regret实际梯度增大但平均参数更新仅+0.10%。降低裁剪瓶颈假设优先级，204关系与错配对照已完成，真实结果见上文。0新完整轨迹／确认组。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE203_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE203_LOSS_CLIPPING_FACTORIAL.md)

Stage-202真实结果已复核，三项主要比较未建立收益。regret held IoU .661047，对point +.000433但区间跨零，低于prior .666608；两个seed对应增量异号。point权重／分数与200精确一致，13表全状态复算通过。观察到裁剪交互：regret有1022／1024次范数>1、point仅4／1024次。203损失×裁剪四组匹配已实现，见上文，待真实训练；0新完整轨迹／确认组。 [结果与下一步](experiments/06_sgla_uav_tracking/STAGE202_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE202_REGRET_MARGIN_ROUTING.md)

Stage-201已在本机用真实缓存完成，无需服务器补跑。差分raw／离线均值／严格过去均值held IoU .661652／.660797／.659457，均低于固定先验.666608；三个主要因果比较未建立收益，不采用均值校正规则。6测试与全状态／9表复算通过，0新训练／图像／完整轨迹／确认组。Stage-202匹配监督对照已实现，见上文，待真实训练。 [结果、推导与下一步](experiments/06_sgla_uav_tracking/STAGE201_RESULTS_REVIEW.md) · [固定协议与复现](experiments/06_sgla_uav_tracking/STAGE201_SCORE_BASELINE_IDENTIFICATION.md)

Stage-200真实结果已复核。差分held IoU .661652，低于固定先验.666608；对匹配point +.001037但区间跨零。对自身无对应期望+.000863、名义区间为正且双seed均正，有小幅时机信号，尚未建立整体收益。分数基准诊断201已完成，见上文；0新完整轨迹／确认组。 [结果与下一步依据](experiments/06_sgla_uav_tracking/STAGE200_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE200_WITHIN_VIDEO_DIFFERENCE.md)

Stage-199已完成。残差fit排序77.75%但held54.91%，IoU .661389低于固定先验.666608，未建立状态对应收益；训练误差下降约74.8%来自视频均值分量。 [结果与Stage-200建议](experiments/06_sgla_uav_tracking/STAGE199_RESULTS_REVIEW.md) · [原协议](experiments/06_sgla_uav_tracking/STAGE199_FIT_CENTERED_INTERACTION.md)

Stage-198已用真实Stage-197回传在本机完成，无需服务器补跑。fit均值校准后三组held IoU均.666608，但全部held动作与固定L7相同，无状态对应增量；不采用、不称新AUC。 [结果与Stage-199建议](experiments/06_sgla_uav_tracking/STAGE198_RESULTS_REVIEW.md) · [原协议与复现](experiments/06_sgla_uav_tracking/STAGE198_FIT_MEAN_STATE_CORRESPONDENCE.md)

Stage-197已完成。空间顺序有小幅排序信号，但主IoU增量区间跨零，且未超过固定控制；主要提升来自固定层偏好变化，暂不进入全视频采用验证。 [结果复核与Stage-198建议](experiments/06_sgla_uav_tracking/STAGE197_RESULTS_REVIEW.md) · [原协议](experiments/06_sgla_uav_tracking/STAGE197_SPATIAL_ROUTING_INTERFACE.md)

Stage-196同预算损失对照已完成。relative改善训练误差，但held平均IoU较absolute−.0014886、层间误差与排序变差，未建立收益。 [结果复核](experiments/06_sgla_uav_tracking/STAGE196_RESULTS_REVIEW.md) · [原协议](experiments/06_sgla_uav_tracking/STAGE196_MATCHED_RELATIVE_LOSS.md)

Stage-195冻结路由审计已完成。实际抽样MSE有改善但99%以上下降来自共同质量项，held逐帧选择对固定预测均值仅+.0001376 IoU且区间跨零；当前有效动态选层仍未建立。 [结果复核](experiments/06_sgla_uav_tracking/STAGE195_RESULTS_REVIEW.md) · [原协议](experiments/06_sgla_uav_tracking/STAGE195_ROUTER_OBJECTIVE_AUDIT.md)

Stage-194 同预算内部模块消融已完成。原生64.4185、仅Q64.7794、仅A63.1884、仅R58.2466、三模块56.1599。路由退化为固定或近固定路径，目标条件增量未建立，仅Q收益依赖少数源组且保护未过。 [结果复核](experiments/06_sgla_uav_tracking/STAGE194_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE194_MATCHED_MODULE_ABLATION.md)

当前研究结论与接手说明见[工作交接文档](../WORK_HANDOFF.md)。以下保留原阶段协议，文档内容未改写；目录分组只是导航，不代表方法已通过。

Stage-1～193 的研究问题、正负结果、理论依据及待证主张见[全阶段综述与方法修改依据](research/SGLA_EXPERIMENT_SYNTHESIS_AND_METHOD_BASIS_2026-11-25.md)。报告区分固定状态诊断、完整闭环和封存确认，后续骨干、路由与预测头方案均需匹配训练与完整轨迹消融。

Stage-131 单槽放大的完整开发评价已完成。对缩边 AUC +0.1497 点，区间跨零，丢失两次匹配恢复。Stage-121 备用搜索与原生 SGLA 是同卡对照。 [Stage-131 结果](experiments/06_sgla_uav_tracking/STAGE131_RESULTS_REVIEW.md) · [Stage-121 结果](experiments/06_sgla_uav_tracking/STAGE121_RESULTS_REVIEW.md)

Stage-132 首次分叉审计已完成。112 对缓存轨迹中，两组在状态匹配时均未让已有好候选全部消失。放大组丢失的两次恢复都发生在 q2 替换改变此前输出之后。 [结果复核](experiments/06_sgla_uav_tracking/STAGE132_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE132_FIRST_DIVERGENCE.md)

Stage-133 原生单搜索失跟诊断已完成。19 个起点都保有目标中心，11 个仍有好格点框，8 个充分覆盖却无好框。直接改用原始最高峰在起点救回 0 次，固定状态 AUC −0.4218 点。 [结果复核](experiments/06_sgla_uav_tracking/STAGE133_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE133_NATIVE_FAILURE_AUDIT.md)

Stage-134 同起点短程续跑已完成。Hann 第二峰在 19 个失跟起点新增 3 次并丢失 1 次恢复，在 28 个稳定窗口中引入 4 个低 IoU 窗口。 [结果复核](experiments/06_sgla_uav_tracking/STAGE134_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE134_NATIVE_PEAK_CONTINUATION.md)

Stage-135 缓存改选诊断已完成。三条条件均新增 3 次恢复且保住原生 6 次恢复，28 个稳定窗口均未触发。历史连续性条件减少改选，整段闭环收益待验证。 [结果复核](experiments/06_sgla_uav_tracking/STAGE135_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE135_CACHED_PEAK_GATE.md)

Stage-136 整段闭环已完成。仅分差／完整规则相对原生 AUC −2.8782／−0.2968 点，分别在 2／1 个原生稳定视频引入新失跟。 [结果复核](experiments/06_sgla_uav_tracking/STAGE136_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE136_PEAK_GATE_CLOSED_LOOP.md)

Stage-137 已完成。原选块无好框的 8 个起点中，其他块标准输出补出 0 个。原选块网格已有好框的 11 个起点中，其他块标准输出找回 8 个。 [结果复核](experiments/06_sgla_uav_tracking/STAGE137_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE137_SHARED_CROP_LAYER_SUPPLY.md)

Stage-138 已完成。跨块最优在 3 个失跟起点都有好框，后续新增恢复为 0，短程 IoU 均值低于原生和原块峰池。 [结果复核](experiments/06_sgla_uav_tracking/STAGE138_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE138_CROSS_LAYER_CONTINUATION.md)

Stage-139 已完成。960 个后继分支帧完整覆盖目标，0237 跨块写回后网格没有好框，0089 复发时网格有好框却漏选。 [结果复核](experiments/06_sgla_uav_tracking/STAGE139_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE139_POST_WRITE_DIAGNOSTIC.md)

Stage-140 已完成。0237／243 恢复原生尺寸比恢复中心改善更多稠密供给，两个分量都恢复才有好格点框，四组标准输出均为 0。 [结果复核](experiments/06_sgla_uav_tracking/STAGE140_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE140_CROP_CENTER_SIZE_CROSS.md)

Stage-141 已完成。0237／243 的两种填充均小幅改善网格最佳 IoU，后七帧改善不一致，0237 标准输出 IoU 全为 0。 [结果复核](experiments/06_sgla_uav_tracking/STAGE141_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE141_CROP_CONTEXT_PROBE.md)

Stage-142 已完成。281 个原生低 IoU 且网格有好框的帧中，等预算候选召回从 162 帧增至 179 帧。19 个失跟起点由 5 增至 8，0089 跨块分支第 1165 帧仍未补出好框。 [结果复核](experiments/06_sgla_uav_tracking/STAGE142_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE142_DENSE_CANDIDATE_RECALL.md)

Stage-143 已完成。质量评分在 645 个原生稳定窗口内均未引入连续低 IoU。两池共有好框的 161 个严重低 IoU 帧中，质量评分选中 8／7 个，原始响应选中 47 个。全网格独有好框的 18 帧，质量评分选中 0 个。 [结果复核](experiments/06_sgla_uav_tracking/STAGE143_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE143_FIXED_POOL_QUALITY.md)

Stage-144 已完成。普通排序选中 1／18 个全网格独有好框，19 个失跟起点的选择与逐框回归完全相同。难例加权在局部峰／全网格的 68／4 个原稳定窗口引入连续低 IoU。 [结果复核](experiments/06_sgla_uav_tracking/STAGE144_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE144_PAIRWISE_CANDIDATE_RANKING.md)

Stage-145 已完成。全网格近期颜色选中 6／19 个失跟起点，保留了回归选中的 3 个。首帧灰度相似度选中 3／18 个全网格独有好框，但直接用它选框在 31／110 个原稳定窗口引入连续低 IoU。 [结果复核](experiments/06_sgla_uav_tracking/STAGE145_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE145_FIXED_POOL_APPEARANCE.md)

Stage-146 已完成。三种方法均未改选。原生严重低 IoU 帧中，默认评分漏选的 172 个池内好框机会全部被共同触发条件挡住。 [结果复核](experiments/06_sgla_uav_tracking/STAGE146_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE146_CONFLICT_APPEARANCE.md)

Stage-147 已完成。原生严重低 IoU 补救机会主要受回归分差限制，失跟起点的 6 个漏选好候选均受框间重叠限制。放宽分差明显增加稳定帧中的严重错框暴露。 [结果复核](experiments/06_sgla_uav_tracking/STAGE147_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE147_TRIGGER_COVERAGE.md)

Stage-148 已完成。两处新增起点好框都排在备选首位，但相对默认框的合成分差为负，三臂均未采纳。重新校准后，两种外观都未补回纯响应与几何漏掉的好框。 [结果复核](experiments/06_sgla_uav_tracking/STAGE148_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE148_OVERLAP_APPEARANCE.md)

Stage-149 已完成。仅用首帧灰度并留出校准，补回 0089／1159 的好框，110 个采样稳定窗口无改选。零门槛补回两个起点，但有 36 个稳定帧跌破好框阈值。 [结果复核](experiments/06_sgla_uav_tracking/STAGE149_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE149_SCORE_ABLATION.md)

Stage-150 已完成。灰度写回起始帧新增 4 个好框，后继 8／32 帧平均 IoU 分别低 0.0130／0.0457。0085／690 恢复，0089／1159 当帧改善后失跟。 [结果复核](experiments/06_sgla_uav_tracking/STAGE150_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE150_GRAY_WRITE_CONTINUATION.md)

Stage-151 已完成。只换中心的后继 8／32 帧平均 IoU 差为 +0.0687／+0.0451，只换宽高为 −0.0664／−0.0885。0089 的退化与宽高交换相关，0085／690 只换中心即可恢复。 [结果复核](experiments/06_sgla_uav_tracking/STAGE151_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE151_WRITE_GEOMETRY_CROSS.md)

Stage-152 已完成。只换中心的整段 AUC 为 55.4456，低于完整灰度 1.2245 点、回归 5.1994 点、原生 SGLA 8.5149 点。 [结果复核](experiments/06_sgla_uav_tracking/STAGE152_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE152_CENTER_CLOSED_LOOP.md)

Stage-153 已完成运行。28 个开发视频上追加块调用为 0，两组 AUC 均为 63.9605，实际加算的影响待验证。 [结果复核](experiments/06_sgla_uav_tracking/STAGE153_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE153_ADAPTIVE_DEPTH.md)

Stage-154 已完成。47 个起点均实际追加 L10，19 个失跟起点新增 1 个当帧好框。后 32 帧新增和丢失的连续好框各 1 次，平均 IoU 低 0.0098。 [结果复核](experiments/06_sgla_uav_tracking/STAGE154_RESULTS_REVIEW.md) · [实验协议](experiments/06_sgla_uav_tracking/STAGE154_FORCED_DEPTH_CONTINUATION.md)

Stage-155 已完成。适配 L10 相比冻结加算的后 8／32 帧平均 IoU 差为 +0.014948／+0.000080，连续恢复未增加。 [原始结果](experiments/06_sgla_uav_tracking/results/stage155_results_20261120T134722Z_730065.txt) · [实验协议](experiments/06_sgla_uav_tracking/STAGE155_ADAPT_SERIAL_L10.md)

Stage-156 已完成。47 个配对起点中，低峰值和峰偏离中心的触发规则均低于同次数随机对照。预测后续收益只触发 5 个稳定起点。 [结果及复现](experiments/06_sgla_uav_tracking/STAGE156_DEPTH_ROUTING_AUDIT.md)

Stage-157 已完成。峰值增益和加重叠门槛均丢失 0348 原生恢复，后 32 帧比分别原生低 0.491 和 0.579 个 IoU 点。 [实验协议](experiments/06_sgla_uav_tracking/STAGE157_DEPTH_WRITEBACK.md)

Stage-158 已完成。保护性事后选层使后 32 帧 IoU 比原生高 3.14 点，新增 3 次连续恢复。 [实验协议](experiments/06_sgla_uav_tracking/STAGE158_LAYER_ROUTING.md)

Stage-159 已完成。后续监督相对原生 +0.192 个 IoU 点，相对当帧监督 +0.267 点，新增连续恢复和连续低 IoU 各两次。 [实验协议](experiments/06_sgla_uav_tracking/STAGE159_LAYER_SELECTOR.md)

Stage-160 已准备。原生层保留的事后参考比 Stage-159 高 0.357 个 IoU 点。实际门槛按源组内层留出校准，复用 Stage-159 特征及模型，运行不需要 GPU。 [实验和运行说明](experiments/06_sgla_uav_tracking/STAGE160_LAYER_VETO.md)

Stage-122 缓存诊断已完成。358 次替换中 80 次前史和前三框观测匹配，补出 9 个好框却仅选中 1 个；两次前三框重排直接改变输出，分别是 0174 和 0089 的首次分叉。 [结果复核](experiments/06_sgla_uav_tracking/STAGE122_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE122_ALTERNATE_RERANKING_DIAGNOSTIC.md)

Stage-123 固定分数诊断已完成。80 个匹配点中改选 5 个，新增好框采用由 1/9 升至 3/9，收益集中在 0176 和 0237。视频配对差 +0.0419，区间下界 0；没有新增闭环评价。 [结果复核](experiments/06_sgla_uav_tracking/STAGE123_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE123_FROZEN_RETAINED_SCORES.md)

Stage-124 已完成同框评分对照。独立评分普通帧对关系重训 +0.001098、区间跨零，对原记录 −0.002650；两种重训头各只保住原记录的 2/6 次普通帧救援。备用触发有局部信号，暂不支持全局替换。 [结果复核](experiments/06_sgla_uav_tracking/STAGE124_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE124_CANDIDATE_INDEPENDENCE.md)

Stage-125 已完成 346 个备用搜索触发点的短程闭环。独立对原评分后续 31 帧平均 IoU +0.005629，区间跨零，新增持续好窗都来自同一种子。 [结果复核](experiments/06_sgla_uav_tracking/STAGE125_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE125_TRIGGER_CONTINUATION.md)

Stage-126 已完成当帧提交与下一帧备用搜索交叉对照。独立评分换框在两路均禁止备用时后续 IoU +0.030208，自然请求下为 +0.005629。备用搜索同时出现补框恢复和好框漏选。 [结果复核](experiments/06_sgla_uav_tracking/STAGE126_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE126_FACTORIAL_CONTINUATION.md)

Stage-127 已完成搜索裁剪诊断。333 个无好输出起点中，54 个四裁剪均与目标无交集，276 个覆盖充分，其中 226 个在 256×256 输入中的目标短边仍不到 4 像素。 [结果复核](experiments/06_sgla_uav_tracking/STAGE127_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE127_TRIGGER_CROP_COVERAGE.md)

Stage-128 已完成 346 个同帧对照。输入过小的 226 点短边中位数从 1.49 升到 4.43 像素，仍无新增好候选或好选框。 [结果复核](experiments/06_sgla_uav_tracking/STAGE128_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE128_PADDING_TRIM.md)

Stage-129 四槽粗搜与局部放大已完成。346 点好候选新增 8、丢失 6，丢失框全来自被替换的 q3。真值居中 54 点成功，其中 38 点实际局部搜索覆盖不足。 [结果复核](experiments/06_sgla_uav_tracking/STAGE129_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE129_COARSE_TO_FINE.md)

Stage-130 缓存重评分已完成。三个保留 q3 的单槽方案均保住原 13 个好候选起点并新增 5 个，第一位置保住原 3 个好选框并新增 2 个，位置投票仍漏选一次好 q3。 [结果复核](experiments/06_sgla_uav_tracking/STAGE130_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE130_PRESERVE_Q3.md)

Stage-131 在 28 段开发视频评估了 196 条轨迹。原生／备用搜索／缩边／单槽放大的整段 AUC 为 63.9605／54.0502／51.4511／51.6007。 [结果复核](experiments/06_sgla_uav_tracking/STAGE131_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE131_ZOOM_CLOSED_LOOP.md)

历史入口脚本如已归档，先按[代码恢复说明](../archive/README.md)恢复；代码块在仓库根目录执行。

最新论文式图示见 [真实图像简洁框架v5](figures/sgla_search_state_v5/README.md)，仅保留(a)历史条件搜索与(b)SGLA共享质量选择，提供中英文3840×1300 PNG及内嵌真实图片的可编辑SVG；图片来源及示意框说明写入图注。[完整说明版v4](figures/sgla_search_state_v4/README.md)另外展示Stage-120尚未持续部署验证的提交检验。历史 [PPO图v3](figures/sgla_search_state_v3/README.md) 对应Stage-74／76，不能代表当前主干；[v2](figures/sgla_search_state_v2/README.md) 和 [v1](figures/sgla_search_state_v1/README.md) 描述Stage-54～60的方案。

## Stage-1～15：基线、候选层与动态计算

- [STAGE10_CLOSED_LOOP_TRANSFER.md](experiments/01_baseline_and_routing/STAGE10_CLOSED_LOOP_TRANSFER.md) — Stage-10: Frozen Periodic-L9 Closed-Loop Transfer
- [STAGE11_EXTERNAL_VALIDATION.md](experiments/01_baseline_and_routing/STAGE11_EXTERNAL_VALIDATION.md) — Stage-11: Frozen External Full-Sequence Validation
- [STAGE12_EXTERNAL_FAILURE_AUDIT.md](experiments/01_baseline_and_routing/STAGE12_EXTERNAL_FAILURE_AUDIT.md) — Stage-12 External Failure Audit
- [STAGE13_LONG_HORIZON_VALUE.md](experiments/01_baseline_and_routing/STAGE13_LONG_HORIZON_VALUE.md) — Stage 13: Long-Horizon Value-Driven Computation
- [STAGE14_MULTIACTION_AUDIT.md](experiments/01_baseline_and_routing/STAGE14_MULTIACTION_AUDIT.md) — Stage-14 Multi-Action Long-Horizon Counterfactual Audit
- [STAGE15_ACTION_STABILITY.md](experiments/01_baseline_and_routing/STAGE15_ACTION_STABILITY.md) — Stage-15 disjoint-window action-value stability audit
- [STAGE1_VALIDATION.md](experiments/01_baseline_and_routing/STAGE1_VALIDATION.md) — SGLATrack 第一阶段三路径验证
- [STAGE2_CANDIDATE_VALIDATION.md](experiments/01_baseline_and_routing/STAGE2_CANDIDATE_VALIDATION.md) — SGLATrack 第二阶段候选层验证
- [STAGE3_ROUTER_VALIDATION.md](experiments/01_baseline_and_routing/STAGE3_ROUTER_VALIDATION.md) — SGLATrack 第三阶段离线路由验证
- [STAGE4_AB_VALIDATION.md](experiments/01_baseline_and_routing/STAGE4_AB_VALIDATION.md) — Stage-4A/B: 评估口径、计算开销与独立训练数据
- [STAGE4C_ROUTER_VALIDATION.md](experiments/01_baseline_and_routing/STAGE4C_ROUTER_VALIDATION.md) — Stage-4C：候选收益路由器离线验证
- [STAGE4D_L9_GATE_VALIDATION.md](experiments/01_baseline_and_routing/STAGE4D_L9_GATE_VALIDATION.md) — Stage-4D：Fast/L9 单动作收益门控
- [STAGE4E_L9_GATE_STABILITY.md](experiments/01_baseline_and_routing/STAGE4E_L9_GATE_STABILITY.md) — Stage-4E：L9 门控的在线阈值与稳定性验证
- [STAGE4F_L9_ONLINE_CONTROLLER.md](experiments/01_baseline_and_routing/STAGE4F_L9_ONLINE_CONTROLLER.md) — Stage-4F：因果在线预算控制器
- [STAGE5_PERIODIC_L9_CLOSED_LOOP.md](experiments/01_baseline_and_routing/STAGE5_PERIODIC_L9_CLOSED_LOOP.md) — Stage-5：周期 L9 闭环基线
- [STAGE6_BUDGET_ORACLE.md](experiments/01_baseline_and_routing/STAGE6_BUDGET_ORACLE.md) — Stage-6：序列级预算 Oracle
- [STAGE7_TEMPORAL_HOLDOUT.md](experiments/01_baseline_and_routing/STAGE7_TEMPORAL_HOLDOUT.md) — Stage 7: Frozen Temporal-Layout Holdout
- [STAGE8_CAUSAL_INTERVENTION.md](experiments/01_baseline_and_routing/STAGE8_CAUSAL_INTERVENTION.md) — Stage-8B: Single-L9 Causal Intervention
- [STAGE8_TAIL_DIAGNOSTIC.md](experiments/01_baseline_and_routing/STAGE8_TAIL_DIAGNOSTIC.md) — Stage 8A: Closed-loop Tail and Temporal Diagnostic
- [STAGE9_EQUAL_COST_SCHEDULE.md](experiments/01_baseline_and_routing/STAGE9_EQUAL_COST_SCHEDULE.md) — Stage-9: Equal-Cost Temporal Schedule Intervention

## Stage-16～26：离线价值、PPO与早期压缩

- [SINGLE_GPU_PPO_EXPERIMENT.md](experiments/02_policy_and_compression/SINGLE_GPU_PPO_EXPERIMENT.md) — Single-GPU task/resource-aware PPO: proposed experiment
- [STAGE16_CONTINUOUS_BEHAVIOR.md](experiments/02_policy_and_compression/STAGE16_CONTINUOUS_BEHAVIOR.md) — Stage-16A Continuous Multi-Action Behavior Data
- [STAGE16B_RECURRENT_CQL.md](experiments/02_policy_and_compression/STAGE16B_RECURRENT_CQL.md) — Stage-16B Recurrent Conservative Offline Q Screen
- [STAGE16C_TRUE_CLOSED_LOOP.md](experiments/02_policy_and_compression/STAGE16C_TRUE_CLOSED_LOOP.md) — Stage-16C: Frozen TAVRTrack True Closed Loop
- [STAGE17_SAFE_RESIDUAL_ADVANTAGE.md](experiments/02_policy_and_compression/STAGE17_SAFE_RESIDUAL_ADVANTAGE.md) — Stage-17A: Safe Residual Advantage Screen
- [STAGE18_FULL_PPO_DEVELOPMENT.md](experiments/02_policy_and_compression/STAGE18_FULL_PPO_DEVELOPMENT.md) — Stage-18 Full PPO Development Run
- [STAGE18_LONG_TERM_LAYER_POLICY.md](experiments/02_policy_and_compression/STAGE18_LONG_TERM_LAYER_POLICY.md) — Stage-18: Long-Term Layer Policy With Persistent Target Memory
- [STAGE18A_EXECUTION_PILOT.md](experiments/02_policy_and_compression/STAGE18A_EXECUTION_PILOT.md) — Stage-18A Execution Pilot
- [STAGE18B_REPRESENTATION_WARMUP.md](experiments/02_policy_and_compression/STAGE18B_REPRESENTATION_WARMUP.md) — Stage-18B: Chronological Supervised Representation Warm-up
- [STAGE18C_ONPOLICY_PPO.md](experiments/02_policy_and_compression/STAGE18C_ONPOLICY_PPO.md) — Stage-18C: Frozen Representation and Live On-Policy PPO
- [STAGE19_COMPRESSION.md](experiments/02_policy_and_compression/STAGE19_COMPRESSION.md) — Stage-19: persistent structural-compression mechanism pilot
- [STAGE20_COMPRESSION.md](experiments/02_policy_and_compression/STAGE20_COMPRESSION.md) — Stage-20: fixed dense student and rollout-state correction
- [STAGE22_SINGLE_GPU_CALIBRATION.md](experiments/02_policy_and_compression/STAGE22_SINGLE_GPU_CALIBRATION.md) — Stage-22: single-GPU calibration for the new resource-aware PPO design
- [STAGE23_ONPOLICY_BRANCH_CREDIT.md](experiments/02_policy_and_compression/STAGE23_ONPOLICY_BRANCH_CREDIT.md) — Stage-23: Same-State Branch Credit for Accuracy-Oriented PPO
- [STAGE23B_FIXED_BUDGET_DEVELOPMENT.md](experiments/02_policy_and_compression/STAGE23B_FIXED_BUDGET_DEVELOPMENT.md) — Stage-23B: Fixed-Budget Three-Seed Accuracy Experiment
- [STAGE24_DEPLOYMENT_ACTION_AUDIT.md](experiments/02_policy_and_compression/STAGE24_DEPLOYMENT_ACTION_AUDIT.md) — Stage-24: Read-Only PPO Deployment Action Audit
- [STAGE25_RELATIONAL_STATE_PROBE.md](experiments/02_policy_and_compression/STAGE25_RELATIONAL_STATE_PROBE.md) — Stage-25: Equal-Cost Relational State Feasibility
- [STAGE26_VALUE_REPRESENTATION_PILOT.md](experiments/02_policy_and_compression/STAGE26_VALUE_REPRESENTATION_PILOT.md) — Stage-26: Intervention-Value Representation A/B Pilot

## Stage-27～34：无人机失败定位与身份表示

- [STAGE27_EVENT_REVIEW.md](experiments/03_uav_failure_and_identity/STAGE27_EVENT_REVIEW.md) — Stage-27 follow-up: read-only onset review
- [STAGE27_UAV_FAILURE_DIAGNOSTIC.md](experiments/03_uav_failure_and_identity/STAGE27_UAV_FAILURE_DIAGNOSTIC.md) — Stage-27: UAV failure localization before method development
- [STAGE28_RESPONSE_COMPETITION.md](experiments/03_uav_failure_and_identity/STAGE28_RESPONSE_COMPETITION.md) — Stage-28：冻结 SGLA 的空间响应竞争审计
- [STAGE29_CANDIDATE_PERSISTENCE.md](experiments/03_uav_failure_and_identity/STAGE29_CANDIDATE_PERSISTENCE.md) — Stage-29：一次空间候选纠正能否产生持续改善
- [STAGE30_CORRECTED_BRANCH_RESPONSE.md](experiments/03_uav_failure_and_identity/STAGE30_CORRECTED_BRANCH_RESPONSE.md) — Stage-30：纠正分支首次失效帧的响应审计
- [STAGE31_CONTINUOUS_IDENTITY.md](experiments/03_uav_failure_and_identity/STAGE31_CONTINUOUS_IDENTITY.md) — Stage-31：无 GT 的持续候选身份关联小规模验证
- [STAGE31_PRECISION_COMPAT.md](experiments/03_uav_failure_and_identity/STAGE31_PRECISION_COMPAT.md) — Stage-31：原始 float32 响应分数的回放审计修复
- [STAGE32_IDENTITY_ATTRIBUTION.md](experiments/03_uav_failure_and_identity/STAGE32_IDENTITY_ATTRIBUTION.md) — Stage-32：冻结候选、特征与选框的只读归因
- [STAGE33_POOLED_DESCRIPTOR_PROBE.md](experiments/03_uav_failure_and_identity/STAGE33_POOLED_DESCRIPTOR_PROBE.md) — Stage-33：困难状态均衡的完整候选描述子留一验证
- [STAGE34_SPATIAL_IDENTITY_STUDENT.md](experiments/03_uav_failure_and_identity/STAGE34_SPATIAL_IDENTITY_STUDENT.md) — Stage-34：单路径学生的空间身份表征与困难负样本机制验证

## Stage-35～44：闭环诊断、压缩与匹配对照

- [STAGE35_PRESERVE_CORRECT_OOF.md](experiments/04_closed_loop_compression/STAGE35_PRESERVE_CORRECT_OOF.md) — Stage-35：保留可靠定位能力的条件纠错蒸馏
- [STAGE35B_SUPERVISED_BASELINE_AUDIT.md](experiments/04_closed_loop_compression/STAGE35B_SUPERVISED_BASELINE_AUDIT.md) — Stage-35B：普通监督学生的事后只读审计
- [STAGE36_SAME_CROP_MECHANISM.md](experiments/04_closed_loop_compression/STAGE36_SAME_CROP_MECHANISM.md) — Stage-36：获益与受损案例的同裁剪机制定位
- [STAGE36B_GEOMETRY_AUDIT.md](experiments/04_closed_loop_compression/STAGE36B_GEOMETRY_AUDIT.md) — Stage-36B：缓存中的中心偏移与宽高分解
- [STAGE36C_ONSET_JUMP_AUDIT.md](experiments/04_closed_loop_compression/STAGE36C_ONSET_JUMP_AUDIT.md) — Stage-36C：失跟起点的响应峰与中心跳变审计
- [STAGE37_CROSSED_CLOSED_LOOP.md](experiments/04_closed_loop_compression/STAGE37_CROSSED_CLOSED_LOOP.md) — Stage-37：冻结响应／几何四臂闭环实验
- [STAGE38_SIZE_OFFSET_CLOSED_LOOP.md](experiments/04_closed_loop_compression/STAGE38_SIZE_OFFSET_CLOSED_LOOP.md) — Stage-38：固定学生响应的 size／offset 闭环消融
- [STAGE39_MATCHED_PERTURBATION.md](experiments/04_closed_loop_compression/STAGE39_MATCHED_PERTURBATION.md) — Stage-39：固定预测父框扰动下的压缩敏感性验证
- [STAGE40_MATCHED_CROP_AUGMENTATION.md](experiments/04_closed_loop_compression/STAGE40_MATCHED_CROP_AUGMENTATION.md) — Stage-40：匹配父框扰动增强训练对照
- [STAGE41_CACHED_TRANSFER_AUDIT.md](experiments/04_closed_loop_compression/STAGE41_CACHED_TRANSFER_AUDIT.md) — Stage-41：增强收益与轨迹损伤的缓存审计
- [STAGE42_FROZEN_STATE_SWAP.md](experiments/04_closed_loop_compression/STAGE42_FROZEN_STATE_SWAP.md) — Stage-42：冻结模型与初始预测父框的交叉干预
- [STAGE43_ONLINE_HISTORY_RECOVERY.md](experiments/04_closed_loop_compression/STAGE43_ONLINE_HISTORY_RECOVERY.md) — Stage-43：单模型历史状态恢复的小规模验证
- [STAGE44_MATCHED_STRUCTURE_ADAPTATION.md](experiments/04_closed_loop_compression/STAGE44_MATCHED_STRUCTURE_ADAPTATION.md) — Stage-44：压缩结构 × 相同适配预算的基础对照

## 当前研究范围与暂存支线

- [SGLA 无人机跟踪研究范围](research/SGLA_UAV_TRACKING_RESEARCH_SCOPE.md) — 用户已明确原生 SGLA 基线与单目标跟踪任务，后续立项遵循此范围
- [STAGE46_CAMERA_SEARCH_PILOT.md](experiments/06_sgla_uav_tracking/STAGE46_CAMERA_SEARCH_PILOT.md) — 原生 SGLA 四组48轨迹已由用户报告完成；收益与损伤集中，尚无稳定改进
- [STAGE46B_SEARCH_SHIFT_AUDIT.md](experiments/06_sgla_uav_tracking/STAGE46B_SEARCH_SHIFT_AUDIT.md) — 用户已报告完成；关键起点目标仍在裁剪内，需继续区分输出响应与形状问题
- [STAGE47_MATCHED_SEARCH_RESPONSE.md](experiments/06_sgla_uav_tracking/STAGE47_MATCHED_SEARCH_RESPONSE.md) — 用户已报告400次重放完成；固定历史下观察到裁剪引起的选框翻转与独立的宽度膨胀案例
- [STAGE48_NATIVE_HEAD_STABILITY.md](experiments/06_sgla_uav_tracking/STAGE48_NATIVE_HEAD_STABILITY.md) — 原生SGLA预测头的排序×尺寸约束；用户已报告四臂OOF完成，状态REVIEW
- [STAGE48_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE48_RESULTS_REVIEW.md) — **当前结果**：已定位0304／0307共有损伤、0226种子分岔及0176单种子收益；需继续冻结轨迹时序诊断
- [STAGE49_HEAD_TRAJECTORY_AUDIT.md](experiments/06_sgla_uav_tracking/STAGE49_HEAD_TRAJECTORY_AUDIT.md) — 六视频冻结轨迹时序诊断；用户已提供focus与onsets
- [STAGE49_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE49_RESULTS_REVIEW.md) — **当前结果**：0304起点分中心／尺寸两类；0226与0176的差别集中于恢复
- [STAGE50_SHARED_PARENT_HEAD_REPLAY.md](experiments/06_sgla_uav_tracking/STAGE50_SHARED_PARENT_HEAD_REPLAY.md) — 95个共同预测父框输入×9个冻结头；用户已提供关注交叉矩阵与focus
- [STAGE50_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE50_RESULTS_REVIEW.md) — **当前结果**：多数关注输入的差异随历史改变，保留0304的原生／适配头差异；优先检验自身状态训练覆盖
- [STAGE51_MATCHED_STATE_SOURCE.md](experiments/06_sgla_uav_tracking/STAGE51_MATCHED_STATE_SOURCE.md) — 原生状态与固定fit内预测状态的匹配普通监督；用户已报告REVIEW并提供policy／paired
- [STAGE51_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE51_RESULTS_REVIEW.md) — **当前结果**：0226／0204获益、0176恢复取舍、0304／0307共同损伤；两折状态暴露不对称，下一步优先研究原生能力保持
- [STAGE52_FIXED_STATE_BRANCH_ADAPTATION.md](experiments/06_sgla_uav_tracking/STAGE52_FIXED_STATE_BRANCH_ADAPTATION.md) — 用户已报告完成；scope／policy／focus／paired／factor五表已收到，协议与复现命令保留
- [STAGE52_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE52_RESULTS_REVIEW.md) — **当前结果**：几何对原生10胜2负、对joint仅3胜9负；0304／0307长期损伤抵消多数收益，区间跨零，下一步检验适配能力保持
- [STAGE53_NATIVE_GEOMETRY_PRESERVATION.md](experiments/06_sgla_uav_tracking/STAGE53_NATIVE_GEOMETRY_PRESERVATION.md) — 用户已报告REVIEW，scope／policy／retention／focus四表已收到，协议与复现命令保留
- [STAGE53_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE53_RESULTS_REVIEW.md) — **当前结果**：约束确有梯度，但多数收益幅度下降；0307／0176局部改善伴随0304早期失效与0204高分分支丢失
- [STAGE54_SHORT_ROLLOUT_ENDPOINT.md](experiments/06_sgla_uav_tracking/STAGE54_SHORT_ROLLOUT_ENDPOINT.md) — 用户已报告REVIEW，scope／policy／retention／focus／paired／video_summary六表已收到；协议及历史复现命令保留
- [STAGE54_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE54_RESULTS_REVIEW.md) — **结果复核**：对旧静态保持12胜0负、名义CI为正；对匹配普通监督4胜8负、CI跨零，0307／0304改善伴随0204损伤，可靠帧及新增失效保护未过
- [STAGE55_MATCHED_PARENT_CONTINUATION.md](experiments/06_sgla_uav_tracking/STAGE55_MATCHED_PARENT_CONTINUATION.md) — 用户已报告完整诊断完成，focus／crossed_matrix／branch_contrasts三表已齐；协议及历史复现入口保留
- [STAGE55_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE55_RESULTS_REVIEW.md) — **结果复核**：0204／0304当帧大差随起点变化；0307恢复附近同起点换头可放大收益，也存在种子与起点依赖的损伤
- [STAGE56_FIRST_TRANSITION_PRESERVATION.md](experiments/06_sgla_uav_tracking/STAGE56_FIRST_TRANSITION_PRESERVATION.md) — 用户已报告REVIEW，decision／policy／scope／paired／focus五份材料已齐；协议保留历史复现入口
- [STAGE56_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE56_RESULTS_REVIEW.md) — **结果复核**：对完整末帧−1.3179、双种子均负；对half +0.3947但3胜9负；控制复现通过，第一步保护仍有收益取舍
- [STAGE57_QUALITY_SELECTIVE_PRESERVATION.md](experiments/06_sgla_uav_tracking/STAGE57_QUALITY_SELECTIVE_PRESERVATION.md) — 用户已报告REVIEW，decision／policy／scope／paired／focus五份材料已齐；协议保留历史入口
- [STAGE57_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE57_RESULTS_REVIEW.md) — **结果复核**：质量选择保留20.52%参考，对完整保持−3.6057、双种子均负；0204双种子无失效，0176／0307恢复及0304保护未保住
- [STAGE58_PROJECTED_ENDPOINT_GRADIENT.md](experiments/06_sgla_uav_tracking/STAGE58_PROJECTED_ENDPOINT_GRADIENT.md) — 用户已报告REVIEW，decision／policy／scope／paired／focus五份材料已齐；协议保留历史复现入口
- [STAGE58_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE58_RESULTS_REVIEW.md) — **结果复核**：全部保持与647／1024步投影生效，对完整保持−2.7575、双种子均负；对同长度+1.6460，主要来自0176，0226单种子恢复崩溃
- [STAGE59_PARENT_COMPONENT_CONTINUATION.md](experiments/06_sgla_uav_tracking/STAGE59_PARENT_COMPONENT_CONTINUATION.md) — 用户已报告条件诊断完成，diagnostic／focus／crossed_matrix／factor_summary／exposure五份材料已齐；保留预定协议及历史入口
- [STAGE59_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE59_RESULTS_REVIEW.md) — **结果复核**：0304特定混合父框有32帧条件修复，0204主要受尺寸来源影响；0226／0176与0307呈不同中心×尺寸交互，没有统一放缩或全视频新方法结论
- [STAGE60_CAUSAL_SEARCH_STATE_VALUE.md](experiments/06_sgla_uav_tracking/STAGE60_CAUSAL_SEARCH_STATE_VALUE.md) — 用户已报告REVIEW、96条完整OOF完成，decision／policy／paired／scope／fit_support五份材料已齐；保留预定设计与历史入口
- [STAGE60_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE60_RESULTS_REVIEW.md) — **当前结果**：response对current +3.7427但CI跨零；future对immediate +3.6137，对response −3.5585且家族区间全负，能力保护未过；四候选与响应分支值得继续检验
- [STAGE61_NATIVE_HISTORY_MATCHED_RECROP.md](experiments/06_sgla_uav_tracking/STAGE61_NATIVE_HISTORY_MATCHED_RECROP.md) — 原始L20复用方案因GPU身份不符未运行；保留固定协议，后续改用L40全部六组重测
- [STAGE61_L40_DEVICE_MATCHED_RUN.md](experiments/06_sgla_uav_tracking/STAGE61_L40_DEVICE_MATCHED_RUN.md) — L40全部108条完整轨迹已完成，保留设备匹配方案与历史执行入口
- [STAGE61_L40_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE61_L40_RESULTS_REVIEW.md) — **完整视频复核**：原生history对current +1.7972、对recrop +6.5150但家族区间跨零，0226恢复保护未过；E收益保留0307损伤与种子依赖
- [STAGE62_CACHED_CANDIDATE_SELECTION_AUDIT.md](experiments/06_sgla_uav_tracking/STAGE62_CACHED_CANDIDATE_SELECTION_AUDIT.md) — 已完成缓存诊断；保留结果前固定方案与4项本机测试记录，0新增训练／图像／网络调用
- [STAGE62_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE62_RESULTS_REVIEW.md) — 全量候选诊断：0226与E0307失败附近候选不足，恢复附近有覆盖丢失和可见却输出差；全量事件仍有漏选机会
- [STAGE63_MATCHED_ONE_CHOICE_CONTINUATION.md](experiments/06_sgla_uav_tracking/STAGE63_MATCHED_ONE_CHOICE_CONTINUATION.md) — 已完成12例／48短分支／6000搜索／0训练，保留结果前固定方案与4项CPU测试记录
- [STAGE63_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE63_RESULTS_REVIEW.md) — 共同起点后继证据：0304一次q0保护、0307／2132在475一次q2选择均实现32帧良好；统一q0回退不足，四负例锚点dense也无良好框
- [STAGE64_CAUSAL_CANDIDATE_RELIABILITY.md](experiments/06_sgla_uav_tracking/STAGE64_CAUSAL_CANDIDATE_RELIABILITY.md) — 已完成96完整轨迹／432800搜索，保留原生fit侧连续质量／离散可靠性匹配协议、3项CPU测试与历史执行入口
- [STAGE64_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE64_RESULTS_REVIEW.md) — 最新完整政策结果：reliability对quality −4.3668、2胜10负，对Hann／q0也负且保护未过；E0304单种子修复，E两种子总体均负
- [STAGE65_CACHED_SAME_STATE_SELECTION.md](experiments/06_sgla_uav_tracking/STAGE65_CACHED_SAME_STATE_SELECTION.md) — 已完成120缓存数据集、135250状态出现次数；保留共同状态四规则／fit支持／10事件的固定协议和3项CPU测试历史
- [STAGE65_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE65_RESULTS_REVIEW.md) — **最新诊断**：0003良好q0被低框替换；0226／0307退化历史常无好候选，E0307唯一机会四规则都漏选；接管保护与弱候选推进需要区分，标准化差异包含跨折参考变化
- [STAGE66_NATIVE_Q0_TAKEOVER.md](experiments/06_sgla_uav_tracking/STAGE66_NATIVE_Q0_TAKEOVER.md) — 已完成原生五组60完整轨迹／270500搜索；保留绝对q0条件保护、fit率匹配门槛协议与4项CPU测试历史
- [STAGE66_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE66_RESULTS_REVIEW.md) — **最新完整结果**：protect对quality −2.8546、对margin −2.4791，0176恢复受损、0307未修复；稳定集0新增失败但保护未过，fit率匹配接近、评价实际率不同
- [STAGE67_MATCHED_VETO_CONTINUATION.md](experiments/06_sgla_uav_tracking/STAGE67_MATCHED_VETO_CONTINUATION.md) — 已完成7支持起点／28短分支／3500搜索，CSV修复成功；保留共同起点2×2协议及恢复历史，不重跑
- [STAGE67_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE67_RESULTS_REVIEW.md) — **最新条件诊断**：0176:310一次放行在protect后继下均值+0.4961、低IoU少21帧；0307对应点反而受损，不能统一放行或当作整视频改善
- [STAGE68_FIT_PAIRED_TAKEOVER_ADVANTAGE.md](experiments/06_sgla_uav_tracking/STAGE68_FIT_PAIRED_TAKEOVER_ADVANTAGE.md) — 已完成384对／84完整轨迹、475468搜索；保留匹配当帧／后继增益与全fit接管率控制的固定协议和测试历史
- [STAGE68_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE68_RESULTS_REVIEW.md) — **最新完整结果**：future AUC66.9254，修复0304退化当帧控制、0176／0147恢复有进展；对Q仅2胜10负，0307仍损伤，保护未过
- [STAGE69_CACHED_PAIRED_GATE_AUDIT.md](experiments/06_sgla_uav_tracking/STAGE69_CACHED_PAIRED_GATE_AUDIT.md) — 已完成384对／7真实成对起点／84缓存诊断；保留固定协议与4项CPU测试历史，零新推理／训练
- [STAGE69_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE69_RESULTS_REVIEW.md) — **最新诊断**：0176:310大恢复收益被future错判且边际特征未越界；0307恢复窗自身历史无好候选，预测与候选支持需分别改进
- [STAGE70_FIT_HISTORY_SOURCE.md](experiments/06_sgla_uav_tracking/STAGE70_FIT_HISTORY_SOURCE.md) — 已完成固定32对／16-8-8混合历史对照、24 fit历史／120完整评价／697592搜索；保留结果前协议与测试历史
- [STAGE70_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE70_RESULTS_REVIEW.md) — **最新完整结果**：mixed_future65.2286，对旧future−1.6968；0304稳定及旧E01／E02方向修复，0204新持续失跟、0307未恢复，保护未过；结束本轮覆盖验证，可准备有限RL对照
- [STAGE71_BOUNDED_SEARCH_PPO.md](experiments/06_sgla_uav_tracking/STAGE71_BOUNDED_SEARCH_PPO.md) — 已完成96实时fit视频／132完整评价、1027908搜索；保留冻结SGLA、PPO与同曝光监督／率控制的运行前协议和验证历史
- [STAGE71_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE71_RESULTS_REVIEW.md) — **最新完整结果**：PPO61.8565对监督−2.3570、两种子均负；0204双种子无失效，0304新增持续失跟、0307弱于监督，保护未过；不直接扩训当前配方
- [STAGE72_CACHED_PPO_DIAGNOSTIC.md](experiments/06_sgla_uav_tracking/STAGE72_CACHED_PPO_DIAGNOSTIC.md) — 已完成132评价缓存／96训练段诊断、1082000次规则决定；保留结果前协议与实现验证，零新训练／图像／SGLA调用
- [STAGE72_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE72_RESULTS_REVIEW.md) — **最新诊断**：同状态PPO／监督当前净差很小，自身滚动候选质量分化；概率多数近半、critic／actor梯度尺度差180～231倍，建议固定预算优化尺度对照，未确立唯一病因
- [STAGE73_SEPARATE_GRADIENT_CLIP_PPO.md](experiments/06_sgla_uav_tracking/STAGE73_SEPARATE_GRADIENT_CLIP_PPO.md) — 已完成96实时fit段／204完整评价、1352508搜索；保留分别裁剪与旧共同裁剪固定对照及验证历史
- [STAGE73_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE73_RESULTS_REVIEW.md) — **最新完整结果**：PPO62.3800，对原PPO+0.5235、两seed反向，对新监督−2.3894；actor步长增大但0304未修复、保护未过，不能只靠裁剪解决
- [STAGE74_DIRECT_FOUR_CANDIDATE_PPO.md](experiments/06_sgla_uav_tracking/STAGE74_DIRECT_FOUR_CANDIDATE_PPO.md) — 已完成96 fit段／144完整评价、1082008搜索；保留PPO直接选q0～q3、匹配监督／旧二元／Q及零恢复支线的固定协议
- [STAGE74_RESULTS_REVIEW.md](experiments/06_sgla_uav_tracking/STAGE74_RESULTS_REVIEW.md) — **最新完整结果**：四选一PPO67.2356，对匹配监督+4.0722且双seed正，对Q+0.9918尚不稳；0176／0307恢复、0304单seed保稳，0003及0304剩余损伤使保护未过
- Stage-75 L20 已完成 13 个起点和 52 条短分支。0003 首败有好框却未选中，0304／2172 在首败前已失去好候选。统一退回 q0 会破坏部分恢复。 [Stage-75 L20 结果复核](experiments/06_sgla_uav_tracking/STAGE75_L20_RESULTS_REVIEW.md) [固定方案](experiments/06_sgla_uav_tracking/STAGE75_FOUR_CHOICE_FAILURE_REPLAY.md)
- Stage-76 L20 已完成 108 条完整轨迹。8 帧收益监督比匹配当帧监督低 6.2616 AUC 点，PPO 稳定保护仍未通过。 [Stage-76 结果](experiments/06_sgla_uav_tracking/STAGE76_RESULTS_REVIEW.md) [固定方案](experiments/06_sgla_uav_tracking/STAGE76_MATCHED_HORIZON_SUPERVISION.md)
- Stage-77 已完成 105 个固定开发状态和 420 次搜索。0304 早期首败仍有公开好框，晚期 15 帧覆盖完整但网格无好框，伴随预测框持续偏宽。 [Stage-77 结果复核](experiments/06_sgla_uav_tracking/STAGE77_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE77_SGLA_MODULE_DIAGNOSTIC.md)
- Stage-78 已完成 9 个短窗。只改搜索尺度使 0304 主窗口均值 IoU 提高 0.1627，但使 0204 已有能力对照下降 0.6535，恢复保护未通过。 [Stage-78 结果复核](experiments/06_sgla_uav_tracking/STAGE78_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE78_MATCHED_SCALE_FEEDBACK.md)
- Stage-79 已完成首帧交叉。0204 限幅后强制一次 q2，整窗 28 帧均达到 IoU ≥ 0.5；0304 的同动作尺度收益保留。 [Stage-79 结果复核](experiments/06_sgla_uav_tracking/STAGE79_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE79_CONFIRMATION_AND_SCALE_CROSS.md)
- Stage-80 完成 84 条完整轨迹。限幅加保护比原尺度 PPO 低 0.9463 AUC，修复 0204 但 0304 首败提前，开发门槛未通过。 [Stage-80 结果复核](experiments/06_sgla_uav_tracking/STAGE80_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE80_FULL_SCALE_CONSENSUS.md)
- Stage-81 完成 84 条完整轨迹。混合尺度比原尺度 PPO 低 3.7707 AUC，两套混合方案均未通过开发门槛。 [Stage-81 结果复核](experiments/06_sgla_uav_tracking/STAGE81_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE81_MIXED_SCALE_FULL.md)
- Stage-82 完成 1,203 个同历史活跃状态。两种来源上混合布局的候选上界均下降，选择器重训门槛未通过。 [Stage-82 结果复核](experiments/06_sgla_uav_tracking/STAGE82_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE82_SAME_HISTORY_SCALE_SUPPLY.md)
- Stage-83 完成 60 条完整轨迹。短时保留旧中心比原尺度 PPO 低 1.6294 AUC，低 IoU 与最长失跟比例均升高，五项开发门槛均未通过。 [Stage-83 结果复核](experiments/06_sgla_uav_tracking/STAGE83_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE83_CONFLICT_CENTER_MEMORY.md)
- Stage-84 完成 27,050 个同历史配对状态。运动生成四候选的最佳 IoU 提高 0.00179，候选供给门槛通过。好框比例按视频等权略升，按帧累计新增 107、丢失 110。 [Stage-84 结果复核](experiments/06_sgla_uav_tracking/STAGE84_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE84_MATCHED_MOTION_CANDIDATES.md)
- Stage-85 完成 12 个开发视频的 60 条闭环轨迹。运动生成四候选比固定布局低 4.5442 AUC 点，五项开发门槛均未通过。 [Stage-85 结果复核](experiments/06_sgla_uav_tracking/STAGE85_RESULTS_REVIEW.md)
- Stage-86 完成 144 对同输出短续跑。单次中点干预在高预测位移组的 16 帧平均 IoU 低 1.38 点。 [Stage-86 结果复核](experiments/06_sgla_uav_tracking/STAGE86_RESULTS_REVIEW.md)
- Stage-87 完成 576 个布局与动作交叉条件。高预测位移组的平均 IoU 损失主要出现在 PPO 改选对照。 [Stage-87 结果复核](experiments/06_sgla_uav_tracking/STAGE87_RESULTS_REVIEW.md)
- Stage-88 完成 144 个固定布局窗口的备选写入诊断。三项信号均未显示稳定收益，实质差异集中于一个源视频。 [Stage-88 结果复核](experiments/06_sgla_uav_tracking/STAGE88_RESULTS_REVIEW.md)
- Stage-89 扩至 28 个开发源组。冲突窗口实质 IoU 差异为 11/38，普通窗口为 3/120。 [Stage-89 结果复核](experiments/06_sgla_uav_tracking/STAGE89_RESULTS_REVIEW.md)
- Stage-90 在冻结续跑中检验三项写入信号。排序 AUC 为 0.467 至 0.550，三项规则均丢掉冲突组唯一的 PPO 独有恢复。 [Stage-90 结果](experiments/06_sgla_uav_tracking/STAGE90_FROZEN_SIGNAL_AUDIT.md)
- Stage-91 两项固定模板外观信号保住一个原 PPO 恢复，也漏掉一个备选恢复，未建立稳定的切换依据。 [Stage-91 结果](experiments/06_sgla_uav_tracking/STAGE91_RESULTS_REVIEW.md)
- Stage-92 筛选后的短时历史在冲突窗口比固定首帧高 4.49 个 IoU 点，完整闭环仍待验证。 [Stage-92 结果](experiments/06_sgla_uav_tracking/STAGE92_RESULTS_REVIEW.md)
- Stage-93 完成 148 条完整轨迹。筛选历史比原 PPO 高 0.74 AUC 点，区间跨零，4 个 PPO 恢复未在规定窗口内保留。 [Stage-93 结果](experiments/06_sgla_uav_tracking/STAGE93_RESULTS_REVIEW.md)
- Stage-94 完成 25 次 PPO 恢复的复查，4 次未匹配事件在原恢复首帧均缺少好框。 [Stage-94 结果](experiments/06_sgla_uav_tracking/STAGE94_RESULTS_REVIEW.md)
- Stage-95 完成 274 个状态回放，四次未保留恢复分为全格点有好框但峰未保留、覆盖充分但定位失败、裁剪外目标。 [Stage-95 结果](experiments/06_sgla_uav_tracking/STAGE95_RESULTS_REVIEW.md)
- Stage-96 完成搜索中心与尺寸交叉。部分恢复关键帧只换尺寸即可补好框，部分需中心与尺寸共同调整。 [Stage-96 结果](experiments/06_sgla_uav_tracking/STAGE96_RESULTS_REVIEW.md)
- Stage-97 完成 50 条后继分支，新增 1 次恢复、丢失 2 次已有恢复，尺寸写入资格仍会接纳错误状态。 [Stage-97 结果](experiments/06_sgla_uav_tracking/STAGE97_RESULTS_REVIEW.md)
- Stage-98 完成尺寸记忆审计。两次恢复损失的首次分叉早于窗口内低 IoU 写入，后期错误引用也确实影响裁剪。 [Stage-98 结果](experiments/06_sgla_uav_tracking/STAGE98_RESULTS_REVIEW.md)
- Stage-99 完成25窗口／75分支。原规则／一次调整／持续更新恢复21／23／20；一次调整保留原21恢复并新增2次，仍有0085中途损伤。 [Stage-99 结果](experiments/06_sgla_uav_tracking/STAGE99_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE99_MATCHED_SINGLE_SCALE_PULSE.md)
- Stage-100 兼容运行完成28组／188轨迹。pulse AUC65.2127，比gated低0.6221；PPO恢复保留22/25，但新增丢失2次并损伤原稳定轨迹，开发保护未过。 [Stage-100 结果](experiments/06_sgla_uav_tracking/STAGE100_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE100_ONLINE_SCALE_EPISODE.md)
- Stage-101 完成1,834次同状态触发回放及61起点／122短分支。当帧跳过为339胜1,157平338负；0307局部改善，0304、0169和0076关键损伤未修复，没有新增完整AUC。 [Stage-101 结果](experiments/06_sgla_uav_tracking/STAGE101_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE101_MATCHED_TRIGGER_REPLAY.md)
- Stage-102 完成85,144个缓存状态审计。0304／0169关键帧有好框却错选，拒绝记忆写入也未阻止错框进入普通搜索历史；0307局部恢复补回，0076仍缺好框。 [Stage-102 结果](experiments/06_sgla_uav_tracking/STAGE102_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE102_CACHED_STATE_CHAIN.md)
- Stage-103 完成28组／188轨迹。两项四候选核验AUC60.9853／62.7318，均低于pair65.8348；局部0304可修复，但排序、稳定性和恢复损失未解决。 [Stage-103 结果](experiments/06_sgla_uav_tracking/STAGE103_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE103_FOUR_CANDIDATE_VERIFICATION.md)
- Stage-104 完成127,716个缓存状态审计。两项新法同状态丢好85／84帧、补好58／70帧；拒绝外观写入仍会提交几何，部分首败已缺好候选，需要检验提交机制的后继效果。无新完整AUC或GPU推理。 [Stage-104 结果](experiments/06_sgla_uav_tracking/STAGE104_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE104_CACHED_REPLACEMENT_STATE_AUDIT.md)
- Stage-105 完成259起点／1,036短分支。共同提交后继平均IoU提高0.01875／0.01219；部分窗口明确受益，也有严重损伤，17个参考恢复均未补回。已有条件机制证据，仍缺可靠线上提交条件和完整验证。 [Stage-105 结果](experiments/06_sgla_uav_tracking/STAGE105_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE105_MATCHED_STATE_COMMIT.md)
- Stage-106 完成56个源组留出的CPU门控和259起点评价。future后继效用+0.012838，但低于always+0.015469、myopic+0.014028及同率+0.013800；0304严重错判保留。另检查85,144个旧状态曝光，无新GPU或完整AUC，门控新增价值尚未建立。 [Stage-106结果](experiments/06_sgla_uav_tracking/STAGE106_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE106_CROSS_FITTED_COMMIT_GATE.md)
- Stage-107 完成56模型审计及85,144旧状态检查。计算重放通过；future训练内自身R²约0.142，留组MSE比固定截距高8.58%；0304损伤与0176救援互为最近训练近邻，0348有模式与状态交互线索，尚无可靠新策略。 [Stage-107结果](experiments/06_sgla_uav_tracking/STAGE107_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE107_FIXED_GATE_SUPPORT_AUDIT.md)
- Stage-108 完成四表示／224门控评价。组合future效用+0.013909，较原future+0.001071但6胜15平7负、最小留一负，仍低于always+0.015469；0304／0176局部决定改善，0348／0349等漏正收益，无新增完整AUC。 [Stage-108结果](experiments/06_sgla_uav_tracking/STAGE108_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE108_RELATIONAL_MODE_COMMIT_GATE.md)
- Stage-109 已完成960个均匀抽样开发起点／1,920短分支。组合future效用+0.003121，低于原future+0.003240、always+0.003937和同率+0.003495；主差−0.000120、6胜11平11负。提交干预有空间，冻结门控筛选价值未建立；无新增完整AUC。抽样表seed为随机种子，PPO种子须从context恢复。 [结果复核](experiments/06_sgla_uav_tracking/STAGE109_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE109_GT_FREE_SAMPLED_COMMIT_BRANCHES.md)
- Stage-110 已完成1,920共同状态／28预测包。校准生成集合最佳IoU0.670099，对固定+0.019737、22胜6负，超过四项生成控制；好框可用率+0.781个百分点但集中0349，新增35／丢21。点预测更差，旧PPO影子选框0.632668→0.479921，尚无完整AUC。 [结果复核](experiments/06_sgla_uav_tracking/STAGE110_RESULTS_REVIEW.md) · [固定设计](experiments/06_sgla_uav_tracking/STAGE110_LEARNED_SEARCH_PROPOSALS.md)
- Stage-111 已完成1,920状态／六集合／69,120次CPU actor。原PPO精确复现；校准臂几何重排和概率汇总IoU降至0.444759／0.436110，均低于原0.479921；GT挑最好排列也仅0.604447，低于q0的0.631912。排列依赖成立，简单换序未修复，需验证匹配新候选的评分训练。无新GPU/训练/完整AUC。 [结果复核](experiments/06_sgla_uav_tracking/STAGE111_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE111_PPO_SLOT_PERMUTATION_AUDIT.md)
- Stage-112 已完成4生成包/32监督评分器、84,468搜索及1,920状态评价。generated4共享评分IoU0.631974，对Hann+0.005600、对旧PPO+0.085889，但对q0仅+0.000062（11胜17负、两训练种子一正一负），低于fixed4/shared。2/4/6/8候选最佳持续增加，实际选择为0.629812/0.631974/0.630023/0.627226；未证明四最优。适配进展成立，稳定净收益和完整AUC未建立。 [结果复核](experiments/06_sgla_uav_tracking/STAGE112_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE112_NESTED_SHARED_SCORING_BUDGET.md)
- Stage-113 已完成五臂196条完整自身轨迹、725,283搜索。native/fixed_hann/generated_hann/fixed_shared/generated_shared AUC63.9605/64.5947/46.2415/64.1309/53.5418；生成共享对固定−10.5890、7胜21负、两训练种子均负，新增5原稳定失败并丢14/26原生参考恢复。固定历史供给进展未转成闭环收益，下一步先统一审计自身历史首个有害替换/供给消失，不扩K或挑seed。 [结果复核](experiments/06_sgla_uav_tracking/STAGE113_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE113_FROZEN_SHARED_CLOSED_LOOP.md)
- Stage-114 已完成196轨迹/203,329帧次缓存诊断。生成共享45失败中20起点仍有好框、17好q0被换低；0089/305、0304/114等随后持续供给不足。也有0080中等q0被换低和原已无好框事件；几何影子改变后继裁剪，但替代未来IoU未观测。零新GPU/训练，接续优先一次q0提交的匹配后继与救援对照。 [结果复核](experiments/06_sgla_uav_tracking/STAGE114_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE114_CACHED_FAILURE_CHAIN.md)
- Stage-115 已完成34起点/68条匹配短分支、8568新搜索。好q0被换低组后31帧IoU0.097310→0.315195、中等组+0.161010；原救援组0.634385→0.304051，6支持视频全负。L20同身份policy控制零漂移，无训练/新完整AUC；局部后继作用成立，统一保q0不足，需可靠公开的提交判别条件。 [结果复核](experiments/06_sgla_uav_tracking/STAGE115_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE115_MATCHED_Q0_CONTINUATION.md)
- Stage-116 已完成56条/58,094状态缓存审计及34匹配起点评价。连续性后继IoU0.299838对原0.180024有局部收益，但仍误伤救援；Hann近统一q0。同率可辨支持前两规则均0，联合仅3上下文/6点且对同率−0.018791；预测兼容AUROC0.830290是待验证线索，尚无可靠提交规则。零新GPU/训练/完整AUC。 [结果复核](experiments/06_sgla_uav_tracking/STAGE116_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE116_CACHED_ONLINE_EVIDENCE.md)
- Stage-117 已完成744去重起点/1488匹配分支、187488搜索。uniform448点主比较预测−连续性−0.001930，区间跨零、13胜1平14负；分层309点也未建立优势。控制同卡零漂移，无训练/新AUC。严格救援支持0：排除旧8救援及末尾约束后母体最多1个，不能据此验证救援保护；需区分普通状态误干预与救援压力目标。 [结果复核](experiments/06_sgla_uav_tracking/STAGE117_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE117_GT_FREE_SAMPLED_Q0.md)
- Stage-118 已完成112个CPU小模型/778点预测。均匀future−myopic−0.003097，CI[−0.006399,−0.000331]，8胜1平19负；旧救援0.634385→0.508706，虽减轻部分损伤仍未保护。future留组MSE比自身常数高14.03%，无新GPU/完整AUC，不采用当前头；后续先查公开证据与训练支持。 [结果复核](experiments/06_sgla_uav_tracking/STAGE118_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE118_PROVIDER_ISOLATED_COMMIT_LEARNING.md)
- Stage-119 已完成778点固定头诊断。均匀5严重错放/3漏益全部未超训练距离参照，旧8救援全部超参照；每头96例只有0～3大正/0～4大负、救援全0。697点近邻无材料性大效应，微小正负冲突不证明关键效果不可分。零新训练/GPU/AUC，优先有对照的关键支持扩展或表示增量。 [结果复核](experiments/06_sgla_uav_tracking/STAGE119_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE119_FIXED_COMMIT_SUPPORT_DIAGNOSTIC.md)
- Stage-120 已完成168个新CPU模型／778点评价、1484次RGB解码。均匀主比较扩展外观对扩展13维+0.001960、CI跨零；原支持外观对旧13维／打乱有次要正向信号，但分层不支持。扩展组合旧8救援全部接管q0、后继0.634385→0.304051，保护失败；无新GPU／完整AUC。 [结果复核](experiments/06_sgla_uav_tracking/STAGE120_RESULTS_REVIEW.md) · [固定协议](experiments/06_sgla_uav_tracking/STAGE120_SUPPORT_APPEARANCE_COMMIT_FACTORIAL.md)
- [STAGE45_TEMPORAL_SIGNAL_PILOT.md](experiments/05_uav_detection/STAGE45_TEMPORAL_SIGNAL_PILOT.md) — **暂不执行**的 YOLOFT 视频检测支线；保留实现与 CPU 检查记录
- [无人机检测研究方向调研](research/UAV_DETECTION_RESEARCH_DIRECTIONS_2026-10-29.md) — 检测文献与机制参考，不代表切换当前主任务

## 交接与维护

- 接续时先读 0.147 的 Stage-156 触发验证、0.146 的 Stage-155 L10 适配和 0.145 的 Stage-154 强制加算。确认集与论文目标见 0.48／0.44。 [工作交接与下次会话入口](../WORK_HANDOFF.md#0-下一次对话的直接接续入口)
- [历史写作材料说明](archive/README.md)
- [整理报告](maintenance/CLEANUP_REPORT.md)
- [逐文件整理清单](maintenance/CLEANUP_MANIFEST.json)
- [Stage-18历史预声明修订](../STAGE18_FULL_DEVELOPMENT_AMENDMENT_V1.json)
