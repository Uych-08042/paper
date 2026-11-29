# Stage-224原图支持判定与梯度探测修复（probe_v3）

日期2026-11-29。用户identity_v2已通过零头控制，训练在固定1/2/256步未观察到非零稳定性梯度而退出。旧代码存在几何支持判定漏洞：用float32归一化标签算覆盖率，再用1e-9阈值判断full。已本地复现原图中完全包含的[60,60,2,6]框被算成0.9999999105930355、误分partial。此前CPU流程使用20×20方框，未覆盖该非二进制比例。

不能仅据异常文本判定服务器全fit池确实无梯度；原始失败历史未导出。修复保留非零梯度要求，不靠跳过检查继续运行。

## 修复范围

- 直接以float64原图GT角点和sample_target实际整数窗口/非padding范围做包含与相交判定。完整包含直接记full/1，不用float32面积比作full准入；部分覆盖比例仍单独报告，不加宽容差。
- 配对位移使用实际整数窗口原点之差，仍要求两个视图都full且位移≥1px。更正原先误用浮点map_box_back原点的实现，保持原科学定义。
- 每模型先保存fit支持、实际draw有效配对数及原1/2/256步支持。在启用稳定性且有效的更新上持续探测，直到观察到非零梯度，再保留原固定步探测。draws、更新数、损失权重不变，不为得到梯度而重抽样。
- 无有效draw在训练前停止；所有有效更新均探过仍无梯度也停止，保存probe_diagnostics的JSON和完整失败history.csv。真实无效干预不标记成功。控制组不做未启用正则的额外反传，额外probe反传次数单列成本。

原224设计协议和identity_v2数值说明保持原字节，新说明独立SHA绑定probe_revision=physical_support_adaptive_probe_v3。四组核心＋edge控制、20模型/5120更新/418完整OOF、比较与停止规则不变，仅更正实际支持实现并提高观测覆盖。真实GPU仍待验证。

## 复用已采集F7

新probe_v3根不修改旧identity_v2的manifest、缓存或模型。可显式指定--feature-source/STAGE224_FEATURE_SOURCE：

1. 校验旧manifest自指纹、同一来源/划分/完整runtime/科学设计/两个旧协议哈希及已知v2代码；其他依赖须与当前完全相同。
2. 逐序列验证NPZ/receipt SHA、metadata和原194身份；未提交缓存不导入，缺失时正常采集。
3. features/target/parent/factor/origin/bounds/truth等逐数组保持相同，仅重算coverage_fraction/stratum/pair_valid/pair_distance；新缓存附feature_imports收据。
4. 旧模型、优化日志和固定读出不导入，所有组在同一修复支持上重新训练，避免配对曝光混用。

旧图像/F7工作可复用，零头控制仍执行。不是手改旧哈希。

```bash
cd ~/workspace/paper
export STAGE224_FEATURE_SOURCE="$PWD/output/stage224/crop_stability_visible_anchor_identity_v2"
export STAGE224_ROOT="$PWD/output/stage224/crop_stability_visible_anchor_probe_v3"
bash tools/run_stage224_crop_factorial.sh
```

如旧目录是自定义路径，FEATURE_SOURCE应指向实际identity_v2根。GPU型号/UUID/软件必须与特征来源完全相同，否则拒绝复用。省略FEATURE_SOURCE则在新根重新采集。

失败时区分NO_ELIGIBLE_DRAWN_PAIRS与NO_EFFECTIVE_GRADIENT_ALL_ELIGIBLE，并给JSON路径。不会自动放宽门槛或更改目标。

## 本地验证与限制

完整13项CPU回归通过，185.727秒；此前新增5项专项分别24.931秒与12.859秒通过。覆盖非方形误分类、固定探测步全部无支持但其他更新存在非零梯度、真正零梯度256步后停止并落盘、完全无配对训练前停止、v2原始F7严格导入/支持修正/续用/原文件不变、篡改与runtime/模型变更拒绝。完整合成流程完成20模型/5120更新、44条短合成轨迹、14表，fit隔离、模型续用及诊断审计篡改拒绝通过。

Python3.10语法、CLI帮助、Bash语法通过；已知v2三个代码SHA与Git HEAD原字节相同，原科学协议/identity_v2说明/模型SHA保持原值。执行表报告采集预算、已导入F7搜索数和额外probe反传次数，预算不冒充本轮实际新采集。

测试使用真实仓库小型CENTER、合成图像与模拟分区运行，不是服务器L20/真实独立spawn或跟踪收益。服务器旧失败原始历史未取得，几何漏洞已确定复现，但不能认定它是该次失败的唯一原因。未登录服务器、删除旧缓存、改写旧manifest或代commit/push。机器记录：results/stage224_support_probe_fix_validation_20261129.json。
