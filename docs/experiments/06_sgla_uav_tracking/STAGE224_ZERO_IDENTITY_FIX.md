# Stage-224零残差重放修复（identity_v2）

日期2026-11-29。用户服务器在新数据采集后的零头核验处退出，未报告完成训练。旧入口对零残差做size/offset→角点→size/offset往返，不能保证浮点恒等；原生逐张推理与四视图batch4核验也不一致。另旧核验通过NumPy dense解码，而在线使用Torch选框与Python坐标回映射。原本小尺寸CPU容差测试没有覆盖这些情况。

本地已用真实CENTER复现零残差map漂移（5.960464477539063e-08），并用确定性近似并列峰构造复现batch1/batch4选峰变化。尚未取得服务器首份失败NPZ，不能宣布这两者之一就是此次服务器错误的唯一触因。

修复：

1. 在原size/offset上只加“角点修正前后之差”，零残差时差值精确为0；不旁路残差计算，保留零初值的有效梯度。原生size最小值1e-4高于最后的1e-6保护。
2. 零头控制及固定读出逐张调用CENTER，匹配在线batch1；训练仍是所有组匹配的batch4，不改变四视图、损失或参数预算。
3. 固定读出与核验直接执行原生cal_bbox、mean、乘search_size再除factor、Python map_box_back和clip_box的运算顺序。原stage194 NumPy工具及其他冻结文件不改。
4. 每源首个固定时刻四视图保留原生batch1、零头batch1和原生batch4的选峰、map误差及真实图像框误差，写入zero_readout_diagnostics/<group>.npz/receipt/json，失败也先落盘。0.001px容差不放宽。

本修复不改变原科学设计：四组核心＋edge控制、20模型5120更新、418完整OOF、唯一主比较joint−baseline。新增原生头对照计算成本单列native_head_replay_examples（每源8例），不能隐藏或换算为FPS。

原协议保留作为设计来源，本说明以独立SHA绑定修复版manifest；numeric_revision=zero_identity_singleton_v2。旧输出根的代码哈希绑定不修改，旧缓存不删除、不挪动、不与新修复版模型混用。默认新根output/stage224/crop_stability_visible_anchor_identity_v2；会重新采集四视图。已有旧输出上的未训练原始张量仍保留，但本修复不做未经验证的跨manifest导入。

Git同步修复后，在服务器原环境执行（显式设置新根，覆盖可能残留的旧变量）：

```bash
cd ~/workspace/paper
export STAGE224_ROOT="$PWD/output/stage224/crop_stability_visible_anchor_identity_v2"
bash tools/run_stage224_crop_factorial.sh
```

若仍未过，错误会给出实际误差、源组、帧和视图；先查看该JSON，不放宽容差。CPU回归与修复哈希另记录为stage224_identity_fix_validation_20261129.json。真实L20重放仍待服务器验证。
