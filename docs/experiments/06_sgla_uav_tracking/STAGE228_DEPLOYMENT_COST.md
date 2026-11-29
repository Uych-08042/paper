# Stage-228：冻结方法的无审计部署成本验证

固定日期2026-11-30。用户授权执行下一步实验。Stage-227已在28确认源复现定位收益；本轮仅补实际部署成本证据，不增加训练、模块、超参或确认源。原生/pre/post与226全部8权重冻结，沿用38开发源的原19/19 OOF模型关系和两个seed。四个模型不融合，不挑最佳，不使用已消费28确认源计时或调参。

## 唯一执行改动与正确性门槛

原226测量包含NativeObserver、逐块计数、token克隆及内部同步。本轮新增直接调用冻结Runtime.prepare/prefix/selector及原候选块、226 head/212 decode的部署执行路径，关闭全部forward hook、审计特征复制、逐帧落盘和Observer内层计时同步；保留功能所需张量、原生MLP输入clone及前置候选Runtime.candidate原有clone。没有改精度、编译、注意力实现、裁剪、路由、Hann、clip、模板或状态规则。

每帧仍一次裁剪和共享F6：原生读出更新下一帧搜索状态，适配读出只对外输出框。pre重算一次候选块，post直接使用原生候选块输出。所有组均直接函数调用，避免仅对一种方法移除公共包装成本。后置仍需要第二次CENTER，不能称单头、原生加速或模型压缩。

先完成全38源×5个arm/seed的190条完整轨迹，与226物理NPZ/receipt/导出SHA绑定的frame_id、parent、boxes、reference_boxes、next_parent和layer逐项精确比较；任一差异直接停止，不以近似AUC或放宽容差替代。全部190条门槛通过后才开始正式计时。两个原fold各取字典顺序首个held源，在计时外做5组实际hook探针，共10行，核验原生7block/1head、pre8/2、post7/2、均1selector，探针之后立即移除hook。

## 隔离计时与资源

同一型号GPU允许首次UUID变更，软件/checkpoint/config/模型身份其余项保持；续跑绑定同一GPU/runtime。单进程、无本实验并发worker、batch=1、float32；同卡运行时避免另有GPU工作。完整原生网络常驻，每个测量单元只有当前适配器驻GPU，其他7个在CPU；切换、模型加载、GC/empty_cache、初始化不计时。

全部38开发源各取前200搜索帧（不足取全），从原首帧初始化；每单元前20搜索帧暖机，短序列最多舍弃n−1帧、至少留1帧。每源5次重复，每次轮换5个arm/seed的执行顺序，因此各组遍历全部5个顺序位置。共950个测量单元。每次都从首帧开始，不用原生真值轨迹强制父框，不跳过历史来预置状态。

一遍真实逐帧执行记录两个范围：pipeline从图像已读入开始，包含采样/预处理/模型/两路解码及状态更新；io_pipeline从文件读取前开始，还包含真实读图、解码和RGB转换。开始前与结束后CUDA同步；总范围共用起止，不在pipeline内增加额外审计同步。初始化、完整性SHA、统计、进度、NPZ写入均在计时外；不逐帧写文件，完成一单元后原子保存数组与收据。

图像通过原开发reader验证；计时使用相同底层read_rgb，不把SHA校验计入部署耗时。各源计时前后重新校验其全部测量图像SHA。前置完整正确性推理和重复读图使OS缓存已热，明确这是热文件缓存下的读图范围，不测冷盘、不宣称传感器到显示的系统端到端FPS。所有计时输出仍须精确对应完整正确性轨迹前缀，避免计时路径偷偷改变结果。

每单元导出暖机后median/P95/mean、实际帧数及顺序。GPU峰值统计在暖机后reset：记录baseline allocated、peak allocated和peak reserved。allocated表示PyTorch分配口径，reserved受分配器影响；不当作整卡进程总显存。参数报告原生完整网络加当前单个适配器，不将未执行的候选层假装删除。CPU测试的显存标记−1且gpu_memory_measured=False，不产生GPU资源结论。

## 预设统计与结果解释

每源/策略先对5重复及两个适配seed平均单元统计，原生每重复一次；再38源等权，源是独立统计单位。P95列是各单元P95的平均，不能当作合并所有帧的全局P95；不由平均中位延迟倒推出真实整段FPS。

唯一主要比较为每源post/pre的pipeline median延迟比，报告源等权均比、源中位比及20000次源bootstrap/seed24194的名义95%区间。全部输出精确且区间上界<1才记录本设置下后置快于前置。区间跨1时保留少一次候选块的结构事实，不宣布部署加速。io_pipeline与P95、post/native及pre/native为支持比较，共12行，不作全族校正。相对原生额外成本必须一并报告，不能只报对pre改善。

原有226开发AUC及227确认AUC保持原范围引用，本轮不产生新训练或新精度贡献。结果保持REVIEW，真实延迟及显存待服务器观察。完整性哈希支持归档一致性，不独立证明机器空闲、执行时序或物理计时真实性。

## 离线运行、续跑与产物

依赖服务器已有Torch/CUDA/OpenCV、原始checkpoint、226完整物理模型和190条轨迹，以及76/89/93/121/170/188/191七个开发数据来源树。无需194/208/225特征或模型树、无需227输出和确认数据。脚本不联网、不下载、不安装依赖，默认GPU0、单进程。

```bash
cd ~/workspace/paper
bash tools/run_stage228_deployment_cost.sh
```

默认STAGE228_ROOT=output/stage228/frozen_deployment_cost_v1，STAGE226_ROOT=output/stage226/adapter_placement_v1；七来源ROOT和CHECKPOINT沿原226入口。后台运行：

```bash
mkdir -p output/stage228
LOG="output/stage228/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage228_deployment_cost.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG"
tail -f "$LOG"
```

支持Ctrl+C后相同命令续跑：已原子保存的完整轨迹和完整计时单元校验后复用，未完成单元从首帧重跑。不同机器/软件/设计不能混入同run。每个计时单元保留session_id，执行表列出跨会话复用数量；多会话会引入环境时间差，须在解释中披露。总体进度按轨迹/计时搜索帧推进，探针和输入校验为计时外工作。

输出9表、manifest/decision及自动TXT，含190正确性、10调用探针、950计时行、114源汇总、3总体、12配对、3资源、8模型来源。查看stage228_paired.csv中的主延迟比及stage228_resources.csv，优先回传自动stage228_results_*.txt。无自动commit/push、不改226/227代码或协议。

## 本地验证边界

4项完整CPU测试49.329秒通过，含真实小型仓库CENTER及从源文件提取的原始BaseBackbone.forward/forward_test、网络forward、tracker.track/map_box_back；L7–L12六种路由下三组输出、父框、原生参照和下一状态精确一致，实际7/8块与1/2头调用正确。38合成源完成190轨迹、950计时单元和9表导出，完整单元复用、轨迹差异停止、计时输出核验、hook拒绝/异常清理、图像与产物篡改拒绝、源等权延迟比统计通过。先行3专项11.383秒为同套子集，不另算独立证据。

Python3.10语法、CLI帮助、Bash语法与diff检查通过。CPU夹具为8维token/真实小CENTER与合成RGB图像，不是实际192维SGLA部署；CPU计时只验证工作流，显存标记不可用。本机CUDA不可用，且无226物理模型/轨迹和完整开发数据，未登录服务器或启动真实GPU实验，尚无本轮实际加速结论。[本地核验记录](results/stage228_local_validation_20261130.json)。
