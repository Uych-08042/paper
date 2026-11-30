# Stage-232：纯缓存分解选择上限与训练内到留出的预测偏差

固定日期2026-11-30。用户授权231后的离线诊断。本轮不改门控、不加网络、不调阈值/α、不训练新适配器；只读230/231物理缓存及原GT标签，0图像读取、0新推理、0GPU/检查点/PT加载。复算4份已有CPU闭式解用于核验，不发布新预测器或替代原探针。开发与UAV123一起输出，后者保持探索身份，不新增未见确认。

## 固定问题与来源

1. GT理想选择相对full/native的收益，来自原生定位差帧，还是原生已好帧上的适配损伤保护？是native/half/full哪种理想动作贡献？
2. 231线性探针的预测收益，从适配器训练内fit标签到held源/UAV123，是否出现乐观偏差、校准失配或输入分布改变？

固定38开发源、123 UAV123序列/91path、原两fold双seed。每模型19fit+19held+123目标序列，4×161=644诊断案例。所有输入绑定已审230/231四个原包的SHA、自指纹、表SHA、物理manifest/decision以及逐NPZ/receipt。原生特征来自231，fit半/全框来自231 fit_trace，held/目标域半/全来自230；GT用原开发来源和UAV123已核标签，不调用图像reader。

## 首先核验原探针

重建每个fit池的原生特征、三框IoU和pool SHA，按231原公式重算mean/scale/coef/分位阈值/best_action等，float64数值最大绝对差必须≤1e−12，分组和离散字段精确一致。UAV123的所有探针参数与开发原数组逐项精确比较，并核复制metadata/文件SHA，补足上轮TXT无法检查系数的限制。失败直接停止，不容差调参。

held/目标域用固定原探针重算预测收益和动作，精确对应231保存的probe/oracle动作，预测收益容差≤1e−12；同动作预算shuffled三种动作数精确一致。native/half/full/probe/oracle/fit_best AUC重算须对应231每模型每视频摘要，标量重聚合容差1e−10；不是放宽原逐帧框身份。

## 收益分解：可加，不是因果解释

按原生GT IoU预先固定四层：无效GT、IoU<.2、.2≤IoU<.5、IoU≥.5。另按oracle动作native/half/full分三层。每个案例以全部搜索帧为分母，计算各层oracle−full和oracle−native的AUC贡献、oracle−full IoU贡献与帧比例。每个分区的贡献之和必须精确重构总收益（误差≤1e−10）；原生质量层和oracle动作层是两个独立分区，不跨区相加。

无支持层的无条件贡献为0，这是分解中的零贡献；不能把它解释为有样本但没有收益。oracle使用GT，仅离线选择上限，分层也读GT，不可在线部署。这里“错误类型”只表示原生质量严重程度与理想动作，不区分裁剪覆盖、匹配误读、中心/尺度等根因，不能据此作机制因果断言。

## 预测误差与校准

half/full两个离线目标仍为IoU_adapted−IoU_native。按各源有效GT帧计算实际/预测均值、预测−实际的bias、MSE、预测正比例、实际正比例及真阳性/假阳性/漏阳性帧比例。无效GT不进入这些条件均值；AUC仍保留无效帧在分母。

**主要诊断量：held/full的源等权预测bias对0。** 用38源先平均seed、再源等权，20000次bootstrap/24194，CI下界>0才记“留出full收益存在平均乐观偏差”。这是诊断，不是新方法提升或过拟合因果证明。其他fit/held/uav123×half/full的bias，以及held−fit的实际均值/预测均值/bias为支持描述，共12配对。

held−fit按相同原始源配对，但同一源在两相位使用的是不同fold适配器（该源训练内模型与该源留出模型）；不是同一模型对同一源的前后比较，差异混入模型身份与训练归属，不能独立归因于域偏移或过拟合。

fit均值bias接近0也不能当作充分拟合证据：原回归含不惩罚的截距，加权训练残差均值接近0本就是估计方程的性质。应结合MSE、校准箱和held误差看；若held均值没有乐观偏差，也不代表条件收益能够区分或存在有效门控。

对每个探针/目标，仅用原19fit源有效帧的源均衡预测收益，取25/50/75%分位形成4箱。边界固定应用于held/UAV123，不用目标域重分箱、不修改决策。各箱先计算源内无条件质量贡献/帧质量，再源等权汇总；条件均值为总体贡献÷总体箱比例，空箱留空，不填零。

原始4响应特征按原fit mean/scale得到z，报告源等权mean_z、mean_abs_z和|z|>3比例。阈值3固定，不能据此直接认定OOD、训练检测器或选择新的阈值。目标域仅描述，不参与新归一化、拟合和策略选择。

## 聚合与执行

相位fit、held各38源，UAV123为91共享path代理；先同源/模型内平均序列，再源内平均模型，再源等权。来源代理不保证独立录像，开发反复使用，支持区间未多重校正，目标域始终探索。fit标签对原适配器是训练内，但探针原held组保持不交，不将训练内校准当泛化证据。

默认STAGE232_ROOT=output/stage232/cached_gain_diagnostic_v1，单CPU进程、NumPy float64重算，线程数固定1。无需checkpoint、Torch或CUDA；旧代码中GPU函数只作为不可变来源依赖，不调用。GT加载需七开发来源树（默认读231 dev manifest的原source_paths，可用--stage76-root等显式改到同字节数据）和UAV123标签。无需原图解码或新特征缓存。

```bash
cd ~/workspace/paper
bash tools/run_stage232_gain_diagnostic.sh
```

后台：

```bash
mkdir -p output/stage232
LOG="output/stage232/run_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash tools/run_stage232_gain_diagnostic.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG"
tail -f "$LOG"
```

完整案例原子缓存支持Ctrl+C续用；每次仍重建来源和核原探针，以防输入变化，已完成案例省去统计重算，未完成重跑。独立输出不写回230/231。不自动调门控/α、不选择数据集或训练新模型，不commit/push。

自动15表、manifest/decision及stage232_results_*.txt。固定行数：probe_reconstruction4/source_replay644/case_metrics644/gain_errors1288/gain_error_source334/gain_error_summary6/oracle_decomposition4508/oracle_source1169/oracle_summary21/feature_shift2576/feature_summary12/calibration5152/calibration_summary24/paired12/execution1。CPU真实结果需要服务器物理缓存；本机只有TXT，尚不能算出真实逐帧分解。

## 本地验证

3项纯NumPy CPU回归17.676秒通过：两个真实231原包解析/哈希；小型真实NPZ/receipt绑定与缓存篡改拒绝；644案例全流程（来源用内存夹具、每序列5搜索帧）覆盖fit/held/UAV123、4份闭式解重构、目标参数逐数组相等、错误参数停止不发布decision、15表、可加分解/无效GT/空分箱、fit-only边界、完整案例续用与输出篡改拒绝。开启ResourceWarning为错误后通过。模块导入未加载Torch，Python3.10/CLI/Bash语法/diff检查通过。未读取服务器真实NPZ或发布真实误差结论。[机器记录](results/stage232_local_validation_20261130.json)。
