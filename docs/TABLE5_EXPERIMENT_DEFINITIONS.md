# Table5式消融：定义、运行与交付

2026-11-30。保留原项目和已经完成的修订实验，新增独立消融入口，不改动冻结的src模型或历史train.py。目标是形成与原表结构相近、定义清楚且结果可追溯的消融表，不预设完整模型必须胜出。

## 1. 对照设计

| Panel | 行 | 实际操作 | 复用/新训练 |
| --- | --- | --- | --- |
| A | CAM contribution disabled (alpha=0) | 药物及副作用的CAM贡献均关闭，保留结构和GAM；原代码仍计算CAM，不能用作删除模块后的运行成本 | 已完成no_fusion十折复用 |
| A | Without HSLM drug branch | 真正移除药物三层GAT和DiffPool；剩余CAM药物表示归一到权重1，副作用GAM/CAM融合不变；无池化辅助项 | 新增十折 |
| B | Molecular topology only | 每个原子的109维输入替换为同一个e1向量，保留分子连接与原子数；副作用MedDRA输入保留 | 新增十折 |
| B | Frozen pretrained drug encoder | 仅加载同外折修订主模型的药物GAT+DiffPool并冻结；CAM、GAM及解码头重新初始化并训练 | 新增十折，预训练复用 |
| B | Trainable pretrained drug encoder | 与上一行使用相同来源药物权重、相同其余初始化，药物编码器可训练 | 新增十折，预训练复用 |
| C | C=16 | 仅改变簇容量 | 新增十折 |
| C | C=64 | 同上 | 新增十折 |
| C | C=128 | 同上 | 新增十折 |
| C | Full H-DrugNet C=32 | 已验证的固定配置主模型 | 已完成main/warm十折复用 |

合计9行、90个fold记录，其中70个新增训练、20个有效历史修订结果复用。新配置仅限上表，不扩展学习率搜索或更多容量。

这些是“类似原表”的真实控制，不能将原表数值搬过来：

- alpha0行明确叫关闭CAM贡献，不冒充物理删除了整个CAM及其计算。
- topology only是分子拓扑输入控制，不是IGMC矩阵补全；不能使用原Topology Only0.696等旧数值。
- frozen encoder是同折监督预训练的药物结构编码器固定，不是Mol2vec等通用固定特征，也不是整个模型都冻结。
- 冻结与可训练的预训练对照共享额外预训练成本。它们互相比，才能辨认冻结效果；不能与从头训练主模型混成相同总训练预算的因果对照。
- 删除HSLM后，剩余药物CAM权重取1，避免仅因表征幅度缩小产生人为性能下降。
- 容量改变也改变assignment参数量及正则化行为，不称严格参数匹配，不据测试选“最优C”。

## 2. 共同实验设置

Warm-start十折，沿用保存的划分构造函数，seed20261125，训练/验证/测试掩码互斥。副作用图仅用训练掩码频率，k_nn=10。Adam、LR1e-4、WD1e-3、batch10、最多500epoch、验证观测RMSE早停patience20、梯度裁剪1。未观测权重0.03、伪目标0.5，主配置link1/entropy0.1，alpha0.15。

所有新表来自固定配置，不混用先前validation-selected学习率优化结果。回归仅在测试观测对上计算；mAP/AUC/NDCG@10/P@15/R@15按修订PU候选集合计算。十折均值±样本SD，完整保留正负结果。

预训练对照严格验证train/validation/test三掩码完全一致，以及数据hash、来源checkpoint。禁止跨折加载。只迁移药物结构子模块，其他模块两行使用相同seed及初始化；测试预测不参与checkpoint选择。

## 3. 已完成验证

- 7项CPU单元测试通过：结构分支移除及梯度、恒定原子输入、预训练初始化匹配、冻结参数一步更新不变、跨折拒绝、三种容量维度与有限性。
- 8种GPU Smoke Test通过：7个新变体及一个full参考，真实数据、batch10、一批训练、一轮验证/测试；全部标为SMOKE_ONLY，不进入科学表格。
- 新旧full入口一步训练权重最大差5.74e-7，验证预测最大差1.91e-6，在1e-5容差内一致；不宣称逐bit一致。
- 从last.pt恢复并续到epoch2通过。
- 原train.py与src源码hash保持不变，不破坏历史实验或旧任务续训。
- Smoke峰值约7.14–7.19GiB；正式任务仍按每GPU至少14GiB空闲门槛启动。

验证记录：[smoke_qa.json](../results/table5_delivery/smoke_qa.json)。Smoke结果只验证可执行性，不是任何变体优势的证据。

## 4. 当前已启动的首折试跑

已在当前容器两张RTX3090上启动pilot：7个新变体各运行fold0，按正式最大500epoch及早停规则。每卡一个进程，完成一个后取下一个。后台进程记录见[启动记录](../results/table5_delivery/pilot_process.json)，日志见[首折启动日志](../results/table5_delivery/pilot_launcher.log)。

当前pilot结束后只完成首折，不自动等于完整十折；后续all阶段会跳过这些已完成输出。不要把首折或Smoke写成十折结果。

## 5. 一条命令运行或续跑完整十折

在pilot结束并释放协调锁后，使用：

```bash
bash <repository_root>/scripts/platform_table5.sh --gpus 0,1
```

若在平台申请到一个可见4卡任务，使用：

```bash
bash <repository_root>/scripts/platform_table5.sh --gpus 0,1,2,3
```

GPU编号为容器内可见编号。每卡独立训练一个fold，不采用单模型多卡，也不把两个模型同时塞到一张卡。

同一命令可恢复：已完成结果来源核验后跳过；有last.pt的中断任务带resume继续；无checkpoint的失败启动配置/日志归档后重试。每折保存launcher.log、config/history、best/last、掩码、验证预测与测试预测。

同一输出目录使用原子共享目录协调锁，只允许一个调度器，同时每折还有writer锁。不要把同一命令重复提交成两个并行平台任务；重复提交会明确拒绝，而不会重复训练。当前版本按“一个平台任务内申请2或4卡”使用，不套用旧学习率任务A/B认领方案。

如需先验证环境：

```bash
bash <repository_root>/scripts/platform_table5.sh --stage smoke --gpus 0,1
```

这条也要等当前协调锁释放。默认完整阶段会检查环境、记录日志，随后执行all。已有Smoke通过时无需反复运行Smoke。

## 6. 耗时与截止约束

历史主模型warm十折合计约1.26 GPU小时，平均完整折453秒。按相近早停长度外推，70个新增任务约8.8 GPU小时：

| GPU数 | 理想训练墙钟估计 |
| --- | --- |
| 1 | 约8.8小时 |
| 2 | 约4.4小时 |
| 4 | 约2.2小时 |

这不是承诺。不同变体，尤其预训练后重新训练的控制，其早停长度可能不同；还需考虑I/O、报告和长尾任务。应以当前首折history更新。2026-11-30约20:33启动准备时，距当天结束约3.5小时，因此不能保证现有两卡在今天内完成70个新任务。四卡更接近目标时间，仍需实际试跑确认。当前先启动首折，避免把等待训练消耗成一次对话时限。

预计checkpoint存储约20–30GiB；入口要求至少30GiB空闲。未经确认不清理历史产物。

当前训练依赖本容器存活。正常SIGTERM会终止子进程并释放锁，后续同命令续跑。SIGKILL/容器硬关闭可能残留锁；只有确认owner记录对应任务已停止后才可清理，不可在仍有writer时删锁。

## 7. 自动结果、表格和图

输出根目录：`experiments/table5_ablation/`。

每折结束刷新summary：

- fold_metrics.csv：原始逐折指标及来源目录、复用/新训练标记。
- mean_sd.csv：仅完整十折行的均值、样本SD及描述性t区间半宽。
- table5.tex：保留A/B/C结构；未完成十折的行显示PENDING，不用小样本均值冒充完整十折。
- completeness.json：每行已完成fold及缺失列表。
- paired_tests.json：完整后自动计算预声明家族。主模型对6种从头训练控制共24项；可训练/冻结预训练对照4项为单独家族，各做Holm校正。CV训练集重叠，均为探索性检验，不按p值筛结果。
- 完整9行后调用现有plot_results.py自动输出RMSE均值/SD图，并保留PDF/SVG/PNG/TIFF和图形QA；未完成时不生成可误认成最终表的完整比较图。

只重新汇总、不重新训练：

```bash
bash <repository_root>/scripts/platform_table5.sh --stage summarize
```

建议在训练停止或完成后独立调用。所有科学结果保存在实验目录中，报告失败不会要求重训已完成折。

当前可审阅的表结构快照：[table5_current.tex](../results/table5_delivery/table5_current.tex)。其中PENDING是缺失标记，不是实验结果。完成后以summary/table5.tex为准。

## 8. 文件索引

配置：[suite](../configs/table5_suite.json)、[变体配置目录](../configs/table5)。

代码：[独立模型控制](../scripts/table5_models.py)、[训练](../scripts/train_table5.py)、[调度](../scripts/run_table5.py)、[汇总](../scripts/summarize_table5.py)、[平台入口](../scripts/platform_table5.sh)、[必要测试](../tests/test_table5.py)。

此轮不修改KDE图、主实验表或外部基线数值；不沿用原表4.276/3.444等旧消融结果，也不预先写入完整模型必胜的结论。
