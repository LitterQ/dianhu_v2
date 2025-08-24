final_* LODO 训练与评估指南

本说明文档汇总了仓库中以 final_*.py 开头的“留一域(LODO)”训练与评估脚本的用途、参数与用法，便于统一运行与复现实验。

适用脚本

- final_cnn_trainer.py
  - 基于: cnn_trainer.py
  - 数据目录默认: processed_data
  - 产物前缀: cnn_lodo_*
- final_cnn_trainer_v2.py
  - 基于: cnn_trainer_v2.py
  - 数据目录默认: processed_data_v2
  - 产物前缀: cnn_v2_lodo_*
- final_lreg_trainer_2.py
  - 基于: lreg_trainer_2.py
  - 数据目录默认: processed_data
  - 产物前缀: lreg_lodo_*
- final_lreg_trainer_2_v2.py
  - 基于: lreg_trainer_2_v2.py
  - 数据目录默认: processed_data_v2
  - 产物前缀: lreg_v2_lodo_*
- final_rnn_trainer.py
  - 基于: rnn_trainer.py
  - 数据目录默认: processed_data
  - 产物前缀: rnn_lodo_*
- final_rnn_lreg_trainer.py
  - 基于: rnn_lreg_trainer.py
  - 数据目录默认: processed_data
  - 产物前缀: rnn_lreg_lodo_*

所有脚本均实现 LODO：每次留出一个域作为 Out-of-Domain 测试集，其他域合并训练并在其上拆分 In-Domain 测试集，最后输出各折指标与整体汇总。

数据准备

- 每个数据目录下的子文件夹代表一个“域”，每个域包含 X.npy 与 y.npy。
- V2 版本(processed_data_v2)典型域名称：others, 冰箱, 吸尘器, 日光灯, 电暖, 电风扇, 空调。
- 非 V2 版本(processed_data)域名称参考项目 README.md 的“数据文件夹结构”。
- 脚本会自动读取域名称并在启动时打印；命令行中的 --domains 使用这些域的索引（从 0 开始）。

通用命令行参数

以下参数在所有 final_*.py 中均适用（默认值以各脚本内为准）：

- --seed INT 随机种子
- --domains IDX... 参与 LODO 的域索引列表（省略则使用全部域）
- --data-dir STR 数据目录（默认依脚本决定：processed_data 或 processed_data_v2）
- --test-size FLOAT In-Domain 测试集比例（默认 0.2）
- --batch-size INT 批次大小（默认 1024）
- --epochs INT 训练轮数
- --lr FLOAT 学习率（默认 1e-4）
- --weight-decay FLOAT 权重衰减（默认 1e-5）
- --lr-factor FLOAT 学习率衰减因子（默认 0.9）
- --lr-patience INT 学习率衰减耐心（基于评估次数）
- --min-lr FLOAT 最小学习率（默认 1e-6）
- --eval-every INT 每多少个 epoch 评估一次
- --save-dir STR 保存目录（每折模型与汇总文件会写入此处）

RNN 额外参数（仅 final_rnn_trainer.py 与 final_rnn_lreg_trainer.py）

- --rnn-type {rnn,gru,lstm} 选择 RNN 类型（默认 gru）
- --hidden-size INT 隐藏维度（默认 96）
- --num-layers INT 层数（默认 1）
- --bidirectional 是否双向
- --rnn-dropout FLOAT RNN 层间 dropout（>1 层时生效）
- --fc-dropout FLOAT 分类头 dropout
- --pooling {last,mean,max,meanmax,attn} 时间维聚合方式（默认 mean）
- --fc-hidden-size INT 分类头隐藏维度（默认 64）
- --clip-grad-norm FLOAT 梯度裁剪阈值（<=0 关闭）
- --downsample INT 时间下采样因子（>1 启用）
- --downsample-type {avg,max} 下采样类型

运行示例

- CNN（processed_data）
  python final_cnn_trainer.py --save-dir lodo_cnn_runs

- CNN v2（processed_data_v2）
  python final_cnn_trainer_v2.py --save-dir lodo_cnn_v2_runs

- LREG（processed_data）
  python final_lreg_trainer_2.py --save-dir lodo_lreg_runs

- LREG v2（processed_data_v2）
  python final_lreg_trainer_2_v2.py --save-dir lodo_lreg_v2_runs

- RNN/GRU/LSTM（processed_data）
  python final_rnn_trainer.py --rnn-type gru --save-dir lodo_rnn_runs

- RNN(L_Reg)（processed_data）
  python final_rnn_lreg_trainer.py --rnn-type lstm --save-dir lodo_rnn_lreg_runs

- 指定参与的域（示例：只在索引 0,1,2,3 上进行 LODO）
  python final_cnn_trainer.py --domains 0 1 2 3 --save-dir lodo_cnn_runs

输出产物

在 --save-dir 中，按折保存模型与最终汇总：

- 每折模型（holdout 域名会出现在文件名中）：
  - *_lodo_best_{域名}.pth
  - *_lodo_final_{域名}.pth
- 汇总 JSON：
  - CNN: cnn_lodo_summary.json
  - CNN v2: cnn_lodo_v2_summary.json
  - LREG: lreg_lodo_summary.json
  - LREG v2: lreg_lodo_v2_summary.json
  - RNN: rnn_lodo_summary.json
  - RNN(L_Reg): rnn_lreg_lodo_summary.json

汇总包含 In-Domain / Out-of-Domain 的均值±标准差与按样本数加权的准确率与 F1。

复现性与约定

- 每折都会用同一 --seed 重置随机性；训练域列表会排序后再拼接，保证数据顺序稳定。
- 输入缩放与标签索引对齐逻辑与对应基脚本保持一致。
- 如果 --domains 中包含不存在的索引会自动忽略并提示。

环境与依赖

- Python 3.7+
- 主要依赖：torch, numpy, scikit-learn（详见根目录 README.md）
- 自动检测 CUDA，可用则使用 GPU 训练。

故障排除

- 确保数据目录存在且每个域包含 X.npy 与 y.npy。
- 首次启动会打印域名称与配置，核对 --domains 是否匹配。
- 其他通用问题请参见根目录 README.md 的“故障排除”。