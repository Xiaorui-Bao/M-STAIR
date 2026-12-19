# M-STAIR

用于 EEG 分类的双分支模型。模型参数使用 `--model M_STAIR`。时间卷积已内置，`--temporal_conv_kernel_size` 可设为 3、5 或 7。空间分支学习通道到脑区的分配，时间分支以卷积聚合滑窗、执行组间交互，再以转置卷积恢复序列。两路池化后按固定权重融合。

## 快速开始

建议 Python 3.11 和 Bash。训练依赖见 requirements.txt。原始 ds007526 的 EEGLAB 预处理还需要 `python -m pip install mne`。仓库不含数据和预训练权重。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python ds04584-preprocess_ds.py --data ds004584 --root_path ./dataset/ds4584
python ds007526-preprocess.py --input_root ./OpenNeuro/ds007526 --output_root ./dataset/ds7526
```

按需运行对应数据集的预处理。ds004584 在原始数据根目录下生成特征与标签。已预处理的数据可直接运行下列命令。每个根目录需有 Feature/ 和 Label/label.npy。ds007526 还需 subject_mapping.tsv。

**TDBRAIN 数据预处理**与 [TeCh](https://github.com/Levi-Ackman/TeCh) 保持一致。TeCh 沿用 [Medformer](https://github.com/DL4mHealth/Medformer) 的 TDBRAIN 预处理流程。获得原始数据访问许可后，请按 Medformer 提供的 [TDBRAIN 预处理笔记本](https://github.com/DL4mHealth/Medformer/blob/main/data_preprocessing/TDBRAIN_preprocessing.ipynb) 处理数据。请准备符合 [加载器](data_provider/data_loader.py) 的 33 通道数据，前 26 路为 EEG，后 7 路为辅助信号。

```bash
DS004584_GPU=0 bash scripts/run_m_stair_ds004584.sh
DS007526_GPU=0 bash scripts/run_m_stair_ds007526.sh
TDBRAIN_GPU=0 bash scripts/run_m_stair_TDBRAIN.sh
```

默认目录依次为 ./dataset/ds4584、./dataset/ds7526、./dataset/TDBRAIN。可设置 DS004584_PATH、DS007526_PATH、TDBRAIN_PATH 覆盖路径。直接调用 run.py 时需手工传入数据集对应超参数。

训练日志写入 logs/，每个种子的权重、配置、指标保存在 checkpoints/M_STAIR/。
