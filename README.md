## NLP-Audio-Tutorial

### Introduction

这个教程主要面向于零基础入门NLP-Audio方向，以教学为主，通过理论学习和实践练习帮助学习者掌握NLP-Audio领域的核心概念和技术。主要包含以下几个章节：

### 环境配置

在开始学习之前，请确保安装必要的依赖包：

```bash
# 安装所有依赖
pip install -r requirements.txt

# 或者单独安装主要依赖
pip install torch torchvision numpy scikit-learn librosa soundfile matplotlib seaborn pandas transformers datasets
```

环境部分仅作为参考，相关版本以实际环境为准

**主要依赖包：**
- PyTorch: 深度学习框架
- NumPy & Scikit-learn: 科学计算和机器学习
- Librosa & Soundfile: 音频处理
- Matplotlib & Seaborn: 数据可视化
- Transformers & Datasets: 自然语言处理

* 第一章：基础知识——机器学习和深度学习
* 第二章：基础知识——Audio特征抽取，频谱波谱等
* 第三章：分类任务——基于Transformer的情感识别任务
* 第四章：分类任务——基于一些开源模型的情感识别任务（微调）
* 第五章：基础知识——ASR与TTS
* 第六章：基础知识——CTC
* 第七章：生成任务——基于CTC的ASR
* 第八章：生成任务——基于Whisper的ASR（微调）

注：chapters目录下的代码部分为教学参考代码，主要用于学习理解，不建议直接用于生产环境。学习者应参考这些代码实现自己的版本，以加深对概念和技术的理解。

主要参考书目、文献如下：

* [Stanford. Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/ed3book_aug25.pdf)
* [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)
* [Sequence Modeling With CTC](https://distill.pub/2017/ctc/?utm_campaign=Revue%20newsletter&utm_medium=Newsletter&utm_source=DataScience%20Digest)
* [零基础入门深度学习](https://www.zybuluo.com/hanbingtao/note/433855)
* [Transformer](https://arxiv.org/pdf/1706.03762)
* [Whisper](https://arxiv.org/pdf/2212.04356)

---

## 第一章：基础知识——机器学习和深度学习

### 1.1 机器学习基础

#### 1.1.1 什么是机器学习？


**核心概念：**
- **监督学习**：使用标记的训练数据来学习输入和输出之间的映射关系
- **无监督学习**：从未标记的数据中发现隐藏的模式和结构
- **强化学习**：通过与环境的交互来学习最优策略

注：在继续进行下面的内容之前，首先阅读[Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)的前三章内容和[Stanford. Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/ed3book_aug25.pdf)的前8章内容，部分内容也可以参考[零基础入门深度学习](https://www.zybuluo.com/hanbingtao/note/433855)

#### 1.1.2 机器学习的基本流程

**参考伪代码**: `chapters/chapter1/case1_1_2.py`

**功能描述**: 机器学习基本流程的学习项目，以随机点集为例。通过这个项目，学习者可以理解数据准备、数据分割、模型训练、模型评估四个核心步骤，掌握机器学习项目的完整工作流程。

**要求完成内容**:
- 数据准备：生成随机特征和标签数据
- 数据分割：将数据集分为训练集和测试集
- 模型训练：使用逻辑回归模型进行训练
- 模型评估：计算并输出模型准确率

#### 1.1.3 常用机器学习算法

**分类算法：**
- 逻辑回归 (Logistic Regression)
- 支持向量机 (SVM)
- 决策树 (Decision Tree)
- 随机森林 (Random Forest)
- K近邻 (K-NN)

**回归算法：**
- 线性回归 (Linear Regression)
- 多项式回归 (Polynomial Regression)
- 岭回归 (Ridge Regression)

### 1.2 深度学习基础


**深度学习的特点：**
- 多层神经网络结构
- 自动特征学习
- 端到端学习
- 强大的表示能力

#### 1.2.1 神经网络基础

**神经元模型：**
```
输入: x1, x2, ..., xn
权重: w1, w2, ..., wn
偏置: b
激活函数: f()

输出: y = f(Σ(wi * xi) + b)
```

**常用激活函数：**
- Sigmoid: f(x) = 1 / (1 + e^(-x))
- ReLU: f(x) = max(0, x)
- Tanh: f(x) = (e^x - e^(-x)) / (e^x + e^(-x))
- Softmax: f(xi) = e^(xi) / Σ(e^(xj))

#### 1.2.2 深度学习实践：从简单神经网络到手写数字识别

**参考伪代码**: `chapters/chapter1/case1_2_2.py`

**功能描述**: 深度学习实践项目，整合了前馈神经网络、反向传播算法和CNN手写数字识别。通过这个项目，学习者可以掌握深度学习的基本概念和实现方法。

**要求完成内容**:
- **简单神经网络**: SimpleNN类定义，包含输入层、隐藏层和输出层的网络结构
- **反向传播算法**: 完整的训练循环实现，包括前向传播、损失计算、反向传播和参数更新
- **CNN手写数字识别**: 使用卷积神经网络对MNIST数据集进行手写数字识别
- **数据预处理**: 使用torchvision进行数据加载和预处理
- **模型训练**: 实现完整的模型训练流程，包括训练和评估
- **依赖检查**: 自动检查并提示安装必要的依赖包

## 第二章：基础知识——Audio特征抽取，频谱波谱等

### 2.1 音频基础概念
注：在继续进行下面的内容之前，首先阅读[Stanford. Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/ed3book_aug25.pdf)第十四章内容

#### 2.1.1 音频参数

音频信号是连续的模拟信号，在数字处理中需要了解以下基本参数：

**采样率 (Sample Rate)**：每秒采样的次数，单位为Hz
- 常见采样率：8kHz（电话）、16kHz（语音）、44.1kHz（CD）、48kHz（专业音频）
- 奈奎斯特定理：采样率必须至少是信号最高频率的2倍

**位深度 (Bit Depth)**：每个采样点的位数
- 8位：256个量化级别
- 16位：65,536个量化级别（CD质量）
- 24位：16,777,216个量化级别（专业音频）

**声道数 (Channels)**：
- 单声道 (Mono)：1个声道
- 立体声 (Stereo)：2个声道
- 多声道：5.1、7.1等

**时长 (Duration)**：音频的总时长，单位为秒

#### 2.1.2 音频信号处理：基本表示和文件操作

**参考伪代码**: `chapters/chapter2/case2_1_2.py`

**功能描述**: 音频信号基本表示和文件读写操作的学习项目。通过这个项目，学习者可以掌握音频信号分析的基本方法和文件操作技巧。

**要求完成内容**:
- **音频信号分析**: 分析音频的基本属性，包括长度、采样率、时长、数据类型、数值范围和RMS
- **文件读写操作**: 提供音频文件的加载和保存功能，支持多种格式
- **音频生成**: 生成示例音频用于演示和测试
- **完整流程**: 从音频生成到分析再到保存的完整处理流程

### 2.2 音频可视化与特征提取

#### 2.2.1 音频可视化与特征提取：波形图、频谱图、Mel频谱图、时域特征和能量特征

**参考伪代码**: `chapters/chapter2/case2_2_1.py`

**功能描述**: 音频可视化、时域特征和能量特征提取的学习项目。通过这个项目，学习者可以掌握音频可视化的方法和时域、能量特征提取技术。

**要求完成内容**:
- **音频可视化**: 包括波形图、频谱图和Mel频谱图三种主要的音频表示方法
- **时域特征提取**: 提取音频信号的时域统计特征，包括均值、标准差、RMS、过零率、偏度和峰度
- **能量特征提取**: 通过分帧处理提取音频的能量相关特征，用于分析音频的动态特性
- **完整流程**: 从音频生成到可视化再到特征提取的完整处理流程

### 2.3 频域特征提取

#### 2.3.1 频谱特征和MFCC特征提取

**参考伪代码**: `chapters/chapter2/case2_3_1.py`

**功能描述**: 频谱特征和MFCC特征的提取，整合了频域特征提取功能。该实现提供了完整的频域特征提取功能，包括频谱特征和MFCC特征。

**要求完成内容**:
- **频谱特征提取**: 提取频谱质心、频谱带宽、频谱滚降点、频谱对比度和频谱平坦度等特征
- **MFCC特征提取**: 提取MFCC系数、一阶差分和二阶差分，以及相应的统计特征
- **完整流程**: 从音频生成到频域特征提取的完整处理流程

### 2.4 音频预处理

#### 2.4.1 音频预处理：重采样和归一化

**参考伪代码**: `chapters/chapter2/case2_4_1.py`

**功能描述**: 音频预处理，整合了重采样和归一化功能。该实现提供了完整的音频预处理功能，包括采样率转换和幅度标准化。

**要求完成内容**:
- **音频重采样**: 使用librosa库进行音频重采样，支持任意采样率之间的转换
- **音频归一化**: 支持峰值归一化、RMS归一化和Z-score归一化三种方法
- **完整流程**: 从音频生成到重采样再到归一化的完整预处理流程

### 2.5 实践项目：音频特征提取系统

**参考伪代码**: `chapters/chapter2/case2_5.py`

**功能描述**: 音频特征提取系统，整合了所有音频处理功能。这是一个完整的音频特征提取系统，集成了时域、频域和MFCC等多种特征提取功能。

**要求完成内容**:
- **AudioFeatureExtractor类**: 提供完整的音频特征提取功能
- **多类型特征提取**: 集成时域、频域、MFCC特征提取功能
- **批量处理**: 支持多个音频文件的批量特征提取
- **特征保存**: 将提取的特征保存为JSON格式文件
- **完整流程**: 从音频生成到特征提取再到保存的完整处理流程


## 第三章：分类任务——基于Transformer的情感识别任务

### 3.1 情感识别任务介绍

#### 3.1.1 任务定义

情感识别（Emotion Recognition）是从语音信号中识别说话人情感状态的任务。本教程使用SLUE-VoxCeleb数据集，包含以下三个情感类别：

- **积极情感**：Positive（积极、快乐、兴奋等）
- **消极情感**：Negative（消极、悲伤、愤怒等）
- **中性情感**：Neutral（中性、平静等）


#### 3.1.2 评估指标

**参考伪代码**: `chapters/chapter3/case3_1_2.py`

**功能描述**: 情感识别评估指标的学习项目，包含ACC、Macro和Micro PRF值。通过这个项目，学习者可以掌握情感识别模型的评估方法和指标计算。

**要求完成内容**:
- evaluate_emotion_recognition函数：计算ACC、Macro PRF、Micro PRF指标
- 样本数据生成：自动生成测试数据用于演示评估功能
- 完整评估流程：从预测结果到评估指标计算的完整流程

### 3.2 SLUE-VoxCeleb数据集

#### 3.2.1 数据集介绍

SLUE-VoxCeleb（Spoken Language Understanding Evaluation - VoxCeleb）是一个用于语音情感识别的大规模数据集。该数据集基于VoxCeleb数据集构建，包含了丰富的语音情感标注。

**数据集特点：**
- **数据规模**：包含大量说话人的语音片段
- **情感标注**：每个语音片段都有详细的情感标签
- **文本信息**：包含对应的文本转录
- **时间信息**：提供语音片段的开始和结束时间
- **说话人信息**：包含说话人ID信息

#### 3.2.2 数据格式和PyTorch数据集实现

**参考伪代码**: `chapters/chapter3/case3_2_2.py`

**功能描述**: SLUE-VoxCeleb数据集的加载、预处理和PyTorch数据集实现。该实现提供了完整的数据集处理功能，包括数据加载、清洗、预处理和PyTorch数据集类的实现。

**要求完成内容**:
- **SLUEVoxCelebDataset类**: 继承自torch.utils.data.Dataset的完整数据集类
- **数据加载和预处理**: 自动加载TSV文件并进行数据清洗
- **音频处理**: 支持音频加载、重采样、填充和截断
- **数据集统计**: 提供情感分布、时长统计等分析功能
- **数据加载器**: 自动创建训练、验证和测试数据加载器
- **完整演示**: 从数据加载到批次处理的完整流程演示

### 3.3 Transformer架构基础
注：在进入这部分之前需要完成[Stanford. Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/ed3book_aug25.pdf)相关章节的阅读

#### 3.3.1 Transformer模型实现

**参考伪代码**: `chapters/chapter3/case3_3_1.py`

**功能描述**: 基于Transformer的音频情感识别模型实现。该实现提供了完整的Transformer架构，包括多头注意力机制、位置编码和模型架构。

**要求完成内容**:
- **MultiHeadAttention类**: 实现多头注意力机制，包括缩放点积注意力计算
- **PositionalEncoding类**: 实现正弦位置编码，支持可变长度序列
- **AudioTransformer类**: 完整的Transformer模型架构，包括输入投影、编码器和分类头
- **模型测试**: 模型组件测试和验证，包括前向传播和形状验证

### 3.4 实践项目：完整的情感识别系统

**参考伪代码**: `chapters/chapter3/case3_4.py`

**功能描述**: 完整的情感识别系统，整合了评估指标、数据处理和模型。该实现提供了一个完整的情感识别系统，包含完整的训练、保存和评估功能。

**要求完成内容**:
- **EmotionRecognitionSystem类**: 完整的情感识别系统实现
- **评估指标整合**: 整合了3-1-2的ACC、Macro和Micro PRF评估功能
- **数据处理整合**: 整合了3-2-2的SLUE-VoxCeleb数据集处理功能
- **模型整合**: 整合了3-3-1的Transformer模型功能
- **完整训练流程**: 包含模型训练、验证、保存和评估的完整流程
- **模型保存和加载**: 支持模型保存和加载功能
- **端到端演示**: 从数据准备到模型训练再到推理的完整流程

---

## 第四章：分类任务——基于一些开源模型的情感识别任务（微调）

### 4.1 微调基础


#### 4.1.1 Wav2Vec2数据处理系统

**参考伪代码**: `chapters/chapter4/case4_1_1.py`

**功能描述**: 基于Wav2Vec2的情感识别数据处理学习项目。通过这个项目，学习者可以掌握Wav2Vec2数据处理的方法和技巧。

**要求完成内容**:
- **Wav2Vec2FeatureExtractor类**: Wav2Vec2特征提取器，支持单文件和批量特征提取
- **Wav2Vec2Dataset类**: 继承自torch.utils.data.Dataset的数据集类，支持音频加载和预处理
- **数据加载器创建**: 自动创建训练、验证和测试数据加载器
- **完整演示**: 从数据准备到数据加载测试的完整流程演示

#### 4.2.1 Wav2Vec2情感分类模型

**参考伪代码**: `chapters/chapter4/case4_2_1.py`

**功能描述**: 基于Wav2Vec2的情感分类模型学习项目。通过这个项目，学习者可以理解Wav2Vec2模型架构和前向传播的实现方法。

**要求完成内容**:
- **Wav2Vec2ForEmotionClassification类**: 基于Wav2Vec2的情感分类模型
- **模型信息获取**: 获取模型参数统计和配置信息
- **前向传播测试**: 支持有/无注意力掩码的前向传播测试
- **完整演示**: 从模型初始化到前向传播的完整测试流程

### 4.2 Wav2Vec2预训练模型

#### 4.2.1 Wav2Vec2模型介绍

Wav2Vec2是Facebook开发的语音表示学习模型，它通过自监督学习从大量未标注的语音数据中学习强大的语音表示。Wav2Vec2在语音识别、情感识别等任务上表现出色。

**Wav2Vec2的主要特点：**
- **自监督学习**：使用对比学习从原始音频中学习表示
- **多尺度特征**：结合不同时间尺度的特征
- **掩码预测**：通过预测被掩码的音频片段来学习表示
- **强大的泛化能力**：在多种下游任务上表现优异



### 4.3 完整训练系统

**参考伪代码**: `chapters/chapter4/case4_3.py`

**功能描述**: 基于Wav2Vec2的情感识别完整训练系统。该实现提供了端到端的训练、评估和预测流程。

**要求完成内容**:
- **优化器创建**: create_simple_optimizer函数，创建适合Wav2Vec2微调的AdamW优化器
- **训练流程**: train_wav2vec2_emotion_model函数，完整的训练和验证流程，包括学习率调度和模型保存
- **模型评估**: evaluate_emotion_recognition函数，计算各种评估指标
- **模型集成**: EnsembleEmotionModel类，支持多模型集成预测
- **完整系统**: CompleteFinetuningSystem类，提供端到端的微调流程
- **完整演示**: 从数据准备到模型训练、评估和预测的完整流程演示

**要求完成内容**:
- CompleteFinetuningSystem类：提供完整的微调功能，包括数据准备、模型微调、评估和预测

---

## 第五章：基础知识——ASR与TTS

注：完成阅读相关内容

---

## 第六章：基础知识——CTC

注：完成阅读相关内容
                    
---

## 第七章：生成任务——基于CTC的ASR

### 7.1 CTC ASR系统架构

#### 7.1.1 系统概述

基于CTC的ASR系统是一个端到端的语音识别系统，它将音频直接映射到文本序列。本教程使用SLUE-VoxCeleb数据集进行ASR任务，主要使用其中的normalized_text字段作为转录文本。

系统的主要组件包括：

- **音频预处理**：音频加载、重采样、归一化
- **特征提取**：MFCC、Mel频谱图等特征
- **神经网络模型**：LSTM、Transformer等编码器
- **CTC解码器**：处理序列对齐和重复合并
- **后处理**：文本清理、语言模型集成

#### 7.1.2 SLUE-VoxCeleb ASR数据处理系统

**参考伪代码**: `chapters/chapter7/case7_1_2.py`

**功能描述**: SLUE-VoxCeleb数据集用于ASR任务的数据处理学习项目。通过这个项目，学习者可以掌握ASR数据预处理和特征提取的方法。

**要求完成内容**:
- **SLUEVoxCelebASRDataProcessor类**: 完整的ASR数据处理系统，包含数据加载、预处理和数据集创建
- **SLUEVoxCelebASRDataset类**: 继承自torch.utils.data.Dataset的数据集类，支持音频特征提取和文本处理
- **AudioFeatureExtractor类**: 音频特征提取器，支持Mel频谱图和MFCC特征提取，包含重采样、截断、填充和归一化
- **完整演示**: 从数据准备到特征提取的完整流程演示

### 7.2 模型实现

#### 7.2.1 CTC模型实现

**参考伪代码**: `chapters/chapter7/case7_2_1.py`

**功能描述**: CTC-based ASR模型学习项目。通过这个项目，学习者可以理解CTC模型架构、解码器和配置管理的实现方法。

**要求完成内容**:
- **CTCNetwork类**: 改进的CTC网络模型，包含输入投影、LSTM层、层归一化和CTC损失计算
- **CTCBeamSearch类**: CTC束搜索解码器，支持贪婪解码和束搜索解码
- **ASRConfig类**: ASR系统配置类，包含模型、训练和解码参数
- **完整演示**: 从模型初始化到解码测试的完整流程演示



### 7.3 WER评测

#### 7.3.1 WER评测系统

**参考伪代码**: `chapters/chapter7/case7_3_1.py`

**功能描述**: WER评测系统。该实现提供了完整的WER计算功能，支持手动DP实现和外部包两种方法。

**要求完成内容**:
- **WEREvaluator类**: WER评测器，支持手动DP和外部包（jiwer）两种实现
- **ASREvaluator类**: ASR评测器，集成WER计算功能
- **完整演示**: WER计算、统计分析和两种方法的比较演示

### 7.4 完整训练系统

**参考伪代码**: `chapters/chapter7/case7_4.py`

**功能描述**: 完整ASR训练系统。该实现整合了所有ASR组件，提供了完整的训练、评估和推理流程。

**要求完成内容**:
- **OptimizedCTCNetwork类**: 优化的Transformer-based CTC网络，支持位置编码和注意力机制
- **EarlyStopping类**: 早停机制，防止过拟合
- **ASRInference类**: ASR推理系统，支持单文件和批量推理
- **optimized_training函数**: 优化训练函数，支持混合精度训练、学习率调度和梯度裁剪
- **完整流程**: 训练、评估和推理的完整实现
- **模块化设计**: 通过import 7_1_2, 7_2_1, 7_3_1实现数据和模型组件的模块化复用



---

## 第八章：生成任务——基于Whisper的ASR（微调）

### 8.1 Whisper模型概述

#### 8.1.1 Whisper特点

Whisper是OpenAI开发的多语言语音识别模型，具有以下特点：

- **多语言支持**：支持99种语言的语音识别
- **多任务能力**：支持语音识别、翻译、语言识别
- **大规模训练**：在68万小时的音频数据上训练
- **零样本能力**：无需微调即可处理新语言
- **鲁棒性强**：对噪声、口音、背景音乐等有很好的鲁棒性

注：whisper部分的微调可参考：https://huggingface.co/blog/fine-tune-whisper

本教程使用SLUE-VoxCeleb数据集对Whisper模型进行微调，主要使用其中的normalized_text字段作为转录文本。

#### 8.1 数据处理系统

**参考伪代码**: `chapters/chapter8/case8_1.py`

**功能描述**: Whisper数据处理学习项目。通过这个项目，学习者可以掌握Whisper数据处理的方法，特别是针对SLUE-VoxCeleb数据集的处理技巧。

**要求完成内容**:
- **SLUEVoxCelebWhisperDataset类**: SLUE-VoxCeleb数据集，继承自torch.utils.data.Dataset
- **WhisperDataPreprocessor类**: 数据预处理器，提供音频特征提取和文本处理
- **完整流程**: 数据加载、预处理和特征提取的完整演示

### 8.2 模型实现

#### 8.2 模型实现

**参考伪代码**: `chapters/chapter8/case8_2.py`

**功能描述**: Whisper模型学习项目。通过这个项目，学习者可以理解Whisper模型配置、基础模型和LoRA模型的实现方法。

**要求完成内容**:
- **WhisperFinetuningConfig类**: 微调配置，提供完整的训练参数配置
- **WhisperModel类**: 基础Whisper模型，提供模型包装和基本功能
- **WhisperLoRAModel类**: LoRA微调模型，支持参数高效微调
- **完整演示**: 模型创建、配置和推理的完整流程

### 8.3 完整训练系统

#### 8.3 完整训练系统

**参考伪代码**: `chapters/chapter8/case8_3.py`

**功能描述**: 完整Whisper训练系统学习项目。通过这个项目，学习者可以掌握Whisper模型的完整训练、评估和推理流程，并理解如何集成WER评测功能。支持自动处理SLUE-VoxCeleb数据集。

**要求完成内容**:
- **SLUEVoxCelebDataManager类**: 数据集管理器，自动解压tar.gz文件和加载TSV数据
- **WhisperTrainer类**: 自定义训练器，集成第七章WER评测功能
- **WhisperFinetuner类**: 完整微调系统，提供端到端的微调流程
- **WhisperLoRAFinetuner类**: LoRA微调系统，支持参数高效微调
- **WhisperEvaluator类**: 模型评估器，使用第七章WER评测功能
- **CompleteWhisperTrainingSystem类**: 完整训练系统，支持全量和LoRA微调
- **完整流程**: 训练、评估和推理的完整实现
- **模块化设计**: 通过import 8_1, 8_2, 7_3_1实现数据和模型组件的模块化复用
- **自动数据处理**: 自动处理根目录data下的SLUE-VoxCeleb数据集（tar.gz和TSV文件）

