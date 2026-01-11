# TTS-ID 印尼语语音合成测试

## 📋 说明

使用 Coqui TTS 框架和 VITS 模型进行印尼语文本到语音合成。

## 🔧 环境要求

- Python 3.10+
- PyTorch (推荐 GPU 版本)
- Conda 环境管理器

## 📦 安装步骤

### 方法一：自动安装（推荐）

双击运行 `setup_and_test.bat`，脚本会自动：
1. 激活 `tts-id` 环境
2. 安装依赖（TTS、huggingface_hub）
3. 运行测试生成语音

### 方法二：手动安装

```bash
# 1. 创建并激活环境
conda create -n tts-id python=3.10
conda activate tts-id

# 2. 安装 PyTorch (GPU 版本)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. 安装 TTS 和 HuggingFace Hub
pip install TTS huggingface_hub

# 4. 运行测试
python run_tts_id.py
```

## 📁 目录结构

```
tts-id/
├── run_tts_id.py           # 主测试脚本
├── setup_and_test.bat      # 自动安装和测试脚本
├── README.md               # 本文档
└── output.wav              # 生成的音频文件（运行后）

../model/vits-tts-id/       # 模型文件存放位置
├── checkpoint_1260000-inference.pth
├── config.json
└── speakers.pth
```

## 🎯 使用方法

### 修改测试文本

编辑 `run_tts_id.py` 的第14行：

```python
TEXT = "你要合成的印尼语文本"
```

### 运行脚本

```bash
conda activate tts-id
python run_tts_id.py
```

生成的音频将保存为 `output.wav`

## 🔍 模型信息

- **模型来源**: HuggingFace - `jerichosiahaya/vits-tts-id`
- **模型类型**: VITS (Variational Inference Text-to-Speech)
- **语言**: 印尼语 (Indonesian)
- **模型大小**: 约 300MB
- **存储位置**: `c:\workspace\ai_editing\model\vits-tts-id\`

## ⚙️ 配置说明

在 `run_tts_id.py` 中可以修改：

```python
# 模型ID（HuggingFace）
REPO_ID = "jerichosiahaya/vits-tts-id"

# 模型存储路径
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model", "vits-tts-id")

# 输出音频文件名
OUTPUT_WAV = "output.wav"

# 要合成的文本
TEXT = "Halo, ini adalah tes suara..."
```

## 🐛 常见问题

### Q: 提示 "无法激活 tts-id 环境"

**解决**:
```bash
conda create -n tts-id python=3.10
```

### Q: 下载模型很慢或失败

**解决**:
1. 检查网络连接
2. 配置 HuggingFace 镜像：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### Q: GPU 不可用

**解决**:
1. 检查 CUDA 安装：`nvidia-smi`
2. 重新安装 PyTorch GPU 版本：
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Q: 提示找不到模型文件

**解决**:
脚本会自动下载。如果下载失败，可以手动下载：
1. 访问 https://huggingface.co/jerichosiahaya/vits-tts-id
2. 下载所有文件到 `c:\workspace\ai_editing\model\vits-tts-id\`

## 📊 性能参考

| 硬件配置 | 生成时间（10秒音频） |
|---------|-------------------|
| CPU (i7) | ~15-20秒 |
| GPU (RTX 3060) | ~2-3秒 |
| GPU (RTX 4090) | ~1-2秒 |

## 🔗 相关链接

- [Coqui TTS 官方文档](https://github.com/coqui-ai/TTS)
- [模型仓库](https://huggingface.co/jerichosiahaya/vits-tts-id)
- [VITS 论文](https://arxiv.org/abs/2106.06103)
