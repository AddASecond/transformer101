# Transformer101 🚀

一个**最小化、教育友好**的 Transformer 模型实现，专为学习和理解 Transformer 架构设计。

## ✨ 特性

- **🎯 最小闭环设计**：仅包含 Transformer 核心组件，去除冗余复杂度
- **📚 教育导向**：清晰的代码结构，易于理解和学习
- **🔧 完整功能**：支持完整的 Encoder-Decoder 架构
- **⚡ 即开即用**：单文件实现，无需复杂配置

## 🏗️ 架构概览

```
输入 → Embedding → PositionalEncoding → Encoder → Decoder → 输出
                                          ↓         ↓
                                    Self-Attention Cross-Attention
                                          ↓         ↓  
                                        FFN       FFN
```

### 核心组件

- **MultiHeadAttention**：多头注意力机制
- **PositionwiseFFN**：位置前馈神经网络  
- **PositionalEncoding**：正弦余弦位置编码
- **EncoderLayer**：编码器层（自注意力 + FFN）
- **DecoderLayer**：解码器层（自注意力 + 交叉注意力 + FFN）

## 🚀 快速开始

### 环境要求

```bash
Python >= 3.6
PyTorch >= 1.0
```

### 安装依赖

```bash
pip install torch
```

### 运行示例

```bash
python transformer.py
```

**预期输出：**
```
logits shape: torch.Size([2, 8, 120])
```

## 📖 使用方法

### 基本用法

```python
from transformer import Transformer

# 创建模型
model = Transformer(
    src_vocab_size=1000,    # 源语言词汇表大小
    trg_vocab_size=1000,    # 目标语言词汇表大小
    d_model=512,            # 模型维度
    n_heads=8,              # 注意力头数
    d_ff=2048,              # FFN维度
    max_len=100             # 最大序列长度
)

# 前向传播
src = torch.randint(1, 1000, (batch_size, src_len))
trg = torch.randint(1, 1000, (batch_size, trg_len))
logits = model(src, trg)
```

### 自定义组件

```python
# 单独使用多头注意力
from transformer import MultiHeadAttention

attention = MultiHeadAttention(d_model=512, n_heads=8)
output = attention(query, key, value, mask=None)
```

## 🔧 参数说明

### 模型参数

| 参数 | 描述 | 默认值 | 建议范围 |
|------|------|--------|----------|
| `d_model` | 模型维度（必须能被 n_heads 整除） | 32 | 64-1024 |
| `n_heads` | 多头注意力头数 | 4 | 4-16 |
| `d_ff` | 前馈网络维度（通常是 d_model 的2-4倍） | 64 | 128-4096 |
| `max_len` | 支持的最大序列长度 | 20 | 100-5000 |
| `src_vocab_size` | 源语言词汇表大小 | - | 1000-50000 |
| `trg_vocab_size` | 目标语言词汇表大小 | - | 1000-50000 |

### 张量形状追踪

```
输入序列: [batch_size, seq_len]
嵌入层: [batch_size, seq_len, d_model]
注意力: [batch_size, seq_len, d_model]
输出: [batch_size, seq_len, vocab_size]
```

## 🧠 核心概念

### 1. 多头注意力 (Multi-Head Attention)

```python
# 将输入投影到 Q、K、V 三个子空间
Q = W_q(x)  # Query
K = W_k(x)  # Key  
V = W_v(x)  # Value

# 计算注意力分数
scores = Q @ K.T / sqrt(d_k)
attention = softmax(scores) @ V
```

### 2. 因果掩码 (Causal Mask)

解码器使用下三角掩码防止看到"未来"信息：

```python
# 创建因果掩码
causal_mask = torch.tril(torch.ones(seq_len, seq_len))
# 应用掩码
scores = scores.masked_fill(mask == 0, -1e9)
```

### 3. 位置编码 (Positional Encoding)

```python
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

## 🔍 代码结构

```
transformer.py
├── MultiHeadAttention     # 多头注意力机制
├── PositionwiseFFN        # 位置前馈网络
├── PositionalEncoding     # 位置编码
├── EncoderLayer           # 编码器层
├── DecoderLayer           # 解码器层
├── Encoder                # 编码器
├── Decoder                # 解码器
└── Transformer            # 完整模型
```

## 🎓 学习路径

1. **理解注意力机制**：从 `MultiHeadAttention` 开始
2. **掌握编码器**：学习 `EncoderLayer` 的自注意力
3. **理解解码器**：重点关注 `DecoderLayer` 的因果掩码
4. **完整架构**：组合成完整的 `Transformer`

## ⚠️ 注意事项

- `d_model` 必须能被 `n_heads` 整除
- 输入序列长度不能超过 `max_len`
- 本实现专注教学，生产环境建议使用优化版本

## 🤝 贡献

欢迎提交 Issue 和 PR！特别欢迎：

- 🐛 Bug 修复
- 📝 文档改进  
- ✨ 新的教学示例
- 🎨 代码优化

## 📄 许可证

MIT License

## 📚 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - 原始论文
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) - 可视化解释
- [PyTorch 官方教程](https://pytorch.org/tutorials/beginner/transformer_tutorial.html)

---

**🌟 如果这个项目对你有帮助，请给个 Star！**