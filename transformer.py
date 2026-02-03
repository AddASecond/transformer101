import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 仅保留最小闭环结构

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        # 支持q/k/v具有不同序列长度
        batch_size, q_len, d_model = q.size()
        k_len = k.size(1)
        n_heads = self.n_heads
        d_k = self.d_k

        q = self.W_q(q).view(batch_size, q_len, n_heads, d_k).transpose(1, 2)  # [batch, n_heads, q_len, d_k]
        k = self.W_k(k).view(batch_size, k_len, n_heads, d_k).transpose(1, 2)  # [batch, n_heads, k_len, d_k]
        v = self.W_v(v).view(batch_size, k_len, n_heads, d_k).transpose(1, 2)  # [batch, n_heads, k_len, d_k]

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # [batch, n_heads, q_len, k_len]
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)  # [batch, n_heads, q_len, d_k]
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, q_len, n_heads * d_k)
        return self.W_o(attn_output)

class PositionwiseFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        seq_len = x.size(1)
        assert seq_len <= self.pe.size(1), f"Sequence length {seq_len} exceeds max_len"
        return x + self.pe[:, :seq_len]

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = PositionwiseFFN(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x2 = self.self_attn(x, x, x)
        x = self.norm1(x + x2)
        x2 = self.ffn(x)
        x = self.norm2(x + x2)
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.enc_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = PositionwiseFFN(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, enc_out):
        # 创建 causal mask 防止看到未来信息
        seq_len = x.size(1)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).unsqueeze(0).unsqueeze(0)
        
        x2 = self.self_attn(x, x, x, causal_mask)
        x = self.norm1(x + x2)
        x2 = self.enc_attn(x, enc_out, enc_out)
        x = self.norm2(x + x2)
        x2 = self.ffn(x)
        x = self.norm3(x + x2)
        return x

class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, max_len=500):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        self.layer = EncoderLayer(d_model, n_heads, d_ff)

    def forward(self, src):
        x = self.embed(src)
        x = self.pos(x)
        x = self.layer(x)
        return x

class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, max_len=500):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        self.layer = DecoderLayer(d_model, n_heads, d_ff)

    def forward(self, trg, enc_out):
        x = self.embed(trg)
        x = self.pos(x)
        x = self.layer(x, enc_out)
        return x

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, trg_vocab_size, d_model=32, n_heads=4, d_ff=64, max_len=20):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, d_model, n_heads, d_ff, max_len)
        self.decoder = Decoder(trg_vocab_size, d_model, n_heads, d_ff, max_len)
        self.out = nn.Linear(d_model, trg_vocab_size)

    def forward(self, src, trg):
        enc_out = self.encoder(src)
        dec_out = self.decoder(trg, enc_out)
        logits = self.out(dec_out)
        return logits

if __name__ == "__main__":
    # 最小闭环主流程
    src_vocab, trg_vocab = 100, 120
    d_model = 32
    n_heads = 4
    d_ff = 64
    max_len = 16

    batch = 2
    src_len = 10
    trg_len = 8

    model = Transformer(src_vocab, trg_vocab, d_model, n_heads, d_ff, max_len)
    src = torch.randint(1, src_vocab, (batch, src_len))
    trg = torch.randint(1, trg_vocab, (batch, trg_len))

    logits = model(src, trg)
    print('logits shape:', logits.shape)  # [batch, trg_len, trg_vocab_size]