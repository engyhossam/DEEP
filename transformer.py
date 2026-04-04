import torch
import torch.nn.functional as F
import math

def get_positional_encoding(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len).unsqueeze(1).float()
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)

def manual_multi_head_attention(x, W_q, W_k, W_v, W_o, num_heads):
    batch_size, seq_len, d_model = x.size()
    d_k = d_model // num_heads

    Q = torch.matmul(x, W_q)
    K = torch.matmul(x, W_k)
    V = torch.matmul(x, W_v)

    Q = Q.view(batch_size, seq_len, num_heads, d_k).transpose(1, 2)
    K = K.view(batch_size, seq_len, num_heads, d_k).transpose(1, 2)
    V = V.view(batch_size, seq_len, num_heads, d_k).transpose(1, 2)

    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    weights = F.softmax(scores, dim=-1)

    context = torch.matmul(weights, V)

    context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

    output = torch.matmul(context, W_o)

    return output

d_model = 8
num_heads = 4
seq_len = 3

x = torch.tensor([[
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    [0.9, 0.1, 0.2, 0.1, 0.1, 0.2, 0.3, 0.1],
    [0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1]
]], dtype=torch.float32)

pe = get_positional_encoding(seq_len, d_model)
x = x + pe

W_q = torch.randn(d_model, d_model) * 0.1
W_k = torch.randn(d_model, d_model) * 0.1
W_v = torch.randn(d_model, d_model) * 0.1
W_o = torch.randn(d_model, d_model) * 0.1

output = manual_multi_head_attention(x, W_q, W_k, W_v, W_o, num_heads)

print(output.shape)
print(output[0, 2])

Q = torch.matmul(x, W_q).view(1, 3, 4, 2).transpose(1, 2)
K = torch.matmul(x, W_k).view(1, 3, 4, 2).transpose(1, 2)

scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(2)
weights = F.softmax(scores, dim=-1)

print(weights[0, 0, 0].sum().item())