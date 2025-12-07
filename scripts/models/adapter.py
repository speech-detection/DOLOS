import torch
import torch.nn as nn

class w2v2_adapter_nlp(nn.Module):
    def __init__(self, transformer_encoder):
        super(w2v2_adapter_nlp, self).__init__()
        self.w2v2_attention = transformer_encoder.attention
        self.w2v2_dropout = transformer_encoder.dropout
        self.w2v2_layer_norm = transformer_encoder.layer_norm
        self.adapter = nn.Sequential(nn.Dropout(p=0.1), nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 768), nn.LayerNorm((768,), eps=1e-05))
        self.feed_forward = nn.Sequential(transformer_encoder.feed_forward, transformer_encoder.final_layer_norm)
    def forward(self, x):
        attn_out = self.w2v2_attention(x)
        if isinstance(attn_out, tuple): attn_out = attn_out[0]
        attn_out = self.w2v2_dropout(attn_out)
        attn_out = self.w2v2_layer_norm(attn_out)
        mhsa = attn_out + x
        adapter_seq = self.adapter(mhsa) + mhsa
        return self.feed_forward(adapter_seq) + adapter_seq

class vit_adapter_nlp(nn.Module):
    def __init__(self, transformer_encoder):
        super(vit_adapter_nlp, self).__init__()
        self.ln1 = transformer_encoder.ln_1
        self.attention = transformer_encoder.self_attention
        self.drop = transformer_encoder.dropout
        self.adapter = nn.Sequential(nn.Dropout(p=0.1), nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 768), nn.LayerNorm((768,), eps=1e-05))
        self.feed_forward = nn.Sequential(transformer_encoder.ln_2, transformer_encoder.mlp)
    def forward(self, x):
        norm_x = self.ln1(x)
        attention, _ = self.attention(query=norm_x, key=norm_x, value=norm_x, need_weights=False)
        mhsa = self.drop(attention) + x
        adapter_seq = self.adapter(mhsa) + mhsa
        return self.feed_forward(adapter_seq) + adapter_seq

class Efficient_Conv_Pass(nn.Module):
    def __init__(self,):
        super(Efficient_Conv_Pass, self).__init__()
        self.adapter_down = nn.Linear(768, 32)
        self.adapter_gelu = nn.GELU()
        self.adapter_1d_cnn = nn.Conv1d(32, 32, 3, stride=1, padding='same')
        self.adapter_up = nn.Linear(32, 768)
        self.adapter_norm = nn.LayerNorm((768,), eps=1e-05)
    def forward(self, x):
        down = self.adapter_gelu(self.adapter_down(x)).permute(0, 2, 1)
        conv = self.adapter_gelu(self.adapter_1d_cnn(down)).permute(0, 2, 1)
        up = self.adapter_gelu(self.adapter_up(conv))
        return self.adapter_norm(up + x)

class w2v2_adapter_conv(nn.Module):
    def __init__(self, transformer_encoder):
        super(w2v2_adapter_conv, self).__init__()
        self.w2v2_attention = transformer_encoder.attention
        self.w2v2_dropout = transformer_encoder.dropout
        self.w2v2_layer_norm = transformer_encoder.layer_norm
        self.mhsa_conv_pass = Efficient_Conv_Pass()
        self.ffn_conv_pass = Efficient_Conv_Pass()
        self.adapter_norm1 = nn.LayerNorm((768,), eps=1e-05)
        self.adapter_norm2 = nn.LayerNorm((768,), eps=1e-05)
        self.feed_forward = nn.Sequential(transformer_encoder.feed_forward, transformer_encoder.final_layer_norm)
    def forward(self, x):
        attn_out = self.w2v2_attention(x)
        if isinstance(attn_out, tuple): attn_out = attn_out[0]
        attn_out = self.w2v2_dropout(attn_out)
        attn_out = self.w2v2_layer_norm(attn_out)
        mhsa = attn_out + x + self.mhsa_conv_pass(x)
        mhsa = self.adapter_norm1(mhsa)
        ffn = self.feed_forward(mhsa) + mhsa + self.ffn_conv_pass(mhsa)
        return self.adapter_norm2(ffn)

class vit_adapter_conv(nn.Module):
    def __init__(self, transformer_encoder):
        super(vit_adapter_conv, self).__init__()
        self.ln1 = transformer_encoder.ln_1
        self.attention = transformer_encoder.self_attention
        self.drop = transformer_encoder.dropout
        self.mhsa_conv_pass = Efficient_Conv_Pass()
        self.ffn_conv_pass = Efficient_Conv_Pass()
        self.adapter_norm1 = nn.LayerNorm((768,), eps=1e-05)
        self.adapter_norm2 = nn.LayerNorm((768,), eps=1e-05)
        self.feed_forward = nn.Sequential(transformer_encoder.ln_2, transformer_encoder.mlp)
    def forward(self, x):
        conv_pass = self.mhsa_conv_pass(x)
        norm_x = self.ln1(x)
        attention, _ = self.attention(query=norm_x, key=norm_x, value=norm_x, need_weights=False)
        attention = self.drop(attention)
        mhsa = attention + x + conv_pass
        mhsa = self.adapter_norm1(mhsa)
        ffn = self.feed_forward(mhsa) + mhsa + self.ffn_conv_pass(mhsa)
        return self.adapter_norm2(ffn)
