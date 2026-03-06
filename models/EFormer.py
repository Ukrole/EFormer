import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PositionalEmbedding
from layers.TimeSter import TimeSter


class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.task_name = args.task_name
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.args = args

        d_model     = getattr(args, 'd_model', 64)
        n_heads     = getattr(args, 'n_heads', 4)
        e_layers    = getattr(args, 'e_layers', 2)
        d_ff        = getattr(args, 'd_ff', 256)
        dropout     = getattr(args, 'dropout', 0.1)
        activation  = getattr(args, 'activation', 'gelu')
        factor      = getattr(args, 'factor', 1)
        output_attn = getattr(args, 'output_attention', False)

        # --- Input embedding: D → d_model + positional encoding ---
        self.value_embedding = nn.Linear(args.c_out, d_model)
        self.pos_embedding   = PositionalEmbedding(d_model)
        self.embed_dropout   = nn.Dropout(dropout)

        # --- Transformer Encoder (operates on time steps) ---
        self.transformer_encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout,
                                      output_attention=output_attn),
                        d_model, n_heads),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                ) for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model)
        )

        # --- Output projection: [B, L, d_model] → [B, pred_len, D] ---
        self.out_proj  = nn.Linear(d_model, args.c_out)
        self.hist_proj = nn.Linear(args.seq_len, args.pred_len)

        # --- Time-feature branch (same as TimeiTransformer) ---
        self.time_proj = TimeSter(
            time_dim=len(args.time_feature_types),
            n_variate=args.c_out,
            n_out=args.c_out,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            rda=args.rda,
            rdb=args.rdb,
            ksize=args.ksize,
        )

        self.beta = args.beta

    def _encode(self, x, x_mark_enc, y_mark_dec):
        # x: [B, L, D]
        means = torch.mean(x, dim=1, keepdim=True)
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True) + 1e-5)
        x = (x - means) / stdev

        # Embedding: [B, L, D] → [B, L, d_model]
        enc_out = self.embed_dropout(
            self.value_embedding(x) + self.pos_embedding(x)
        )

        # Transformer: [B, L, d_model] → [B, L, d_model]
        enc_out, _ = self.transformer_encoder(enc_out, attn_mask=None)

        # Project to D then L → pred_len (channel-wise)
        enc_out  = self.out_proj(enc_out)                                    # [B, L, D]
        hist_out = self.hist_proj(enc_out.transpose(1, 2)).transpose(1, 2)   # [B, P, D]

        # Time-feature branch
        time_out = self.time_proj(x_mark_enc)   # [B, P, D]

        pred = self.beta * hist_out + (1 - self.beta) * time_out
        pred = pred * stdev + means
        return pred

    def forecast(self, x, x_mark_enc, y_mark_dec):
        return self._encode(x, x_mark_enc, y_mark_dec)

    def forward(self, x, x_mark_enc, x_dec, y_mark_dec, mask=None):
        dec_out = self.forecast(x, x_mark_enc, y_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, P, D]

