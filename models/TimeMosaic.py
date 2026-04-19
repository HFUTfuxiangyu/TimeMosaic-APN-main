from layers.Transformer_EncDec import Encoder
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
from layers.revin import RevIN
from layers.TAPA_Embed import TAPAModule, TAPAModule_V2  # TAPA: soft-boundary dynamic patching
from layers.Transformer_Enc import Encoder_PVA, EncoderLayer_PVA, SelfAttention, Encoder_TRA, EncoderLayer_TRA, TrendRestorationAttention
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange

class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu", num_latent_token=0):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu
        self.num_latent_token = num_latent_token

    def forward(self, x, attn_mask=None, tau=None, delta=None):

        q = self.mask_last_tokens(x)
        new_x, attn = self.attention(
            q, x, x,
            attn_mask=attn_mask,
            tau=tau, delta=delta
        )
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn
    
    def mask_last_tokens(self, x):
        x_masked = x.clone()
        if self.num_latent_token > 0:
            x_masked[:, :self.num_latent_token, :] = 0
        return x_masked
    
class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):  # x: [B*C, num_patch, d_model]
        return self.pe[:, :x.size(1)]

class AdaptivePatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len_list, mode='fixed', dropout=0.0, seq_len=96, in_channels=1, training=True):
        super().__init__()
        self.patch_len_list = patch_len_list
        self.mode = mode
        self.max_patch_len = max(patch_len_list)
        self.min_patch_len = min(patch_len_list)
        self.region_num = seq_len // self.max_patch_len
        self.d_model = d_model
        self.in_channels = in_channels
        self.training = training
        
        self.register_buffer('target_ratio', torch.ones(len(patch_len_list)) / len(patch_len_list))

        self.region_cls = nn.Sequential(
            nn.Linear(self.max_patch_len, 64),
            nn.ReLU(),
            nn.Linear(64, len(patch_len_list))
        )

        self.embeddings = nn.ModuleList([
            nn.Linear(patch_len, d_model, bias=False) for patch_len in patch_len_list
        ])

        self.position_embedding = PositionalEmbedding(d_model)
        # self.position_embedding = nn.Parameter(torch.ones(1, 1000, d_model))  # [1, max_patches, d_model]
        # nn.init.trunc_normal_(self.position_embedding, std=0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  # x: [B, C, L]
        B, C, L = x.shape
        assert L == self.region_num * self.max_patch_len, \
            f"Expected seq_len={self.region_num * self.max_patch_len}, but got {L}"

        x = x.reshape(B * C, self.region_num, self.max_patch_len)  # [B*C, R, max_patch_len]

        all_patches = []
        cls_pred_list = []
        cls_soft_list = []

        for region_idx in range(self.region_num):
            region = x[:, region_idx, :]  # [B*C, max_patch_len]

            cls_logits = self.region_cls(region)  # [B*C, num_classes]

            if self.training:
                cls_soft = F.gumbel_softmax(cls_logits, tau=0.5, hard=True, dim=-1)  # [B*C, num_classes]
            else:
                cls_pred = torch.argmax(cls_logits, dim=-1)
                cls_soft = F.one_hot(cls_pred, num_classes=len(self.patch_len_list)).float()

            cls_soft_list.append(cls_soft)

            cls_pred = cls_soft.argmax(dim=-1)
            cls_pred_list.append(cls_pred)

            patch_emb_list = []
            for idx, patch_len in enumerate(self.patch_len_list):
                patches = region.unfold(-1, patch_len, patch_len)  # [B*C, num_patch, patch_len]
                if self.mode == 'fixed':
                    target_patch_num = self.max_patch_len // self.min_patch_len
                    repeat = target_patch_num - patches.size(1)
                    if repeat > 0:
                        patches = patches.repeat_interleave(repeat + 1, dim=1)[:, :target_patch_num, :]
                patches_emb = self.embeddings[idx](patches)  # [B*C, num_patch, d_model]
                patch_emb_list.append(patches_emb)

            # [num_classes, B*C, num_patch, d_model]
            patch_emb_stack = torch.stack(patch_emb_list, dim=0)

            # cls_soft: [B*C, num_classes] → [num_classes, B*C, 1, 1]
            cls_soft_trans = cls_soft.transpose(0, 1).unsqueeze(-1).unsqueeze(-1)

            region_patches_sorted = (patch_emb_stack * cls_soft_trans).sum(dim=0)  # [B*C, num_patch, d_model]

            all_patches.append(region_patches_sorted)

        x_patch = torch.cat(all_patches, dim=1)  # [B*C, total_num_patch, d_model]
        x_patch += self.position_embedding(x_patch)
        # x_patch = x_patch + self.position_embedding[:, :x_patch.size(1), :]
        x_patch = self.dropout(x_patch)

        all_cls_pred = torch.cat(cls_pred_list, dim=0)  # [B*C*R]
        self.latest_cls_soft = torch.cat(cls_soft_list, dim=0)

        return x_patch, C, all_cls_pred



class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False): 
        super().__init__()
        self.dims, self.contiguous = dims, contiguous
    def forward(self, x):
        if self.contiguous: return x.transpose(*self.dims).contiguous()
        else: return x.transpose(*self.dims)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x

class Model(nn.Module):
    def __init__(self, configs, patch_len=16, stride=8):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.training = configs.is_training

        self.patch_len_list = eval(configs.patch_len_list)

        seg_len_map = {96: configs.pre96, 192: configs.pre192, 336: configs.pre336, 720: configs.pre720}

        self.seg_len = seg_len_map.get(configs.pred_len, configs.pre12)

        self.num_segs = self.pred_len // self.seg_len
        self.channel = configs.channel

        # ========== TAPA Module (Soft-boundary Dynamic Patching) ==========
        # Replaces original AdaptivePatchEmbedding with Gumbel-Softmax hard selection
        # TAPA uses attention-based soft aggregation for smoother patch boundaries
        # Note: Using TAPAModule_V2 for better compatibility with existing pipeline
        # which expects fixed patch_len and stride (default: patch_len=16, stride=8)
        self.patch_embedding = TAPAModule_V2(
            d_model=configs.d_model,
            patch_len=patch_len,  # Use the same patch_len as original (16)
            stride=stride,        # Use the same stride as original (8)
            dropout=configs.dropout,
            seq_len=configs.seq_len,
            in_channels=configs.enc_in
        )
        # ========== Original AdaptivePatchEmbedding (Commented Out) ==========
        # self.patch_embedding = AdaptivePatchEmbedding(
        #     d_model=configs.d_model,
        #     patch_len_list=self.patch_len_list,
        #     mode='fixed',
        #     dropout=configs.dropout,
        #     seq_len=configs.seq_len,
        #     in_channels=configs.enc_in,
        #     training=configs.is_training
        # )
        # ========== Alternative: Multi-scale TAPAModule ==========
        # self.patch_embedding = TAPAModule(
        #     d_model=configs.d_model,
        #     patch_len_list=self.patch_len_list,
        #     dropout=configs.dropout,
        #     seq_len=configs.seq_len,
        #     in_channels=configs.enc_in,
        #     num_heads=getattr(configs, 'n_heads', 4),
        #     temperature=getattr(configs, 'tapa_temperature', 1.0)
        # )
        
        self.num_latent_token = configs.num_latent_token
        self.prompt_embeddings = nn.Embedding(self.num_latent_token * self.num_segs, self.d_model)
        nn.init.xavier_uniform_(self.prompt_embeddings.weight)

        self.encoder = Encoder_TRA([
            EncoderLayer_TRA(
                TrendRestorationAttention(d_model=configs.d_model, n_heads=configs.n_heads, dropout=configs.dropout),
                configs.d_model,
                configs.d_ff,
                dropout=configs.dropout
            ) for l in range(configs.e_layers)
        ], norm_layer=nn.LayerNorm(configs.d_model))

        # Encoder_PVA for multi-variable interaction on last patch
        self.v_layers = getattr(configs, "v_layers", 2)
        self.Encoder_PVA = Encoder_PVA(
            [
                EncoderLayer_PVA(
                    SelfAttention(d_model=configs.d_model, n_heads=configs.n_heads, dropout=configs.dropout),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout
                ) for l in range(self.v_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )

        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        
        # Prediction Head
        self.head_nf = configs.d_model * \
                       int((configs.seq_len - patch_len) / stride + 2)
        self.patch_num = int((configs.seq_len - patch_len) / stride + 2)
        
        self.heads = nn.ModuleList([
            FlattenHead(configs.enc_in, self.head_nf, self.seg_len, head_dropout=configs.dropout)
            for _ in range(self.num_segs)
        ])
        
        self.revin = False
        self.revin_layer = RevIN(configs.enc_in,affine=True,subtract_last=False)
        
        # mask
        self.mask_ratio = getattr(configs, "mask_ratio", 0)
        self.mask_ratio_patch = getattr(configs, "mask_ratio_patch", 0)
        self.mask_reconstruct_head = None

        if self.mask_ratio > 0:
            # 优先使用 token masking
            self.mask_ratio_patch = 0  # 明确互斥逻辑
            self.mask_reconstruct_head = FlattenHead(
                configs.enc_in, self.head_nf, configs.seq_len, head_dropout=configs.dropout
            )
        elif self.mask_ratio_patch > 0:
            # patch masking，只需要设定比例
            self.mask_ratio = 0



    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        # Normalization from Non-stationary Transformer
        if self.revin:
            x_enc = self.revin_layer(x_enc, 'norm')
        else:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev
        
        seg_outputs = []
        B, C = x_enc.shape[0], x_enc.shape[2]
        
        if self.mask_ratio > 0 and self.training:
            x_enc[mask] = 0.0
                
        # channel independent
        if self.channel == "CI":
            # simple CI
            extra_token = self.enc_embedding(x_enc, None)
            extra_token = extra_token.view(-1, 1, self.d_model)
        elif self.channel == "CD":
            # simple channel-wise 
            x_pool = x_enc.mean(dim=2)  # [B, T]
            extra_token = self.enc_embedding(x_pool.unsqueeze(-1), None)  # [B, T, d]
            extra_token = extra_token.mean(dim=1, keepdim=True)  # [B, 1, d]
            extra_token = extra_token.repeat_interleave(C, dim=0)  # [B*C, 1, d]
        elif self.channel == "CDP":
            # simple channel-wise 
            x_pool = x_enc.mean(dim=2)  # [B, T]
            channel_token = self.enc_embedding(x_pool.unsqueeze(-1), None)  # [B, T, d]
            channel_token = channel_token.mean(dim=1, keepdim=True)  # [B, 1, d]
            channel_token = channel_token.repeat_interleave(C, dim=0)  # [B*C, 1, d]

            global_tokens = self.enc_embedding(x_enc, x_mark_enc)  # [B, C+K, D]
            cal_tokens = global_tokens[:, C:, :]
            cal_tokens = cal_tokens.repeat_interleave(C, dim=0) 

            extra_token = torch.cat([channel_token, cal_tokens], dim=1)
        elif self.channel == "CDA":
            extra_token = self.enc_embedding(x_enc, x_mark_enc)  # [B, C+K, D]
            extra_token = extra_token.repeat_interleave(C, dim=0)  # [B*C, C+K, D]
        elif self.channel == "CI+":
            global_tokens = self.enc_embedding(x_enc, x_mark_enc)  # [B, C+K, D]
            var_tokens = global_tokens[:, :C, :]
            cal_tokens = global_tokens[:, C:, :]

            var_tokens = var_tokens.reshape(-1, 1, self.d_model)          # [B*C, 1, D]
            cal_tokens = cal_tokens.repeat_interleave(C, dim=0)          # [B*C, K, D]

            extra_token = torch.cat([var_tokens, cal_tokens], dim=1)

        x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]
        enc_out, n_vars, cls_pred = self.patch_embedding(x_enc)

        # ========== Encoder_PVA: Multi-variable interaction on last patch ==========
        # Extract last patch and reshape for variable-wise attention
        enc_out_main = enc_out[:, :-1, :]  # [B*n_vars, patch_num-1, d_model]
        enc_out_last = enc_out[:, -1:, :]  # [B*n_vars, 1, d_model]
        # Reshape: [B*n_vars, 1, d_model] -> [B, n_vars, d_model]
        enc_out_last = rearrange(enc_out_last, '(b n) p d -> (b p) n d', b=B, n=n_vars)
        # Apply Encoder_PVA for multi-variable interaction
        enc_out_last, _ = self.Encoder_PVA(enc_out_last)
        # Reshape back: [B, n_vars, d_model] -> [B*n_vars, 1, d_model]
        enc_out_last = rearrange(enc_out_last, '(b p) n d -> (b n) p d', b=B, n=n_vars)
        # Concatenate back to full sequence
        enc_out = torch.cat([enc_out_main, enc_out_last], dim=1)
        # ========================================================================

        # mask
        if self.mask_ratio > 0 and self.training:
            enc_mask = torch.reshape(
                enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
            # z: [bs x nvars x d_model x patch_num]
            enc_mask = enc_mask.permute(0, 1, 3, 2)
            # Decoder
            dec_mask = self.mask_reconstruct_head(enc_mask)
            dec_mask = dec_mask.permute(0, 2, 1)
        elif self.mask_ratio_patch > 0 and self.training:
            enc_out[mask] = 0.0
            dec_mask = None
        else:
            dec_mask = None

        # ========== Trend-Stationary Decomposition ==========
        # Compute patch-level means for trend restoration
        patch_means = enc_out.mean(dim=1, keepdim=True)  # [B*C, 1, d_model]
        # Detrend: remove patch means for stationary processing
        enc_out = enc_out - patch_means

        # enc_out shape: torch.Size([B * C, patch_num, d_model])
        enc_out = torch.cat([enc_out, extra_token], dim=1)


        for i in range(self.num_segs):
            # Prompt embedding for segment i
            prompt = self.prompt_embeddings.weight[i * self.num_latent_token : (i + 1) * self.num_latent_token]
            prompt = prompt.unsqueeze(0).expand(B * C, -1, -1)  # [B*C, num_prompt, d_model]

            # Concatenate prompt, patch embeddings, global channel
            segment_input = torch.cat([prompt, enc_out], dim=1)  # [B*C, prompt+patch+1, d_model]

            # Encoder forward with patch_means for trend restoration
            segment_out, _ = self.encoder(segment_input, tau=None, delta=patch_means)
            segment_out = segment_out[:, self.num_latent_token:self.num_latent_token + self.patch_num, :]  # remove prompt

            # Reshape: [B*C, patch_num, d_model] → [B, C, d_model, patch_num]
            segment_out = torch.reshape(segment_out, (B, C, self.d_model, self.patch_num))

            # Segment head: [B, C, seg_len]
            seg_out = self.heads[i](segment_out)
            seg_outputs.append(seg_out)

        # Concatenate all segment outputs: [B, C, pred_len]
        dec_out = torch.cat(seg_outputs, dim=2)
        dec_out = dec_out.permute(0, 2, 1)  # → [B, pred_len, C]

        # ========== Trend Restoration ==========
        # Map patch_means from [B*C, 1, d_model] to pred_len dimension
        # patch_means: [B*C, 1, d_model] -> [B, C, d_model] -> [B, pred_len, C]
        patch_means_2d = patch_means.view(B, C, self.d_model)  # [B, C, d_model]
        # Simple linear projection to pred_len dimension
        patch_means_expanded = patch_means_2d.mean(dim=-1)  # [B, C] - aggregate d_model
        patch_means_expanded = patch_means_expanded.unsqueeze(1).expand(-1, self.pred_len, -1)  # [B, pred_len, C]
        # Add trend back to output
        dec_out = dec_out + patch_means_expanded

        # De-normalize
        if self.revin:
            dec_out = self.revin_layer(dec_out, 'denorm')
        else:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)

        return dec_out, cls_pred, dec_mask

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out, cls_pred, dec_mask = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        if self.training > 0:
            return dec_out[:, -self.pred_len:, :], cls_pred, dec_mask
        else:
            return dec_out[:, -self.pred_len:, :], cls_pred