import math
import logging
from functools import partial
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import to_2tuple

from lib.models.layers.patch_embed import PatchEmbed
from .utils import combine_tokens, recover_tokens
from .vit import VisionTransformer
from ..layers.attn_blocks import CEBlock

_logger = logging.getLogger(__name__)


class VisionTransformerCE(VisionTransformer):
    """ Vision Transformer with candidate elimination (CE) module

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929

    Includes distillation token & head support for `DeiT: Data-efficient Image Transformers`
        - https://arxiv.org/abs/2012.12877
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, representation_size=None, distilled=False,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., embed_layer=PatchEmbed, norm_layer=None,
                 act_layer=None, weight_init='',
                 ce_loc=None, ce_keep_ratio=None):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            distilled (bool): model includes a distillation token and head as in DeiT models
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            embed_layer (nn.Module): patch embedding layer
            norm_layer: (nn.Module): normalization layer
            weight_init: (str): weight init scheme
        """
        # super().__init__()
        super().__init__()
        if isinstance(img_size, tuple):
            self.img_size = img_size
        else:
            self.img_size = to_2tuple(img_size)
        self.patch_size = patch_size
        self.in_chans = in_chans

        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 2 if distilled else 1
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.t_s_foreground_embed = nn.Embedding(1, embed_dim)
        self.t_d_foreground_embed = nn.Embedding(1, embed_dim)
        self.t_dms_foreground_embed = nn.Embedding(1, embed_dim)
        self.s_foreground_embed = nn.Embedding(1, embed_dim)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        blocks = []
        ce_index = 0
        self.ce_loc = ce_loc
        for i in range(depth):
            ce_keep_ratio_i = 1.0
            if ce_loc is not None and i in ce_loc:
                ce_keep_ratio_i = ce_keep_ratio[ce_index]
                ce_index += 1

            blocks.append(
                CEBlock(
                    dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                    attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer,
                    keep_ratio_search=ce_keep_ratio_i)
            )

        self.blocks = nn.Sequential(*blocks)
        self.norm = norm_layer(embed_dim)

        self.init_weights(weight_init)

    def forward_features(self, z_s, z_d, z_dms, x, mask_z=None, mask_x=None,
                         ce_template_mask=None, ce_keep_rate=None,
                         return_last_attn=False
                         ):
        B, H, W = x.shape[0], x.shape[2], x.shape[3]

        z_s = self.patch_embed(z_s)
        z_d = self.patch_embed(z_d)
        z_dms = self.patch_embed(z_dms)
        x = self.patch_embed(x)

        # attention mask handling
        # B, H, W
        if mask_z is not None and mask_x is not None:
            mask_z = F.interpolate(mask_z[None].float(), scale_factor=1. / self.patch_size).to(torch.bool)[0]
            mask_z = mask_z.flatten(1).unsqueeze(-1)

            mask_x = F.interpolate(mask_x[None].float(), scale_factor=1. / self.patch_size).to(torch.bool)[0]
            mask_x = mask_x.flatten(1).unsqueeze(-1)

            mask_x = combine_tokens(mask_z, mask_x, mode=self.cat_mode)
            mask_x = mask_x.squeeze(-1)                                             # mask_x never

        if self.add_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            cls_tokens = cls_tokens + self.cls_pos_embed

        z_s += self.pos_embed_z_s
        z_d += self.pos_embed_z_d
        z_dms += self.pos_embed_z_dms
        x += self.pos_embed_x

        t_s_foreground_embed = self.t_s_foreground_embed.weight.reshape(1, 1, -1)
        t_s_foreground_embed = torch.ones_like(z_s) * t_s_foreground_embed
        z_s += t_s_foreground_embed
        
        t_d_foreground_embed = self.t_d_foreground_embed.weight.reshape(1, 1, -1)
        t_d_foreground_embed = torch.ones_like(z_d) * t_d_foreground_embed
        z_d += t_d_foreground_embed

        
        t_dms_foreground_embed = self.t_dms_foreground_embed.weight.reshape(1, 1, -1)
        t_dms_foreground_embed = torch.ones_like(z_dms) * t_dms_foreground_embed
        z_d += t_dms_foreground_embed

        s_foreground_embed = self.s_foreground_embed.weight.reshape(1, 1, -1)
        s_foreground_embed = torch.ones_like(x) * s_foreground_embed
        x += s_foreground_embed
        
        if self.add_sep_seg:
            x += self.search_segment_pos_embed
            z_s += self.static_template_segment_pos_embed
            z_d += self.dynamic_template_segment_pos_embed
            z_dms += self.dynamic_template_ms_segment_pos_embed

        x = combine_tokens(z_s, z_d, z_dms, x, mode=self.cat_mode)
        if self.add_cls_token:
            x = torch.cat([cls_tokens, x], dim=1)

        x = self.pos_drop(x)

        lens_z_s = self.pos_embed_z_s.shape[1]
        lens_z_d = self.pos_embed_z_d.shape[1]
        lens_z_dms = self.pos_embed_z_dms.shape[1]
        lens_x = self.pos_embed_x.shape[1]

        global_index_t_s = torch.linspace(0, lens_z_s - 1, lens_z_s).to(x.device)
        global_index_t_s = global_index_t_s.repeat(B, 1)

        global_index_t_d = torch.linspace(0, lens_z_d - 1, lens_z_d).to(x.device)
        global_index_t_d = global_index_t_d.repeat(B, 1)

        global_index_t_dms = torch.linspace(0, lens_z_dms - 1, lens_z_dms).to(x.device)
        global_index_t_dms = global_index_t_dms.repeat(B, 1)

        global_index_s = torch.linspace(0, lens_x - 1, lens_x).to(x.device)
        global_index_s = global_index_s.repeat(B, 1)

        aux_x = []  # SAL

        removed_indexes_s = []
        for i, blk in enumerate(self.blocks):
            x, global_index_t_s, global_index_t_d, global_index_t_dms, global_index_s, removed_index_s, attn = \
                blk(x, global_index_t_s, global_index_t_d, global_index_t_dms, global_index_s, mask_x, ce_template_mask, ce_keep_rate)

            if self.ce_loc is not None and i in self.ce_loc:
                removed_indexes_s.append(removed_index_s)

            if i>=len(self.blocks)-2:
                # ------------------------------- (!!!Important notes!!!)-------------------------------------------
                # Don't clear now. May be no temp variable. X may be gotten by clone or detach
                _x = x.clone()         # participate in grad 
                _x = self.norm(_x)
                lens_x_new = global_index_s.shape[1]
                lens_z_s_new = global_index_t_s.shape[1]
                lens_z_d_new = global_index_t_d.shape[1]
                lens_z_dms_new = global_index_t_dms.shape[1]

                z_s = _x[:, :lens_z_s_new]
                z_d = _x[:, lens_z_s_new:(lens_z_s_new+lens_z_d_new)]
                z_dms = _x[:, (lens_z_s_new+lens_z_d_new):(lens_z_s_new+lens_z_d_new+lens_z_dms_new)]
                _x = _x[:, (lens_z_s_new+lens_z_d_new+lens_z_dms_new):]

                # Padding discarded search tokens.
                if removed_indexes_s and removed_indexes_s[0] is not None:
                    removed_indexes_cat = torch.cat(removed_indexes_s, dim=1)

                    pruned_lens_x = lens_x - lens_x_new
                    pad_x = torch.zeros([B, pruned_lens_x, _x.shape[2]], device=x.device)
                    _x = torch.cat([_x, pad_x], dim=1)
                    index_all = torch.cat([global_index_s, removed_indexes_cat], dim=1)
                    # recover original token order
                    C = _x.shape[-1]
                    # x = x.gather(1, index_all.unsqueeze(-1).expand(B, -1, C).argsort(1))
                    _x = torch.zeros_like(_x).scatter_(dim=1, index=index_all.unsqueeze(-1).expand(B, -1, C).to(torch.int64), src=_x)

                    _x = torch.cat([z_s, z_d, z_dms, _x], dim=1)

                aux_x.append(_x)

        aux_dict = {
            "attn": attn,
            "removed_indexes_s": removed_indexes_s,  # used for visualization
            "aux_x": aux_x
        }

        return x, aux_dict

    def forward(self, z_s, z_d, z_dms, x, ce_template_mask=None, ce_keep_rate=None,
                tnc_keep_rate=None,
                return_last_attn=False):

        x, aux_dict = self.forward_features(z_s, z_d, z_dms, x, ce_template_mask=ce_template_mask, ce_keep_rate=ce_keep_rate,)

        return x, aux_dict


def _create_vision_transformer(pretrained=False, **kwargs):
    model = VisionTransformerCE(**kwargs)

    if pretrained:
        if 'npz' in pretrained:
            model.load_pretrained(pretrained, prefix='')
        else:
            checkpoint = torch.load(pretrained, map_location="cpu")
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint["model"], strict=False)
            print('Load pretrained model from: ' + pretrained)

    return model


def vit_base_patch16_224_ce(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model


def vit_large_patch16_224_ce(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model
