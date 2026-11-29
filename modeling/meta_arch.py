import torch
import torch.nn as nn

from .clip.initialization import trunc_normal_
from .clip_loader import load_clip_to_cpu


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        for tf in self.transformer.resblocks[:]:
            x = tf(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class CLIPBackbone(nn.Module):
    def __init__(self, cfg, camera_num, view_num):
        super().__init__()
        self.cv_embed_sign = cfg.MODEL.SIE_CAMERA
        model_name = cfg.MODEL.TRANSFORMER_TYPE
        if model_name != "ViT-B-16":
            raise ValueError(f"PMMReID requires the ViT-B-16 backbone, got {model_name!r}")
        print("Using ViT-B-16 as the backbone")

        self.sie_xishu = cfg.MODEL.SIE_COE
        clip_model = load_clip_to_cpu(
            cfg.MODEL.PRETRAIN_PATH_T,
            cfg.INPUT.SIZE_TRAIN[0] // cfg.MODEL.STRIDE_SIZE[0],
            cfg.INPUT.SIZE_TRAIN[1] // cfg.MODEL.STRIDE_SIZE[1],
            cfg.MODEL.STRIDE_SIZE,
        )
        print('Loading pretrained model from CLIP')
        clip_model.to("cuda")
        self.base = clip_model.visual
        self.dtype = clip_model.dtype
        self.token_embedding = clip_model.token_embedding
        self.text_encoder= TextEncoder(clip_model)
        for param in self.text_encoder.parameters():
            param.requires_grad_(False)

        if cfg.MODEL.SIE_CAMERA and cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num * view_num, 1, 768))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_CAMERA:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num, 1, 768))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(view_num, 1, 768))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(view_num))

    def forward(self, x, cam_label=None):
        cv_embed = None
        if self.cv_embed_sign and cam_label is not None:
            cv_embed = self.sie_xishu * self.cv_embed[cam_label]
        return self.base(x, cv_embed)
