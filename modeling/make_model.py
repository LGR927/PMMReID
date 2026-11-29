from collections import OrderedDict
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .clip import tokenize
from .hm import HybridMemory
from .masd import MASD
from .meta_arch import CLIPBackbone, weights_init_classifier, weights_init_kaiming


def kl_diag_gaussians(mu_q, logvar_q, mu_p, logvar_p, eps=1e-8):
    """
    KL( N(mu_q, diag(exp(logvar_q))) || N(mu_p, diag(exp(logvar_p))) )
    mu_*, logvar_*: (B, D)
    return: scalar
    """
    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)

    kl = 0.5 * (
        (logvar_p - logvar_q) +
        (var_q + (mu_q - mu_p) ** 2) / (var_p + eps) - 1.0
    )
    return kl.sum(dim=1).mean()


class SGVIBKLDivergence(nn.Module):
    """Semantic-Guided Variational Information Bottleneck KL regularizer."""

    def __init__(
        self,
        dim: int = 512,
        hidden: int = 512,
        detach_text: bool = True,
        learnable_prior: bool = True,
        prior_logvar_init: float = 0.0, # 0 => var=1; -2 => stronger prior
        clamp_logvar=(-10.0, 10.0),
    ):
        super().__init__()
        self.detach_text = detach_text
        self.clamp_logvar = clamp_logvar

        # posterior q(z|x): v_feat -> mu_q, logvar_q
        self.post_net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
        )
        self.post_mu = nn.Linear(hidden, dim)
        self.post_logvar = nn.Linear(hidden, dim)

        # conditional prior variance (scalar)
        if learnable_prior:
            self.prior_logvar = nn.Parameter(torch.tensor(float(prior_logvar_init)))
        else:
            self.register_buffer("prior_logvar", torch.tensor(float(prior_logvar_init)))

    def forward(self, v_feat: torch.Tensor, t_feat: torch.Tensor):
        assert v_feat.dim() == 2 and t_feat.dim() == 2, "Expect (B,D) features."
        assert v_feat.shape == t_feat.shape, "v_feat and t_feat must have same shape."

        # q(z|x)
        h = self.post_net(v_feat)
        mu_q = self.post_mu(h)
        logvar_q = self.post_logvar(h)
        if self.clamp_logvar is not None:
            logvar_q = logvar_q.clamp(self.clamp_logvar[0], self.clamp_logvar[1])

        # p(z|t)
        mu_p = t_feat.detach() if self.detach_text else t_feat
        logvar_p = self.prior_logvar.expand_as(mu_q)
        # KL regularizer
        kl = kl_diag_gaussians(mu_q, logvar_q, mu_p, logvar_p)

        return kl


class VisualPromptLearner(nn.Module):
    """Build the image-conditioned prompts used by SGDE.

    The RGB, NIR, TIR, and shared branches each have a learnable context.
    """

    def __init__(
        self,
        dtype,
        token_embedding: nn.Embedding,
        vis_dim: int,
        reid_type,
        n_ctx1: int = 4,
        n_vis: int = 4,
        ctx_dim: int = 512,
        init_std: float = 0.02,
        meta_hidden_ratio: float = 16.0,
    ):
        super().__init__()

        self.n_ctx1 = n_ctx1
        self.reid_type = reid_type
        self.n_vis = n_vis
        self.dtype = dtype

        self.ctx1_inv = nn.Parameter(torch.empty(n_ctx1, ctx_dim, dtype=dtype))

        self.ctx1_rgb = nn.Parameter(torch.empty(n_ctx1, ctx_dim, dtype=dtype))

        self.ctx1_ir = nn.Parameter(torch.empty(n_ctx1, ctx_dim, dtype=dtype))

        self.ctx1_tr = nn.Parameter(torch.empty(n_ctx1, ctx_dim, dtype=dtype))

        self.vis_inv = nn.Parameter(torch.empty(n_vis, ctx_dim, dtype=dtype))
        self.vis_rgb = nn.Parameter(torch.empty(n_vis, ctx_dim, dtype=dtype))
        self.vis_ir = nn.Parameter(torch.empty(n_vis, ctx_dim, dtype=dtype))
        self.vis_tr = nn.Parameter(torch.empty(n_vis, ctx_dim, dtype=dtype))

        # 3) CoCoOp-style meta net

        hidden_dim = max(1, vis_dim // int(meta_hidden_ratio))

        self.meta_net_inv = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(vis_dim, hidden_dim)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(hidden_dim, ctx_dim))
        ]))

        self.meta_net_rgb = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(vis_dim, hidden_dim)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(hidden_dim, ctx_dim))
        ]))

        self.meta_net_ir = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(vis_dim, hidden_dim)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(hidden_dim, ctx_dim))
        ]))

        self.meta_net_tr = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(vis_dim, hidden_dim)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(hidden_dim, ctx_dim))
        ]))

        if dtype == torch.float16:
            self.meta_net_inv.half()
            self.meta_net_rgb.half()
            self.meta_net_ir.half()
            self.meta_net_tr.half()

        self._build_fixed_parts(token_embedding)

        self._safe_rand_init_(std=init_std)

    def _make_template_common(self) -> str:
        """Build the template with placeholders for learned tokens."""
        ctx1_tokens = " ".join(["X"] * self.n_ctx1)
        vis_tokens = " ".join(["Y"] * self.n_vis)
        if self.reid_type=='person':
            return f"A photo of a {ctx1_tokens} {vis_tokens} person."
        else:
            return f"A photo of a {ctx1_tokens} {vis_tokens} car."

    def _build_fixed_parts(self, token_embedding: nn.Embedding):
        """Store the frozen prefix and suffix embeddings for each prompt."""
        self.total_learnable_tokens = self.n_ctx1 + self.n_vis

        template = self._make_template_common()

        templates = {
            "inv": template,
            "rgb": template,
            "ir":  template,
            "tr":  template,
        }

        self.tokenized = {}

        prefix_len = 5

        device = token_embedding.weight.device

        for k, temp in templates.items():
            tokenized_prompts = tokenize(temp).to(device)   # (1, 77)

            with torch.no_grad():
                embeddings = token_embedding(tokenized_prompts).type(self.dtype)  # (1, 77, dim)

            prefix = embeddings[:, :prefix_len, :]  # (1, Lp, dim)
            suffix_start = prefix_len + self.total_learnable_tokens
            suffix = embeddings[:, suffix_start:, :]  # (1, Ls, dim)

            self.register_buffer(f"token_prefix_{k}", prefix)
            self.register_buffer(f"token_suffix_{k}", suffix)
            self.tokenized[k] = tokenized_prompts


    def _get_base_parts(self, key: str, batch_size: int, device):
        if key == "inv":
            ctx1 = self.ctx1_inv
            vis_base = self.vis_inv

        elif key == "rgb":
            ctx1 = self.ctx1_rgb
            vis_base = self.vis_rgb

        elif key == "ir":
            ctx1 = self.ctx1_ir
            vis_base = self.vis_ir

        elif key == "tr":
            ctx1 = self.ctx1_tr
            vis_base = self.vis_tr

        else:
            raise ValueError(f"Unsupported modality key: {key}")

        ctx1 = ctx1.to(device).unsqueeze(0).expand(batch_size, -1, -1)        # (B, n_ctx1, D)
        vis_base = vis_base.to(device).unsqueeze(0).expand(batch_size, -1, -1) # (B, n_vis, D)

        return ctx1, vis_base

    def _get_meta_net(self, key: str):
        if key == "inv":
            return self.meta_net_inv
        elif key == "rgb":
            return self.meta_net_rgb
        elif key == "ir":
            return self.meta_net_ir
        elif key == "tr":
            return self.meta_net_tr
        else:
            raise ValueError(f"Unsupported modality key: {key}")

    # CoCoOp-style prompt construction
    def construct_prompts(self, prefix, ctx1, vis_ctx, suffix):
        """
        prefix: (B, Lp, D)
        ctx1:   (B, n_ctx1, D)
        vis_ctx:(B, n_vis, D)
        suffix: (B, Ls, D)
        """
        prompts = torch.cat(
            [
                prefix,
                ctx1,
                vis_ctx,
                suffix,
            ],
            dim=1,
        )
        return prompts

    def _safe_rand_init_(self, std=0.02):
        cpu_state = torch.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            # context
            nn.init.normal_(self.ctx1_inv, std=std)
            nn.init.normal_(self.ctx1_rgb, std=std)
            nn.init.normal_(self.ctx1_ir, std=std)
            nn.init.normal_(self.ctx1_tr, std=std)

            # vis base
            nn.init.normal_(self.vis_inv, std=std)
            nn.init.normal_(self.vis_rgb, std=std)
            nn.init.normal_(self.vis_ir, std=std)
            nn.init.normal_(self.vis_tr, std=std)
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)

    # forward
    def forward(self, im_features: torch.Tensor, key: str):
        """
        im_features: (B, vis_dim)
        key: one of ["inv", "rgb", "ir", "tr"]

        return:
            prompts: (B, n_tokens, ctx_dim)
            tokenized_prompts: (B, 77)
        """
        assert key in ["inv", "rgb", "ir", "tr"]
        assert im_features.dim() == 2, f"im_features should be (B, vis_dim), got {im_features.shape}"

        B = im_features.shape[0]
        device = im_features.device

        prefix = getattr(self, f"token_prefix_{key}").to(device).expand(B, -1, -1)
        suffix = getattr(self, f"token_suffix_{key}").to(device).expand(B, -1, -1)

        ctx1, vis_base = self._get_base_parts(key, B, device)

        meta_net = self._get_meta_net(key)
        bias = meta_net(im_features.type(self.dtype))   # (B, ctx_dim)
        bias = bias.unsqueeze(1)                        # (B, 1, ctx_dim)

        vis_ctx = vis_base + bias                       # (B, n_vis, ctx_dim)

        prompts = self.construct_prompts(prefix, ctx1, vis_ctx, suffix)
        tokenized_prompts = self.tokenized[key].to(device).expand(B, -1)

        return prompts, tokenized_prompts


class PMMReID(nn.Module):
    """Prompt-guided multimodal re-identification model."""

    def __init__(self, num_classes, cfg, camera_num, view_num):
        super().__init__()
        self.BACKBONE = CLIPBackbone(cfg, camera_num, view_num)

        self.num_classes = num_classes
        self.direct = cfg.MODEL.DIRECT

        if self.direct:
            dim2= 768

            self.classifier = nn.Linear(3 * dim2, self.num_classes, bias=False)
            self.bottleneck = nn.BatchNorm1d(3 * dim2)
            self.bottleneck.bias.requires_grad_(False)
            self.classifier.apply(weights_init_classifier)
            self.bottleneck.apply(weights_init_kaiming)

            self.classifier_share = nn.Linear(dim2, self.num_classes, bias=False)
            self.bottleneck_share = nn.BatchNorm1d(dim2)
            self.bottleneck_share.bias.requires_grad_(False)
            self.classifier_share.apply(weights_init_classifier)
            self.bottleneck_share.apply(weights_init_kaiming)

            self.classifier_r = nn.Linear(dim2, self.num_classes, bias=False)
            self.classifier_r.apply(weights_init_classifier)
            self.bottleneck_r = nn.BatchNorm1d(dim2)
            self.bottleneck_r.bias.requires_grad_(False)
            self.bottleneck_r.apply(weights_init_kaiming)
            self.classifier_n = nn.Linear(dim2, self.num_classes, bias=False)
            self.classifier_n.apply(weights_init_classifier)
            self.bottleneck_n = nn.BatchNorm1d(dim2)
            self.bottleneck_n.bias.requires_grad_(False)
            self.bottleneck_n.apply(weights_init_kaiming)
            self.classifier_t = nn.Linear(dim2, self.num_classes, bias=False)
            self.classifier_t.apply(weights_init_classifier)
            self.bottleneck_t = nn.BatchNorm1d(dim2)
            self.bottleneck_t.bias.requires_grad_(False)

        else:
            dim2= 768
            self.classifier = nn.Linear(3 * dim2, self.num_classes, bias=False)
            self.bottleneck = nn.BatchNorm1d(3 * dim2)
            self.bottleneck.bias.requires_grad_(False)
            self.classifier.apply(weights_init_classifier)
            self.bottleneck.apply(weights_init_kaiming)

            self.classifier_share = nn.Linear(dim2, self.num_classes, bias=False)
            self.bottleneck_share = nn.BatchNorm1d(dim2)
            self.bottleneck_share.bias.requires_grad_(False)
            self.classifier_share.apply(weights_init_classifier)
            self.bottleneck_share.apply(weights_init_kaiming)

            self.classifier_merge = nn.Linear(dim2*3, self.num_classes, bias=False)
            self.classifier_merge.apply(weights_init_classifier)
            self.bottleneck_merge = nn.BatchNorm1d(dim2*3)
            self.bottleneck_merge.bias.requires_grad_(False)
            self.bottleneck_merge.apply(weights_init_kaiming)

        target_type = "car" if cfg.DATASETS.NAMES in ("RGBNT100", "MSVR310") else "person"
        self.prompt_learner = VisualPromptLearner(
            dtype=self.BACKBONE.dtype,
            token_embedding=self.BACKBONE.token_embedding,
            reid_type=target_type,
            vis_dim=512,
        ).cuda()

        tf = self.BACKBONE.base.transformer.resblocks[-1]
        proj = self.BACKBONE.base.proj
        norm = self.BACKBONE.base.ln_post
        in_dim = 768
        # Keep these names in state dictionaries for existing checkpoints.
        self.distan_head = MASD(in_dim,tf,proj,norm,cfg.MODEL.scale_factor)

        self.crit_vib = SGVIBKLDivergence(
            dim=512,
            prior_logvar_init=-2.0,
            detach_text=True,
        )

        self.proj_rgb = deepcopy(proj)
        self.post_blocks_rgb = deepcopy(tf)
        self.ln_rgb = nn.LayerNorm(in_dim)

        self.proj_ir = deepcopy(proj)
        self.post_blocks_ir = deepcopy(tf)
        self.ln_ir = nn.LayerNorm(in_dim)

        self.proj_tr = deepcopy(proj)
        self.post_blocks_tr = deepcopy(tf)
        self.ln_tr = nn.LayerNorm(in_dim)

        self.proj_share = deepcopy(proj)
        self.post_blocks_share = deepcopy(tf)
        self.ln_share = nn.LayerNorm(in_dim)

        self.text_memory = HybridMemory(num_features=512, num_classes=num_classes*3)
        self.share_text_memory = HybridMemory(num_features=512, num_classes=num_classes)

        # Retain the legacy buffer in checkpoints. Evaluation takes its mask from the loader.
        cam_modal_mask = torch.tensor([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 1],
        ], dtype=torch.float)
        self.register_buffer('cam_modal_mask', cam_modal_mask)

    # The registered names also preserve the optimizer's existing parameter groups.
    @property
    def masd(self):
        return self.distan_head

    @property
    def sg_vib_kl(self):
        return self.crit_vib

    def load_param(self, trained_path):
        state_dict = torch.load(trained_path, map_location="cpu")
        print(f"Loaded checkpoint from {trained_path}")
        incompatible_keys = self.load_state_dict(state_dict, strict=False)
        print(incompatible_keys)

    def sgfe(self, patch_tokens, text_feat, cls_feat, proj_layer, post_layer, ln_layer):
        """Apply Semantic-Guided Feature Enhancement (SGFE) to one branch."""
        patch_proj = patch_tokens @ proj_layer
        patch_proj = F.normalize(patch_proj, dim=-1)
        text_feat = F.normalize(text_feat, dim=-1)

        sim = torch.matmul(patch_proj, text_feat.unsqueeze(-1)).squeeze(-1)   # [B, N]
        temp = 1.0
        attn = F.softmax(sim / temp, dim=1)   # [B, N]
        weighted = attn.unsqueeze(-1)

        patch_tokens = patch_tokens * weighted + patch_tokens

        in_ = torch.cat([cls_feat.unsqueeze(1), patch_tokens], dim=1)
        in_ = in_.permute(1, 0, 2)
        feat = post_layer(in_)
        feat =feat.permute(1, 0, 2)

        feat = ln_layer(feat[:, 0]+cls_feat)
        return feat

    def forward(
        self,
        x,
        label=None,
        cam_label=None,
        modality_mask=None,
        open_test=None,
    ):
        """Encode a batch of RGB, NIR, and TIR inputs for training or evaluation."""
        if self.training:
            RGB = x['RGB']
            NI = x['NI']
            TI = x['TI']

            RGB_cash = self.BACKBONE(RGB, cam_label=cam_label)
            NI_cash = self.BACKBONE(NI, cam_label=cam_label)
            TI_cash = self.BACKBONE(TI, cam_label=cam_label)

            final_spec_feat_proj, final_spec_feat, text_features, decoup_loss = self.masd(
                RGB_cash[:, 0],
                RGB_cash[:, 1:],
                NI_cash[:, 0],
                NI_cash[:, 1:],
                TI_cash[:, 0],
                TI_cash[:, 1:,:],
                self.prompt_learner,
                self.BACKBONE.text_encoder,
            )
            spec_rgb_raw, spec_ir_raw, spec_tr_raw, share_feat_raw = final_spec_feat
            spec_rgb_text, spec_ir_text, spec_tr_text, share_feat_text = text_features

            RGB_patch = RGB_cash[:, 1:]
            NI_patch = NI_cash[:, 1:]
            TI_patch = TI_cash[:, 1:]

            spec_rgb_raw2 = self.sgfe(
                RGB_patch, spec_rgb_text, spec_rgb_raw,
                self.proj_rgb, self.post_blocks_rgb, self.ln_rgb,
            )
            spec_ir_raw2 = self.sgfe(
                NI_patch, spec_ir_text, spec_ir_raw,
                self.proj_ir, self.post_blocks_ir, self.ln_ir,
            )
            spec_tr_raw2 = self.sgfe(
                TI_patch, spec_tr_text, spec_tr_raw,
                self.proj_tr, self.post_blocks_tr, self.ln_tr,
            )

            merged_patches = torch.cat([RGB_patch,NI_patch,TI_patch] , dim =1 )

            share_feat_raw2 = self.sgfe(
                merged_patches, share_feat_text, share_feat_raw,
                self.proj_share, self.post_blocks_share, self.ln_share
            )

            enhanced_features = [spec_rgb_raw2,spec_ir_raw2,spec_tr_raw2,share_feat_raw2]

            # Update the modality-specific and shared text prototype banks.
            combined_text= torch.cat(text_features[:3],dim=0)
            labels = torch.cat([label,label+self.num_classes,label +self.num_classes*2],dim =0 )
            modality_center = self.text_memory(combined_text,labels)
            share_center = self.share_text_memory(text_features[-1],label)
            centers = [modality_center,modality_center,modality_center,share_center]

            # SG-VIB semantic compression is combined with semantic preservation in make_loss.
            sg_vib_kl_terms = [
                self.sg_vib_kl(image_feature, text_feature)
                for image_feature, text_feature in zip(final_spec_feat_proj, text_features)
            ]

            if self.direct:
                RGB_ori_score = self.classifier_r(self.bottleneck_r(spec_rgb_raw2))
                NI_ori_score = self.classifier_n(self.bottleneck_n(spec_ir_raw2))
                TI_ori_score = self.classifier_t(self.bottleneck_t(spec_tr_raw2))
                share_ori_score = self.classifier_share(self.bottleneck_share(share_feat_raw2))
                enhanced_id_scores = [share_ori_score,RGB_ori_score,NI_ori_score,TI_ori_score]

                rgb = RGB_cash[:, 0]
                ir = NI_cash[:, 0]
                tr = TI_cash[:, 0]
                ori =torch.cat([rgb,ir,tr],dim=-1)
                ori_score = self.classifier(self.bottleneck(ori))
                score1 =[ori_score]

                return (
                    score1 + enhanced_id_scores,
                    [ori] + enhanced_features,
                    text_features,
                    final_spec_feat_proj,
                    centers,
                    sg_vib_kl_terms,
                    decoup_loss,
                )
            else:

                combined_modalities= torch.cat([spec_rgb_raw2,spec_ir_raw2,spec_tr_raw2],dim = -1)
                merge_ori_score = self.classifier_merge(self.bottleneck_merge(combined_modalities))
                share_ori_score = self.classifier_share(self.bottleneck_share(share_feat_raw2))
                enhanced_id_scores = [merge_ori_score,share_ori_score]

                rgb = RGB_cash[:, 0]
                ir = NI_cash[:, 0]
                tr = TI_cash[:, 0]
                ori =torch.cat([rgb,ir,tr],dim=-1)
                ori_score = self.classifier(self.bottleneck(ori))

                score1 =[ori_score]

                return (
                    score1 + enhanced_id_scores,
                    [ori, combined_modalities, share_feat_raw2],
                    text_features,
                    final_spec_feat_proj,
                    centers,
                    sg_vib_kl_terms,
                    decoup_loss,
                )
        else:
            if open_test is None:
                B = modality_mask.shape[0]
                device = modality_mask.device

                rgb_flag = modality_mask[:, 0] > 0
                ir_flag = modality_mask[:, 1] > 0
                tr_flag = modality_mask[:, 2] > 0

                RGB_cash = None
                NI_cash = None
                TI_cash = None

                if rgb_flag.any():
                    RGB_cash = self.BACKBONE(x['RGB'], cam_label=cam_label)

                if ir_flag.any():
                    NI_cash = self.BACKBONE(x['NI'], cam_label=cam_label)

                if tr_flag.any():
                    TI_cash = self.BACKBONE(x['TI'], cam_label=cam_label)

                # fill zeros
                def safe_tensor_patch(x):
                    return x if x is not None else torch.zeros(B,224,768,device=device)

                RGB_cash = safe_tensor_patch(RGB_cash)
                NI_cash = safe_tensor_patch(NI_cash)
                TI_cash = safe_tensor_patch(TI_cash)

                _, final_spec_feat, text_features, _ = self.masd(
                    RGB_cash[:, 0],
                    RGB_cash[:, 1:],
                    NI_cash[:, 0],
                    NI_cash[:, 1:],
                    TI_cash[:, 0],
                    TI_cash[:, 1:, :],
                    self.prompt_learner,
                    self.BACKBONE.text_encoder,
                    modality_mask=modality_mask,
                )

                spec_rgb_raw, spec_ir_raw, spec_tr_raw, share_feat_raw = final_spec_feat
                spec_rgb_text, spec_ir_text, spec_tr_text, share_feat_text = text_features

                patch =[]
                valid_modal_feats = []
                if rgb_flag.any():
                    RGB_patch = RGB_cash[:, 1:]
                    spec_rgb_raw2 = self.sgfe(
                        RGB_patch, spec_rgb_text, spec_rgb_raw,
                        self.proj_rgb, self.post_blocks_rgb, self.ln_rgb,
                    )
                    patch.append(RGB_patch)
                    valid_modal_feats.append(spec_rgb_raw2)

                if ir_flag.any():
                    NI_patch = NI_cash[:, 1:]
                    spec_ir_raw2 = self.sgfe(
                        NI_patch, spec_ir_text, spec_ir_raw,
                        self.proj_ir, self.post_blocks_ir, self.ln_ir,
                    )
                    patch.append(NI_patch)
                    valid_modal_feats.append(spec_ir_raw2)

                if tr_flag.any():
                    TI_patch = TI_cash[:, 1:]
                    spec_tr_raw2 = self.sgfe(
                        TI_patch, spec_tr_text, spec_tr_raw,
                        self.proj_tr, self.post_blocks_tr, self.ln_tr,
                    )
                    # Preserve the thermal CLS token in the legacy shared branch.
                    patch.append(TI_cash)
                    valid_modal_feats.append(spec_tr_raw2)

                merged_patches = torch.cat(patch , dim =1 )
                share_feat_raw2 = self.sgfe(
                    merged_patches, share_feat_text, share_feat_raw,
                    self.proj_share, self.post_blocks_share, self.ln_share
                )
                valid_modal_feats.append(share_feat_raw2)

                feat = torch.stack(valid_modal_feats, dim=1)
                valid_total = len(valid_modal_feats)

                mask = torch.ones(B, valid_total, device=device).bool()

                return feat, mask
            else:
                if modality_mask is None:
                    raise ValueError('modality_mask is required for missing-modality inference')

                batch_size = x['RGB'].shape[0]
                modality_mask = modality_mask.to(
                    device=x['RGB'].device,
                    dtype=torch.bool,
                )
                if modality_mask.shape != (batch_size, 3):
                    raise ValueError(
                        'modality_mask must have shape ({}, 3), got {}'.format(
                            batch_size, tuple(modality_mask.shape)
                        )
                    )

                # Mask each sample independently before visual encoding. This
                # also preserves the existing camera-wise protocol because it
                # supplies the corresponding per-sample modality mask.
                mask = modality_mask.to(dtype=x['RGB'].dtype).view(batch_size, 3, 1, 1, 1)
                RGB = x['RGB'] * mask[:, 0]
                NI = x['NI'] * mask[:, 1]
                TI = x['TI'] * mask[:, 2]

                RGB_cash = self.BACKBONE(RGB, cam_label=cam_label)
                NI_cash = self.BACKBONE(NI, cam_label=cam_label)
                TI_cash = self.BACKBONE(TI, cam_label=cam_label)

                _, final_spec_feat, text_features, _ = self.masd(
                    RGB_cash[:, 0],
                    RGB_cash[:, 1:],
                    NI_cash[:, 0],
                    NI_cash[:, 1:],
                    TI_cash[:, 0],
                    TI_cash[:, 1:,:],
                    self.prompt_learner,
                    self.BACKBONE.text_encoder,
                    modality_mask=modality_mask,
                    open_test=open_test,
                )
                spec_rgb_raw, spec_ir_raw, spec_tr_raw, share_feat_raw = final_spec_feat
                spec_rgb_text, spec_ir_text, spec_tr_text, share_feat_text = text_features

                RGB_patch = RGB_cash[:, 1:]
                NI_patch = NI_cash[:, 1:]
                TI_patch = TI_cash[:, 1:]

                spec_rgb_raw2 = self.sgfe(
                    RGB_patch, spec_rgb_text, spec_rgb_raw,
                    self.proj_rgb, self.post_blocks_rgb, self.ln_rgb,
                )
                spec_ir_raw2 = self.sgfe(
                    NI_patch, spec_ir_text, spec_ir_raw,
                    self.proj_ir, self.post_blocks_ir, self.ln_ir,
                )
                spec_tr_raw2 = self.sgfe(
                    TI_patch, spec_tr_text, spec_tr_raw,
                    self.proj_tr, self.post_blocks_tr, self.ln_tr,
                )

                # Refine each shared feature with patches from visible
                # modalities only. This must mirror the aggregation rule in
                # MASD and preserve per-sample masks.
                share_features = []
                for index, visible in enumerate(modality_mask):
                    available_patches = []
                    if visible[0]:
                        available_patches.append(RGB_patch[index:index + 1])
                    if visible[1]:
                        available_patches.append(NI_patch[index:index + 1])
                    if visible[2]:
                        available_patches.append(TI_patch[index:index + 1])

                    merged_patches = torch.cat(available_patches, dim=1)
                    share_features.append(
                        self.sgfe(
                            merged_patches,
                            share_feat_text[index:index + 1],
                            share_feat_raw[index:index + 1],
                            self.proj_share,
                            self.post_blocks_share,
                            self.ln_share,
                        )
                    )
                share_feat_raw2 = torch.cat(share_features, dim=0)

                enhanced_features = [spec_rgb_raw2,spec_ir_raw2,spec_tr_raw2,share_feat_raw2]

                feat = torch.stack(enhanced_features, dim=1)   # (B,4,D)
                shared_mask = torch.ones(
                    (batch_size, 1), dtype=torch.bool, device=modality_mask.device
                )
                feature_mask = torch.cat([modality_mask, shared_mask], dim=1)

                return feat, feature_mask


def make_model(cfg, num_class, camera_num, view_num=0):
    model = PMMReID(num_class, cfg, camera_num, view_num)
    print("===========Building PMMReID===========")
    return model
