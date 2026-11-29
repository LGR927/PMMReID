import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy


class FeatureConditionedProjector(nn.Module):
    """Generate the low-rank shared and private projectors from the input feature."""

    def __init__(
        self,
        dim: int,
        rank: int = 16,
        hidden_dim: int = 256,
        use_layernorm: bool = True,
        shared_scale: float = 0.1,
        private_scale: float = 0.1,
    ):
        super().__init__()
        self.rank = rank
        self.shared_scale = shared_scale
        self.private_scale = private_scale

        self.feat_norm = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

        # Prompt encoder for shared projector
        self.shared_mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * dim * rank)
        )

        # Prompt encoder for private projector
        self.private_mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * dim * rank)
        )

        self.out_norm_shared = nn.LayerNorm(dim) if use_layernorm else nn.Identity()
        self.out_norm_private = nn.LayerNorm(dim) if use_layernorm else nn.Identity()


    def _build_low_rank_factors(self, prompt: torch.Tensor, mlp: nn.Module):
        """
        prompt: [B, D]
        return:
            U: [B, D, R]
            V: [B, D, R]
        """
        B, D = prompt.shape
        uv = mlp(prompt)  # [B, 2*D*R]
        U, V = torch.chunk(uv, 2, dim=-1)
        U = U.view(B, D, self.rank)
        V = V.view(B, D, self.rank)
        return U, V

    @staticmethod
    def _apply_low_rank_projector(
        feat: torch.Tensor,
        U: torch.Tensor,
        V: torch.Tensor,
        scale: float = 1.0,
    ):
        """
        Apply:
            y = (I + scale * U V^T) x

        feat: [B, D]
        U:    [B, D, R]
        V:    [B, D, R]

        Steps:
            V^T x -> [B, R]
            U (...) -> [B, D]
        """
        # [B, R] = [B, R, D] @ [B, D, 1]
        vt_x = torch.bmm(V.transpose(1, 2), feat.unsqueeze(-1)).squeeze(-1)
        # [B, D] = [B, D, R] @ [B, R, 1]
        uvtx = torch.bmm(U, vt_x.unsqueeze(-1)).squeeze(-1)

        out = feat + scale * uvtx
        return out

    def forward(self, feat: torch.Tensor):
        feat = self.feat_norm(feat)
        shared_U, shared_V = self._build_low_rank_factors(feat, self.shared_mlp)
        shared_feat = self._apply_low_rank_projector(
            feat, shared_U, shared_V, scale=self.shared_scale
        )

        private_U, private_V = self._build_low_rank_factors(feat, self.private_mlp)
        private_feat = self._apply_low_rank_projector(
            feat, private_U, private_V, scale=self.private_scale
        )

        shared_feat = self.out_norm_shared(shared_feat)
        private_feat = self.out_norm_private(private_feat)

        return private_feat,shared_feat


class FeatureConditionedDisentangler(nn.Module):
    """Decode the shared and private features and compute the disentanglement loss."""

    def __init__(
        self,
        dim: int,
        rank: int = 16,
        hidden_dim: int = 256,
        decoder_hidden_dim: int = 256,
        use_layernorm: bool = True,
        shared_scale: float = 0.1,
        private_scale: float = 0.1,
    ):
        super().__init__()
        self.projector = FeatureConditionedProjector(
            dim=dim,
            rank=rank,
            hidden_dim=hidden_dim,
            use_layernorm=use_layernorm,
            shared_scale=shared_scale,
            private_scale=private_scale,
        )

        self.decoder = nn.Sequential(
            nn.Linear(dim * 2, decoder_hidden_dim),
            nn.GELU(),
            nn.Linear(decoder_hidden_dim, dim)
        )

    def forward(self, feat: torch.Tensor):
        private_feat, shared_feat = self.projector(feat)
        recon_feat = self.decoder(torch.cat([shared_feat, private_feat], dim=-1))
        loss = F.mse_loss(recon_feat, feat) + self.decorrelation_loss(private_feat, shared_feat)
        return private_feat, shared_feat, loss

    def decorrelation_loss(self,shared_feat, private_feat):
        shared_feat = shared_feat - shared_feat.mean(dim=0, keepdim=True)
        private_feat = private_feat - private_feat.mean(dim=0, keepdim=True)

        shared_feat = F.normalize(shared_feat, dim=-1)
        private_feat = F.normalize(private_feat, dim=-1)

        corr = shared_feat.T @ private_feat / shared_feat.size(0)   # [D, D]
        return (corr ** 2).mean()


class MASD(nn.Module):
    """Modality-Adaptive Semantic Disentanglement (MASD) and prompt construction."""

    def __init__(
        self,
        dim: int,
        tf,
        proj,
        norm,
        scale_factor,
    ):
        super().__init__()

        self.cond = FeatureConditionedDisentangler(
            dim, shared_scale=scale_factor, private_scale=scale_factor
        )

        self.proj = deepcopy(proj) # v2t

        self.attn_spec_rgb = deepcopy(tf)
        self.spec_rgb_ln = deepcopy(norm)
        self.attn_spec_ir = deepcopy(tf)
        self.spec_ir_ln = deepcopy(norm)
        self.attn_spec_tr = deepcopy(tf)
        self.spec_tr_ln = deepcopy(norm)

        self.attn_share = deepcopy(tf)
        self.share_ln = deepcopy(norm)

    def _pair_cos_loss(self, a: torch.Tensor, b: torch.Tensor):
        a = F.normalize(a, dim=-1)
        b = F.normalize(b, dim=-1)
        return 1.0 - (a * b).sum(dim=-1).mean()

    def _share_align_loss(self, rgb_share: torch.Tensor, ir_share: torch.Tensor, tr_share: torch.Tensor):
        loss_ri = self._pair_cos_loss(rgb_share, ir_share)
        loss_rt = self._pair_cos_loss(rgb_share, tr_share)
        loss_it = self._pair_cos_loss(ir_share, tr_share)
        return (loss_ri + loss_rt + loss_it) / 3.0

    def _spec_branch(self, g_spec, patches, attn, ln):
        x = torch.cat([g_spec.unsqueeze(1), patches], dim=1)  # (B,1+N,D)

        x = x.permute(1, 0, 2)
        x = attn(x)
        x = x.permute(1, 0, 2)
        x = ln(x)
        feat = x[:, 0, :]  # (B,D)
        return feat

    def forward(
        self,
        g_rgb,
        p_rgb,
        g_ir,
        p_ir,
        g_tr,
        p_tr,
        prompt_learner,
        text_encoder,
        modality_mask=None,
        open_test=None,
    ):
        if self.training:
            rgb_spec, rgb_share, rgb_loss = self.cond(g_rgb)
            ir_spec, ir_share, ir_loss = self.cond(g_ir)
            tr_spec, tr_share, tr_loss = self.cond(g_tr)

            decoup_loss = (rgb_loss + ir_loss + tr_loss) / 3.0
            share_align_loss = self._share_align_loss(rgb_share, ir_share, tr_share)
            total_decoup_loss = decoup_loss + share_align_loss

            spec_rgb = self._spec_branch(rgb_spec, p_rgb, self.attn_spec_rgb, self.spec_rgb_ln)
            spec_ir = self._spec_branch(ir_spec, p_ir, self.attn_spec_ir, self.spec_ir_ln)
            spec_tr = self._spec_branch(tr_spec, p_tr, self.attn_spec_tr, self.spec_tr_ln)

            p_all = torch.cat([p_rgb, p_ir, p_tr], dim=1)

            share = (rgb_share + ir_share + tr_share) / 3.0
            share_feat = self._spec_branch(
                share,
                p_all,
                self.attn_share,
                self.share_ln
            )

            spec_rgb_proj = spec_rgb @ self.proj
            spec_ir_proj = spec_ir  @ self.proj
            spec_tr_proj = spec_tr  @ self.proj
            share_feat_proj = share_feat @ self.proj

            prompts_inv, tok_inv = prompt_learner(share_feat_proj, "inv")
            prompts_rgb, tok_rgb = prompt_learner(spec_rgb_proj, "rgb")
            prompts_ir, tok_ir = prompt_learner(spec_ir_proj, "ir")
            prompts_tr, tok_tr = prompt_learner(spec_tr_proj, "tr")

            text_inv_feature = text_encoder(prompts_inv, tok_inv)
            text_rgb_feature = text_encoder(prompts_rgb, tok_rgb)
            text_ir_feature = text_encoder(prompts_ir, tok_ir)
            text_tr_feature = text_encoder(prompts_tr, tok_tr)

            text_features = [
                text_rgb_feature,
                text_ir_feature,
                text_tr_feature,
                text_inv_feature
            ]

            final_spec_feat_proj = [
                spec_rgb_proj,
                spec_ir_proj,
                spec_tr_proj,
                share_feat_proj
            ]

            final_spec_feat = [
                spec_rgb,
                spec_ir,
                spec_tr,
                share_feat
            ]

            return final_spec_feat_proj, final_spec_feat, text_features, total_decoup_loss
        else:
            if open_test is None:
                rgb_flag = modality_mask[:, 0].bool()
                ir_flag = modality_mask[:, 1].bool()
                tr_flag = modality_mask[:, 2].bool()

                rgb_share = ir_share = tr_share = None
                text_rgb_feature = text_ir_feature = text_tr_feature = None
                spec_rgb_proj = spec_ir_proj = spec_tr_proj = None
                spec_rgb = spec_ir = spec_tr = None

                if rgb_flag.any():
                    rgb_spec, rgb_share = self.cond.projector(g_rgb[rgb_flag])
                    spec_rgb = self._spec_branch(rgb_spec, p_rgb, self.attn_spec_rgb, self.spec_rgb_ln)
                    spec_rgb_proj = spec_rgb @ self.proj
                    prompts_rgb, tok_rgb = prompt_learner(spec_rgb_proj, "rgb")
                    text_rgb_feature = text_encoder(prompts_rgb, tok_rgb)
                if ir_flag.any():
                    ir_spec, ir_share = self.cond.projector(g_ir[ir_flag])
                    spec_ir = self._spec_branch(ir_spec, p_ir, self.attn_spec_ir, self.spec_ir_ln)
                    spec_ir_proj = spec_ir  @ self.proj
                    prompts_ir, tok_ir = prompt_learner(spec_ir_proj, "ir")
                    text_ir_feature = text_encoder(prompts_ir, tok_ir)
                if tr_flag.any():
                    tr_spec, tr_share = self.cond.projector(g_tr[tr_flag])
                    spec_tr = self._spec_branch(tr_spec, p_tr, self.attn_spec_tr, self.spec_tr_ln)
                    spec_tr_proj = spec_tr  @ self.proj
                    prompts_tr, tok_tr = prompt_learner(spec_tr_proj, "tr")
                    text_tr_feature = text_encoder(prompts_tr, tok_tr)

                p_all_list = []
                share_class =[]
                if rgb_flag.any():
                    p_all_list.append(p_rgb)
                    share_class.append(rgb_share)
                if ir_flag.any():
                    p_all_list.append(p_ir)
                    share_class.append(ir_share)
                if tr_flag.any():
                    p_all_list.append(p_tr)
                    share_class.append(tr_share)

                p_all = torch.cat(p_all_list, dim=1)
                share = sum(share_class)/len(share_class)
                share_feat = self._spec_branch(
                    share,
                    p_all,
                    self.attn_share,
                    self.share_ln
                )
                share_feat_proj = share_feat @ self.proj
                prompts_inv, tok_inv = prompt_learner(share_feat_proj, "inv")
                text_inv_feature = text_encoder(prompts_inv, tok_inv)

                text_features = [
                    text_rgb_feature,
                    text_ir_feature,
                    text_tr_feature,
                    text_inv_feature
                ]

                final_spec_feat_proj = [
                    spec_rgb_proj,
                    spec_ir_proj,
                    spec_tr_proj,
                    share_feat_proj
                ]

                final_spec_feat = [
                    spec_rgb,
                    spec_ir,
                    spec_tr,
                    share_feat
                ]

                return final_spec_feat_proj, final_spec_feat, text_features, None
            else:
                if modality_mask is None:
                    raise ValueError('modality_mask is required for open_test inference')
                modality_mask = modality_mask.to(device=g_rgb.device, dtype=torch.bool)
                batch_size = g_rgb.shape[0]
                if modality_mask.shape != (batch_size, 3):
                    raise ValueError(
                        'modality_mask must have shape ({}, 3), got {}'.format(
                            batch_size, tuple(modality_mask.shape)
                        )
                    )
                if torch.any(modality_mask.sum(dim=1) == 0):
                    raise ValueError('Each sample must retain at least one modality')

                rgb_spec, rgb_share = self.cond.projector(g_rgb)
                ir_spec, ir_share = self.cond.projector(g_ir)
                tr_spec, tr_share = self.cond.projector(g_tr)

                spec_rgb = self._spec_branch(rgb_spec, p_rgb, self.attn_spec_rgb, self.spec_rgb_ln)
                spec_ir = self._spec_branch(ir_spec, p_ir, self.attn_spec_ir, self.spec_ir_ln)
                spec_tr = self._spec_branch(tr_spec, p_tr, self.attn_spec_tr, self.spec_tr_ln)

                # The available modality set can differ inside one batch. Build
                # the shared branch per sample so missing-modality patches and
                # shared features never enter its aggregation.
                share_features = []
                for index, visible in enumerate(modality_mask):
                    available_patches = []
                    available_shared = []
                    if visible[0]:
                        available_patches.append(p_rgb[index:index + 1])
                        available_shared.append(rgb_share[index:index + 1])
                    if visible[1]:
                        available_patches.append(p_ir[index:index + 1])
                        available_shared.append(ir_share[index:index + 1])
                    if visible[2]:
                        available_patches.append(p_tr[index:index + 1])
                        available_shared.append(tr_share[index:index + 1])

                    p_all = torch.cat(available_patches, dim=1)
                    share = torch.stack(available_shared, dim=0).mean(dim=0)
                    share_features.append(
                        self._spec_branch(
                            share,
                            p_all,
                            self.attn_share,
                            self.share_ln,
                        )
                    )
                share_feat = torch.cat(share_features, dim=0)

                spec_rgb_proj = spec_rgb @ self.proj
                spec_ir_proj = spec_ir  @ self.proj
                spec_tr_proj = spec_tr  @ self.proj
                share_feat_proj = share_feat @ self.proj

                prompts_inv, tok_inv = prompt_learner(share_feat_proj, "inv")
                prompts_rgb, tok_rgb = prompt_learner(spec_rgb_proj, "rgb")
                prompts_ir, tok_ir = prompt_learner(spec_ir_proj, "ir")
                prompts_tr, tok_tr = prompt_learner(spec_tr_proj, "tr")

                text_inv_feature = text_encoder(prompts_inv, tok_inv)
                text_rgb_feature = text_encoder(prompts_rgb, tok_rgb)
                text_ir_feature = text_encoder(prompts_ir, tok_ir)
                text_tr_feature = text_encoder(prompts_tr, tok_tr)

                text_features = [
                    text_rgb_feature,
                    text_ir_feature,
                    text_tr_feature,
                    text_inv_feature
                ]

                final_spec_feat_proj = [
                    spec_rgb_proj,
                    spec_ir_proj,
                    spec_tr_proj,
                    share_feat_proj
                ]

                final_spec_feat = [
                    spec_rgb,
                    spec_ir,
                    spec_tr,
                    share_feat
                ]

                return final_spec_feat_proj, final_spec_feat, text_features, None
