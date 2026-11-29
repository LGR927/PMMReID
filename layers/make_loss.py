# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""
import torch
from torch.nn import functional as F

from .softmax_loss import CrossEntropyLabelSmooth
from .triplet_loss import TripletLoss


def make_loss(cfg, num_classes):
    if cfg.DATALOADER.SAMPLER != "softmax_triplet":
        raise ValueError("PMMReID training requires the softmax_triplet sampler.")

    # Match the original CPU RNG position after initializing the unused center loss.
    torch.randn(num_classes, 2048)
    margin = None if cfg.MODEL.NO_MARGIN else cfg.SOLVER.MARGIN
    triplet = TripletLoss(margin)
    xent = CrossEntropyLabelSmooth(num_classes=num_classes)

    def loss_func(score, feat, target, sg_vib_kl_terms, image_feat_list, text, centers):
        if isinstance(score, list):
            id_loss = [xent(scor, target) for scor in score[1:]]
            id_loss = sum(id_loss) / len(id_loss)
            id_loss = 0.5 * id_loss + 0.5 * xent(score[0], target)
        else:
            id_loss = xent(score, target)

        if isinstance(feat, list):
            triplet_loss = [triplet(feats, target) for feats in feat[1:]]
            triplet_loss = sum(triplet_loss) / len(triplet_loss)
            triplet_loss = 0.5 * triplet_loss + 0.5 * triplet(feat[0], target)
        else:
            triplet_loss = triplet(feat, target)

        i2t_loss= []
        batch_size= image_feat_list[0].shape[0]
        labels = torch.arange(batch_size, device='cuda')
        for img,text in zip(image_feat_list,text):
            img = F.normalize(img, dim=-1)
            text = F.normalize(text, dim=-1)
            logits_i2t = img @ text.t()
            logits_t2i = text @ img.t()
            loss_modality = 0.5 * (F.cross_entropy(logits_i2t, labels) + F.cross_entropy(logits_t2i, labels))
            i2t_loss.append(loss_modality)
        i2t_loss = sum(i2t_loss)/len(i2t_loss)

        # SG-VIB semantic preservation uses identity prediction against the text prototypes.
        sg_vib_prototype_loss = []
        targets = [target, target + num_classes, target + num_classes * 2, target]
        for img,text,t in zip(image_feat_list,centers,targets):
            img = F.normalize(img, dim=-1)
            text = F.normalize(text, dim=-1)
            logits_i2t = img @ text.t()
            sg_vib_prototype_loss.append(F.cross_entropy(logits_i2t, t))
        sg_vib_prototype_loss = sum(sg_vib_prototype_loss)/len(sg_vib_prototype_loss)

        # The legacy reduction used as many KL terms as there were enhanced identity heads.
        num_kl_terms = 4 if cfg.MODEL.DIRECT else 2
        weighted_kl_terms = [
            cfg.MODEL.vib_beta * kl_term
            for kl_term in sg_vib_kl_terms[:num_kl_terms]
        ]
        sg_vib_kl_loss = sum(weighted_kl_terms) / len(weighted_kl_terms)

        return (
            cfg.MODEL.ID_LOSS_WEIGHT * id_loss
            + cfg.MODEL.TRIPLET_LOSS_WEIGHT * triplet_loss
            + i2t_loss * cfg.MODEL.i2t_loss
            + sg_vib_kl_loss
            + sg_vib_prototype_loss
        )

    return loss_func
