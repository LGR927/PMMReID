import torch
import numpy as np
from tabulate import tabulate
import torch.nn.functional as F


def eval_func_msrv(distmat, q_pids, g_pids, q_sceneids, g_sceneids, max_rank=50):
    """Exclude gallery images of the same vehicle in the query scene."""
    num_q, num_g = distmat.shape
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))
    indices = np.argsort(distmat, axis=1)

    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    # compute cmc curve for each query
    all_cmc = []
    all_AP = []
    num_valid_q = 0.  # number of valid query
    for q_idx in range(num_q):
        q_pid = q_pids[q_idx]
        q_sceneid = q_sceneids[q_idx]
        order = indices[q_idx]
        remove = (g_pids[order] == q_pid) & (g_sceneids[order] == q_sceneid)
        keep = np.invert(remove)

        # compute cmc curve
        # binary vector, positions with value 1 are correct matches
        orig_cmc = matches[q_idx][keep]
        if not np.any(orig_cmc):
            # this condition is true when query identity does not appear in gallery
            continue

        cmc = orig_cmc.cumsum()
        cmc[cmc > 1] = 1

        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.

        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        num_rel = orig_cmc.sum()
        tmp_cmc = orig_cmc.cumsum()
        tmp_cmc = [x / (i + 1.) for i, x in enumerate(tmp_cmc)]
        tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)

    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)

    return all_cmc, mAP


def eval_func(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    """Evaluation with market1501 metric
        Key: for each query identity, its gallery images from the same camera view are discarded.
        """
    num_q, num_g = distmat.shape
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))
    indices = np.argsort(distmat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)
    # compute cmc curve for each query
    all_cmc = []
    all_AP = []
    num_valid_q = 0.  # number of valid query
    for q_idx in range(num_q):
        # get query pid and camid
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        # remove gallery samples that have the same pid and camid with query
        order = indices[q_idx]  # select one row
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)

        # compute cmc curve
        # binary vector, positions with value 1 are correct matches
        orig_cmc = matches[q_idx][keep]
        if not np.any(orig_cmc):
            # this condition is true when query identity does not appear in gallery
            continue

        cmc = orig_cmc.cumsum()
        cmc[cmc > 1] = 1

        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.

        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        num_rel = orig_cmc.sum()
        tmp_cmc = orig_cmc.cumsum()
        y = np.arange(1, tmp_cmc.shape[0] + 1) * 1.0
        tmp_cmc = tmp_cmc / y
        tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)

    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)

    return all_cmc, mAP


def _replace_values(values, mask, replacement):
    return values * (~mask) + mask * replacement


def _branch_cosine_distances(query_features, gallery_features):
    query_features = query_features.transpose(1, 0)
    gallery_features = gallery_features.transpose(1, 0)
    return 1 - torch.matmul(query_features, gallery_features.transpose(2, 1))


def _masked_mean(distances, mask):
    valid_distances = distances * mask
    valid_counts = mask.sum(0)
    valid_counts = valid_counts + (valid_counts == 0)
    return valid_distances.sum(0) / valid_counts


class Modality_R1_mAP_eval:
    """Evaluate retrieval with camera-based gallery filtering."""

    def __init__(self, num_query, feat_norm=True):
        self.num_query = num_query
        self.feat_norm = feat_norm
        self.batch_size_pairwise_dist_matrix = 500
        self.use_gpu = True

    def reset(self):
        self.feats = []
        self.pids = []
        self.camids = []
        self.mask = []

    def update(self, output):
        feat, pid, camid, _, mask = output
        self.feats.append(feat.cpu())
        self.pids.extend(np.asarray(pid))
        self.camids.extend(np.asarray(camid))
        self.mask.append(mask.cpu())

    def compute(self, logger):
        feats = torch.cat(self.feats, dim=0)
        mask = torch.cat(self.mask, dim=0)
        qf, gf = feats[:self.num_query], feats[self.num_query:]
        q_visibility, g_visibility = mask[:self.num_query], mask[self.num_query:]
        q_pids = np.asarray(self.pids[:self.num_query])
        g_pids = np.asarray(self.pids[self.num_query:])
        q_camids = np.asarray(self.camids[:self.num_query])
        g_camids = np.asarray(self.camids[self.num_query:])

        if self.feat_norm:
            logger.info("The test feature is normalized")
            qf = F.normalize(qf, p=2, dim=-1)
            gf = F.normalize(gf, p=2, dim=-1)

        logger.info('Computing distance matrix with metric=cosine ...')
        distmat, branch_distmat = self._pairwise_distances(qf, gf, q_visibility, g_visibility)
        cmc, mAP = eval_func(distmat.numpy(), q_pids, g_pids, q_camids, g_camids)

        logger.info('** Results **')
        logger.info('mAP: {:.1%}'.format(mAP))
        logger.info('CMC curve')
        for rank in (1, 5, 10):
            logger.info('Rank-{:<3}: {:.1%}'.format(rank, cmc[rank - 1]))
        self._log_branch_metrics(logger, branch_distmat.numpy(), q_pids, g_pids, q_camids, g_camids)
        return cmc, mAP

    def _pairwise_distances(self, qf, gf, query_visibility, gallery_visibility):
        gallery_chunks = torch.split(gf, self.batch_size_pairwise_dist_matrix)
        visibility_chunks = torch.split(gallery_visibility, self.batch_size_pairwise_dist_matrix)

        if self.use_gpu:
            qf = qf.cuda()
            query_visibility = query_visibility.cuda()
        query_visibility = query_visibility.t()

        pairwise_chunks = []
        branch_chunks = []
        for gallery, visibility in zip(gallery_chunks, visibility_chunks):
            if self.use_gpu:
                gallery = gallery.cuda()
                visibility = visibility.cuda()
            branch_distances = _branch_cosine_distances(qf, gallery)
            assert query_visibility.dtype is torch.bool and visibility.dtype is torch.bool
            valid_pairs = query_visibility.unsqueeze(2) * visibility.t().unsqueeze(1)

            pairwise_chunks.append(_masked_mean(branch_distances, valid_pairs).cpu())
            branch_chunks.append(_replace_values(branch_distances, ~valid_pairs, -1).cpu())

        pairwise_distances = torch.cat(pairwise_chunks, dim=1)
        branch_distances = torch.cat(branch_chunks, dim=2)
        max_value = branch_distances.max() + 1
        pairwise_distances = _replace_values(pairwise_distances, pairwise_distances == -1, max_value)
        branch_distances = _replace_values(branch_distances, branch_distances == -1, max_value)
        return pairwise_distances, branch_distances

    def _log_branch_metrics(self, logger, branch_distances, q_pids, g_pids, q_camids, g_camids):
        logger.info('Parts embeddings individual rankings :')
        table = []
        for title, distances in zip(('share', 'rgb', 'ir', 'tr'), branch_distances):
            cmc, mAP = eval_func(distances, q_pids, g_pids, q_camids, g_camids)
            table.append([title, mAP, cmc[0], cmc[4], cmc[9]])

        headers = ["embed", "mAP", "R-1", "R-5", "R-10"]
        logger.info(tabulate(table, headers, tablefmt="fancy_grid", floatfmt=".3f"))


class Modality_R1_mAP:
    """Evaluate MSVR310 retrieval with scene-based gallery filtering."""

    def __init__(self, num_query, feat_norm='yes'):
        self.num_query = num_query
        self.feat_norm = feat_norm

    def reset(self):
        self.feats = []
        self.pids = []
        self.sceneids = []
        self.mask = []

    def update(self, output):
        feat, pid, _, sceneid, mask = output
        self.feats.append(feat)
        self.pids.extend(np.asarray(pid))
        self.sceneids.extend(np.asarray(sceneid.cpu()))
        self.mask.append(mask)

    def compute(self, _logger):
        feats = torch.cat(self.feats, dim=0)
        mask = torch.cat(self.mask, dim=0)

        if self.feat_norm == 'yes':
            print("The test feature is normalized")
            feats = F.normalize(feats, dim=1, p=2)

        qf, gf = feats[:self.num_query], feats[self.num_query:]
        q_pids = np.asarray(self.pids[:self.num_query])
        g_pids = np.asarray(self.pids[self.num_query:])
        q_sceneids = np.asarray(self.sceneids[:self.num_query])
        g_sceneids = np.asarray(self.sceneids[self.num_query:])
        query_visibility = mask[:self.num_query].t()
        gallery_visibility = mask[self.num_query:].t()

        branch_distances = _branch_cosine_distances(qf, gf)
        valid_pairs = query_visibility.unsqueeze(2) * gallery_visibility.unsqueeze(1)
        pairwise_distances = _masked_mean(branch_distances, valid_pairs).cpu().numpy()
        return eval_func_msrv(pairwise_distances, q_pids, g_pids, q_sceneids, g_sceneids)
