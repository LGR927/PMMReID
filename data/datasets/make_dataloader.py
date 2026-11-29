import math
import random

import torch
import torch.distributed as dist
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .bases import ImageDataset
from .sampler import RandomIdentitySampler
from .msvr310 import MSVR310
from .RGBNT201 import RGBNT201
from .RGBNT100 import RGBNT100
from .sampler_ddp import RandomIdentitySampler_DDP
from .market1501_to_RGBNT201 import market_to_RGBNT201

__factory = {
    'RGBNT201': RGBNT201,
    'RGBNT100': RGBNT100,
    'MSVR310': MSVR310,
    'Market1501-MM': market_to_RGBNT201,
}
""" Random Erasing (Cutout)

Originally inspired by impl at https://github.com/zhunzhong07/Random-Erasing, Apache 2.0
Copyright Zhun Zhong & Liang Zheng

Hacked together by / Copyright 2019, Ross Wightman
"""


class RandomErasing:
    """Erase one randomly selected rectangle with per-pixel CPU noise."""

    def __init__(self, probability):
        self.probability = probability
        self.log_aspect_ratio = (math.log(0.3), math.log(1 / 0.3))

    def __call__(self, image):
        if random.random() > self.probability:
            return image

        channels, height, width = image.shape
        area = height * width
        for _ in range(10):
            target_area = random.uniform(0.02, 1 / 3) * area
            aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
            erase_height = int(round(math.sqrt(target_area * aspect_ratio)))
            erase_width = int(round(math.sqrt(target_area / aspect_ratio)))
            if erase_width < width and erase_height < height:
                top = random.randint(0, height - erase_height)
                left = random.randint(0, width - erase_width)
                noise = torch.empty((channels, erase_height, erase_width), dtype=image.dtype, device='cpu').normal_()
                image[:, top:top + erase_height, left:left + erase_width] = noise
                break

        return image


def _stack_modalities(images):
    return {
        modality: torch.stack(samples, dim=0)
        for modality, samples in zip(('RGB', 'NI', 'TI'), zip(*images))
    }


def train_collate_fn(batch):
    images, pids, camids, _ = zip(*batch)
    return (
        _stack_modalities(images),
        torch.tensor(pids, dtype=torch.int64),
        torch.tensor(camids, dtype=torch.int64),
    )


def val_collate_fn(batch):
    images, pids, camids, viewids, modality_masks = zip(*batch)
    images = _stack_modalities(images)
    images['modality_mask'] = torch.stack(modality_masks, dim=0).bool()
    return images, pids, torch.tensor(camids, dtype=torch.int64), torch.tensor(viewids, dtype=torch.int64)


def build_missing_masks(num_samples, ratio, pattern='random', seed=0):
    """Build deterministic non-empty [RGB, NI, TI] visibility masks.

    ``ratio`` is the proportion of samples affected by missing modalities, not
    the proportion of individual modality entries set to zero. Each affected
    sample keeps at least one modality.
    """
    ratio = float(ratio)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError('missing ratio must be in [0, 1], got {}'.format(ratio))
    if pattern not in ('random', 'one', 'two'):
        raise ValueError("missing pattern must be 'random', 'one', or 'two'")

    masks = torch.ones((num_samples, 3), dtype=torch.bool)
    missing_count = int(num_samples * ratio)
    if missing_count == 0:
        return masks

    rng = random.Random(int(seed))
    affected_indices = rng.sample(range(num_samples), missing_count)
    one_missing = ([0, 1, 1], [1, 0, 1], [1, 1, 0])
    two_missing = ([1, 0, 0], [0, 1, 0], [0, 0, 1])
    if pattern == 'one':
        choices = one_missing
    elif pattern == 'two':
        choices = two_missing
    else:
        choices = one_missing + two_missing

    for index in affected_indices:
        masks[index] = torch.tensor(rng.choice(choices), dtype=torch.bool)
    return masks


def build_query_gallery_missing_masks(
        num_query, num_gallery, query_ratio, gallery_ratio, pattern='random', seed=0):
    """Create independent query and gallery masks for test-time evaluation."""
    query_masks = build_missing_masks(num_query, query_ratio, pattern, seed)
    gallery_masks = build_missing_masks(num_gallery, gallery_ratio, pattern, seed + 1)
    return query_masks, gallery_masks


def make_dataloader(cfg):
    train_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
        T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
        T.Pad(cfg.INPUT.PADDING),
        T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        RandomErasing(probability=cfg.INPUT.RE_PROB),
    ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS

    dataset = __factory[cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR)

    train_set = ImageDataset(dataset.train, train_transforms)
    num_classes = dataset.num_train_pids
    cam_num = dataset.num_train_cams
    view_num = dataset.num_train_vids

    if 'triplet' in cfg.DATALOADER.SAMPLER:
        if cfg.MODEL.DIST_TRAIN:
            print('DIST_TRAIN START')
            mini_batch_size = cfg.SOLVER.IMS_PER_BATCH // dist.get_world_size()
            data_sampler = RandomIdentitySampler_DDP(dataset.train, cfg.SOLVER.IMS_PER_BATCH,
                                                     cfg.DATALOADER.NUM_INSTANCE)
            batch_sampler = torch.utils.data.sampler.BatchSampler(data_sampler, mini_batch_size, True)
            train_loader = torch.utils.data.DataLoader(
                train_set,
                num_workers=num_workers,
                batch_sampler=batch_sampler,
                collate_fn=train_collate_fn,
                pin_memory=True,
            )
        else:
            train_loader = DataLoader(
                train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH,
                sampler=RandomIdentitySampler(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE),
                num_workers=num_workers, collate_fn=train_collate_fn,
            )
    elif cfg.DATALOADER.SAMPLER == 'softmax':
        print('using softmax sampler')
        train_loader = DataLoader(
            train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH, num_workers=num_workers,
            collate_fn=train_collate_fn
        )
    else:
        print('unsupported sampler! expected softmax or triplet but got {}'.format(cfg.SAMPLER))
    query_masks, gallery_masks = build_query_gallery_missing_masks(
        len(dataset.query),
        len(dataset.gallery),
        cfg.TEST.QUERY_MISSING_RATIO,
        cfg.TEST.GALLERY_MISSING_RATIO,
        cfg.TEST.MISSING_PATTERN,
        cfg.TEST.MISSING_SEED,
    )
    val_masks = torch.cat((query_masks, gallery_masks), dim=0)
    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms, val_masks)

    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )
    return train_loader, val_loader, len(dataset.query), num_classes, cam_num, view_num
