import logging
import os
import time
import torch
import torch.nn as nn
from utils.meter import AverageMeter
from utils.metrics import Modality_R1_mAP, Modality_R1_mAP_eval
from torch.cuda import amp
import torch.distributed as dist


def make_evaluator(cfg, num_query):
    evaluator_cls = Modality_R1_mAP if cfg.DATASETS.NAMES == "MSVR310" else Modality_R1_mAP_eval
    return evaluator_cls(num_query, feat_norm=cfg.TEST.FEAT_NORM)


def do_train(cfg,
             model,
             train_loader,
             val_loader,
             optimizer,
             scheduler,
             loss_fn,
             num_query, local_rank):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS
    logging.getLogger().setLevel(logging.INFO)
    logger = logging.getLogger("PMMReID.train")
    logger.info('start training')
    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank],
                                                              find_unused_parameters=True)


    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    evaluator = make_evaluator(cfg, num_query)
    scaler = amp.GradScaler()
    # train
    best_index = {'mAP': 0, "Rank-1": 0, 'Rank-5': 0, 'Rank-10': 0}
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        scheduler.step(epoch)
        model.train()
        for n_iter, (img, vid, target_cam) in enumerate(train_loader):
            optimizer.zero_grad()
            img = {'RGB': img['RGB'].to(device),
                   'NI': img['NI'].to(device),
                   'TI': img['TI'].to(device)}
            target = vid.to(device)
            target_cam = target_cam.to(device)
            with amp.autocast(enabled=True):
                (
                    ori_score, ori, text, image_feat_list, centers,
                    sg_vib_kl_terms, masd_loss,
                ) = model(img, label=target, cam_label=target_cam)

                loss = loss_fn(
                    score=ori_score,
                    feat=ori,
                    target=target,
                    sg_vib_kl_terms=sg_vib_kl_terms,
                    image_feat_list=image_feat_list,
                    text=text,
                    centers=centers,
                ) + masd_loss * cfg.MODEL.decoup_loss


            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if isinstance(ori_score, list):
                acc = (ori_score[0].max(1)[1] == target).float().mean()
            else:
                acc = (ori_score.max(1)[1] == target).float().mean()

            loss_meter.update(loss.item(), img['RGB'].shape[0])
            acc_meter.update(acc, 1)

            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader),
                                    loss_meter.avg, acc_meter.avg, scheduler._get_lr(epoch)[0]))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        if cfg.MODEL.DIST_TRAIN:
            pass
        else:
            logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                        .format(epoch, time_per_batch, train_loader.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(model.state_dict(),
                               os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
            else:
                torch.save(model.state_dict(),
                           os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '.pth'))

        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    evaluate_full_modality(model, val_loader, device, evaluator, logger, epoch)
            else:
                mAP, cmc = evaluate_full_modality(model, val_loader, device, evaluator, logger, epoch)
                if mAP + cmc[0] >= best_index['mAP'] + best_index['Rank-1']:
                    best_index['mAP'] = mAP
                    best_index['Rank-1'] = cmc[0]
                    best_index['Rank-5'] = cmc[4]
                    best_index['Rank-10'] = cmc[9]
                    torch.save(model.state_dict(),
                               os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + 'best.pth'))
                logger.info("~" * 50)
                logger.info("Best mAP: {:.1%}".format(best_index['mAP']))
                logger.info("Best Rank-1: {:.1%}".format(best_index['Rank-1']))
                logger.info("Best Rank-5: {:.1%}".format(best_index['Rank-5']))
                logger.info("Best Rank-10: {:.1%}".format(best_index['Rank-10']))
                logger.info("~" * 50)


def get_modality_mask(scene_type, scene_id=None, cam_id=None):
    """Return the availability mask in RGB, NI, TI order."""

    if scene_type == 'global':
        global_map = {
            0: [0, 1, 1],
            1: [1, 0, 1],
            2: [1, 1, 0],

            3: [0, 0, 1],  # only TR
            4: [0, 1, 0],  # only IR
            5: [1, 0, 0],  # only RGB

            6: [1, 1, 1],  # full
        }

        if scene_id not in global_map:
            raise ValueError(f"Invalid global scene_id: {scene_id}")

        return global_map[scene_id]

    elif scene_type == 'camera':
        camera_map = {
            0: [1, 0, 0],
            1: [0, 1, 0],
            2: [0, 0, 1],

            3: [0, 1, 1],
            4: [1, 0, 1],
            5: [1, 1, 0],

            6: [1, 1, 1],
            7: [1, 1, 1],
        }

        if cam_id not in camera_map:
            raise ValueError(f"Invalid cam_id: {cam_id}")

        return camera_map[cam_id]

    else:
        raise ValueError("scene_type must be 'global' or 'camera'")

def build_global_batch_mask(batch_size, scene_id, device):
    mask = get_modality_mask('global', scene_id=scene_id)
    mask = torch.tensor(mask, dtype=torch.float32, device=device)  # (3,)
    mask = mask.unsqueeze(0).repeat(batch_size, 1)  # (B,3)
    return mask


def build_camera_batch_mask(camids, device):
    masks = [get_modality_mask('camera', cam_id=int(c)) for c in camids]
    return torch.tensor(masks, dtype=torch.float32, device=device)  # (B,3)


def build_batch_mask(scene_type, camids, device, scene_id=None):
    if scene_type == 'global':
        return build_global_batch_mask(len(camids), scene_id, device)
    elif scene_type == 'camera':
        return build_camera_batch_mask(camids, device)
    else:
        raise ValueError("Invalid scene_type")

def mask_to_string(mask):
    """
    mask: [r,i,t]
    return: 'rgb_1_ir_0_tr_1'
    """
    return f"rgb_{mask[0]}_ir_{mask[1]}_tr_{mask[2]}"


def describe_global_scene(scene_id):
    mask = get_modality_mask('global', scene_id=scene_id)
    return f"[GLOBAL] {mask_to_string(mask)}"


def do_fixed_missing_inference(cfg, model, val_loader, num_query, protocol):
    device = "cuda"
    logger = logging.getLogger("PMMReID.test")

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    model.to(device)
    model.eval()

    global_scenes = range(6) if protocol == "global" else ()

    results = []
    evaluator = make_evaluator(cfg, num_query)
    logger.info("\n" + "="*80)
    logger.info("FIXED MISSING-MODALITY EVALUATION")
    logger.info("="*80)

    # 1️⃣ Global Missing
    for g_scene in global_scenes:

        desc = describe_global_scene(g_scene)
        logger.info(f"\n{'-'*60}")
        logger.info(f"Testing Scene: {desc}")
        logger.info(f"{'-'*60}")

        evaluator.reset()

        for img, pid, camids, scene_ids in val_loader:
            with torch.no_grad():


                batch_mask = build_batch_mask(
                    scene_type='global',
                    camids=camids,
                    scene_id=g_scene,
                    device=device
                )

                img = {
                    'RGB': img['RGB'].to(device),
                    'NI':  img['NI'].to(device),
                    'TI':  img['TI'].to(device)
                }

                feat, mask = model(
                    img,
                    cam_label=camids.to(device),
                    modality_mask=batch_mask
                )

                evaluator.update((feat, pid, camids, scene_ids, mask))

        cmc, mAP = evaluator.compute(logger)

        logger.info(f"Result -> mAP: {mAP:.1%}, Rank-1: {cmc[0]:.1%}")

        results.append({
            'type': 'global',
            'id': g_scene,
            'desc': desc,
            'mask': get_modality_mask('global', scene_id=g_scene),
            'mAP': mAP,
            'rank1': cmc[0]
        })

    if protocol == "camera":
        # 2️⃣ Camera Missing
        logger.info(f"\n{'='*60}")
        logger.info("Testing Camera-Aware Missing Modality Setting")
        logger.info(f"{'='*60}")

        evaluator.reset()

        for img, pid, camids, scene_ids in val_loader:
            with torch.no_grad():


                batch_mask = build_batch_mask(
                    scene_type='camera',
                    camids=camids,   # (B,)
                    device=device
                )

                img = {
                    'RGB': img['RGB'].to(device),
                    'NI':  img['NI'].to(device),
                    'TI':  img['TI'].to(device)
                }

                feat, mask = model(
                    img,
                    cam_label=camids.to(device),
                    open_test=True,
                    modality_mask=batch_mask
                )

                evaluator.update((feat, pid, camids, scene_ids, mask))


        cmc, mAP = evaluator.compute(logger)

        logger.info(f"\nFinal Result (Camera-Aware Missing):")
        logger.info(f"mAP: {mAP:.1%}")
        logger.info(f"Rank-1: {cmc[0]:.1%}")

        results.append({
                'type': 'camera',
                'id': '',
                'desc': 'camera modality missing',
                'mask': '',
                'mAP': mAP,
                'rank1': cmc[0]
            })


    logger.info("\n" + "="*80)
    logger.info("SUMMARY OF MISSING-MODALITY SCENARIOS")
    logger.info("="*80)


    results_sorted = sorted(results, key=lambda x: x['mAP'], reverse=True)

    header = f"{'Scene':40s} | {'mAP':>8s} | {'Rank-1':>8s}"
    logger.info(header)
    logger.info("-"*80)

    for r in results_sorted:
        line = f"{r['desc']:40s} | {r['mAP']*100:7.1f}% | {r['rank1']*100:7.1f}%"
        logger.info(line)

    logger.info("="*80)


    avg_map = sum([r['mAP'] for r in results]) / len(results)
    avg_rank1 = sum([r['rank1'] for r in results]) / len(results)

    logger.info(f"\nAverage mAP: {avg_map:.1%}")
    logger.info(f"Average Rank-1: {avg_rank1:.1%}")
    logger.info("="*80)

    return results


def do_full_modality_inference(cfg, model, val_loader, num_query):
    """Use the same all-visible protocol as training validation."""
    device = "cuda"
    logger = logging.getLogger("PMMReID.test")
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model.to(device)
    evaluator = make_evaluator(cfg, num_query)
    return evaluate_full_modality(model, val_loader, device, evaluator, logger)


def do_samplewise_missing_inference(cfg, model, val_loader, num_query):
    """Evaluate independent sample-wise missing modalities for query/gallery.

    ``val_loader`` must come from ``make_dataloader`` with its test-time
    modality masks enabled. The first ``num_query`` samples are query samples;
    the remaining samples are gallery samples.
    """
    device = "cuda"
    logger = logging.getLogger("PMMReID.test")

    evaluator = make_evaluator(cfg, num_query)
    evaluator.reset()

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model.to(device)
    model.eval()

    logger.info("~" * 50)
    logger.info(
        "Sample-wise test missing protocol: query ratio %.3f, gallery ratio %.3f, "
        "pattern %s, seed %d",
        cfg.TEST.QUERY_MISSING_RATIO,
        cfg.TEST.GALLERY_MISSING_RATIO,
        cfg.TEST.MISSING_PATTERN,
        cfg.TEST.MISSING_SEED,
    )
    logger.info("~" * 50)

    visibility_masks = []
    for img, pid, camids, scene_ids in val_loader:
        if 'modality_mask' not in img:
            raise ValueError(
                'val_loader has no modality_mask. Build it with make_dataloader(cfg).'
            )

        with torch.no_grad():
            modality_mask = img['modality_mask'].to(device=device, dtype=torch.bool)
            if torch.any(modality_mask.sum(dim=1) == 0):
                raise ValueError('Every test sample must retain at least one modality.')

            image = {
                'RGB': img['RGB'].to(device),
                'NI': img['NI'].to(device),
                'TI': img['TI'].to(device),
            }
            feat, feature_mask = model(
                image,
                cam_label=camids.to(device),
                modality_mask=modality_mask,
                open_test=True,
            )

            evaluator.update((feat, pid, camids, scene_ids, feature_mask))
            visibility_masks.append(modality_mask.cpu())

    cmc, mAP = evaluator.compute(logger)
    visibility_masks = torch.cat(visibility_masks, dim=0)
    query_visibility = visibility_masks[:num_query]
    gallery_visibility = visibility_masks[num_query:]
    query_affected = (query_visibility.sum(dim=1) < 3).float().mean().item()
    gallery_affected = (gallery_visibility.sum(dim=1) < 3).float().mean().item()

    rank5 = cmc[4] if len(cmc) >= 5 else float('nan')
    rank10 = cmc[9] if len(cmc) >= 10 else float('nan')
    logger.info(
        "Observed affected samples: query %.1f%%, gallery %.1f%%",
        query_affected * 100,
        gallery_affected * 100,
    )
    logger.info(
        "Sample-wise missing result: mAP %.1f%%, Rank-1 %.1f%%, Rank-5 %.1f%%, Rank-10 %.1f%%",
        mAP * 100,
        cmc[0] * 100,
        rank5 * 100,
        rank10 * 100,
    )
    return {
        'mAP': mAP,
        'rank1': cmc[0],
        'rank5': rank5,
        'rank10': rank10,
        'query_affected': query_affected,
        'gallery_affected': gallery_affected,
    }


def evaluate_full_modality(model, val_loader, device, evaluator, logger, epoch=None):
    evaluator.reset()
    model.eval()
    for img, pid, camids, scene_ids in val_loader:
        with torch.no_grad():
            img = {'RGB': img['RGB'].to(device),
                   'NI': img['NI'].to(device),
                   'TI': img['TI'].to(device)}
            batch_mask = build_batch_mask(
                    scene_type='global',
                    camids=camids,
                    scene_id=6,
                    device=device
                )
            feat,mask = model(img, cam_label=camids.to(device),modality_mask=batch_mask)
            evaluator.update((feat, pid, camids, scene_ids, mask))
    cmc, mAP = evaluator.compute(logger)
    if epoch is None:
        logger.info("Full-modality test results")
    else:
        logger.info("Full-modality validation results for epoch %d", epoch)
    logger.info("mAP: {:.1%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
    logger.info("~" * 50)
    torch.cuda.empty_cache()
    return mAP, cmc
