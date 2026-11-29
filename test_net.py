import os
import logging
from config import cfg
import argparse
from data import make_dataloader
from modeling import make_model
from engine.processor import (
    do_fixed_missing_inference,
    do_full_modality_inference,
    do_samplewise_missing_inference,
)
from utils.logger import setup_logger


def validate_missing_ratios(parser, name, ratios):
    for ratio in ratios:
        if not 0.0 <= ratio <= 1.0:
            parser.error('{} values must be in [0, 1], got {}'.format(name, ratio))


def run_samplewise_missing_sweep(cfg, model, query_ratios, gallery_ratios):
    """Run the original sweep over matching query and gallery ratios."""
    logger = logging.getLogger("PMMReID.test")
    results = []

    for query_ratio in query_ratios:
        for gallery_ratio in gallery_ratios:
            if query_ratio != gallery_ratio:
                continue
            cfg.defrost()
            cfg.TEST.QUERY_MISSING_RATIO = query_ratio
            cfg.TEST.GALLERY_MISSING_RATIO = gallery_ratio
            cfg.freeze()

            _, val_loader, num_query, _, _, _ = make_dataloader(cfg)
            metrics = do_samplewise_missing_inference(cfg, model, val_loader, num_query)
            results.append((query_ratio, gallery_ratio, metrics))

    logger.info("\n" + "=" * 104)
    logger.info("Sample-wise query/gallery missing-ratio summary")
    logger.info("%10s | %10s | %10s | %10s | %8s | %8s | %8s | %8s",
                "Q target", "G target", "Q actual", "G actual", "mAP", "R-1", "R-5", "R-10")
    logger.info("-" * 104)
    for query_ratio, gallery_ratio, metrics in results:
        logger.info(
            "%9.1f%% | %9.1f%% | %9.1f%% | %9.1f%% | %7.1f%% | %7.1f%% | %7.1f%% | %7.1f%%",
            query_ratio * 100,
            gallery_ratio * 100,
            metrics['query_affected'] * 100,
            metrics['gallery_affected'] * 100,
            metrics['mAP'] * 100,
            metrics['rank1'] * 100,
            metrics['rank5'] * 100,
            metrics['rank10'] * 100,
        )
    logger.info("=" * 104)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PMMReID evaluation")
    parser.add_argument(
        "--config_file", default="configs/RGBNT201/DeMo.yml", help="path to config file", type=str
    )
    parser.add_argument(
        "--protocol", choices=("full", "global", "camera", "samplewise"), default="samplewise",
        help="choose a complete or missing-modality evaluation protocol",
    )
    parser.add_argument(
        "--query_missing_ratios", nargs="+", type=float, default=[0.25, 0.5, 0.75],
        help="sample-wise query ratios; only ratios present in both lists are evaluated",
    )
    parser.add_argument(
        "--gallery_missing_ratios", nargs="+", type=float, default=[0.25, 0.5, 0.75],
        help="sample-wise gallery ratios; only ratios present in both lists are evaluated",
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)

    args = parser.parse_args()
    if args.protocol == "samplewise":
        validate_missing_ratios(parser, "query missing ratio", args.query_missing_ratios)
        validate_missing_ratios(parser, "gallery missing ratio", args.gallery_missing_ratios)
        if not set(args.query_missing_ratios).intersection(args.gallery_missing_ratios):
            parser.error("the sample-wise sweep requires at least one matching query/gallery ratio")

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    opts = args.opts[1:] if args.opts[:1] == ["--"] else args.opts
    cfg.merge_from_list(opts)
    cfg.freeze()
    if args.protocol == "camera" and cfg.DATASETS.NAMES not in ("RGBNT100", "MSVR310"):
        parser.error("the paper's camera-wise protocol is defined for RGBNT100 and MSVR310")
    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("PMMReID.test", output_dir, if_train=False)
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    _, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)

    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num)
    model.eval()
    model.load_param(cfg.TEST.WEIGHT)
    if args.protocol == "full":
        do_full_modality_inference(cfg, model, val_loader, num_query)
    elif args.protocol in ("global", "camera"):
        do_fixed_missing_inference(cfg, model, val_loader, num_query, args.protocol)
    else:
        run_samplewise_missing_sweep(
            cfg,
            model,
            args.query_missing_ratios,
            args.gallery_missing_ratios,
        )
