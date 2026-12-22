# tools/eval_from_pkl.py
import pickle
from pathlib import Path
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader

CFG = "tools/cfgs/models/kitti/VirConv-L.yaml"
PKL = "/root/VirConv/output/cfgs/models/kitti/VirConv-L/default/eval/epoch_15/val/default/result.pkl" # 改成你的实际路径

cfg_from_yaml_file(CFG, cfg)

test_set, _, _ = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG,
    class_names=cfg.CLASS_NAMES,
    batch_size=1,
    dist=False,
    workers=0,
    logger=None,
    training=False
)

det_annos = pickle.load(open(PKL, "rb"))
result_str, result_dict = test_set.evaluation(
    det_annos, cfg.CLASS_NAMES,
    eval_metric=cfg.MODEL.POST_PROCESSING.EVAL_METRIC,
    output_path=None
)
print(result_str)
print(result_dict)