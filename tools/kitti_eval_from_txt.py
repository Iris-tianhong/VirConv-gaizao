from pathlib import Path
from pcdet.datasets.kitti.kitti_object_eval_python import kitti_common
from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval

GT_LABEL_DIR = Path("/root/autodl-tmp/kitti/training/label_2")   # KITTI val 的 GT 标签目录(通常是这个)
DT_LABEL_DIR = Path("/root/VirConv/output/cfgs/models/kitti/VirConv-L/default/eval/epoch_15/val/default/final_result/data")  # 改成你实际的 final_result/data
CLASS_NAMES = ["Car"]

gt_annos = kitti_common.get_label_annos(str(GT_LABEL_DIR))
dt_annos = kitti_common.get_label_annos(str(DT_LABEL_DIR))

res_str, res_dict = kitti_eval.get_official_eval_result(gt_annos, dt_annos, CLASS_NAMES)
print(res_str)
print(res_dict)