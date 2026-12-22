from .detector3d_template import Detector3DTemplate
import json

# 具体的 3D 检测器 VoxelRCNN，继承自 Detector3DTemplate
# 顺序执行各个子模块 → 训练时算 loss → 测试时做后处理输出框。
class VoxelRCNN(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()
        self.ground_head = None
        if model_cfg.get('GROUND_WEIGHT', 0) > 0:
            from .ground_head import GroundHead
            pooling = model_cfg.get('GROUND_POOLING', 'mean')
            if pooling == 'mean_z_stats' and model_cfg.BACKBONE_3D.NAME != 'VirConv8x':
                raise ValueError('Ground height coordinates currently require VirConv8x')
            self.ground_head = GroundHead(model_cfg.BACKBONE_3D.NUM_FILTERS[2],dataset.voxel_size,
                                          dataset.point_cloud_range,pooling=pooling,
                                          detach_features=model_cfg.get('GROUND_DETACH_FEATURES', False))
            self.ground_grad_checked = False

    # 核心数据流（训练/测试分支）
    def forward(self, batch_dict):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        if self.ground_head is not None and (self.training or 'ground_points' in batch_dict):
            # Branch zero in both modes; targets undergo its exact transform.
            sparse = batch_dict['multi_scale_3d_features_mm']['x_conv3']
            scale = (batch_dict['aug_param'][:,2] if self.training else batch_dict['transform_param'][:,0,2])
            ground, metrics, errors, frames = self.ground_head(
                sparse, batch_dict['ground_points'], batch_dict['batch_size'], scale)
            if self.training and not self.ground_grad_checked and any(v for k,v in metrics.items() if k.endswith('_reachable')):
                from .ground_head import check_ground_gradients
                metrics.update(check_ground_gradients(self,ground))
                self.ground_grad_checked = True
            if self.training and hasattr(self,'ground_report'):
                with self.ground_report.open('a') as stream:
                    for fid,row in zip(batch_dict['frame_id'],frames):
                        stream.write(json.dumps(dict(frame=str(fid),step=int(self.global_step.item()),**row))+'\n')
            if not self.training:
                batch_dict['ground_errors'] = errors
        if self.training:

            loss, tb_dict, disp_dict = self.get_training_loss()

            if self.ground_head is not None:
                tb_dict['ground/loss'] = ground.item()
                tb_dict.update(metrics)
                loss = loss + self.model_cfg.GROUND_WEIGHT * ground
            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts, = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts, batch_dict

    # 两阶段 loss（RPN + RCNN）
    def get_training_loss(self):
        disp_dict = {}
        loss_rpn, tb_dict = self.dense_head.get_loss()
        loss_rcnn, tb_dict = self.roi_head.get_loss(tb_dict)#

        loss =  loss_rpn + loss_rcnn
        return loss, tb_dict, disp_dict

