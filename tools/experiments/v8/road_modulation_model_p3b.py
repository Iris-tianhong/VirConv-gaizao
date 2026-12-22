"""Process-local model installation for frozen B0 + trainable P3B adapter."""

from types import MethodType

import torch.nn as nn

from .road_modulation_p3b import ZeroInitRoadModulation


def _modulated_backbone_forward(backbone, batch_dict):
    base_dim = backbone.road_adapter_p3b.feature_dim
    total_dim = base_dim + 4
    for key in list(batch_dict):
        if not key.startswith('voxel_features'):
            continue
        features = batch_dict[key]
        if features.shape[-1] != total_dim:
            raise RuntimeError('%s must have %d channels, got %d' % (
                key, total_dim, features.shape[-1]))
        base, road = features[:, :base_dim], features[:, base_dim:]
        if key.startswith('voxel_features_mm'):
            batch_dict[key] = backbone.road_adapter_p3b(base, road)
        else:
            batch_dict[key] = base
    # The class method is untouched; only this instance owns the wrapper.
    return type(backbone).forward(backbone, batch_dict)


def _frozen_model_train(model, mode=True):
    nn.Module.train(model, mode)
    if mode:
        # requires_grad freezes parameters, while this also freezes BN buffers.
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    return model


def install_road_adapter(model, adapter_cfg):
    """Freeze B0, add one VP-only adapter, and preserve B0 tensor widths."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    adapter = ZeroInitRoadModulation(
        feature_dim=int(adapter_cfg.get('BASE_FEATURE_DIM', 8)),
        hidden_dim=int(adapter_cfg.get('HIDDEN_DIM', 16)),
        input_scale=tuple(adapter_cfg.get(
            'INPUT_SCALE', [3.0, 0.364, 0.364, 1.0])))
    model.backbone_3d.add_module('road_adapter_p3b', adapter)
    model.backbone_3d.forward = MethodType(
        _modulated_backbone_forward, model.backbone_3d)
    model.train = MethodType(_frozen_model_train, model)
    trainable = [name for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
    expected = [name for name in trainable if 'road_adapter_p3b' in name]
    if not trainable or trainable != expected:
        raise RuntimeError('only road_adapter_p3b parameters may be trainable')
    return model


def frozen_state_audit(model):
    """Return trainable tensors and current BatchNorm training state."""
    trainable = [
        (name, int(parameter.numel()))
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    batch_norms = [
        (name, module.training)
        for name, module in model.named_modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    ]
    return {
        'trainable': trainable,
        'batch_norm_count': len(batch_norms),
        'batch_norm_training': [name for name, training in batch_norms
                                if training],
    }


def install_model_builder():
    """Patch the builder only in the P3B runner process."""
    import pcdet.models as models
    if getattr(models, '_p3b_builder_installed', False):
        return
    original_build_network = models.build_network

    def build_network(model_cfg, num_class, dataset):
        model = original_build_network(model_cfg, num_class, dataset)
        if model_cfg.get('ROAD_MODULATION_P3B', None) is None:
            raise KeyError('MODEL.ROAD_MODULATION_P3B is required')
        model = install_road_adapter(model, model_cfg.ROAD_MODULATION_P3B)
        # Exercise the same train() override used at every training iteration.
        model.train(True)
        audit = frozen_state_audit(model)
        trainable = sum(count for _, count in audit['trainable'])
        total = sum(parameter.numel() for parameter in model.parameters())
        print('[P3B] trainable_parameters=%d total_parameters=%d' % (
            trainable, total), flush=True)
        for name, count in audit['trainable']:
            print('[P3B] trainable_tensor=%s numel=%d' % (
                name, count), flush=True)
        print('[P3B] batch_norm_count=%d batch_norm_training=%d' % (
            audit['batch_norm_count'],
            len(audit['batch_norm_training'])), flush=True)
        if audit['batch_norm_training']:
            raise RuntimeError('frozen BatchNorm modules entered train mode: %s'
                               % audit['batch_norm_training'])
        return model

    models.build_network = build_network
    models._p3b_builder_installed = True

