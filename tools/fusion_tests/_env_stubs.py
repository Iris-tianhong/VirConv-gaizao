"""Optional import stubs ONLY when native compiled CUDA/C++ ops or optional packages are absent (e.g. Windows dev box)."""
import sys
import types


def ensure_importable_for_cpu_or_uncompiled_env():
    """No-op on Linux training server where packages/ops exist; installs minimal stubs only on ImportError."""
    used_stubs = []

    try:
        import numba  # noqa: F401
    except ImportError:
        stub = types.ModuleType('numba')
        stub.jit = lambda *a, **kw: (a[0] if a and callable(a[0]) else (lambda f: f))
        stub.njit = stub.jit
        stub.prange = range
        sys.modules['numba'] = stub
        used_stubs.append('numba')

    try:
        import scipy  # noqa: F401
        import scipy.spatial  # noqa: F401
    except ImportError:
        scipy_mod = types.ModuleType('scipy')
        spatial_mod = types.ModuleType('scipy.spatial')
        spatial_mod.Delaunay = object
        scipy_mod.spatial = spatial_mod
        sys.modules['scipy'] = scipy_mod
        sys.modules['scipy.spatial'] = spatial_mod
        used_stubs.append('scipy')

    try:
        import skimage  # noqa: F401
        import skimage.io  # noqa: F401
        import skimage.transform  # noqa: F401
    except ImportError:
        import cv2
        import numpy as np
        sk_mod = types.ModuleType('skimage')
        io_mod = types.ModuleType('skimage.io')

        def _imread(path):
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(str(path))
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        io_mod.imread = _imread
        tr_mod = types.ModuleType('skimage.transform')
        sk_mod.io = io_mod
        sk_mod.transform = tr_mod
        sys.modules['skimage'] = sk_mod
        sys.modules['skimage.io'] = io_mod
        sys.modules['skimage.transform'] = tr_mod
        used_stubs.append('skimage')

    try:
        import prefetch_generator  # noqa: F401
    except ImportError:
        pg_mod = types.ModuleType('prefetch_generator')
        pg_mod.BackgroundGenerator = lambda it: it
        sys.modules['prefetch_generator'] = pg_mod
        used_stubs.append('prefetch_generator')

    try:
        import easydict  # noqa: F401
    except ImportError:
        ed_mod = types.ModuleType('easydict')

        class EasyDict(dict):
            def __init__(self, d=None, **kwargs):
                super().__init__()
                if d:
                    for k, v in d.items():
                        self[k] = self._wrap(v)
                for k, v in kwargs.items():
                    self[k] = self._wrap(v)

            @classmethod
            def _wrap(cls, v):
                if isinstance(v, dict) and not isinstance(v, cls):
                    return cls(v)
                if isinstance(v, list):
                    return [cls._wrap(x) for x in v]
                return v

            def __getattr__(self, k):
                try:
                    return self[k]
                except KeyError as exc:
                    raise AttributeError(k) from exc

            def __setattr__(self, k, v):
                self[k] = self._wrap(v)

            def __setitem__(self, k, v):
                super().__setitem__(k, self._wrap(v))

            def update(self, d=None, **kwargs):
                if d:
                    for k, v in d.items():
                        self[k] = self._wrap(v)
                for k, v in kwargs.items():
                    self[k] = self._wrap(v)

        ed_mod.EasyDict = EasyDict
        sys.modules['easydict'] = ed_mod
        used_stubs.append('easydict')

    try:
        import spconv  # noqa: F401
    except ImportError:
        import torch
        import torch.nn as nn

        sp_mod = types.ModuleType('spconv')
        sp_conv_mod = types.ModuleType('spconv.conv')

        class SparseConvTensor:
            def __init__(self, features, indices, spatial_shape, batch_size):
                self.features = features
                self.indices = indices
                self.spatial_shape = list(spatial_shape)
                self.batch_size = int(batch_size)

            def replace_feature(self, new_features):
                return SparseConvTensor(new_features, self.indices, self.spatial_shape, self.batch_size)

            def dense(self):
                device = self.features.device
                dtype = self.features.dtype
                c = self.features.shape[1]
                d, h, w = self.spatial_shape
                out_zyx_c = torch.zeros((self.batch_size, d, h, w, c), device=device, dtype=dtype)
                if self.indices.shape[0] > 0:
                    idx = self.indices.long()
                    b = idx[:, 0].clamp(0, self.batch_size - 1)
                    z = idx[:, 1].clamp(0, d - 1)
                    y = idx[:, 2].clamp(0, h - 1)
                    x = idx[:, 3].clamp(0, w - 1)
                    # Deterministic reduction when mock downsampling maps multiple coords to same cell
                    flat_idx = ((b * d + z) * h + y) * w + x
                    out_flat = out_zyx_c.view(-1, c)
                    out_flat.index_add_(0, flat_idx, self.features)
                return out_zyx_c.permute(0, 4, 1, 2, 3).contiguous()

        class SparseModule(nn.Module):
            pass

        class SparseConvolution(SparseModule):
            def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False, indice_key=None):
                super().__init__()
                if isinstance(kernel_size, int):
                    ks = (kernel_size, kernel_size, kernel_size)
                else:
                    ks = tuple(kernel_size)
                if isinstance(stride, int):
                    self.stride = (stride, stride, stride)
                else:
                    self.stride = tuple(stride)
                if isinstance(padding, int):
                    self.padding = (padding, padding, padding)
                else:
                    self.padding = tuple(padding)
                self.ks = ks
                self.out_channels = out_channels
                # Use KKKIO layout (k0, k1, k2, in_c, out_c) matching OpenPCDet checkpoint
                self.weight = nn.Parameter(torch.randn(ks[0], ks[1], ks[2], in_channels, out_channels) * 0.02)
                if bias:
                    self.bias = nn.Parameter(torch.zeros(out_channels))
                else:
                    self.register_parameter('bias', None)

            def forward(self, sp_t):
                center = (self.ks[0] // 2, self.ks[1] // 2, self.ks[2] // 2)
                w_center = self.weight[center[0], center[1], center[2]]  # (in_c, out_c)
                feat = sp_t.features @ w_center
                if self.bias is not None:
                    feat = feat + self.bias
                if self.stride == (1, 1, 1):
                    return sp_t.replace_feature(feat)
                new_shape = [
                    (sp_t.spatial_shape[i] + 2 * self.padding[i] - self.ks[i]) // self.stride[i] + 1
                    for i in range(3)
                ]
                new_idx = sp_t.indices.clone()
                for i in range(3):
                    new_idx[:, i + 1] = torch.clamp(
                        (new_idx[:, i + 1] + self.padding[i]) // self.stride[i], 0, max(new_shape[i] - 1, 0)
                    )
                # Deduplicate voxel coordinates deterministically (first occurrence) like unique active sites in spconv
                d_s, h_s, w_s = new_shape
                keys = ((new_idx[:, 0].long() * d_s + new_idx[:, 1].long()) * h_s + new_idx[:, 2].long()) * w_s + new_idx[:, 3].long()
                order = torch.argsort(keys, stable=True)
                sorted_keys = keys[order]
                first_mask = torch.ones_like(sorted_keys, dtype=torch.bool)
                if sorted_keys.numel() > 1:
                    first_mask[1:] = sorted_keys[1:] != sorted_keys[:-1]
                keep_pos = order[first_mask]
                return SparseConvTensor(feat[keep_pos], new_idx[keep_pos], new_shape, sp_t.batch_size)

        class SubMConv3d(SparseConvolution):
            def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False, indice_key=None):
                super().__init__(in_channels, out_channels, kernel_size, stride=1, padding=padding, bias=bias, indice_key=indice_key)

        class SparseConv3d(SparseConvolution):
            pass

        class SparseInverseConv3d(SparseConvolution):
            pass

        class SubMConv2d(SparseModule):
            pass

        class SparseConv2d(SparseModule):
            pass

        class SparseInverseConv2d(SparseModule):
            pass

        class SparseSequential(SparseModule):
            def __init__(self, *args):
                super().__init__()
                for idx, module in enumerate(args):
                    self.add_module(str(idx), module)

            def forward(self, x):
                for module in self._modules.values():
                    if isinstance(x, SparseConvTensor) and not isinstance(module, SparseModule):
                        x = x.replace_feature(module(x.features))
                    else:
                        x = module(x)
                return x

        sp_conv_mod.SparseConvolution = SparseConvolution
        sp_mod.conv = sp_conv_mod
        sp_mod.SparseConvTensor = SparseConvTensor
        sp_mod.SparseModule = SparseModule
        sp_mod.SparseSequential = SparseSequential
        sp_mod.SubMConv3d = SubMConv3d
        sp_mod.SparseConv3d = SparseConv3d
        sp_mod.SparseInverseConv3d = SparseInverseConv3d
        sp_mod.SubMConv2d = SubMConv2d
        sp_mod.SparseConv2d = SparseConv2d
        sp_mod.SparseInverseConv2d = SparseInverseConv2d

        sys.modules['spconv'] = sp_mod
        sys.modules['spconv.conv'] = sp_conv_mod
        used_stubs.append('spconv')

    for mod_name in (
        'pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda',
        'pcdet.ops.iou3d_nms.iou3d_nms_cuda',
        'pcdet.ops.pointnet2.pointnet2_stack.pointnet2_stack_cuda',
        'pcdet.ops.pointnet2.pointnet2_batch.pointnet2_batch_cuda',
    ):
        try:
            __import__(mod_name)
        except Exception:
            sys.modules[mod_name] = types.ModuleType(mod_name)
            used_stubs.append(mod_name)

    return used_stubs


def install_mock_compiled_ops_for_smoke():
    """
    Explicitly invoked ONLY when --mock-smoke is passed on machines without spconv/compiled CUDA ops.
    Never called during normal execution on the Linux spconv2 training server.
    """
    import numpy as np
    import torch

    ensure_importable_for_cpu_or_uncompiled_env()

    # 1. Mock spconv.utils.VoxelGenerator for CPU voxelization in DataProcessor
    sp_utils_mod = types.ModuleType('spconv.utils')

    class _MockVoxelGenerator:
        def __init__(self, voxel_size, point_cloud_range, max_num_points, max_voxels):
            self.voxel_size = np.asarray(voxel_size, dtype=np.float32)
            self.pc_range = np.asarray(point_cloud_range, dtype=np.float32)
            self.max_num_points = int(max_num_points)
            self.max_voxels = int(max_voxels)
            self.grid_size = np.round((self.pc_range[3:6] - self.pc_range[0:3]) / self.voxel_size).astype(np.int32)

        def generate(self, points):
            c = points.shape[1]
            if len(points) == 0:
                return (
                    np.zeros((0, self.max_num_points, c), dtype=np.float32),
                    np.zeros((0, 3), dtype=np.int32),
                    np.zeros((0,), dtype=np.int32),
                )
            ijk = np.floor((points[:, :3] - self.pc_range[:3]) / self.voxel_size).astype(np.int32)
            valid = np.all((ijk >= 0) & (ijk < self.grid_size), axis=1)
            pts = points[valid]
            ijk = ijk[valid]
            zyx = ijk[:, [2, 1, 0]]
            keys = (zyx[:, 0].astype(np.int64) * self.grid_size[1] + zyx[:, 1]) * self.grid_size[0] + zyx[:, 2]
            _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
            order = np.argsort(first_idx)[:self.max_voxels]
            remap = np.full(len(first_idx), -1, dtype=np.int32)
            remap[order] = np.arange(len(order), dtype=np.int32)

            num_v = len(order)
            voxels = np.zeros((num_v, self.max_num_points, c), dtype=np.float32)
            coords = zyx[first_idx[order]].astype(np.int32)
            counts = np.zeros((num_v,), dtype=np.int32)
            for pt_i, u_idx in enumerate(inv):
                v_id = remap[u_idx]
                if v_id >= 0 and counts[v_id] < self.max_num_points:
                    voxels[v_id, counts[v_id]] = pts[pt_i]
                    counts[v_id] += 1
            return voxels, coords, counts

    sp_utils_mod.VoxelGeneratorV2 = _MockVoxelGenerator
    sys.modules['spconv.utils'] = sp_utils_mod
    if 'spconv' in sys.modules:
        sys.modules['spconv'].utils = sp_utils_mod

    # 2. Mock iou3d_nms_cuda (BEV overlap/IoU & greedy NMS)
    def _bev_aabb_overlap(boxes_a, boxes_b):
        if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
            return boxes_a.new_zeros((boxes_a.shape[0], boxes_b.shape[0]))
        ca, sa = torch.cos(boxes_a[:, 6]).abs(), torch.sin(boxes_a[:, 6]).abs()
        cb, sb = torch.cos(boxes_b[:, 6]).abs(), torch.sin(boxes_b[:, 6]).abs()
        hxa = 0.5 * (boxes_a[:, 3] * ca + boxes_a[:, 4] * sa)
        hya = 0.5 * (boxes_a[:, 3] * sa + boxes_a[:, 4] * ca)
        hxb = 0.5 * (boxes_b[:, 3] * cb + boxes_b[:, 4] * sb)
        hyb = 0.5 * (boxes_b[:, 3] * sb + boxes_b[:, 4] * cb)

        x0 = torch.max((boxes_a[:, 0] - hxa)[:, None], (boxes_b[:, 0] - hxb)[None, :])
        x1 = torch.min((boxes_a[:, 0] + hxa)[:, None], (boxes_b[:, 0] + hxb)[None, :])
        y0 = torch.max((boxes_a[:, 1] - hya)[:, None], (boxes_b[:, 1] - hyb)[None, :])
        y1 = torch.min((boxes_a[:, 1] + hya)[:, None], (boxes_b[:, 1] + hyb)[None, :])
        return torch.clamp(x1 - x0, min=0.0) * torch.clamp(y1 - y0, min=0.0)

    def _bev_iou(boxes_a, boxes_b):
        inter = _bev_aabb_overlap(boxes_a, boxes_b)
        area_a = (boxes_a[:, 3] * boxes_a[:, 4])[:, None]
        area_b = (boxes_b[:, 3] * boxes_b[:, 4])[None, :]
        return inter / torch.clamp(area_a + area_b - inter, min=1e-6)

    iou_cuda = sys.modules.get('pcdet.ops.iou3d_nms.iou3d_nms_cuda') or types.ModuleType('pcdet.ops.iou3d_nms.iou3d_nms_cuda')

    def boxes_iou_bev_cpu(ba, bb, ans):
        ans.copy_(_bev_iou(ba, bb))

    def boxes_iou_bev_gpu(ba, bb, ans):
        ans.copy_(_bev_iou(ba, bb))

    def boxes_overlap_bev_gpu(ba, bb, ans):
        ans.copy_(_bev_aabb_overlap(ba, bb))

    def nms_gpu(boxes, keep, thresh):
        n = boxes.shape[0]
        if n == 0:
            return 0
        suppressed = torch.zeros((n,), dtype=torch.bool, device=boxes.device)
        kept = []
        ious = _bev_iou(boxes, boxes)
        for i in range(n):
            if suppressed[i]:
                continue
            kept.append(i)
            suppressed = suppressed | (ious[i] > thresh)
        keep[:len(kept)] = torch.tensor(kept, dtype=keep.dtype)
        return len(kept)

    iou_cuda.boxes_iou_bev_cpu = boxes_iou_bev_cpu
    iou_cuda.boxes_iou_bev_gpu = boxes_iou_bev_gpu
    iou_cuda.boxes_overlap_bev_gpu = boxes_overlap_bev_gpu
    iou_cuda.nms_gpu = nms_gpu
    iou_cuda.nms_normal_gpu = nms_gpu
    sys.modules['pcdet.ops.iou3d_nms.iou3d_nms_cuda'] = iou_cuda
    if 'pcdet.ops.iou3d_nms.iou3d_nms_utils' in sys.modules:
        sys.modules['pcdet.ops.iou3d_nms.iou3d_nms_utils'].iou3d_nms_cuda = iou_cuda

    # 2b. Mock roiaware_pool3d_cuda.points_in_boxes_cpu / points_in_boxes_gpu (exact 3D rotated box check)
    roiaware_cuda = sys.modules.get('pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda') or types.ModuleType(
        'pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda'
    )

    def points_in_boxes_cpu(boxes, points, point_indices):
        # boxes: (M, 7), points: (N, 3), point_indices: (M, N) int
        for m in range(boxes.shape[0]):
            cx, cy, cz, dx, dy, dz, rz = boxes[m, :7]
            shift = points[:, :3] - torch.stack([cx, cy, cz])
            c, s = torch.cos(-rz), torch.sin(-rz)
            lx = shift[:, 0] * c - shift[:, 1] * s
            ly = shift[:, 0] * s + shift[:, 1] * c
            lz = shift[:, 2]
            inside = (lx.abs() <= dx * 0.5) & (ly.abs() <= dy * 0.5) & (lz.abs() <= dz * 0.5)
            point_indices[m] = inside.to(dtype=point_indices.dtype)

    def points_in_boxes_gpu(boxes, points, box_idxs_of_pts):
        # boxes: (B, M, 7), points: (B, N, 3), box_idxs_of_pts: (B, N) int (-1 if outside)
        box_idxs_of_pts.fill_(-1)
        for b in range(boxes.shape[0]):
            for m in range(boxes.shape[1]):
                cx, cy, cz, dx, dy, dz, rz = boxes[b, m, :7]
                if dx <= 0:
                    continue
                shift = points[b, :, :3] - torch.stack([cx, cy, cz])
                c, s = torch.cos(-rz), torch.sin(-rz)
                lx = shift[:, 0] * c - shift[:, 1] * s
                ly = shift[:, 0] * s + shift[:, 1] * c
                lz = shift[:, 2]
                inside = (lx.abs() <= dx * 0.5) & (ly.abs() <= dy * 0.5) & (lz.abs() <= dz * 0.5)
                box_idxs_of_pts[b, inside] = m

    roiaware_cuda.points_in_boxes_cpu = points_in_boxes_cpu
    roiaware_cuda.points_in_boxes_gpu = points_in_boxes_gpu
    sys.modules['pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda'] = roiaware_cuda
    if 'pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils' in sys.modules:
        sys.modules['pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils'].roiaware_pool3d_cuda = roiaware_cuda

    # 3. Mock VoxelQueryAndGrouping.forward in pure differentiable PyTorch
    from pcdet.ops.pointnet2.pointnet2_stack import voxel_query_utils

    def _mock_vq_forward(self, new_coords, xyz, xyz_batch_cnt, new_xyz, new_xyz_batch_cnt, features, voxel2point_indices):
        m_total = new_xyz.shape[0]
        c = features.shape[1]
        k = self.nsample
        grouped_features = features.new_zeros((m_total, c, k))
        grouped_xyz = xyz.new_zeros((m_total, 3, k))
        empty_ball_mask = torch.ones((m_total,), dtype=torch.bool, device=xyz.device)

        xyz_off = 0
        q_off = 0
        for b in range(xyz_batch_cnt.shape[0]):
            n_b = int(xyz_batch_cnt[b].item())
            m_b = int(new_xyz_batch_cnt[b].item())
            if n_b > 0 and m_b > 0:
                cur_xyz = xyz[xyz_off:xyz_off + n_b]
                cur_feat = features[xyz_off:xyz_off + n_b]
                cur_q = new_xyz[q_off:q_off + m_b]
                dists = torch.cdist(cur_q, cur_xyz)
                k_eff = min(k, n_b)
                topk_d, topk_i = torch.topk(dists, k=k_eff, dim=1, largest=False)
                if k_eff < k:
                    topk_i = torch.cat([topk_i, topk_i[:, :1].expand(m_b, k - k_eff)], dim=1)
                    topk_d = torch.cat([topk_d, topk_d[:, :1].expand(m_b, k - k_eff)], dim=1)
                in_rad = topk_d <= float(self.radius)
                empty_ball_mask[q_off:q_off + m_b] = ~in_rad[:, 0]
                g_f = cur_feat[topk_i.reshape(-1)].reshape(m_b, k, c).permute(0, 2, 1)
                g_x = cur_xyz[topk_i.reshape(-1)].reshape(m_b, k, 3).permute(0, 2, 1)
                mask_3d = in_rad.unsqueeze(1)
                grouped_features[q_off:q_off + m_b] = torch.where(mask_3d, g_f, torch.zeros_like(g_f))
                grouped_xyz[q_off:q_off + m_b] = torch.where(mask_3d, g_x, cur_q.unsqueeze(-1).expand_as(g_x))
            xyz_off += n_b
            q_off += m_b
        return grouped_features, grouped_xyz, empty_ball_mask

    voxel_query_utils.VoxelQueryAndGrouping.forward = _mock_vq_forward
