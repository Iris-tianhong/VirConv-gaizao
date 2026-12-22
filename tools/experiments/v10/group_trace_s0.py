"""Private copies of native augmenters with source/group trace hooks for P6B.

The ninth column is an exact float32 trace ID, excluded from feature operations.
It is removed before native voxelization. No project module is monkey patched.
"""

import ast
import copy
import inspect
from functools import partial
import textwrap
import hashlib
from types import FunctionType, MethodType, SimpleNamespace

import numpy as np

from .calibration_g1b import predict
from .ray_expansion_s0 import make_groups, range_bin
from .run_s0_train_capacity import point_signatures

VARIANTS = ('fixed', 'distance_R', 'distance_r68', 'zero_radius')
COVERAGE = ('gt_sampling_trigger_count', 'da_sampling_trigger_count',
            'local_noise_affected_groups', 'local_trans_affected_groups',
            'pyramid_drop_trigger_count', 'pyramid_sparsify_trigger_count',
            'pyramid_swap_trigger_count', 'world_rotation_count',
            'world_flip_count', 'world_scaling_count')


def ids(points):
    tag = points[:, 8]
    if not np.isfinite(tag).all() or not np.array_equal(tag, tag.astype(np.int64)):
        raise AssertionError('source trace ID was modified')
    return tag.astype(np.int64)


def clean(data):
    # Removing the ninth column leaves a strided view; tensorview requires C order.
    return {k: np.ascontiguousarray(v[:, :8]) if k.startswith('points') and isinstance(v, np.ndarray) else v
            for k, v in data.items()}


def pyramid_map(xyz, source, target):
    """Replay the native pyramid affine map; ownership is decided by CENTER."""
    def basis(p):
        center = (p[3:6]+p[6:9]+p[9:12]+p[12:])/4.
        return center, (p[6:9]-p[3:6], p[12:]-p[3:6], p[:3]-center)
    sc, sv = basis(source)
    tc, tv = basis(target)
    if any(float(np.dot(v, v)) == 0 for v in sv):
        raise ValueError('degenerate source pyramid')
    a = ((xyz-source[3:6])*sv[0]).sum(-1)/np.power(sv[0], 2).sum()
    b = ((xyz-source[3:6])*sv[1]).sum(-1)/np.power(sv[1], 2).sum()
    g = ((xyz-sc)*sv[2]).sum(-1)/np.power(sv[2], 2).sum()
    return (a[..., None]*tv[0]+b[..., None]*tv[1])+target[3:6]+g[..., None]*tv[2]


class Registry:
    def __init__(self, models, fixed_radius, get_calib, variants=VARIANTS, audit=True):
        self.models, self.fixed, self.get_calib = models, fixed_radius, get_calib
        self.variants, self.audit = tuple(variants), audit
        if not self.variants or any(v not in VARIANTS for v in self.variants):
            raise ValueError('unsupported group variants')
        self.capacity = 0
        self.clear()

    def clear(self):
        self.n = 0
        self.coverage = dict.fromkeys(COVERAGE, 0)
        self.db = dict(num_db_objects_with_vp=0, num_db_source_calib_loaded=0,
                       num_db_groups_expanded=0, num_db_target_calib_misuse=0)
        self.db_sources = []
        self.max_center_error = 0.

    def reserve(self, count):
        if self.n+count >= 2**24:
            raise ValueError('too many groups for exact float32 trace IDs')
        if self.n+count > self.capacity or not hasattr(self, 'xyz'):
            size = max(self.n+count, max(1024, self.capacity*2))
            for name, shape, dtype in [('xyz', (len(self.variants), 3, 3), np.float32),
                                        ('valid', (len(self.variants), 3), bool), ('source_range', (), np.float32),
                                        ('lineage', (), np.int64)]:
                value = np.empty((size,)+shape, dtype=dtype)
                if self.n:
                    value[:self.n] = getattr(self, name)[:self.n]
                setattr(self, name, value)
            self.capacity = size
        result = np.arange(self.n, self.n+count)
        self.n += count
        return result

    def register(self, points, calib):
        points = np.asarray(points, dtype=np.float32)
        index = self.reserve(len(points))
        self.xyz[index] = points[:, None, None, :3]
        self.valid[index] = False
        self.valid[index, :, 0] = True
        distance = np.linalg.norm(points[:, :3], axis=1)
        self.source_range[index] = distance
        self.lineage[index] = index
        vp = points[:, 7] == 1
        if vp.any():
            for m, name in enumerate(self.variants):
                radius = (np.full(int(vp.sum()), self.fixed) if name == 'fixed' else
                          np.zeros(int(vp.sum())) if name == 'zero_radius' else
                          predict(self.models[name], distance[vp]))
                group = make_groups(points[vp], calib, radius)
                self.xyz[index[vp], m] = group['points'][:, :, :3]
                self.valid[index[vp], m] = group['depth_valid']
        return np.column_stack([points, index.astype(np.float32)])

    def register_db(self, local, info):
        if 'image_idx' not in info:
            raise ValueError('DB entry has no source image_idx; target-calibration fallback is forbidden')
        source_id = str(info['image_idx']).zfill(6)
        if len(source_id) != 6 or not source_id.isdigit():
            raise ValueError('invalid database source frame ID: '+source_id)
        source_center = np.asarray(info['box3d_lidar'][:3], np.float32)
        world = local.copy()
        world[:, :3] += source_center
        vp = world[:, 7] == 1
        # Always fetch SOURCE calibration; target calibration never enters here.
        calibration = self.get_calib(source_id)
        tagged = self.register(world, calibration)
        self.xyz[ids(tagged)] -= source_center
        tagged[:, :8] = local
        if self.audit and vp.any():
            self.db['num_db_objects_with_vp'] += 1
            self.db['num_db_source_calib_loaded'] += 1
            self.db['num_db_groups_expanded'] += int(vp.sum())
            if self.audit:
                self.db_sources.append({'source_frame_id': source_id, 'db_path': info['path'],
                                    'num_source_vp': int(vp.sum()),
                                    'sampler': getattr(self, 'active_db_sampler', 'directed_fixture'),
                                    'source_local_points_sha256': hashlib.sha256(local.tobytes()).hexdigest(),
                                    'source_calib_arrays_sha256': hashlib.sha256(b''.join(
                                        (key.encode('utf-8')+value.tobytes()) for key, value in sorted(vars(calibration).items())
                                        if isinstance(value, np.ndarray))).hexdigest()})
        return tagged

    def operate(self, points, value, columns, sign=1):
        index = ids(points)
        value = np.asarray(value)
        pose = self.xyz[index].copy()
        if sign == 1:
            pose[..., columns] += value
        else:
            pose[..., columns] -= value
        self.xyz[index] = pose

    def translate(self, points, parameter):
        self.xyz[ids(points)] += parameter
        if self.audit:
            self.coverage['local_trans_affected_groups'] += int(np.count_nonzero(points[:, 7] == 1))

    def swap_tags(self, points, source, target):
        old = ids(points)
        new = self.reserve(len(points))
        self.xyz[new] = pyramid_map(self.xyz[old], source, target)
        self.valid[new] = self.valid[old]
        self.source_range[new] = self.source_range[old]
        self.lineage[new] = self.lineage[old]
        return new.astype(np.float32)[:, None]

    def record_pyramid(self, name, state):
        if not self.audit:
            return
        if name == 'local_pyramid_dropout':
            value = int(np.count_nonzero(state.get('drop_box_mask', [])))
            key = 'pyramid_drop_trigger_count'
        elif name == 'local_pyramid_sparsify':
            value = len(state.get('sparsify_pyramids', []))
            key = 'pyramid_sparsify_trigger_count'
        else:
            value = int(state.get('num_swapped_pyramids', 0))
            key = 'pyramid_swap_trigger_count'
        self.coverage[key] += value

    def groups(self, points, tags, variant):
        m = self.variants.index(variant)
        pose = self.xyz[tags, m]
        group = np.repeat(points[:, None, :], 3, axis=1)
        group[:, 1:, :3] = pose[:, 1:]
        if not self.audit:
            return {'points': group, 'depth_valid': self.valid[tags, m],
                    'source_vp_id': tags, 'source_distance_bin': range_bin(self.source_range[tags])}
        error = np.abs(pose[:, 0]-points[:, :3])
        maximum = float(error.max()) if error.size else 0.
        self.max_center_error = max(self.max_center_error, maximum)
        if not np.allclose(pose[:, 0], points[:, :3], atol=1e-5, rtol=1e-6):
            raise AssertionError('group center did not follow native augmentation')
        if variant == 'zero_radius':
            if not np.allclose(pose[:, 1:], points[:, None, :3], atol=1e-5, rtol=1e-6):
                raise AssertionError('zero-radius group split during augmentation')
            group[:, 1:] = group[:, :1]  # deterministic coincidence, including voxel edges
        else:
            good = self.valid[tags, m, 1:].all(1)
            a = group[:, 0, :3].astype(np.float64)-group[:, 1, :3]
            b = group[:, 2, :3].astype(np.float64)-group[:, 0, :3]
            denominator = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
            sine = np.linalg.norm(np.cross(a, b), axis=1)/np.maximum(denominator, 1e-30)
            if not np.isfinite(pose).all() or (sine[good] > .002).any() or ((a*b).sum(1)[good] <= 0).any():
                bad = good & ((sine > .002) | ((a*b).sum(1) <= 0))
                raise AssertionError('group ray geometry failed: model={} ids={} sine={} dot={} pose={}'.format(
                    variant, tags[bad][:3].tolist(), sine[bad][:3].tolist(), (a*b).sum(1)[bad][:3].tolist(),
                    group[bad][:3, :, :3].tolist()))
        return {'points': group, 'depth_valid': self.valid[tags, m],
                'source_vp_id': tags, 'source_distance_bin': range_bin(self.source_range[tags])}


class TraceAST(ast.NodeTransformer):
    """Four narrow edits: DB load, group shifts, pyramid tags and beta index."""
    def __init__(self, name):
        self.name, self.depth = name, 0
        self.loads = self.swaps = self.shifts = self.features = 0

    def visit_FunctionDef(self, node):
        self.depth += 1
        node = self.generic_visit(node)
        self.depth -= 1
        return node

    @staticmethod
    def expression(code):
        return ast.parse(code).body[0]

    @staticmethod
    def columns(node):
        # Python 3.6 uses ExtSlice/Index; 3.9+ uses Tuple directly.
        if isinstance(node, ast.ExtSlice):
            items = node.dims
        else:
            value = node.value if isinstance(node, ast.Index) else node
            items = value.elts if isinstance(value, ast.Tuple) else []
        return [item.value if isinstance(item, ast.Index) else item for item in items]

    def visit_Subscript(self, node):
        node = self.generic_visit(node)
        columns = self.columns(node.slice)
        if len(columns) == 2:
            col = columns[1]
            if self.name == 'local_pyramid_swap' and isinstance(node.value, ast.Name) and node.value.id in ('to_swap_points', 'swapped_points'):
                if isinstance(col, ast.Slice) and isinstance(col.lower, ast.Num) and col.lower.n == 3 and col.upper is None:
                    col.upper = ast.Num(n=8)
                    self.features += 1
            if self.name == 'prepare_data' and isinstance(col, ast.UnaryOp) and isinstance(col.op, ast.USub) and isinstance(col.operand, ast.Num) and col.operand.n == 1:
                if isinstance(node.slice, ast.ExtSlice):
                    node.slice.dims[1] = ast.Index(value=ast.Num(n=7))
                else:
                    index = node.slice.value if isinstance(node.slice, ast.Index) else node.slice
                    index.elts[1] = ast.Num(n=7)
        return node

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if len(node.targets) != 1:
            return node
        target = node.targets[0]
        if self.name == 'random_local_trans' and isinstance(target, ast.Name) and target.id == 'param':
            return [node, self.expression("p6_trace.translate(data_dict['points'], param)")]
        if isinstance(target, ast.Name) and target.id == 'obj_points' and 'fromfile' in ast.dump(node.value):
            self.loads += 1
            return [node, self.expression('obj_points = p6_trace.register_db(obj_points, info)')]
        if self.name == 'local_pyramid_swap' and isinstance(target, ast.Name) and target.id in ('new_to_swap_points', 'new_swapped_points') and isinstance(node.value, ast.Call) and getattr(node.value.func, 'attr', '') == 'concatenate':
            source, source_pyr, target_pyr = (('swapped_points', 'swapped_pyramid', 'to_swap_pyramid')
                                            if target.id == 'new_to_swap_points' else
                                            ('to_swap_points', 'to_swap_pyramid', 'swapped_pyramid'))
            tag = ast.parse('p6_trace.swap_tags({}, {}.reshape(15), {}.reshape(15))'.format(source, source_pyr, target_pyr), mode='eval').body
            node.value.args[0].elts.append(tag)
            self.swaps += 1
        if self.name == 'prepare_data' and isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == 'points' and isinstance(node.value, ast.Num) and node.value.n == 0:
            old = target.slice.value if isinstance(target.slice, ast.Index) else target.slice
            target.slice = ast.ExtSlice(dims=[ast.Index(value=old), ast.Slice(lower=None, upper=ast.Num(n=8), step=None)])
        return node

    def visit_AugAssign(self, node):
        node = self.generic_visit(node)
        target = node.target
        if not isinstance(target, ast.Subscript) or not isinstance(target.value, ast.Name):
            return node
        name = target.value.id
        if name not in ('obj_points', 'points1', 'points2'):
            return node
        column_items = self.columns(target.slice)
        if len(column_items) != 2:
            return node
        col = column_items[1]
        columns = [0, 1, 2] if isinstance(col, ast.Slice) else [int(col.n)]
        if not isinstance(node.op, (ast.Add, ast.Sub)):
            raise ValueError('unsupported object/group shift')
        call = ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id='p6_trace', ctx=ast.Load()), attr='operate', ctx=ast.Load()),
               args=[ast.Name(id=name, ctx=ast.Load()), copy.deepcopy(node.value),
                     ast.List(elts=[ast.Num(n=c) for c in columns], ctx=ast.Load()),
                     ast.Num(n=1 if isinstance(node.op, ast.Add) else -1)], keywords=[]))
        self.shifts += 1
        return [node, call]

    def visit_Return(self, node):
        node = self.generic_visit(node)
        if self.depth == 1 and self.name.startswith('local_pyramid_'):
            return [self.expression("p6_trace.record_pyramid('{}', locals())".format(self.name)), node]
        return node


def private_function(original, registry, replacements=None):
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    tree.body[0].decorator_list = []
    transform = TraceAST(original.__name__)
    tree = transform.visit(tree)
    if original.__name__ == 'add_sampled_boxes_to_scene' and transform.loads != 1:
        raise ValueError('unsupported DB load source layout')
    if original.__name__ == 'local_pyramid_swap' and (transform.swaps != 2 or not transform.features):
        raise ValueError('unsupported pyramid feature/lineage layout')
    namespace = dict(original.__globals__)
    namespace['p6_trace'] = registry
    namespace.update(replacements or {})
    exec(compile(ast.fix_missing_locations(tree), inspect.getsourcefile(original), 'exec'), namespace)
    return namespace[original.__name__]


def install_group_trace(dataset, registry, rng, audit=True):
    """Wrap only this dataset. Returns per-stage records and sampler objects."""
    from pcdet.datasets.augmentor import augmentor_utils
    originals = list(dataset.data_augmentor.data_augmentor_queue)
    records, captures = [], []

    def record(original, name, after=None):
        def wrapped(*args, **kwargs):
            if not audit:
                result = original(*args, **kwargs)
                if after is not None:
                    after(result)
                return result
            data = kwargs.get('data_dict', args[0] if args else None)
            before = clean(data) if isinstance(data, dict) else None
            event = {'stage': name, 'before_rng': rng.hashes(),
                     'before_points': point_signatures(before) if before is not None else None}
            result = original(*args, **kwargs)
            if after is not None:
                after(result)
            event.update(after_rng=rng.hashes(), after_points=point_signatures(clean(result)) if isinstance(result, dict) else None)
            records.append(event)
            return result
        return wrapped

    utils = SimpleNamespace(**vars(augmentor_utils))
    for name in ('local_pyramid_dropout', 'local_pyramid_sparsify', 'local_pyramid_swap'):
        setattr(utils, name, private_function(getattr(augmentor_utils, name), registry))
    native_transform = augmentor_utils.points_transform_
    def group_noise(points, centers, masks, loc, rot, valid):
        index = ids(points)
        pose = registry.xyz[index].reshape(-1, 3).copy()
        native_transform(pose, centers, np.repeat(masks, len(registry.variants)*3, axis=0), loc, rot, valid)
        registry.xyz[index] = pose.reshape(-1, len(registry.variants), 3, 3)
        if audit:
            affected = (masks & valid[None, :] & ((np.abs(loc).sum(1)+np.abs(rot)) > 0)[None, :]).any(1)
            registry.coverage['local_noise_affected_groups'] += int(np.count_nonzero(affected & (points[:, 7] == 1)))
        return native_transform(points, centers, masks, loc, rot, valid)
    utils.noise_per_object_v3_ = FunctionType(augmentor_utils.noise_per_object_v3_.__code__,
        dict(augmentor_utils.noise_per_object_v3_.__globals__, points_transform_=group_noise),
        argdefs=augmentor_utils.noise_per_object_v3_.__defaults__)

    queue = []
    for i, original in enumerate(originals):
        name = getattr(getattr(original, 'func', original), '__name__', type(original).__name__)
        if hasattr(original, 'sample_groups'):
            native_add = original.add_sampled_boxes_to_scene.__func__
            traced_add = private_function(native_add, registry)
            trigger = 'gt_sampling_trigger_count' if type(original).__name__ == 'DataBaseSampler' else 'da_sampling_trigger_count'
            def add_scene(self, *args, _function=traced_add, _trigger=trigger, **kwargs):
                previous = getattr(registry, 'active_db_sampler', None)
                registry.active_db_sampler = _trigger
                try:
                    result = _function(self, *args, **kwargs)
                finally:
                    registry.active_db_sampler = previous
                if audit:
                    registry.coverage[_trigger] += 1
                return result
            original.add_sampled_boxes_to_scene = MethodType(add_scene, original)
            traced = original
        else:
            function = original.func.__func__
            private = private_function(function, registry, {'augmentor_utils': utils})
            traced = partial(MethodType(private, original.func.__self__), **original.keywords)
        def after(result, _name=name):
            index = ids(result['points'])
            if _name == 'random_world_rotation':
                angle = result['aug_param'][-1]
                pose = registry.xyz[index].reshape(1, -1, 3)
                registry.xyz[index] = augmentor_utils.common_utils.rotate_points_along_z(pose, np.array([angle])).reshape(-1, len(registry.variants), 3, 3)
                if audit:
                    registry.coverage['world_rotation_count'] += 1
            elif _name == 'random_world_flip':
                if result['aug_param'][-1]:
                    registry.xyz[index, :, :, 1] *= -1
                    if audit:
                        registry.coverage['world_flip_count'] += 1
            elif _name == 'random_world_scaling':
                registry.xyz[index] *= result['aug_param'][-1]
                if audit:
                    registry.coverage['world_scaling_count'] += 1
        queue.append(record(traced, 'augment/{}/{}'.format(i, name), after))
    dataset.data_augmentor.data_augmentor_queue = queue
    native_forward = dataset.data_augmentor.forward
    def forward(data_dict):
        data_dict['points'] = registry.register(data_dict['points'], data_dict['calib'])
        return native_forward(data_dict)
    dataset.data_augmentor.forward = forward
    dataset.prepare_data = MethodType(private_function(dataset.prepare_data.__func__, registry), dataset)
    dataset.input_point_discard = record(dataset.input_point_discard, 'vp_discard')
    encoder = dataset.point_feature_encoder.forward
    def encode(data):
        saved = {k: ids(v) for k, v in data.items() if k.startswith('points') and isinstance(v, np.ndarray)}
        result = encoder(clean(data))
        for key, tag in saved.items():
            result[key] = np.column_stack([result[key], tag.astype(np.float32)])
        return result
    dataset.point_feature_encoder.forward = record(encode, 'encoder')
    processors = []
    for i, original in enumerate(dataset.data_processor.data_processor_queue):
        name = original.func.__name__
        if name == 'transform_points_to_voxels':
            def voxel(data_dict, _original=original):
                cleaned = clean(data_dict)
                capture = {'frame_id': str(data_dict['frame_id']), 'tags': ids(data_dict['points_mm']),
                           'points': cleaned['points_mm'].copy() if audit else cleaned['points_mm']}
                result = _original(data_dict=cleaned)
                captures.append(capture)
                return result
            traced = voxel
        else:
            traced = original
        processors.append(record(traced, 'processor/{}/{}'.format(i, name)))
    dataset.data_processor.data_processor_queue = processors
    return records, captures, originals


def install_reference_records(dataset, rng):
    """Same read-only stage signatures on the unmodified native 8-feature path."""
    records = []
    originals = list(dataset.data_augmentor.data_augmentor_queue)
    def wrap(original, name):
        def wrapped(*args, **kwargs):
            data = kwargs.get('data_dict', args[0] if args else None)
            event = {'stage': name, 'before_rng': rng.hashes(),
                     'before_points': point_signatures(data) if isinstance(data, dict) else None}
            result = original(*args, **kwargs)
            event.update(after_rng=rng.hashes(), after_points=point_signatures(result) if isinstance(result, dict) else None)
            records.append(event)
            return result
        return wrapped
    dataset.data_augmentor.data_augmentor_queue = [wrap(a, 'augment/{}/{}'.format(i, getattr(getattr(a, 'func', a), '__name__', type(a).__name__))) for i, a in enumerate(originals)]
    dataset.input_point_discard = wrap(dataset.input_point_discard, 'vp_discard')
    dataset.point_feature_encoder.forward = wrap(dataset.point_feature_encoder.forward, 'encoder')
    dataset.data_processor.data_processor_queue = [wrap(p, 'processor/{}/{}'.format(i, p.func.__name__)) for i, p in enumerate(dataset.data_processor.data_processor_queue)]
    return records, originals
