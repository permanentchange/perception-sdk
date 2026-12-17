"""BEVFusionDet model/runtime contracts. Deployment tools need no training framework."""
import hashlib
import math
import struct
from pathlib import Path
import yaml


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError("Duplicate contract key: " + str(key))
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path):
    return yaml.load(Path(path).read_text(), Loader=UniqueLoader)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


LEGACY_FRAME_KEYS = {
    "model_frame_id": "point_cloud_frame_id",
    "T_ego_from_lidar": "T_ego_from_point_cloud",
}


def reject_legacy_frame_keys(runtime):
    _require(isinstance(runtime, dict), "runtime.yaml: expected mapping")
    found = [old + " -> " + new for old, new in LEGACY_FRAME_KEYS.items() if old in runtime]
    _require(not found, "Legacy frame fields: " + ", ".join(found) +
             "; migrate explicitly: python3 tools/bevfusion_det/migrate_bevfusion_det_runtime.py"
             " --runtime OLD --output NEW")


def validate_runtime_frames(runtime):
    """Check names and the upright point-cloud -> Ego pose without modifying it."""
    reject_legacy_frame_keys(runtime)
    for key in ("point_cloud_frame_id", "ego_frame_id"):
        _require(isinstance(runtime.get(key), str) and runtime[key], key + " must be a nonempty string")
    key = "T_ego_from_point_cloud"
    pose = runtime.get(key)
    _require(isinstance(pose, list) and len(pose) == 7 and
             all(type(v) in (int, float) and math.isfinite(v) for v in pose),
             key + " must be finite [tx,ty,tz,qw,qx,qy,qz]")
    w, x, y, z = pose[3:]
    norm = math.hypot(w, x, y, z)
    _require(math.isfinite(norm) and abs(norm - 1) < 1e-5, key + ": invalid unit quaternion")
    # Match Transform()/ValidateConfig(): Float32 matrix, no quaternion normalization.
    for value in pose[:3]:
        float32(value)
    cross_z = [float32(2*(x*z-w*y)), float32(2*(y*z+w*x)),
               float32(2*(x*z+w*y)), float32(2*(y*z-w*x))]
    _require(all(abs(v) < 1e-5 for v in cross_z) and float32(1-2*(x*x+y*y)) > .99999,
             key + " must preserve upright boxes (translation + Yaw only)")


def checked_product(values):
    value = 1
    for v in values:
        _require(type(v) is int and v > 0 and value <= (2**31-1)//v,
                 "Invalid or overflowing dimensions")
        value *= v
    return value


def float32(value):
    try:
        result=struct.unpack('f',struct.pack('f',value))[0]
    except (OverflowError,struct.error,TypeError) as exc:
        raise ValueError('Value is not finite Float32') from exc
    _require(math.isfinite(result), 'Value is not finite Float32')
    return result


def validate_spec(s):
    _require(isinstance(s, dict), "Missing model_spec")
    dims = dict(grid_size=3, sparse_shape=3, image_size=2, feature_size=2,
                bev_shape=2, max_voxels=2, sparse_dense_shape=5)
    for key, size in dims.items():
        _require(isinstance(s.get(key), list) and len(s[key]) == size, "Missing/invalid model_spec."+key)
        if key == 'max_voxels':
            for value in s[key]: checked_product([value])
        else: checked_product(s[key])
    for key in ('num_views', 'camera_channels', 'num_classes', 'num_queries',
                'hidden_channels', 'lidar_channels', 'max_points', 'out_size_factor', 'nms_kernel_size'):
        checked_product([s.get(key)])
    for key, size in dict(point_cloud_range=6, voxel_size=3, dbound=3,
                          post_center_range=6, pc_range=2).items():
        _require(isinstance(s.get(key), list) and len(s[key]) == size and
                 all(type(v) in (int, float) and math.isfinite(v) and abs(v)<=3.4028234663852886e38 for v in s[key]),
                 "Missing/invalid model_spec."+key)
    for key in ('voxel_size',):
        _require(all(float32(v)>0 for v in s[key]), 'Invalid Float32 '+key)
    _require(s.get('point_features') == 5, "Expected five point fields")
    for a in range(3):
        _require(s['voxel_size'][a] > 0 and math.isclose(
            (s['point_cloud_range'][a+3]-s['point_cloud_range'][a])/s['voxel_size'][a], s['grid_size'][a], rel_tol=1e-6),
            "Point range/voxel/grid mismatch")
    _require(s['sparse_shape'][1:] == s['grid_size'][1::-1] and
             s['sparse_shape'][0] >= s['grid_size'][2], "Sparse input grid mismatch")
    _require(s['pc_range'] == s['point_cloud_range'][:2], "Decode origin mismatch")
    _require([v*s['out_size_factor'] for v in s['bev_shape'][::-1]] == s['grid_size'][:2], "BEV grid mismatch")
    dense=s['sparse_dense_shape']
    _require(dense[0] == 1 and dense[1]*dense[2] == s['lidar_channels'] and dense[3:] == s['bev_shape'], "Sparse Z fold mismatch")
    _require(len(s.get('classes', [])) == s['num_classes'] and len(set(s['classes'])) == s['num_classes'] and
             all(isinstance(v,str) and v for v in s['classes']), "Invalid spec classes")
    slots=s.get('camera_slots', [])
    _require(len(slots) == s['num_views'] and len(set(slots)) == len(slots) and all(isinstance(v,str) and v for v in slots), "Invalid camera slots")
    k=s['nms_kernel_size']
    _require(k>=3 and k%2==1 and k<=min(s['bev_shape']), "Invalid local-max kernel")
    _require(s['num_queries']<=checked_product([s['num_classes'], *s['bev_shape']]), "Too many queries")
    _require(all(a<=b for a,b in zip(s['post_center_range'][:3],s['post_center_range'][3:])), "Invalid decode range")
    threshold=s.get('score_threshold')
    _require('score_threshold' in s and (threshold is None or type(threshold) in (int,float) and math.isfinite(threshold) and math.isfinite(float32(threshold))), "Invalid model score threshold")
    bounds=s.get('pool_bounds')
    _require(isinstance(bounds,list) and len(bounds)==3, "Invalid pool_bounds")
    pool=[]
    for b in bounds:
        _require(len(b)==3 and all(math.isfinite(v) for v in b) and b[1]>b[0] and b[2]>0, "Invalid pool bounds")
        step=float32(b[2]); _require(step>0, 'Invalid Float32 pool step')
        float32(float32(b[0]+b[2]/2)-float32(step/2))
        cells=(b[1]-b[0])/b[2]
        _require(math.isclose(cells,round(cells),rel_tol=1e-6), "Nonintegral pooling grid")
        pool.append(round(cells))
    _require(pool[2]==1, "Only single-height camera pooling supported")
    d=s['dbound']; _require(d[0]<d[1] and d[2]>0, "Invalid dbound")
    depth=math.ceil((d[1]-d[0])/d[2])
    axes=s.get('frustum_axes')
    _require(isinstance(axes,dict) and set(axes)=={'x','y','depth'},
             "Missing frustum_axes; re-export this V2 model with the current exporter")
    for name,count in [('x',s['feature_size'][1]),('y',s['feature_size'][0]),('depth',depth)]:
        a=axes[name]
        _require(len(a)==count and all(type(v) in (int,float) and math.isfinite(v) for v in a) and
                 all(x<y for x,y in zip(a,a[1:])), "Invalid frustum axis: "+name)
    for name,end in [('x',s['image_size'][1]-1),('y',s['image_size'][0]-1)]:
        a=axes[name]; _require(a[0]==0 and (len(a)==1 or a[-1]==end), "Frustum endpoints mismatch")
    _require(all(math.isclose(v,d[0]+i*d[2],rel_tol=1e-6,abs_tol=1e-6) for i,v in enumerate(axes['depth'])), "Depth axis mismatch")
    for shape in ([s['num_views'],3,*s['image_size']], [s['num_views'],depth,*s['feature_size'],3],
                  [s['num_views'],s['camera_channels'],*s['feature_size']],
                  [s['camera_channels'],*pool], [s['num_classes'],s['num_queries']],
                  [s['hidden_channels'],*s['bev_shape']]):
        checked_product(shape)
    return s


def expected_ports(s):
    n,c,q=s['num_views'],s['num_classes'],s['num_queries']
    im=s['image_size']; ft=s['feature_size']; bev=s['bev_shape']
    pool=[round((b[1]-b[0])/b[2]) for b in s['pool_bounds']]
    return {
        'camera': ({'images':[n,3,*im], 'sparse_depth':[n,1,*im], 'camera_mask':[n]},
                   {'camera_features':[n,s['camera_channels'],*ft], 'depth_probabilities':[n,len(s['frustum_axes']['depth']),*ft]}),
        'bev_features': ({'camera_bev':[1,s['camera_channels'],pool[1],pool[0]], 'lidar_bev':[1,s['lidar_channels'],*bev]},
                         {'features':[1,s['hidden_channels'],*bev], 'local_scores':[1,c,*bev], 'dense_logits':[1,c,*bev]}),
        'query_decoder': ({'features':[1,s['hidden_channels'],*bev], 'local_scores':[1,c,*bev], 'query_ids':[1,q]},
                          {k:[1,ch,q] for k,ch in dict(heatmap=c,center=2,height=1,dim=3,rot=2,vel=2,score=c).items()})}


def port_layout(graph,role,name):
    if role=='outputs' and graph=='query_decoder':return 'BCQ'
    return dict(images='NCHW_RGB',sparse_depth='N1HW',camera_mask='camera_slot',
                camera_features='NCHW_image',depth_probabilities='NDHW_image',
                query_ids='BQ_flat_class_YX').get(name,'NCHW_YX')


def query_connections(m):
    if 'query_inputs' in m:
        return m['query_inputs']
    stages=[v for v in m['execution_plan'] if v['id']=='query_decoder']
    _require(len(stages)==1, "Expected one query_decoder stage")
    result={}
    for target,source in stages[0]['inputs'].items():
        if target=='query_ids': continue
        _require(source.startswith('bev_features.'), "Unsupported query connection")
        result[target]=source[len('bev_features.'):]
    return result


def validate_contract(m, deployment=False):
    if deployment:
        _require(m.get('kind')=='bevfusion_det' and type(m.get('deployment_format_version')) is int and m.get('deployment_format_version')==2,
                 "Expected BEVFusionDet deployment format 2; V1 is unsupported")
    else:
        _require(type(m.get('format_version')) is int and m.get('format_version')==2 and m.get('architecture')=='bevfusion_det',
                 "Expected BEVFusionDet export format 2; V1 is unsupported")
        _require(m.get('batch_size')==1, "Only batch 1 supported")
    s=validate_spec(m.get('model_spec'))
    _require(m.get('cameras',{}).get('slots')==s['camera_slots'], "Camera table/spec mismatch")
    _require(m.get('classes')==[dict(id=i,name=name) for i,name in enumerate(s['classes'])], "Class table/spec mismatch")
    graphs=m.get('graphs',{})
    _require(set(graphs)=={'camera','bev_features','query_decoder','lidar_sparse'}, "Unexpected graph layout")
    for graph,(inputs,outputs) in expected_ports(s).items():
        g=graphs[graph]
        _require(g.get('format')==('tensorrt' if deployment else 'onnx'), "Unexpected graph format: "+graph)
        for role,expected in [('inputs',inputs),('outputs',outputs)]:
            _require(set(g.get(role,{}))==set(expected), "Unexpected ports: "+graph+'.'+role)
            for name,shape in expected.items():
                p=g[role][name]
                if not deployment:
                    _require(p.get('layout')==port_layout(graph,role,name), 'Unsupported port layout: '+graph+'.'+name)
                _require(p.get('shape')==shape and p.get('dtype')==('int64' if name=='query_ids' else 'float32'), "Invalid port: "+graph+'.'+name)
    _require(graphs['lidar_sparse'].get('format')=='libspconv', "Sparse graph must use libspconv")
    _require(query_connections(m)=={'features':'features','local_scores':'local_scores'}, "Unsupported query connections")
    return m


def source_check(source):
    source=Path(source).resolve(strict=True)
    _require(not (source/'reference_only.json').exists(), "Reference-only package is not deployable")
    m=validate_contract(read_yaml(source/'export.yaml'))
    for name,g in m['graphs'].items():
        file=(source/g['file']).resolve(strict=True)
        _require(source in file.parents and file.is_file(), "Unsafe/missing graph asset: "+name)
    stages=m['execution_plan']
    ids=[v['id'] for v in stages]
    _require(len(ids)==len(set(ids)), 'Duplicate execution stage')
    expected_connections={
        'camera':dict(images='preprocess.images',sparse_depth='sparse_depth.sparse_depth',camera_mask='preprocess.camera_mask'),
        'bev_features':dict(camera_bev='pool.camera_bev',lidar_bev='lidar_cast.lidar_bev'),
        'query_decoder':dict(features='bev_features.features',local_scores='bev_features.local_scores',query_ids='select_queries.query_ids')}
    ordered=[]
    for v in stages:
        if v['backend']!='onnx': continue
        name=v['graph']
        _require(v['id']==name and v.get('inputs')==expected_connections.get(name), 'Unsupported graph connections: '+name)
        ordered.append(name)
    _require(ordered==['camera','bev_features','query_decoder'], "Unsupported execution order")
    sparse=m['graphs']['lidar_sparse']
    _require(len(sparse.get('inputs',{}))==1 and len(sparse.get('outputs',{}))==1, 'Invalid sparse graph ports')
    inp=next(iter(sparse['inputs'].values()));out=next(iter(sparse['outputs'].values()))
    _require(inp.get('dtype')=='float16' and inp.get('layout')=='MC' and len(inp.get('shape',[]))==2 and
             type(inp['shape'][0]) is int and 0<inp['shape'][0]<=m['model_spec']['max_voxels'][1] and inp['shape'][1]==5, 'Invalid sparse input port')
    _require(out.get('dtype')=='float16' and out.get('layout')=='NCHW_YX' and
             out.get('shape')==[1,m['model_spec']['lidar_channels'],*m['model_spec']['bev_shape']], 'Invalid sparse output port')
    implicit=sparse.get('implicit_inputs',{})
    _require(implicit.get('grid_size')==m['model_spec']['sparse_shape'] and implicit.get('batch_size')==1 and
             implicit.get('indices')=='int32 [M,4] BZYX', 'Sparse implicit input/spec mismatch')
    return m,ordered,'lidar_sparse',{'lidar_sparse':dict(format='libspconv',file=m['graphs']['lidar_sparse']['file'])}


def provenance(source):
    source=Path(source)
    m=read_yaml(source/'export.yaml')
    return dict(format_version=2, architecture='bevfusion_det', tool_version=m.get('tool_version'),
                export_sha256=hashlib.sha256((source/'export.yaml').read_bytes()).hexdigest())
