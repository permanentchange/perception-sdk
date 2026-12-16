"""Small asymmetric, explicit V2 model used by deployment tool tests."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from bevfusion_det.bevfusion_det_contract import expected_ports, validate_spec, port_layout


def model_spec():
    return validate_spec(dict(
        point_cloud_range=[1,-3,-1,6,0,1], voxel_size=[.25,.25,.5],grid_size=[20,12,4],
        max_points=2,max_voxels=[4,6],point_features=5,sparse_shape=[5,12,20],
        sparse_dense_shape=[1,2,2,6,10],num_views=2,image_size=[8,12],feature_size=[2,3],
        camera_channels=3,dbound=[2.,5.,1.],pool_bounds=[[1,6,.5],[-3,0,.5],[-1,1,2]],
        norm_mean=[1.,2.,3.],norm_std=[2.,4.,8.],crop_keep=.8,classes=['a','b','c'],
        num_classes=3,num_queries=7,hidden_channels=8,nms_kernel_size=3,bev_shape=[6,10],
        lidar_channels=4,post_center_range=[1,-3,-1,6,0,1],pc_range=[1,-3],out_size_factor=2,
        score_threshold=.2,camera_slots=['left','right'],
        frustum_axes=dict(x=[0.,5.5,11.],y=[0.,7.],depth=[2.,3.,4.])))


def manifest(deployment=False):
    s=model_spec()
    graphs={}
    for name,(inputs,outputs) in expected_ports(s).items():
        graphs[name]=dict(file=name+('.engine' if deployment else '.onnx'),
            format='tensorrt' if deployment else 'onnx',
            **{role:{k:dict(shape=shape,dtype='int64' if k=='query_ids' else 'float32',reference=k,layout=port_layout(name,role,k))
                     for k,shape in ports.items()} for role,ports in [('inputs',inputs),('outputs',outputs)]})
    graphs['lidar_sparse']=dict(file='lidar_sparse.onnx',format='libspconv',
        inputs={'input':dict(shape=[3,5],dtype='float16',layout='MC')},
        outputs={'output':dict(shape=[1,s['lidar_channels'],*s['bev_shape']],dtype='float16',layout='NCHW_YX')},
        implicit_inputs=dict(grid_size=s['sparse_shape'],batch_size=1,indices='int32 [M,4] BZYX'))
    m=dict(model_spec=s,graphs=graphs,cameras=dict(slots=list(s['camera_slots'])),
           classes=[dict(id=i,name=n) for i,n in enumerate(s['classes'])],
           query_inputs={'features':'features','local_scores':'local_scores'},
           execution_plan=[dict(id=n,backend='onnx',graph=n,inputs=connections) for n,connections in [
             ('camera',dict(images='preprocess.images',sparse_depth='sparse_depth.sparse_depth',camera_mask='preprocess.camera_mask')),
             ('bev_features',dict(camera_bev='pool.camera_bev',lidar_bev='lidar_cast.lidar_bev')),
             ('query_decoder',dict(features='bev_features.features',local_scores='bev_features.local_scores',query_ids='select_queries.query_ids'))]])
    if deployment:m.update(kind='bevfusion_det',deployment_format_version=2,source_provenance=dict(export_sha256='example'))
    else:m.update(format_version=2,architecture='bevfusion_det',batch_size=1,tool_version='2.0.0')
    return m
