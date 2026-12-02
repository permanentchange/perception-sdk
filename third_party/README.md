# 来源与第三方依赖

## 改编源码

基线：permanentchange/lidar-inference-tool `9e7d2f759f05c182f9bb85749957b8b957a72cad`。

| 新实现 | 主要参考来源 |
|---|---|
| centerpoint_voxel/voxelize.cu | third_party/voxelize/voxelization_kernel.cu：hash/scatter/mean、BZYX索引 |
| core.cpp / decode_math.hpp / decode.cu | src/pillar_runtime.cpp、src/pillar_postprocess/pillar_postprocess.cu：解码、Top-K、类别分组NMS语义 |
| runtime.cpp / NormalizeHeadShape | src/trt_engine.cpp：加载、Head检查及NCDHW折叠逻辑 |

这些是选择性源码/计算逻辑改编，不是逐文件原样拷贝。已删除旧C API、Pillar执行分支、旧缓冲区响应体系和abort宏；新的旋转IoU裁剪与CPU NMS是小规模候选的独立实现，数值和性能需参考对照。相关MIT声明在licenses目录保留。没有将整个项目擅自重新许可。

## 外部libspconv

SPCONV_ROOT指向独立安装的匹配版本libspconv分发目录（如$PWD/third_party/libspconv），包含include/spconv、parser及lib；禁止将其他感知SDK仓库作为构建前提。parser和protobuf在构建目录编译，不版本化生成文件或复制所有二进制。本项目仅链接libspconv，不链接旧libinference.so。CUDA主版本选择采用用户针对其分发包确认的兼容规则，不宣称任何其他厂商分发包同样兼容。

部署时保持libspconv、TensorRT、CUDA、Protobuf、yaml-cpp可由动态链接器找到。普通源码安装不复制这些二进制；DEB 模式仅打包选定的 libspconv.so 至私有目录，其他 GPU 依赖独立部署。打包不意味着获得再分发授权。若二进制没有正确SONAME，需要在目标机检查readelf/ldd，不能忽略绝对DT_NEEDED路径。

模型样例只含配置，权重和测试数据需独立提供、核验来源和许可。
