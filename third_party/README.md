# 第三方来源与许可

## 改编源码

参考 `permanentchange/lidar-inference-tool@9e7d2f759f05c182f9bb85749957b8b957a72cad`：

| SDK 实现 | 来源 |
|---|---|
| centerpoint_voxel/voxelize.cu | third_party/voxelize/voxelization_kernel.cu |
| core.cpp / decode_math.hpp / decode.cu | src/pillar_runtime.cpp、src/pillar_postprocess/pillar_postprocess.cu |
| runtime.cpp 中 Head 形状适配 | src/trt_engine.cpp |

相关版权和 MIT 声明保留于 [licenses/](licenses/)。SDK 不链接原应用或其 C ABI。当前算法行为见 [CenterPoint 模型契约](../docs/CENTERPOINT_VOXEL.md)。

## libspconv

仓库内 [libspconv/](libspconv/) 包含配套 include、parser、lib。复制来源提交记录在 [SOURCE_COMMIT](libspconv/SOURCE_COMMIT)（`eaafddcae0ef8d6f0b2eb89bccf4b35be6866fa2`）。当前仓库仅内置 x86_64 / aarch64 的 CUDA 12.8 变体；aarch64 CUDA 12.6 目录为经 Orin 环境使用的 12.8 库软链接。其他 CUDA 版本的预编译库不在本仓库交付，使用者须显式提供并验证兼容的 `SPCONV_LIBRARY`。

默认构建使用仓库内分发包，允许显式指定匹配的其他分发。含稀疏后端的普通安装保留所选库路径；相应 DEB 只复制当前选定的 libspconv.so，供应商二进制不修改。GRAE-only 不依赖或打包 libspconv。详见 [构建指南](../docs/BUILD_AND_RUN.md) 和 [DEB 打包](../docs/PACKAGING.md)。

## 授权

项目整体许可证尚未确定；已有改编源码的许可不自动覆盖 libspconv 二进制、模型或其他依赖。对外分发前须明确项目许可证、内置 libspconv 二进制的再分发权限，以及 `tests/data/bevfusion/` 中图像/点云的样本授权。模型权重、TensorRT Engine 不随仓库或 DEB 发布；**仓库包含少量用于测试的点云和图像**，不能声称完全不包含传感器数据。
