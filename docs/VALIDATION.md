# 0.2.0 验证记录

本次环境：Debian 13 x86_64，GCC 14.2、Clang 17、CMake 3.31.6。没有nvcc/NVIDIA GPU/TensorRT开发环境，也没有yaml-cpp开发包；本记录不宣称已在Ubuntu22.04或Jetson运行。GitHub CI是否通过以具体commit的Actions结果为准，不能把工作流文件存在当作通过。

## 已实际执行

| 项目 | 结果 |
|---|---|
| GCC Release + 严格警告 Mock构建 | 通过 |
| Mock CTest：centerpoint_core/mock_contract/lidar_mock_contract/mock_demo | 4/4通过 |
| Clang Debug + ASan/UBSan + 严格警告，同4项 | 4/4通过，未报告Sanitizer错误 |
| 正式no-backend构建/CLI编译 | 通过；不代表真实CenterPoint已编译 |
| no-backend CTest：centerpoint_core/unavailable_contract | 2/2通过 |
| Mock安装后的独立CMake消费者 | 构建/链接/运行通过 |
| no-backend安装后的独立消费者 | 通过，确认NotSupported而非Mockfallback |
| 公共头文件独立包含 | 构建通过 |
| 硬件reference工具host翻译单元语法检查 | 通过，不链接GPU后端 |
| hardware shell脚本语法检查 | 通过，不代表已执行硬件测试 |

现有Mock回归源码保留；新增Core测试包括字段混合类型/非对齐访问/默认字段/容量、模型平面转换、Top-K顺序差异、同分稳定排序、速度随NMS保留、物理速度旋转、无效速度、IoU/IoMin、Circle单位、分组后映射、self_box及形状折叠。CPU多边形NMS并未与旧GPU实现实测比较。

## 本环境未执行

| 项目 | 原因/要求 |
|---|---|
| YAML配置测试 | 缺yaml-cpp开发包；测试源码已提供，装依赖或CI执行后才可记通过 |
| CUDA/TensorRT/libspconv后端编译 | 无相关编译/开发环境 |
| GPU合成单元测试 | 无GPU，不计为通过 |
| 同次真实Head CPU/GPU对照 | 无模型Engine/推理环境 |
| 训练参考Golden Data/旧部署回归 | 未提供已核验参考输出 |
| Ubuntu22.04 x86 GPU、Jetson Orin | 未实机执行 |
| GPU故障、真实多实例并发、长时资源/性能 | 未实测 |
| GPU生产包、DEB正式发布 | 尚未验收，不发布 |

## 复现本地可执行检查

```sh
cmake -S . -B build-mock -DPERCEPTION_BUILD_MOCK=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-mock -j
(cd build-mock && ctest --output-on-failure)

cmake -S . -B build-empty -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_STRICT_WARNINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-empty -j
(cd build-empty && ctest --output-on-failure)
```

硬件命令见CENTERPOINT_VOXEL.md。平台验收须记录成功/失败/跳过、模型及依赖版本；不能用接口编译、CPU Mock、stub检查或同源数学对照代替独立模型正确性。
