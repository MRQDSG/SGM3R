# 来源、许可与权重

- Point3R: https://github.com/YkiWu/Point3R ，本工作区冻结commit `f07af44ebd32c520e8102a51ad7d8564a1c25503`。源码见third_party/point3r，原LICENSE为CC BY-NC-SA4.0，保留原作者声明。
- CroCo及相关组件随Point3R源码保留，其LICENSE/NOTICE位于third_party/point3r/src/croco。各文件原版权声明不删除。
- Slot3R: https://github.com/Westlake-AGI-Lab/Slot3R ，冻结commit `0046ebae9bcf4235f1316c6648e7096ab7790b2b`。官方重建加载器/评估器位于third_party/slot3r/eval/mv_recon，原仓库LICENSE原样保留。
- SfM使用pycolmap3.11.1及COLMAP，其许可由各自项目提供；只声明依赖，不打包二进制库。
- Point3R权重、NeuralRGBD数据与GT不在本仓库。用户须依原作者许可自行取得。不因本仓库私有而改变原有许可义务。

本仓库整理的主方法代码与第三方派生内容采用根目录保留的非商业/署名/相同方式共享许可。研究数据记录不包含原始RGB/深度或模型权重；可视化为该工作区生成的稀疏预测展示。

## Release scope

Vendored sources include the model and point-cloud evaluator used by this release. Upstream training datasets, pretraining, stereo/flow examples and unrelated evaluation tasks are available in their respective upstream repositories.
