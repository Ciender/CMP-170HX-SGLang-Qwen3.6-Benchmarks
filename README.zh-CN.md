# CMP 170HX + SGLang + Qwen3.6-27B 推理测试

[English](README.md) | [简体中文](README.zh-CN.md)

本仓库汇总两张 CMP 170HX 在 SGLang 0.5.16 上运行
`Qwen3.6-27B-INT8-W8A8` 的单卡测试结果。主页面只展示两张卡最重要的并列数据；
完整测试矩阵、参数和复现说明分别放在各自的详情页。

| 测试卡 | 完整结果 | 数据作者 |
| --- | --- | --- |
| CMP 170HX 10G（40 GiB） | [10G 详细测试](CMP-170HX-10G.zh-CN.md) | Ciender |
| CMP 170HX 8G（64 GiB） | [8G 详细测试](CMP-170HX-8G.zh-CN.md) | 9527 vincentdim |

## 主要结论

- CMP 170HX 10G：单请求下，与 **MTP 关闭**相比，**MTP 开启**在有效的
  1K-20K 输入、1K-8K 输出矩阵中将端到端生成吞吐提升 **1.79x-2.27x**；
  最大并发 4 的五个有效用例提升 **1.65x-1.89x**。
- CMP 170HX 8G：相同口径下，**MTP 开启**相对 **MTP 关闭**的单请求提升为
  **2.07x-2.82x**，最大并发 4 提升为 **2.07x-2.54x**。
- MTP 优化的是生成阶段，不会加速 prompt prefill。两张卡在 MTP 开启后，
  六个 prefill 点的 TTFT 均高于 MTP 关闭状态。
- 两张卡在 MTP 关闭时的单请求吞吐只相差约 0.8%-10.4%；MTP 开启时，8G
  数据高出约 19.6%-50.5%。8G 数据中的 MTP 接受长度为 4.00，本机 10G
  数据为 2.91-3.50，这是 MTP 开启结果差距明显扩大的直接线索。
- 这些数据适合比较同一张卡上 MTP 开启与关闭的收益，也适合观察两次测试的结果差异；
  它们不是只改变原始显存规格的严格硬件 A/B，不能把差值直接归因于 10G 或 8G。

## 单请求生成对照

下表为端到端生成吞吐，单位均为 `output tok/s`。数值包含首 token 等待时间；
每个完整矩阵 cell 重复 3 次。

| 输入 / 输出 tokens | 10G，MTP 关闭 | 10G，MTP 开启 | 10G MTP 加速比 | 8G，MTP 关闭 | 8G，MTP 开启 | 8G MTP 加速比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 / 8192 | 41.62 | 90.26 | 2.17x | 42.15 | 116.29 | 2.76x |
| 4096 / 8192 | 41.19 | 91.74 | 2.23x | 41.61 | 113.97 | 2.74x |
| 8192 / 8192 | 40.67 | 92.36 | 2.27x | 41.00 | 111.54 | 2.72x |
| 20480 / 1024 | 33.68 | 60.38 | 1.79x | 34.82 | 72.21 | 2.07x |

完整的 10 个单请求组合见 [10G 详细测试](CMP-170HX-10G.zh-CN.md#单请求生成)，
以及 [8G 详细测试](CMP-170HX-8G.zh-CN.md#单请求生成)。

## 最大并发 4 对照

下表为 4 个并发请求的服务器聚合生成吞吐，单位均为 `output tok/s`；每个 cell
完成 20 个请求。

| 每请求输入 / 输出 tokens | 10G，MTP 关闭 | 10G，MTP 开启 | 10G MTP 加速比 | 8G，MTP 关闭 | 8G，MTP 开启 | 8G MTP 加速比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 / 512 | 134.87 | 222.57 | 1.65x | 148.24 | 308.74 | 2.08x |
| 2048 / 1024 | 142.78 | 254.04 | 1.78x | 149.35 | 367.00 | 2.46x |
| 2048 / 2048 | 146.73 | 269.31 | 1.84x | 150.26 | 382.14 | 2.54x |
| 4096 / 512 | 92.11 | 174.34 | 1.89x | 95.06 | 196.39 | 2.07x |
| 4096 / 1024 | 100.23 | 179.24 | 1.79x | 102.58 | 239.23 | 2.33x |

## Prefill 对照

每个请求只生成 1 token。这里的输入吞吐是完整请求窗口内处理的 prompt tokens，
不是隔离的 prefill kernel 峰值，单位为 `input tok/s`。

| 输入 tokens | 10G，MTP 关闭 | 10G，MTP 开启 | 8G，MTP 关闭 | 8G，MTP 开启 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 2326.17 | 2119.08 | 2934.21 | 2491.91 |
| 2048 | 4428.56 | 4122.16 | 4685.19 | 3564.12 |
| 4096 | 4561.56 | 4296.73 | 4783.56 | 4486.13 |
| 8192 | 4460.70 | 4245.31 | 4670.07 | 4454.42 |
| 12288 | 4356.72 | 4142.83 | 4539.20 | 4328.31 |
| 20480 | 4112.76 | 3911.91 | 4280.87 | 4099.29 |

## 真实数据集对照

最大并发 1 为端到端生成吞吐，最大并发 4 为服务器聚合生成吞吐，单位均为
`output tok/s`。

| 工作负载 | 最大并发 | 10G，MTP 关闭 | 10G，MTP 开启 | 10G MTP 加速比 | 8G，MTP 关闭 | 8G，MTP 开启 | 8G MTP 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ShareGPT | 1 | 40.513 | 75.597 | 1.87x | 43.097 | 111.273 | 2.58x |
| ShareGPT | 4 | 133.585 | 224.174 | 1.68x | 149.785 | 336.621 | 2.25x |
| LongBench-v2，生成 10 tokens | 1 | 2.219 | 2.181 | 0.98x | 2.114 | 2.185 | 1.03x |
| LongBench-v2，固定生成 512 tokens | 1 | 30.308 | 48.194 | 1.59x | 29.912 | 54.706 | 1.83x |

LongBench-v2 的 10-token 短答案用例主要测到长 prompt 的 prefill 时间，因此不能用
这一行判断持续 decode 吞吐。固定生成 512 tokens 的结果更能体现 MTP 对生成阶段的收益。

## 如何测试

复制示例配置，填写 SGLang、模型、context、MTP 和功率参数，然后运行标准管线：

```bash
cp configs/benchmark.example.env /tmp/my-benchmark.env
sudo -E scripts/run-standard-suite.sh /tmp/my-benchmark.env
```

管线会读取服务实际 token pool，自动计算每个输入/输出/并发组合是否能运行；小显存
机器保留容量跳过项，大显存机器继续运行 extended 长上下文矩阵。结果位于
`runs/<RUN_ID>/`，包含 metadata、容量/显存/KV 记录、CSV、Markdown 和 PDF。
自定义模型及完整字段说明见
[`测试与发布规范`](CMP-170HX-Benchmark-Protocol.zh-CN.md)；AI agent 必须同时遵守
[`AGENTS.md`](AGENTS.md)。容量规划、CSV/Markdown/PDF 生成已通过离线 fixture；
新通用启动与执行器仍需用首个真实模型 run 完成端到端验收。

## 如何理解两张卡的差异

最终显存容量决定模型、KV/GDN state、CUDA Graph、上下文和并发能否装下，但相同
token pool 已经能装下时，空闲显存不会直接变成计算吞吐。这里，MTP 关闭结果很接近，
而 MTP 开启结果的差距明显扩大；同时 8G 数据的接受长度为 4.00，10G 数据为
2.91-3.50。更高的接受长度意味着每次 target verification 能确认更多 draft
tokens，完成相同输出所需的 speculative cycles 更少。

两次测试仍可能存在 SGLang 代码、固件、持续频率、HBM、散热和平台状态差异。
所以并列表格展示的是两次实测之间的差值，不证明原始 8G 规格或最终 64 GiB 容量
本身带来了对应的速度提升。

## 仓库内容

```text
CMP-170HX-10G.zh-CN.md       10G 完整结果、环境、显存和复现方法
CMP-170HX-8G.zh-CN.md        8G 完整结果与遥测
scripts/                     启动、测试、监控和汇总脚本
configs/                     标准管线配置模板
runs/<run-id>/               自动生成的 metadata、计划、CSV、Markdown、PDF
environment/                 10G 测试环境记录
results/                     10G 汇总 CSV 与原始 NVML 遥测
```

完整执行与发布合同见
[`CMP-170HX-Benchmark-Protocol.zh-CN.md`](CMP-170HX-Benchmark-Protocol.zh-CN.md)。

## 许可证与致谢

Ciender 的原创部分采用 [Ciender Benchmark License 1.0（NO CLAUDE）](LICENSE)。
第三方材料沿用各自的许可，详见 [SGLang 原始许可证和版权声明](licenses/SGLang-Apache-2.0.txt)。
SGLang 由 [SGLang project](https://github.com/sgl-project/sglang)
开发；Qwen3.6、ShareGPT 和 LongBench-v2 遵循各自许可证。CMP 170HX 8G 测试数据由
9527 vincentdim 提供。
