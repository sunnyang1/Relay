# 交接 01　先校准执行者

研究目标是检验换人后能否靠过去的事件保住可用判断、根据新反馈修订，再交给下一任。校准只用于确认存在有意义的能力切换。

采用 [Larson 等人，EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1131/) 的 [CLINC150](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de/data) 英语众包意图分类资料，[CC BY 3.0](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE)。排除范围外请求，按官方顺序把 10 个领域各分成 3 个五分类服务台。交付时已知服务台。训练、验证和测试三个集合中去除小写字母数字规范化后重名的所有请求。验证集每意图取哈希顺序前 3 条，共 450 条。每个台每轮五种意图各一条，选项代码独立按台和轮次洗牌，所有模型同题同顺序，单条独立输入。

[Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a)、[SmolLM2 1.7B Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/tree/2d4a76a30b4af41ecd395c35725ac11688d4cfe4)、[Qwen2.5-Coder 3B Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/tree/f74adce6aa16316c625447af059dbebe4983757c) 使用各自的官方 GGUF 文件，摘要见 local.py。llama.cpp b12633 本地 CPU，关闭思考，原生聊天模板，约束输出单个字母，取首答。验证集正确数最高者为 A，最低者为 B，余者为 C。同分按模型短名升序排列。A 与 B 差至少 8 个百分点才进入切换研究。C 高于 B 至少 5 点才列为相对 B 更强的接任者。中断或缺测不得改用另一种模型补齐。只允许在未获得任何答卷的技术启动故障后纠正配置。

验证题不进入学习和正式评估。这里的三者是不同产品、不同量化的本地执行者，无法代表同一在线模型的真实版本退化，也无法排除公开语料的预训练重叠。
