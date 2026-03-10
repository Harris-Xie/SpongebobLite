# SpongeBobLite
SpongeBob Pro的学习版，舍弃掉多卡、benchmark、flash attn优化、gradscale和torch编译，纯粹聚焦于LLM结构本身，共0.03B参数，主要以跑通pipeline为主。
## 模型结构（相较于Pro减小部分参数）

Decoder-only Transformer，默认配置约 **33M 参数**：
模型结构除了参数（如层数、hidden_size）不一样外，其余无区别
| 参数 | 默认值 |
|------|--------|
| hidden_size | 512 |
| num_layers | 8 |
| num_heads | 8 |
| num_kv_heads | 4（GQA） |
| vocab_size | 15000 |
| max_seq_len | 512 |

## 文件说明

```
model.py      # 模型定义（Attention / FFN / Block / SpongeBobLite）
pretrain.py   # 预训练：舍弃掉复杂的benchmark
sft.py        # 监督微调：
generate.py   # 推理：支持 pretrain / sft 两种模式
tokenizer_15k # 15000 词表的中文 tokenizer（和pro版本一致）
```

## 快速开始

### 1. 预训练
需要修改pretrain.py中的bin_path为咱们download下来的预训练数据地址即可。
```bash
python pretrain.py 
```

数据格式：`.bin`（uint16 numpy memmap）+ 同名 `.meta`（JSON，记录 shape 和 seq_len）。

### 2. 监督微调（SFT）
需要修改sft.py中的--jsonl_path、--tokenizer_path、--from_pretrain
```bash
python sft.py 
```

对话数据格式（jsonl，每行一条）：

```json
{"conversations": [
  {"role": "user",      "content": "你好"},
  {"role": "assistant", "content": "你好！有什么可以帮你的吗？"}
]}
```

### 3. 推理
需要修改--mode参数为sft或pretrain，以及修改--ckpt参数为加载的模型地址
```bash

python generate.py 

```

运行后进入交互循环，输入 prompt 回车生成，`q` 退出。

## 依赖

```
torch >= 2.0
transformers
numpy
```
