from transformers import AutoTokenizer
import os
import shutil

base_model = "/root/autodl-tmp/models/Qwen3-14B"
new_model  = "/root/autodl-tmp/models/Qwen3-14B/Qwen/Qwen3-14B-with-special"

# 1) 先复制一个目录（如果空间紧张，也可以手动只复制 tokenizer 相关文件到原目录，但不如新目录稳）
if not os.path.exists(new_model):
    shutil.copytree(base_model, new_model)

# 2) 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained(new_model, trust_remote_code=True)

# 3) 添加 special tokens
special_tokens_dict = {
    "additional_special_tokens": ["<TEXT>", "<ASR>", "<EOM>"]
}
num_added = tokenizer.add_special_tokens(special_tokens_dict)
print("num_added =", num_added)

# 4) 保存完整 tokenizer 状态
tokenizer.save_pretrained(new_model)

# 5) 验证
tokenizer2 = AutoTokenizer.from_pretrained(new_model, trust_remote_code=True)
print("all special tokens:", tokenizer2.all_special_tokens)
print("tokenize:", tokenizer2.tokenize("A <TEXT> B <ASR> C <EOM>"))
print("ids:", tokenizer2.encode("A <TEXT> B", add_special_tokens=False))