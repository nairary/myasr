import gdown
import os

os.makedirs("saved", exist_ok=True)

model_id = "12rWlzfRzJhdj4WQd3cfAf5K8zu3f5e0O" 
tokenizer_id = "1mTuC3D6MEaUfGKwoYHjqYcOoODA_hp6V"

gdown.download(id=model_id, output="saved/model_best.pth", quiet=False)
gdown.download(id=tokenizer_id, output="saved/bpe.model", quiet=False)

print("Weights downloaded (placeholder). Please set correct IDs above.")