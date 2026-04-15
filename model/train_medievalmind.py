# MedievalMind 50M model — 4GB GPU config

out_dir = 'out-medievalmind'
eval_interval = 500
eval_iters = 200
log_interval = 10

always_save_checkpoint = True

wandb_log = False

# data
dataset = 'medievalmind'
gradient_accumulation_steps = 32
batch_size = 2
block_size = 1024

# model 50M params: 6 layers, 8 heads, embed 512
n_layer = 6
n_head = 8
n_embd = 512
dropout = 0.1

# optimizer
learning_rate = 3e-4
max_iters = 20000
lr_decay_iters = 20000
min_lr = 3e-5
warmup_iters = 2000
weight_decay = 0.1
beta2 = 0.99

# memory optimization for 4GB VRAM
dtype = 'float16'
compile = False  # Triton not available on Windows
device = 'cuda'
