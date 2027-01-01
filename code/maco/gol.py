import torch, os, logging, random, multiprocessing
import numpy as np
from parse import parse_args

def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


ARG = parse_args()
if ARG.deterministic:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

os.environ['NUMEXPR_MAX_THREADS'] = '16'
LOG_FORMAT = "%(asctime)s  %(message)s"
DATE_FORMAT = "%m/%d %H:%M"
if ARG.log is not None:
    logging.basicConfig(filename=ARG.log, level=logging.INFO, format=LOG_FORMAT, datefmt=DATE_FORMAT)
else:
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=DATE_FORMAT)

def pLog(s: str):
    logging.info(s)

device = torch.device('cpu' if ARG.gpu is None else f'cuda:{ARG.gpu}')
CORES = multiprocessing.cpu_count() // 4

SEED = ARG.seed
BATCH_SZ = ARG.batch
TEST_BATCH_SZ = ARG.testbatch
EPOCH = ARG.epoch
PATH = ARG.path
DATA_PATH = ARG.data_dir.expanduser().resolve()
FILE_PATH = './checkpoints/'
SLICE_NUM = ARG.slice_num
dataset = ARG.dataset
recent = ARG.recent
eval_sample = ARG.evalnegsample
patience = ARG.patience
n_items = 0
max_seq_len = 0

SAVE = ARG.save
LOAD = ARG.load
DEVICE = device
codebook_num = ARG.codebook_num
codebook_size = ARG.codebook_size
alpha = ARG.alpha
beta = ARG.beta
img_n_layers = ARG.img_n_layers
text_n_layers = ARG.text_n_layers

codebook_num_text = ARG.codebook_num_text
codebook_size_text = ARG.codebook_size_text
codebook_num_img = ARG.codebook_num_img
codebook_size_img = ARG.codebook_size_img
pLog(ARG)
pLog(device)

seed_torch(SEED)

if not os.path.exists(FILE_PATH):
    os.makedirs(FILE_PATH, exist_ok=True)

conf = {'lr': ARG.lr, 'decay': ARG.decay,  'n_layers': ARG.n_layers, 'n_heads': ARG.n_heads, 'hidden_size': ARG.hidden_size,'device':ARG.gpu,
        'inner_size': ARG.inner_size, 'hidden_dropout_prob': ARG.hidden_dropout_prob, 'attn_dropout_prob': ARG.attn_dropout_prob,'DEVICE': DEVICE,
        'hidden_act': ARG.hidden_act, 'layer_norm_eps': ARG.layer_norm_eps, 'initializer_range': ARG.initializer_range, 'loss_type': ARG.loss_type,
        "dataset": ARG.dataset
        }
