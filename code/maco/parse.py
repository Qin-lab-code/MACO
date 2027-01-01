import argparse
from pathlib import Path

def parse_args() -> argparse.Namespace:
    """读取 MACO 的运行参数。"""
    parser = argparse.ArgumentParser(description="MACO for multimodal sequential recommendation")
    parser.add_argument('--dataset', type=str, default='Amazon_Beauty',
                        help="dataset subdirectory (default: Amazon_Beauty)")
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[2] / 'dataset',
                        help="root containing the dataset subdirectory (default: repository dataset)")
    parser.add_argument('--metrics-json', type=Path,
                        help="optional file for the validation-selected test metrics")
    parser.add_argument('--n_layers', type=int, default=4,
                        help='n_layers')
    parser.add_argument('--n_heads', type=int, default=2,
                        help='n_heads')
    parser.add_argument('--hidden_size', type=int, default=128,
                        help='hidden_size')
    parser.add_argument('--inner_size', type=int, default=128,
                        help='inner_size')
    parser.add_argument('--hidden_dropout_prob', type=float, default=0.1,
                        help='hidden_dropout_prob')
    parser.add_argument('--attn_dropout_prob', type=float, default=0.1,
                        help='attn_dropout_prob')
    parser.add_argument('--hidden_act', type=str, default='gelu',
                        help='hidden_act')
    parser.add_argument('--layer_norm_eps', type=float, default=1e-12,
                        help='layer_norm_eps')
    parser.add_argument('--initializer_range', type=float, default=0.02,
                        help='initializer_range')
    parser.add_argument('--loss_type', type=str, default='CE',
                        help="loss_type ['BPR', 'CE']")

    parser.add_argument('--epoch', type=int, default=200,
                        help='training epoch')
    parser.add_argument('--batch', type=int, default=128,
                        help="the batch size for training procedure")
    parser.add_argument('--slice_num', type=int, default=2,
                        help="number of time slices")
    parser.add_argument('--testbatch', type=int, default=128,
                        help="the batch size of users for testing")
    parser.add_argument('--evalnegsample', type=int, default=100,
                        help="num of negative samples when evaluation, -1 means use all negative items")
    parser.add_argument('--pretrain', action='store_true', default=False,
                        help="if use pretrain embeddings")
    parser.add_argument('--lr', type=float, default=0.001,
                        help="learning rate")
    parser.add_argument('--decay', type=float, default=1e-3,
                        help="weight decay for l2 normalizaton")
    parser.add_argument('--patience', type=int, default=3,
                        help="early stop patience")
    parser.add_argument('--path', type=str, default="./checkpoints",
                        help='path to save weights')
    parser.add_argument('--recent', action='store_true', default=False,
                        help="if sample the most recent neighbors")
    parser.add_argument('--log', type=str, default=None,
                        help="log file path")
    parser.add_argument('--save', action='store_true', default=False)
    parser.add_argument('--load', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=2027,
                        help='random seed')
    parser.add_argument('--deterministic', action='store_true',
                        help='require deterministic PyTorch operations')
    parser.add_argument('--gpu', type=str, default='0',
                        help='training device')
    
    parser.add_argument('--prerec_num', type=int, default=2,
                        help='pretrain REC')
    parser.add_argument('--prerq_num', type=int, default=50,
                        help='pretrain RQ')
    parser.add_argument('--codebook_num', type=int, default=1,
                        help='codebook num')
    parser.add_argument('--codebook_size', type=int, default=100,
                        help='codebook embedding size')
    
    parser.add_argument('--codebook_num_text', type=int, default=5,
                        help='codebook num')
    parser.add_argument('--codebook_size_text', type=int, default=100,
                        help='codebook embedding size')
    
    parser.add_argument('--codebook_num_img', type=int, default=5,
                        help='codebook num')
    parser.add_argument('--codebook_size_img', type=int, default=100,
                        help='codebook embedding size')
    
    parser.add_argument('--alpha', type=float, default=0.2,
                        help='text weight')
    parser.add_argument('--beta', type=float, default=0.2,
                        help='Img weight')
    parser.add_argument('--text_n_layers', type=int, default=4,
                    help='n_layers')
    parser.add_argument('--img_n_layers', type=int, default=4,
                help='n_layers')
    return parser.parse_args()
