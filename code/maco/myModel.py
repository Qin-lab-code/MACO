
import torch
from torch import nn
from torch_geometric.nn import GCNConv
# import gol
from Transformer import TransformerEncoder
from BPRLoss import BPRLoss


from torch.nn import Module, Parameter
import torch.nn.functional as F
import numpy as np
from rqvae import RqVae

def trans_to_cuda(variable):
    if torch.cuda.is_available():
        return variable.cuda()
    else:
        return variable
    
from itertools import combinations
from math import comb
def calculate_shapley_values(losses, modalities):
    """
    根据每个模态的边际贡献计算Shapley值。

    参数：
        losses (dict): 字典，其中键是模态组合（元组），值是对应的总损失。
        modalities (list): 包含所有模态名称的列表。

    返回：
        dict: 每个模态的Shapley值。
    """
    losses = {tuple(sorted(coalition)): value for coalition, value in losses.items()}
    shapley_values = {mod: 0.0 for mod in modalities}
    num_modalities = len(modalities)

    for mod in modalities:
        marginal_contributions = []
        for coalition_size in range(num_modalities):
            for coalition in combinations([m for m in modalities if m != mod], coalition_size):
                with_mod = tuple(sorted(coalition + (mod,)))
                without_mod = tuple(sorted(coalition))
                marginal_contribution = losses.get(with_mod, 0) - losses.get(without_mod, 0)
                weight = 1 / (num_modalities * comb(num_modalities - 1, coalition_size))
                marginal_contributions.append(weight * marginal_contribution)
        shapley_values[mod] = sum(marginal_contributions)

    return shapley_values



class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(self, hidden_size, activate="relu", head_num=2, dropout=0, initializer_range=0.02):
        super(MultiHeadSelfAttention, self).__init__()
        self.config = list()

        self.hidden_size = hidden_size

        self.head_num = head_num
        if (self.hidden_size) % head_num != 0:
            raise ValueError(self.head_num, "error")
        self.head_dim = self.hidden_size // self.head_num

        self.query = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.key = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.value = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.concat_weight = torch.nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        torch.nn.init.normal_(self.query.weight, 0, initializer_range)
        torch.nn.init.normal_(self.key.weight, 0, initializer_range)
        torch.nn.init.normal_(self.value.weight, 0, initializer_range)
        torch.nn.init.normal_(self.concat_weight.weight, 0, initializer_range)
        self.dropout = torch.nn.Dropout(dropout)

    def dot_score(self, encoder_output):
        query = self.dropout(self.query(encoder_output))
        key = self.dropout(self.key(encoder_output))
        # head_num * batch_size * session_length * head_dim
        querys = torch.stack(query.chunk(self.head_num, -1), 0)
        keys = torch.stack(key.chunk(self.head_num, -1), 0)
        # head_num * batch_size * session_length * session_length
        dots = querys.matmul(keys.permute(0, 1, 3, 2)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float))
        #         print(len(dots),dots[0].shape)
        return dots

    def forward(self, encoder_outputs, mask=None):
        attention_energies = self.dot_score(encoder_outputs)
        value = self.dropout(self.value(encoder_outputs))

        values = torch.stack(value.chunk(self.head_num, -1))

        if mask is not None:
            eye = torch.eye(mask.shape[-1]).to('cuda')
            new_mask = torch.clamp_max((1 - (1 - mask.float()).unsqueeze(1).permute(0, 2, 1).bmm(
                (1 - mask.float()).unsqueeze(1))) + eye, 1)
            attention_energies = attention_energies - new_mask * 1e12
            weights = F.softmax(attention_energies, dim=-1)
            weights = weights * (1 - new_mask)
        else:
            weights = F.softmax(attention_energies, dim=2)

        # head_num * batch_size * session_length * head_dim
        outputs = weights.matmul(values)
        # batch_size * session_length * hidden_size
        outputs = torch.cat([outputs[i] for i in range(outputs.shape[0])], dim=-1)
        outputs = self.dropout(self.concat_weight(outputs))

        return outputs


class PositionWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_size, initializer_range=0.02):
        super(PositionWiseFeedForward, self).__init__()
        self.final1 = torch.nn.Linear(hidden_size, hidden_size * 4, bias=True)
        self.final2 = torch.nn.Linear(hidden_size * 4, hidden_size, bias=True)
        torch.nn.init.normal_(self.final1.weight, 0, initializer_range)
        torch.nn.init.normal_(self.final2.weight, 0, initializer_range)

    def forward(self, x):
        x = F.relu(self.final1(x))
        x = self.final2(x)
        return x



class TransformerLayer(torch.nn.Module):
    def __init__(self, hidden_size, activate="relu", head_num=4, dropout=0, attention_dropout=0,
                 initializer_range=0.02):
        super(TransformerLayer, self).__init__()
        self.dropout = torch.nn.Dropout(dropout)
        self.mh = MultiHeadSelfAttention(hidden_size=hidden_size, activate=activate, head_num=head_num,
                                         dropout=attention_dropout, initializer_range=initializer_range)
        self.pffn = PositionWiseFeedForward(hidden_size, initializer_range=initializer_range)
        self.layer_norm = torch.nn.LayerNorm(hidden_size)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, encoder_outputs, mask=None):
        encoder_outputs = self.layer_norm(encoder_outputs + self.dropout(self.mh(encoder_outputs, mask)))
        encoder_outputs = self.layer_norm(encoder_outputs + self.dropout(self.pffn(encoder_outputs)))
        return encoder_outputs

class ItemConv(Module):
    def __init__(self, layers, emb_size=100):
        super(ItemConv, self).__init__()
        self.emb_size = emb_size
        self.layers = layers
        self.w_item = {}
        for i in range(self.layers):
            self.w_item['weight_item%d' % (i)] = nn.Linear(self.emb_size, self.emb_size, bias=False)

    def forward(self, adjacency, embedding):
        values = adjacency.data
        indices = np.vstack((adjacency.row, adjacency.col))
        i = torch.LongTensor(indices)
        v = torch.FloatTensor(values)
        shape = adjacency.shape
        adjacency = torch.sparse.FloatTensor(i, v, torch.Size(shape))
        item_embeddings = trans_to_cuda(embedding)
        item_embedding_layer0 = item_embeddings
        final = [item_embedding_layer0]
        for i in range(self.layers):
            item_embeddings = trans_to_cuda(self.w_item['weight_item%d' % (i)])(item_embeddings)
            item_embeddings = torch.sparse.mm(trans_to_cuda(adjacency), item_embeddings)
            final.append(F.normalize(item_embeddings, dim=-1, p=2))
        # print(torch.tensor(final))
        final = torch.tensor(np.array([item.cpu().detach().numpy() for item in final]))
        item_embeddings = torch.sum(trans_to_cuda(final), 0)/(self.layers+1)
        return item_embeddings


import itertools
from torch.nn.functional import softmax

from torch.nn import Transformer


class Model(nn.Module):
    r"""
    SASRec is the first sequential recommender based on self-attentive mechanism.

    NOTE:
        In the author's implementation, the Point-Wise Feed-Forward Network (PFFN) is implemented
        by CNN with 1x1 kernel. In this implementation, we follows the original BERT implementation
        using Fully Connected Layer to implement the PFFN.
    """

    def __init__(self, config,adj=None,edge_sets=None):
        super(Model, self).__init__()
        # load parameters info
        self.n_layers = config.conf['n_layers']
        self.text_n_layers = config.text_n_layers
        self.img_n_layers = config.img_n_layers
        self.n_heads = config.conf['n_heads']
        self.hidden_size = config.conf['hidden_size']  # same as embedding_size
        self.inner_size = config.conf['inner_size']  # the dimensionality in feed-forward layer
        self.hidden_dropout_prob = config.conf['hidden_dropout_prob']
        self.attn_dropout_prob = config.conf['attn_dropout_prob']
        self.hidden_act = config.conf['hidden_act']
        self.layer_norm_eps = config.conf['layer_norm_eps']
        self.initializer_range = config.conf['initializer_range']
        self.loss_type = config.conf['loss_type']
        self.n_items = config.n_items
        self.max_seq_length = config.max_seq_len
        self.device = int(config.conf['device'])
        torch.cuda.set_device(self.device )
        self.oral_img_size = 128
        self.oral_text_size = 768
        self.dataset = config.conf['dataset']


        dataset_dir = config.DATA_PATH / self.dataset
        imgWeights = np.load(dataset_dir / 'img_features_AE_128.npy')
        self.image_embedding = nn.Embedding(self.n_items, self.oral_img_size)
        img_pre_weight =  np.vstack((np.zeros((1, imgWeights.shape[1])), np.array(imgWeights)))
        self.image_embedding.weight.data.copy_(torch.from_numpy(img_pre_weight))
        self.image_embedding.weight.requires_grad = False
        
        text_feature_file = 'text_features_cn.npy' if 'Bili' in self.dataset else 'text_features.npy'
        TextWeights = np.load(dataset_dir / text_feature_file)
        self.text_embedding = nn.Embedding(self.n_items, self.oral_text_size)
        text_pre_weight =  np.vstack((np.zeros((1, TextWeights.shape[1])), np.array(TextWeights)))
        self.text_embedding.weight.data.copy_(torch.from_numpy(text_pre_weight))
        self.text_embedding.weight.requires_grad = False

        self.id_pro_text = nn.Linear(self.hidden_size,self.oral_text_size)
        self.id_pro_img = nn.Linear(self.hidden_size,self.oral_img_size)

        # self.vae_n_layers = 5
        self.vae_n_layers = config.codebook_num
        self.vae_codebook_size = config.codebook_size
        
        self.vae_n_layers_text = config.codebook_num_text
        self.vae_codebook_size_text = config.codebook_size_text
        
        self.vae_n_layers_img = config.codebook_num_img
        self.vae_codebook_size_img = config.codebook_size_img
        
        # self.pro_text = nn.Linear(768,self.hidden_size)
        # self.pro_img = nn.Linear(128,self.hidden_size)
        
        # self.pro_in = nn.Linear(self.hidden_size*2,self.hidden_size)
        # self.pro_out = nn.Linear(self.hidden_size,self.hidden_size)

        # self.pro_text = nn.Linear(self.oral_text_size+self.hidden_size,self.hidden_size)
        # self.pro_img = nn.Linear(self.oral_img_size+self.hidden_size,self.hidden_size)
        self.rqVae_text = RqVae(
            input_dim=self.oral_text_size+self.hidden_size,
            # input_dim=self.oral_text_size,
            embed_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            codebook_size=self.vae_codebook_size,
            n_layers=self.vae_n_layers
            # codebook_size=self.vae_codebook_size_text,
            # n_layers=self.vae_n_layers_text
        )
        self.rqVae_img = RqVae(
            input_dim=self.oral_img_size+self.hidden_size,
            # input_dim=self.oral_img_size,
            embed_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            codebook_size=self.vae_codebook_size,
            n_layers=self.vae_n_layers
            # codebook_size=self.vae_codebook_size_img,
            # n_layers=self.vae_n_layers_img
        )
        # self.transformers = torch.nn.ModuleList([TransformerLayer(self.hidden_size, head_num=4, dropout=0.6,
        #                                                           attention_dropout=0,
        #                                                           initializer_range=0.02) for _ in
        #                                          range(4)])
        
        # define layers and loss
        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size)
        # self.item_embedding.weight.data = self.text_fea[:,:self.hidden_size]
        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        # self.trm_encoder = TransformerEncoder(
        #     n_layers=self.n_layers,
        #     n_heads=self.n_heads,
        #     hidden_size=self.hidden_size,
        #     inner_size=self.inner_size,
        #     hidden_dropout_prob=self.hidden_dropout_prob,
        #     attn_dropout_prob=self.attn_dropout_prob,
        #     hidden_act=self.hidden_act,
        #     layer_norm_eps=self.layer_norm_eps
        # )
        self.trm_encoder_text = TransformerEncoder(
            n_layers=self.text_n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps
        )
        self.trm_encoder_img = TransformerEncoder(
            n_layers=self.img_n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps
        )

        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        if self.loss_type == 'BPR':
            self.loss_fct = BPRLoss()
        elif self.loss_type == 'CE':
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        self.gamma = {'text': 1 / 3, 'structure': 1 / 3, 'img': 1 / 3}
        self.seq_adj = adj
        self.edge_sets = torch.LongTensor(edge_sets).cuda(device=self.device)
        self.GCN=GCNConv(self.hidden_size, self.hidden_size)
        self.lightGCN = ItemConv(2,emb_size=self.hidden_size)
        self.is_con = False
        # parameters initialization
        self.w_1 = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.w_2 = nn.Linear(self.hidden_size, 1)
        self.glu1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.glu2 = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        # self.alpha = 0.5
        # self.beta = 0.5
        self.output_gelu = nn.GELU()
        self.output_ln_text = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.output_ln_img = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)

        self.alpha = config.alpha
        self.beta = config.beta
        
        self.gatetext1 = nn.Linear(self.hidden_size* 2, self.hidden_size)
        self.gatetext2 = nn.Linear(self.hidden_size, 1)
        self.gateimg1 = nn.Linear(self.hidden_size* 2, self.hidden_size)
        self.gateimg2 = nn.Linear(self.hidden_size, 1)


        self.gatetext1_rq = nn.Linear(self.oral_text_size* 2, self.oral_text_size)
        self.gatetext2_rq = nn.Linear(self.oral_text_size, 1)
        self.gateimg1_rq = nn.Linear(self.oral_img_size* 2, self.oral_img_size)
        self.gateimg2_rq = nn.Linear(self.oral_img_size, 1)
        
        # self.method = 'add'
        self.method = 'cat'
        # self.method = 'gate'
        # 初始化Shapley Rebalancer
        # domains = ['text', 'img', 'structure','all']
        # domains = ['text', 'img', 'structure']
        # self.rebalancer = ShapleyRebalancer(domains)

        # self.attention_fusion = AttentionFusion(input_dim=self.hidden_size * 3, num_modalities=3).to(gol.device)
        # self.attention_fusion_item = AttentionFusionItem(num_modalities=3)
        # self.model = MultimodalTransformer(input_dim=self.hidden_size * 3, hidden_dim=256, num_heads=8, num_layers=4)


        self.apply(self._init_weights)


    def _init_weights(self, module):
        """ Initialize the weights """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def fusion(self,embeds1,embeds2,method="cat",mod='text'):
        if method =='cat':
            # print('cat')
            return torch.cat([embeds1, embeds2], dim=-1)
        elif method == 'add':
            if mod == 'text':
                return embeds1 + self.id_pro_text(embeds2)
            else:
                return embeds1 + self.id_pro_img(embeds2)
        elif method == 'gate':
            if mod == 'text':
                gate_input = self.gatetext1_rq(torch.cat([embeds1, self.id_pro_text(embeds2)], dim=-1))
                gate = torch.sigmoid(self.gatetext2_rq(gate_input))  # (bs, 1)
                return gate * embeds1 + (1 - gate) * self.id_pro_text(embeds2) 
            else:
                gate_input = self.gateimg1_rq(torch.cat([embeds1, self.id_pro_img(embeds2)], dim=-1))
                gate = torch.sigmoid(self.gateimg2_rq(gate_input))  # (bs, 1)
                return gate * embeds1 + (1 - gate) * self.id_pro_img(embeds2) 
        else:
            return torch.cat([embeds1, embeds2], dim=-1)

    def pre_train_rqvae(self,t,idx):
        item_embedding_s = self.GCN(self.item_embedding.weight,self.edge_sets)

        text_fea_input = self.fusion(self.text_embedding.weight, item_embedding_s,method=self.method,mod='text')
        img_fea_input = self.fusion(self.image_embedding.weight, item_embedding_s,method=self.method,mod='img')

        # text_fea_input = torch.cat([self.text_embedding.weight, item_embedding_s], dim=-1)
        # img_fea_input = torch.cat([self.image_embedding.weight, item_embedding_s], dim=-1)

        # text_fea_input = self.text_embedding.weight
        # img_fea_input = self.image_embedding.weight

        if idx == 0:
            # self.rqVae_text.kmeans_init(self.pro_text(self.text_embedding.weight))
            self.rqVae_text.kmeans_init(text_fea_input)
            self.rqVae_img.kmeans_init(img_fea_input)

        loss_text = self.rqVae_text(text_fea_input, gumbel_t=t)
        loss_img = self.rqVae_img(img_fea_input, gumbel_t=t)
        loss = loss_text + loss_img

        quantized_text = self.rqVae_text.get_semantic_ids(text_fea_input,gumbel_t=t)
        quantized_img = self.rqVae_img.get_semantic_ids(img_fea_input,gumbel_t=t)
        embs_text, residuals_text,embed_ids_text = quantized_text.embeddings, quantized_text.residuals, quantized_text.sem_ids
        embs_img, residuals_img,embed_ids_img = quantized_img.embeddings, quantized_img.residuals, quantized_img.sem_ids
        
        embs_text_code_book = self.rqVae_text.get_code_book_embeds()
        embs_img_code_book = self.rqVae_img.get_code_book_embeds()
        
        # print(embs_text_code_book.shape)
        # print(embed_ids_text.shape)
        # 计算对比损失
        contrast_loss = self.compute_layer_contrastive_loss(embs_text_code_book, embs_img_code_book,embed_ids_text,embed_ids_img)
        # contrast_loss = self.compute_layer_contrastive_loss(embs_text_code_book, embs_img_code_book)
        return loss + contrast_loss
    
    def compute_layer_contrastive_loss(self,embs_text_code_book, 
                                 embs_img_code_book,
                                 embed_ids_text,
                                 embed_ids_img,
                                 temperature=0.8):
        """
        修正后的单方向对比损失（更高效且符合理论）
        
        参数:
            embs_text_code_book: (codebook_num, dim, layer_num) 文本codebook嵌入
            embs_img_code_book: (codebook_num, dim, layer_num)  图像codebook嵌入
            embed_ids_text: (item_num, layer_num)  文本codebook索引
            embed_ids_img: (item_num, layer_num)   图像codebook索引
            temperature: 温度系数
        """
        layer_num = embs_text_code_book.size(2)
        total_loss = 0.0
        
        for layer in range(layer_num):
            # 当前层归一化嵌入
            text_embs = F.normalize(embs_text_code_book[:, :, layer], dim=1)  # (codebook_num, dim)
            img_embs = F.normalize(embs_img_code_book[:, :, layer], dim=1)    # (codebook_num, dim)
            
            # 计算全量相似度矩阵
            sim_matrix = torch.matmul(text_embs, img_embs.t()) / temperature  # (codebook_num, codebook_num)
            
            # 直接通过ID索引获取正样本相似度
            pos_sim = sim_matrix[embed_ids_text[:, layer], embed_ids_img[:, layer]]  # (item_num,)
            
            # 计算对比损失
            exp_sim = torch.exp(sim_matrix)
            sum_exp = torch.sum(exp_sim[embed_ids_text[:, layer]], dim=1)  # (item_num,)
            loss = -torch.mean(pos_sim - torch.log(sum_exp))
            
            total_loss += loss
        
        return total_loss / layer_num
    

    def get_rq_embedding(self,t=0.15):
        item_embedding_s = self.GCN(self.item_embedding.weight,self.edge_sets)
        
        text_fea_input = self.fusion(self.text_embedding.weight, item_embedding_s,method=self.method,mod='text')
        img_fea_input = self.fusion(self.image_embedding.weight, item_embedding_s,method=self.method,mod='img')
        # text_fea_input = torch.cat([self.text_embedding.weight, item_embedding_s], dim=-1)
        # img_fea_input = torch.cat([self.image_embedding.weight, item_embedding_s], dim=-1)

        quantized_text = self.rqVae_text.get_semantic_ids(text_fea_input,gumbel_t=t)
        # embs_text, residuals_text,embed_ids_text = quantized_text.embeddings, quantized_text.residuals, quantized_text.sem_ids
        
        quantized_img = self.rqVae_img.get_semantic_ids(img_fea_input,gumbel_t=t)

        return quantized_text,quantized_img

    def gather_indexes(self, output, gather_index):
        """Gathers the vectors at the specific positions over a minibatch"""
        gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
        output_tensor = output.gather(dim=1, index=gather_index)
        return output_tensor.squeeze(1)

    def get_attention_mask(self, item_seq):
        """Generate left-to-right uni-directional attention mask for multi-head attention."""
        attention_mask = (item_seq > 0).long()
        # print(attention_mask)
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # torch.int64
        # mask for left-to-right unidirectional
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1)  # torch.uint8
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long().to(item_seq.device)

        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)  # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        return extended_attention_mask
    
    def contrastive(self, img_emb, text_emb,num_negatives=1000):
        tau = 1
        num_neg = num_negatives
        img_textimg_mat = torch.matmul(img_emb, text_emb.permute(1, 0))
        img_textimg_mat = img_textimg_mat / tau
        img_textimg_mat = torch.exp(img_textimg_mat, out=None)
        topk_img_values, topk_indice = torch.topk(img_textimg_mat, k=num_neg, dim=1)

        loss_one = torch.sum(torch.log10(torch.diag(img_textimg_mat)))
        loss_two = torch.sum(torch.log10(torch.sum(topk_img_values, 1)))
        con_loss = loss_two -loss_one

        return con_loss.mean()
    
    def compute_barrow_loss(self, view_1_rep, view_2_rep, mu):
        cov_matrix_up = torch.matmul(view_1_rep, view_2_rep.t())
        bs = view_1_rep.shape[0]
        words_down = (view_1_rep * view_1_rep).sum(dim=1).view(bs, 1)
        entities_down = (view_2_rep * view_2_rep).sum(dim=1).view(1, bs)
        words_down = words_down.expand(bs, bs)
        entities_down = entities_down.expand(bs, bs)
        cov_matrix_down = torch.sqrt(words_down * entities_down + 1e-12)
        cov_matrix = cov_matrix_up / cov_matrix_down
        mask_part1 = torch.eye(bs).to(self.device)
        mask_part2 = torch.ones((bs, bs)).to(self.device) - mask_part1

        loss_part1 = ((mask_part1 - cov_matrix).diag() * (mask_part1 - cov_matrix).diag()).sum()
        loss_part2 = ((mask_part2 * cov_matrix) * (mask_part2 * cov_matrix)).sum()
        loss = mu * loss_part1 + (1-mu) * loss_part2

        return loss_part1, loss_part2, loss

    
    def get_sq_embed(self,input_emb,item_seq_len,position_embedding):
        hs = torch.div(torch.sum(input_emb, 1), item_seq_len.type(torch.cuda.FloatTensor).unsqueeze(1))
        len = input_emb.shape[1]
        hs = hs.unsqueeze(-2).repeat(1, len, 1)
        range_tensor = torch.arange(len).unsqueeze(0).cuda()
        mask = (range_tensor < item_seq_len.unsqueeze(1)).long().cuda()
        mask = torch.flip(mask,dims=[1])
        nh = self.w_1(torch.cat([position_embedding, input_emb], -1))
        nh = torch.tanh(nh)
        nh = torch.sigmoid(self.glu1(nh) + self.glu2(hs))
        beta = self.w_2(nh)
        beta = beta * mask.unsqueeze(2)
        output = (torch.sum(beta * input_emb, 1) + input_emb[:,-1,:])/2
        # output = torch.sum(beta * input_emb, 1)

        return output

    def forward(self, item_seq, item_seq_len,t=0.15):
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        item_embedding_s = self.GCN(self.item_embedding.weight,self.edge_sets)
        # item_embedding_s = self.lightGCN(self.seq_adj, self.item_embedding.weight)


        # text_fea = self.text_embedding.weight
        # img_fea = self.image_embedding.weight
        
        # img_embed = self.pro_img(torch.cat([img_fea, item_embedding_s], dim=-1))
        # text_embed = self.pro_text(torch.cat([text_fea, item_embedding_s], dim=-1))


        ## text RQVAE
        text_fea_input = self.fusion(self.text_embedding.weight, item_embedding_s,method=self.method,mod='text')
        # text_fea_input = torch.cat([text_fea, item_embedding_s], dim=-1)
        # text_fea_input = text_fea
        quantized_text = self.rqVae_text.get_semantic_ids(text_fea_input,gumbel_t=t)
        embs_text, residuals_text,embed_ids_text = quantized_text.embeddings, quantized_text.residuals, quantized_text.sem_ids
        text_embed = embs_text.sum(axis=-1)
        x_hat_text = self.rqVae_text.decode(text_embed)
        
        reconstuction_loss_text = self.rqVae_text.ReconstuctionLoss(x_hat_text, text_fea_input)
        rqvae_loss_text = self.rqVae_text.RqVaeLoss(residuals_text, embs_text)
        rq_loss_text = (reconstuction_loss_text + rqvae_loss_text).mean()


        # img RQVAE
        img_fea_input = self.fusion(self.image_embedding.weight, item_embedding_s,method=self.method,mod='img')
        # img_fea_input = torch.cat([img_fea, item_embedding_s], dim=-1)
        # img_fea_input = img_fea
        quantized_img = self.rqVae_img.get_semantic_ids(img_fea_input,gumbel_t=t)
        embs_img, residuals_img,embed_ids_img = quantized_img.embeddings, quantized_img.residuals, quantized_img.sem_ids
        img_embed = embs_img.sum(axis=-1)
        x_hat_img = self.rqVae_img.decode(img_embed)
        
        reconstuction_loss_img = self.rqVae_img.ReconstuctionLoss(x_hat_img, img_fea_input)
        rqvae_loss_img = self.rqVae_img.RqVaeLoss(residuals_img, embs_img)
        rq_loss_img = (reconstuction_loss_img + rqvae_loss_img).mean()

        get_img = lambda i: img_embed[item_seq[i]]
        get_text = lambda i: text_embed[item_seq[i]]
        get_s = lambda i: item_embedding_s[item_seq[i]]
        # # get_s_as_pos = lambda i: item_embedding_s[item_seq[i]]

        input_emb_s = torch.cuda.FloatTensor(item_seq.shape[0], list(item_seq.shape)[1], self.hidden_size).fill_(0)
        input_emb_text = torch.cuda.FloatTensor(item_seq.shape[0], list(item_seq.shape)[1], self.hidden_size).fill_(0)
        input_emb_img = torch.cuda.FloatTensor(item_seq.shape[0], list(item_seq.shape)[1], self.hidden_size).fill_(0)
        # # seq_pos_embed = torch.cuda.FloatTensor(item_seq.shape[0], list(item_seq.shape)[1], self.hidden_size).fill_(0)
        for i in torch.arange(item_seq.shape[0]):
            
            input_emb_s[i] = get_s(i)
            input_emb_text[i] = get_text(i)
            input_emb_img[i] = get_img(i)
        extended_attention_mask = self.get_attention_mask(item_seq)


        output_s = self.get_sq_embed(input_emb_s,item_seq_len,position_embedding)
        input_emb_text = input_emb_text + position_embedding
        trm_output_text = self.trm_encoder_text(input_emb_text, extended_attention_mask, output_all_encoded_layers=True)
        # print(len(trm_output))
        output_text = trm_output_text[-1]
        # ffn_output_text = self.output_gelu(output_text)
        # output_text = self.output_ln_text(ffn_output_text)
        output_text = self.gather_indexes(output_text, item_seq_len - 1)

        # output_img = self.get_sq_embed(input_emb_img,item_seq_len,position_embedding)
        input_emb_img = input_emb_img + position_embedding
        trm_output_img = self.trm_encoder_img(input_emb_img, extended_attention_mask, output_all_encoded_layers=True)
        # print(len(trm_output))
        output_img = trm_output_img[-1]
        # ffn_output_img = self.output_gelu(output_img)
        # output_img = self.output_ln_img(ffn_output_img)
        output_img = self.gather_indexes(output_img, item_seq_len - 1)

        embs_text_code_book = self.rqVae_text.get_code_book_embeds()
        embs_img_code_book = self.rqVae_img.get_code_book_embeds()

        con_loss = self.compute_layer_contrastive_loss(embs_text_code_book, embs_img_code_book,embed_ids_text,embed_ids_img)
        
        embedding = {
            "img":img_embed,
            "text":text_embed,
            "structure":item_embedding_s
        }
        output = {
            "text":output_text,
            "structure":output_s,
            "img":output_img
        }

        return output,con_loss,embedding,rq_loss_text,rq_loss_img


    def pre_train(self, pos_items, item_seq_len, item_seq,t=0.15):
        
        seq_output,con_loss,item_emb_final,rq_loss_text,rq_loss_img = self.forward(item_seq, item_seq_len,t=t)

        s_item_emb = item_emb_final['structure']
        logits_s = torch.matmul(seq_output['structure'], s_item_emb.transpose(0, 1))
        # loss_s = self.loss_fct(logits_s, pos_items).mean()

        logits = logits_s
        loss = self.loss_fct(logits, pos_items).mean()

        return loss,con_loss
    
    def mutual_info_loss(self, emb1, emb2):
        """
        计算两个模态嵌入之间的互信息。
        """
        # 使用对比学习计算互信息
        batch_size = emb1.size(0)
        emb1_norm = F.normalize(emb1, dim=1)
        emb2_norm = F.normalize(emb2, dim=1)
        
        logits = torch.matmul(emb1_norm, emb2_norm.T)  # [batch_size, batch_size]
        labels = torch.arange(batch_size).to(emb1.device)  # 正样本为对角线
        loss = F.cross_entropy(logits, labels)
        return loss
    
    
    def calculate_loss(self, pos_items, item_seq_len, item_seq,t=0.15):
        batch_size = len(item_seq)
        # seq_output = self.forward(item_seq, item_seq_len)
        seq_output,con_loss,item_emb_final,rq_loss_text,rq_loss_img = self.forward(item_seq, item_seq_len,t=t)
        
        if self.loss_type == 'BPR':
            neg_items = pos_items
            pos_items_emb = self.item_embedding(pos_items)
            neg_items_emb = self.item_embedding(neg_items)
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)  # [B]
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)  # [B]
            loss = self.loss_fct(pos_score, neg_score).mean()
            return loss,con_loss,rq_loss_text,rq_loss_img
        else:  # self.loss_type = 'CE'

            text_item_emb = item_emb_final['text']
            logits_text = torch.matmul(seq_output['text'], text_item_emb.transpose(0, 1))

            s_item_emb = item_emb_final['structure']
            logits_s = torch.matmul(seq_output['structure'], s_item_emb.transpose(0, 1))

            img_item_emb = item_emb_final['img']
            logits_img = torch.matmul(seq_output['img'], img_item_emb.transpose(0, 1))


            ## 博弈论
            # 计算模态损失
            loss_text = self.loss_fct(logits_text, pos_items).mean()
            loss_s = self.loss_fct(logits_s, pos_items).mean()
            loss_img = self.loss_fct(logits_img, pos_items).mean()

            loss_text_s = self.loss_fct(logits_s + 1 * logits_text, pos_items).mean()
            loss_s_img = self.loss_fct(logits_s + 1 * logits_img, pos_items).mean()
            loss_text_img = self.loss_fct(1 * logits_text + 1 * logits_img, pos_items).mean()

            logits = (logits_s + 1 * logits_text + 1 * logits_img)
            loss = self.loss_fct(logits, pos_items).mean()
            
            # 再平衡权重 gamma 更新
            modality_losses = {
                ('text',): -loss_text.item(),
                ('structure',): -loss_s.item(),
                ('img',): -loss_img.item(),
                ('text', 'structure'): -loss_text_s.item(),
                ('text', 'img'): -loss_text_img.item(),
                ('structure', 'img'): -loss_s_img.item(),
                ('text', 'structure', 'img'): -loss.item()
            }

            shapley_values = calculate_shapley_values(modality_losses, ['text', 'structure', 'img'])
            gamma = self.gamma
            # alpha, beta = 0.5, 0.5
            alpha = 0.5
            beta = 1 - alpha
            # alpha, beta = 0.0, 1.0
            for modality in gamma.keys():
                gamma[modality] = alpha * gamma[modality] + beta * shapley_values[modality]

                # 将loss低的

            # Softmax 归一化
            gamma_values = F.softmax(torch.tensor(list(gamma.values())), dim=0)
            gamma['text'], gamma['structure'], gamma['img'] = gamma_values
            
            self.gamma = gamma

            # 计算总损失
            loss_shapley = gamma['structure'] * loss_s + gamma['text'] * loss_text + gamma['img'] * loss_img
            ## end
            # loss_shapley = loss


            # 计算对抗性扰动
            epsilon=1e-4
             # 克隆 logits，使其成为叶子节点
            logits_adv = logits.clone().detach().requires_grad_(True)  # 克隆后启用梯度

            # 计算对抗性扰动
            loss_adv = self.loss_fct(logits_adv, pos_items).mean()
            loss_adv.backward()  # 计算 logits_adv 的梯度
            gradient = logits_adv.grad  # 获取 logits_adv 的梯度

            adversarial_perturbation = epsilon * torch.sign(gradient)  # 计算对抗性扰动（符号函数取方向）

            # 对抗性 logits
            adv_logits = logits + adversarial_perturbation  # 添加对抗性扰动
            adv_loss = self.loss_fct(adv_logits, pos_items).mean()  # 计算对抗性 logits 的损失

            loss = 1 * loss_shapley +  self.alpha * adv_loss  #+ self.beta * total_mi_loss 

            kl_divergence = F.kl_div(seq_output['img'].log(), seq_output['text'], reduction='batchmean')

            Wasserstein_distance_text = None
            Wasserstein_distance_img = None

            return loss,con_loss,con_loss,rq_loss_text,rq_loss_img,kl_divergence,Wasserstein_distance_text,Wasserstein_distance_img

    def predict(self, pos_items, item_seq_len, item_seq):
        item_seq = item_seq
        item_seq_len = item_seq_len
        test_item = pos_items
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.item_embedding(test_item)
        scores = torch.mul(seq_output, test_item_emb).sum(dim=1)  # [B]
        return scores

    def full_sort_predict(self, item_seq_len, item_seq):
        # seq_output = self.forward(item_seq, item_seq_len)
        # test_items_emb = self.item_embedding.weight
        # scores = torch.matmul(seq_output, test_items_emb.transpose(0, 1))  # [B n_items]

        seq_output,con_loss,item_emb_final,rq_loss_text,rq_loss_img = self.forward(item_seq, item_seq_len)

        text_item_emb = item_emb_final['text']
        logits_text = torch.matmul(seq_output['text'], text_item_emb.transpose(0, 1))

        s_item_emb = item_emb_final['structure']
        logits_s = torch.matmul(seq_output['structure'], s_item_emb.transpose(0, 1))

        img_item_emb = item_emb_final['img']
        logits_img = torch.matmul(seq_output['img'], img_item_emb.transpose(0, 1))

        
        gamma = self.gamma
        scores = (gamma['structure'] * logits_s + 
        gamma['text'] * logits_text + 
        gamma['img'] * logits_img)
        return scores
