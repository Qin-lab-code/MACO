import torch
import gol
import numpy as np
from seq_dataset import getDatasets, seq_to_temporal_session_graph, collate_fn_factory_temporal
from torch.utils.data import DataLoader
from myModel import Model
from evaluation import eval_model
from pprint import pformat
from tqdm import tqdm
from gumbel import TemperatureScheduler

import os
import json

def train_eval(model: Model, tr_set, va_set, te_set,adj=None,edge_sets=None,n_item=0,valid_rating_matrix=None,test_rating_matrix=None):

    tr_loader = DataLoader(tr_set, batch_size=gol.BATCH_SZ, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=gol.conf['lr'], weight_decay=gol.conf['decay'])#, amsgrad=True)
    batch_num = len(tr_set) // gol.BATCH_SZ
    ave_loss, best_val_epoch, best_val_hit, best_val_mrr, best_val_ndcg = 0., 0, 0., 0., 0.
    gama_id,gama_text,gama_img = 0.,0.,0.
    top_K = [1, 5, 10, 20, 50]
    te_result = None
    best_te_result = None
    temp_scheduler = TemperatureScheduler(
        t0=1,
        min_t=0.1,
        anneal_rate=0.00003,
        step_size=6000
    )
    
    
    print("pretrain REC--------------------------------")
    # pretrain_num = 5
    # pretrain_num = 0
    pretrain_num = gol.ARG.prerec_num
    model.train()
    model.is_con = False
    for param in model.rqVae_img.parameters():
        param.requires_grad = False
    for param in model.rqVae_text.parameters():
        param.requires_grad = False
    
    for epoch in range(pretrain_num):
        # for idx, batch in enumerate(tqdm(tr_loader)):
        for idx, batch in enumerate((tr_loader)):
            
            t = temp_scheduler.get_t(idx)

            target = torch.squeeze(batch[1])
            seq_len = torch.squeeze(batch[2])
            item_seq = torch.squeeze(batch[0])
            bpr_loss,con_loss = model.pre_train(target, seq_len, item_seq,t=t)
            tot_loss = bpr_loss #+ con_loss

            opt.zero_grad()
            tot_loss.backward()
            opt.step()
            ave_loss += tot_loss.item()
        ave_loss /= batch_num
        print(f'Pre-train: Epoch {epoch} / {gol.EPOCH}, RECLoss: {ave_loss:.5f}')

    
    print("pretrain RQVAE--------------------------------")
    for param in model.rqVae_img.parameters():
        param.requires_grad = True
    for param in model.rqVae_text.parameters():
        param.requires_grad = True
    model.train()
    iterations = gol.ARG.prerec_num
    for idx in (range(iterations)):
        t = temp_scheduler.get_t(idx)
        loss = model.pre_train_rqvae(t,idx)
        opt.zero_grad()
        loss.backward()
        opt.step()


    print("Train main--------------------------------")
    for param in model.rqVae_img.parameters():
        param.requires_grad = True
    for param in model.rqVae_text.parameters():
        param.requires_grad = True
    for epoch in range(gol.EPOCH):
        gama_id,gama_text,gama_img = 0.,0.,0.
        model.train()
        for idx, batch in enumerate((tr_loader)):
            opt.zero_grad()
            t = temp_scheduler.get_t(idx)

            target = torch.squeeze(batch[1])
            seq_len = torch.squeeze(batch[2])
            item_seq = torch.squeeze(batch[0])
            bpr_loss,con_loss,_,rq_loss_text,rq_loss_img,kl_divergence,Wasserstein_distance_text,Wasserstein_distance_img = model.calculate_loss(target, seq_len, item_seq,t=t)
            tot_loss = bpr_loss + rq_loss_text + rq_loss_img + con_loss #+ kl_divergence #+  con_loss

            tot_loss.backward()
            opt.step()
            
            gama_id += model.gamma['structure']
            gama_text += model.gamma['text']
            gama_img += model.gamma['img']
            ave_loss += tot_loss.item()
            # break
        ave_loss /= batch_num
        gama_id /= batch_num
        gama_text /= batch_num
        gama_img /= batch_num

        print(f'Epoch {epoch} / {gol.EPOCH}, TotalLoss: {ave_loss:.5f}')
        print(f'Epoch {epoch} / {gol.EPOCH}, gamma id: {gama_id:.5f}, gamma text: {gama_text:.5f}, gamma img: {gama_img:.5f}')

        model.is_con = False

        metrics = eval_model(model, va_set, valid_rating_matrix)

        for K in top_K:
            metrics['hit%d' % K] = np.mean(metrics['hit%d' % K])
            metrics['mrr%d' % K] = np.mean(metrics['mrr%d' % K])
            metrics['ndcg%d' % K] = np.mean(metrics['ndcg%d' % K])


        for K in top_K:
            print('Recall@%d: %.4f\tMRR%d: %.4f\tNDCG%d: %.4f' %
                  (K, metrics['hit%d' % K], K, metrics['mrr%d' % K],
                   K, metrics['ndcg%d' % K]))


        if epoch - best_val_epoch == gol.patience:
            print(f'Stop training after {gol.patience} epochs without valid improvement.')
            break

        te_result = eval_model(model, te_set, test_rating_matrix)
        for K in top_K:
            te_result['hit%d' % K] = np.mean(te_result['hit%d' % K])
            te_result['mrr%d' % K] = np.mean(te_result['mrr%d' % K])
            te_result['ndcg%d' % K] = np.mean(te_result['ndcg%d' % K])
        for K in top_K:
            print('Test Recall@%d: %.4f\tTest MRR%d: %.4f\tTest NDCG%d: %.4f' %
                    (K, te_result['hit%d' % K], K, te_result['mrr%d' % K],
                    K, te_result['ndcg%d' % K]))

        if metrics["ndcg10"] > best_val_ndcg or epoch == 0:
            # if epoch%20==0:
            #     pass
            # else:
            best_val_epoch, best_val_hit, best_val_mrr, best_val_ndcg = epoch, metrics["hit50"], metrics["mrr10"], metrics["ndcg10"]
            import copy
            best_te_result = copy.deepcopy(te_result)
            if gol.SAVE:
                torch.save(model.cpu(), gol.FILE_PATH + f'{gol.dataset}_model.pt')
                model = model.to(gol.device)
                print("Successful Save!")


        print(f'Best valid MRR at epoch {best_val_epoch}')
    for K in top_K:
        print('Test Recall@%d: %.4f\tTest MRR%d: %.4f\tTest NDCG%d: %.4f' %
              (K, best_te_result['hit%d' % K], K, best_te_result['mrr%d' % K],
               K, best_te_result['ndcg%d' % K]))
    return best_te_result, best_val_epoch

from scipy.sparse import coo_matrix, csr_matrix
def built_g(tra_d,n_node):
    adj = dict()
    for sess in tra_d.trn_seq:
        for i, item in enumerate(sess):
            if i == len(sess)-1:
                break
            else:
                if sess[i]  not in adj.keys():
                    adj[sess[i]] = dict()
                    adj[sess[i]][sess[i]] = 1
                    adj[sess[i]][sess[i+1]] = 1
                else:
                    if sess[i+1] not in adj[sess[i]].keys():
                        adj[sess[i]][sess[i+1]] = 1
                    else:
                        adj[sess[i]][sess[i+1]] += 1
    row, col, data = [], [], []
    edges = set()
    for i in adj.keys():
        item = adj[i]
        for j in item.keys():
            row.append(i)
            col.append(j)
            data.append(adj[i][j])
            edges.add((i,j))
            edges.add((j,i))
    coo = coo_matrix((data, (row, col)), shape=(n_node, n_node))
    edge_set=[[co[0] for co in list(edges)],[co[1] for co in list(edges)]]

    adjacency = coo.multiply(1.0/coo.sum(axis=0).reshape(1, -1))
    # return adjacency
    return adjacency,edge_set


if __name__ == '__main__':
    n_item, max_seq_len, train_set, val_set, test_set,valid_rating_matrix,test_rating_matrix = getDatasets(gol.DATA_PATH, gol.dataset)
    gol.n_items = n_item
    gol.max_seq_len = max_seq_len
    adj,edge_sets = built_g(train_set,n_item)
    if gol.LOAD:
        recModel = torch.load(gol.FILE_PATH + 'model.pt').to(gol.device)
        print('Load done')
    else:
        recModel = Model(gol,adj=adj,edge_sets=edge_sets).to(gol.device)
    print('Start Training\n')
    test_result, best_epoch = train_eval(recModel, train_set, val_set, test_set,adj=adj,edge_sets=edge_sets,n_item=n_item,valid_rating_matrix=valid_rating_matrix,test_rating_matrix=test_rating_matrix)
    print(f'Training on {gol.dataset.upper()} finished, best validation NDCG@10 at epoch {best_epoch}')
    if gol.ARG.metrics_json is not None:
        metrics = {}
        for k in (5, 10, 20):
            metrics[f"Recall@{k}"] = float(test_result[f"hit{k}"])
            metrics[f"NDCG@{k}"] = float(test_result[f"ndcg{k}"])
        result = {
            "dataset": gol.dataset, "seed": gol.SEED, "best_epoch": int(best_epoch),
            "metrics": metrics,
        }
        target = gol.ARG.metrics_json
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
