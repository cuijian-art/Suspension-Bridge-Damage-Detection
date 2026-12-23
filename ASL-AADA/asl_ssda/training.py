"""Four-stage ASL-SSDA training and validation-based checkpoint selection."""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import platform
import random
import time
from datetime import datetime, timezone
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, \
    precision_recall_fscore_support, matthews_corrcoef
from .data import prepare_splits, ImageStore, ImageDataset, BatchStream, DualViewDataset, \
    DualBatchStream, labeled_target_dataset
from .models import build_models
from .objectives import adversarial_entropy, combined_mmd

ROOT=Path(__file__).resolve().parents[1]
HISTORY=['step','ce_head1','ce_head2','fixmatch_loss','source_entropy','target_entropy',
         'mmd_loss','representation_loss','pseudo_label_fraction','lr','val_accuracy','val_loss','elapsed_seconds']

def write_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def save_model(path,state):
    temp=Path(str(path)+'.tmp')
    torch.save(state,temp)
    os.replace(temp,path)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)

@torch.no_grad()
def evaluate(models,dataset,device,batch_size=64,collect=False):
    g,f1,f2=models
    for m in models:m.eval()
    n=0; correct=0; loss=0.
    outputs={k:[] for k in ['features','labels','predictions','probabilities','paths']}
    loader=torch.utils.data.DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0,drop_last=False)
    for x,y,paths in loader:
        x=x.to(device);y=y.to(device)
        feat=g(x)
        # Author test() uses the SUM of logits; pseudo-label training uses average.
        logits=f1(feat)+f2(feat)
        probability=logits.softmax(1)
        pred=logits.argmax(1)
        loss+=F.cross_entropy(logits,y,reduction='sum').item()
        correct+=pred.eq(y).sum().item();n+=len(y)
        if collect:
            representation=torch.cat([f1.representation(feat),f2.representation(feat)],dim=1)/math.sqrt(2.)
            outputs['features'].append(representation.cpu().numpy())
            outputs['labels'].append(y.cpu().numpy());outputs['predictions'].append(pred.cpu().numpy())
            outputs['probabilities'].append(probability.cpu().numpy());outputs['paths'].extend(paths)
    result={'accuracy':100.*correct/n,'loss':loss/n,'n':n}
    if collect:
        result.update({k:np.array(v) if k=='paths' else np.concatenate(v) for k,v in outputs.items()})
    return result

def run(args):
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'history.csv').exists():
        raise FileExistsError('Choose a new output directory; existing experiment will not be overwritten.')
    torch.set_num_threads(args.threads);seed_everything(args.seed)
    splits, audit = prepare_splits(args.splits)
    class_ids = audit["original_class_ids"]
    num_classes = len(class_ids)
    write_json(output/'split_audit.json',audit)
    print(json.dumps({'seed':args.seed,'counts':audit['counts'],'class_ids':class_ids},ensure_ascii=False),flush=True)
    if args.audit_only:
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    paths = [path for rows in splits.values() for path, _ in rows]
    store = ImageStore(args.data_root, paths, preload=args.preload)
    crop=224 if args.net=='resnet34' else 227
    datasets={name:ImageDataset(splits[name],store,crop) for name in ['validation','test','source','target_labeled']}
    # Training receives no access to the true unlabeled labels.
    streams={
        'source':DualBatchStream(DualViewDataset(splits['source'],store,source=True),args.batch_size,args.seed),
        'target':BatchStream(labeled_target_dataset(splits['target_labeled'],store,crop),args.batch_size,args.seed+1009),
        'unlabeled':DualBatchStream(DualViewDataset(splits['unlabeled'],store,source=False),2*args.batch_size,args.seed+2018)}
    weights = args.weights
    models = tuple(model.to(device) for model in build_models(
        num_classes, weights, args.temperature, net=args.net
    ))
    g,f1,f2=models
    if args.precision=='bf16' and (device.type!='cuda' or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('BF16 training requires a CUDA GPU with BF16 support; select --precision fp32 otherwise')
    if device.type=='cuda':g.to(memory_format=torch.channels_last)
    def encode(x):
        # Heads, entropy, MMD, optimizer states and final inference remain FP32.
        if device.type=='cuda':x=x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=args.precision=='bf16'):
            features=g(x)
        return features.float()
    # The author's prepared per-layer parameter list is unused. Preserve the
    # actual optimizer behavior: uniform 0.1 multiplier for every encoder layer.
    optimizers=[torch.optim.SGD(m.parameters(),lr=args.lr*(args.multi if i==0 else 1.),
                   momentum=.9,nesterov=True,weight_decay=5e-4) for i,m in enumerate(models)]
    og,of1,of2=optimizers
    def zero():
        for opt in optimizers:opt.zero_grad(set_to_none=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update(method='ASL-SSDA',dataset='suspension bridge damage identification',
        backbone=args.net,actual_crop_size=crop,original_class_ids=class_ids,
        test_is_unlabeled_transductive_pool=audit['test_is_unlabeled_transductive_pool'],
        started_at_utc=datetime.now(timezone.utc).isoformat(),python_version=platform.python_version(),
        torch_version=str(torch.__version__),torchvision_version=torchvision.__version__,numpy_version=np.__version__,
        cuda_version=torch.version.cuda,device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
        pretrained_sha256=sha256(weights) if weights is not None else None,test_used_for_model_selection=False,
        code_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/'asl_ssda').glob('*.py'))},
        supervision='0.75Cs+0.25Ct for F1; 0.25Cs+0.75Ct for F2; sequential updates',
        unlabeled_ground_truth_used_for_optimization=False,
        inference='softmax of the summed head logits',
        embedding='concatenated normalized head projections / sqrt(2), 1024 dimensions',
        deterministic_algorithms='enabled_warn_only',model_selection='latest validation maximum',
        training_precision=f'{args.precision} encoder, float32 heads/losses/optimizer, float32 final inference',
        validation_transform=f'deterministic resize256 bicubic center_crop{crop}',
        source_training_crop=224,target_labeled_training_crop=crop,unlabeled_training_crop=224)
    write_json(output/'config.json',config)
    history_path=output/'history.csv'
    with history_path.open('w',newline='',encoding='utf-8') as f:csv.DictWriter(f,fieldnames=HISTORY).writeheader()
    best_acc=-1.;best_step=0;started=time.perf_counter();sums=np.zeros(8);count=0
    best_path=output/'best.pt'
    for step in range(1,args.steps+1):
        for m in models:m.train()
        lr=args.lr*(1.+.0001*(step-1))**(-.75)
        for i,opt in enumerate(optimizers):
            for group in opt.param_groups:group['lr']=lr*(args.multi if i==0 else 1.)
        # Match official ordering of stream consumption: labeled target, U, source.
        xt,yt=streams['target'].next();(uw,us),hidden=streams['unlabeled'].next()
        (sw,ss),ys=streams['source'].next()
        if not bool((hidden==-1).all()):raise AssertionError('Unlabeled labels are not hidden')
        xs=torch.cat([sw,ss]).to(device);ys=torch.cat([ys,ys]).to(device)
        xt=xt.to(device);yt=yt.to(device)
        zero()
        # 1. Source-emphasized supervised update of G and F1.
        c1=.75*F.cross_entropy(f1(encode(xs)),ys)+.25*F.cross_entropy(f1(encode(xt)),yt)
        c1.backward();og.step();of1.step();zero()
        # 2. Target-emphasized supervised update of G and F2.
        # Preserve official forward ordering (target then source).
        target_logits=f2(encode(xt));source_logits=f2(encode(xs))
        c2=.25*F.cross_entropy(source_logits,ys)+.75*F.cross_entropy(target_logits,yt)
        c2.backward();of2.step();og.step();zero()
        # 3. FixMatch self-training; masked mean includes rejected examples.
        xu=torch.cat([uw,us]).to(device)
        uf=encode(xu);mean_logits=(f1(uf)+f2(uf))/2.
        lw,ls=mean_logits.chunk(2)
        pseudo=F.softmax(lw.detach()/args.pseudo_temperature,dim=1)
        confidence,labels=pseudo.max(1);mask=confidence.ge(args.threshold).float()
        fix=(F.cross_entropy(ls,labels,reduction='none')*mask).mean()
        c1_value,c2_value,fix_value=c1.item(),c2.item(),fix.item()
        if fix_value>0:
            fix.backward();of1.step();of2.step();og.step();zero()
        # A rejected pseudo-label batch has no backward pass. Keeping its graph
        # alive through stage 4 needlessly doubles the activation memory.
        del c1,c2,fix,uf,mean_logits,lw,ls,target_logits,source_logits
        # 4. Opposing entropy objectives and linear + multi-kernel RBF MMD.
        target_features=encode(xu);source_features=encode(xs)
        tw,ts=target_features.chunk(2)
        mmd=combined_mmd(source_features,tw,ts)
        et=adversarial_entropy(f2,target_features,lamda=args.entropy_weight,domain='tar')
        es=adversarial_entropy(f1,source_features,lamda=args.entropy_weight,domain='src')
        representation=es+et+args.mmd_weight*mmd
        if not torch.isfinite(representation):raise FloatingPointError(f'Nonfinite loss at {step}')
        representation.backward();of2.step();of1.step();og.step();zero()
        values=np.array([c1_value,c2_value,fix_value,es.item()/args.entropy_weight,
            -et.item()/args.entropy_weight,mmd.item(),representation.item(),mask.mean().item()])
        if not np.isfinite(values).all():raise FloatingPointError(f'Nonfinite training statistic at {step}')
        sums+=values;count+=1
        # Release graphs before evaluation and the next iteration.
        del representation,es,et,mmd,target_features,source_features,tw,ts
        if step==10 or step%args.log_every==0:
            print(f'seed={args.seed} step={step}/{args.steps} CE1={values[0]:.4f} CE2={values[1]:.4f} '
                  f'Fix={values[2]:.4f} mask={values[7]:.3f} MMD={values[5]:.3f} '
                  f'elapsed={time.perf_counter()-started:.1f}s',flush=True)
        if step%args.eval_every==0 or step==args.steps:
            val=evaluate(models,datasets['validation'],device)
            if val['accuracy']>=best_acc:
                best_acc=val['accuracy'];best_step=step
                save_model(best_path,{'encoder':g.state_dict(),'head1':f1.state_dict(),'head2':f2.state_dict(),
                      'step':step,'val_accuracy':best_acc,'config':config,'split_hashes':audit['filtered_splits_sha256']})
            averages=sums/count
            row=dict(zip(HISTORY[1:9],averages.tolist()))
            row.update(step=step,lr=lr,val_accuracy=val['accuracy'],val_loss=val['loss'],elapsed_seconds=time.perf_counter()-started)
            with history_path.open('a',newline='',encoding='utf-8') as f:csv.DictWriter(f,fieldnames=HISTORY).writerow(row)
            print(f'seed={args.seed} validation={val["accuracy"]:.3f}% best={best_acc:.3f}% at {best_step}',flush=True)
            sums[:]=0.;count=0
    best=torch.load(best_path,map_location=device,weights_only=True)
    g.load_state_dict(best['encoder']);f1.load_state_dict(best['head1']);f2.load_state_dict(best['head2'])
    del best
    result=evaluate(models,datasets['test'],device,collect=True)
    labels=result['labels'];pred=result['predictions'];probs=result['probabilities']
    cm=confusion_matrix(labels,pred,labels=np.arange(num_classes))
    precision,recall,f1s,support=precision_recall_fscore_support(labels,pred,labels=np.arange(num_classes),zero_division=0)
    macro=precision_recall_fscore_support(labels,pred,labels=np.arange(num_classes),average='macro',zero_division=0)
    metrics={'method':'ASL-SSDA','seed':args.seed,'dataset':'suspension bridge damage identification',
        'original_class_ids':class_ids,'test_is_unlabeled_transductive_pool':audit['test_is_unlabeled_transductive_pool'],
        'completed_steps':args.steps,'best_step':best_step,'best_val_accuracy':best_acc,
        'test_accuracy':result['accuracy'],'test_macro_f1':100.*float(macro[2]),'test_mcc':float(matthews_corrcoef(labels,pred)),
        'test_macro_precision':100.*float(macro[0]),'test_macro_recall':100.*float(macro[1]),
        'test_balanced_accuracy':100.*float(balanced_accuracy_score(labels,pred)),
        'test_mean_entropy':float(-(probs*np.log(probs.clip(1e-12))).sum(1).mean()),
        'test_loss':result['loss'],'test_n':result['n'],'confusion_matrix':cm.tolist(),
        'per_class_precision':precision.tolist(),'per_class_recall':recall.tolist(),'per_class_f1':f1s.tolist(),
        'per_class_support':support.tolist(),'elapsed_seconds':time.perf_counter()-started,
        'test_used_for_model_selection':False,'unlabeled_ground_truth_used_for_optimization':False,
        'inference_logit_combination':'sum',
        'accuracy':result['accuracy'],'macro_f1':100.*float(macro[2]),'mcc':float(matthews_corrcoef(labels,pred)),'val_accuracy':best_acc}
    write_json(output/'metrics.json',metrics)
    for name in ['source','target_labeled']:
        reference=evaluate(models,datasets[name],device,collect=True)
        result[name+'_features']=reference['features'];result[name+'_labels']=reference['labels']
    np.savez_compressed(output/'embeddings.npz',**{k:result[k] for k in ['features','labels','predictions','probabilities','paths',
        'source_features','source_labels','target_labeled_features','target_labeled_labels']},
        prototypes1=f1.fc2.weight.detach().cpu().numpy(),prototypes2=f2.fc2.weight.detach().cpu().numpy(),
        class_ids=np.array(class_ids))
    with (output/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['path','label','prediction','confidence','entropy']+[f'probability_{class_id}' for class_id in class_ids])
        for path,y,p,pr in zip(result['paths'],labels,pred,probs):
            w.writerow([path,class_ids[int(y)],class_ids[int(p)],float(pr.max()),float(-(pr*np.log(pr.clip(1e-12))).sum()),*pr.tolist()])
    print(json.dumps(metrics,ensure_ascii=False),flush=True)
    return metrics
