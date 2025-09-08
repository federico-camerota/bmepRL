import argparse
import os
import random

import yaml

from environments.bmep.bmep_data import BMEPDataSet
from experiments.lrbs_search.lrbs_test_utils import test_phyloes, save_results, test_bspr, test_sample_bspr, \
    test_fair_bspr, test_policy_rollout, test_augmented_rollout, test_multiple_rollout, test_lrbs, test_augmented_lrbs, \
    test_adaptive_lrbs, test_augmeneted_adaptive_lrbs, test_adaptive_augmented_rollout

parser = argparse.ArgumentParser()

parser.add_argument('--run_name', type=str, default='lrbs-test')
parser.add_argument('--dataset', type=str, default='zilla')
parser.add_argument('--instance_data', type=str, default='')
parser.add_argument('--s_model', type=str, default='F81')
parser.add_argument('--n_taxa', type=int, default=100)
#parser.add_argument('--model_checkpoint', type=str)
parser.add_argument('--model_checkpoint', type=str, default='data/pre-trained/pg-agent_rdpii30_step-30')
parser.add_argument('--split_dataset', type=str, default=None)

parser.add_argument('--beam_width', type=int, default=2)
parser.add_argument('--n_children', type=int, default=5)
parser.add_argument('--batch_size', type=int, default=100)
parser.add_argument('--lr', type=float, default=1.0e-3)
parser.add_argument('--train_batch_size', type=int, default=64)
parser.add_argument('--train_epochs', type=int, default=10)

parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--config', type=str, default='default_config.yml')

args = parser.parse_args()
print(args, flush=True)


import torch

from environments.batched_bmep.batched_bmep_env import BatchedBMEPEnvironment
from environments.bmep.bmep_utils import sa_feat_norm, split_dataset

from agent.agent import SPRPolicy
from agent.adaptive_agent import AdaptiveSPRPolicy

from networks.attention_net import AttentionNet
from networks.ff_net import FFNet
from networks.adaptive_ff_net import AdaptiveFFNet

cfg = yaml.load(open(args.config, 'r'), Loader=yaml.FullLoader)

save_dir = os.path.join(cfg['save_dir'], args.run_name)
if not os.path.isdir(save_dir):
    os.makedirs(save_dir)


seed = cfg['random_seed'] = args.seed
random.seed(seed)


## Set device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
cfg['device'] = device
device = torch.device(device)

env_cfg = cfg['env_cfg']

#### Feature transformation
if env_cfg['feat_transform'] is not None:
    if env_cfg['feat_transform'] == 'sa_normalization':
        env_cfg['feat_transform'] = sa_feat_norm
    else:
        raise NotImplementedError()

## Environment
bmep = BatchedBMEPEnvironment(**env_cfg)

network_cfg = cfg['network_cfg']
network_cfg['network_args']['device'] = device

if network_cfg['network_cls'] == 'AttentionNet':
    network_cfg['network_cls'] = AttentionNet
elif network_cfg['network_cls'] == 'FFNet':
    network_cfg['network_cls'] = FFNet
else:
    raise NotImplementedError()

# Test configs
test_cfg = cfg['test_cfg']
test_cfg["instance_size"] = args.n_taxa
test_cfg["checkpoint"] =  args.model_checkpoint
test_cfg["batch_size"] =  args.batch_size


## Policy configs
policy_cfg = cfg['policy_cfg']
policy_cfg['device'] = device

## Data
if args.instance_data != '':
    instances = torch.load(args.instance_data)
else:
    test_cfg["dataset_filename"] = f'200_{args.dataset}_{args.s_model}.csv'
    data = bmep.read_dataset(test_cfg["dataset_filename"])

    if test_cfg['test_on_split']:
        train_split = torch.load(args.split_dataset)
        _, data = split_dataset(data, train_split)

    instances = torch.cat(
        [data.random_instance(test_cfg['instance_size']).unsqueeze(0) for _ in range(test_cfg['n_instances'])])

    test_data_tag = f'{args.dataset}{args.n_taxa}_{args.s_model}'
    torch.save(instances, os.path.join(save_dir, f'{test_data_tag}_instances'))

## Agent
agent = SPRPolicy(policy_cfg, network_cfg)
if 'checkpoint' in test_cfg and test_cfg['checkpoint'] is not None:
    agent.load_checkpoint(test_cfg['checkpoint'])

problem_data = bmep.data_class()(instances)
init_s = bmep.reset(problem_data)
init_state = (problem_data, init_s)

init_val = init_s.current_tree.get_length()

n_steps = 100
s_depth = 10
b_width = args.beam_width
n_children = args.n_children
n_reps = b_width * n_children
print(f'init len {init_val.mean()}')

## PHYLOES
phyloes_len, phyloes_time = test_phyloes(instances)
print(f'phyloes\t\t len: {phyloes_len.mean():.8f}, gap: {0.0:.06f}%, time: {phyloes_time:.4f}s')
save_results(os.path.join(save_dir, f'{args.run_name}_phyloes_len_{test_data_tag}'), phyloes_len, phyloes_time)

## BSPR
bspr_len, bspr_time = test_bspr(init_s)
print(
    f'bspr\t\t len: {bspr_len.mean():.8f}, gap: {((bspr_len - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {bspr_time:.4f}s')
save_results(os.path.join(save_dir, f'{args.run_name}_bspr_len_{test_data_tag}'), bspr_len, bspr_time)

## SAMPLE BSPR
sample_bspr_len, sample_bspr_time = test_sample_bspr(init_s, n_steps, bmep, problem_data)
print(
    f'sample-bspr\t len: {sample_bspr_len.mean():.8f}, gap: {((sample_bspr_len - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {sample_bspr_time:.4f}s')
save_results(os.path.join(save_dir, f'{args.run_name}_sample-bspr_len_{test_data_tag}'), sample_bspr_len,
             sample_bspr_time)

## FAIR BSPR
fair_bspr_len, fair_bspr_time = test_fair_bspr(instances, n_reps, bmep)
print(
    f'fair-bspr\t len: {fair_bspr_len.mean():.8f}, gap: {((fair_bspr_len - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {fair_bspr_time:.4f}s')
save_results(os.path.join(save_dir, f'{args.run_name}_fair-bspr_len_{test_data_tag}'), fair_bspr_len, fair_bspr_time)

## POLICY ROLLOUT
policy_rollout_len, policy_rollout_time = test_policy_rollout(agent, init_s, n_steps, bmep, problem_data)
print(
    f'rollout\t\t len: {policy_rollout_len.mean():.8f}, gap: {((policy_rollout_len - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {policy_rollout_time:.4f}s')
save_results(os.path.join(save_dir, f'{args.run_name}_policy_len_{test_data_tag}'), policy_rollout_len,
             policy_rollout_time)

### Augmeneted Rollout
#augmented_rollout_len, augmented_rollout_time = test_augmented_rollout(agent, test_cfg, bmep, instances, n_reps,
#                                                                       n_steps, problem_data)
#print(
#    f'cheap-exp\t len: {augmented_rollout_len.mean():.8f}, gap: {((augmented_rollout_len - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {augmented_rollout_time:.4f}s')
#save_results(os.path.join(save_dir, f'{args.run_name}_aug-rollout_len_{test_data_tag}'), augmented_rollout_len,
#             augmented_rollout_time)

### Multiple Rollout
#multiple_rollout_len, multiple_rollout_time = test_multiple_rollout(agent, test_cfg, init_s, n_steps, bmep, n_reps,
#                                                                    problem_data)
#print(
#    f'fair explore len: {multiple_rollout_len.mean():.8f}, gap: {((multiple_rollout_len - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {multiple_rollout_time:.4f}s')
#save_results(os.path.join(save_dir, f'{args.run_name}_multiple-rollout_len_{test_data_tag}'), multiple_rollout_len,
#             multiple_rollout_time)

## LRBS
lrbs_lens, lrbs_time = test_lrbs(init_state, bmep, agent, device, b_width, s_depth, n_children, n_steps)
print(
    f'lrbs_{b_width}_{s_depth}_{n_children}\t\t len: {lrbs_lens.mean():.8f}, gap: {((lrbs_lens - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {lrbs_time:.4f}s')
save_results(os.path.join(save_dir, f'{args.run_name}_lrbs_{b_width}_{s_depth}_{n_children}_len_{test_data_tag}'), lrbs_lens, lrbs_time)

#lrbs_lens, lrbs_time = test_lrbs(init_state, bmep, agent, device, b_width * n_children, s_depth, 1, n_steps)
#print(
#    f'lrbs_{b_width*n_children}_{s_depth}_{1}\t\t len: {lrbs_lens.mean():.8f}, gap: {((lrbs_lens - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {lrbs_time:.4f}s')
#save_results(os.path.join(save_dir, f'{args.run_name}_lrbs_{b_width*n_children}_{s_depth}_{1}_len_{test_data_tag}'), lrbs_lens, lrbs_time)

## Augmented LRBS
augmented_lrbs_lens, augmented_lrbs_time = test_augmented_lrbs(instances, n_reps, init_state, bmep, agent, device,
                                                               b_width, s_depth, n_children, n_steps)
print(
    f'aug-lrbs_{b_width}_{s_depth}_{n_children}\t\t len: {augmented_lrbs_lens.mean():.8f}, gap: {((augmented_lrbs_lens - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {augmented_lrbs_time:.4f}s')
save_results(os.path.join(save_dir, f'{args.run_name}_aug-lrbs_{b_width}_{s_depth}_{n_children}_len_{test_data_tag}'), augmented_lrbs_lens,
             augmented_lrbs_time)

#augmented_lrbs_lens, augmented_lrbs_time = test_augmented_lrbs(instances, n_reps, init_state, bmep, agent, device,
#                                                               b_width * n_children, s_depth, 1, n_steps)
#print(
#    f'aug-lrbs{b_width*n_children}_{s_depth}_{1}\t\t len: {augmented_lrbs_lens.mean():.8f}, gap: {((augmented_lrbs_lens - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {augmented_lrbs_time:.4f}s')
#save_results(os.path.join(save_dir, f'{args.run_name}_aug-lrbs_{b_width*n_children}_{s_depth}_{1}_len_{test_data_tag}'), augmented_lrbs_lens,
#             augmented_lrbs_time)

## Adaptive LRBS
network_cfg['network_cls'] = AdaptiveFFNet

agent = AdaptiveSPRPolicy(policy_cfg, network_cfg)
if 'checkpoint' in test_cfg and test_cfg['checkpoint'] is not None:
    agent.load_checkpoint(test_cfg['checkpoint'])

adaptive_lrbs_cfg = {
    'n_taxa': args.n_taxa,
    'batch_size': args.train_batch_size,
    'train_epochs': args.train_epochs,
    'lr': args.lr
}

adaptive_lrbs_lens, adaptive_lrbs_time = test_adaptive_lrbs(init_state, bmep, agent, device, b_width, s_depth,
                                                            n_children, n_steps, adaptive_lrbs_cfg)
print(
    f'adaptive-lrbs_{b_width}_{s_depth}_{n_children}\t\t len: {adaptive_lrbs_lens.mean():.8f}, gap: {((adaptive_lrbs_lens - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {adaptive_lrbs_time:.4f}s')
save_results(os.path.join(save_dir, f'{args.run_name}_adaptive-lrbs_{b_width}_{s_depth}_{n_children}_len_{test_data_tag}'), adaptive_lrbs_lens,
             adaptive_lrbs_time)

#adaptive_lrbs_lens, adaptive_lrbs_time = test_adaptive_lrbs(init_state, bmep, agent, device, b_width * n_children, s_depth,
#                                                            1, n_steps, adaptive_lrbs_cfg)
#print(
#    f'adaptive-lrbs_{b_width*n_children}_{s_depth}_{1}\t\t len: {adaptive_lrbs_lens.mean():.8f}, gap: {((adaptive_lrbs_lens - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {adaptive_lrbs_time:.4f}s')
#save_results(os.path.join(save_dir, f'{args.run_name}_adaptive-lrbs_{b_width*n_children}_{s_depth}_{1}_len_{test_data_tag}'), adaptive_lrbs_lens,
#             adaptive_lrbs_time)

# ## Adaptive Augmented Rollout
# adaptive_augmented_rollout_lens, adaptive_augmented_rollout_time = test_adaptive_augmented_rollout(adaptive_lrbs_cfg, agent, test_cfg, bmep, instances, n_reps, s_depth, n_steps, problem_data, device)
# print(
#     f'adaptive-aug-rollout\t\t len: {adaptive_augmented_rollout_lens.mean():.8f}, gap: {((adaptive_augmented_rollout_lens - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {adaptive_augmented_rollout_time:.4f}s')
# save_results(os.path.join(save_dir, f'{args.run_name}_adaptive-aug-rollout_len_{test_data_tag}'), adaptive_augmented_rollout_lens,
#              adaptive_augmented_rollout_time)

## Augmented Adaptive LRBS
augmented_adaptive_lrbs_lens, augmented_adaptive_lrbs_time = test_augmeneted_adaptive_lrbs(instances, n_reps,
                                                                                           init_state, bmep, agent,
                                                                                           device, b_width, s_depth,
                                                                                           n_children, n_steps,
                                                                                           adaptive_lrbs_cfg)
print(
    f'aug-adaptive-lrbs_{b_width}_{s_depth}_{n_children}\t\t len: {augmented_adaptive_lrbs_lens.mean():.8f}, gap: {((augmented_adaptive_lrbs_lens - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {augmented_adaptive_lrbs_time:.4f}s')
save_results(os.path.join(save_dir, f'{args.run_name}_aug-adaptive-lrbs_{b_width}_{s_depth}_{n_children}_len_{test_data_tag}'),
             augmented_adaptive_lrbs_lens, augmented_adaptive_lrbs_time)


#augmented_adaptive_lrbs_lens, augmented_adaptive_lrbs_time = test_augmeneted_adaptive_lrbs(instances, n_reps,
#                                                                                           init_state, bmep, agent,
#                                                                                           device, b_width*n_children, s_depth,
#                                                                                           1, n_steps,
#                                                                                           adaptive_lrbs_cfg)
#print(
#    f'aug-adaptive-lrbs_{b_width*n_children}_{s_depth}_{1}\t\t len: {augmented_adaptive_lrbs_lens.mean():.8f}, gap: {((augmented_adaptive_lrbs_lens - phyloes_len) / phyloes_len).mean() * 100:.6f}%, time: {augmented_adaptive_lrbs_time:.4f}s')
#save_results(os.path.join(save_dir, f'{args.run_name}_aug-adaptive-lrbs_{b_width*n_children}_{s_depth}_{1}_len_{test_data_tag}'),
#             augmented_adaptive_lrbs_lens, augmented_adaptive_lrbs_time)
