"""只读验证数据及模型输出；不会训练、生成或再次评测 test。"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT/'milestone_6_dataset_pilot/full'
M7 = ROOT/'milestone_7_diffusion_pilot'


def protected_check():
    before = json.loads((FULL/'protected_before.json').read_text())
    paths = []
    for name in ('milestone_3','milestone_4','milestone_5_init_sensitivity','milestone_6_dataset_pilot','external'):
        paths.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and FULL not in p.parents)
    after = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert before == after, 'A protected file changed'
    return len(before)


def verify_full():
    assert (FULL/'COMPLETE.json').exists()
    with np.load(FULL/'dataset.npz',allow_pickle=False) as data:
        rows = list(csv.DictReader((FULL/'index.csv').open()))
        assert len(rows)==len(data['phi_seed'])==600
        for split, count in [('train',160),('val',20),('test',20)]:
            assert len(np.unique(data['phi_seed'][data['split']==split]))==count
        for seed in range(200):
            selected = data['phi_seed']==seed
            assert selected.sum()==3
            assert len(set(data['split'][selected]))==1
            assert set(data['init_id'][selected])=={0,1,2}
            assert np.array_equal(data['phi_grid'][selected][0],data['phi_grid'][selected][1])
            np.testing.assert_allclose(data['phi_grid'][selected].sum(axis=(1,2)),1.,atol=1e-14,rtol=0)
        # 新 full 中的前 15 条必须与原 smoke 数组逐元素相同，包括失败标志和计时。
        with np.load(ROOT/'milestone_6_dataset_pilot/smoke/dataset.npz',allow_pickle=False) as old:
            for key in ('phi_grid','phi_k','center','positions','velocities','controls','tf','valid',
                        'initial_positions','first_seen_grid','planning_seconds_including_compile','split'):
                np.testing.assert_array_equal(data[key][:15],old[key])
        for i,row in enumerate(rows):
            assert int(row['npz_row'])==i
            assert row['run_id']==data['run_id'][i]
            assert row['split']==data['split'][i]
            assert row['valid']==str(bool(data['valid'][i]))
            assert int(row['attempt_count'])==1
            text=row['planning_seconds_including_compile']
            if text:
                assert float(text)==data['planning_seconds_including_compile'][i]
        print('Full data: 600 rows, all three initializations, split grouping, smoke reuse and CSV alignment verified.')


def verify_model(phase):
    output = M7/('formal' if phase=='formal' else 'smoke_check')
    assert (output/'COMPLETE.json').exists()
    from pilot import load_data, masks_for_phase, normalization
    inputs=json.loads((output/'inputs.json').read_text())
    data=load_data(Path(inputs['path']))
    assert hashlib.sha256(Path(inputs['path']).read_bytes()).hexdigest()==inputs['sha256']
    masks=masks_for_phase(data,phase)
    _, norm=normalization(data,masks['train'])
    with np.load(output/'normalization.npz',allow_pickle=False) as saved:
        for key,value in norm.items():
            np.testing.assert_array_equal(value,saved[key])
    frozen=json.loads((output/'frozen_before_test.json').read_text())
    assert all(hashlib.sha256((output/k).read_bytes()).hexdigest()==v for k,v in frozen.items())
    for split in ('val','test'):
        results=json.loads((output/(split+'_results.json')).read_text())
        with np.load(output/(split+'_generated.npz'),allow_pickle=False) as generated:
            assert len(results)==len(generated['values'])
            assert generated['values'].shape[1]==101
            for seed in np.unique(generated['phi_seed']):
                selected=generated['phi_seed']==seed
                counts={m:int(np.sum(selected&(generated['method']==m))) for m in ('diffusion','regression','nearest_neighbor','ETO')}
                assert counts==dict(diffusion=8,regression=1,nearest_neighbor=1,ETO=3)
                if phase=='formal':
                    assert set(data['split'][data['phi_seed']==seed])=={split}
                else:
                    assert set(data['split'][data['phi_seed']==seed])=={'train'}
            for i,row in enumerate(results):
                assert row['row']==i
                assert row['method']==generated['method'][i]
                assert row['phi_seed']==generated['phi_seed'][i]
                if row['method']=='nearest_neighbor':
                    index=int(generated['nearest_train_row'][i])
                    assert masks['train'][index]
            if phase=='formal':
                assert len(np.unique(generated['phi_seed']))==20
        assert len(list(output.glob(split+'_evaluation_started.json')))==1
    print(f'{phase}: train-only normalization, frozen checkpoints, sample counts, nearest-neighbor source and split use verified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['smoke','formal'])
    parser.add_argument('--full-data',action='store_true')
    args=parser.parse_args()
    if args.full_data:
        verify_full()
    if args.phase:
        verify_model(args.phase)
    print('Protected files unchanged:',protected_check())
