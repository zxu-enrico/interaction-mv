"""Explicitly distinguish unseen scenes from seen scenes with a new reference image."""
from collections import defaultdict

MIXED_PROTOCOL='mixed_reference_holdout'
MAIN_TEST='main'
CROSS_SOURCE_TEST='cross_source'
TEST_COHORTS=(MAIN_TEST,CROSS_SOURCE_TEST)


def validate_reference_splits(rows):
    mixed=[r.get('split_protocol')==MIXED_PROTOCOL for r in rows]
    if not any(mixed):
        scene_splits={}
        for row in rows:
            sid=row['scene_id']
            if sid in scene_splits and scene_splits[sid]!=row['split']:
                raise ValueError('Scene leakage across dataset splits')
            scene_splits[sid]=row['split']
        return
    if not all(mixed):raise ValueError('Mixed split protocols in one manifest')
    train={};ids=set();images=set();groups=defaultdict(set);scene_groups={}
    for row in rows:
        sid=row['scene_id'];group=row['selection_group_id'];split=row['split']
        if row['id'] in ids or row['input_sha256'] in images:
            raise ValueError('Duplicate reference image/input across the split')
        ids.add(row['id']);images.add(row['input_sha256'])
        if sid in scene_groups and scene_groups[sid]!=group:raise ValueError('Scene group changed')
        scene_groups[sid]=group
        if group in groups[split]:raise ValueError('More than one reference per scene group within a split')
        groups[split].add(group)
        if split=='train':
            if row.get('evaluation_cohort')!='training':raise ValueError('Invalid training cohort')
            train[sid]=row
    if groups['val']&groups['test']:raise ValueError('Validation/test scene groups overlap')
    for row in rows:
        if row['split']=='train':continue
        cohort=row.get('evaluation_cohort');seen=row['selection_group_id'] in groups['train']
        if cohort=='unseen_scene':
            if seen:raise ValueError('Unseen scene group was used in training')
        elif cohort=='seen_scene_new_reference':
            trained=train.get(row['scene_id'])
            if not seen or trained is None:raise ValueError('Seen evaluation scene is absent from training')
            if (row.get('paired_train_id')!=trained['id'] or row['reference_angle']==trained['reference_angle']):
                raise ValueError('Seen scene must use a different reference angle from its paired training input')
            if 'targets' in row and row['targets']!=trained['targets']:
                raise ValueError('Paired scene target renders changed')
        else:raise ValueError('Evaluation cohort must be explicit')


def validate_checkpoint_holdout(rows,metadata):
    trained=set(metadata.get('scenes',[]));trained_inputs=set(metadata.get('sample_ids',[]))
    for row in rows:
        if row['split']=='train':continue
        if row.get('split_protocol')!=MIXED_PROTOCOL:
            if row['scene_id'] in trained or row.get('id') in trained_inputs:
                raise ValueError('Evaluation scene was used in training')
        elif row.get('evaluation_cohort')=='unseen_scene':
            if row['scene_id'] in trained:raise ValueError('Unseen scene was used in checkpoint training')
        elif row.get('evaluation_cohort')=='seen_scene_new_reference':
            if row['scene_id'] not in trained or row.get('paired_train_id') not in trained_inputs:
                raise ValueError('Checkpoint did not train on the declared paired input')
            if row['id'] in trained_inputs:raise ValueError('Evaluation reference image was used in training')
        else:raise ValueError('Invalid evaluation cohort')
